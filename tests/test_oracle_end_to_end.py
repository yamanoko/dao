"""Integration test of collator -> injection -> forward/backward/generate on a tiny Llama config (no download)."""
from __future__ import annotations

import pytest
import torch

from conftest import FakeTokenizer
from diffusion_ao.model.adapter import ActivationAdapter
from diffusion_ao.model.oracle import DiffusionOracle, PromptStyle


def _tiny_oracle(prompt_style: PromptStyle | None = None):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=2000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=512,
    )
    decoder = LlamaForCausalLM(config)
    tokenizer = FakeTokenizer()
    adapter = ActivationAdapter(d_act=8, d_model=64)
    return DiffusionOracle(decoder, tokenizer, adapter,
                           injection_layer=1, injection_mode="add_norm_matched",
                           prompt_style=prompt_style)


def _examples(k=9, stream="img"):
    exs = []
    for i, (question, answer) in enumerate(
        [("what color is the hair", "black"), ("how many people are there", "two people")]
    ):
        k_img = k if stream in ("img", "both") else 0
        k_txt = k if stream in ("txt", "both") else 0
        exs.append({
            "acts": torch.randn(k_img + k_txt, 8),
            "stream": stream,
            "k_img": k_img,
            "k_txt": k_txt,
            "layer": 14,
            "step": 6,
            "sigma": 0.7,
            "question": question,
            "answer": answer,
            "task": "t2",
            "qa_id": f"q{i}",
            "prompt_id": f"p{i}",
        })
    return exs


def test_collator_placeholders_and_labels():
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    batch = collator(_examples(k=5))
    assert batch["input_ids"].shape[0] == 2
    # 5 placeholder positions identified per example
    assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [5, 5]
    # all placeholder tokens share one ID
    ph_id = batch["input_ids"][0, batch["ph_positions"][0, 0]]
    for b in range(2):
        for pos in batch["ph_positions"][b]:
            assert batch["input_ids"][b, pos] == ph_id
    # labels are -100 over the prompt
    n_label = (batch["labels"] != -100).sum()
    assert 0 < n_label < batch["labels"].numel()


def test_collator_both_stream_placeholders():
    """With stream=both there are as many placeholders as img+txt tokens combined."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    batch = collator(_examples(k=4, stream="both"))
    assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [8, 8]
    assert batch["acts"].shape[1] == 8


def test_forward_backward_grad_flows_to_adapter():
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    batch = collator(_examples())
    out = oracle(batch)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    g = oracle.adapter.proj.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_injection_changes_logits():
    oracle = _tiny_oracle()
    oracle.eval()
    collator = oracle.make_collator(for_training=True)
    batch = collator(_examples())
    with torch.no_grad():
        out_inj = oracle(batch, inject=True)
        out_noinj = oracle(batch, inject=False)
    assert not torch.allclose(out_inj.logits, out_noinj.logits)


def test_generate_left_padding():
    oracle = _tiny_oracle()
    oracle.eval()
    collator = oracle.make_collator(for_training=False)
    exs = _examples()
    exs[0]["question"] = "a much longer question about the background of the scene shown"
    batch = collator(exs)
    # left padding: pad tokens at the start
    assert batch["input_ids"][1, 0] == oracle.tokenizer.pad_token_id or \
           batch["input_ids"][0, 0] == oracle.tokenizer.pad_token_id
    texts = oracle.generate(batch, max_new_tokens=4)
    assert len(texts) == 2


def test_checkpoint_roundtrip(tmp_path):
    oracle = _tiny_oracle()
    oracle.save_checkpoint(tmp_path / "ckpt", extra_config={"selector": {"layers": [14]}})
    assert (tmp_path / "ckpt" / "adapter.pt").exists()
    assert (tmp_path / "ckpt" / "oracle_config.json").exists()
    state = torch.load(tmp_path / "ckpt" / "adapter.pt")
    oracle2 = _tiny_oracle()
    oracle2.adapter.load_state_dict(state)
    assert torch.allclose(oracle2.adapter.proj.weight, oracle.adapter.proj.weight)


def test_question_containing_question_mark_keeps_placeholder_count():
    """A bare "?" in the question does not break the placeholder count (token IDs are
    assembled per segment, not by scanning the text)."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    exs = _examples(k=5)
    exs[0]["question"] = "what is this ?"
    batch = collator(exs)
    assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [5, 5]


def test_act_length_mismatch_raises():
    """A broken example whose k_img+k_txt disagrees with the activation length fails explicitly."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    exs = _examples(k=5, stream="both")
    exs[0]["k_txt"] = 3  # acts still has 10 rows
    with pytest.raises(RuntimeError, match="placeholder count mismatch"):
        collator(exs)


class ChatTemplateTokenizer(FakeTokenizer):
    """Tokenizer with a chat template; trims content like Llama-3.1."""

    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, add_generation_prompt=False,
                            tokenize=True, return_dict=True):
        text = " ".join(m["content"].strip() for m in messages)
        if not tokenize:
            return text
        ids = self.encode(text)
        if return_dict:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return ids


def test_user_text_no_placeholder_adjacent_to_newline():
    """A "\\n" right after a placeholder merges into the Llama-3 vocab token " ?\\n", so this
    regression test checks the display text never has " ?\\n" adjacent."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    for stream in ("img", "txt", "both"):
        for ex in _examples(k=5, stream=stream):
            text = collator.user_text(ex)
            assert collator.placeholder_token + "\n" not in text, (
                f"stream={stream}: placeholder adjacent to newline: {text!r}"
            )


def test_collator_chat_template_returns_token_ids():
    """Regression test: the collator builds token IDs through the chat template too."""
    oracle = _tiny_oracle()
    oracle.tokenizer = ChatTemplateTokenizer()
    collator = oracle.make_collator(for_training=True)
    batch = collator(_examples(k=5))
    assert batch["input_ids"].dtype == torch.long
    assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [5, 5]


# ---- prompt format options (training.prompt_style) --------------------

BARE = PromptStyle(system_prompt=False, activation_header=False)
WITH_SYSTEM = PromptStyle(system_prompt=True, activation_header=True)


def test_prompt_style_default_is_ao_like():
    """Default follows AO: only block/timestep/stream on the line before the activations."""
    oracle = _tiny_oracle()
    collator = oracle.make_collator(for_training=True)
    ph = collator.placeholder_token
    ex = _examples(k=3)[0]
    assert collator.user_text(ex) == (
        f"Block: 14, Timestep: 700, Stream: img\n{ph * 3} \n{ex['question']}"
    )
    # with both, the line before each placeholder run is the stream name
    ex_both = _examples(k=3, stream="both")[0]
    assert collator.user_text(ex_both) == (
        f"Block: 14, Timestep: 700, Stream: img\n{ph * 3} \n"
        f"Stream: txt\n{ph * 3} \n{ex_both['question']}"
    )


def test_prompt_style_default_omits_system_prompt():
    """By default no system-role message is added (as in AO)."""
    from diffusion_ao.model.oracle import SYSTEM_PROMPT

    oracle = _tiny_oracle()
    oracle.tokenizer = ChatTemplateTokenizer()
    collator = oracle.make_collator(for_training=True)
    rendered = collator._rendered_text(collator._slot_text(_examples(k=5)[0]))
    assert SYSTEM_PROMPT.split(".")[0] not in rendered
    # appears when the system prompt is enabled
    collator_sys = oracle.make_collator(for_training=True)
    collator_sys.prompt_style = WITH_SYSTEM
    rendered_sys = collator_sys._rendered_text(collator_sys._slot_text(_examples(k=5)[0]))
    assert SYSTEM_PROMPT.split(".")[0] in rendered_sys


def test_prompt_style_bare_user_text():
    """Without the provenance description the prompt is just "activations + newline + question"."""
    oracle = _tiny_oracle(BARE)
    collator = oracle.make_collator(for_training=True)
    ex = _examples(k=5)[0]
    text = collator.user_text(ex)
    assert text == f"{collator.placeholder_token * 5} \n{ex['question']}"
    # no provenance words remain
    for word in ("Block", "Timestep", "Stream", "Diffusion", "sigma"):
        assert word not in text
    # with both, a newline also separates the streams (2 blocks of K)
    ex_both = _examples(k=5, stream="both")[0]
    ph = collator.placeholder_token
    assert collator.user_text(ex_both) == (
        f"{ph * 5} \n{ph * 5} \n{ex_both['question']}"
    )


def test_prompt_style_bare_omits_system_prompt_and_keeps_placeholders():
    """The placeholder count is preserved without a system prompt (even with chat template trimming)."""
    from diffusion_ao.model.oracle import SYSTEM_PROMPT

    oracle = _tiny_oracle(BARE)
    oracle.tokenizer = ChatTemplateTokenizer()
    collator = oracle.make_collator(for_training=True)
    rendered = collator._rendered_text(collator._slot_text(_examples(k=5)[0]))
    assert SYSTEM_PROMPT.split(".")[0] not in rendered
    for stream in ("img", "txt", "both"):
        batch = collator(_examples(k=5, stream=stream))
        expected = 5 if stream != "both" else 10
        assert (batch["ph_positions"] >= 0).sum(dim=1).tolist() == [expected, expected]


def test_prompt_style_forward_and_generate():
    """Training forward and generation work without the provenance description."""
    oracle = _tiny_oracle(BARE)
    batch = oracle.make_collator(for_training=True)(_examples())
    out = oracle(batch)
    out.loss.backward()
    assert oracle.adapter.proj.weight.grad is not None
    oracle.eval()
    gen_batch = oracle.make_collator(for_training=False)(_examples())
    assert len(oracle.generate(gen_batch, max_new_tokens=4)) == 2


def test_prompt_style_checkpoint_roundtrip(tmp_path):
    """prompt_style is saved in the checkpoint so evaluation reproduces the training input format."""
    import json

    oracle = _tiny_oracle(BARE)
    oracle.save_checkpoint(tmp_path / "ckpt")
    with open(tmp_path / "ckpt" / "oracle_config.json", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["prompt_style"] == {"system_prompt": False, "activation_header": False}
    # legacy checkpoints without prompt_style load as the default (with provenance)
    assert PromptStyle.from_dict(None) == PromptStyle(True, True)
