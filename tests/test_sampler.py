"""activations/sampler.py: one step of the branch sampler (ode / ancestral / x0_resample)."""
from __future__ import annotations

import math

import pytest
import torch

from diffusion_ao.activations.sampler import eta_for, sampler_step


def test_eta_boundaries():
    assert eta_for("ode", 0.8, 0.7) == 0.0
    assert eta_for("x0_resample", 0.8, 0.7) == pytest.approx(0.7)
    # sigma_t = 1: x_t carries no information -> full renoising (a=0)
    assert eta_for("ancestral", 1.0, 0.9) == pytest.approx(0.9)
    # sigma_s = 0: the final step is deterministic
    assert eta_for("ancestral", 0.3, 0.0) == 0.0
    # intermediate: 0 < eta < sigma_s
    e = eta_for("ancestral", 0.8, 0.7)
    assert 0.0 < e < 0.7


def test_ancestral_eta_formula():
    st, ss = 0.8, 0.7
    a = (1 - st) / (1 - ss)
    b2 = st ** 2 - a ** 2 * ss ** 2
    assert eta_for("ancestral", st, ss) == pytest.approx(ss * math.sqrt(b2) / st)


def test_ode_matches_euler_bitwise():
    x = torch.randn(2, 4, 8, 8)
    v = torch.randn(2, 4, 8, 8).to(torch.bfloat16)
    st, ss = torch.tensor(0.8), torch.tensor(0.7)
    out = sampler_step(x, v, st, ss, "ode")
    ref = (x.float() + (ss - st) * v).to(torch.bfloat16)   # same formula as FlowMatchEulerDiscreteScheduler.step
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)


def test_x0_resample_ignores_xt_noise():
    """x0_resample depends only on x̂0 (same x̂0 gives the same output even if the noise in x_t differs)."""
    x0 = torch.randn(1, 4, 8, 8)
    st, ss = 0.8, 0.5
    eps1, eps2 = torch.randn_like(x0), torch.randn_like(x0)
    noise = torch.randn_like(x0)
    outs = []
    for eps in (eps1, eps2):
        x_t = (1 - st) * x0 + st * eps
        v = eps - x0  # rectified flow: v = eps - x0 -> x̂0 = x_t - sigma v = x0
        outs.append(sampler_step(x_t, v, st, ss, "x0_resample", noise=noise))
    assert torch.allclose(outs[0], outs[1], atol=1e-5)
    assert torch.allclose(outs[0], (1 - ss) * x0 + ss * noise, atol=1e-5)


def test_ancestral_final_step_returns_x0():
    x0 = torch.randn(1, 4, 8, 8)
    st = 0.3
    eps = torch.randn_like(x0)
    x_t = (1 - st) * x0 + st * eps
    out = sampler_step(x_t, eps - x0, st, 0.0, "ancestral", noise=torch.randn_like(x0))
    assert torch.allclose(out, x0, atol=1e-5)


def test_stochastic_requires_noise():
    x = torch.randn(1, 4, 8, 8)
    with pytest.raises(ValueError):
        sampler_step(x, torch.randn_like(x), 0.8, 0.7, "ancestral")


def test_ancestral_variance_matches_posterior_kernel():
    """eta_s^2 = sigma_s^2 * b^2 / sigma_t^2 (posterior variance of the forward Markov kernel) is consistent with the DDIM-form coefficient."""
    st, ss = 0.6, 0.4
    a = (1 - st) / (1 - ss)
    b2 = st ** 2 - a ** 2 * ss ** 2
    eta = eta_for("ancestral", st, ss)
    coef = math.sqrt(ss ** 2 - eta ** 2)
    assert coef == pytest.approx(a * ss ** 2 / st)
    assert eta ** 2 == pytest.approx(ss ** 2 * b2 / st ** 2)
