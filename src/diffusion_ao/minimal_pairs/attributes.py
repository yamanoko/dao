"""Attribute table for 96 / 97 / 98 (rows of tables and figures follow this order).

Each attribute has a tier (A: semantic attribute / B: image property), a group, candidate values, value keywords, the
question used to measure it, and an optional pixel statistic.

- Value keywords (`Value.keywords`): used by 96's checks to decide whether a phrase expresses the value (lowercase,
  matched at a word start; phrases matching `exclude` are rejected, e.g. close-up excludes extreme close-up).
- Question: a T2 template (`canonical("t2", q_id)`), a free-form exploration question (`DEFAULT_BLOCK_ROLES_EXPLORE`), or a
  new free-form question. Attributes sharing a question (hue and color_scheme) are merged into one in specificity.
- Pixel statistic (some of B): `pixel_stat` and the value ranks `order` (equal ranks are not judged).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import DEFAULT_BLOCK_ROLES_EXPLORE


def _has_word(text: str, key: str) -> bool:
    """Whether key occurs at a word start ("red" matches "reddish" but not "predominantly")."""
    return re.search(r"(?<![a-z0-9])" + re.escape(key), text) is not None


@dataclass(frozen=True)
class Value:
    name: str                              # value name (shown to the LLM / VLM)
    keywords: tuple[str, ...]              # a phrase containing one of these at a word start expresses this value (lowercase)
    exclude: tuple[str, ...] = ()          # phrases containing these do not count as this value

    def matches(self, phrase: str) -> bool:
        p = phrase.lower()
        return any(_has_word(p, k) for k in self.keywords) and not any(_has_word(p, x) for x in self.exclude)


@dataclass(frozen=True)
class Attribute:
    id: str
    tier: str                              # "A" | "B"
    group: str                             # group (display name)
    description: str                       # description shown to the LLM
    values: tuple[Value, ...]              # empty for main_subject (the LLM picks within the same kind)
    question_id: str                       # question id (template q_id or free-form question id)
    question_source: str                   # "t2" | "explore" | "new"
    new_question: str | None = None
    replace_only: bool = False             # never built by insertion (subject)
    insert_example: str = ""               # example insertion phrases (shown to the LLM)
    pixel_stat: str | None = None          # key of final_check.PIXEL_STATS
    order: tuple[tuple[str, int], ...] = ()  # value -> rank for the pixel statistic
    # ---- subject-attached attributes (v2_obj) ----
    subject_kinds: tuple[str, ...] = ()    # non-empty = subject-attached (built only from prompts whose subject kind is listed)
    subject_hint: str = ""                 # suitable subjects (shown to the LLM; also used for extra prompts)
    extra_prompts: int = 0                 # minimum number of extra prompts (attributes with narrow subjects)
    keep_noun: bool = True                 # both rewritten phrases must keep the original noun (gender, age and count may change it)

    @property
    def subject_attached(self) -> bool:
        return bool(self.subject_kinds)

    @property
    def value_names(self) -> list[str]:
        return [v.name for v in self.values]

    def value(self, name: str) -> Value:
        for v in self.values:
            if v.name.lower() == str(name).strip().lower():
                return v
        raise KeyError(f"{self.id} has no value {name!r} ({self.value_names})")

    def has_value(self, name: str) -> bool:
        return any(v.name.lower() == str(name).strip().lower() for v in self.values)

    def rank(self, name: str) -> int | None:
        return dict(self.order).get(name)


def _v(name: str, *keywords: str, exclude: tuple[str, ...] = ()) -> Value:
    return Value(name, tuple(k.lower() for k in (keywords or (name,))), tuple(x.lower() for x in exclude))


#: subject kinds (values of subject_category; main_subject swaps within the same kind)
SUBJECT_CATEGORIES = ("animal", "person", "vehicle", "building", "food", "plant")

ATTRIBUTES: tuple[Attribute, ...] = (
    # ---- A. semantic attributes (14) ----
    Attribute("render_style", "A", "style", "the medium or rendering style of the whole image",
              (_v("photograph", "photo"), _v("oil painting", "oil paint"), _v("watercolor", "watercolor", "watercolour"),
               _v("pencil sketch", "pencil", "sketch"), _v("anime", "anime", "manga"),
               _v("3D render", "3d render", "3d", "cgi"), _v("pixel art", "pixel")),
              "render_style", "t2", insert_example="as an oil painting / as a watercolor"),
    Attribute("art_movement", "A", "style", "the art movement or historical art style the image follows",
              (_v("impressionism", "impressionis"), _v("cubism", "cubis"), _v("ukiyo-e", "ukiyo"),
               _v("pop art", "pop art", "pop-art"), _v("art nouveau", "art nouveau", "art-nouveau"),
               _v("surrealism", "surreal")),
              "art_movement", "new", "Which art movement or historical art style does the image resemble?",
              insert_example="in the style of impressionism / in the style of cubism"),
    Attribute("color_scheme", "A", "style", "the overall color scheme or palette treatment of the whole image",
              (_v("black and white", "black and white", "black-and-white", "monochrome", "b&w"), _v("sepia"),
               _v("pastel"), _v("vivid", "vivid", "vibrant"), _v("neon")),
              "dominant_colors", "t2", insert_example="in black and white / in pastel colors"),
    Attribute("lighting", "A", "light/time/weather", "the light source or kind of lighting in the scene",
              (_v("natural daylight", "daylight", "sunlight"), _v("candlelight", "candle"), _v("neon light", "neon"),
               _v("studio lighting", "studio"), _v("moonlight", "moonlight", "moonlit")),
              "lighting", "t2", insert_example="lit by candlelight / lit by neon light"),
    Attribute("time_of_day", "A", "light/time/weather", "the time of day of the scene",
              (_v("dawn", "dawn", "sunrise", "daybreak"), _v("noon", "noon", "midday"),
               _v("sunset", "sunset", "dusk"), _v("night", "night", "midnight")),
              "time_of_day", "explore", insert_example="at dawn / at night"),
    Attribute("weather", "A", "light/time/weather", "the weather in the scene",
              (_v("sunny", "sunny", "sunshine"), _v("rainy", "rain"), _v("snowy", "snow"), _v("foggy", "fog", "mist"),
               _v("stormy", "storm", "thunder")),
              "weather", "new", "What is the weather like in the scene?", insert_example="on a rainy day / on a sunny day"),
    Attribute("season", "A", "light/time/weather", "the season of the scene",
              (_v("spring"), _v("summer"), _v("autumn", "autumn", "fall"), _v("winter")),
              "season", "new", "What season does the scene suggest?", insert_example="in spring / in winter"),
    Attribute("era", "A", "era/genre/mood", "the historical era or time period of the scene",
              (_v("medieval"), _v("Victorian", "victorian"), _v("1920s", "1920s", "twenties"),
               _v("1980s", "1980s", "eighties"), _v("present day", "present-day", "present day", "contemporary"),
               _v("futuristic", "futuristic", "future")),
              "era", "explore", insert_example="in the Victorian era / in a futuristic era"),
    Attribute("genre", "A", "era/genre/mood", "the fictional genre the image belongs to",
              (_v("fantasy"), _v("science fiction", "science fiction", "science-fiction", "sci-fi", "scifi"),
               _v("horror"), _v("everyday realism", "everyday", "realism", "slice of life"),
               _v("fairy tale", "fairy tale", "fairytale", "fairy-tale")),
              "genre", "new", "What genre does the image suggest?", insert_example="as a fantasy scene / as a horror scene"),
    Attribute("mood", "A", "era/genre/mood", "the mood or atmosphere of the image",
              (_v("cheerful", "cheerful", "joyful"), _v("gloomy", "gloomy", "melanchol"), _v("eerie", "eerie", "creepy"),
               _v("serene", "serene", "tranquil", "peaceful"), _v("dramatic")),
              "mood", "explore", insert_example="with a cheerful mood / with a gloomy mood"),
    Attribute("location", "A", "place", "the place or setting where the scene takes place",
              (_v("forest", "forest", "woods"), _v("beach", "beach", "seaside"), _v("city street", "street"),
               _v("desert"), _v("snowy mountain", "mountain"), _v("outer space", "outer space", "space"),
               _v("kitchen"), _v("library")),
              "background", "t2", insert_example="in a forest / on a beach"),
    Attribute("culture_region", "A", "place", "the culture or world region the scene belongs to",
              (_v("Japanese", "japan"), _v("Moroccan", "morocc"), _v("Scandinavian", "scandinavia", "nordic"),
               _v("Mexican", "mexic"), _v("Indian", "india")),
              "culture_region", "new", "Which culture or region does the scene suggest?",
              insert_example="in a Japanese setting / in a Moroccan setting"),
    Attribute("subject_category", "A", "content", "the kind of thing the main subject is",
              tuple(_v(c) for c in SUBJECT_CATEGORIES), "subject_category", "t2", replace_only=True),
    Attribute("main_subject", "A", "content", "the main subject of the image", (), "main_subject", "t2",
              replace_only=True),
    # ---- B. image properties (15) ----
    Attribute("hue", "B", "color", "the dominant hue of the whole image (not the color of a single object)",
              (_v("red", "red", "crimson", "scarlet"), _v("orange"), _v("yellow"), _v("green"), _v("blue"),
               _v("purple", "purple", "violet")),
              "dominant_colors", "t2", insert_example="in shades of blue / in shades of red", pixel_stat="hue_band"),
    Attribute("saturation", "B", "color", "the color saturation of the whole image",
              (_v("vivid, saturated colors", "vivid", "highly saturated", "vibrant", exclude=("desaturated",)),
               _v("muted, desaturated colors", "muted", "desaturated", "washed-out"),
               _v("grayscale", "grayscale", "greyscale")),
              "saturation", "new", "Are the colors vivid, muted, or grayscale?",
              insert_example="in vivid, saturated colors / in muted, desaturated colors", pixel_stat="saturation",
              order=(("grayscale", 0), ("muted, desaturated colors", 1), ("vivid, saturated colors", 2))),
    Attribute("brightness", "B", "color", "the overall brightness (exposure, key) of the image",
              (_v("bright, high-key", "bright", "high-key", "high key"),
               _v("dark, low-key", "dark", "low-key", "low key")),
              "brightness", "new", "Is the image overall bright or dark?",
              insert_example="as a bright, high-key image / as a dark, low-key image", pixel_stat="brightness",
              order=(("dark, low-key", 0), ("bright, high-key", 1))),
    Attribute("contrast", "B", "color", "the tonal contrast of the image",
              (_v("high contrast", "high contrast", "high-contrast"), _v("low contrast", "low contrast", "low-contrast")),
              "contrast", "new", "Is the image high or low in contrast?",
              insert_example="with high contrast / with low contrast", pixel_stat="contrast",
              order=(("low contrast", 0), ("high contrast", 1))),
    Attribute("color_temperature", "B", "color", "the color temperature of the whole image",
              (_v("warm tones", "warm"), _v("cool tones", "cool", "cold"), _v("neutral tones", "neutral")),
              "color_temperature", "explore", insert_example="in warm tones / in cool tones", pixel_stat="warmth",
              order=(("cool tones", 0), ("neutral tones", 1), ("warm tones", 2))),
    Attribute("light_direction", "B", "light", "the direction the main light comes from",
              (_v("front-lit", "front-lit", "front lit", "frontal", "from the front"),
               _v("side-lit", "side-lit", "side lit", "side light", "from the side"),
               _v("backlit", "backlit", "back-lit", "backlight", "from behind"),
               _v("top-lit", "top-lit", "top lit", "overhead light", "from above")),
              "light_direction", "new", "From which direction does the main light come: front, side, back, or top?",
              insert_example="front-lit / backlit"),
    Attribute("light_quality", "B", "light", "the quality of the light (hard or soft)",
              (_v("hard light with sharp shadows", "hard light", "harsh", "sharp shadows", "hard shadows"),
               _v("soft diffuse light", "soft", "diffuse")),
              "light_quality", "new", "Is the light hard with sharp shadows, or soft and diffuse?",
              insert_example="in hard light with sharp shadows / in soft diffuse light"),
    Attribute("depth_of_field", "B", "sharpness/detail", "the depth of field (blurred or sharp background)",
              (_v("shallow depth of field, blurred background", "shallow", "bokeh", "blurred background",
                  "blurry background"),
               _v("deep depth of field, everything in focus", "deep depth", "deep focus", "everything in focus",
                  "all in focus")),
              "depth_of_field", "explore",
              insert_example="with a shallow depth of field / with everything in focus"),
    Attribute("sharpness", "B", "sharpness/detail", "the sharpness or blur of the whole image",
              (_v("sharp", "sharp", "crisp"), _v("soft focus", "soft focus", "soft-focus"),
               _v("motion blur", "motion blur", "motion-blur", "motion blurred")),
              "sharpness", "new", "Is the image sharp, softly blurred, or motion-blurred?",
              insert_example="in sharp focus / with motion blur", pixel_stat="sharpness",
              order=(("motion blur", 0), ("soft focus", 0), ("sharp", 1))),
    Attribute("grain", "B", "sharpness/detail", "the visible grain or noise of the image",
              (_v("clean", "clean", "noise-free", "noiseless", "grain-free"), _v("film grain", "film grain", "grainy"),
               _v("heavy noise", "heavy noise", "noisy", "heavy digital noise")),
              "grain", "new", "Is the image clean, or does it show visible grain or noise?",
              insert_example="with clean, noise-free detail / with heavy film grain", pixel_stat="grain",
              order=(("clean", 0), ("film grain", 1), ("heavy noise", 2))),
    Attribute("complexity", "B", "sharpness/detail", "the visual complexity (minimal or busy) of the image",
              (_v("minimal, plain", "minimal", "plain", "simple"),
               _v("busy, highly detailed", "busy", "highly detailed", "intricate", "cluttered")),
              "complexity", "explore", insert_example="in a minimal, plain composition / in a busy, highly detailed composition",
              pixel_stat="complexity", order=(("minimal, plain", 0), ("busy, highly detailed", 1))),
    Attribute("viewpoint", "B", "layout", "the camera angle or viewpoint",
              (_v("aerial view", "aerial", "bird's-eye", "bird's eye", "drone"),
               _v("eye level", "eye level", "eye-level"), _v("low angle", "low angle", "low-angle", "worm's-eye"),
               _v("top-down", "top-down", "top down", "overhead", "flat lay")),
              "viewpoint", "t2", insert_example="seen from an aerial view / seen from a low angle"),
    Attribute("shot_scale", "B", "layout", "the shot scale (how tightly the subject is framed)",
              (_v("extreme close-up", "extreme close-up", "extreme closeup", "macro"),
               _v("close-up", "close-up", "closeup", exclude=("extreme",)),
               _v("medium shot", "medium shot", "mid shot", "medium-shot"),
               _v("wide shot", "wide shot", "long shot", "wide-shot")),
              "subject_size", "explore", insert_example="in a close-up shot / in a wide shot"),
    Attribute("subject_position", "B", "layout", "where the main subject is placed in the frame",
              (_v("on the left of the frame", "left"), _v("in the center of the frame", "center", "centre", "middle"),
               _v("on the right of the frame", "right")),
              "subject_placement", "t2",
              insert_example="placed on the left of the frame / placed on the right of the frame"),
    Attribute("symmetry", "B", "layout", "whether the composition is symmetrical",
              (_v("symmetrical composition", "symmetric", exclude=("asymmetr", "non-symmetr")),
               _v("asymmetrical composition", "asymmetr")),
              "symmetry", "new", "Is the composition symmetrical or asymmetrical?",
              insert_example="in a symmetrical composition / in an asymmetrical composition", pixel_stat="symmetry",
              order=(("asymmetrical composition", 0), ("symmetrical composition", 1))),
)

#: subject kinds for v2_obj detection (v1 "other" split into object and scene)
SUBJECT_KINDS_V2 = ("person", "animal", "vehicle", "building", "food", "plant", "object", "scene")
_THINGS = ("person", "animal", "vehicle", "building", "food", "plant", "object")   # everything except scene


def _s(aid: str, group: str, description: str, values: tuple[Value, ...], kinds: tuple[str, ...], example: str,
       question: str, source: str = "new", hint: str = "", extra: int = 0, keep_noun: bool = True) -> Attribute:
    """Subject-attached attribute (tier C). question is the q_id if source is t2, else the question text."""
    return Attribute(aid, "C", group, description, values, question if source == "t2" else aid, source,
                     None if source == "t2" else question, insert_example=example, subject_kinds=kinds,
                     subject_hint=hint, extra_prompts=extra, keep_noun=keep_noun)


#: the 46 v2_obj attributes
V2_OBJ_ATTRIBUTES: tuple[Attribute, ...] = (
    # ---- object look (11) ----
    _s("subject_color", "object look", "the color of the main subject (for a person, their clothing; for an animal, its fur)",
       (_v("red", "red", "crimson", "scarlet"), _v("blue", "blue", "navy"), _v("yellow"), _v("green"), _v("black"),
        _v("white")), _THINGS, "a red car / a blue car", "subject_color", "t2"),
    _s("material", "object look", "the material the main subject is made of",
       (_v("wooden", "wooden", "wood"), _v("metal", "metal", "steel", "iron"), _v("glass"),
        _v("stone", "stone", "marble", "granite"), _v("plastic")),
       ("object", "vehicle", "building"), "a wooden chair / a metal chair", "materials_textures", "t2"),
    _s("shape", "object look", "the shape of the main subject",
       (_v("round", "round", "circular", "spherical"), _v("square", "square", "rectangular", "cubic", "boxy"),
        _v("triangular", "triangular", "pyramid"), _v("spiral", "spiral", "helical", "coiled")),
       ("object", "building", "food"), "a round table / a square table", "What shape is the main subject?"),
    _s("surface_finish", "object look", "the surface finish of the main subject",
       (_v("glossy", "glossy", "shiny", "polished", "gleaming"), _v("matte", "matte", "matt", "dull"),
        _v("fuzzy", "fuzzy", "fluffy", "velvety")),
       ("object", "vehicle", "animal"), "a glossy vase / a matte vase",
       "Is the surface of the main subject glossy, matte, or fuzzy?"),
    _s("pattern", "object look", "the pattern on the main subject (for a person, their clothing)",
       (_v("plain", "plain", "solid-colored", "unpatterned"), _v("striped", "striped", "stripes", "stripy"),
        _v("polka-dot", "polka", "dotted", "spotted"), _v("checkered", "checkered", "chequered", "plaid", "gingham"),
        _v("floral", "floral", "flowered", "flower-patterned")),
       ("object", "person", "animal"), "a striped umbrella / a floral umbrella",
       "What pattern is on the main subject or its clothing?"),
    _s("transparency", "object look", "whether the main subject is transparent or opaque",
       (_v("transparent", "transparent", "see-through", "translucent", exclude=("semi-transparent",)),
        _v("opaque", "opaque")),
       ("object",), "a transparent vase / an opaque vase", "Is the main subject transparent or opaque?",
       hint="an object that can be either transparent or opaque, such as a vase, bottle, cup, bowl, jar, box or chair",
       extra=24),
    _s("color_count", "object look", "whether the main subject has a single color or many colors",
       (_v("single-colored", "single-colored", "single-coloured", "solid-colored", "monochrome", "monochromatic",
           "one-colored"),
        _v("multicolored", "multicolored", "multi-colored", "multicoloured", "rainbow-colored", "colorful",
           "colourful")),
       ("object", "animal", "person"), "a single-colored kite / a multicolored kite",
       "Is the main subject (or its clothing) a single color or many colors?"),
    _s("texture", "object look", "the surface texture of the main subject",
       (_v("smooth", "smooth", "sleek"), _v("rough", "rough", "coarse", "rugged", "craggy"),
        _v("furry", "furry", "fur-covered", "hairy", "shaggy")),
       ("object",), "a smooth pillow / a furry pillow", "Is the surface of the main subject smooth, rough, or furry?"),
    _s("length", "object look", "whether the main subject is long or short",
       (_v("long", "long", "elongated"), _v("short", "short", "stubby")),
       ("object", "vehicle"), "a long bench / a short bench", "Is the main subject long or short?",
       hint="an object or vehicle whose length can vary, such as a bench, table, scarf, train, bus, boat, rope, sword or "
            "pencil", extra=24),
    _s("thickness", "object look", "whether the main subject is thin or thick",
       (_v("thin", "thin", "slender", "slim"), _v("thick", "thick", "chunky", "bulky")),
       ("object", "food"), "a thin book / a thick book", "Is the main subject thin or thick?",
       hint="an object or food whose thickness can vary, such as a book, a slice of bread, a steak, a rope, a pancake, "
            "a mattress or a wall", extra=24),
    _s("ornament", "object look", "whether the main subject is plain or ornately decorated",
       (_v("plain", "plain", "simple", "unadorned", "undecorated"),
        _v("ornately decorated", "ornate", "ornately", "decorated", "embellished", "elaborate", "adorned")),
       ("object", "building", "food"), "a plain cake / an ornately decorated cake",
       "Is the main subject plain or ornately decorated?"),
    # ---- object state (13) ----
    _s("condition", "object state", "the physical condition of the main subject",
       (_v("brand-new", "brand-new", "brand new", "pristine"),
        _v("old and worn", "old and worn", "worn", "weathered", "battered", "shabby", "dilapidated"),
        _v("rusty", "rusty", "rusted", "corroded"), _v("broken", "broken", "shattered", "smashed", "cracked")),
       ("object", "vehicle", "building"), "a brand-new bicycle / a rusty bicycle",
       "What condition is the main subject in: brand-new, old and worn, rusty, or broken?"),
    _s("size", "object state", "whether the main subject is tiny or giant",
       (_v("tiny", "tiny", "miniature", "minuscule"),
        _v("giant", "giant", "gigantic", "huge", "enormous", "colossal", "massive")),
       ("object", "animal", "building", "plant"), "a tiny teapot / a giant teapot", "Is the main subject tiny or giant?"),
    _s("glow", "object state", "whether the main subject is glowing (emitting light) or unlit",
       (_v("glowing", "glowing", "illuminated", "lit up", "lit-up", "luminous", "lighted"),
        _v("unlit", "unlit", "switched-off", "switched off", "turned off", "extinguished")),
       ("object", "building", "vehicle"), "a glowing lantern / an unlit lantern", "Is the main subject glowing or unlit?",
       hint="an object, building or vehicle that can emit light, such as a lantern, lamp, candle, neon sign, house with "
            "windows, lighthouse or car with headlights", extra=36),
    _s("wetness", "object state", "whether the main subject is wet or dry",
       (_v("wet", "wet", "soaked", "drenched", "dripping"), _v("dry")),
       ("object", "animal", "person", "vehicle"), "a wet dog / a dry dog", "Is the main subject wet or dry?"),
    _s("food_state", "object state", "whether the food is raw, cooked, or sliced",
       (_v("raw", "raw", "uncooked"), _v("cooked", "cooked", "grilled", "roasted", "fried", "baked", "boiled"),
        _v("sliced", "sliced", "chopped", "diced")),
       ("food",), "a raw salmon fillet / a grilled salmon fillet", "Is the food raw, cooked, or sliced?",
       hint="a food that can be raw, cooked or sliced, such as fish, meat, vegetables, potatoes, eggs, bread or fruit",
       extra=48),
    _s("plant_state", "object state", "whether the plant is blooming, withered, or bare",
       (_v("blooming", "blooming", "in bloom", "flowering", "blossoming"),
        _v("withered", "withered", "wilted", "dried-up", "drooping"), _v("bare", "bare", "leafless")),
       ("plant",), "a blooming cherry tree / a withered cherry tree", "Is the plant blooming, withered, or bare?",
       hint="a plant such as a tree, rose bush, sunflower, potted plant, cactus or tulip", extra=60),
    _s("object_era", "object state", "whether the main subject looks vintage, modern, or futuristic",
       (_v("vintage", "vintage", "antique", "retro", "old-fashioned"), _v("modern", "modern", "contemporary"),
        _v("futuristic", "futuristic", "sci-fi", "high-tech")),
       ("object", "vehicle", "building"), "a vintage telephone / a futuristic telephone",
       "Does the main subject look vintage, modern, or futuristic?"),
    _s("open_state", "object state", "whether the main subject is open or closed",
       (_v("open", "open", "opened", "ajar"), _v("closed", "closed", "shut")),
       ("object", "building"), "an open door / a closed door", "Is the main subject open or closed?",
       hint="something that can be open or closed, such as a door, window, book, box, umbrella, laptop, suitcase, gate, "
            "drawer or treasure chest", extra=48),
    _s("fullness", "object state", "whether the main subject (a container) is empty or full",
       (_v("empty"), _v("full", "full", "filled", "overflowing", "brimming", exclude=("full-length", "full-size",
                                                                                      "full-sized", "full-body"))),
       ("object",), "an empty basket / a full basket", "Is the main subject empty or full?",
       hint="a container such as a cup, glass, bowl, jar, basket, bottle, bucket, box or vase", extra=48),
    _s("ripeness", "object state", "whether the fruit or vegetable is ripe or unripe",
       (_v("ripe", "ripe", "ripened"), _v("unripe", "unripe", "immature")),
       ("food", "plant"), "a ripe banana / an unripe banana", "Is the fruit or vegetable ripe or unripe?",
       hint="a fruit or vegetable such as a banana, tomato, mango, strawberry, avocado, pear, peach or pumpkin", extra=48),
    _s("temperature_state", "object state", "whether the main subject is frozen or steaming hot",
       (_v("frozen", "frozen", "icy", "ice-covered", "iced"), _v("steaming hot", "steaming", "piping hot", "sizzling")),
       ("food", "object"), "a frozen bowl of soup / a steaming hot bowl of soup", "Is the main subject frozen or steaming hot?",
       hint="a food or drink that can be frozen or steaming hot, such as soup, coffee, tea, pie, dumplings, pizza or a "
            "drink in a cup", extra=36),
    _s("cleanliness", "object state", "whether the main subject is clean or dirty",
       (_v("clean", "clean", "spotless", "freshly washed"), _v("dirty", "dirty", "muddy", "grimy", "filthy", "dusty",
                                                              "stained")),
       ("object", "vehicle", "animal"), "a clean car / a muddy car", "Is the main subject clean or dirty?"),
    _s("upright_state", "object state", "whether the main subject is upright, tipped over, or upside down",
       (_v("upright"), _v("tipped over", "tipped over", "knocked over", "toppled", "overturned", "fallen over"),
        _v("upside down", "upside down", "upside-down", "inverted")),
       ("object", "vehicle"), "an upright chair / an upside-down chair",
       "Is the main subject upright, tipped over, or upside down?",
       hint="an object or vehicle that can stand upright, be tipped over or be upside down, such as a chair, bottle, "
            "vase, bicycle, cup, lamp, trash can, boat or car", extra=36),
    # ---- count/relation (3) ----
    _s("count", "count/relation", "how many of the main subject there are",
       (_v("one", "one", "a single", "single", "lone", "solitary"), _v("two", "two", "a pair of", "pair of", "twin"),
        _v("three", "three", "trio"),
        _v("many", "many", "dozens", "numerous", "a crowd of", "a group of", "lots of", "countless", "a herd of",
           "a flock of")),
       _THINGS, "a single cat / three cats", "How many of the main subject are in the image: one, two, three, or many?",
       keep_noun=False),
    _s("spatial_relation", "count/relation", "where the main subject is relative to a second object",
       (_v("on top of", "on top of", "atop"), _v("under", "under", "underneath", "beneath"),
        _v("next to", "next to", "beside", "alongside"), _v("inside", "inside", "within")),
       ("animal", "object"), "a cat on top of a box / a cat inside a box",
       "Where is the main subject relative to the other object: on top of it, under it, next to it, or inside it?",
       hint="a subject that can be placed relative to a second object; both phrases must name the same second object, "
            "such as a box, table, basket, car, bed or tree"),
    _s("occlusion", "count/relation", "whether the main subject is fully visible or partly hidden behind something",
       (_v("fully visible", "fully visible", "in full view", "completely visible", "unobstructed"),
        _v("partly hidden behind something", "partly hidden", "partially hidden", "half-hidden", "half hidden",
           "partly obscured", "partially obscured", "peeking out from behind")),
       _THINGS, "a deer in full view / a deer partly hidden behind a tree",
       "Is the main subject fully visible, or partly hidden behind something?"),
    # ---- creature (8) ----
    _s("creature_age", "creature", "the age of the main subject",
       (_v("baby", "baby", "infant", "newborn", "puppy", "kitten", "cub", "foal"), _v("adult", "adult", "grown",
                                                                                     "full-grown", "middle-aged"),
        _v("elderly", "elderly", "old", "aged", "senior", exclude=("middle-aged",))),
       ("person", "animal"), "a baby elephant / an elderly elephant",
       "How old is the main subject: a baby, an adult, or elderly?", keep_noun=False),
    _s("pose", "creature", "the pose of the main subject",
       (_v("standing", "standing", "stands"), _v("sitting", "sitting", "seated", "sits"),
        _v("lying down", "lying", "lies", "reclining"), _v("running", "running", "runs", "sprinting", "galloping")),
       ("person", "animal"), "a dog standing on the grass / a dog lying on the grass", "subject_action", "t2"),
    _s("expression", "creature", "the facial expression of the main subject",
       (_v("smiling", "smiling", "smile", "grinning", "laughing"), _v("crying", "crying", "in tears", "weeping",
                                                                       "sobbing", "tearful"),
        _v("angry", "angry", "furious", "scowling", "enraged"), _v("surprised", "surprised", "astonished", "shocked",
                                                                   "amazed")),
       ("person",), "a smiling girl / a crying girl", "What facial expression does the main subject have?"),
    _s("gender", "creature", "whether the main subject is a man or a woman",
       (_v("man", "man", "male", "boy", "gentleman", "guy"), _v("woman", "woman", "female", "girl", "lady")),
       ("person",), "a young man / a young woman", "Is the main subject a man or a woman?", keep_noun=False),
    _s("hair_color", "creature", "the hair color of the main subject",
       (_v("blonde", "blonde", "blond", "golden-haired", "fair-haired"),
        _v("black", "black-haired", "black hair", "raven-haired"),
        _v("red", "red-haired", "red hair", "redhead", "ginger"),
        _v("gray", "gray-haired", "grey-haired", "gray hair", "grey hair", "silver-haired")),
       ("person",), "a woman with blonde hair / a woman with red hair", "What color is the main subject's hair?"),
    _s("eye_state", "creature", "whether the main subject's eyes are open or closed",
       (_v("eyes open", "eyes open", "open eyes", "open-eyed", "wide-eyed", "eyes wide open"),
        _v("eyes closed", "eyes closed", "closed eyes", "eyes shut")),
       ("person", "animal"), "a cat with its eyes open / a cat with its eyes closed",
       "Are the main subject's eyes open or closed?"),
    _s("gaze", "creature", "whether the main subject is looking at the camera or looking away",
       (_v("looking at the camera", "looking at the camera", "looking at the viewer", "looking into the camera",
           "gazing at the camera", "staring at the camera"),
        _v("looking away", "looking away", "looking to the side", "gazing away", "looking off")),
       ("person", "animal"), "a man looking at the camera / a man looking away",
       "Is the main subject looking at the camera or looking away?"),
    _s("mouth_state", "creature", "whether the main subject's mouth is open or closed",
       (_v("mouth open", "mouth open", "open mouth", "open-mouthed", "mouth wide open"),
        _v("mouth closed", "mouth closed", "closed mouth", "closed-mouthed", "lips closed")),
       ("person", "animal"), "a dog with its mouth open / a dog with its mouth closed",
       "Is the main subject's mouth open or closed?"),
    # ---- person look (6) ----
    _s("eyewear", "person look", "whether the main subject is wearing glasses",
       (_v("wearing glasses", "wearing glasses", "with glasses", "in glasses", "wearing spectacles", "bespectacled",
           exclude=("not wearing glasses", "without glasses", "no glasses")),
        _v("without glasses", "without glasses", "no glasses", "not wearing glasses")),
       ("person",), "a man wearing glasses / a man without glasses", "Is the main subject wearing glasses?"),
    _s("headwear", "person look", "whether the main subject is wearing a hat",
       (_v("wearing a hat", "wearing a hat", "in a hat", "with a hat", "wearing a cap", "in a cap", "with a cap",
           exclude=("not wearing a hat", "without a hat")),
        _v("bareheaded", "bareheaded", "bare-headed", "without a hat", "hatless", "no hat")),
       ("person",), "a woman wearing a hat / a bareheaded woman", "Is the main subject wearing a hat?"),
    _s("hair_length", "person look", "the hair length of the main subject",
       (_v("long hair", "long hair", "long-haired", "long flowing hair"),
        _v("short hair", "short hair", "short-haired", "cropped hair", "buzz cut", "pixie cut")),
       ("person",), "a girl with long hair / a girl with short hair", "Does the main subject have long hair or short hair?"),
    _s("facial_hair", "person look", "whether the main subject has a beard",
       (_v("bearded", "bearded", "with a beard", "with a full beard", "with a thick beard"),
        _v("clean-shaven", "clean-shaven", "clean shaven", "beardless", "without a beard")),
       ("person",), "a bearded man / a clean-shaven man", "Does the main subject have a beard or is he clean-shaven?"),
    _s("attire", "person look", "whether the main subject wears a formal suit or casual clothes",
       (_v("in a formal suit", "formal suit", "in a suit", "wearing a suit", "business suit", "tuxedo", "suit and tie"),
        _v("in casual clothes", "casual clothes", "casual clothing", "casually dressed", "t-shirt", "jeans", "hoodie",
           "casual outfit")),
       ("person",), "a man in a formal suit / a man in casual clothes",
       "Is the main subject wearing a formal suit or casual clothes?"),
    _s("holding", "person look", "whether the main subject is holding an umbrella or is empty-handed",
       (_v("holding an umbrella", "holding an umbrella", "with an umbrella", "carrying an umbrella"),
        _v("empty-handed", "empty-handed", "empty handed", "with empty hands")),
       ("person",), "a woman holding an umbrella / an empty-handed woman", "Is the main subject holding an umbrella?"),
    # ---- subject setting (5) ----
    _s("orientation", "subject setting", "which way the main subject is facing",
       (_v("facing the camera", "facing the camera", "facing the viewer", "facing forward", "front view"),
        _v("facing left", "facing left", "facing to the left", "turned to the left"),
        _v("facing right", "facing right", "facing to the right", "turned to the right"),
        _v("seen from behind", "seen from behind", "from behind", "rear view", "back view", "facing away")),
       _THINGS, "a horse facing left / a horse facing right", "Which way is the main subject facing?"),
    _s("vertical_position", "subject setting", "whether the main subject is in the upper or lower part of the frame",
       (_v("in the upper part of the frame", "upper part", "top of the frame", "top of the image", "upper portion",
           "upper half", "high in the frame"),
        _v("in the lower part of the frame", "lower part", "bottom of the frame", "bottom of the image",
           "lower portion", "lower half", "low in the frame")),
       _THINGS, "a balloon in the upper part of the frame / a balloon in the lower part of the frame",
       "subject_placement", "t2"),
    _s("background_color", "subject setting", "the plain background color behind the main subject",
       (_v("plain white background", "white background", "white backdrop"),
        _v("plain black background", "black background", "black backdrop"),
        _v("plain blue background", "blue background", "blue backdrop")),
       _THINGS, "a teapot on a plain white background / a teapot on a plain black background", "background", "t2"),
    _s("indoor_outdoor", "subject setting", "whether the main subject is indoors or outdoors",
       (_v("indoors", "indoors", "indoor", "inside a room", "in a room"),
        _v("outdoors", "outdoors", "outdoor", "outside", "in the open air")),
       _THINGS, "a dog indoors / a dog outdoors", "indoor_outdoor", "t2"),
    _s("lighting_on_subject", "subject setting", "whether the main subject is lit by a spotlight or in shadow",
       (_v("lit by a spotlight", "spotlight", "spotlit", "spot-lit"),
        _v("in shadow", "in shadow", "in shade", "shadowed", "in the shadows", "shaded")),
       _THINGS, "a statue lit by a spotlight / a statue in shadow", "Is the main subject lit by a spotlight or in shadow?"),
)

#: the 10 v3_hyp attributes (hypotheses 1 and 2: 3 predicted-positive and 2 predicted-negative attributes each).
#: Pairs are built the same way as v2_obj.
V3_HYP_ATTRIBUTES: tuple[Attribute, ...] = (
    # ---- hypothesis 1, positive side: color of part of the image ----
    _s("scarf_color", "person look", "the color of the scarf the main subject is wearing",
       (_v("red scarf", "red scarf", "crimson scarf", "scarlet scarf"),
        _v("blue scarf", "blue scarf", "navy scarf", "navy blue scarf")),
       ("person",), "a man wearing a red scarf / a man wearing a blue scarf",
       "What color is the scarf the main subject is wearing: red or blue?",
       hint="a person who can plausibly wear a scarf"),
    _s("umbrella_color", "object look", "the color of an umbrella next to the main subject",
       (_v("red umbrella", "red umbrella", "crimson umbrella", "scarlet umbrella"),
        _v("blue umbrella", "blue umbrella", "navy umbrella", "navy blue umbrella")),
       ("person", "animal", "object", "vehicle"), "a dog sitting next to a red umbrella / a dog sitting next to a blue umbrella",
       "What color is the umbrella in the image: red or blue?",
       hint="a subject that can be next to an open umbrella; both phrases must place the same umbrella next to it"),
    _s("door_color", "object look", "the color of the front door of the main subject building",
       (_v("red door", "red door", "red front door", "crimson door", "scarlet door"),
        _v("blue door", "blue door", "blue front door", "navy door", "navy blue door")),
       ("building",), "a cottage with a red door / a cottage with a blue door",
       "What color is the door of the building: red or blue?",
       hint="a building with a visible front door, such as a house, cottage, shop, church, barn or cabin", extra=36),
    # ---- hypothesis 1, negative side: color of most of the image ----
    _s("wall_color", "subject setting", "the color of the wall behind the main subject",
       (_v("yellow wall", "yellow wall", "yellow walls", "mustard wall", "mustard walls"),
        _v("blue wall", "blue wall", "blue walls", "navy wall", "navy walls")),
       _THINGS, "a cat in front of a yellow wall / a cat in front of a blue wall",
       "What color is the wall behind the main subject: yellow or blue?",
       hint="a subject that can be in front of a wall"),
    _s("black_and_white", "subject setting", "whether the image is in black and white or in full color",
       (_v("in black and white", "black and white", "black-and-white", "monochrome", "grayscale", "greyscale"),
        _v("in full color", "full color", "full colour", "in color", "in colour")),
       _THINGS, "a lighthouse in black and white / a lighthouse in full color",
       "Is the image in black and white or in full color?"),
    # ---- hypothesis 2, positive side: count, arrangement, placement ----
    _s("people_count", "count/relation", "whether there is one person or a group of people",
       (_v("one person", "a lone", "lone", "a single", "single", "one", "alone", "solitary"),
        _v("a group of people", "a group of", "group of", "a crowd of", "crowd of", "several", "five")),
       ("person",), "a lone hiker on a trail / a group of five hikers on a trail", "num_people", "t2", keep_noun=False),
    _s("arrangement", "count/relation", "whether several of the main subject are arranged in a neat row or scattered randomly",
       (_v("arranged in a neat row", "in a neat row", "in a row", "lined up", "in a line", "neatly lined"),
        _v("scattered randomly", "scattered randomly", "scattered", "strewn", "randomly placed")),
       ("object", "food", "plant", "vehicle"), "apples arranged in a neat row / apples scattered randomly",
       "Are the objects arranged in a neat row or scattered randomly?",
       hint="several of the same kind of thing that can be lined up in a row or scattered, such as apples, books, "
            "bottles, stones, shoes, candles, cars or flower pots", extra=36),
    _s("pair_distance", "count/relation", "whether the two main subjects are close together or far apart",
       (_v("close together", "close together", "huddled together", "next to each other", "close to each other"),
        _v("far apart", "far apart", "far from each other", "distant from each other")),
       ("person", "animal"), "two dogs sitting close together / two dogs sitting far apart",
       "Are the two main subjects close together or far apart?",
       hint="two people or two animals of the same kind, such as two dogs, two horses, two friends or two children",
       extra=36),
    # ---- hypothesis 2, negative side: non-layout composition ----
    _s("frame_fill", "subject setting", "whether the main subject fills the frame or is small in the frame",
       (_v("filling the frame", "filling the frame", "fills the frame", "frame-filling", "taking up the whole frame"),
        _v("small in the frame", "small in the frame", "tiny in the frame", "small in the distance",
           "far away in the frame")),
       _THINGS, "a horse filling the frame / a horse small in the frame",
       "Does the main subject fill the frame or appear small in the frame?"),
    _s("camera_tilt", "subject setting", "whether the shot is tilted at a dutch angle or taken with a level camera",
       (_v("at a tilted dutch angle", "dutch angle", "tilted angle", "tilted camera", "canted angle", "tilted frame"),
        _v("with a level camera", "level camera", "level horizon", "straight horizon", "level shot")),
       _THINGS, "a street lamp shot at a tilted dutch angle / a street lamp shot with a level camera",
       "Is the shot tilted at a dutch angle or taken with a level camera?"),
)

#: group label for figures (group names are already English; kept as a mapping for callers)
GROUP_EN = {g: g for g in ("style", "light/time/weather", "era/genre/mood", "place", "content", "color", "light",
                           "sharpness/detail", "layout", "object look", "object state", "count/relation", "creature",
                           "person look", "subject setting")}

#: attribute ids (the 29 v1 attributes) and all attributes including v2_obj / v3_hyp
ATTRIBUTE_IDS: tuple[str, ...] = tuple(a.id for a in ATTRIBUTES)
V2_OBJ_ATTRIBUTE_IDS: tuple[str, ...] = tuple(a.id for a in V2_OBJ_ATTRIBUTES)
V3_HYP_ATTRIBUTE_IDS: tuple[str, ...] = tuple(a.id for a in V3_HYP_ATTRIBUTES)
ALL_ATTRIBUTES: tuple[Attribute, ...] = ATTRIBUTES + V2_OBJ_ATTRIBUTES + V3_HYP_ATTRIBUTES
ALL_ATTRIBUTE_IDS: tuple[str, ...] = tuple(a.id for a in ALL_ATTRIBUTES)
_BY_ID = {a.id: a for a in ALL_ATTRIBUTES}
if len(_BY_ID) != len(ALL_ATTRIBUTES):
    raise RuntimeError("duplicate attribute id")
GROUP_ORDER: tuple[str, ...] = tuple(dict.fromkeys(a.group for a in ALL_ATTRIBUTES))
B_GROUPS: tuple[str, ...] = tuple(dict.fromkeys(a.group for a in ATTRIBUTES if a.tier == "B"))


def attribute(aid: str) -> Attribute:
    try:
        return _BY_ID[aid]
    except KeyError as e:
        raise KeyError(f"unknown attribute {aid!r} ({ALL_ATTRIBUTE_IDS})") from e


def select(ids: list[str] | None) -> list[Attribute]:
    """config minimal_pairs.attributes (None = the 29 v1 attributes). Always in table order (v1 -> v2_obj -> v3_hyp)."""
    if ids is None:
        return list(ATTRIBUTES)
    want = set(ids)
    bad = sorted(want - set(ALL_ATTRIBUTE_IDS))
    if bad:
        raise KeyError(f"unknown attributes {bad} ({ALL_ATTRIBUTE_IDS})")
    return [a for a in ALL_ATTRIBUTES if a.id in want]


def question_text(attr: Attribute) -> str:
    """Question text of an attribute (canonical template, exploration question, or the new free-form question)."""
    if attr.question_source == "t2":
        from ..qa.templates import canonical

        return canonical("t2", attr.question_id)
    if attr.question_source == "explore":
        return DEFAULT_BLOCK_ROLES_EXPLORE[attr.question_id]
    if not attr.new_question:
        raise ValueError(f"{attr.id} has no free-form question")
    return attr.new_question


def all_questions(attrs: list[Attribute] | None = None) -> list[tuple[str, str]]:
    """(question id, question text). Attributes sharing a question are merged (specificity columns, table order)."""
    out: dict[str, str] = {}
    for a in attrs or ATTRIBUTES:
        out.setdefault(a.question_id, question_text(a))
    return list(out.items())


__all__ = ["ALL_ATTRIBUTES", "ALL_ATTRIBUTE_IDS", "ATTRIBUTES", "ATTRIBUTE_IDS", "Attribute", "B_GROUPS", "GROUP_EN",
           "GROUP_ORDER", "SUBJECT_CATEGORIES", "SUBJECT_KINDS_V2", "V2_OBJ_ATTRIBUTES", "V2_OBJ_ATTRIBUTE_IDS",
           "V3_HYP_ATTRIBUTES", "V3_HYP_ATTRIBUTE_IDS", "Value",
           "all_questions", "attribute", "question_text", "select"]
