"""Stackup material colors: realistic fabrication colors, or exactly KiCad's.

Two styles share one stackup interpretation. ``"realistic"`` (the default)
shows what a fabricated board looks like, using JLCPCB's production boards as
the reference: real solder-resist pigments and opacities (black is a matte,
nearly opaque black), natural FR4 at the edges, white legend ink (black on a
white resist), bare copper under the resist and the plating finish only where
copper is exposed; a board without a finish is HASL. ``"kicad"`` reproduces
KiCad's own 3D viewer, as described below.

Palettes, defaults and rules follow KiCad's ``3d-viewer/3d_canvas/board_adapter.cpp``
(GPL-3.0-or-later) with "use stackup colors" on, KiCad's default:

* names are looked up case-sensitively in KiCad's palettes; ``#RRGGBB[AA]`` is
  parsed; an empty value means "Not specified";
* anything not found resolves to ``COLOR4D()``, opaque black. Dielectrics have
  no "Not specified" palette entry, so an unspecified board core is black;
* all dielectrics blend into one board-body color, which every dielectric slab
  shows;
* silk and paste are opaque; only mask and board body use the color's alpha.

Material colors are always re-derived from the stackup, never inherited from a
cached mesh. PCB-editor and custom colors are separate per-layer UI choices.
"""
from dataclasses import replace
import math
import re

from .model import saved_color_names  # noqa: F401 - re-exported for callers


def _rgb(r, g, b):
    return (r / 255, g / 255, b / 255)


def _srgb_reflectance(rgb):
    """Encode linear metal reflectance (F0) as sRGB for the ray tracer's decode."""
    return tuple(12.92 * v if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055 for v in rgb)


# KiCad g_FinishColors and g_DefaultSurfaceFinish.
COPPER_COLOR = _rgb(184, 115, 50)
ENIG_COLOR = _rgb(178, 156, 0)
SILVER_COLOR = _rgb(213, 213, 213)
TIN_COLOR = _rgb(160, 160, 160)
DEFAULT_FINISH_COLOR = (.75, .61, .23)

# Realistic inner copper foil, laminated bare inside the board (an exploded
# stack shows it). Display swatch for the viewport; the ray tracer traces it
# as copper (F0 below), a rolled/treated foil a little rougher than plating.
BARE_FOIL_COLOR = _rgb(0xc8, 0x8c, 0x6e)
BARE_FOIL_ROUGHNESS = .32
# Realistic immersion gold (ENIG) display swatch; its F0 is in _RAY_METAL.
# Photographed ENIG pads read about (207, 168, 112), highlights (252, 224, 158).
REAL_ENIG_COLOR = _rgb(0xd4, 0xb0, 0x78)
COPPER_F0 = (.955, .637, .538)
# Immersion gold F0, tuned so ray-traced pads match photographs of ENIG
# boards: a clear yellow gold between the photos' median and highlight hues.
ENIG_F0 = (.90, .56, .20)

# Measured conductor reflectance for physically based ray tracing. KiCad's
# swatches are display colors; the path tracer uses real metal F0 instead.
# Reference: Epic's Physically Based Materials, measured metal base colors.
_RAY_METAL = {
    COPPER_COLOR: _srgb_reflectance(COPPER_F0),
    BARE_FOIL_COLOR: _srgb_reflectance(COPPER_F0),
    REAL_ENIG_COLOR: _srgb_reflectance(ENIG_F0),
    ENIG_COLOR: _srgb_reflectance((1., .766, .336)),
    SILVER_COLOR: _srgb_reflectance((.972, .960, .915)),
    TIN_COLOR: _srgb_reflectance((.80, .80, .82)),
    DEFAULT_FINISH_COLOR: _srgb_reflectance((1., .766, .336)),
}

NOT_SPECIFIED = "Not specified"
MASK_ALPHA = .83
# KiCad g_SilkColors, g_MaskColors (all alpha 0.83) and g_BoardColors, keyed by
# KiCad's exact spelling. g_BoardColors has no "Not specified" entry.
_SILK = {NOT_SPECIFIED: (245, 245, 245), "Green": (20, 51, 36), "Red": (181, 19, 21),
         "Blue": (2, 59, 162), "Black": (11, 11, 11), "White": (245, 245, 245),
         "Purple": (32, 2, 53), "Yellow": (194, 195, 0)}
_MASK = {NOT_SPECIFIED: (20, 51, 36), "Green": (20, 51, 36), "Light Green": (91, 168, 12),
         "Saturated Green": (13, 104, 11), "Red": (181, 19, 21), "Light Red": (210, 40, 14),
         "Red/Orange": (239, 53, 41), "Blue": (2, 59, 162), "Light Blue 1": (54, 79, 116),
         "Light Blue 2": (61, 85, 130), "Green/Blue": (21, 70, 80), "Black": (11, 11, 11),
         "White": (245, 245, 245), "Purple": (32, 2, 53), "Light Purple": (119, 31, 91),
         "Yellow": (194, 195, 0)}
_BOARD = {"FR4 natural, dark": ((51, 43, 22), .83), "FR4 natural": ((109, 116, 75), .83),
          "PTFE natural": ((252, 252, 250), .90), "Polyimide": ((205, 130, 0), .68),
          "Phenolic natural": ((92, 17, 6), .90), "Brown 1": ((146, 99, 47), .83),
          "Brown 2": ((160, 123, 54), .83), "Brown 3": ((146, 99, 47), .83),
          "Aluminum": ((213, 213, 213), 1.)}
UNKNOWN_COLOR = (0., 0., 0., 1.)  # KiCad COLOR4D(): what findColor returns on a miss
# KiCad g_DefaultBoardBody (only when the stackup has no dielectric at all)
# and g_DefaultSolderPaste (the stackup has no paste color).
DEFAULT_BOARD_BODY = (.43, .45, .30, .90)
DEFAULT_PASTE = (.50, .50, .50, 1.)
STACKUP_KINDS = ("mask", "silk", "paste", "dielectric")

# Realistic plated metals (sRGB), shared by the viewport and the path tracer:
# the ray tracer uses each swatch, decoded to linear, as the metal's F0.
# Values follow measured metal reflectance (physicallybased.info) and the
# pcb2blender / KiCad library pin materials (PIN-01 tin, PIN-02 gold).
# pcb2blender's PCB surface-finish shader colors (materials.py), the KiCad
# library PIN-01/PIN-02 materials; silver/tin from mat4cad METAL_COLORS.
BARE_COPPER_COLOR = _rgb(0xe1, 0xbb, 0xac)  # pcb2blender NONE (bare copper / OSP)
# Reflowed solder levelling: a slightly dull, wavy tin surface.
HASL_COLOR = _rgb(0xda, 0xda, 0xd7)
# pcb2blender's ENIG #efdfbb reads as pale cream under image-based lighting;
# immersion gold is a saturated warm yellow: REAL_ENIG_COLOR above.
# Gold-plated model parts (SMA bodies, gold pins): the viewport swatch, a
# clear yellow gold (green ~0.85 of red, like photographed hard-gold plating).
# The previous #d9ae55, decoded to linear for the ray tracer, had green at
# 0.61 of red: redder than measured copper (0.67), so plated SMA bodies traced
# as copper and their flat legs showed salmon under the viewport's specular.
GOLD_PART_COLOR = _rgb(0xe2, 0xc0, 0x60)
# Ray-traced F0 of those parts: the model's pale gold itself (the color it has
# in KiCad's viewer). Measured gold F0 (1.0, .766, .336) compounds over the
# interreflections in an SMA's threads and barrel into a reddish orange.
GOLD_PART_F0 = (.886, .753, .376)
# Copper model parts (inductor windings, bare copper wire): enamelled magnet
# wire reads as a reddish copper, not as the yellow of plated gold.
COPPER_PART_COLOR = _rgb(0xd2, 0x7e, 0x55)
REAL_SILVER_COLOR = _rgb(0xe7, 0xe5, 0xe1)
REAL_TIN_COLOR = _rgb(0xcb, 0xca, 0xc0)
SOLDER_COLOR = _rgb(0xaa, 0xaa, 0xa6)       # pcb2blender solder
# Unreflowed solder paste: grey metal powder in flux, rough and nearly matte.
PASTE_COLOR = _rgb(0x8c, 0x8c, 0x88)
PASTE_METALLIC, PASTE_ROUGHNESS = .2, .8
# Reflowed solder joints (SAC305): a bright, glossy, faintly cool silver
# (good joints are roughness 0.1-0.2; tin-lead is shinier still), the hue of
# the tinned end caps and leads it wets. The ray tracer uses SOLDER_JOINT_F0
# (linear reflectance) rather than the swatch.
SOLDER_JOINT_COLOR = _rgb(209, 209, 217)
SOLDER_JOINT_ROUGHNESS = .15
SOLDER_JOINT_F0 = (.82, .82, .85)
# KiCad style: a plain light grey, like KiCad's own paste/solder grey.
KICAD_SOLDER_COLOR = (.75, .75, .75)
# Copper seen through solder resist: the warm, partly diffuse color that tints
# green resist yellow-green over traces (not a mirror-like metal).
COVERED_COPPER_COLOR = _rgb(196, 122, 70)
STYLES = ("realistic", "kicad")
STYLE = "realistic"
# Resist pigment and opacity per KiCad color name. Opacity is how much of the
# copper pattern is hidden: green and blue show traces clearly, black hides
# almost everything, white is dense.
# pcb2blender's solder-mask shader (MASK_COLOR_MAP): each resist has a
# "light" color where copper lies beneath and a "dark" color elsewhere. The
# dark color is the layer color; faces over copper are tagged when meshing.
_P2B_MASK = {"GREEN": ((0x43, 0xa1, 0x42), (0x22, 0x52, 0x1f)),
             "RED": ((0xde, 0x54, 0x4c), (0x73, 0x3a, 0x38)),
             "YELLOW": ((0xda, 0xcb, 0x57), (0x6a, 0x7c, 0x30)),
             "BLUE": ((0x3b, 0x69, 0xaa), (0x1c, 0x36, 0x59)),
             "PURPLE": ((0x74, 0x48, 0xaa), (0x3b, 0x23, 0x59)),
             "WHITE": ((0xd3, 0xcf, 0xc9), (0xe1, 0xdd, 0xdc)),
             # Matte black LPI resist: a deep, very slightly warm black. A
             # lighter near-black matched photo pixels but read as grey on screen.
             # Over copper: the thinner resist on a trace reads as a charcoal
             # line on photographed black boards, not as the same black.
             "BLACK": ((0x2c, 0x2c, 0x29), (0x0e, 0x0e, 0x0d))}
_MASK_FAMILY = {NOT_SPECIFIED: "GREEN", "Green": "GREEN", "Light Green": "GREEN",
                "Saturated Green": "GREEN", "Red": "RED", "Light Red": "RED", "Red/Orange": "RED",
                "Blue": "BLUE", "Light Blue 1": "BLUE", "Light Blue 2": "BLUE", "Green/Blue": "BLUE",
                "Black": "BLACK", "White": "WHITE", "Purple": "PURPLE", "Light Purple": "PURPLE",
                "Yellow": "YELLOW"}
# The two-tone color already shows the copper pattern, so the resist is nearly
# opaque (a little translucency keeps exploded and X-ray views readable).
_MASK_OPACITY = {"BLACK": .99, "WHITE": .97}
_REAL_MASK = {name: (_P2B_MASK[family][1], _MASK_OPACITY.get(family, .94))
              for name, family in _MASK_FAMILY.items()}
# pcb2blender's full light tone made every trace stand out like a drawing.
# Real resist shows the copper pattern as a subtle lift: keep this share of
# the light-dark difference.
RESIST_TWO_TONE = .45
_RESIST_LIGHT = {tuple(round(v / 255, 6) for v in dark):
                 tuple((d + RESIST_TWO_TONE * (lt - d)) / 255 for lt, d in zip(light, dark))
                 for light, dark in _P2B_MASK.values()}
# pcb2blender MASK_ROUGHNESS_MAP (default 0.45); the ray tracer uses 0.8 of
# it over copper. Matte black resist is noticeably rougher.
MASK_ROUGHNESS = {"White": .4, "Black": .6}
# Ray-traced specular weight (Mitsuba principled ``specular``; 0.5 is a plain
# IOR 1.5 coating) per realistic resist color. Photographed matte black resist
# reads deep black next to white legend ink: its satin sheen is faint, so at
# full dielectric strength the studio key light washed it out to grey.
_RESIST_SPECULAR = {tuple(round(v / 255, 6) for v in _P2B_MASK["BLACK"][1]): .04}
# Legend ink: a thin TiO2 print reflects about 0.8, a slightly warm white; or
# black ink on light resist.
_REAL_SILK = {NOT_SPECIFIED: (0xe6, 0xe6, 0xde), "White": (0xe6, 0xe6, 0xde), "Black": (0x10, 0x0f, 0x0f)}
# Natural FR4 is a pale, slightly green tan at a routed edge.
REAL_FR4 = ((178, 168, 112), 1.)
_REAL_BOARD = {"FR4 natural": REAL_FR4, "FR4 natural, dark": ((116, 100, 58), 1.)}
# Realistic laminate per stackup material name: (substrings, sRGB color, light
# attenuation length in mm, ray roughness). A slab of thickness t seen exploded
# blocks 1 - exp(-t / length) of the light (Beer-Lambert); "None" stays opaque
# (metal core). Glass-epoxy is a pale translucent straw; high-Tg epoxies are a
# deeper amber; polyimide is amber-orange; PTFE is milky white; Rogers RO4000
# hydrocarbon-ceramic is an opaque-looking cream. First match wins.
_LAMINATES = (
    (("alumin", "metal core"), (213, 213, 213), None, .35),
    (("polyimide", "kapton"), (214, 140, 40), .5, .2),
    (("ptfe", "teflon", "rt/duroid", "rt5880", "rt6002", "taconic"), (238, 234, 222), .15, .35),
    (("ro4", "ro3", "rogers"), (224, 212, 178), .10, .3),
    (("s1000", "s1141", "370hr", "it-180", "it180", "high tg", "high-tg", "hi-tg", "tu-8", "fr408",
      "isola", "185hr", "pcl370"), (196, 172, 100), .25, .25),
    # FR4 and anything unrecognized: a dark olive glass-epoxy (#555500), as a
    # lit laminate reads in photos of a routed or exploded board.
    (("",), (0x55, 0x55, 0x00), .25, .25),
)
# Prepreg is resin-rich (thinner glass), so it passes more light than a core.
PREPREG_LENGTH_FACTOR = 1.3
# Exploded slabs never fade below this: thin prepreg plies stay legible.
EXPLODED_OPACITY_FLOOR = .45

# Every color this module can assign to a conductor, for legacy-cache checks.
_PRESETS = (COPPER_COLOR, ENIG_COLOR, SILVER_COLOR, TIN_COLOR, DEFAULT_FINISH_COLOR,
            BARE_COPPER_COLOR, HASL_COLOR, REAL_ENIG_COLOR, REAL_SILVER_COLOR, REAL_TIN_COLOR,
            COVERED_COPPER_COLOR, BARE_FOIL_COLOR)


def resist_light_color(rgb):
    """pcb2blender's over-copper color for a realistic resist color, else None."""
    return _RESIST_LIGHT.get(tuple(round(float(v), 6) for v in rgb[:3]))


def resist_specular(rgb):
    """Ray-traced specular weight of a realistic resist color, or None.

    None keeps the plain dielectric coating (IOR 1.48). Matte black returns a
    reduced weight so its sheen stays a faint satin, as on real boards.
    """
    return _RESIST_SPECULAR.get(tuple(round(float(v), 6) for v in rgb[:3]))


# Ray-traced specular weight of resist over copper, per realistic color. Matte
# black resist is satin overall, but over a trace it flows thin and smooth: the
# pattern shows as glossier lines as the light moves. Other colors keep their
# coating, whose tone difference already shows the pattern.
_RESIST_COPPER_SPECULAR = {tuple(round(v / 255, 6) for v in _P2B_MASK["BLACK"][1]): .14}


def resist_copper_specular(rgb):
    """Ray-traced specular weight of a realistic resist over copper, or None (as elsewhere)."""
    return _RESIST_COPPER_SPECULAR.get(tuple(round(float(v), 6) for v in rgb[:3]))


def resist_cap_color(rgb, strong=False):
    """Resist tone over a capped (POFV) via: a step lighter than over copper.

    The plating over the fill stands a little proud of the foil, so the resist
    over it is thinner, the same reason resist over traces is lighter. On real
    boards tented POFV vias show as faint light dots, even inside a pour.
    ``strong`` is the inspection contrast. None outside the realistic palette.
    """
    light = resist_light_color(rgb)
    if light is None:
        return None
    lift = 2. if strong else 1.
    return tuple(min(1., lit + lift * (lit - float(dark))) for lit, dark in zip(light, rgb[:3]))


def set_style(style):
    """Select ``"realistic"`` or ``"kicad"`` material colors."""
    global STYLE
    if style not in STYLES:
        raise ValueError(f"Unknown material style {style!r}")
    STYLE = style


def _style(style):
    return STYLE if style is None else style


# JLCPCB's standard solder-mask colors, in their order, as KiCad stackup names.
JLC_MASK_COLORS = ("Green", "Purple", "Red", "Yellow", "Blue", "White", "Black")
# A solder-mask color chosen in the viewer instead of the stackup's, or None.
MASK_OVERRIDE = None


def set_mask_color(name):
    """Show every resist (and the legend ink it implies) in ``name``; None: the stackup's."""
    global MASK_OVERRIDE
    if name is not None and name not in _MASK:
        raise ValueError(f"Unknown solder-mask color {name!r}")
    MASK_OVERRIDE = name


def _mask_value(stackup_colors, side):
    """Stackup color name of the ``side`` ("F"/"B") resist, after the viewer override."""
    return MASK_OVERRIDE if MASK_OVERRIDE is not None else stackup_colors.get(f"{side}.Mask", "")


def under_mask_copper(style=None):
    """Display color of resist-covered copper, or None when it keeps the finish."""
    return COVERED_COPPER_COLOR if _style(style) == "realistic" else None


def is_named_stackup_color(value):
    """True for a name KiCad's palettes resolve (case-sensitive, like KiCad)."""
    name = str(value)
    return name in _MASK or name in _BOARD or name in _SILK


def material_appearance(kind, value="", style=None, context=None):
    """RGBA for a stackup color: KiCad's findColor for this layer kind.

    ``value`` is a palette name, ``#RRGGBB[AA]``, a live RGBA tuple, or empty
    ("Not specified"). Explicit colors, including black, are kept exactly.
    ``context`` may give the resist color name, which picks legible legend ink.
    """
    if kind == "paste":
        return (*PASTE_COLOR, 1.) if _style(style) == "realistic" else DEFAULT_PASTE
    if isinstance(value, (list, tuple)) and len(value) in (3, 4):
        if all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in value):
            return tuple(float(v) for v in value) if len(value) == 4 else (*map(float, value), 1.)
    name = "" if value is None else str(value)
    if name.startswith("#"):
        if re.fullmatch(r"#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?", name):
            return tuple(int(name[i:i+2], 16)/255 for i in (1, 3, 5)) + (
                int(name[7:9], 16)/255 if len(name) == 9 else 1.,)
        return UNKNOWN_COLOR
    name = name or NOT_SPECIFIED
    if _style(style) == "realistic":
        if kind == "mask" and name in _REAL_MASK:
            rgb, alpha = _REAL_MASK[name]
            return _rgb(*rgb) + (alpha,)
        if kind == "silk":
            if name == NOT_SPECIFIED and str(context or "") in ("White", "Yellow"):
                name = "Black"  # fabricators print dark legend on light resist
            if name in _REAL_SILK:
                return _rgb(*_REAL_SILK[name]) + (1.,)
        if kind == "dielectric" and (name == NOT_SPECIFIED or name in _REAL_BOARD):
            rgb, alpha = _REAL_BOARD.get(name, REAL_FR4)
            return _rgb(*rgb) + (alpha,)
    if kind == "mask" and name in _MASK:
        return _rgb(*_MASK[name]) + (MASK_ALPHA,)
    if kind == "silk" and name in _SILK:
        return _rgb(*_SILK[name]) + (1.,)
    if kind == "dielectric" and name in _BOARD:
        rgb, alpha = _BOARD[name]
        return _rgb(*rgb) + (alpha,)
    return UNKNOWN_COLOR


def solder_appearance(style=None):
    """``(rgb, metallic, roughness)`` of reflowed solder joints in a material style.

    Realistic: satin bright metal. KiCad style: plain light grey, no metal values.
    """
    if _style(style) == "realistic":
        return SOLDER_JOINT_COLOR, 1., SOLDER_JOINT_ROUGHNESS
    return KICAD_SOLDER_COLOR, None, None


def board_body_color(dielectric_colors, style=None):
    """KiCad's single board-body color from the dielectrics, top to bottom.

    Each dielectric is resolved with findColor, then blended in stackup order
    exactly like BOARD_ADAPTER::GetLayerColors: ``body.Mix(layer, 1 - layer.a)``
    followed by ``body.a += (1 - body.a) * layer.a / 2``. A stackup without
    dielectrics keeps KiCad's default board body.
    """
    body = None
    for value in dielectric_colors:
        r, g, b, a = material_appearance("dielectric", value, style)
        if body is None:
            body = [r, g, b, a]
        else:
            # COLOR4D::Mix(aColor, f) = aColor*(1-f) + this*f, with f = 1 - a.
            body[:3] = [layer * a + mixed * (1 - a) for layer, mixed in zip((r, g, b), body[:3])]
        body[3] += (1 - body[3]) * a / 2
    if body is None:
        return _rgb(*REAL_FR4[0]) + (REAL_FR4[1],) if _style(style) == "realistic" else DEFAULT_BOARD_BODY
    return tuple(body)


def dielectric_appearance(layer, style=None):
    """Realistic look of one dielectric slab from its stackup material, or None.

    Returns ``(rgb, exploded_opacity, roughness)``. None in the KiCad style and
    for a slab with an explicit stackup color, which keeps KiCad's rules.
    Assembled, every slab is opaque; ``exploded_opacity`` is how translucent a
    separated slab of glass-epoxy of this thickness and type looks (None: it
    stays opaque).
    """
    if _style(style) != "realistic":
        return None
    color = getattr(layer, "color", "")
    if isinstance(color, (list, tuple)) or str(color or NOT_SPECIFIED) != NOT_SPECIFIED:
        return None
    material = str(getattr(layer, "material", "") or "").lower()
    for names, rgb, length, roughness in _LAMINATES:
        if any(name in material for name in names):
            break
    if length is not None and str(getattr(layer, "layer_type", "") or "").lower() == "prepreg":
        length *= PREPREG_LENGTH_FACTOR
    exploded = None
    if length is not None:
        thickness = max(0., float(getattr(layer, "thickness_mm", 0.) or 0.))
        exploded = min(1., max(EXPLODED_OPACITY_FLOOR, 1. - math.exp(-thickness / length)))
    return _rgb(*rgb), exploded, roughness


def finish_appearance(name, style=None):
    """(display color, ray roughness) for a stackup copper finish, as KiCad maps it.

    KiCad matches the stored name case-sensitively: ``*OSP`` -> copper;
    ``*IG``/``*gold`` (ENIG, ENEPIG, hard/immersion gold) -> gold;
    ``HAL*``/``HASL*``/``*tin``/``*nickel`` -> tin; ``*silver`` -> silver;
    anything else, including "None" and unspecified -> KiCad's default finish.
    """
    raw = "" if name is None else str(name)
    if _style(style) == "realistic":
        # Fabricators' names vary in case and wording; no finish means HASL.
        lower = raw.lower()
        if "osp" in lower or "entek" in lower:
            return BARE_COPPER_COLOR, .1
        if "gold" in lower or lower.endswith("ig") or "enig" in lower or "enepig" in lower:
            # Immersion gold is a satin plate, not a mirror.
            return REAL_ENIG_COLOR, .3
        if "silver" in lower:
            return REAL_SILVER_COLOR, .15
        if "tin" in lower and "hasl" not in lower:
            return REAL_TIN_COLOR, .25
        return HASL_COLOR, .2
    if raw.endswith("OSP"):
        return COPPER_COLOR, .28
    if raw.endswith(("IG", "gold")):
        return ENIG_COLOR, .24
    if raw.startswith(("HAL", "HASL")) or raw.endswith(("tin", "nickel")):
        return TIN_COLOR, .32
    if raw.endswith("silver"):
        return SILVER_COLOR, .20
    return DEFAULT_FINISH_COLOR, .26


# Realistic metals. Inner foils (BARE_FOIL_COLOR) are real copper metal in
# the ray tracer and get their own satin sheen in the viewport.
_REALISTIC_FINISHES = (HASL_COLOR, REAL_ENIG_COLOR, REAL_SILVER_COLOR, REAL_TIN_COLOR, BARE_COPPER_COLOR,
                       COVERED_COPPER_COLOR, BARE_FOIL_COLOR)


def is_bare_foil(rgb):
    """True for the realistic inner-foil swatch (bare laminated copper)."""
    return _same(rgb, BARE_FOIL_COLOR)


def _same(rgb, swatch):
    return tuple(round(float(v), 6) for v in rgb[:3]) == tuple(round(v, 6) for v in swatch)


def is_realistic_metal(rgb):
    """True for a realistic-style plated finish swatch (shaded as real metal)."""
    key = tuple(round(float(v), 6) for v in rgb[:3])
    return any(key == tuple(round(v, 6) for v in swatch) for swatch in _REALISTIC_FINISHES)


def covered_copper_color(rgb):
    """Color of resist-covered copper for a conductor shown in ``rgb``.

    With a realistic finish the resist covers bare copper (the finish is only
    plated where copper is exposed). KiCad finishes and custom colors stay.
    Decided from the color itself, so separate render processes agree.
    """
    if is_realistic_metal(rgb) or _same(rgb, COVERED_COPPER_COLOR):
        return COVERED_COPPER_COLOR
    return tuple(float(v) for v in rgb[:3])


def component_metal_color(rgb):
    """Ray-traced reflectance (sRGB-encoded F0) for a metal model part's color.

    Model parts carry viewport display swatches (``metal_display_color``).
    Plated gold traces measured gold F0 rather than its decoded swatch; every
    other metal (tin, nickel and silver shells, copper windings) its own color.
    """
    key = tuple(round(float(v), 6) for v in rgb[:3])
    if key == tuple(round(v, 6) for v in GOLD_PART_COLOR):
        return _srgb_reflectance(GOLD_PART_F0)
    return tuple(float(v) for v in rgb[:3])


def ray_metal_color(rgb):
    """Physical reflectance for a KiCad finish swatch; other colors unchanged."""
    key = tuple(round(float(v), 6) for v in rgb)
    for swatch, metal in _RAY_METAL.items():
        if key == tuple(round(v, 6) for v in swatch):
            return metal
    return tuple(rgb)


def _dielectric_for(part, dielectrics):
    """The stackup dielectric a ``dielectric:<index>`` slab was built from."""
    try:
        index = int(str(part.key).rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return None
    return dielectrics[index] if 0 <= index < len(dielectrics) else None


def _fields_of(part, changes):
    """Only the changes ``part`` has fields for (minimal part records)."""
    return {name: value for name, value in changes.items() if name in ("color", "opacity") or hasattr(part, name)}


def apply_surface_finish(scene, snapshot, style=None):
    """Re-derive every material color from the stackup on new or reused meshes.

    Conductors (foils, barrels, cap patches) use the board finish. In the
    realistic style inner foils are bare copper metal (only exposed outer
    copper is plated), and each dielectric slab shows its own laminate
    (``dielectric_appearance``), opaque when assembled and translucent once
    exploded. A slab with an explicit stackup color, and every slab in the
    KiCad style, shows KiCad's blended board-body color. UI custom/editor
    colors live on actors and remain separate. Part records are replaced so
    an earlier scene stays immutable.
    """
    style = _style(style)
    plated_color, plated_roughness = finish_appearance(getattr(snapshot, "surface_finish", ""), style)
    stackup = snapshot.stackup
    stackup_colors = getattr(stackup, "colors", {})
    body = board_body_color((getattr(layer, "color", "") for layer in getattr(stackup, "dielectrics", ())),
                            style)
    copper_ids = [layer.id for layer in getattr(stackup, "copper", ())]
    outer_ids = {copper_ids[0], copper_ids[-1]} if copper_ids else set()
    inner_bare = style == "realistic"
    dielectrics = list(getattr(stackup, "dielectrics", ()))
    parts = []
    for part in scene.parts:
        if part.kind == "copper" and inner_bare and outer_ids and part.layer_id not in outer_ids:
            parts.append(replace(part, color=BARE_FOIL_COLOR, metallic=1., roughness=BARE_FOIL_ROUGHNESS))
        elif part.kind == "dielectric":
            layer = _dielectric_for(part, dielectrics)
            look = dielectric_appearance(layer, style) if layer is not None else None
            if look is None:
                changes = {"color": body[:3], "opacity": body[3], "roughness": None, "exploded_opacity": None}
            else:
                rgb, exploded, roughness = look
                changes = {"color": rgb, "opacity": 1., "roughness": roughness, "exploded_opacity": exploded}
            parts.append(replace(part, **_fields_of(part, changes)))
        elif part.kind == "paste":
            rgba = material_appearance("paste", "", style)
            realistic = style == "realistic"
            parts.append(replace(part, **_fields_of(part, {
                "color": rgba[:3], "opacity": 1.,
                "metallic": PASTE_METALLIC if realistic else None,
                "roughness": PASTE_ROUGHNESS if realistic else None})))
        elif part.kind == "solder":
            rgb, metallic, roughness = solder_appearance(style)
            parts.append(replace(part, **_fields_of(part, {
                "color": rgb, "opacity": 1., "metallic": metallic, "roughness": roughness})))
        elif part.kind in STACKUP_KINDS:
            context = None
            side = "B" if part.name.startswith("B.") else "F"
            if part.kind == "silk":
                context = _mask_value(stackup_colors, side)
            value = (_mask_value(stackup_colors, side) if part.kind == "mask"
                     else stackup_colors.get(part.name, ""))
            if part.kind == "silk" and MASK_OVERRIDE is not None:
                # JLC prints a white legend, black on white resist.
                value = "Black" if MASK_OVERRIDE == "White" else "White"
            rgba = material_appearance(part.kind, value, style, context)
            changes = {"color": rgba[:3], "opacity": rgba[3] if part.kind == "mask" else 1.}
            if part.kind == "mask" and hasattr(part, "roughness"):
                changes["roughness"] = (MASK_ROUGHNESS.get(str(value), .45)
                                        if style == "realistic" else None)
            # KiCad builds silk and paste materials from RGB only: always opaque.
            parts.append(replace(part, **changes))
        elif part.kind in ("copper", "barrel", "via_patch"):
            # A capped-via patch is the same plated metal, but the plated-over
            # fill is a satin disc (real POFV caps show a faint circle). The
            # optional inspection contrast is applied by the viewer.
            roughness = (min(.6, plated_roughness + .2) if part.kind == "via_patch" and style == "realistic"
                         else plated_roughness)
            parts.append(replace(part, color=plated_color, metallic=1., roughness=roughness))
        else:
            parts.append(part)
    scene.parts = parts
    return scene
