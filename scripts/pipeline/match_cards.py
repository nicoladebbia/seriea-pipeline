"""Match cards for Telegram: a goal, half time and full time as a picture.

The look is the dashboard's (Notturna, ``docs/redesign/foundation.md``): a
night-match poster split in the two clubs' kit colours, a floodlight from the
top, the night coming up from the bottom, each crest on its cream plate, the
score as the hero number in Big Shoulders Display, everything else in Manrope.

A card is a pure function of its payload: ``render(card)`` opens no site and
reads no file but the two fonts. Crests and the scorer's cut-out are handed in
as bytes by the caller (``scripts.data.live_cards``, from its on-disk caches);
one that is missing or cannot be decoded is drawn without (the club's initial
on the plate, no figure), never an error: a card is not held back for a
picture.

A phone shows these 1280 px at about a third of their size, so nothing on a
card is set under 26 px and text is measured before it is drawn: a line that
does not fit is set smaller, then cut with an ellipsis.
"""

from __future__ import annotations

import colorsys
import io
import logging
import math
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 1280, 800
_SS = 2  # drawn at twice the size and reduced: clean edges on the seam, the plates and the type

_FONT_DIR = Path(__file__).resolve().parents[2] / "web" / "static" / "fonts"
# The dashboard's two families. Each is two files, as Google Fonts cuts them: the
# latin subset the pages load, and latin-ext (c with an acute, s with a caron,
# l with a stroke: Vlahović, Pašalić, Zieliński), which the pages do not need
# and a card does: Pillow has no fallback of its own and draws an empty box.
_FONT_FILES = {
    "display": ("big-shoulders-display.woff2", "big-shoulders-display-latin-ext.woff2"),
    "text": ("manrope.woff2", "manrope-latin-ext.woff2"),
}

# notturna.css tokens
NIGHT = (12, 20, 17)
FLOOD = (236, 232, 218)
FLOOD_2 = (201, 198, 184)
MIST = (142, 156, 147)
SODIUM = (242, 169, 59)
PLATE_HI, PLATE_LO = (251, 248, 238), (217, 212, 194)
PLATE_INK = (51, 64, 58)
KIT_FALLBACK = (42, 58, 51)

_SEAM_LEAN = math.tan(math.radians(22))  # the dashboard poster's 112deg split


# ---------------------------------------------------------------------------
# Payloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Club:
    """One side of a card. ``color`` is the kit colour as the feed writes it
    ("4c1d84" or "#4c1d84"; blank when none is on file), ``crest`` the crest
    image's bytes."""

    name: str
    color: str = ""
    crest: bytes | None = None


@dataclass(frozen=True)
class GoalCard:
    """A goal. ``scoring_side`` is the side the goal counts for ("home" /
    "away"): for an own goal that is not the scorer's club. ``minute`` is the
    feed's own clock ("90'+3'"). ``photo`` is the scorer's cut-out on a
    transparent ground; an own goal is drawn without one whatever is handed
    in."""

    home: Club
    away: Club
    home_score: int
    away_score: int
    scoring_side: str
    minute: str
    scorer: str
    how: str = ""
    assist: str = ""
    own_goal: bool = False
    photo: bytes | None = None


@dataclass(frozen=True)
class ScoreCard:
    """Half time or full time. ``scorers`` are lines already written ("Pellegrino
    12', 45'+2'"); ``stats`` are (label, home, away) rows, only the ones the feed
    gave: a row nobody measured is not in the tuple, and never a 0."""

    kind: str  # "half_time" | "full_time"
    home: Club
    away: Club
    home_score: int
    away_score: int
    home_scorers: tuple[str, ...] = ()
    away_scorers: tuple[str, ...] = ()
    stats: tuple[tuple[str, str, str], ...] = ()


# ---------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _fonts(family: str, px: int, weight: int) -> tuple[ImageFont.FreeTypeFont, ...]:
    out = []
    for name in _FONT_FILES[family]:
        font = ImageFont.truetype(str(_FONT_DIR / name), px)
        font.set_variation_by_axes([weight])
        out.append(font)
    return tuple(out)


@lru_cache(maxsize=4096)
def _font_index(family: str, ch: str) -> int:
    """Which of the family's files draws this character: 0, 1, or -1 for none.
    A font with no glyph draws its "not defined" box: the same mask as for a
    code point no font has."""
    if ch.isspace():
        return 0
    for i, font in enumerate(_fonts(family, 40, 700)):
        missing, mask = font.getmask("￿"), font.getmask(ch)
        if mask.size != missing.size or bytes(mask) != bytes(missing):
            return i
    return -1


def _drawable(family: str, text: str) -> str:
    """The text with every character one of the family's files can draw: a
    letter neither has goes to its base letter (NFKD), else is left out."""
    out = []
    for ch in text:
        if _font_index(family, ch) >= 0:
            out.append(ch)
            continue
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        out.extend(c for c in base if _font_index(family, c) >= 0)
    return "".join(out)


class _Face:
    """A family at one size and weight, drawn at the supersampled scale."""

    def __init__(self, family: str, px: float, weight: int):
        self.family = family
        self.px = px
        self.fonts = _fonts(family, max(1, int(round(px * _SS))), weight)

    def _runs(self, text: str) -> list[tuple[ImageFont.FreeTypeFont, str]]:
        runs: list[tuple[int, str]] = []
        for ch in _drawable(self.family, text):
            i = max(_font_index(self.family, ch), 0)
            if runs and runs[-1][0] == i:
                runs[-1] = (i, runs[-1][1] + ch)
            else:
                runs.append((i, ch))
        return [(self.fonts[i], part) for i, part in runs]

    def width(self, text: str, tracking: float = 0.0) -> float:
        """Advance width in supersampled pixels. ``tracking`` is in em."""
        total = 0.0
        count = 0
        for font, part in self._runs(text):
            if tracking:
                total += sum(font.getlength(ch) for ch in part)
            else:
                total += font.getlength(part)
            count += len(part)
        return total + tracking * self.px * _SS * max(count - 1, 0)

    def draw(
        self,
        draw: ImageDraw.ImageDraw,
        x: float,
        baseline: float,
        text: str,
        fill: tuple[int, ...],
        tracking: float = 0.0,
    ) -> float:
        """Left-aligned on the baseline; returns the x the text ends at."""
        gap = tracking * self.px * _SS
        for font, part in self._runs(text):
            if tracking:
                for ch in part:
                    draw.text((x, baseline), ch, font=font, fill=fill, anchor="ls")
                    x += font.getlength(ch) + gap
            else:
                draw.text((x, baseline), part, font=font, fill=fill, anchor="ls")
                x += font.getlength(part)
        return x - gap if tracking else x


def _fit(
    family: str, weight: int, text: str, max_width: float, sizes: tuple[float, ...], tracking: float = 0.0
) -> tuple[_Face, str]:
    """The largest of ``sizes`` the text fits ``max_width`` at; at the smallest
    it is cut with an ellipsis. ``max_width`` is in card pixels."""
    limit = max_width * _SS
    face = _Face(family, sizes[-1], weight)
    for px in sizes:
        face = _Face(family, px, weight)
        if face.width(text, tracking) <= limit:
            return face, text
    cut = text
    while len(cut) > 1 and face.width(cut.rstrip() + "…", tracking) > limit:
        cut = cut[:-1]
    return face, cut.rstrip() + "…"


def _wrap(face: _Face, text: str, max_width: float, max_lines: int) -> list[str]:
    """Greedy word wrap; the last line allowed takes the ellipsis."""
    limit = max_width * _SS
    lines: list[str] = []
    line = ""
    words = text.split()
    for i, word in enumerate(words):
        trial = f"{line} {word}".strip()
        if not line or face.width(trial) <= limit:
            line = trial
            continue
        lines.append(line)
        line = word
        if len(lines) == max_lines - 1:
            line = " ".join(words[i:])
            break
    lines.append(line)
    if len(lines) == 2 and face.width(lines[1]) <= limit:
        # two lines of about one length, never a long one over two orphaned words
        both = " ".join(lines).split()
        splits = [(" ".join(both[:k]), " ".join(both[k:])) for k in range(1, len(both))]
        fitting = [(a, b) for a, b in splits if max(face.width(a), face.width(b)) <= limit]
        if fitting:
            first, second = min(fitting, key=lambda pair: abs(face.width(pair[0]) - face.width(pair[1])))
            lines = [first, second]
    last = lines[-1]
    if face.width(last) > limit:
        while len(last) > 1 and face.width(last.rstrip() + "…") > limit:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines


# ---------------------------------------------------------------------------
# Colour and images
# ---------------------------------------------------------------------------


def _rgb(color: str) -> tuple[int, int, int] | None:
    value = (color or "").strip().lstrip("#")
    if len(value) != 6:
        return None
    try:
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    except ValueError:
        return None


def _luminance(rgb: tuple[int, int, int]) -> float:
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255


def kit_colour(color: str) -> tuple[int, int, int]:
    """The kit colour as the poster's ground.

    A near-black kit is lifted to charcoal so the floodlight has something to
    fall on (the dashboard's ``N.kit``: Juventus, Venezia, Udinese). A light
    one is brought down until the cream type stands on it; a yellow brought
    down is olive, so a yellow kit (Lecce, Frosinone) is turned to gold first,
    which is what a yellow shirt is under floodlights."""
    rgb = _rgb(color)
    if rgb is None:
        return KIT_FALLBACK
    lum = _luminance(rgb)
    if lum < 0.12:
        k = 0.12 / max(lum, 0.001)
        return (
            min(255, int(round(rgb[0] * k + 34))),
            min(255, int(round(rgb[1] * k + 36))),
            min(255, int(round(rgb[2] * k + 40))),
        )
    hue, sat, val = colorsys.rgb_to_hsv(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)
    cap = 0.44
    if sat > 0.5 and 40 / 360 <= hue <= 75 / 360:
        cap = 0.50
        red, green, blue = colorsys.hsv_to_rgb(43 / 360, sat, val)
        rgb = (int(round(red * 255)), int(round(green * 255)), int(round(blue * 255)))
        lum = _luminance(rgb)
    if lum > cap:
        k = cap / lum
        rgb = (int(round(rgb[0] * k)), int(round(rgb[1] * k)), int(round(rgb[2] * k)))
    return rgb


def _decode(data: bytes | None, what: str) -> Image.Image | None:
    if not data:
        return None
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGBA")
    except (OSError, ValueError, SyntaxError) as exc:
        log.warning("A match card is drawn without its %s: the image does not decode (%s)", what, exc)
        return None


def _s(value: float) -> int:
    return int(round(value * _SS))


def _vertical_ramp(height: int, stops: list[tuple[float, float]]) -> np.ndarray:
    """A column of values through (position 0..1, value) stops."""
    ys = np.linspace(0.0, 1.0, height)
    return np.interp(ys, [p for p, _ in stops], [v for _, v in stops])


def _ground(home: tuple[int, int, int], away: tuple[int, int, int], seam_x: float) -> Image.Image:
    """The poster: two kit colours split on the lean of the dashboard's poster,
    a floodlight from the top, the night from the bottom."""
    w, h = _s(WIDTH), _s(HEIGHT)
    lean = _SEAM_LEAN * h / 2
    cx = _s(seam_x)
    base = Image.new("RGB", (w, h), away)
    draw = ImageDraw.Draw(base)
    draw.polygon([(0, 0), (cx + lean, 0), (cx - lean, h), (0, h)], fill=home)
    # the chalk line down the seam: two kits of one colour are still two halves
    draw.line(
        [(cx + lean, 0), (cx - lean, h)], fill=tuple(int(c * 0.55 + f * 0.45) for c, f in zip(away, FLOOD)), width=_s(2)
    )

    # floodlight: an ellipse of warm light from the top centre (60% x 70% of the card)
    gw, gh = 320, 200
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    dist = np.sqrt(((xx / gw - 0.5) / 0.60) ** 2 + ((yy / gh) / 0.70) ** 2)
    light = np.clip(1.0 - dist / 0.62, 0.0, 1.0) ** 1.4 * 0.24
    light_img = Image.fromarray((light * 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC)
    base = Image.composite(Image.new("RGB", (w, h), (255, 250, 230)), base, light_img)

    # the night: 14% at the top, most of the way by the lower third
    dark = _vertical_ramp(h, [(0.0, 0.14), (0.30, 0.30), (0.56, 0.80), (0.80, 0.95), (1.0, 0.97)])
    dark_img = Image.fromarray(np.repeat((dark * 255).astype(np.uint8)[:, None], 8, axis=1), "L").resize((w, h))
    base = Image.composite(Image.new("RGB", (w, h), NIGHT), base, dark_img)

    # a vignette, so the corners fall away
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    edge = np.sqrt(((xx / gw - 0.5) / 0.72) ** 2 + ((yy / gh - 0.5) / 0.80) ** 2)
    vignette = np.clip(edge - 0.55, 0.0, 1.0) * 0.55
    vignette_img = Image.fromarray((np.clip(vignette, 0, 1) * 255).astype(np.uint8), "L").resize(
        (w, h), Image.Resampling.BICUBIC
    )
    return Image.composite(Image.new("RGB", (w, h), (4, 8, 7)), base, vignette_img)


def _grain(image: Image.Image) -> Image.Image:
    """Film grain at the final size (the dashboard's .t-grain). The noise is
    the same on every card: a card is the same bytes for the same payload."""
    rng = np.random.default_rng(1908)
    noise = rng.normal(0.0, 1.0, (image.height, image.width)).astype(np.float32)
    pixels = np.asarray(image, dtype=np.float32)
    weight = 5.6 - 2.6 * (pixels.mean(axis=2) / 255.0)  # least on the plates and the type
    out = np.clip(pixels + (noise * weight)[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def _shadow(
    canvas: Image.Image, mask: Image.Image, blur: float, opacity: float, offset: tuple[float, float] = (0, 0)
) -> None:
    """Lay a soft black shadow of ``mask`` (L, card-sized) under what comes next."""
    soft = mask.filter(ImageFilter.GaussianBlur(_s(blur)))
    if offset != (0, 0):
        soft = ImageChops.offset(soft, _s(offset[0]), _s(offset[1]))
    soft = soft.point(lambda v: int(v * opacity))
    canvas.paste((0, 0, 0), (0, 0), soft)


def _plate(canvas: Image.Image, club: Club, cx: float, cy: float, size: float) -> None:
    """The cream plate with the crest on it, as on the dashboard (.n-plate)."""
    d = _s(size)
    left, top = _s(cx) - d // 2, _s(cy) - d // 2
    disc = Image.new("L", (d, d), 0)
    ImageDraw.Draw(disc).ellipse((0, 0, d - 1, d - 1), fill=255)

    shadow = Image.new("L", canvas.size, 0)
    shadow.paste(disc, (left, top))
    _shadow(canvas, shadow, blur=size * 0.14, opacity=0.50, offset=(0, size * 0.10))

    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    dist = np.clip(np.sqrt((xx / d - 0.5) ** 2 + (yy / d - 0.35) ** 2) / 0.72, 0, 1)[:, :, None]
    fill = np.asarray(PLATE_HI, np.float32) * (1 - dist) + np.asarray(PLATE_LO, np.float32) * dist
    canvas.paste(Image.fromarray(fill.astype(np.uint8), "RGB"), (left, top), disc)
    ring = ImageDraw.Draw(canvas, "RGBA")
    ring.ellipse(
        (left - _s(size * 0.03), top - _s(size * 0.03), left + d + _s(size * 0.03), top + d + _s(size * 0.03)),
        outline=(*FLOOD, 30),
        width=max(1, _s(size * 0.03)),
    )

    crest = _decode(club.crest, f"crest of {club.name}")
    if crest is not None and crest.getchannel("A").getbbox():
        crest = crest.crop(crest.getchannel("A").getbbox())
        box = d * 0.66
        scale = min(box / crest.width, box / crest.height)
        crest = crest.resize(
            (max(1, int(crest.width * scale)), max(1, int(crest.height * scale))), Image.Resampling.LANCZOS
        )
        canvas.paste(crest, (left + (d - crest.width) // 2, top + (d - crest.height) // 2), crest)
        return
    initial = (_drawable("display", club.name.strip()[:1]) or "?").upper()
    face = _Face("display", size * 0.46, 900)
    draw = ImageDraw.Draw(canvas)
    face.draw(draw, _s(cx) - face.width(initial) / 2, _s(cy) + _s(size * 0.165), initial, PLATE_INK)


def _club_name(
    draw: ImageDraw.ImageDraw, club: Club, cx: float, baseline: float, max_width: float, sizes: tuple[float, ...]
) -> None:
    face, text = _fit("display", 800, club.name.upper(), max_width, sizes, tracking=0.02)
    face.draw(draw, _s(cx) - face.width(text, 0.02) / 2, _s(baseline), text, FLOOD, tracking=0.02)


def _score(
    canvas: Image.Image,
    home: int,
    away: int,
    cx: float,
    baseline: float,
    px: float,
    max_width: float,
    lit: str = "both",
) -> None:
    """The hero number. ``lit`` is the side whose number is at full strength
    ("home" / "away" / "both"): on a goal card, the side that scored."""
    left_text, right_text = str(home), str(away)
    while px > 80:
        face = _Face("display", px, 900)
        dash_w, gap = px * 0.13 * _SS, px * 0.13 * _SS
        total = face.width(left_text) + face.width(right_text) + dash_w + 2 * gap
        if total <= max_width * _SS:
            break
        px -= 10
    x0 = _s(cx) - total / 2
    y = _s(baseline)
    right_x = x0 + face.width(left_text) + 2 * gap + dash_w

    mask = Image.new("L", canvas.size, 0)
    mdraw = ImageDraw.Draw(mask)
    face.draw(mdraw, x0, y, left_text, (255,))
    face.draw(mdraw, right_x, y, right_text, (255,))
    _shadow(canvas, mask, blur=px * 0.07, opacity=0.55, offset=(0, px * 0.03))

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(layer)
    dim = (*FLOOD, 120)
    face.draw(ldraw, x0, y, left_text, (*FLOOD, 255) if lit in ("home", "both") else dim)
    face.draw(ldraw, right_x, y, right_text, (*FLOOD, 255) if lit in ("away", "both") else dim)
    dash_x = x0 + face.width(left_text) + gap
    dash_y = y - px * 0.31 * _SS
    ldraw.rectangle((dash_x, dash_y - px * 0.020 * _SS, dash_x + dash_w, dash_y + px * 0.020 * _SS), fill=(*FLOOD, 120))
    canvas.paste(layer, (0, 0), layer)


def _pill(
    canvas: Image.Image,
    label: str,
    x: float,
    cy: float,
    height: float,
    fill: tuple[int, int, int],
    ink: tuple[int, int, int],
) -> float:
    """A solid pill with a small-caps label; returns its right edge (card px)."""
    face = _Face("text", height * 0.50, 800)
    text_w = face.width(label, 0.14)
    pad = height * 0.52
    width = text_w / _SS + 2 * pad
    lift = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(lift).rounded_rectangle(
        (_s(x), _s(cy - height / 2), _s(x + width), _s(cy + height / 2)), radius=_s(height / 2), fill=255
    )
    _shadow(canvas, lift, blur=height * 0.20, opacity=0.38, offset=(0, height * 0.10))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (_s(x), _s(cy - height / 2), _s(x + width), _s(cy + height / 2)), radius=_s(height / 2), fill=fill
    )
    face.draw(draw, _s(x + pad), _s(cy + height * 0.185), label, ink, tracking=0.14)
    return x + width


def _pill_width(label: str, height: float) -> float:
    return _Face("text", height * 0.50, 800).width(label, 0.14) / _SS + 2 * height * 0.52


def _head(canvas: Image.Image, label: str, minute: str, cx: float, cy: float, height: float) -> None:
    """What happened and when, as one capsule centred on ``cx``: the tag in
    sodium and the feed's own clock on a strip of night beside it. The seam
    runs under the capsule wherever it falls; bare type beside the tag ended
    on the seam on every other card and read as cut off."""
    tag_w = _pill_width(label, height)
    if not minute:
        _pill(canvas, label, cx - tag_w / 2, cy, height, SODIUM, NIGHT)
        return
    face = _Face("display", height * 0.84, 800)
    lead, tail = height * 0.30, height * 0.46
    width = tag_w + lead + face.width(minute) / _SS + tail
    x = cx - width / 2
    box = (_s(x), _s(cy - height / 2), _s(x + width), _s(cy + height / 2))
    lift = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(lift).rounded_rectangle(box, radius=_s(height / 2), fill=255)
    _shadow(canvas, lift, blur=height * 0.22, opacity=0.45, offset=(0, height * 0.10))
    strip = ImageDraw.Draw(canvas, "RGBA")
    strip.rounded_rectangle(box, radius=_s(height / 2), fill=(*NIGHT, 232), outline=(*FLOOD, 46), width=_s(1.5))
    edge = _pill(canvas, label, x, cy, height, SODIUM, NIGHT)
    face.draw(ImageDraw.Draw(canvas), _s(edge + lead), _s(cy + face.px * 0.345), minute, FLOOD)


def _figure(canvas: Image.Image, photo: Image.Image, on_left: bool, max_w: float, max_h: float) -> None:
    """The scorer's cut-out, standing on the bottom edge of his club's side,
    lit from above and going into the night at the waist. A wide pose (both
    arms out) runs off the outer edge sooner than into the score."""
    box = photo.getchannel("A").getbbox()
    if not box:
        return
    photo = photo.crop(box)
    scale = min(_s(max_h) / photo.height, _s(max_w) / photo.width)
    photo = photo.resize(
        (max(1, int(photo.width * scale)), max(1, int(photo.height * scale))), Image.Resampling.LANCZOS
    )
    centre = min(_s(226), _s(484) - photo.width // 2)
    left = centre - photo.width // 2 if on_left else canvas.width - centre - photo.width // 2
    top = canvas.height - photo.height

    alpha = photo.getchannel("A")
    # a rim of floodlight behind him, so a purple shirt stands off a purple ground
    halo = Image.new("L", canvas.size, 0)
    halo.paste(alpha, (left, top))
    halo = halo.filter(ImageFilter.GaussianBlur(_s(46))).point(lambda v: int(v * 0.20))
    canvas.paste((255, 250, 230), (0, 0), halo)

    # the night takes the lower third of the figure
    ramp = _vertical_ramp(photo.height, [(0.0, 0.0), (0.58, 0.0), (0.86, 0.62), (1.0, 0.90)])
    veil = Image.fromarray(np.repeat((ramp * 255).astype(np.uint8)[:, None], photo.width, axis=1), "L")
    body = Image.composite(Image.new("RGB", photo.size, NIGHT), photo.convert("RGB"), veil)
    canvas.paste(body, (left, top), alpha)


def _finish(canvas: Image.Image, fmt: str) -> bytes:
    final = _grain(canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    out = io.BytesIO()
    if fmt.upper() == "PNG":
        final.save(out, "PNG", optimize=True)
    else:
        final.save(out, "JPEG", quality=90, subsampling=0, optimize=True)
    return out.getvalue()


# ---------------------------------------------------------------------------
# The goal
# ---------------------------------------------------------------------------


def _render_goal(card: GoalCard) -> Image.Image:
    home_scored = card.scoring_side != "away"
    photo = None if card.own_goal else _decode(card.photo, f"picture of {card.scorer}")

    # With a figure the card is his: he stands on his club's side and the block
    # with the score moves to the other, taking the seam with it, so the side
    # that scored holds two thirds of the poster. Without one the poster is even
    # and everything on it is a size larger.
    if photo is not None:
        cx = 868.0 if home_scored else WIDTH - 868.0
        block_w, plate, digits, row_y = 752.0, 150.0, 246.0, 256.0
        name_gap, name_w = 50.0, plate + 70
        name_sizes: tuple[float, ...] = (33.0, 29.0, 26.0)
        scorer_sizes, how_px, assist_px = (94.0, 82.0, 70.0, 60.0, 52.0), 36.0, 32.0
    else:
        cx = WIDTH / 2
        block_w, plate, digits, row_y = 1124.0, 214.0, 308.0, 268.0
        name_gap, name_w = 60.0, plate + 150
        name_sizes = (44.0, 38.0, 32.0, 26.0)
        scorer_sizes, how_px, assist_px = (104.0, 92.0, 80.0, 68.0, 58.0), 38.0, 34.0

    canvas = _ground(kit_colour(card.home.color), kit_colour(card.away.color), cx)
    if photo is not None:
        _figure(canvas, photo, home_scored, max_w=548, max_h=742)
    draw = ImageDraw.Draw(canvas)

    # the head: what happened and when, on the feed's own clock
    _head(canvas, "OWN GOAL" if card.own_goal else "GOAL", card.minute.strip(), cx, 74, 58.0)

    # the score between the two plates
    reach = block_w / 2 - plate / 2
    # a club's name is centred under its plate and never nearer a side than this
    name_w = min(name_w, 2 * (min(cx - reach, WIDTH - (cx + reach)) - 30))
    _plate(canvas, card.home, cx - reach, row_y, plate)
    _plate(canvas, card.away, cx + reach, row_y, plate)
    _score(
        canvas,
        card.home_score,
        card.away_score,
        cx,
        row_y + digits * 0.355,
        digits,
        max_width=block_w - 2 * plate - 96,
        lit="home" if home_scored else "away",
    )
    draw = ImageDraw.Draw(canvas)
    name_y = row_y + plate / 2 + name_gap
    _club_name(draw, card.home, cx - reach, name_y, name_w, name_sizes)
    _club_name(draw, card.away, cx + reach, name_y, name_w, name_sizes)

    # who, how, and who made it
    text_w = block_w - 24
    top = name_y + 44
    draw.line((_s(cx - 44), _s(top), _s(cx + 44), _s(top)), fill=SODIUM, width=_s(3))
    scorer_face, scorer = _fit("display", 800, card.scorer.upper(), text_w, scorer_sizes, tracking=0.01)
    y = top + 36 + scorer_face.px * 0.74
    scorer_face.draw(draw, _s(cx) - scorer_face.width(scorer, 0.01) / 2, _s(y), scorer, FLOOD, tracking=0.01)
    # Under an own goal's man, his club: the tag above already says what it
    # was, and the number that is lit is the other side's.
    how = card.how
    if card.own_goal and how.strip().lower() in ("", "own goal"):
        how = (card.away if home_scored else card.home).name
    if how:
        how_face = _Face("text", how_px, 600)
        if how_face.width(how) > text_w * _SS:
            how_face = _Face("text", how_px - 5, 600)
        for line in _wrap(how_face, how, text_w, 2):
            y += how_face.px * 1.42
            how_face.draw(draw, _s(cx) - how_face.width(line) / 2, _s(y), line, FLOOD_2)
    if card.assist:
        y += assist_px * 1.9
        tag = _Face("text", assist_px * 0.75, 800)
        tag_w = tag.width("ASSIST", 0.16)
        face, text = _fit(
            "text", 700, card.assist, text_w - tag_w / _SS - 18, (assist_px, assist_px - 3, assist_px - 6)
        )
        x0 = _s(cx) - (tag_w + _s(18) + face.width(text)) / 2
        end = tag.draw(draw, x0, _s(y - 1), "ASSIST", MIST, tracking=0.16)
        face.draw(draw, end + _s(18), _s(y), text, FLOOD)
    return canvas


# ---------------------------------------------------------------------------
# Half time, full time
# ---------------------------------------------------------------------------

_KIND_LABEL = {"half_time": "HALF TIME", "full_time": "FULL TIME"}


def _scorer_lines(
    draw: ImageDraw.ImageDraw, lines: tuple[str, ...], cx: float, top: float, width: float, bottom: float
) -> None:
    if not lines:
        return
    room = bottom - top
    for px, gap in ((30.0, 44.0), (27.0, 39.0), (26.0, 35.0)):
        face = _Face("text", px, 600)
        laid: list[str] = []
        for line in lines:
            laid.extend(_wrap(face, line, width, 2))
        if len(laid) * gap <= room:
            break
    keep = max(1, int(room // gap))
    if len(laid) > keep:
        laid = laid[: keep - 1] + [f"and {len(laid) - keep + 1} more"]
    y = top + px
    for line in laid:
        face.draw(draw, _s(cx) - face.width(line) / 2, _s(y), line, FLOOD_2)
        y += gap


def _stats_table(
    canvas: Image.Image, stats: tuple[tuple[str, str, str], ...], cx: float, top: float, width: float, bottom: float
) -> None:
    if not stats:
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    row = min(58.0, (bottom - top) / len(stats))
    value_face = _Face("display", min(44.0, row * 0.80), 800)
    label_face = _Face("text", min(24.0, row * 0.44), 700)
    y = top
    for i, (label, home, away) in enumerate(stats):
        if i:
            draw.line((_s(cx - width / 2), _s(y), _s(cx + width / 2), _s(y)), fill=(*FLOOD, 28), width=_s(1))
        baseline = y + row * 0.5 + value_face.px * 0.33
        text = label.upper()
        value_face.draw(draw, _s(cx - width / 2 + 6), _s(baseline), home, FLOOD)
        value_face.draw(draw, _s(cx + width / 2 - 6) - value_face.width(away), _s(baseline), away, FLOOD)
        label_face.draw(
            draw,
            _s(cx) - label_face.width(text, 0.14) / 2,
            _s(baseline - value_face.px * 0.10),
            text,
            MIST,
            tracking=0.14,
        )
        y += row


def _render_score(card: ScoreCard) -> Image.Image:
    cx = WIDTH / 2
    canvas = _ground(kit_colour(card.home.color), kit_colour(card.away.color), cx)
    label = _KIND_LABEL.get(card.kind, card.kind.replace("_", " ").upper())
    pill_h = 50.0
    _pill(canvas, label, cx - _pill_width(label, pill_h) / 2, 72, pill_h, SODIUM, NIGHT)

    plate, reach, row_y, digits = 196.0, 432.0, 232.0, 290.0
    _plate(canvas, card.home, cx - reach, row_y, plate)
    _plate(canvas, card.away, cx + reach, row_y, plate)
    _score(canvas, card.home_score, card.away_score, cx, row_y + digits * 0.355, digits, max_width=520)
    draw = ImageDraw.Draw(canvas)
    name_y = row_y + plate / 2 + 56
    _club_name(draw, card.home, cx - reach, name_y, 350, (42.0, 36.0, 30.0, 26.0))
    _club_name(draw, card.away, cx + reach, name_y, 350, (42.0, 36.0, 30.0, 26.0))

    low = name_y + 34
    _scorer_lines(draw, card.home_scorers, cx - reach, low, 352, HEIGHT - 34)
    _scorer_lines(draw, card.away_scorers, cx + reach, low, 352, HEIGHT - 34)
    _stats_table(canvas, card.stats, cx, low + 16, 420, HEIGHT - 36)
    return canvas


def render(card: GoalCard | ScoreCard, fmt: str = "JPEG") -> bytes:
    """The card as image bytes, 1280 x 800 (``fmt``: "JPEG" or "PNG")."""
    canvas = _render_goal(card) if isinstance(card, GoalCard) else _render_score(card)
    return _finish(canvas, fmt)
