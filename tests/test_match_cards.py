"""The picture cards (``scripts/pipeline/match_cards.py``): goal, half time, full time.

``render`` is a pure function of its payload: the images are handed in as
bytes, nothing is fetched (the suite's network guard would fail the test), and
the same payload gives the same bytes. What must hold for every card: it is
1280 x 800 whatever it is handed, and no input (a name of three long words, a
4-3, a white kit beside a black one, a crest or a picture that is missing or
is not an image) leaves it undrawn or pushes type off the poster.

Most cards here are drawn at the card's own size (``_SS`` 1, four times
faster); the layout is computed in card pixels and is the same at both scales.
The cards a person looks at are drawn at twice the size and reduced: the tests
marked "as sent" do that.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.pipeline import match_cards as mc

LONG_MAN = "Romano Floriani Mussolini"
SERIE_A_NAMES = (
    "Dušan Vlahović",
    "Mario Pašalić",
    "Kenan Yıldız",
    "Hakan Çalhanoğlu",
    "Piotr Zieliński",
    "Rasmus Højlund",
    "Álex Jiménez",
    "Christ Inao Oulaï",
    "Farès Ghedjemis",
    "Matías Soulé",
    "Łukasz Skorupski",
    "Marin Šutalo",
)


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


@pytest.fixture(scope="module")
def crest() -> bytes:
    """A stand-in crest: a small shield on a transparent ground."""
    image = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    ImageDraw.Draw(image).polygon([(6, 4), (42, 4), (42, 28), (24, 44), (6, 28)], fill=(180, 30, 40, 255))
    return _png(image)


@pytest.fixture(scope="module")
def cutout() -> bytes:
    """A stand-in player: a figure with both arms out on a transparent ground."""
    image = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((48, 8, 72, 32), fill=(224, 172, 140, 255))
    draw.rectangle((40, 32, 80, 120), fill=(90, 40, 150, 255))
    draw.rectangle((4, 40, 116, 52), fill=(90, 40, 150, 255))
    return _png(image)


@pytest.fixture
def quick(monkeypatch):
    """Draw at the card's own size."""
    monkeypatch.setattr(mc, "_SS", 1)


def _opened(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def _goal(crest=None, photo=None, **changes) -> mc.GoalCard:
    card = {
        "home": mc.Club("Fiorentina", "4c1d84", crest),
        "away": mc.Club("Cagliari", "#002350", crest),
        "home_score": 1,
        "away_score": 1,
        "scoring_side": "home",
        "minute": "39'",
        "scorer": "Mateo Pellegrino",
        "how": "Header from the centre of the box",
        "assist": "Álex Jiménez (cross)",
        "photo": photo,
    }
    return mc.GoalCard(**{**card, **changes})


def _score(kind="full_time", crest=None, **changes) -> mc.ScoreCard:
    card = {
        "kind": kind,
        "home": mc.Club("Sassuolo", "00a850", crest),
        "away": mc.Club("Lazio", "87d8f7", crest),
        "home_score": 2,
        "away_score": 6,
        "home_scorers": ("Josip Šutalo 7' (OG)", "Sebastiano Esposito 43'"),
        "away_scorers": ("Kenneth Taylor 2'", "Gustav Isaksen 13'", "Mattia Zaccagni 45'+1' (pen)"),
        "stats": (("Shots", "9", "16"), ("On target", "1", "8"), ("Possession", "42%", "58%"), ("Corners", "2", "1")),
    }
    return mc.ScoreCard(**{**card, **changes})


def _type_on_the_edge(image: Image.Image, margin: int = 10) -> int:
    """How many pixels of the outer ``margin`` are as bright as the type
    (cream on a dark poster): type that ran off a side shows here."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    bright = pixels.min(axis=2) > 170
    return int(
        bright[:, :margin].sum() + bright[:, -margin:].sum() + bright[:margin, :].sum() + bright[-margin:, :].sum()
    )


# ---------------------------------------------------------------- every variant, as sent


@pytest.mark.parametrize("fmt, magic", [("JPEG", b"\xff\xd8\xff"), ("PNG", b"\x89PNG")])
def test_a_goal_card_as_sent_is_1280_by_800(crest, cutout, fmt, magic):
    data = mc.render(_goal(crest, cutout), fmt=fmt)
    assert data.startswith(magic)
    image = _opened(data)
    assert image.size == (mc.WIDTH, mc.HEIGHT) == (1280, 800)
    assert len(data) < 5_000_000  # Telegram takes a photo up to 10 MB; a card is a few hundred kB


@pytest.mark.parametrize("kind", ["half_time", "full_time"])
def test_a_score_card_as_sent_is_1280_by_800(crest, kind):
    image = _opened(mc.render(_score(kind, crest)))
    assert image.size == (1280, 800) and image.mode == "RGB"


def test_the_same_payload_is_the_same_bytes(crest, cutout, quick):
    """An edit of a card sends the picture again: it must be the same picture."""
    assert mc.render(_goal(crest, cutout)) == mc.render(_goal(crest, cutout))
    assert mc.render(_score("half_time", crest)) == mc.render(_score("half_time", crest))


# ---------------------------------------------------------------- what a card is handed


def test_a_card_is_drawn_without_a_crest_or_a_picture(quick):
    image = _opened(mc.render(_goal(crest=None, photo=None)))
    assert image.size == (1280, 800)
    # no crest: the plate carries the club's first letter, so the plates are not two blank discs
    with_letter = np.asarray(image.crop((80, 160, 300, 380)).convert("L"))
    assert with_letter.std() > 20


def test_bytes_that_are_not_an_image_are_a_missing_image_not_an_error(crest, quick, caplog):
    bad = b"<html>403 Forbidden</html>"
    assert mc.render(_goal(crest, photo=bad)) == mc.render(_goal(crest, photo=None))
    assert mc.render(_goal(crest=bad)) == mc.render(_goal(crest=None))
    assert mc.render(_score(crest=bad)) == mc.render(_score(crest=None))
    assert "does not decode" in caplog.text  # and it is said, not swallowed


def test_the_scorers_picture_changes_the_poster_and_stands_on_his_side(crest, cutout, quick):
    plain = _opened(mc.render(_goal(crest)))
    home = _opened(mc.render(_goal(crest, cutout, scoring_side="home")))
    away = _opened(mc.render(_goal(crest, cutout, scoring_side="away", home_score=1, away_score=2)))
    assert home.tobytes() != plain.tobytes()

    def purple(image: Image.Image, box) -> int:
        """Pixels of the stand-in figure's shirt in a region."""
        px = np.asarray(image.crop(box).convert("RGB"), dtype=np.int16)
        return int(((px[:, :, 2] > px[:, :, 1] + 40) & (px[:, :, 0] > px[:, :, 1] + 20) & (px[:, :, 2] > 110)).sum())

    left, right = (0, 150, 470, 560), (810, 150, 1280, 560)
    assert purple(home, left) > 5 * max(purple(away, left), 1)
    assert purple(away, right) > 5 * max(purple(home, right), 1)


def test_nobody_celebrates_an_own_goal(crest, cutout, quick):
    """The card of an own goal names the man and never shows his celebration."""
    own = {"own_goal": True, "how": "Own goal", "assist": "", "scorer": "Christian Kabasele"}
    assert mc.render(_goal(crest, cutout, **own)) == mc.render(_goal(crest, None, **own))


def test_the_side_that_scored_is_the_number_that_is_lit(crest, quick):
    home = _opened(mc.render(_goal(crest, scoring_side="home", home_score=2, away_score=2)))
    away = _opened(mc.render(_goal(crest, scoring_side="away", home_score=2, away_score=2)))

    def brightness(image: Image.Image, box) -> float:
        return float(np.asarray(image.crop(box).convert("L"), dtype=np.float32).mean())

    left_digit, right_digit = (440, 130, 620, 390), (660, 130, 840, 390)
    assert brightness(home, left_digit) > brightness(away, left_digit) + 8
    assert brightness(away, right_digit) > brightness(home, right_digit) + 8


# ---------------------------------------------------------------- nasty inputs

_NASTY_GOALS = {
    "three long words": {"scorer": LONG_MAN},
    "a 4-3": {"home_score": 4, "away_score": 3},
    "a 10-9": {"home_score": 10, "away_score": 9},
    "white beside black": {"home": mc.Club("Parma", "ffffff"), "away": mc.Club("Juventus", "000000")},
    "two kits of one colour": {"home": mc.Club("Inter", "0000ff"), "away": mc.Club("Napoli", "0000ff")},
    "no colour on file": {"home": mc.Club("Monza", ""), "away": mc.Club("Pisa", "not-a-colour")},
    "a yellow kit": {"home": mc.Club("Frosinone", "ffe100"), "away": mc.Club("Lecce", "#FFEE00")},
    "long club names": {
        "home": mc.Club("Borussia Mönchengladbach 1900", "111111"),
        "away": mc.Club("Wolverhampton Wanderers Football Club", "fdb913"),
    },
    "no club name": {"home": mc.Club("", "aa0000"), "away": mc.Club("  ", "0000aa")},
    "stoppage time": {"minute": "90'+12'"},
    "no minute": {"minute": ""},
    "nothing but the score": {"scorer": "", "how": "", "assist": "", "minute": ""},
    "a sentence for how": {
        "how": "Right-footed shot from a difficult angle on the left side of the six-yard box "
        "to the bottom right corner following a set piece situation after a long review",
        "assist": "Giovanni Di Lorenzo Battista Maria (headed pass after a short corner)",
    },
    "letters neither font has": {"scorer": "Хвича Кварацхелия 久保 建英 🙂", "assist": "😀"},
    "an own goal": {"own_goal": True, "how": "Own goal", "assist": "", "scoring_side": "away"},
    "an unknown side": {"scoring_side": "neither"},
}


@pytest.mark.parametrize("label", sorted(_NASTY_GOALS))
@pytest.mark.parametrize("with_photo", [False, True], ids=["no picture", "picture"])
def test_a_goal_card_survives(label, with_photo, crest, cutout, quick):
    card = _goal(crest, cutout if with_photo else None, **_NASTY_GOALS[label])
    image = _opened(mc.render(card))
    assert image.size == (1280, 800)
    if not with_photo:  # (a figure may run off its outer edge by design)
        assert _type_on_the_edge(image) == 0, f"type runs off the poster: {label}"


_NASTY_SCORES = {
    "0-0 and nothing else": {"home_score": 0, "away_score": 0, "home_scorers": (), "away_scorers": (), "stats": ()},
    "a 7-6": {"home_score": 7, "away_score": 6, "home_scorers": tuple(f"{LONG_MAN} {m}'" for m in range(3, 80, 11))},
    "nine scorers a side": {
        "home_scorers": tuple(f"{LONG_MAN} 45'+{i}' (pen)" for i in range(9)),
        "away_scorers": tuple(f"Scorer Number {i} 9{i}'" for i in range(9)),
    },
    "twelve stat rows": {"stats": tuple((f"Stat number {i}", str(i * 111), f"{i}%") for i in range(12))},
    "one stat row": {"stats": (("Possession", "50%", "50%"),)},
    "wide numbers": {"stats": (("Passes completed in the final third", "1234567", "7654321"),)},
    "white beside black": {"home": mc.Club("Parma", "ffffff"), "away": mc.Club("Juventus", "000000")},
    "an unknown kind": {"kind": "extra_time"},
    "long club names": {
        "home": mc.Club("Borussia Mönchengladbach 1900", "111111"),
        "away": mc.Club("Wolverhampton Wanderers Football Club", "fdb913"),
    },
}


@pytest.mark.parametrize("label", sorted(_NASTY_SCORES))
def test_a_score_card_survives(label, crest, quick):
    image = _opened(mc.render(_score(crest=crest, **_NASTY_SCORES[label])))
    assert image.size == (1280, 800)
    assert _type_on_the_edge(image) == 0, f"type runs off the poster: {label}"


# ---------------------------------------------------------------- type


def test_text_is_shrunk_and_then_cut_never_wider_than_its_room():
    sizes = (94.0, 82.0, 70.0, 60.0, 52.0)
    face, text = mc._fit("display", 800, "PIO ESPOSITO", 728, sizes)
    assert (face.px, text) == (94.0, "PIO ESPOSITO")  # a short name keeps the largest size
    face, text = mc._fit("display", 800, LONG_MAN.upper(), 728, sizes)
    assert face.px < 94.0 and text == LONG_MAN.upper()  # a long one is shrunk before it is cut
    assert face.width(text) <= 728 * mc._SS
    face, text = mc._fit("display", 800, (LONG_MAN + " ").upper() * 4, 728, sizes)
    assert face.px == 52.0 and text.endswith("…") and face.width(text) <= 728 * mc._SS


def test_a_wrapped_line_is_two_lines_of_about_one_length():
    face = mc._Face("text", 36, 600)
    how = "Right-footed shot from the centre of the box on a fast break"
    lines = mc._wrap(face, how, 728, 2)
    assert " ".join(lines) == how and len(lines) == 2
    assert all(face.width(line) <= 728 * mc._SS for line in lines)
    # never a long line over two orphaned words
    assert min(face.width(line) for line in lines) > 0.6 * max(face.width(line) for line in lines)
    assert mc._wrap(face, "Penalty", 728, 2) == ["Penalty"]
    cut = mc._wrap(face, how * 5, 728, 2)
    assert len(cut) == 2 and cut[-1].endswith("…") and all(face.width(line) <= 728 * mc._SS for line in cut)


@pytest.mark.parametrize("family", ["display", "text"])
def test_the_fonts_draw_the_leagues_names_whole(family):
    """The dashboard's own font files are the latin subset: without the
    latin-ext files beside them Vlahović came out as "Vlahovi" and a box."""
    for name in SERIE_A_NAMES:
        assert mc._drawable(family, name) == name, name
        assert mc._drawable(family, name.upper()) == name.upper(), name


def test_a_letter_no_font_has_goes_to_its_base_letter_or_is_left_out():
    assert mc._drawable("display", "Kvaratskhelia Хвича") == "Kvaratskhelia "
    assert mc._drawable("text", "goal 🙂") == "goal "


# ---------------------------------------------------------------- colour


def test_a_kit_colour_is_a_ground_the_cream_type_stands_on():
    for colour in ("ffffff", "#FFFFFF", "000000", "ffe100", "87d8f7", "4c1d84", "ff0000", "00ff00"):
        ground = mc.kit_colour(colour)
        assert all(0 <= channel <= 255 for channel in ground)
        assert mc._luminance(ground) <= 0.51, colour  # never brighter than the type can stand on
        assert mc._luminance(ground) >= 0.10, colour  # never a black hole the floodlight cannot find
    assert mc.kit_colour("") == mc.kit_colour("nonsense") == mc.KIT_FALLBACK
    # a white kit and a black kit are still two different halves
    assert mc.kit_colour("ffffff") != mc.kit_colour("000000")
    # a yellow kit is gold under floodlights, not olive
    red, green, blue = mc.kit_colour("ffe100")
    assert red > green > blue and red - blue > 80
