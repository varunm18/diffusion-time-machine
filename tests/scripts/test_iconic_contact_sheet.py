"""Unit tests for ``scripts/iconic/contact_sheet.py``, the contact sheets of old photos next to their modern match.

Covered: :func:`font` (DejaVu when found, PIL's default font otherwise), :func:`panel` (scaled to ``HEIGHT``, too-wide
images center-cropped to ``MAX_ASPECT``, grey images made RGB), :func:`label` (text drawn top-left, the bottom line
only when given), :func:`date_text` (year, decade, range), :func:`pair_image` (panel layout, the tags of each kind of
photo, shrinking a pair wider than the sheet), :func:`pack` (rows that break at ``SHEET_WIDTH``, white gaps),
:func:`sheets_for` (sorted by similarity, paged, stale sheets removed) and ``main``'s place selection.

Tiny synthetic images in ``tmp_path``; no data folder is read. Runs in the project's environment (``.venv``).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFont

from tests.helpers import REPO, load_script

if str(REPO / "scripts" / "iconic") not in sys.path:      # contact_sheet.py imports its sibling ``places``
    sys.path.insert(0, str(REPO / "scripts" / "iconic"))
cs = load_script("iconic/contact_sheet")
H = cs.HEIGHT


def save(path, size, color=(90, 120, 150), mode="RGB"):
    Image.new(mode, size, color if mode == "RGB" else 100).save(path)
    return path


def match_row(**overrides) -> pd.Series:
    row = {"image": "old.jpg", "match_image": "new.jpg", "similarity": 0.8765, "kind": "photo",
           "in_megascenes": False, "date_lo": 1931.0, "date_hi": 1932.0, "match_year": 2015.0}
    row.update(overrides)
    return pd.Series(row)


# ----------------------------------------------------------------------------------------------------------------
# font, panel, label
# ----------------------------------------------------------------------------------------------------------------
def test_font_falls_back_to_pil_default_when_no_dejavu_font_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(cs, "FONTS", (str(tmp_path / "missing.ttf"),))
    calls = []
    monkeypatch.setattr(cs.ImageFont, "load_default", lambda size: calls.append(size) or "default")
    assert cs.font(14) == "default"
    assert calls == [14]


def test_font_uses_the_first_font_file_that_loads(monkeypatch, tmp_path):
    tried = []

    def truetype(path, size):
        tried.append(path)
        if path == "second":
            return "loaded"
        raise OSError("no such font")

    monkeypatch.setattr(cs, "FONTS", ("first", "second", "third"))
    monkeypatch.setattr(cs.ImageFont, "truetype", truetype)
    assert cs.font(10) == "loaded"
    assert tried == ["first", "second"]


def test_panel_scales_an_image_to_the_panel_height(tmp_path):
    image = cs.panel(save(tmp_path / "a.png", (150, 100)))      # aspect 1.5, under MAX_ASPECT
    assert image.size == (round(1.5 * H), H)


def test_panel_center_crops_images_wider_than_the_maximum_aspect(tmp_path):
    path = tmp_path / "wide.png"
    array = np.zeros((100, 400, 3), np.uint8)
    array[:, :110] = 255                                # white left margin, cropped away
    Image.fromarray(array).save(path)
    image = cs.panel(path)
    assert image.size == (round(int(100 * cs.MAX_ASPECT) * H / 100), H)
    assert np.asarray(image)[:, :5].max() == 0          # the crop starts right of the white margin


def test_panel_keeps_a_tall_image_whole(tmp_path):
    image = cs.panel(save(tmp_path / "tall.png", (50, 200)))
    assert image.size == (round(50 * H / 200), H)


def test_panel_converts_grey_images_to_rgb(tmp_path):
    assert cs.panel(save(tmp_path / "grey.png", (100, 100), mode="L")).mode == "RGB"


def test_label_draws_the_top_text_in_the_top_left_corner():
    image = Image.new("RGB", (300, H), (0, 0, 255))
    cs.label(image, "1931")
    pixels = np.asarray(image)
    assert (pixels[:40, :120] != [0, 0, 255]).any()
    assert (pixels[H - 40:, :] == [0, 0, 255]).all()     # no bottom line


def test_label_draws_the_bottom_text_when_given():
    image = Image.new("RGB", (300, H), (0, 0, 255))
    cs.label(image, "1931", "0.88  postcard")
    assert (np.asarray(image)[H - 40:, :200] != [0, 0, 255]).any()


# ----------------------------------------------------------------------------------------------------------------
# date_text
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lo, hi, text", [
    (1931.0, 1931.0, "1931"),          # exact
    (1931.0, 1932.0, "1931"),          # one calendar year
    (1931.0, 1931.6, "1931"),          # hi rounds up to the next year
    (1920.0, 1930.0, "1920s"),         # a decade
    (1921.0, 1931.0, "1921-1930"),     # ten years, not a decade
    (1920.0, 1940.0, "1920-1939"),     # wider than a decade
    (1945.4, 1948.0, "1945-1947"),     # lo is truncated
])
def test_date_text_gives_the_year_decade_or_range(lo, hi, text):
    assert cs.date_text(pd.Series({"date_lo": lo, "date_hi": hi})) == text


# ----------------------------------------------------------------------------------------------------------------
# pair_image
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def labels(monkeypatch):
    """Record the texts drawn on each panel instead of drawing them."""
    calls = []
    monkeypatch.setattr(cs, "label", lambda image, top, bottom="": calls.append((top, bottom)))
    return calls


def test_pair_image_puts_the_old_panel_left_of_the_modern_one(tmp_path):
    save(tmp_path / "old.jpg", (100, 100), (255, 0, 0))
    save(tmp_path / "new.jpg", (150, 100), (0, 0, 255))
    pair = cs.pair_image(tmp_path, match_row())
    pixels = np.asarray(pair).astype(int)
    assert pair.size == (H + round(1.5 * H), H)
    assert pixels[H // 2, H // 2, 0] > 200 and pixels[H // 2, H // 2, 2] < 50
    assert pixels[H // 2, 2 * H, 2] > 200 and pixels[H // 2, 2 * H, 0] < 50


def test_pair_image_labels_the_old_photo_with_its_date_and_similarity(tmp_path, labels):
    save(tmp_path / "old.jpg", (100, 100))
    save(tmp_path / "new.jpg", (100, 100))
    cs.pair_image(tmp_path, match_row())
    assert labels == [("1931", "0.88"), ("2015", "")]


@pytest.mark.parametrize("overrides, tags", [
    ({"kind": "postcard"}, "0.88  postcard"),
    ({"kind": "unknown"}, "0.88  medium?"),
    ({"in_megascenes": True}, "0.88  in MS"),
    ({"posed_in_scene": True}, "0.88  posed"),
    ({"posed_in_scene": False}, "0.88"),
    ({"kind": "postcard", "in_megascenes": True, "posed_in_scene": True}, "0.88  postcard  in MS  posed"),
])
def test_pair_image_tags_the_kind_and_status_of_the_old_photo(tmp_path, labels, overrides, tags):
    save(tmp_path / "old.jpg", (100, 100))
    save(tmp_path / "new.jpg", (100, 100))
    cs.pair_image(tmp_path, match_row(**overrides))
    assert labels[0][1] == tags


def test_pair_image_shrinks_a_pair_wider_than_the_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "SHEET_WIDTH", 300)
    save(tmp_path / "old.jpg", (100, 100))
    save(tmp_path / "new.jpg", (100, 100))
    pair = cs.pair_image(tmp_path, match_row())
    assert pair.size == (300, round(H * 300 / (2 * H)))


# ----------------------------------------------------------------------------------------------------------------
# pack
# ----------------------------------------------------------------------------------------------------------------
def tile(width: int, color) -> Image.Image:
    return Image.new("RGB", (width, H), color)


def test_pack_puts_pairs_side_by_side_with_white_gaps():
    sheet = cs.pack([tile(100, (255, 0, 0)), tile(100, (0, 255, 0))])
    pixels = np.asarray(sheet)
    assert sheet.size == (cs.SHEET_WIDTH, H)
    assert tuple(pixels[0, 50]) == (255, 0, 0)
    assert tuple(pixels[0, 100 + cs.GAP // 2]) == (255, 255, 255)
    assert tuple(pixels[0, 100 + cs.GAP + 50]) == (0, 255, 0)


def test_pack_starts_a_new_row_when_the_next_pair_would_overflow():
    w = (cs.SHEET_WIDTH - cs.GAP) // 2
    sheet = cs.pack([tile(w, (255, 0, 0)), tile(w, (0, 255, 0)), tile(w, (0, 0, 255))])
    pixels = np.asarray(sheet)
    assert sheet.size == (cs.SHEET_WIDTH, 2 * H + cs.GAP)
    assert tuple(pixels[0, w + cs.GAP + 1]) == (0, 255, 0)      # exactly fills the first row
    assert tuple(pixels[H + cs.GAP + 1, 1]) == (0, 0, 255)
    assert tuple(pixels[H + cs.GAP // 2, 1]) == (255, 255, 255)


def test_pack_gives_an_overwide_pair_a_row_of_its_own():
    sheet = cs.pack([tile(50, (255, 0, 0)), tile(cs.SHEET_WIDTH, (0, 255, 0))])
    assert sheet.size == (cs.SHEET_WIDTH, 2 * H + cs.GAP)


# ----------------------------------------------------------------------------------------------------------------
# sheets_for
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def place_folder(tmp_path):
    for i in range(5):
        save(tmp_path / f"old{i}.jpg", (60, 40), (40 * i, 0, 0))
        save(tmp_path / f"new{i}.jpg", (60, 40))
    return tmp_path


def matches(n: int) -> pd.DataFrame:
    return pd.DataFrame([match_row(image=f"old{i}.jpg", match_image=f"new{i}.jpg", similarity=0.1 * i)
                         for i in range(n)])


def test_sheets_for_writes_one_numbered_sheet_per_page(place_folder, monkeypatch):
    monkeypatch.setattr(cs, "PAIRS_PER_SHEET", 2)
    paths = cs.sheets_for(place_folder, matches(5), "contact_main")
    assert [p.name for p in paths] == ["contact_main_01.jpg", "contact_main_02.jpg", "contact_main_03.jpg"]
    assert all(p.exists() for p in paths)


def test_sheets_for_orders_pairs_by_similarity_best_first(place_folder, monkeypatch):
    seen = []
    monkeypatch.setattr(cs, "pair_image", lambda folder, row: seen.append(row.image) or tile(10, "red"))
    cs.sheets_for(place_folder, matches(4), "contact_main")
    assert seen == ["old3.jpg", "old2.jpg", "old1.jpg", "old0.jpg"]


def test_sheets_for_removes_stale_sheets_of_its_prefix_only(place_folder):
    (place_folder / "contact_main_07.jpg").write_bytes(b"stale")
    (place_folder / "contact_late_01.jpg").write_bytes(b"other era")
    paths = cs.sheets_for(place_folder, matches(1), "contact_main")
    assert [p.name for p in paths] == ["contact_main_01.jpg"]
    assert not (place_folder / "contact_main_07.jpg").exists()
    assert (place_folder / "contact_late_01.jpg").read_bytes() == b"other era"


def test_sheets_for_with_no_matches_writes_nothing_but_still_clears_stale_sheets(place_folder):
    (place_folder / "contact_late_01.jpg").write_bytes(b"stale")
    assert cs.sheets_for(place_folder, matches(1).iloc[:0], "contact_late") == []
    assert not list(place_folder.glob("contact_late_*.jpg"))


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def fake_places(monkeypatch, tmp_path):
    places = [SimpleNamespace(scene_id=1, label="One"), SimpleNamespace(scene_id=2, label="Two"),
              SimpleNamespace(scene_id=3, label="Three")]
    monkeypatch.setattr(cs, "PLACES", places)
    monkeypatch.setattr(cs, "BY_ID", {p.scene_id: p for p in places})
    monkeypatch.setattr(cs, "OUT", tmp_path)
    table = pd.DataFrame({"era": ["main", "late", "main"], "similarity": [0.1, 0.2, 0.3]})
    for sid in (1, 2):
        (tmp_path / str(sid)).mkdir()
        table.to_parquet(tmp_path / str(sid) / "matches.parquet")
    calls = []
    monkeypatch.setattr(cs, "sheets_for", lambda folder, m, prefix: calls.append((folder.name, prefix, len(m))) or [])
    return calls


def test_main_makes_main_and_late_sheets_for_every_place_with_matches(monkeypatch, fake_places):
    monkeypatch.setattr(sys, "argv", ["contact_sheet.py"])
    cs.main()
    assert fake_places == [("1", "contact_main", 2), ("1", "contact_late", 1),
                           ("2", "contact_main", 2), ("2", "contact_late", 1)]


def test_main_only_does_the_places_asked_for(monkeypatch, fake_places):
    monkeypatch.setattr(sys, "argv", ["contact_sheet.py", "--place", "2"])
    cs.main()
    assert {folder for folder, _, _ in fake_places} == {"2"}


def test_main_skips_a_place_without_matches(monkeypatch, fake_places, capsys):
    monkeypatch.setattr(sys, "argv", ["contact_sheet.py", "--place", "3"])
    cs.main()
    assert fake_places == [] and capsys.readouterr().out == ""


def test_main_rejects_an_unknown_place(monkeypatch, fake_places):
    monkeypatch.setattr(sys, "argv", ["contact_sheet.py", "--place", "99"])
    with pytest.raises(KeyError):
        cs.main()


def test_font_returns_a_usable_font_on_this_machine():
    loaded = cs.font(12)
    assert isinstance(loaded, (ImageFont.FreeTypeFont, ImageFont.ImageFont))
