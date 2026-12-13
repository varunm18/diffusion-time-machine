"""Unit tests for ``scripts/mvgen/share_path.py``: the share folder of one camera-path result.

Covered: ``date_text`` (a capture date shown as a day, a year or a span of years, leap years included);
``back_and_forth`` (frame order of the videos); ``label`` (text drawn at a corner of a copy); and ``main`` on a
hand-made ``render_path.py`` output: the checks of ``--dates`` / ``--labels`` and of missing frames; the side-by-side
video and GIF (frames forward then back, dates in the given order, as many frames as the shortest date has); one
video per date; the ``--anysplat`` fly-through cut into one part per date; the three inputs (model crop, original,
labelled sheet) named by their capture dates; and the README (title, settings from ``cameras.json``, notes, files,
inputs).

Everything is written in ``tmp_path``: frames are small solid-colour PNGs and the view table is a two-column-wide
parquet. Runs in MVGenMaster's environment (from its checkout), which has imageio with ffmpeg; the script's own
environment, ``external/recon_env``, has no pytest. The DejaVu font the script names is replaced by PIL's default
font where it is not installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("imageio_ffmpeg", reason="needs imageio with ffmpeg (MVGenMaster's or the recon environment)")
import imageio.v2 as iio  # noqa: E402

from tests.helpers import load_script  # noqa: E402

script = load_script("mvgen/share_path")
SIDE = 64
KEYS = ["a.jpg", "b.jpg", "c.jpg"]


@pytest.fixture(autouse=True)
def fonts(monkeypatch):
    """PIL's default font in place of font files that are not installed (the DejaVu file the script names)."""
    real = ImageFont.truetype

    def truetype(font=None, size=10, *args, **kwargs):
        if isinstance(font, (str, Path)) and not Path(font).exists():
            return ImageFont.load_default(size)         # which calls truetype again, with the font's bytes
        return real(font, size, *args, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", truetype)


@pytest.fixture
def texts(monkeypatch) -> list[str]:
    """Every text drawn by the script."""
    seen, real = [], ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        seen.append(text)
        return real(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return seen


def colour(date_index: int, frame: int) -> tuple[int, int, int]:
    return (40 + 50 * frame, 60 + 120 * date_index, 128)


def write_path(root: Path, dates=("1876", "2015"), frames=(3, 3), cams_extra: dict | None = None) -> Path:
    """A render_path.py output: frames and references per date, cameras.json, and the dataset's view table."""
    dataset = root / "dataset"
    dataset.mkdir(parents=True)
    originals = []
    for k, key in enumerate(KEYS):
        path = dataset / f"original_{k}.png"
        Image.new("RGB", (40, 30), (10, 20 + 60 * k, 30)).save(path)
        originals.append(str(path))
    pd.DataFrame({"file_key": ["other.jpg", *KEYS], "image_path": ["/nowhere.png", *originals],
                  "date_lo": [1990.0, 2015.5, 1890.0, 1880.5], "date_hi": [1991.0, 2015.5 + 1 / 365, 1891.0, 1890.2],
                  "date_mid": [1990.5, 2015.5, 1890.5, 1885.35]}).to_parquet(dataset / "views.parquet", index=False)
    path = root / "final"
    for d, (date, count) in enumerate(zip(dates, frames)):
        (path / date).mkdir(parents=True)
        for j in range(count):
            Image.new("RGB", (SIDE, SIDE), colour(d, j)).save(path / date / f"frame_{j:02d}.png")
        for j in range(3):
            Image.new("RGB", (SIDE, SIDE), (200, 30 * j, 30)).save(path / date / f"ref_{j}.png")
    cameras = [{"kind": "reference", "index": j, "file_key": key} for j, key in enumerate(KEYS)]
    cameras += [{"kind": "frame", "index": j} for j in range(max(frames))]
    (path / "cameras.json").write_text(json.dumps({"dataset": str(dataset), "cameras": cameras, "step": 4000,
                                                   "guidance": 3.0, "uncond_dates": "unknown", "seed": 7,
                                                   "target_priors_dropped": False, **(cams_extra or {})}))
    return path


def write_anysplat(folder: Path, dates=("1876", "2015"), frames: int = 4) -> Path:
    """An anysplat_path.py output: a fly-through with the dates side by side, and its summary."""
    folder.mkdir(parents=True)
    video = []
    for f in range(frames):
        parts = [np.full((SIDE, SIDE, 3), (20 + 40 * f, 200 * d, 90), dtype=np.uint8) for d in range(len(dates))]
        video.append(np.concatenate(parts, 1))
    iio.mimwrite(folder / "flythrough.mp4", video, fps=24, quality=8, macro_block_size=16)
    (folder / "summary.json").write_text(json.dumps({d: {"input_view_psnr_mean": 20.0 + i} for i, d in enumerate(dates)}))
    return folder


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["share_path.py", *map(str, argv)])
    script.main()


def share(monkeypatch, tmp_path, *extra, dates=("1876", "2015"), path: Path | None = None) -> Path:
    path = path or write_path(tmp_path)
    out = tmp_path / "share"
    run(monkeypatch, "--path", path, "--dates", *dates, "--out", out, "--name", "garnier", "--title", "Garnier",
        *extra)
    return out


# ----------------------------------------------------------------------------- date_text
def test_a_photo_dated_to_a_day_is_shown_as_that_day():
    assert script.date_text(2015.5, 2015.5 + 1 / 365, 2015.5) == "2015-07-02"


def test_the_day_counts_a_leap_years_366_days():
    assert script.date_text(2016.999, 2016.999 + 1 / 366, 2016.999) == "2016-12-31"
    assert script.date_text(2016.0, 2016.0, 2016.0) == "2016-01-01"


def test_a_photo_dated_to_a_year_is_shown_as_that_year():
    assert script.date_text(1890.0, 1891.0, 1890.5) == "1890"
    assert script.date_text(1890.2, 1890.9, 1890.55) == "1890"


def test_a_photo_dated_to_several_years_is_shown_as_a_span_of_whole_years():
    assert script.date_text(1880.0, 1890.0, 1885.0) == "1880-1889"
    assert script.date_text(1880.5, 1890.2, 1885.35) == "1880-1890"


# ----------------------------------------------------------------------------- back_and_forth
@pytest.mark.parametrize("n, order", [(1, [0]), (2, [0, 1]), (3, [0, 1, 2, 1]), (5, [0, 1, 2, 3, 4, 3, 2, 1])])
def test_back_and_forth_plays_the_frames_forward_then_back_without_repeating_the_ends(n, order):
    assert script.back_and_forth(n) == order


# ----------------------------------------------------------------------------- label
def test_label_draws_on_a_copy_and_leaves_the_image_unchanged():
    image = Image.new("RGB", (120, 80), (0, 0, 0))
    labelled = script.label(image, "1876", size=20)
    assert np.asarray(image).max() == 0 and np.asarray(labelled).max() == 255


def test_label_writes_at_the_top_left_by_default():
    labelled = np.asarray(script.label(Image.new("RGB", (200, 120)), "1876", size=20))
    assert labelled[:40, :100].max() == 255 and labelled[60:, 100:].max() == 0


def test_label_writes_at_the_bottom_right_when_asked():
    labelled = np.asarray(script.label(Image.new("RGB", (200, 120)), "1876", size=20, corner="se"))
    assert labelled[60:, 100:].max() == 255 and labelled[:40, :100].max() == 0


# ----------------------------------------------------------------------------- main: arguments
def test_a_single_date_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="two or more"):
        share(monkeypatch, tmp_path, dates=("1876",))


def test_labels_must_be_one_per_date(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="one per date"):
        share(monkeypatch, tmp_path, "--labels", "only one")


def test_a_date_folder_without_frames_is_refused(tmp_path, monkeypatch):
    path = write_path(tmp_path, frames=(3, 0))
    with pytest.raises(SystemExit, match="no frames"):
        share(monkeypatch, tmp_path, path=path)


# ----------------------------------------------------------------------------- main: videos
def test_the_side_by_side_video_plays_the_frames_forward_then_back(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path)
    video = iio.mimread(out / "garnier_1876_vs_2015.mp4", memtest=False)
    assert len(video) == 4 and video[0].shape == (SIDE, 2 * SIDE, 3)
    middle = [int(f[SIDE - 5, SIDE // 2, 0]) for f in video]           # bottom of the first date's panel
    assert [abs(m - colour(0, j)[0]) < 12 for m, j in zip(middle, [0, 1, 2, 1])] == [True] * 4


def test_the_dates_are_side_by_side_in_the_given_order(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path, dates=("2015", "1876"), path=write_path(tmp_path))
    first = iio.mimread(out / "garnier_2015_vs_1876.mp4", memtest=False)[0]
    left, right = first[SIDE - 5, SIDE // 2], first[SIDE - 5, SIDE + SIDE // 2]
    assert abs(int(left[1]) - colour(1, 0)[1]) < 12 and abs(int(right[1]) - colour(0, 0)[1]) < 12


def test_only_as_many_frames_as_the_shortest_date_has_are_used(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path, path=write_path(tmp_path, frames=(4, 2)))
    assert len(iio.mimread(out / "garnier_1876_vs_2015.mp4", memtest=False)) == 2
    assert "(2 generated frames, forward then back)" in (out / "README.txt").read_text()


def test_the_gif_is_the_same_sequence_320_pixels_high(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path)
    gif = iio.mimread(out / "garnier_1876_vs_2015.gif")
    assert len(gif) == 4 and gif[0].shape[:2] == (320, 640)


def test_each_date_gets_its_own_video(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path)
    for d, date in enumerate(("1876", "2015")):
        video = iio.mimread(out / f"garnier_generated_{date}.mp4", memtest=False)
        assert len(video) == 4 and video[0].shape == (SIDE, SIDE, 3)
        assert abs(int(video[0][SIDE - 5, SIDE // 2, 1]) - colour(d, 0)[1]) < 12


def test_three_dates_make_one_video_of_three_panels(tmp_path, monkeypatch):
    path = write_path(tmp_path, dates=("1876", "1950", "2015"), frames=(2, 2, 2))
    out = share(monkeypatch, tmp_path, dates=("1876", "1950", "2015"), path=path)
    assert iio.mimread(out / "garnier_1876_vs_1950_vs_2015.mp4", memtest=False)[0].shape == (SIDE, 3 * SIDE, 3)


def test_panels_are_labelled_with_the_folder_names_or_the_given_labels(tmp_path, monkeypatch, texts):
    share(monkeypatch, tmp_path)
    assert {"1876", "2015"} <= set(texts)
    texts.clear()
    share(monkeypatch, tmp_path / "again", "--labels", "before", "after")
    assert {"before", "after"} <= set(texts) and "1876" not in texts


# ----------------------------------------------------------------------------- main: AnySplat
def test_the_anysplat_flythrough_is_relabelled_and_cut_into_one_video_per_date(tmp_path, monkeypatch):
    anysplat = write_anysplat(tmp_path / "anysplat")
    out = share(monkeypatch, tmp_path, "--anysplat", anysplat)
    both = iio.mimread(out / "garnier_anysplat_flythrough_1876_vs_2015.mp4", memtest=False)
    assert len(both) == 4 and both[0].shape == (SIDE, 2 * SIDE, 3)
    for d, date in enumerate(("1876", "2015")):
        part = iio.mimread(out / f"garnier_anysplat_flythrough_{date}.mp4", memtest=False)
        assert len(part) == 4 and part[0].shape == (SIDE, SIDE, 3)
        assert abs(int(part[0][SIDE - 5, SIDE // 2, 1]) - 200 * d) < 12        # that date's half of the frame


def test_the_readme_gives_the_anysplat_psnr_of_each_date(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path, "--anysplat", write_anysplat(tmp_path / "anysplat"), "--labels", "old", "new")
    assert "re-rendered at 20.0 dB (old), 21.0 dB (new)" in (out / "README.txt").read_text()


def test_without_anysplat_no_flythrough_is_written(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path)
    assert not list(out.glob("*anysplat*")) and "AnySplat" not in (out / "README.txt").read_text()


# ----------------------------------------------------------------------------- main: inputs and README
def test_the_inputs_are_saved_by_capture_date_as_crop_and_original(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path)
    assert sorted(p.name for p in (out / "inputs").iterdir()) == [
        "input1_2015-07-02_model_input_512.png", "input1_2015-07-02_original.jpg",
        "input2_1890_model_input_512.png", "input2_1890_original.jpg",
        "input3_1880-1890_model_input_512.png", "input3_1880-1890_original.jpg", "inputs_labelled.jpg"]
    assert Image.open(out / "inputs" / "input2_1890_original.jpg").size == (40, 30)          # the cached original
    crop = np.asarray(Image.open(out / "inputs" / "input3_1880-1890_model_input_512.png"))
    assert crop.shape == (SIDE, SIDE, 3) and tuple(crop[-1, -1]) == (200, 60, 30)         # ref_2 of the first date


def test_the_labelled_inputs_sheet_puts_the_three_crops_side_by_side(tmp_path, monkeypatch, texts):
    out = share(monkeypatch, tmp_path)
    assert Image.open(out / "inputs" / "inputs_labelled.jpg").size == (3 * SIDE, SIDE)
    assert {"2015-07-02", "1890", "1880-1890"} <= set(texts)


def test_the_readme_has_title_settings_notes_files_and_inputs(tmp_path, monkeypatch):
    out = share(monkeypatch, tmp_path, "--note", "first note", "--note", "second note")
    lines = (out / "README.txt").read_text().splitlines()
    assert lines[:4] == ["Garnier", "checkpoint step 4000; guidance 3.0, unconditional dates unknown; seed 7; target "
                         "priors kept", "first note", "second note"]
    assert "garnier_generated_<date>.mp4: one date" in lines
    assert "input 2: 1890 (date interval 1890.00 to 1891.00)  b.jpg" in lines
    assert lines[-1].startswith("input 3: 1880-1890 (date interval 1880.50 to 1890.20)  c.jpg")


def test_the_readme_says_when_target_priors_were_dropped_and_marks_missing_settings(tmp_path, monkeypatch):
    path = write_path(tmp_path, cams_extra={"target_priors_dropped": True})
    cams = json.loads((path / "cameras.json").read_text())
    del cams["guidance"], cams["uncond_dates"]
    (path / "cameras.json").write_text(json.dumps(cams))
    out = share(monkeypatch, tmp_path, path=path)
    assert (out / "README.txt").read_text().splitlines()[1] == (
        "checkpoint step 4000; guidance ?, unconditional dates ?; seed 7; target priors dropped")


def test_main_lists_what_it_wrote(tmp_path, monkeypatch, capsys):
    out = share(monkeypatch, tmp_path)
    printed = capsys.readouterr().out
    assert printed.startswith(f"wrote {out}: ") and "'README.txt'" in printed and "'inputs'" in printed
