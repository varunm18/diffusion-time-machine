"""Unit tests for ``scripts/vet/judge_change.py`` (the vision-language change judge of old/modern photo pairs).

Covered:

* ``PROMPT``: formatting fills in the place and both years and keeps the literal JSON braces of the answer format;
* ``load_image``: RGB conversion, shrinking to the longest side, no upscaling;
* ``parse``: a bare JSON answer, one wrapped in prose or a code fence, nested objects, no JSON, malformed JSON,
  and two separate brace groups (which the greedy match cannot split);
* ``main`` with the Qwen3-VL model and processor replaced by fakes: batching, left padding, the messages (both
  images at ``--side`` and the formatted prompt), decoding only the generated tokens, the output rows (input
  fields + parsed answer + raw text), unparseable answers, and resuming (pairs already in the output are
  skipped, new rows are appended).

No GPU, network or model weights: the Qwen3-VL snapshot folder the script lists at import time is replaced by a
placeholder path, and ``transformers`` is a stub module during ``main``. Runs in the project environment (``.venv``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
from PIL import Image

from tests.helpers import load_script


def _load_without_weights() -> ModuleType:
    """Load the script with the model snapshot folder listed as a placeholder (no weights path needed)."""
    real_iterdir = Path.iterdir

    def iterdir(self: Path):
        return iter([self / "placeholder"]) if self.name == "snapshots" else real_iterdir(self)

    with mock.patch.object(Path, "iterdir", iterdir):
        return load_script("vet/judge_change")


judge = _load_without_weights()

# --------------------------------------------------------------------------------------------------------------
# PROMPT, load_image, parse
# --------------------------------------------------------------------------------------------------------------


def test_prompt_names_the_place_and_both_years():
    text = judge.PROMPT.format(place="Pont Neuf", a_year=1890, b_year=2015)
    assert text.startswith("Both photos show Pont Neuf. The first was taken in 1890, the second in 2015.")


def test_prompt_keeps_the_literal_braces_of_the_json_answer_format():
    text = judge.PROMPT.format(place="x", a_year=1, b_year=2)
    assert '{"same_place": true or false,' in text and '"rating": 0 | 1 | 2 | 3}' in text


def test_prompt_asks_for_every_change_flag():
    for flag in ("built_or_demolished", "altered", "traffic", "people", "street", "vegetation", "ground"):
        assert f'"{flag}": true or false' in judge.PROMPT


def test_load_image_shrinks_the_longest_side_and_keeps_the_aspect_ratio(tmp_path):
    Image.new("RGB", (400, 200), "red").save(tmp_path / "a.png")
    assert judge.load_image(str(tmp_path / "a.png"), 100).size == (100, 50)


def test_load_image_does_not_enlarge_a_small_image(tmp_path):
    Image.new("RGB", (40, 20), "red").save(tmp_path / "a.png")
    assert judge.load_image(str(tmp_path / "a.png"), 100).size == (40, 20)


def test_load_image_converts_grayscale_and_alpha_images_to_rgb(tmp_path):
    Image.new("L", (10, 10), 128).save(tmp_path / "gray.png")
    Image.new("RGBA", (10, 10), (1, 2, 3, 4)).save(tmp_path / "alpha.png")
    assert judge.load_image(str(tmp_path / "gray.png"), 10).mode == "RGB"
    assert judge.load_image(str(tmp_path / "alpha.png"), 10).mode == "RGB"


def test_parse_reads_a_bare_json_answer():
    assert judge.parse('{"same_place": true, "rating": 2}') == {"same_place": True, "rating": 2}


def test_parse_finds_the_json_inside_prose_and_a_code_fence():
    text = 'Here is my answer:\n```json\n{"same_place": false,\n "rating": 0}\n```\nDone.'
    assert judge.parse(text) == {"same_place": False, "rating": 0}


def test_parse_keeps_nested_objects_whole():
    assert judge.parse('{"a": {"b": 1}, "c": [1, 2]}') == {"a": {"b": 1}, "c": [1, 2]}


def test_parse_returns_an_empty_dict_when_there_is_no_json():
    assert judge.parse("I cannot tell.") == {}


def test_parse_returns_an_empty_dict_for_malformed_json():
    assert judge.parse('{"same_place": true, "rating": }') == {}


def test_parse_returns_an_empty_dict_when_two_separate_brace_groups_are_matched_as_one():
    assert judge.parse('{"rating": 1} and also {"rating": 2}') == {}


# --------------------------------------------------------------------------------------------------------------
# main, with a fake model and processor
# --------------------------------------------------------------------------------------------------------------

PROMPT_TOKENS, NEW_TOKENS = 7, 3


class FakeInputs(dict):
    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    """Records each batch of messages; 'decodes' generated token rows into the answers scripted per place."""

    def __init__(self, answers: dict[str, str]):
        self.answers, self.batches = answers, []
        self.tokenizer = SimpleNamespace(padding_side="right")

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict, return_tensors, padding):
        assert tokenize and add_generation_prompt and return_dict and padding and return_tensors == "pt"
        self.batches.append(messages)
        return FakeInputs(input_ids=torch.zeros(len(messages), PROMPT_TOKENS, dtype=torch.long))

    def batch_decode(self, tokens, skip_special_tokens):
        assert tokens.shape[1] == NEW_TOKENS                    # only the generated tokens are decoded
        texts = []
        for row in tokens[:, 0].tolist():
            prompt = self.batches[-1][row][0]["content"][2]["text"]
            texts.append(next(a for place, a in self.answers.items() if f"show {place}." in prompt))
        return texts


class FakeModel:
    device = "fake-device"

    def __init__(self):
        self.generate_calls = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, max_new_tokens, do_sample):
        self.generate_calls.append((len(input_ids), max_new_tokens, do_sample))
        new = torch.arange(len(input_ids))[:, None].repeat(1, NEW_TOKENS)   # each row's index, as its tokens
        return torch.cat([input_ids, new], dim=1)


ANSWERS = {
    "Place 0": 'Sure. {"same_place": true, "overlap": "large", "altered": true, "rating": 2}',
    "Place 1": '{"same_place": false, "overlap": "none", "rating": 0}',
    "Place 2": "I am not sure what these show.",
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Write three pairs of images; return a runner of ``main`` giving (output rows, processor, model)."""
    rows = []
    for i in range(3):
        a, b = tmp_path / f"a{i}.png", tmp_path / f"b{i}.png"
        Image.new("RGB", (300, 150), "white").save(a)
        Image.new("L", (100, 200), 30).save(b)
        rows.append({"id": f"pair{i}", "place": f"Place {i}", "a": str(a), "a_year": 1900 + i,
                     "b": str(b), "b_year": 2010 + i, "control": False})
    pairs, out = tmp_path / "pairs.jsonl", tmp_path / "judged.jsonl"
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")     # a blank line is ignored

    def _run(*extra: str):
        processor, model = FakeProcessor(ANSWERS), FakeModel()
        transformers = ModuleType("transformers")
        transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda path: processor)
        transformers.Qwen3VLForConditionalGeneration = SimpleNamespace(
            from_pretrained=lambda path, dtype: model if dtype == torch.bfloat16 else None)
        monkeypatch.setitem(sys.modules, "transformers", transformers)
        monkeypatch.setattr(sys, "argv", ["judge_change.py", str(pairs), str(out), *extra])
        judge.main()
        judged = [json.loads(line) for line in out.read_text().splitlines()]
        return judged, processor, model

    _run.out, _run.rows = out, rows
    return _run


def test_main_writes_each_pair_with_its_parsed_answer_and_raw_text(run):
    judged, _, _ = run()
    first = judged[0]
    assert {k: first[k] for k in run.rows[0]} == run.rows[0]
    assert (first["same_place"], first["overlap"], first["altered"], first["rating"]) == (True, "large", True, 2)
    assert first["raw"] == ANSWERS["Place 0"]


def test_main_keeps_a_pair_whose_answer_cannot_be_parsed_with_only_its_raw_text(run):
    judged, _, _ = run()
    unparsed = judged[2]
    assert set(unparsed) == set(run.rows[2]) | {"raw"}
    assert unparsed["raw"] == ANSWERS["Place 2"]


def test_main_judges_the_pairs_in_batches_of_the_requested_size(run):
    _, processor, model = run("--batch", "2")
    assert [len(b) for b in processor.batches] == [2, 1]
    assert [n for n, _, _ in model.generate_calls] == [2, 1]


def test_main_generates_greedily_with_a_token_budget(run):
    _, _, model = run()
    assert model.generate_calls == [(3, 260, False)]


def test_main_pads_prompts_on_the_left(run):
    _, processor, _ = run()
    assert processor.tokenizer.padding_side == "left"


def test_main_sends_both_images_shrunk_to_side_then_the_formatted_prompt(run):
    _, processor, _ = run("--side", "60")
    content = processor.batches[0][1][0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]
    assert content[0]["image"].size == (60, 30) and content[1]["image"].size == (30, 60)
    assert content[1]["image"].mode == "RGB"
    assert content[2]["text"] == judge.PROMPT.format(place="Place 1", a_year=1901, b_year=2011)


def test_main_skips_pairs_already_judged_and_appends_the_rest(run):
    run.out.write_text(json.dumps({**run.rows[1], "rating": 3, "raw": "earlier"}) + "\n")
    judged, processor, _ = run()
    assert [r["id"] for r in judged] == ["pair1", "pair0", "pair2"]
    assert judged[0]["raw"] == "earlier"
    assert len(processor.batches[0]) == 2


def test_main_does_no_work_when_every_pair_is_already_judged(run):
    run()
    judged, processor, model = run()
    assert len(judged) == 3
    assert processor.batches == [] and model.generate_calls == []
