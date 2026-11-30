#!/usr/bin/env python
"""Rate the physical change between two photos of the same place taken years apart, with a vision-language model.

Input: a JSONL file, one pair per line: ``{"id", "place", "a", "a_year", "b", "b_year"}`` (``a``/``b`` image paths; the
earlier photo need not come first). For every pair the model (Qwen3-VL-32B-Instruct, read from its local snapshot,
nothing written to the shared cache) is told the place and both years, asked to ignore everything that comes from
the photograph itself (black-and-white or color, grain, lighting, weather, season, time of day, viewpoint, cropping)
and to report, as JSON:

* ``same_place``: whether both photos show the same part of the place (pairs that do not are not scored);
* one true/false flag per kind of change seen where the photos overlap: ``built_or_demolished``, ``altered``,
  ``traffic``, ``people``, ``street``, ``vegetation``, ``ground`` (only changes it can clearly see);
* ``changes``: at most 4 short phrases;
* ``rating``: 0 none, 1 minor (details, signs, a few vehicles or clothes), 2 clear (traffic, an altered building,
  trees, street furniture), 3 major (structures built or demolished, destruction or reconstruction, a changed
  skyline).

Writes ``<out>`` (JSONL, the input rows plus the answer and the raw text). Resumable: pairs already in ``<out>`` are
skipped. Runs on one H200 (bf16, ~66 GB).

    .venv/bin/python scripts/vet/judge_change.py pairs.jsonl judged.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image

SNAPSHOT = next(Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots")
                .iterdir())
PROMPT = """Both photos show {place}. The first was taken in {a_year}, the second in {b_year}.

Ignore every difference that comes only from the photograph itself: black-and-white or sepia versus color, film grain,
blur, lighting, weather, season, time of day, camera position, lens and cropping.

Look only at the part of the place that both photos show. Report only physical changes you can clearly see there;
when unsure, answer false.

Answer with JSON only:
{{"same_place": true or false,
 "overlap": "none" | "small" | "large",
 "built_or_demolished": true or false,  (a building, tower, bridge or other structure appears or disappears, also in the background)
 "altered": true or false,  (a structure visibly altered: new floors, roof, spire or facade, scaffolding, damage, ruins, restoration)
 "traffic": true or false,  (vehicles, trams or carriages clearly differ in kind or number)
 "people": true or false,  (people's dress or crowds clearly differ)
 "street": true or false,  (street furniture, signs, lamps, rails, overhead wires or paving clearly differ)
 "vegetation": true or false,  (trees or plants clearly grown, removed or planted)
 "ground": true or false,  (excavation, earthworks, water or terrain changed)
 "changes": ["at most 4 short phrases"],
 "rating": 0 | 1 | 2 | 3}}

rating: 0 no physical change; 1 minor (details, a sign, a few vehicles or clothes); 2 clear (traffic, an altered
building, trees, street furniture); 3 major (structures built or demolished, destruction or reconstruction, a changed
skyline)."""


def load_image(path: str, side: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((side, side), Image.LANCZOS)
    return image


def parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--side", type=int, default=640, help="longest image side given to the model")
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    pairs = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.read_text().splitlines() if line.strip()}
    todo = [r for r in pairs if r["id"] not in done]
    print(f"{len(pairs)} pairs, {len(todo)} to judge", flush=True)
    processor = AutoProcessor.from_pretrained(SNAPSHOT)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(SNAPSHOT, dtype=torch.bfloat16).to("cuda").eval()
    with args.out.open("a") as fh:
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            messages = [[{"role": "user", "content": [
                {"type": "image", "image": load_image(r["a"], args.side)},
                {"type": "image", "image": load_image(r["b"], args.side)},
                {"type": "text", "text": PROMPT.format(place=r["place"], a_year=r["a_year"], b_year=r["b_year"])}]}]
                for r in batch]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=260, do_sample=False)
            texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                fh.write(json.dumps({**r, **parse(text), "raw": text}) + "\n")
            fh.flush()
            print(f"{min(i + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
