#!/usr/bin/env python
"""Print a Commons category's tree (subcategories with file counts) and its parents, to choose what to harvest.

    .venv/bin/python scripts/iconic/explore.py "Sydney Opera House" --depth 2 --parents
    .venv/bin/python scripts/iconic/explore.py "Bennelong Point" --depth 1 --grep "19[0-6]|construction|history"

Light: one API call per category listed (plus one batched size query per level). Read-only on Commons.
"""
from __future__ import annotations

import argparse
import re

from commons import Commons


def walk(api: Commons, root: str, depth: int, pattern: re.Pattern | None, seen: set[str], indent: int = 0) -> None:
    """Print ``root``'s subcategories to ``depth`` levels (those matching ``pattern`` are expanded and marked)."""
    if depth <= 0:
        return
    subs = [s for s in api.subcats_and_files(root)[0] if s not in seen]
    seen.update(subs)
    sizes = api.category_sizes(subs) if subs else {}
    for sub in subs:
        info = sizes.get(sub, {})
        hit = pattern is None or bool(pattern.search(sub))
        mark = "*" if pattern is not None and hit else " "
        print(f"{'  ' * indent}{mark} {sub}  [files {info.get('files', '?')}, subcats {info.get('subcats', '?')}]")
        if hit and info.get("subcats"):
            walk(api, sub, depth - 1, pattern, seen, indent + 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("category")
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--parents", action="store_true", help="also print the category's parent categories")
    p.add_argument("--grep", help="only expand subcategories matching this regex (case-insensitive)")
    args = p.parse_args()
    api = Commons()
    info = api.category_sizes([args.category]).get(args.category, {})
    print(f"# {args.category}  [files {info.get('files')}, subcats {info.get('subcats')}]")
    if args.parents:
        print("parents:", " | ".join(api.parents(args.category)))
    pattern = re.compile(args.grep, re.I) if args.grep else None
    walk(api, args.category, args.depth, pattern, {args.category})


if __name__ == "__main__":
    main()
