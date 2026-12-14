#!/usr/bin/env python
"""Check every number the write-up quotes against the committed data it came from.

A final write-up is assembled over days from numbers produced over weeks. Each number was right
when it was typed, and nothing notices when the data behind it moves: a metric implementation
changes, a view set is dropped for a leak, a benchmark is re-scored at a later step, and the
sentence in ``results/README.md`` keeps the old figure. This command answers, in about a second and
with no GPU:

* does the committed data still give the recorded value?
* does each document that quotes it still contain it?
* is the data there at all?

    python scripts/report/check_claims.py                 # check; non-zero exit if anything moved
    python scripts/report/check_claims.py --quiet          # only the failures and the count
    python scripts/report/check_claims.py --update         # record what the data gives now

``--update`` rewrites ``data/report/claims.json`` and prints what changed. It never runs by itself:
the change is a diff to review beside the edits to the documents, which is the point. Read
``docs/report/statistics.md`` for what each claim is and how it is computed, and
``timemachine.eval.claims`` for how to add one.

Exit codes: 0 everything checks out; 1 something drifted, went missing or could not be computed;
2 the registry or the benchmark data could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from timemachine.eval import claims as claims_module


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", type=Path, default=claims_module.REGISTRY_PATH,
                   help="the recorded claims (default: data/report/claims.json)")
    p.add_argument("--root", type=Path, default=claims_module.REPO,
                   help="the repository root the documents are found under")
    p.add_argument("--update", action="store_true",
                   help="record what the data gives now and write the registry back")
    p.add_argument("--add-defaults", action="store_true",
                   help="with --update, also add any claim in default_claims() not yet recorded")
    p.add_argument("--only", action="append", default=[],
                   help="check only claims whose name contains this text; repeat")
    p.add_argument("--quiet", action="store_true", help="print only the failures and the count")
    p.add_argument("--json", type=Path, default=None, help="also write the results as JSON")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        recorded = claims_module.load_registry(args.registry)
    except (OSError, ValueError, KeyError) as problem:
        print(f"[claims] cannot read {args.registry}: {problem}", file=sys.stderr)
        return 2
    if args.update and args.add_defaults:
        recorded = claims_module.merge(recorded)
    chosen = [claim for claim in recorded
              if not args.only or any(part in claim.name for part in args.only)]
    if not chosen:
        print(f"[claims] no claim matches {args.only}", file=sys.stderr)
        return 2

    if args.update:
        if args.only:
            print("[claims] --update rewrites the whole registry, so it cannot be used with --only",
                  file=sys.stderr)
            return 2
        fresh, changed = claims_module.updated(chosen)
        path = claims_module.save_registry(fresh, args.registry)
        if changed:
            print(f"[claims] {len(changed)} of {len(fresh)} claims changed:")
            for line in changed:
                print(f"  {line}")
        else:
            print(f"[claims] all {len(fresh)} claims already matched the data")
        print(f"[claims] written to {path}; check the diff before committing it")
        return 0

    results = claims_module.check_all(chosen, args.root)
    failed = [result for result in results if not result.ok]
    if args.quiet:
        for result in failed:
            print(result.line())
        print(f"{len(results)} claims: {len(results) - len(failed)} ok, {len(failed)} not")
    else:
        print(claims_module.render_results(results))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            [{"name": r.claim.name, "status": r.status, "recorded": r.claim.value,
              "computed": r.computed, "detail": r.detail} for r in results], indent=2) + "\n")
        print(f"[claims] JSON written to {args.json}")
    if failed:
        print(f"\n[claims] {len(failed)} claim(s) no longer match. Either the write-up needs the new "
              f"number, or the data was not meant to change; --update records the new values.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
