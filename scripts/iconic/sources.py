"""Where a place's files come from: Commons category walks and full-text file searches.

A :class:`CategorySource` is a category plus how deep to follow its subcategories; a :class:`SearchSource` is a
CirrusSearch query over file pages (catches old photos filed in categories nobody would think of, e.g. ferry or tram
categories for photos of the Sydney Opera House under construction). :func:`collect` runs all sources of a place and
returns, for every file title, the sources that found it; it also logs every category it visited or skipped.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from commons import Commons

# Subcategories never followed, for any place: not views of a place's exterior, or not photographs.
GLOBAL_SKIP = re.compile(
    r"\binteriors?\b|\binside\b|\bin art\b|paintings|drawings|\bmaps?\b|\bplans?\b|\bmodels?\b|logos?\b|"
    r"\bvideos?\b|\baudio\b|\bsounds?\b|\bstamps\b|\bcoins\b|souvenirs|\bportraits?\b|\bpeople\b|"
    r"\bplaques?\b|\bsigns?\b|stained glass|\borgans?\b|ceilings?|\bfurniture\b|\btexts?\b|documents|"
    r"\bposters?\b|\btickets?\b|\bdiagrams?\b|\bsvg\b|\bcharts?\b|\bmagazines?\b|\bbooks?\b|"
    r"\bnewspapers?\b|\bfilms?\b|\bmusic\b|\bconcerts?\b|\bsports?\b|\bfood\b|\brestaurants?\b|"
    r"\bshops?\b|\bmenus?\b|quality images|featured pictures|valued images|\btaken with\b|\buser:|"
    r"wiki loves",
    re.I,
)


@dataclass(frozen=True)
class CategorySource:
    """A Commons category to harvest.

    ``depth`` is how many levels of subcategories to follow (0: the category's own files only). ``skip`` is an extra
    regex of subcategory names not to follow; ``only`` (if set) is a regex subcategories must match to be followed.
    """

    name: str
    depth: int = 1
    reason: str = ""
    skip: str | None = None
    only: str | None = None


@dataclass(frozen=True)
class SearchSource:
    """A full-text search over Commons file pages (CirrusSearch syntax), capped at ``limit`` hits."""

    query: str
    reason: str = ""
    limit: int = 5000


@dataclass
class Collected:
    """Titles found (``File:`` title -> labels of the sources that found it) and the walk log."""

    found: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    found_in: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))  # title -> categories
    log: list[dict] = field(default_factory=list)

    def save(self, path: Path) -> None:
        """Cache the walk (it costs many rate-limited API calls)."""
        path.write_text(json.dumps({"found": self.found, "found_in": self.found_in, "log": self.log},
                                   ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "Collected":
        data = json.loads(path.read_text())
        return cls(found=defaultdict(list, data["found"]), found_in=defaultdict(list, data["found_in"]),
                   log=data["log"])


def walk_category(api: Commons, source: CategorySource, place_skip: re.Pattern | None, out: Collected,
                  listings: dict[str, tuple[list[str], list[str]]]) -> None:
    """Breadth-first walk of one category source; files and visited/skipped categories go into ``out``.

    ``listings`` caches each category's members across sources, so a category reached by several sources (e.g.
    "History of X" under the place's own category, walked shallow, and as a deep source of its own) is listed once
    but walked as deep as any source asks.
    """
    extra = re.compile(source.skip, re.I) if source.skip else None
    only = re.compile(source.only, re.I) if source.only else None
    label = f"category:{source.name}"
    frontier, seen = [(source.name, 0, "")], set()
    while frontier:
        name, depth, parent = frontier.pop(0)
        if name in seen:
            continue
        seen.add(name)
        cached = name in listings
        if not cached:
            listings[name] = api.subcats_and_files(name)
        subcats, files = listings[name]
        out.log.append({"source": label, "category": name, "depth": depth, "parent": parent,
                        "files": len(files), "subcats": len(subcats), "status": "harvested",
                        "listed_before": cached})
        for title in files:
            if label not in out.found[title]:
                out.found[title].append(label)
            if name not in out.found_in[title]:
                out.found_in[title].append(name)
        if depth >= source.depth:
            continue
        for sub in subcats:
            why = _skip_reason(sub, place_skip, extra, only)
            if why:
                out.log.append({"source": label, "category": sub, "depth": depth + 1, "parent": name,
                                "files": None, "subcats": None, "status": f"skipped ({why})"})
            else:
                frontier.append((sub, depth + 1, name))


def _skip_reason(name: str, place_skip: re.Pattern | None, extra: re.Pattern | None,
                 only: re.Pattern | None) -> str:
    """Why a subcategory is not followed ('' if it is)."""
    for kind, pattern in (("global", GLOBAL_SKIP), ("place", place_skip), ("source", extra)):
        if pattern is not None and pattern.search(name):
            return f"{kind}: {pattern.search(name).group(0)}"
    if only is not None and not only.search(name):
        return "not in 'only'"
    return ""


def run_search(api: Commons, source: SearchSource, out: Collected) -> None:
    """Add a search's hits to ``out``."""
    label = f"search:{source.query}"
    hits = api.search_files(source.query, source.limit)
    out.log.append({"source": label, "category": "", "depth": None, "parent": "", "files": len(hits),
                    "subcats": None, "status": "searched"})
    for title in hits:
        if label not in out.found[title]:
            out.found[title].append(label)


def collect(api: Commons, categories: list[CategorySource], searches: list[SearchSource],
            place_skip: str | None = None, listings: dict | None = None) -> Collected:
    """Run every source of a place (each category is listed once, however many sources reach it).

    ``listings`` (category -> (subcategories, files)) may carry listings from an earlier run; it is updated in place.
    """
    out = Collected()
    listings = {} if listings is None else listings
    skip = re.compile(place_skip, re.I) if place_skip else None
    for source in categories:
        walk_category(api, source, skip, out, listings)
    for source in searches:
        run_search(api, source, out)
    return out
