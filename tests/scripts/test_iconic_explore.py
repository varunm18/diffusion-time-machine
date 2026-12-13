"""Unit tests for ``scripts/iconic/explore.py``, which prints a Commons category's tree to choose what to harvest.

Covered: :func:`walk` (nothing at depth 0, one line per subcategory with its file and subcategory counts, ``?`` for
unknown sizes, no size query for a leaf, categories already seen are left out, a ``--grep`` pattern marks and expands
only the subcategories it matches, subcategories without subcategories of their own are not listed further,
indentation grows by level) and ``main``'s argument handling (header line, ``--parents``, case-insensitive
``--grep``, ``--depth``).

No network: the :class:`Commons` client is replaced by a fake category tree. Runs in the project's environment
(``.venv``).
"""
from __future__ import annotations

import re
import sys

import pytest

from tests.helpers import REPO, load_script

if str(REPO / "scripts" / "iconic") not in sys.path:      # explore.py imports its sibling ``commons``
    sys.path.insert(0, str(REPO / "scripts" / "iconic"))
explore = load_script("iconic/explore")


class FakeCommons:
    """A category tree: ``tree[name]`` lists the subcategories; ``sizes`` overrides the computed counts."""

    def __init__(self, tree: dict[str, list[str]], sizes: dict | None = None, parents: list[str] | None = None):
        self.tree = tree
        self.sizes = sizes
        self._parents = parents or []
        self.listed: list[str] = []
        self.size_queries: list[list[str]] = []

    def subcats_and_files(self, category):
        self.listed.append(category)
        return list(self.tree.get(category, [])), []

    def category_sizes(self, categories):
        categories = list(categories)
        self.size_queries.append(categories)
        if self.sizes is not None:
            return {c: self.sizes[c] for c in categories if c in self.sizes}
        return {c: {"files": 7, "subcats": len(self.tree.get(c, []))} for c in categories}

    def parents(self, category):
        return self._parents


TREE = {
    "Root": ["History of Root", "Root at night"],
    "History of Root": ["Root in 1930", "Root in 2010"],
    "Root in 1930": ["Root in 1930 (postcards)"],
}


def lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_walk_at_depth_zero_lists_nothing(capsys):
    api = FakeCommons(TREE)
    explore.walk(api, "Root", 0, None, {"Root"})
    assert api.listed == [] and lines(capsys) == []


def test_walk_prints_each_subcategory_with_its_counts(capsys):
    explore.walk(FakeCommons(TREE), "Root", 1, None, {"Root"})
    assert lines(capsys) == ["  History of Root  [files 7, subcats 2]", "  Root at night  [files 7, subcats 0]"]


def test_walk_expands_subcategories_to_the_requested_depth_with_growing_indentation(capsys):
    explore.walk(FakeCommons(TREE), "Root", 3, None, {"Root"})
    assert lines(capsys) == [
        "  History of Root  [files 7, subcats 2]",
        "    Root in 1930  [files 7, subcats 1]",
        "      Root in 1930 (postcards)  [files 7, subcats 0]",
        "    Root in 2010  [files 7, subcats 0]",
        "  Root at night  [files 7, subcats 0]",
    ]


def test_walk_does_not_list_subcategories_that_have_none_of_their_own():
    api = FakeCommons(TREE)
    explore.walk(api, "Root", 5, None, {"Root"})
    assert "Root at night" not in api.listed and "Root in 2010" not in api.listed


def test_walk_with_a_pattern_marks_and_expands_only_the_matches(capsys):
    api = FakeCommons(TREE)
    explore.walk(api, "History of Root", 2, re.compile("19[0-6]"), {"History of Root"})
    assert lines(capsys) == [
        "* Root in 1930  [files 7, subcats 1]",
        "  * Root in 1930 (postcards)  [files 7, subcats 0]",
        "  Root in 2010  [files 7, subcats 0]",
    ]
    assert api.listed == ["History of Root", "Root in 1930"]


def test_walk_leaves_out_categories_already_seen():
    api = FakeCommons({"A": ["B", "C"], "B": ["C"], "C": []})
    seen = {"A"}
    explore.walk(api, "A", 3, None, seen)
    assert api.size_queries == [["B", "C"]]        # C is not listed again under B
    assert seen == {"A", "B", "C"}


def test_walk_prints_question_marks_when_the_sizes_are_unknown(capsys):
    explore.walk(FakeCommons({"A": ["B"]}, sizes={}), "A", 1, None, {"A"})
    assert lines(capsys) == ["  B  [files ?, subcats ?]"]


def test_walk_makes_no_size_query_for_a_category_without_subcategories():
    api = FakeCommons({"A": []})
    explore.walk(api, "A", 2, None, {"A"})
    assert api.size_queries == []


def run_main(monkeypatch, argv: list[str], api: FakeCommons) -> None:
    monkeypatch.setattr(explore, "Commons", lambda: api)
    monkeypatch.setattr(sys, "argv", ["explore.py", *argv])
    explore.main()


def test_main_prints_the_root_header_and_one_level_by_default(monkeypatch, capsys):
    run_main(monkeypatch, ["Root"], FakeCommons(TREE))
    out = lines(capsys)
    assert out[0] == "# Root  [files 7, subcats 2]"
    assert out[1:] == ["  History of Root  [files 7, subcats 2]", "  Root at night  [files 7, subcats 0]"]


def test_main_prints_none_for_a_category_unknown_to_commons(monkeypatch, capsys):
    run_main(monkeypatch, ["Nowhere"], FakeCommons({}, sizes={}))
    assert lines(capsys) == ["# Nowhere  [files None, subcats None]"]


def test_main_prints_the_parents_when_asked(monkeypatch, capsys):
    run_main(monkeypatch, ["Root", "--parents"], FakeCommons(TREE, parents=["Bridges", "Mostar"]))
    assert lines(capsys)[1] == "parents: Bridges | Mostar"


def test_main_does_not_query_parents_by_default(monkeypatch, capsys):
    run_main(monkeypatch, ["Root"], FakeCommons(TREE, parents=["Bridges"]))
    assert not any(line.startswith("parents:") for line in lines(capsys))


def test_main_grep_is_case_insensitive_and_follows_depth(monkeypatch, capsys):
    run_main(monkeypatch, ["Root", "--depth", "2", "--grep", "HISTORY"], FakeCommons(TREE))
    assert lines(capsys)[1:] == [
        "* History of Root  [files 7, subcats 2]",
        "    Root in 1930  [files 7, subcats 1]",
        "    Root in 2010  [files 7, subcats 0]",
        "  Root at night  [files 7, subcats 0]",
    ]


def test_main_requires_a_category(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["explore.py"])
    with pytest.raises(SystemExit):
        explore.main()
