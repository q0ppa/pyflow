# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _pts(res, name: str) -> set[str]:
    return set(res.points_to(name))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_object_new_global_class_distinct_across_call_contexts(policy: str) -> None:
    source = """
class GlobalClass:
    pass


class TagA:
    pass


class TagB:
    pass


def make_instance():
    return object.__new__(GlobalClass)


a = make_instance()
b = make_instance()
a.tag = TagA()
b.tag = TagB()
tag_a = a.tag
tag_b = b.tag
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    pts_a = _pts(res, "a")
    pts_b = _pts(res, "b")
    assert pts_a, "first call context must allocate GlobalClass instance"
    assert pts_b, "second call context must allocate GlobalClass instance"
    assert pts_a.isdisjoint(pts_b)

    tag_a = _pts(res, "tag_a")
    tag_b = _pts(res, "tag_b")
    assert any("TagA()" in o for o in tag_a)
    assert not any("TagB()" in o for o in tag_a)
    assert any("TagB()" in o for o in tag_b)
    assert not any("TagA()" in o for o in tag_b)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_for_loop_dict_items_unpack_disjoint_with_lazy_ir(tmp_path: Path, policy: str) -> None:
    entry = tmp_path / "main.py"
    entry.write_text(
        """
class K:
    pass


class V:
    pass


def unpack_items():
    d = {K(): V()}
    out_k = None
    out_v = None
    for k, v in d.items():
        out_k = k
        out_v = v
    return out_k, out_v


mod_d = {K(): V()}
for mk, mv in mod_d.items():
    mod_k = mk
    mod_v = mv

fn_k, fn_v = unpack_items()
""",
        encoding="utf-8",
    )
    res = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        k=1,
        max_import_depth=-1,
        lazy_ir_construction=True,
        worklist_policy=policy,
    ).run()

    for k_name, v_name in (("mod_k", "mod_v"), ("fn_k", "fn_v")):
        pts_k = _pts(res, k_name)
        pts_v = _pts(res, v_name)
        assert any("K()" in o for o in pts_k), k_name
        assert not any("V()" in o for o in pts_k), k_name
        assert any("V()" in o for o in pts_v), v_name
        assert not any("K()" in o for o in pts_v), v_name
