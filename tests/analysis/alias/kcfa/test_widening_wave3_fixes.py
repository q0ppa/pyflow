# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallSite, CallStringContext
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinMethodObject,
    ListObject,
    summarize_object,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    NormalNode,
    PointerFlowEdge,
    PointerFlowKind,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor import Processor
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import (
    PointerSolver,
    _compact_node_location,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.unknown_tracker import (
    UnknownKind,
    UnknownTracker,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import FieldAccess, Variable
from pyflow.analysis.alias.kcfa.statistics import collect_statistics
from pyflow.analysis.alias.kcfa.statistics.precision import (
    _SCOPE_CACHE_VAR,
    _is_stub_scope,
    _scope_filename,
)
from pyflow.analysis.alias.kcfa.validation import validate_analysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_typing_union_and_optional_stay_isolated_per_site(policy: str) -> None:
    source = """
from typing import Optional, Union

class A: pass
class B: pass
class C: pass

u1 = Union[A, B]
u2 = Optional[C]
a1 = u1.__args__
a2 = u2.__args__
hit = isinstance(A(), u1)
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    a1 = res.points_to("a1")
    a2 = res.points_to("a2")
    assert a1 and a2
    assert a1.isdisjoint(a2)
    assert res.points_to("u1").isdisjoint(res.points_to("u2"))
    assert res.points_to("hit")


def test_compact_node_location_avoids_stringifying_ir_graph() -> None:
    class _HugeScope:
        def get_qualname(self) -> str:
            return "pkg.mod.fn"

        def __str__(self) -> str:
            return "X" * 200_000

    class _FakeScopeWrapper:
        stmt = _HugeScope()
        name = "pkg.mod.fn"

    ctx = CallStringContext((), k=1)
    huge_obj = AbstractObject(ctx, AllocSite(_HugeScope(), AllocKind.OBJECT))
    fa = FieldAccess(huge_obj, attr("__args__"))
    cvar = _FakeScopeWrapper()
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import Ctx

    node = NormalNode(Ctx(ctx, cvar, fa))
    loc = _compact_node_location(node)
    assert "pkg.mod.fn" in loc
    assert ".__args__" in loc
    assert len(loc) < 200


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_re_sub_does_not_leak_callback_and_isolates_call_sites(policy: str) -> None:
    source = """
import re

class Tag: pass
seen = []

def repl(m):
    seen.append(m.group(1, 2))
    return Tag()

out_cb = re.sub("a", repl, "first_input")
out_str = re.sub("b", "replacement", "second_input")
pair = seen[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    out_cb = res.points_to("out_cb")
    out_str = res.points_to("out_str")
    assert any("Tag()" in o for o in out_cb)
    assert not any("FunctionObject" in o or "AllocKind.FUNCTION" in o for o in out_cb)
    assert not any("replacement" in o for o in out_cb)
    assert any("replacement" in o for o in out_str)
    assert not any("FunctionObject" in o or "AllocKind.FUNCTION" in o for o in out_str)
    assert not any("Tag()" in o for o in out_str)
    pair = res.points_to("pair")
    assert pair


def test_summarize_builtin_method_object_collapses_receiver_context_and_var() -> None:
    site_fn = AllocSite("caller", AllocKind.OBJECT)
    list_site = AllocSite("mk_list", AllocKind.LIST)
    method_site = AllocSite("<builtin_method:append>", AllocKind.BUILTIN)

    c1 = CallStringContext((CallSite("s1", scope_name="m"),), k=1)
    c2 = CallStringContext((CallSite("s2", scope_name="m"),), k=1)
    r1 = ListObject(c1, list_site)
    r2 = ListObject(c2, list_site)
    m1 = BuiltinMethodObject(c1, method_site, "append", r1, Variable("xs1"))
    m2 = BuiltinMethodObject(c2, method_site, "append", r2, Variable("xs2"))

    s1 = summarize_object(m1)
    s2 = summarize_object(m2)
    assert isinstance(s1, BuiltinMethodObject)
    assert s1.receiver_var is None
    assert s1 == s2
    assert summarize_object(s1) is s1


def test_unknown_tracker_deduplicates_exact_records() -> None:
    tracker = UnknownTracker()
    tracker.record(UnknownKind.POINTS_TO_WIDENING, "loc1", "widened")
    tracker.record(UnknownKind.POINTS_TO_WIDENING, "loc1", "widened")
    tracker.record(UnknownKind.POINTS_TO_WIDENING, "loc1", "other reason")
    tracker.record(UnknownKind.POINTS_TO_WIDENING, "loc2", "widened")

    assert tracker.get_summary() == {
        "total_unknowns": 3,
        "unknown_points_to_widening": 3,
    }


def test_scc_widening_syncs_subset_rep_to_member_and_hydration() -> None:
    import ast
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import Scope
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import ModuleObject
    from pyflow.analysis.alias.kcfa.ir import IRModule

    simple_context = CallStringContext((), k=2)
    module_ir = IRModule("test_module", ast.parse(""), name="test_module")
    mod_obj = ModuleObject(simple_context, AllocSite(module_ir, AllocKind.MODULE), module_ir)
    module_scope = Scope.new(mod_obj, None, simple_context, module_ir)
    state = PointerAnalysisState()
    solver = PointerSolver(
        state,
        Config(max_iterations=50, max_points_to_size=2),
        Processor(),
    )
    arena = state.arena
    rep_var = state.get_variable(module_scope, simple_context, Variable("rep"))
    mem_var = state.get_variable(module_scope, simple_context, Variable("mem"))
    rep_node = state.normal_node(rep_var)
    mem_node = state.normal_node(mem_var)
    pfg = state.pointer_flow_graph
    pfg.add_edge(PointerFlowEdge(rep_node, mem_node, PointerFlowKind.NORMAL))
    pfg.add_edge(PointerFlowEdge(mem_node, rep_node, PointerFlowKind.NORMAL))

    objs = [
        AbstractObject(simple_context, AllocSite(f"obj_{i}", AllocKind.OBJECT)) for i in range(4)
    ]
    rep_pts = PointsToSet.from_objects(objs[:2], arena=arena)
    mem_pts = PointsToSet.from_objects(objs[:4], arena=arena)
    sum_objs = [summarize_object(o) for o in objs]
    sum_rep_pts = PointsToSet.from_objects(sum_objs[:2], arena=arena)
    sum_mem_pts = PointsToSet.from_objects(sum_objs[:3], arena=arena)
    state.replace_points_to(rep_node, sum_mem_pts)
    state.replace_points_to(rep_var, sum_mem_pts)
    state.replace_points_to(mem_node, sum_mem_pts)
    state.replace_points_to(mem_var, sum_mem_pts)
    pfg.redirect_node(mem_node, rep_node)

    # First verify _apply_dynamic syncs both rep and redirected member down to
    # the capped summary set even when ``summarized - current`` is empty.
    solver._apply_dynamic(module_scope, rep_node, PointsToSet.singleton(sum_objs[3], arena=arena))
    assert rep_node in solver._widened_points_to_nodes
    assert state.get_points_to(mem_node) == state.get_points_to(rep_node)
    assert state.get_points_to(mem_var) == state.get_points_to(rep_var)
    assert len(state.get_points_to(mem_var)) == 2

    # Also verify _eliminate_pfg_cycles keeps a stale redirected member aligned
    # when collapsing an additional edge into the widened representative.
    extra_var = state.get_variable(module_scope, simple_context, Variable("extra"))
    extra_node = state.normal_node(extra_var)
    pfg.add_edge(PointerFlowEdge(rep_node, extra_node, PointerFlowKind.NORMAL))
    pfg.add_edge(PointerFlowEdge(extra_node, rep_node, PointerFlowKind.NORMAL))
    state.replace_points_to(mem_node, mem_pts)
    state.replace_points_to(mem_var, mem_pts)
    state.replace_points_to(extra_node, sum_rep_pts)
    state.replace_points_to(extra_var, sum_rep_pts)
    solver._eliminate_pfg_cycles()
    rep = pfg.get_representative(rep_node)
    assert state.get_points_to(mem_node) == state.get_points_to(rep)
    assert state.get_points_to(mem_var) == state.get_points_to(rep.var)
    assert state.get_points_to(extra_node) == state.get_points_to(rep)
    assert state.get_points_to(extra_var) == state.get_points_to(rep.var)
    # Restore canonical ``rep_node`` state for the hydration check below.
    pfg._redirections.clear()
    pfg._scc_members.clear()
    pfg.redirect_node(mem_node, rep_node)
    state.replace_points_to(rep_node, rep_pts)
    state.replace_points_to(rep_var, rep_pts)
    state.replace_points_to(mem_node, rep_pts)
    state.replace_points_to(mem_var, rep_pts)
    solver._widened_points_to_nodes.add(rep_node)

    # Simulate summary hydration writing stale extra objects directly onto a
    # redirected SCC member (as solver/modules.py:420 can do).
    extra = AbstractObject(simple_context, AllocSite("obj_extra", AllocKind.OBJECT))
    stale_mem_pts = mem_pts.union(PointsToSet.singleton(extra, arena=arena))
    orig_super = solver.__class__.__mro__[1]._hydrate_scc_payload
    try:

        def _fake_hydrate(
            self, payload, *, summary, module_ir, is_summary_solver, handle_closability
        ):
            state._env[mem_var] = stale_mem_pts
            state._env[mem_node] = stale_mem_pts

        solver.__class__.__mro__[1]._hydrate_scc_payload = _fake_hydrate
        solver._hydrate_scc_payload(
            None,
            summary=None,
            module_ir=None,
            is_summary_solver=False,
            handle_closability=True,
        )
    finally:
        solver.__class__.__mro__[1]._hydrate_scc_payload = orig_super

    assert state._env[mem_var] == state._env[rep_var]
    assert state._env[mem_node] == state._env[rep_node]
    assert len(state._env[mem_var]) == 2
    queued = []
    while state._worklist:
        queued.append(state._worklist.pop())
    assert any(item[1] == rep_node for item in queued)


def test_module_globals_readonly_skips_dynamic_back_edges_but_write_activates() -> None:
    readonly_src = """
class Sentinel: pass
x = Sentinel()
snapshot = list(globals().items())
y = 1
"""
    res_ro = PointerAnalysis(readonly_src, k=1).run()
    pfg = res_ro.state.pointer_flow_graph
    y_edges = [
        e
        for e in pfg.get_edges()
        if isinstance(e.target, NormalNode)
        and getattr(e.target.var.content, "name", None) == "y"
        and "elem_only" in str(e.source)
    ]
    assert not y_edges
    assert validate_analysis(res_ro).valid

    write_src = """
class Marker: pass
m = Marker()
g = globals()
k = input()
g[k] = m
loaded = target
"""
    res_w = PointerAnalysis(write_src, k=1).run()
    assert res_w.points_to("m") <= res_w.points_to("loaded")


def test_pydantic_field_info_does_not_leak_missing_sentinel() -> None:
    source = """
from pydantic import BaseModel, Field

class Payload: pass

class M(BaseModel):
    req: Payload = Field(description="required")
    opt: Payload = Field(default=Payload())

m = M(req=Payload())
req_val = m.req
opt_val = m.opt
"""
    res = PointerAnalysis(source, k=1).run()
    req_pts = res.points_to("req_val")
    opt_pts = res.points_to("opt_val")
    assert any("Payload" in o for o in req_pts)
    assert any("Payload" in o for o in opt_pts)
    assert not any("_MissingSentinel" in o for o in req_pts)
    assert not any("_MissingSentinel" in o for o in opt_pts)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_zip_single_star_unpacks_precise_tuple_and_falls_back_on_list(policy: str) -> None:
    source = """
class T0: pass
class T1: pass
class T2: pass

# Precise TupleObject with literal_length=None (exercises _handle_single_star_zip directly).
fields = next(zip([[T0()]], [[T1()]], [[T2()]]))
for a, b, c in zip(*fields):
    out_a = a
    out_b = b
    out_c = c

dynamic_rows = [[T0(), T1()]]
z_dyn = list(zip(*dynamic_rows))[0]
dyn0 = z_dyn[0]
dyn1 = z_dyn[1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    out_a = res.points_to("out_a")
    out_b = res.points_to("out_b")
    out_c = res.points_to("out_c")
    assert any("T0()" in o for o in out_a)
    assert not any("T1()" in o or "T2()" in o for o in out_a)
    assert any("T1()" in o for o in out_b)
    assert not any("T0()" in o or "T2()" in o for o in out_b)
    assert any("T2()" in o for o in out_c)
    assert not any("T0()" in o or "T1()" in o for o in out_c)
    for name in ("dyn0", "dyn1"):
        pts = res.points_to(name)
        assert any("T0()" in o for o in pts)
        assert any("T1()" in o for o in pts)


def test_collect_statistics_memoizes_scope_filename_and_stub_checks() -> None:
    calls = 0

    class _CountingStmt:
        def get_filename(self) -> str:
            nonlocal calls
            calls += 1
            return "/repo/src/app.py"

    class _FakeScope:
        stmt = _CountingStmt()
        module = None

    scope = _FakeScope()
    token = _SCOPE_CACHE_VAR.set(({}, {}))
    try:
        assert _is_stub_scope(scope) is False
        assert _is_stub_scope(scope) is False
        assert _scope_filename(scope) == "/repo/src/app.py"
        assert calls == 1
    finally:
        _SCOPE_CACHE_VAR.reset(token)

    res = PointerAnalysis("x = 1\ny = x\n").run()
    collect_statistics(res)
    assert _SCOPE_CACHE_VAR.get() is None
