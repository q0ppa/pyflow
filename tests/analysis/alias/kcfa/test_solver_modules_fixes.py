"""Regression tests for solver, modular summary, query, and config fixes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import CopyConstraint
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext, Ctx, Scope
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.module_summary import (
    ModuleSummary,
    SCCSummaryPayload,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    ConstantObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    GuardNode,
    NormalNode,
    PointerFlowEdge,
    PointerFlowKind,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators.base import (
    build_default_propagators,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import PointerSolver
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.relations import FactDelta
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.utils.scc import extract_nontrivial_sccs, nuutila_sccs
from pyflow.analysis.alias.kcfa.world.scope_manager import ModuleGraph


def _make_solver(max_points_to_size: int | None = None) -> PointerSolver:
    cfg = Config(max_points_to_size=max_points_to_size)
    state = PointerAnalysisState()
    return PointerSolver(state, cfg, build_default_propagators(index_sensitive=True))


def _make_scope(name: str, ctx: CallStringContext) -> Scope:
    mod = IRModule.empty(name, name=name, filename=f"{name}.py")
    return Scope.new(None, None, ctx, mod, None)


@dataclass(frozen=True)
class _HashableMod:
    name: str


def test_modular_summary_hydration_fires_once_by_source(tmp_path: Path) -> None:
    """Late class attr / __getattr__ writes fire subscribe_once_nonempty listeners."""
    (tmp_path / "a.py").write_text("class Host: pass\ninst = Host()\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("import a\nr = a.inst.x\n", encoding="utf-8")
    (tmp_path / "b.py").write_text(
        "import a\nclass Secret: pass\ndef ga(self, name):\n    return Secret()\n"
        "a.Host.__getattr__ = ga\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("import a, c, b\nout = c.r\n", encoding="utf-8")

    mod = PointerAnalysis.from_project(
        tmp_path / "main.py", project_path=tmp_path, modular_summaries=True
    ).run()
    nomod = PointerAnalysis.from_project(
        tmp_path / "main.py", project_path=tmp_path, modular_summaries=False
    ).run()
    assert any("Secret()" in obj for obj in mod.points_to("out"))
    assert any("Secret()" in obj for obj in nomod.points_to("out"))
    assert any(key[0] == "hydrated-class-reads" for key in mod.state.dependencies._fired_once_keys)

    p2 = tmp_path / "attr_case"
    p2.mkdir()
    (p2 / "a.py").write_text("class Host: pass\ninst = Host()\n", encoding="utf-8")
    (p2 / "c.py").write_text("import a\nr = a.inst.x\n", encoding="utf-8")
    (p2 / "b.py").write_text(
        "import a\nclass Secret: pass\na.Host.x = Secret()\n",
        encoding="utf-8",
    )
    (p2 / "main.py").write_text("import a, c, b\nout = c.r\n", encoding="utf-8")

    mod_attr = PointerAnalysis.from_project(
        p2 / "main.py", project_path=p2, modular_summaries=True
    ).run()
    assert any("Secret()" in obj for obj in mod_attr.points_to("out"))
    assert any(
        key[0] == "hydrated-class-reads" for key in mod_attr.state.dependencies._fired_once_keys
    )


def test_hydrate_scc_payload_respects_once_by_source_for_scope_vars_and_pfg_nodes() -> None:
    """_hydrate_scc_payload must not bulk-bypass subscribe_once_nonempty listeners."""
    solver = _make_solver()
    state = solver.state
    ctx = CallStringContext(call_sites=(), k=1)
    scope = _make_scope("m", ctx)
    var = Ctx(ctx, scope, Variable("late_once", VariableKind.GLOBAL))
    guard_node = GuardNode(lambda _e, pts: pts)
    obj = ConstantObject(ctx, AllocSite("late", AllocKind.CONSTANT), 42)
    pts = PointsToSet.singleton(obj, arena=state.arena)

    fired = []
    state.dependencies.subscribe_once_nonempty("once-var", (var,), lambda: fired.append("var"))
    state.dependencies.subscribe_once_nonempty(
        "once-node", (guard_node,), lambda: fired.append("node")
    )

    payload = SCCSummaryPayload(
        scc_uid=("test-once",),
        imported_modules=(),
        fact_delta=FactDelta(),
        scope_vars={var: pts},
        query_scope_vars={},
        heap_fields={},
        pfg_node_pts={guard_node: pts},
        dynamic_attr_readers=(),
        closed_functions={},
        call_edges=(),
        pfg_edges=(),
        guard_constraints=(),
        constraints=(),
        unknown_records=(),
        incomplete_scopes={},
        incomplete_variables={},
        global_incomplete_reasons=(),
        all_scopes=frozenset(),
        incomplete_budget_vars=frozenset(),
        fixpoint_complete=True,
        frontend_complete=True,
        semantic_complete=True,
        arena=state.arena,
    )
    summary = ModuleSummary(
        module_name="m",
        exports={},
        functions={},
        classes={},
        visible_allocs=frozenset(),
        scc_payload=payload,
    )
    solver._hydrate_scc_payload(
        payload,
        summary=summary,
        module_ir=None,
        is_summary_solver=False,
        handle_closability=False,
    )
    solver.solve_to_fixpoint()
    assert sorted(fired) == ["node", "var"]


def test_unknown_call_argument_mutation_marks_field_reads_incomplete() -> None:
    """Field and subscript reads from objects passed to unknown calls cannot prove non-alias."""
    res = PointerAnalysis("""
class Box: pass
class Secret: pass
class Other: pass
b = Box()
s = Secret()
u = Other()
x = b
unknown_fn(x)
r = b.foo
r2 = r
idx_r = b[0]
""").run()
    assert not res.complete
    assert not res.points_to_query("r").complete
    assert any(reason["kind"] == "callee_empty" for reason in res.points_to_query("r").reasons)
    assert res.alias_status("r", "s") is AliasStatus.UNKNOWN
    assert not res.points_to_query("r2").complete
    assert res.alias_status("r2", "s") is AliasStatus.UNKNOWN
    assert not res.points_to_query("idx_r").complete
    assert res.alias_status("idx_r", "s") is AliasStatus.UNKNOWN
    # Pure variable identity (no field read) remains complete and non-aliasing.
    assert res.points_to_query("b").complete
    assert res.alias_status("b", "s") is AliasStatus.DOES_NOT_ALIAS
    assert res.points_to_query("u").complete
    assert res.alias_status("u", "s") is AliasStatus.DOES_NOT_ALIAS


def test_unknown_call_gap_propagates_to_nested_children_and_bare_calls() -> None:
    """Object gaps propagate transitively through fields and across scopes on bare calls."""
    res = PointerAnalysis("""
class Inner: pass
class Parent: pass
class Secret: pass
p = Parent()
p.child = Inner()
s = Secret()
def touch(obj):
    unknown_fn(obj)
touch(p)
def read_nested(obj):
    return obj.child.foo
r = read_nested(p)
""").run()
    assert not res.points_to_query("r").complete
    assert res.alias_status("r", "s") is AliasStatus.UNKNOWN


def test_conditional_and_post_call_builtin_shadowing_remain_sound() -> None:
    """Only unconditionally pre-use shadowed builtins are skipped."""
    cond = PointerAnalysis("""
if False:
    def open(p):
        return 1
r = open("x")
""").run()
    assert cond.complete
    assert any("open()" in obj for obj in cond.points_to("r"))

    post = PointerAnalysis("""
class A: pass
class B: pass
x = len([A()])
def len(v):
    return B()
""").run()
    assert post.complete
    objs = post.points_to("x")
    assert any("len()" in obj and "INTEGER" in obj for obj in objs)
    assert any("B()" in obj for obj in objs)

    uncond = PointerAnalysis("""
class Custom: pass
def open(p):
    return Custom()
r = open("x")
""").run()
    assert uncond.complete
    objs = uncond.points_to("r")
    assert any("Custom()" in obj for obj in objs)
    assert not any("builtin_instance of 'file'" in obj for obj in objs)


def test_lazy_ir_and_lazy_builtins_resolve_deferred_scope_builtins() -> None:
    """Deferred scopes (e.g. csv._Writer.writerow.<genexpr>) still receive builtins like str."""
    res = PointerAnalysis(
        """
import csv
class F:
    def write(self, s):
        return len(s)
w = csv.writer(F())
w.writerow([1])
""",
        lazy_ir_construction=True,
        lazy_builtins=True,
    ).run()
    assert res.complete
    assert res.unknown_details() == []


def test_super_attribute_probe_suppression_is_scoped() -> None:
    """A variable named ``s`` holding ``super()`` in one scope must not silence another scope."""
    res = PointerAnalysis("""
class Base:
    def ok(self):
        return 1
class Sub(Base):
    def ok(self):
        s = super()
        return s.ok()
class Empty: pass
def unrelated(s):
    return s.does_not_exist()
Sub().ok()
r = unrelated(Empty())
""").run()
    assert not res.complete
    assert not res.points_to_query("r").complete
    assert any(d["kind"] == "callee_empty" for d in res.unknown_details())


def test_widening_non_normal_node_marks_all_downstream_vars_incomplete() -> None:
    """Widening a non-NormalNode must not cap downstream completeness marking at 32 vars."""
    solver = _make_solver(max_points_to_size=1)
    state = solver.state
    ctx = CallStringContext(call_sites=(), k=1)
    scope = _make_scope("w", ctx)
    guard = GuardNode(lambda _e, pts: pts)
    targets = [
        NormalNode(Ctx(ctx, scope, Variable(f"v{i}", VariableKind.LOCAL))) for i in range(40)
    ]
    for node in targets:
        state.pointer_flow_graph.add_edge(PointerFlowEdge(guard, node, PointerFlowKind.NORMAL))
    # Add a cycle back to guard via an intermediate non-normal node to verify visited termination.
    mid = GuardNode(lambda _e, pts: pts)
    state.pointer_flow_graph.add_edge(PointerFlowEdge(guard, mid, PointerFlowKind.NORMAL))
    state.pointer_flow_graph.add_edge(PointerFlowEdge(mid, guard, PointerFlowKind.NORMAL))

    o1 = ConstantObject(ctx, AllocSite("a1", AllocKind.CONSTANT), 1)
    o2 = ConstantObject(ctx, AllocSite("a2", AllocKind.CONSTANT), 2)
    incoming = PointsToSet.from_objects((o1, o2), arena=state.arena)
    solver._widen_points_to_if_needed(guard, incoming)

    for node in targets:
        assert node.var in solver._incomplete_variables


def test_config_record_semantic_events_and_builtin_dedup() -> None:
    """Config exposes record_semantic_events=True by default and BUILTIN_FUNCTIONS is unique."""
    cfg = Config()
    assert cfg.record_semantic_events is True
    assert Config.from_dict(cfg.to_dict()) == cfg
    cfg_off = Config(record_semantic_events=False)
    assert Config.from_dict(cfg_off.to_dict()) == cfg_off
    # Bridge accepts the flag without changing default k=1.
    pa = PointerAnalysis("x = 1\n", record_semantic_events=False)
    assert pa._k == 1
    assert pa._record_semantic_events is False
    assert pa.run().complete

    builtins = PointerSolver.BUILTIN_FUNCTIONS
    assert len(builtins) == len(set(builtins))


def test_module_graph_edge_count_and_extract_nontrivial_sccs() -> None:
    """ModuleGraph._edge_count tracks unique edges and extract_nontrivial_sccs skips singletons."""
    graph = ModuleGraph()
    a, b, c = _HashableMod("a"), _HashableMod("b"), _HashableMod("c")
    graph.add_edge(a, "imp1", b)
    graph.add_edge(a, "imp2", b)  # duplicate (a, b) pair
    graph.add_edge(b, "imp3", c)
    assert graph._edge_count == 2
    assert graph._edge_count == sum(len(v) for v in graph.succs.values())

    adj = {"a": ["b"], "b": ["a"], "c": ["d"], "d": []}
    reps, node_to_rep = nuutila_sccs(["a", "c"], adj.get)
    sccs = extract_nontrivial_sccs(reps, node_to_rep)
    assert len(sccs) == 1
    assert set(sccs[0][1]) == {"a", "b"}
    assert extract_nontrivial_sccs(["a", "b"], {"a": "a", "b": "b"}) == []


def test_dead_guarded_vars_incremental_add_and_discard() -> None:
    """Discarding a dead guarded variable clears its derived target from the index."""
    solver = _make_solver()
    state = solver.state
    ctx = CallStringContext(call_sites=(), k=1)
    scope = _make_scope("d", ctx)
    v_src = Variable("src", VariableKind.LOCAL)
    v_tgt = Variable("tgt", VariableKind.LOCAL)

    state.record_constraint_definition(scope, ctx, CopyConstraint(v_src, v_tgt))
    c_src = state.get_variable(scope, ctx, v_src)
    solver._dead_guarded_vars.add(c_src)
    assert (scope, v_tgt) in solver._dead_guarded_derived_targets()
    assert (scope, v_tgt) in solver._dead_guarded_derived_targets()
    solver._dead_guarded_vars.discard(c_src)
    assert (scope, v_tgt) not in solver._dead_guarded_derived_targets()


def test_completeness_for_memoized_results_and_explicit_scopes() -> None:
    """Repeated completeness_for queries return consistent results across vars and scopes."""
    res = PointerAnalysis("""
def ok():
    return 1
def bad():
    return missing_fn()
a = ok()
b = bad()
""").run()
    query = res.raw.query()
    vars_a = [cv for _, cv, _ in res._iter_named_bindings("a")]
    vars_b = [cv for _, cv, _ in res._iter_named_bindings("b")]
    assert query.completeness_for(vars_a) == query.completeness_for(vars_a)
    assert query.completeness_for(vars_a)[0] is True
    assert query.completeness_for(vars_b) == query.completeness_for(vars_b)
    assert query.completeness_for(vars_b)[0] is False

    solver = _make_solver()
    ctx = CallStringContext(call_sites=(), k=1)
    sc = _make_scope("s", ctx)
    solver.mark_semantic_incomplete(scopes=(sc,), kind="callee_empty", message="missing")
    sq = solver.query()
    assert sq.completeness_for((), scopes=(sc,))[0] is False
    assert sq.completeness_for((), scopes=(sc,)) == sq.completeness_for((), scopes=(sc,))
