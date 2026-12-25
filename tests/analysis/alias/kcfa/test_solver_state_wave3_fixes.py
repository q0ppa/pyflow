"""Regression and parity tests for Wave 3 solver/state/summary/derived optimizations."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.class_hierarchy import MROError
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    ConstraintManager,
    CopyConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext, Ctx, Scope
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.module_summary import SCCSummaryPayload
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    InstanceObject,
    MethodObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    NormalNode,
    PointerFlowEdge,
    PointerFlowGraph,
    PointerFlowKind,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import (
    AnalysisArena,
    PointsToSet,
    _iter_masks,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators.base import (
    build_default_propagators,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import PointerSolver
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.modules import _dicts_disjoint
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.relations import (
    FactDelta,
    FactStore,
    PointsToRelation,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRef
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.derived.modref import ModRefQuery
from pyflow.analysis.alias.kcfa.ir import IRModule


def _ctx() -> CallStringContext:
    return CallStringContext(call_sites=(), k=1)


def _site(label: str, kind: AllocKind = AllocKind.OBJECT) -> AllocSite:
    return AllocSite(label, kind)


@dataclass(frozen=True)
class _MethodIR:
    label: str
    is_class_method: bool


def _make_method(ctx: CallStringContext, label: str, *, is_class_method: bool) -> MethodObject:
    ir = _MethodIR(label=label, is_class_method=is_class_method)
    cls_obj = ClassObject(ctx, _site(f"cls:{label}", AllocKind.CLASS), None, ir)
    return MethodObject(ctx, AllocSite(ir, AllocKind.METHOD), None, ir, cls_obj, None)


def _make_scope(name: str, ctx: CallStringContext, parent: Scope | None = None) -> Scope:
    mod = IRModule.empty(name, name=name, filename=f"{name}.py")
    return Scope.new(None, parent, ctx, mod, None)


def test_points_to_singleton_cache_and_mask_order_parity() -> None:
    arena = AnalysisArena()
    ctx = _ctx()
    o1 = AbstractObject(ctx, _site("o1"))
    o2 = AbstractObject(ctx, _site("o2"))
    o_cm = _make_method(ctx, "cm", is_class_method=True)
    o_im = _make_method(ctx, "im", is_class_method=False)

    s1_a = PointsToSet.singleton(o1, arena=arena)
    s1_b = PointsToSet.singleton(o1, arena=arena)
    assert s1_a is s1_b
    assert list(s1_a) == [o1]
    assert s1_a.objects == frozenset({o1})
    assert s1_a.classmethods == frozenset()
    assert s1_a.instancemethods == frozenset()

    s_cm = PointsToSet.singleton(o_cm, arena=arena)
    s_im = PointsToSet.singleton(o_im, arena=arena)
    assert s_cm is PointsToSet.singleton(o_cm, arena=arena)
    assert s_im is PointsToSet.singleton(o_im, arena=arena)
    assert s_cm.classmethods == frozenset({o_cm})
    assert s_im.instancemethods == frozenset({o_im})

    # Pre-interned object before first singleton() call still populates cache cleanly.
    o3 = AbstractObject(ctx, _site("o3"))
    arena.intern(o3)
    s3_a = PointsToSet.singleton(o3, arena=arena)
    s3_b = PointsToSet.singleton(o3, arena=arena)
    assert s3_a is s3_b

    # Cached tuple iteration matches _iter_masks order: classmethods, instancemethods, objs.
    combined = PointsToSet.from_objects((o1, o2, o_cm, o_im, o3), arena=arena)
    expected = list(
        _iter_masks(
            arena._id_to_obj,
            combined.classmethods_mask,
            combined.instancemethods_mask,
            combined.objs_mask,
        )
    )
    assert list(combined) == expected
    assert list(combined) == expected  # hits _iter_tuple cache
    assert combined.objects == frozenset({o1, o2, o3})
    assert combined.classmethods == frozenset({o_cm})
    assert combined.instancemethods == frozenset({o_im})


def test_get_variable_ssa_and_global_fast_paths_and_create_false() -> None:
    state = PointerAnalysisState()
    ctx = _ctx()
    mod_scope = _make_scope("mod", ctx)
    fn_scope = Scope.new(
        None, mod_scope, ctx, IRModule.empty("fn", name="fn", filename="mod.py"), None
    )

    for idx, kind in enumerate(
        (VariableKind.LOCAL, VariableKind.PARAMETER, VariableKind.TEMPORARY)
    ):
        name = f"x_{idx}"
        ssa_var = Variable(name, kind, ssa_version=2)
        preview = state.get_variable(fn_scope, ctx, ssa_var, create=False)
        assert (name, 2) not in state._heap.heap.get((ctx, fn_scope), {})
        created = state.get_variable(fn_scope, ctx, ssa_var)
        assert created == preview
        assert state.get_variable(fn_scope, ctx, ssa_var) is created

    # Global SSA variable resolves to module scope and skips local bucket.
    g_ssa = Variable("g", VariableKind.GLOBAL, ssa_version=3)
    g_preview = state.get_variable(fn_scope, ctx, g_ssa, create=False)
    assert g_preview.scope is mod_scope
    assert (mod_scope,) not in state._heap.heap
    g_created = state.get_variable(fn_scope, ctx, g_ssa)
    assert g_created == g_preview
    assert state.get_variable(fn_scope, ctx, g_ssa) is g_created


def test_set_points_to_subset_superset_and_normal_node_sync() -> None:
    state = PointerAnalysisState()
    ctx = _ctx()
    scope = _make_scope("m", ctx)
    cvar = Ctx(ctx, scope, Variable("v", VariableKind.LOCAL))
    node = NormalNode(cvar)
    o1 = AbstractObject(ctx, _site("o1"))
    o2 = AbstractObject(ctx, _site("o2"))
    o3 = AbstractObject(ctx, _site("o3"))
    p1 = PointsToSet.singleton(o1, arena=state.arena)
    p12 = PointsToSet.from_objects((o1, o2), arena=state.arena)
    p23 = PointsToSet.from_objects((o2, o3), arena=state.arena)

    assert state.set_points_to(cvar, p1) is True
    assert state.set_points_to(node, p1) is False
    assert state._env[node] is p1
    assert state.set_points_to(cvar, p12) is True
    assert state._env[cvar] is p12
    assert state.set_points_to(cvar, p23) is True
    assert set(state._env[cvar]) == {o1, o2, o3}
    assert state.set_points_to(cvar, p1) is False


def test_record_object_attr_field_and_protocol_listener() -> None:
    state = PointerAnalysisState()
    ctx = _ctx()
    obj = AbstractObject(ctx, _site("inst"))
    hits = []
    dep_hits = []
    state.dependencies.subscribe(
        "attr-watch", (("object-attr-fields", obj),), lambda: dep_hits.append(1), run_initial=False
    )

    state.record_object_attr_field(obj, attr("$internal"))
    state.record_object_attr_field(obj, attr("__pyflow_comp_0"))
    state.record_object_attr_field(obj, attr("real_attr"))
    state.record_object_attr_field(obj, attr("real_attr"))
    assert state._object_attr_fields[obj] == {"real_attr"}
    while state.dependencies.has_pending():
        state.dependencies.run_next()
    assert dep_hits == [1]

    hook = attr("__get__")
    state.register_protocol_field_listener(obj, hook, lambda: hits.append("a"))
    state.register_protocol_field_listener(obj, hook, lambda: hits.append("b"))
    assert hits == []
    state._notify_field_population(state.raw_field(None, ctx, obj, hook).content)
    assert hits == ["a", "b"]
    state.register_protocol_field_listener(obj, hook, lambda: hits.append("c"))
    assert hits == ["a", "b", "c"]


def test_points_to_relation_iter_local_deltas_cache_invalidation() -> None:
    arena = AnalysisArena()
    other_arena = AnalysisArena()
    empty = PointsToSet.empty(arena)
    ctx = _ctx()
    o1 = AbstractObject(ctx, _site("o1"))
    o2 = AbstractObject(ctx, _site("o2"))
    o3 = AbstractObject(ctx, _site("o3"))
    p1 = PointsToSet.singleton(o1, arena=arena)
    p12 = PointsToSet.from_objects((o1, o2), arena=arena)
    p123 = PointsToSet.from_objects((o1, o2, o3), arena=arena)

    store = FactStore(track_local=True)
    rel = PointsToRelation(name="pts", empty_pts=empty)
    store.register(rel)

    rel.data["a"] = p12
    rel.record_write("a", p12, None)
    rel.data["b"] = p1
    rel.record_write("b", p1, None)
    # Initial build + repeated cache hit
    assert dict(rel.iter_local_deltas(empty)) == {"a": p12, "b": p1}
    assert dict(rel.iter_local_deltas(empty)) == {"a": p12, "b": p1}

    # Baseline update invalidates cached deltas for matching dirty keys.
    rel.record_hydrated_baseline("a", p1)
    rel.record_hydrated_batch({"b": p1, "unused": p1})
    d1 = dict(rel.iter_local_deltas(empty))
    assert list(d1.keys()) == ["a"]
    assert set(d1["a"]) == {o2}

    # Local write invalidates cached entry for updated key.
    rel.data["a"] = p123
    rel.record_write("a", p123, p12)
    d2 = dict(rel.iter_local_deltas(empty))
    assert set(d2["a"]) == {o2, o3}

    # Hydrate invalidates cached entry when external value subsumes local key.
    rel.hydrate({"a": p123}, mark_hydrated=True)
    assert dict(rel.iter_local_deltas(empty)) == {}

    # Cross-arena baseline still computes exact difference.
    rel.record_hydrated_baseline("c", PointsToSet.singleton(o1, arena=other_arena))
    rel.data["c"] = p12
    rel.record_write("c", p12, None)
    d3 = dict(rel.iter_local_deltas(empty))
    assert set(d3["c"]) == {o2}


def test_constraints_add_and_pfg_add_edge_dedup_and_nodes() -> None:
    ctx = _ctx()
    scope = _make_scope("m", ctx)
    v1 = Variable("a", VariableKind.LOCAL)
    v2 = Variable("b", VariableKind.LOCAL)
    c1 = CopyConstraint(v1, v2)
    cm = ConstraintManager()
    assert cm.add(scope, v1, c1) is True
    assert cm.add(scope, v1, c1) is False
    assert cm.get_by_variable(v1) == [c1]
    assert cm.get_by_type(CopyConstraint) == [c1]

    n1 = NormalNode(Ctx(ctx, scope, v1))
    n2 = NormalNode(Ctx(ctx, scope, v2))
    edge = PointerFlowEdge(n1, n2, PointerFlowKind.NORMAL)
    pfg = PointerFlowGraph()
    assert pfg.add_edge(edge) is True
    assert pfg.add_edge(edge) is False
    assert n1 in pfg.nodes and n2 in pfg.nodes
    assert pfg.normal_succs(n1) == {n2}


def test_dicts_disjoint_and_hydrate_scc_payload_bucket_merge() -> None:
    small = {i: i for i in range(5)}
    large_disjoint = {i + 100: i for i in range(500)}
    large_overlap = {**large_disjoint, 3: 3}
    assert _dicts_disjoint(small, large_disjoint) is True
    assert _dicts_disjoint(large_disjoint, small) is True
    assert _dicts_disjoint(small, large_overlap) is False
    assert _dicts_disjoint(large_overlap, small) is False
    assert _dicts_disjoint({}, small) is True

    solver = PointerSolver(
        PointerAnalysisState(), Config(), build_default_propagators(index_sensitive=True)
    )
    state = solver.state
    ctx = _ctx()
    scope = _make_scope("m", ctx)
    existing_var = Ctx(ctx, scope, Variable("x", VariableKind.LOCAL))
    new_var1 = Ctx(ctx, scope, Variable("y", VariableKind.LOCAL))
    new_var2 = Ctx(ctx, scope, Variable("z", VariableKind.LOCAL))
    state._heap.heap[(ctx, scope)] = {"x": existing_var}
    o1 = ConstantObject(ctx, _site("o1", AllocKind.CONSTANT), 1)
    pts = PointsToSet.singleton(o1, arena=state.arena)
    shadow = Ctx(ctx, scope, Variable("x", VariableKind.LOCAL))
    payload = SCCSummaryPayload(
        scc_uid=("wave3",),
        imported_modules=(),
        fact_delta=FactDelta(),
        scope_vars={new_var1: pts, new_var2: pts},
        query_scope_vars={},
        heap_fields={},
        pfg_node_pts={},
        pfg_edges=(),
        constraints=(),
        call_edges=(),
        dynamic_attr_readers=(),
        guard_constraints=(),
        unknown_records=(),
        incomplete_variables={},
        incomplete_scopes={},
        global_incomplete_reasons=(),
        fixpoint_complete=True,
        arena=state.arena,
        var_reg_buckets=(((ctx, scope), {"x": shadow, "y": new_var1, "z": new_var2}),),
    )
    solver._hydrate_scc_payload(
        payload,
        summary=None,
        module_ir=None,
        is_summary_solver=False,
        handle_closability=False,
    )
    bucket = state._heap.heap[(ctx, scope)]
    assert bucket["x"] is existing_var
    assert bucket["y"] is new_var1
    assert bucket["z"] is new_var2
    assert state._env[new_var1] is pts


def test_c3_mro_for_bases_diamond_duplicates_and_cycle() -> None:
    state = PointerAnalysisState()
    tu = state.types
    a = TypeRef.builtin("A")
    b = TypeRef.builtin("B")
    c = TypeRef.builtin("C")
    d = TypeRef.builtin("D")
    obj = TypeRef.builtin("object")

    assert tu.c3_mro_for_bases((b, c), ((b, a, obj), (c, a, obj))) == (b, c, a, obj)
    assert tu.c3_mro_for_bases((), ()) == ()
    with pytest.raises(MROError):
        tu.c3_mro_for_bases((a, b), ((a, b), (b, a)))
    with pytest.raises(MROError):
        tu.c3_mro_for_bases((d, d), ((d, d),))


def test_modref_paths_cache_and_mutation_isolation() -> None:
    source = """
class Node:
    def __init__(self, next_node=None):
        self.next = next_node

leaf = Node()
mid = Node(leaf)
root = Node(mid)
other = Node(leaf)
"""
    result = PointerAnalysis(source).run()
    query = ModRefQuery(result)
    roots = [o for o in result.points_to("root") if isinstance(o, InstanceObject)]
    others = [o for o in result.points_to("other") if isinstance(o, InstanceObject)]
    p_single_1 = query.paths(roots)
    p_single_2 = query.paths(roots)
    assert p_single_1 == p_single_2
    assert p_single_1 is not p_single_2
    p_single_1.clear()
    assert query.paths(roots) == p_single_2

    p_multi_1 = query.paths(roots + others)
    p_multi_2 = query.paths(list(reversed(roots + others)))
    assert p_multi_1 == p_multi_2
    assert p_multi_1 is not p_multi_2
    assert query.paths([]) == {}
    assert query.paths(o for o in roots) == p_single_2


def test_completeness_index_parity_with_object_gap_propagation() -> None:
    source = """
def unknown_mutator(x):
    return missing_fn(x)

class Box:
    def __init__(self):
        self.inner = []

b1 = Box()
b2 = Box()
unknown_mutator(b1)
v1 = b1.inner
v2 = b2.inner
"""
    result = PointerAnalysis(source).run()
    comp_v1 = result.completeness.for_variable("v1")
    comp_v2 = result.completeness.for_variable("v2")
    assert comp_v1.complete is False
    assert comp_v2.complete is True

    # FIFO vs LIFO schedule parity on the same program.
    fifo = PointerAnalysis(source, worklist_policy="fifo").run()
    lifo = PointerAnalysis(source, worklist_policy="lifo").run()
    assert {str(o) for o in fifo.points_to("v1")} == {str(o) for o in lifo.points_to("v1")}
    assert {str(o) for o in fifo.points_to("v2")} == {str(o) for o in lifo.points_to("v2")}
    assert fifo.completeness.for_variable("v1") == lifo.completeness.for_variable("v1")
    assert fifo.completeness.for_variable("v2") == lifo.completeness.for_variable("v2")
