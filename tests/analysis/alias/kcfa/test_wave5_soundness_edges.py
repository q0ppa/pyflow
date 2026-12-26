"""Regression tests for Wave 5 k-CFA soundness edges and isolation fixes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.class_hierarchy import (
    ClassHierarchyManager,
    MROError,
    compute_c3_mro,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    ClassObject,
    NativeObject,
    TupleObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor.base_resolution import (
    BaseResolutionProcessor,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.derived.effects import (
    _call_effects,
    _summarize,
    infer_function_effects,
)
from pyflow.analysis.alias.kcfa.derived.modref import ModRefQuery
from pyflow.ir.canonical import (
    BasicBlock,
    ClassMetadata,
    Exit,
    IRScopeGraph,
    ScopeLexicalInfo,
)
from tests.analysis.alias.kcfa.test_mro_hierarchy import _class_obj


def _has_type_substr(result, var_name: str, token: str) -> bool:
    return any(token in str(obj) for obj in result.points_to(var_name))


def _class_from_analysis(code: str, cls_name: str) -> tuple[SimpleNamespace, object, ClassObject]:
    result = PointerAnalysis(code, k=1).run()
    raw_query = result.raw.query()
    state = raw_query._state
    cls_objs = [
        o
        for _, pts in result.relations.bindings()
        for o in pts
        if isinstance(o, ClassObject) and o.ir.name == cls_name
    ]
    assert cls_objs, f"expected ClassObject for {cls_name}"
    owner = cls_objs[0]
    incomplete_scopes: list[object] = []

    def _mark_semantic_incomplete(*, scopes=(), **_kwargs):
        incomplete_scopes.extend(scopes)

    solver = SimpleNamespace(
        state=state,
        _unknown_tracker=raw_query._unknown_tracker,
        incomplete_scopes=incomplete_scopes,
        mark_semantic_incomplete=_mark_semantic_incomplete,
        is_semantic_complete=lambda: not incomplete_scopes,
        unknown_details=raw_query.get_unknown_details,
        handle_new_points_to=lambda var_ctx, scope, pts: state.set_points_to(var_ctx, pts),
    )
    return solver, owner.container_scope, owner


# ---------------------------------------------------------------------------
# 1. ClassHierarchyManager.add_class consistency & cyclic compute_c3_mro
# ---------------------------------------------------------------------------


def test_add_class_on_existing_class_keeps_bases_and_subclasses_consistent() -> None:
    hierarchy = ClassHierarchyManager()
    base_a = _class_obj("BaseA")
    base_b = _class_obj("BaseB")
    child = _class_obj("Child", ["BaseA"])

    bases_arg = [base_a]
    hierarchy.add_class(base_a)
    hierarchy.add_class(base_b)
    hierarchy.add_class(child, bases_arg)
    # External mutation of the passed list must not corrupt stored bases.
    bases_arg.append(base_b)
    assert hierarchy.get_bases(child) == [base_a]
    assert hierarchy.get_mro(child) == [child, base_a]

    # Re-calling add_class on an existing class must not add dangling subclass edges.
    hierarchy.add_class(child, [base_b])
    assert hierarchy.get_bases(child) == [base_a]
    assert hierarchy.get_subclasses(base_a) == [child]
    assert hierarchy.get_subclasses(base_b) == []
    assert hierarchy.get_mro(child) == [child, base_a]


def test_update_bases_registers_unseen_class_and_copies_bases() -> None:
    hierarchy = ClassHierarchyManager()
    base = _class_obj("Base")
    child = _class_obj("Child", ["Base"])

    bases_arg = [base]
    hierarchy.update_bases(child, bases_arg)
    bases_arg.clear()

    assert hierarchy.has_class(child)
    assert hierarchy.get_bases(child) == [base]
    assert hierarchy.get_subclasses(base) == [child]
    assert hierarchy.lookup_class_by_name("Child") == {child}


def test_compute_c3_mro_raises_on_self_and_mutual_cycles() -> None:
    hierarchy_self = ClassHierarchyManager()
    self_cls = _class_obj("Self")
    hierarchy_self.add_class(self_cls, [self_cls])
    with pytest.raises(MROError, match="cyclic"):
        compute_c3_mro(self_cls, hierarchy_self)

    hierarchy_pair = ClassHierarchyManager()
    a = _class_obj("A")
    b = _class_obj("B")
    c = _class_obj("C")
    hierarchy_pair.add_class(a)
    hierarchy_pair.add_class(b)
    hierarchy_pair.add_class(c)
    hierarchy_pair.update_bases(a, [b])
    hierarchy_pair.update_bases(b, [a])
    hierarchy_pair.update_bases(c, [a])

    with pytest.raises(MROError, match="cyclic"):
        compute_c3_mro(a, hierarchy_pair)
    with pytest.raises(MROError, match="cyclic"):
        compute_c3_mro(c, hierarchy_pair)


# ---------------------------------------------------------------------------
# 2. BaseResolutionProcessor dynamic-length / non-class __mro_entries__
# ---------------------------------------------------------------------------


def test_base_resolution_dynamic_length_tuple_publishes_owner_and_marks_incomplete() -> None:
    code = """
class Target:
    pass
"""
    solver, scope, owner = _class_from_analysis(code, "Target")
    target_var = Variable(name="$deferred_owner", kind=VariableKind.TEMPORARY)
    target_ctx = solver.state.get_variable(scope, scope.context, target_var)
    solver.state.defer_class_binding(owner, scope, target_ctx)

    dyn_tuple_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="dyn_mro_tuple", name="dyn_mro_tuple", kind="function"),
        blocks=(BasicBlock(block_id=0, instrs=(), terminator=Exit()),),
        class_meta=ClassMetadata(),
    )
    dyn_tuple = TupleObject(
        context=scope.context,
        alloc_site=AllocSite(stmt=dyn_tuple_ir, kind=AllocKind.TUPLE, positions_complete=False),
    )

    proc = BaseResolutionProcessor()
    proc._apply_result_candidates(
        solver,
        scope,
        owner,
        0,
        PointsToSet.singleton(dyn_tuple, arena=solver.state.arena),
    )

    assert () in solver.state._effective_base_sequences[(owner, 0)]
    assert not solver.is_semantic_complete()
    assert any(
        "cannot determine __mro_entries__ tuple length" in item.get("message", "")
        for item in solver.unknown_details()
    )
    pending_after = solver.state._pending_class_bindings.get(owner, [])
    assert pending_after == []


def test_base_resolution_non_class_tuple_element_publishes_owner_and_marks_incomplete() -> None:
    code = """
class Target:
    pass
"""
    solver, scope, owner = _class_from_analysis(code, "Target")
    elem_var = Variable(name="$non_class_mro_elem", kind=VariableKind.TEMPORARY)
    elem_ctx = solver.state.get_variable(scope, scope.context, elem_var)
    native_obj = NativeObject(
        context=scope.context,
        alloc_site=AllocSite(stmt=owner.ir, kind=AllocKind.NATIVE),
        access_path="external.Base",
    )
    solver.handle_new_points_to(
        elem_ctx,
        scope,
        PointsToSet.singleton(native_obj, arena=solver.state.arena),
    )

    proc = BaseResolutionProcessor()
    proc._refresh_element_sequences(solver, scope, owner, 0, (elem_var,))

    assert () in solver.state._effective_base_sequences[(owner, 0)]
    assert not solver.is_semantic_complete()
    assert any(
        "__mro_entries__ tuple contains a non-class value" in item.get("message", "")
        for item in solver.unknown_details()
    )


# ---------------------------------------------------------------------------
# 3. _dynamic_eval.py exec/eval namespace variable completeness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        """
g = {}
l = {}
exec("x = 1", g, l)
""",
        """
g = {}
l = {}
eval("x", g, l)
""",
        """
g = {}
l = {}
exec("x = 1", globals=g, locals=l)
""",
        """
g = {}
eval("x", globals=g)
""",
    ],
)
def test_exec_eval_namespace_marks_globals_and_locals_incomplete(snippet: str) -> None:
    res = PointerAnalysis(snippet, k=1).run()
    assert not res.complete
    assert any(r["kind"] == "dynamic_code_namespace" for r in res.incomplete_reasons())
    g_query = res.points_to_query("g")
    assert any(r["kind"] == "dynamic_code_namespace" for r in g_query.reasons)
    if "l = {}" in snippet:
        l_query = res.points_to_query("l")
        assert any(r["kind"] == "dynamic_code_namespace" for r in l_query.reasons)


# ---------------------------------------------------------------------------
# 4. derived/effects.py cached vs uncached parity
# ---------------------------------------------------------------------------


def test_derived_effects_cached_matches_uncached_summary() -> None:
    code = """
counter = 0

class Box:
    def __init__(self, v):
        self.v = v

def make_closure(start):
    x = start
    def bump(box):
        nonlocal x
        global counter
        counter = counter + 1
        x = x + 1
        box.v = x
        return box
    return bump

b = Box(1)
fn = make_closure(2)
out = fn(b)
"""
    res = PointerAnalysis(code, k=1).run()
    query = ModRefQuery(res)
    cached_facts = infer_function_effects(query)
    external, gaps = _call_effects(query)
    functions = [s for s in query.scopes if getattr(s.stmt, "func_meta", None)]
    uncached = [_summarize(query, s, external, gaps) for s in functions]
    uncached.sort(key=lambda s: (s.function, s.context, s.effects))
    assert cached_facts.summaries == tuple(uncached)
    assert cached_facts.to_dict()["summaries"] == [s.to_dict() for s in uncached]


# ---------------------------------------------------------------------------
# 5. collections.defaultdict and OrderedDict isolation & soundness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_collections_defaultdict_and_ordereddict_isolation(policy: str) -> None:
    code = """
from collections import defaultdict, OrderedDict

class A: pass
class B: pass
class Custom: pass

class SubDD(defaultdict):
    def __missing__(self, key):
        return Custom()

dd1 = defaultdict(list, {"a": A()})
dd2 = defaultdict(set, {"b": B()})
dd3 = defaultdict(A)
dd4 = defaultdict(B)
dd_none = defaultdict(list, {"k": None})
sub = SubDD(int)
od1 = OrderedDict({"a": A()})
od2 = OrderedDict({"b": B()})

r1 = dd1["a"]
r2 = dd2["b"]
r3 = dd3["x"]
r4 = dd4["y"]
rn = dd_none["k"]
r_sub = sub["missing"]
o1 = od1["a"]
o2 = od2["b"]
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()

    assert _has_type_substr(res, "r1", "<__main__.A>")
    assert _has_type_substr(res, "r1", "AllocKind.LIST")
    assert not _has_type_substr(res, "r1", "<__main__.B>")
    assert not _has_type_substr(res, "r1", "AllocKind.SET")

    assert _has_type_substr(res, "r2", "<__main__.B>")
    assert _has_type_substr(res, "r2", "AllocKind.SET")
    assert not _has_type_substr(res, "r2", "<__main__.A>")
    assert not _has_type_substr(res, "r2", "AllocKind.LIST")

    assert _has_type_substr(res, "r3", "<__main__.A>")
    assert not _has_type_substr(res, "r3", "<__main__.B>")

    assert _has_type_substr(res, "r4", "<__main__.B>")
    assert not _has_type_substr(res, "r4", "<__main__.A>")

    assert _has_type_substr(res, "rn", "<const:None:")
    assert _has_type_substr(res, "rn", "AllocKind.LIST")

    assert _has_type_substr(res, "r_sub", "<__main__.Custom>")

    assert _has_type_substr(res, "o1", "<__main__.A>")
    assert not _has_type_substr(res, "o1", "<__main__.B>")
    assert _has_type_substr(res, "o2", "<__main__.B>")
    assert not _has_type_substr(res, "o2", "<__main__.A>")
