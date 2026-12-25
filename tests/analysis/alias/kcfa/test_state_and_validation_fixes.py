"""Regression tests for state, object, context, validation, and statistics fixes."""

import ast
from types import SimpleNamespace

import pytest

from pyflow.analysis.alias.kcfa import (
    AliasStatus,
    HeapAbstraction,
    PointerAnalysis,
    validate_analysis,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa import stable_key
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import (
    CallSite,
    CallStringContext,
    HybridContext,
    ObjectContext,
    Scope,
    TypeContext,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context_selector import (
    ContextPolicy,
    ContextSelector,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr, key
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_policy import (
    AllocationPolicy,
    allocating,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ConstantObject,
    DictObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    NativeObject,
    SetObject,
    TupleObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    NormalNode,
    PointerFlowGraph,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import (
    AnalysisArena,
    PointsToSet,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import (
    PointerAnalysisState,
    Worklist,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.relations import (
    FactStore,
    PointsToRelation,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRef
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.statistics import collect_statistics
from pyflow.ir.canonical import Call, Reg, SourceSpan


def _make_state_and_scope():
    state = PointerAnalysisState()
    ctx = CallStringContext((), 2)
    mod_ir = IRModule("test_module", ast.parse(""), name="test_module")
    mod_obj = ModuleObject(ctx, AllocSite(mod_ir, AllocKind.MODULE), mod_ir)
    mod_scope = Scope.new(mod_obj, None, ctx, mod_ir)
    return state, mod_scope, ctx


def _site(label: str, kind: AllocKind = AllocKind.OBJECT) -> AllocSite:
    stmt = Call(callee=Reg(name="f"), span=SourceSpan(filename="t.py", lineno=1, label=label))
    return AllocSite(stmt, kind)


def _call_site(label: str) -> CallSite:
    stmt = Call(callee=Reg(name="f"), span=SourceSpan(filename="t.py", lineno=1, label=label))
    return CallSite(stmt, "t")


def test_conditional_unrelated_metaclasses_do_not_falsely_conflict():
    source = """
class Sentinel:
    pass

class M1(type):
    pass

class M2(type):
    pass

def pick(flag):
    if flag:
        return M1
    return M2

s = Sentinel()
M = pick(True)

class C(metaclass=M):
    x = s

class D(C):
    y = s

class Base:
    pass

class Sub(Base, metaclass=M):
    z = s

rx = C.x
ry = D.y
rz = Sub.z
"""
    result = PointerAnalysis(source).run()
    assert result.complete
    assert result.alias_status("rx", "s") == AliasStatus.ALIASES
    assert result.alias_status("ry", "s") == AliasStatus.ALIASES
    assert result.alias_status("rz", "s") == AliasStatus.ALIASES
    assert any("Sentinel" in item for item in result.points_to("rx"))
    assert any("Sentinel" in item for item in result.points_to("ry"))
    assert any("Sentinel" in item for item in result.points_to("rz"))

    state = result.state
    cls_c = next(iter(DerivedFacts(result).modref.objects("C")))
    cls_d = next(iter(DerivedFacts(result).modref.objects("D")))
    cls_sub = next(iter(DerivedFacts(result).modref.objects("Sub")))
    assert {v.metaclass.name for v in state.class_variants(cls_c)} == {"M1", "M2"}
    assert {v.metaclass.name for v in state.class_variants(cls_d)} == {"M1", "M2"}
    assert {v.metaclass.name for v in state.class_variants(cls_sub)} == {"M1", "M2"}
    assert validate_analysis(result).valid


def test_variant_has_custom_metaclass_new_detects_conditional_and_dynamic():
    source = """
def custom_new(mcs, name, bases, ns):
    return type.__new__(mcs, name, bases, ns)

class PlainMeta(type):
    pass

class CondMeta(type):
    if True:
        def __new__(mcs, name, bases, ns):
            return super().__new__(mcs, name, bases, ns)

class DynMeta(type):
    pass

DynMeta.__new__ = custom_new

class SetattrMeta(type):
    pass

setattr(SetattrMeta, "__new__", custom_new)

class DefMeta(type):
    def __new__(mcs, name, bases, ns):
        return super().__new__(mcs, name, bases, ns)

class CPlain(metaclass=PlainMeta):
    pass

class CCond(metaclass=CondMeta):
    pass

class CDyn(metaclass=DynMeta):
    pass

class CSetattr(metaclass=SetattrMeta):
    pass

class CDef(metaclass=DefMeta):
    pass
"""
    result = PointerAnalysis(source).run()
    state = result.state
    modref = DerivedFacts(result).modref

    def _variant(name: str):
        cls_obj = next(o for o in modref.objects(name) if hasattr(o, "base_variables"))
        return next(iter(state.class_variants(cls_obj)))

    assert not state.classes.variant_has_custom_metaclass_new(_variant("CPlain"))
    assert not state.classes.variant_definitely_has_custom_metaclass_new(_variant("CPlain"))

    assert state.classes.variant_has_custom_metaclass_new(_variant("CCond"))
    assert not state.classes.variant_definitely_has_custom_metaclass_new(_variant("CCond"))

    assert state.classes.variant_has_custom_metaclass_new(_variant("CDyn"))
    assert state.classes.variant_has_custom_metaclass_new(_variant("CSetattr"))

    assert state.classes.variant_has_custom_metaclass_new(_variant("CDef"))
    assert state.classes.variant_definitely_has_custom_metaclass_new(_variant("CDef"))
    assert any("CCond" in item for item in result.points_to("CCond"))


def test_select_alloc_context_retains_incoming_depth_without_h():
    dummy_obj = AbstractObject(CallStringContext((), 1), _site("recv"))
    dummy_type = AbstractObject(CallStringContext((), 1), _site("T", AllocKind.CLASS))
    alloc_site = _site("Inner()", AllocKind.INSTANCE)
    call_site = _call_site("c")

    obj_sel = ContextSelector(ContextPolicy.OBJ_1)
    obj_ctx = ObjectContext((dummy_obj,), 1)
    assert obj_sel.select_alloc_context(obj_ctx, alloc_site) == obj_ctx

    type_sel = ContextSelector(ContextPolicy.TYPE_1)
    type_ctx = TypeContext((dummy_type,), 1)
    assert type_sel.select_alloc_context(type_ctx, alloc_site, alloc_type=dummy_type) == type_ctx

    hyb_sel = ContextSelector(ContextPolicy.HYBRID_CALL1_OBJ1)
    hyb_ctx = HybridContext((call_site,), (dummy_obj,), 1, 1)
    assert hyb_sel.select_alloc_context(hyb_ctx, alloc_site) == hyb_ctx

    obj_source = """
class Inner:
    pass

class Factory:
    def make(self):
        return Inner()

i1 = Factory().make()
i2 = Factory().make()
"""
    res_obj = PointerAnalysis(obj_source, context_policy="1-obj").run()
    assert res_obj.complete
    assert res_obj.alias_status("i1", "i2") == AliasStatus.DOES_NOT_ALIAS
    assert validate_analysis(res_obj).valid

    type_source = """
class Inner:
    pass

class A:
    def make(self):
        return Inner()

class B:
    def make(self):
        return Inner()

i1 = A().make()
i2 = B().make()
"""
    res_type = PointerAnalysis(type_source, context_policy="1-type").run()
    assert res_type.complete
    assert res_type.alias_status("i1", "i2") == AliasStatus.DOES_NOT_ALIAS
    assert validate_analysis(res_type).valid

    hyb_source = """
class Inner:
    pass

class Factory:
    def make(self):
        return Inner()

    def build(self):
        return self.make()

i1 = Factory().build()
i2 = Factory().build()
"""
    res_hyb = PointerAnalysis(hyb_source, context_policy="1c1o").run()
    assert res_hyb.complete
    assert res_hyb.alias_status("i1", "i2") == AliasStatus.DOES_NOT_ALIAS
    assert validate_analysis(res_hyb).valid


def test_validation_accepts_genexpr_synthetic_parameter():
    source = """
def f(xs):
    return list(x for x in xs)

def nested(xs, ys):
    return list((x + y for x in xs) for y in ys)

out1 = f([1, 2])
out2 = nested([1], [2])
"""
    result = PointerAnalysis(source).run()
    report = validate_analysis(result)
    assert report.valid, report.violations


def test_collect_statistics_reports_modules_resolved(tmp_path):
    single = PointerAnalysis("x = 1\n").run()
    assert collect_statistics(single).modules_resolved >= 1

    (tmp_path / "lib.py").write_text("def make(v):\n    return v\nval = make(1)\n")
    entry = tmp_path / "main.py"
    entry.write_text("import lib\nout = lib.val\n")
    proj = PointerAnalysis.from_project(entry).run()
    assert collect_statistics(proj).modules_resolved >= 2


def test_semantic_event_gating_and_relation_seq_epoch():
    state = PointerAnalysisState(record_semantic_events=False)
    state.record_semantic_event("ev1")
    assert state.semantic_events == ()

    state2 = PointerAnalysisState()
    state2.record_semantic_event("ev1")
    assert state2.semantic_events == ("ev1",)
    state2.config = SimpleNamespace(record_semantic_events=False)
    state2.record_semantic_event("ev2")
    assert state2.semantic_events == ("ev1",)

    store = FactStore()
    seq = store.get_or_create_seq("events", hydrate_in_summary=False)
    assert store.epoch == 0
    assert seq.append_item("a") is True
    seq.extend(["b", "c"])
    assert store.epoch == 0

    cursor = store.cursor()
    epoch_after_cursor = store.epoch
    assert seq.append_item("d") is True
    assert store.epoch > epoch_after_cursor
    delta, _ = store.snapshot_delta(cursor)
    assert delta.get("events") == ("d",)


def test_points_to_relation_write_tracking_flag_and_iter_local_deltas():
    arena = AnalysisArena()
    empty = PointsToSet.empty(arena)
    obj1 = AbstractObject(CallStringContext((), 1), _site("o1"))
    obj2 = AbstractObject(CallStringContext((), 1), _site("o2"))
    pts1 = PointsToSet.singleton(obj1, arena=arena)
    pts12 = PointsToSet.from_objects((obj1, obj2), arena=arena)

    store = FactStore()
    rel = store.points_to_relation("pts", empty_pts=empty)
    assert rel.needs_write_tracking is False

    seen = []
    rel.subscribe(seen.append)
    assert rel.needs_write_tracking is True

    store2 = FactStore(track_local=True)
    rel2 = PointsToRelation(name="pts2", empty_pts=empty)
    store2.register(rel2)
    assert rel2.needs_write_tracking is True

    rel2.data["a"] = pts12
    rel2.record_write("a", pts12, None)
    rel2.data["b"] = pts1
    rel2.record_write("b", pts1, None)
    assert dict(rel2.iter_local_deltas(empty)) == {"a": pts12, "b": pts1}

    rel2.record_hydrated_baseline("a", pts1)
    rel2.record_hydrated_baseline("b", pts1)
    deltas = dict(rel2.iter_local_deltas(empty))
    assert set(deltas.keys()) == {"a"}
    assert set(deltas["a"]) == {obj2}

    other_arena = AnalysisArena()
    rel2.record_hydrated_baseline("c", PointsToSet.singleton(obj1, arena=other_arena))
    rel2.data["c"] = pts12
    rel2.record_write("c", pts12, None)
    deltas2 = dict(rel2.iter_local_deltas(empty))
    assert set(deltas2["c"]) == {obj2}


def test_global_get_variable_fast_path_and_worklist_retarget_skip():
    empty_state, module_scope, simple_context = _make_state_and_scope()
    child_scope = module_scope
    gvar = Variable("shared", VariableKind.GLOBAL)
    c1 = empty_state.get_variable(child_scope, simple_context, gvar)
    c2 = empty_state.get_variable(child_scope, CallStringContext((), 1), gvar)
    assert c1 is c2
    assert empty_state.get_variable(child_scope, simple_context, gvar, create=False) is c1
    missing = Variable("never_stored", VariableKind.GLOBAL)
    c_miss = empty_state.get_variable(child_scope, simple_context, missing, create=False)
    assert (module_scope.module,) not in empty_state._heap.heap or (
        "never_stored" not in empty_state._heap.heap[(module_scope.module,)]
    )
    assert c_miss.content.name == "never_stored"

    resolve_calls = 0

    def counting_resolve(node):
        nonlocal resolve_calls
        resolve_calls += 1
        return node

    pfg = PointerFlowGraph()
    wl = Worklist(
        "fifo",
        arena=empty_state.arena,
        resolve_node=counting_resolve,
        redirections=pfg._redirections,
    )
    node = NormalNode(c1)
    obj1 = AbstractObject(simple_context, _site("x1"))
    obj2 = AbstractObject(simple_context, _site("x2"))
    wl.add((module_scope, node, PointsToSet.singleton(obj1, arena=empty_state.arena)))
    wl.add((module_scope, node, PointsToSet.singleton(obj2, arena=empty_state.arena)))
    assert resolve_calls == 0
    assert len(wl) == 1
    wl.retarget_nodes(pfg.get_representative)
    _, popped_node, popped_pts = wl.pop()
    assert popped_node is node
    assert set(popped_pts) == {obj1, obj2}


def test_builtin_base_cache_invalidation_targets_only_owner_and_subclasses():
    source = """
class Unrelated(list):
    pass

class Base:
    pass

class Mixin(Base):
    pass

class Sub(Mixin):
    pass

u = Unrelated()
s = Sub()
"""
    result = PointerAnalysis(source).run()
    state = result.state
    modref = DerivedFacts(result).modref
    unrelated = next(iter(modref.objects("Unrelated")))
    mixin = next(iter(modref.objects("Mixin")))
    sub = next(iter(modref.objects("Sub")))

    assert state.builtin_base_name(unrelated) == "list"
    assert state.builtin_base_name(mixin) is None
    assert state.builtin_base_name(sub) is None

    state.record_effective_base_sequence(mixin, 0, (TypeRef.builtin("dict"),))
    assert unrelated in state._builtin_base_name_cache
    assert mixin not in state._builtin_base_name_cache
    assert sub not in state._builtin_base_name_cache
    assert state.builtin_base_name(mixin) == "dict"
    assert state.builtin_base_name(sub) == "dict"


def test_on_each_reachable_object_is_delta_driven():
    empty_state, module_scope, simple_context = _make_state_and_scope()
    root = empty_state.get_variable(module_scope, simple_context, Variable("root"))
    n0 = AbstractObject(simple_context, _site("n0"))
    n1 = AbstractObject(simple_context, _site("n1"))
    n2 = AbstractObject(simple_context, _site("n2"))
    extra_f = empty_state.raw_field(module_scope, simple_context, n0, attr("a"))
    empty_state.set_points_to(root, PointsToSet.singleton(n0, arena=empty_state.arena))
    empty_state.set_points_to(extra_f, PointsToSet.singleton(n1, arena=empty_state.arena))

    seen = []
    empty_state.on_each_reachable_object(
        ("delta", root),
        root,
        lambda o: (
            empty_state.raw_field(module_scope, simple_context, o, attr("a")),
            empty_state.raw_field(module_scope, simple_context, o, attr("b")),
        ),
        seen.append,
    )
    while empty_state.dependencies.has_pending():
        empty_state.dependencies.run_next()
    assert set(seen) == {n0, n1}

    reads = 0
    orig_get_pts = empty_state.get_points_to

    def counted_get_pts(var):
        nonlocal reads
        reads += 1
        return orig_get_pts(var)

    empty_state.get_points_to = counted_get_pts
    n1_b = empty_state.raw_field(module_scope, simple_context, n1, attr("b"))
    empty_state.set_points_to(n1_b, PointsToSet.singleton(n2, arena=empty_state.arena))
    while empty_state.dependencies.has_pending():
        empty_state.dependencies.run_next()
    assert set(seen) == {n0, n1, n2}
    # Should inspect root, n1_b, and newly expanded n2 fields — not all 6 watched sources.
    assert reads <= 5


def test_object_post_init_heap_model_describe_cache_and_pts_iter():
    ctx = CallStringContext((_call_site("a"),), 1)
    policy = AllocationPolicy(0, HeapAbstraction())
    with allocating(policy):
        lst = ListObject(ctx, _site("[]", AllocKind.LIST))
        tup = TupleObject(ctx, _site("()", AllocKind.TUPLE))
        dct = DictObject(ctx, _site("{}", AllocKind.DICT))
        st = SetObject(ctx, _site("set()", AllocKind.SET))
        bi = BuiltinInstanceObject(ctx, _site("bi"), "str")
        const = ConstantObject(ctx, AllocSite.constant("hi"), "hi")
        cls_obj = AbstractObject(ctx, _site("C", AllocKind.CLASS))
        inst = InstanceObject(ctx, _site("C()", AllocKind.INSTANCE), cls_obj)
        nat = NativeObject(ctx, _site("nat", AllocKind.NATIVE), "mod.x")
    for data_obj in (lst, tup, dct, st, bi, inst):
        assert data_obj.context.k == 0
    assert const.context == ctx
    assert const == ConstantObject(ctx, AllocSite.constant("hi"), "hi")
    assert hash(const) == hash(ConstantObject(ctx, AllocSite.constant("hi"), "hi"))
    assert nat.access_path == "mod.x"

    f1 = attr("alpha_field_unique")
    assert f1 is attr("alpha_field_unique")
    with pytest.raises(ValueError):
        attr(None)
    assert key(True) is key("1")
    assert key(1.0) is key("1")

    stable_key._DESCRIBE_CACHE.clear()
    sentinel_key = _site("hot_cache_entry")
    hot_val = stable_key._describe(sentinel_key)
    for i in range(stable_key._MAX_DESCRIBE_CACHE + 16):
        if i % 4096 == 0:
            stable_key._describe(sentinel_key)
        stable_key._describe(_site(f"cold_{i}"))
    assert len(stable_key._DESCRIBE_CACHE) <= stable_key._MAX_DESCRIBE_CACHE
    assert stable_key._DESCRIBE_CACHE.get((type(sentinel_key), sentinel_key)) == hot_val

    arena = AnalysisArena()
    assert list(PointsToSet.empty(arena)) == []
    o1 = AbstractObject(ctx, _site("o1"))
    o2 = AbstractObject(ctx, _site("o2"))
    o_cm = AbstractObject(ctx, _site("cm"))
    o_im = AbstractObject(ctx, _site("im"))
    assert list(PointsToSet.singleton(o1, arena=arena)) == [o1]
    assert list(PointsToSet.from_objects((o1, o2), arena=arena)) == [o1, o2]
    b1 = 1 << arena.intern(o1)
    b2 = 1 << arena.intern(o2)
    b_cm = 1 << arena.intern(o_cm)
    b_im = 1 << arena.intern(o_im)
    assert list(PointsToSet(0, b_cm, 0, arena)) == [o_cm]
    assert list(PointsToSet(0, 0, b_im, arena)) == [o_im]
    assert list(PointsToSet(b1 | b2, b_cm, b_im, arena)) == [o_cm, o_im, o1, o2]
