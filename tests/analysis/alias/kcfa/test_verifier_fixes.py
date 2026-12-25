"""Regression tests for bugs and follow-ups identified during verification (#42)."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext, Scope
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ModuleObject,
)
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators._class_construction import (
    _ClassConstructionMixin,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator.control_and_ops import (
    _ControlAndOpsTranslationMixin,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRefKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable
from pyflow.ir.canonical import (
    BasicBlock,
    ClassMetadata,
    ConstOperand,
    Copy,
    FuncMetadata,
    IRScopeGraph,
    ParamSpec,
    Reg,
    ScopeLexicalInfo,
    SourceSpan,
    StorageKind,
)


def _pts(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def _has_alloc(result, name: str, marker: str) -> bool:
    return any(marker in s for s in _pts(result, name))


# 1. Cross-module / circular-import global writes must not defeat _safe_defs_for_reg.


@pytest.mark.parametrize("modular_summaries", [False, True])
def test_circular_import_global_tuple_rebind_preserves_unpacked_element(
    tmp_path, modular_summaries: bool
):
    (tmp_path / "helper.py").write_text("""
class A: pass
class B: pass
class C: pass
a = A()
b = B()
c = C()
T = (a, b)
import mutator
xs = [*T]
x2 = xs[2]
""")
    (tmp_path / "mutator.py").write_text("""
import helper
helper.T = (helper.a, helper.b, helper.c)
""")
    (tmp_path / "main.py").write_text("""
import helper
r2 = helper.x2
""")
    res = PointerAnalysis.from_project(
        str(tmp_path / "main.py"), modular_summaries=modular_summaries
    ).run()
    assert _has_alloc(res, "r2", ".C>")


@pytest.mark.parametrize("modular_summaries", [False, True])
def test_helper_call_global_tuple_rebind_preserves_unpacked_element(
    tmp_path, modular_summaries: bool
):
    (tmp_path / "helper.py").write_text("""
class A: pass
class B: pass
class C: pass
a = A()
b = B()
c = C()
T = (a, b)
def trigger():
    import mutator
trigger()
xs = [*T]
x2 = xs[2]
""")
    (tmp_path / "mutator.py").write_text("""
import helper
helper.T = (helper.a, helper.b, helper.c)
""")
    (tmp_path / "main.py").write_text("""
import helper
r2 = helper.x2
""")
    res = PointerAnalysis.from_project(
        str(tmp_path / "main.py"), modular_summaries=modular_summaries
    ).run()
    assert _has_alloc(res, "r2", ".C>")


@pytest.mark.parametrize("modular_summaries", [False, True])
def test_circular_import_global_dict_rebind_preserves_merged_element(
    tmp_path, modular_summaries: bool
):
    (tmp_path / "helper.py").write_text("""
class A: pass
class B: pass
class C: pass
a = A()
b = B()
c = C()
D = {"k0": a}
import mutator
merged = {**D}
r = merged[unknown_key]
""")
    (tmp_path / "mutator.py").write_text("""
import helper
helper.D = {object(): helper.c}
""")
    (tmp_path / "main.py").write_text("""
import helper
out = helper.r
""")
    res = PointerAnalysis.from_project(
        str(tmp_path / "main.py"), modular_summaries=modular_summaries
    ).run()
    assert _has_alloc(res, "out", ".C>")


# 2. SolverQuery._ensure_completeness_index must propagate receiver provenance across PFG edges.


@pytest.mark.parametrize(
    "call_snippet,callee_name",
    [
        ("m = b.unknown_method\nm()\nx = b.foo\n", "m"),
        ("m = b.unknown_method\nm2 = m\nm2()\nx = b.foo\n", "m2"),
        ("def run(cb):\n    cb()\nrun(b.unknown_method)\nx = b.foo\n", "run"),
    ],
)
def test_completeness_propagates_receiver_across_pfg_copy_edges(
    call_snippet: str, callee_name: str
):
    source = f"""
class B:
    def __init__(self):
        self.foo = 1
class C:
    def __init__(self):
        self.foo = 2
b = B()
c = C()
{call_snippet}
y = c.foo
"""
    res = PointerAnalysis(source).run()
    assert not res.complete
    x_query = res.points_to_query("x")
    assert not x_query.complete
    assert any(r["kind"] == "callee_empty" for r in x_query.reasons)
    assert res.alias_status("x", callee_name) is AliasStatus.UNKNOWN
    # Precision control: unrelated object c stays complete.
    y_query = res.points_to_query("y")
    assert y_query.complete
    assert y_query.reasons == ()


# 3. on_each_reachable_object must not drop root_source growth during re-entrant handler().


def _make_scope(ctx: CallStringContext) -> Scope:
    mod_ir = IRModule("test_module", ast.parse(""), name="test_module")
    mod_obj = ModuleObject(ctx, AllocSite(mod_ir, AllocKind.MODULE), mod_ir)
    return Scope.new(mod_obj, None, ctx, mod_ir)


def test_on_each_reachable_object_handles_reentrant_root_growth():
    state = PointerAnalysisState()
    ctx = CallStringContext((), 2)
    scope = _make_scope(ctx)
    root = state.get_variable(scope, ctx, Variable("root"))
    o1 = AbstractObject(ctx, AllocSite("o1", AllocKind.OBJECT))
    o2 = AbstractObject(ctx, AllocSite("o2", AllocKind.OBJECT))
    o3 = AbstractObject(ctx, AllocSite("o3", AllocKind.OBJECT))
    o1_f = state.raw_field(scope, ctx, o1, attr("next"))
    state.set_points_to(root, PointsToSet.singleton(o1, arena=state.arena))
    state.set_points_to(o1_f, PointsToSet.singleton(o2, arena=state.arena))

    seen = []

    def handler(obj):
        seen.append(obj)
        if obj is o1:
            state.set_points_to(
                root,
                PointsToSet.from_objects([o1, o3], arena=state.arena),
            )
            while state.dependencies.has_pending():
                state.dependencies.run_next()

    state.on_each_reachable_object(
        ("reentrant-root", root),
        root,
        lambda o: (state.raw_field(scope, ctx, o, attr("next")),),
        handler,
    )
    while state.dependencies.has_pending():
        state.dependencies.run_next()

    assert set(seen) == {o1, o2, o3}


# 4a. _reg_may_be_exception_class guards ins.src with isinstance(..., Reg).


def test_reg_may_be_exception_class_handles_non_reg_copy_src():
    reg = Reg(name="e", version=0, storage=StorageKind.LOCAL_SSA)
    copy_instr = Copy(target=reg, src=ConstOperand(123), span=SourceSpan())
    block = BasicBlock(block_id=0, instrs=(copy_instr,), label="entry")
    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="f", name="f", kind="function"),
        blocks=(block,),
        func_meta=FuncMetadata(),
    )

    class _Dummy(_ControlAndOpsTranslationMixin):
        def __init__(self, g):
            self._current_graph = g

    assert _Dummy(graph)._reg_may_be_exception_class(reg) is False


# 4b. _class_definitely_constructs_instance returns False for decorated classes.


def test_class_definitely_constructs_instance_rejects_decorated_class():
    cls_graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="C", name="C", kind="class"),
        blocks=(),
        class_meta=ClassMetadata(
            decorators=(Reg(name="dec", version=0, storage=StorageKind.GLOBAL_SLOT),)
        ),
    )

    class _Dummy(_ControlAndOpsTranslationMixin):
        pass

    assert _Dummy()._class_definitely_constructs_instance(cls_graph) is False


# 4c. _metaclass_parameter_names slices [:2] for __prepare__ vs [:4] for __new__/__init__.


@pytest.mark.parametrize(
    "method_name,param_names,expected",
    [
        ("__prepare__", ("name", "bases", "extra"), {"name", "bases"}),
        ("__new__", ("mcs", "name", "bases", "ns", "extra"), {"mcs", "name", "bases", "ns"}),
        ("__init__", ("mcs", "name", "bases", "ns", "extra"), {"mcs", "name", "bases", "ns"}),
    ],
)
def test_metaclass_parameter_names_positional_limit(
    method_name: str, param_names: tuple[str, ...], expected: set[str]
):
    sub_graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname=f"Meta.{method_name}", name=method_name, kind="function"),
        blocks=(),
        func_meta=FuncMetadata(params=tuple(ParamSpec(name=p) for p in param_names)),
    )
    meta_graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="Meta", name="Meta", kind="class"),
        blocks=(),
        subscopes=(sub_graph,),
    )
    ctx = CallStringContext((), 2)
    scope = _make_scope(ctx)
    meta_obj = ClassObject(ctx, AllocSite("Meta", AllocKind.CLASS), scope, meta_graph)
    meta_ref = SimpleNamespace(kind=TypeRefKind.USER, target=meta_obj)

    class _Dummy(_ClassConstructionMixin):
        def __init__(self):
            self.state = SimpleNamespace(
                types=SimpleNamespace(ref=lambda obj: meta_ref, mro=lambda ref: (ref,))
            )

    assert _Dummy()._metaclass_parameter_names(meta_obj, method_name) == expected


# 4d. Mixed {int_const, slice} index on ListObject load and store.


def test_mixed_int_const_and_slice_list_load_and_precision():
    source_unknown_store = """
class A: pass
class B: pass
a = A()
b = B()
lst = [a]
lst[unknown_idx] = b
cond = unknown()
idx = 0 if cond else slice(0, 1)
r = lst[idx]
"""
    res_unknown_store = PointerAnalysis(source_unknown_store).run()
    assert _has_alloc(res_unknown_store, "r", ".A>")
    assert _has_alloc(res_unknown_store, "r", ".B>")

    source_appended = """
class A: pass
class B: pass
a = A()
b = B()
lst = [a]
lst.append(b)
cond = unknown()
idx = 0 if cond else slice(0, 1)
r = lst[idx]
"""
    res_appended = PointerAnalysis(source_appended).run()
    assert _has_alloc(res_appended, "r", ".A>")
    assert not _has_alloc(res_appended, "r", ".B>")

    source_literal = """
class A: pass
class B: pass
a = A()
b = B()
lst = [a, b]
cond = unknown()
idx = 0 if cond else slice(0, 1)
r = lst[idx]
"""
    res_literal = PointerAnalysis(source_literal).run()
    assert _has_alloc(res_literal, "r", ".A>")
    assert not _has_alloc(res_literal, "r", ".B>")


def test_mixed_int_const_and_slice_list_store_invalidates_length():
    source = """
class A: pass
class B: pass
a = A()
b = B()
lst = [a]
cond = unknown()
idx = 0 if cond else slice(0, 1)
lst[idx] = b
r0 = lst[0]
rn = lst[-1]
"""
    res = PointerAnalysis(source).run()
    assert _has_alloc(res, "r0", ".A>")
    assert _has_alloc(res, "r0", ".B>")
    assert _has_alloc(res, "rn", ".A>")
    assert _has_alloc(res, "rn", ".B>")


# 4e. Dynamic setattr on hook owner class preserves isinstance guard soundness.


def test_dynamic_setattr_on_class_prevents_stale_isinstance_narrowing():
    source = """
class A: pass
a = A()
class C:
    pass
def attach(cls, name, fn):
    setattr(cls, name, fn)
def hook(self, other):
    return True
def use(x):
    if isinstance(x, C):
        return x
    return None
attach(C, unknown_name, hook)
r = use(a)
"""
    res = PointerAnalysis(source).run()
    assert _has_alloc(res, "r", ".A>")


def test_dynamic_setattr_on_instance_class_marks_dynamic_proxy():
    source = """
class Target: pass
class Src: pass
s = Src()
def attach(cls, name, fn):
    setattr(cls, name, fn)
def hook(self, attr):
    return Target()
def use(x):
    if isinstance(x, Target):
        return x
    return None
attach(Src, unknown_name, hook)
r = use(s)
"""
    res = PointerAnalysis(source).run()
    assert _has_alloc(res, "r", ".Src>")
