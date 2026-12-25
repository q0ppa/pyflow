"""Regression and parity tests for wave-3 propagator/processor optimizations."""

from __future__ import annotations

from unittest.mock import patch

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AttrReadConstraint,
    StoreConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import (
    CallSite,
    CallStringContext,
    Scope,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import dict_keys
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    ClassObject,
    DictObject,
    InstanceObject,
    ModuleObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor.summary_dependencies import (
    SummaryDependencies,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators import _field_ops
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators.base import (
    build_default_propagators,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import PointerSolver
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.core import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.relations import FactDelta
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRef
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.bridge import PointerAnalysis
from pyflow.ir.canonical import IRScopeGraph, ScopeLexicalInfo


def _make_solver(policy: str = "fifo") -> tuple[PointerSolver, Scope, IRScopeGraph]:
    cfg = Config(worklist_policy=policy)
    state = PointerAnalysisState(worklist_policy=policy)
    solver = PointerSolver(state, cfg, build_default_propagators(index_sensitive=True))
    ir = IRScopeGraph(lexical=ScopeLexicalInfo(qualname="m", name="m", kind="module"), blocks=())
    ctx = CallStringContext(k=1)
    scope = Scope.new(None, None, ctx, ir, None)
    return solver, scope, ir


def _run_points(source: str, *, worklist_policy: str = "fifo"):
    analysis = PointerAnalysis(source, k=1, worklist_policy=worklist_policy)
    result = analysis.run()
    return analysis, result


def _pts_strs(result, name: str) -> set[str]:
    return set(result.points_to(name))


def _has_const(result, name: str, value: str) -> bool:
    return any(value in item for item in result.points_to(name))


def test_module_getattr_single_watcher_and_deferred_resolution(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "lazy.py").write_text(
        """
def __getattr__(name):
    return name

class Plain:
    x = 1
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
from pkg import lazy
a = lazy.alpha
b = lazy.beta
c = lazy.alpha
""",
        encoding="utf-8",
    )

    seen_orders = []
    for policy in ("fifo", "lifo"):
        analysis = PointerAnalysis.from_project(
            entry,
            project_path=tmp_path,
            k=1,
            max_import_depth=-1,
            worklist_policy=policy,
        )
        result = analysis.run()
        assert _has_const(result, "a", "alpha")
        assert _has_const(result, "b", "beta")
        assert _has_const(result, "c", "alpha")
        seen_orders.append((_pts_strs(result, "a"), _pts_strs(result, "b"), _pts_strs(result, "c")))
    assert seen_orders[0] == seen_orders[1]


def test_module_getattr_skips_stable_token_while_empty():
    solver, scope, mod_ir = _make_solver()
    ctx = scope.context
    attr_prop = solver._kernel_chain.attributes
    mod_obj = ModuleObject(ctx, AllocSite("empty_mod", AllocKind.MODULE), mod_ir)
    mod_scope = Scope.new(mod_obj, scope, ctx, mod_ir, scope)
    solver.state.set_internal_scope(mod_obj, mod_scope)

    with patch.object(_field_ops, "stable_token", wraps=_field_ops.stable_token) as tok:
        attr_prop._install_module_getattr(
            scope, ctx, mod_obj, mod_scope, "foo", Variable("t1", VariableKind.LOCAL)
        )
        attr_prop._install_module_getattr(
            scope, ctx, mod_obj, mod_scope, "bar", Variable("t2", VariableKind.LOCAL)
        )
        attr_prop._install_module_getattr(
            scope, ctx, mod_obj, mod_scope, "foo", Variable("t1", VariableKind.LOCAL)
        )
        assert tok.call_count == 0

    watch_keys = [
        k
        for k in solver.state.dependencies._once_callbacks
        if isinstance(k, tuple) and k[0] == "module-getattr-watch"
    ]
    assert watch_keys == [("module-getattr-watch", mod_scope)]
    assert len(attr_prop._pending_module_getattr[mod_scope]) == 2


def test_enum_class_detection_and_parent_load_attrs_cache():
    source = """
import enum
from enum import Enum

class Base:
    pass

class Color(Enum):
    RED = 1

class Shade(Color):
    DARK = 2

class AttrColor(enum.Enum):
    BLUE = 3

class NotEnum(Base):
    VALUE = 4
"""
    results = []
    for policy in ("fifo", "lifo"):
        _, result = _run_points(source, worklist_policy=policy)
        results.append(
            (
                _pts_strs(result, "Color"),
                _pts_strs(result, "Shade"),
                _pts_strs(result, "AttrColor"),
                _pts_strs(result, "NotEnum"),
            )
        )
    assert results[0] == results[1]

    # Direct cache verification via a fresh solver analyzing class scopes.
    solver, scope, _ = _make_solver()
    cls_prop = solver._kernel_chain.classes
    from pyflow.ir.canonical import ClassFieldSpec, ClassMetadata, LoadAttr, Reg, StorageKind

    reg_enum = Reg(name="enum_mod", storage=StorageKind.LOCAL_SSA, version=0)
    reg_base = Reg(name="Enum_attr", storage=StorageKind.LOCAL_SSA, version=0)
    from pyflow.ir.canonical import BasicBlock

    parent_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="pkg", name="pkg", kind="module"),
        blocks=(
            BasicBlock(block_id=0, instrs=(LoadAttr(target=reg_base, base=reg_enum, attr="Enum"),)),
        ),
    )
    parent_scope = Scope.new(None, None, scope.context, parent_ir, None)
    enum_cls_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="pkg.AttrColor", name="AttrColor", kind="class"),
        blocks=(),
        class_meta=ClassMetadata(bases=((reg_base, False),), fields=(ClassFieldSpec(name="BLUE"),)),
    )
    plain_cls_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="pkg.Plain", name="Plain", kind="class"),
        blocks=(),
        class_meta=ClassMetadata(bases=(), fields=()),
    )
    enum_cls = ClassObject(
        scope.context, AllocSite(enum_cls_ir, AllocKind.CLASS), parent_scope, enum_cls_ir
    )
    plain_cls = ClassObject(
        scope.context, AllocSite(plain_cls_ir, AllocKind.CLASS), parent_scope, plain_cls_ir
    )
    assert cls_prop._is_enum_class(enum_cls) is True
    assert cls_prop._is_enum_class(plain_cls) is False
    assert parent_ir in cls_prop._parent_load_attrs_cache
    assert enum_cls in cls_prop._known_enum_classes
    assert plain_cls not in cls_prop._known_enum_classes


def test_function_binders_cache_and_non_ir_fallback():
    solver, _, _ = _make_solver()
    call_prop = solver._kernel_chain.calls
    assert call_prop._function_binders(object()) == frozenset()
    fn_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(
            qualname="m.outer",
            name="outer",
            kind="function",
            arg_names=frozenset({"p", "$bad"}),
            locals=frozenset({"x", "inner", "1invalid"}),
        ),
        blocks=(),
    )
    first = call_prop._function_binders(fn_ir)
    second = call_prop._function_binders(fn_ir)
    assert first is second
    assert first == frozenset({"p", "x", "inner"})


def test_summary_effective_base_sequences_targeted_invalidation():
    state = PointerAnalysisState()
    scope_ir = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="m", name="m", kind="module"), blocks=()
    )
    scope = Scope.new(None, None, None, scope_ir, None)
    cls_base = ClassObject(None, AllocSite("Base", AllocKind.CLASS), scope, scope_ir)
    cls_sub = ClassObject(None, AllocSite("Sub", AllocKind.CLASS), scope, scope_ir)
    cls_unrelated = ClassObject(None, AllocSite("Other", AllocKind.CLASS), scope, scope_ir)

    state._builtin_base_name_cache[cls_base] = "list"
    state._builtin_base_name_cache[cls_sub] = "list"
    state._builtin_base_name_cache[cls_unrelated] = "dict"
    state._effective_subclasses[cls_base].add(cls_sub)

    class _DummySolver:
        def __init__(self, st):
            self.state = st
            self._is_summary_solver = False
            self.class_hierarchy = None
            self.builtin_manager = None

    class _DummyPayload:
        field_ctx_cache_entries = {}
        fact_delta = FactDelta(
            entries=(
                (
                    "effective_base_sequences",
                    {(cls_base, 0): frozenset({(TypeRef.user(cls_unrelated),)})},
                ),
            )
        )

    deps = SummaryDependencies(_DummySolver(state))
    deps.hydrate(_DummyPayload(), is_summary_solver=False)

    assert cls_base not in state._builtin_base_name_cache
    assert cls_sub not in state._builtin_base_name_cache
    assert state._builtin_base_name_cache[cls_unrelated] == "dict"
    assert cls_base in state._effective_subclasses[cls_unrelated]


def test_restore_bindings_empty_and_populated():
    calls = []

    class _DummyResolver:
        def connect_reassigned_class_accesses(self, solver, obj, reads):
            calls.append((obj, tuple(reads)))

    class _DummyAttrs:
        resolver = _DummyResolver()

    class _DummySolver:
        def __init__(self):
            self.state = PointerAnalysisState()
            self._is_summary_solver = False
            self.attributes = _DummyAttrs()

    solver = _DummySolver()
    deps = SummaryDependencies(solver)
    deps.restore_bindings({})
    assert calls == []
    deps.restore_bindings({"class_reassignment_accesses": {"o": ("r1", "r2")}})
    assert calls == [("o", ("r1", "r2"))]


def test_reassigned_class_access_and_summary_record_skip():
    source = """
class A:
    def tag(self):
        return "a"

class B:
    def tag(self):
        return "b"

x = A()
t1 = x.tag()
x.__class__ = B
t2 = x.tag()
"""
    results = []
    for policy in ("fifo", "lifo"):
        _, result = _run_points(source, worklist_policy=policy)
        assert _has_const(result, "t1", "a")
        assert _has_const(result, "t1", "b")
        assert _has_const(result, "t2", "a")
        assert _has_const(result, "t2", "b")
        results.append((_pts_strs(result, "t1"), _pts_strs(result, "t2")))
    assert results[0] == results[1]

    solver, scope, ir = _make_solver()
    resolver = solver.attributes.resolver
    ctx = scope.context
    cls_obj = ClassObject(ctx, AllocSite("A", AllocKind.CLASS), scope, ir)
    solver.state.set_internal_scope(cls_obj, scope)
    inst = InstanceObject(ctx, AllocSite("inst_skip", AllocKind.INSTANCE), cls_obj)
    op = AttrReadConstraint(
        base=Variable("x", VariableKind.LOCAL),
        attr="tag",
        target=Variable("out", VariableKind.LOCAL),
        call_site=CallSite(statement=ir, scope_name="m", index=999),
    )
    with patch.object(solver.summary_dependencies, "record_class_access") as rec:
        resolver.apply_instance_access(solver, scope, inst, op)
        assert rec.call_count == 0
    solver._is_summary_solver = True
    try:
        with patch.object(solver.summary_dependencies, "record_class_access") as rec:
            resolver.apply_instance_access(solver, scope, inst, op)
            assert rec.call_count == 1
    finally:
        solver._is_summary_solver = False


def test_watch_hashable_store_dedup_and_special_methods_schedule_dedup():
    source = """
class Key:
    def __init__(self, v):
        self.v = v
    def __hash__(self):
        return self.v

d = {}
k = Key(1)
d[k] = 42
"""
    results = []
    for policy in ("fifo", "lifo"):
        _, result = _run_points(source, worklist_policy=policy)
        results.append(_pts_strs(result, "d"))
    assert results[0] == results[1]

    solver, scope, ir = _make_solver()
    attr_prop = solver._kernel_chain.attributes
    ctx = scope.context
    container = DictObject(ctx, AllocSite("d_dedup", AllocKind.DICT))
    src_var = Variable("k_src", VariableKind.LOCAL)
    src_ctx = solver.state.get_variable(scope, ctx, src_var)
    sc = StoreConstraint(base=Variable("d", VariableKind.LOCAL), field=dict_keys(), source=src_var)
    with patch.object(solver.state, "on_each_object", wraps=solver.state.on_each_object) as on_each:
        attr_prop._watch_hashable_store(scope, ctx, sc, src_ctx, container)
        attr_prop._watch_hashable_store(scope, ctx, sc, src_ctx, container)
        assert on_each.call_count == 1

    callee_ctx = solver.state.get_variable(scope, ctx, Variable("c_sched", VariableKind.LOCAL))
    with patch.object(solver.state, "on_each_object", wraps=solver.state.on_each_object) as on_each:
        solver.special_methods.schedule(
            scope,
            ctx,
            callee_ctx,
            ("sched-test", container),
            lambda _c: (),
            (),
            None,
            CallSite(statement=ir, scope_name="m", index=123),
        )
        solver.special_methods.schedule(
            scope,
            ctx,
            callee_ctx,
            ("sched-test", container),
            lambda _c: (),
            (),
            None,
            CallSite(statement=ir, scope_name="m", index=123),
        )
        assert on_each.call_count == 1
