"""Regression tests for Wave 5 GC tuning, solver/modules hydration, and config wiring."""

from __future__ import annotations

import gc
import importlib.util

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import CopyConstraint
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext, Scope
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.module_summary import (
    ModuleSummary,
    SCCSummaryPayload,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators.base import (
    build_default_propagators,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import (
    PointerSolver,
    _DeadGuardedVarsSet,
    _SOLVER_GC_THRESHOLD,
    _tuned_gc_threshold,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.modules import _SolverModulesMixin
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state.relations import FactDelta
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.ir import IRModule


def _make_solver(max_points_to_size: int | None = None) -> PointerSolver:
    cfg = Config(max_points_to_size=max_points_to_size)
    state = PointerAnalysisState()
    return PointerSolver(state, cfg, build_default_propagators(index_sensitive=True))


def _make_scope(name: str, ctx: CallStringContext) -> Scope:
    mod = IRModule.empty(name, name=name, filename=f"{name}.py")
    return Scope.new(None, None, ctx, mod, None)


def _make_payload(state: PointerAnalysisState, *, scope_vars=None, pfg_node_pts=None):
    return SCCSummaryPayload(
        scc_uid=("wave5-test",),
        imported_modules=(),
        fact_delta=FactDelta(),
        scope_vars=scope_vars or {},
        query_scope_vars={},
        heap_fields={},
        pfg_node_pts=pfg_node_pts or {},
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


def _make_summary(payload: SCCSummaryPayload) -> ModuleSummary:
    return ModuleSummary(
        module_name="m",
        exports={},
        functions={},
        classes={},
        visible_allocs=frozenset(),
        scc_payload=payload,
    )


def test_dead_guarded_vars_set_in_place_ops_keep_derived_targets_fresh() -> None:
    solver = _make_solver()
    state = solver.state
    ctx = CallStringContext(call_sites=(), k=1)
    scope = _make_scope("dead_ops", ctx)

    vars_src = [Variable(f"s{i}", VariableKind.LOCAL) for i in range(4)]
    vars_tgt = [Variable(f"t{i}", VariableKind.LOCAL) for i in range(4)]
    for src, tgt in zip(vars_src, vars_tgt):
        state.record_constraint_definition(scope, ctx, CopyConstraint(src, tgt))
    c_src = [state.get_variable(scope, ctx, v) for v in vars_src]

    dead = solver._dead_guarded_vars
    assert isinstance(dead, _DeadGuardedVarsSet)

    # __ior__
    dead |= {c_src[0], c_src[1]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[0]), (scope, vars_tgt[1])}

    # __isub__
    dead -= {c_src[0]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[1])}

    # __iand__
    dead |= frozenset({c_src[2]})
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[1]), (scope, vars_tgt[2])}
    dead &= {c_src[2], c_src[3]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[2])}

    # __ixor__ with equal-size replacement (len stays 1, contents change!)
    dead ^= {c_src[2], c_src[0]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[0])}

    # Empty symmetric_difference_update must not spuriously mark dirty
    dead._dirty = False
    dead.symmetric_difference_update(())
    assert dead._dirty is False

    # difference_update & intersection_update & symmetric_difference_update
    dead.update([c_src[1], c_src[2]])
    assert solver._dead_guarded_derived_targets() == {
        (scope, vars_tgt[0]),
        (scope, vars_tgt[1]),
        (scope, vars_tgt[2]),
    }
    dead.difference_update([c_src[1]])
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[0]), (scope, vars_tgt[2])}
    dead.intersection_update([c_src[0], c_src[3]])
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[0])}
    dead.symmetric_difference_update([c_src[0], c_src[3]])
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[3])}

    # pop
    popped = dead.pop()
    assert popped == c_src[3]
    assert solver._dead_guarded_derived_targets() == set()

    # clear then re-add
    dead |= {c_src[0], c_src[1]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[0]), (scope, vars_tgt[1])}
    dead.clear()
    assert solver._dead_guarded_derived_targets() == set()
    dead.add(c_src[2])
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[2])}

    # Self-operations
    dead |= dead
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[2])}
    dead ^= dead
    assert solver._dead_guarded_derived_targets() == set()
    dead |= {c_src[1]}
    assert solver._dead_guarded_derived_targets() == {(scope, vars_tgt[1])}
    dead -= dead
    assert solver._dead_guarded_derived_targets() == set()

    # CPython set parity: in-place bitwise ops reject non-set RHS
    with pytest.raises(TypeError):
        dead |= [c_src[0]]
    with pytest.raises(TypeError):
        dead -= [c_src[0]]
    with pytest.raises(TypeError):
        dead &= [c_src[0]]
    with pytest.raises(TypeError):
        dead ^= [c_src[0]]


def test_record_semantic_events_forwarded_and_state_config_attached() -> None:
    src = "class Box:\n    pass\nb = Box()\nb.x = 1\ny = b.x\n"

    res_off = PointerAnalysis(src, record_semantic_events=False).run()
    assert res_off.state._record_semantic_events is False
    assert res_off.state.config.record_semantic_events is False
    assert res_off.state.semantic_events == ()

    res_on = PointerAnalysis(src, record_semantic_events=True).run()
    assert res_on.state._record_semantic_events is True
    assert res_on.state.config.record_semantic_events is True
    assert len(res_on.state.semantic_events) > 0


def test_solver_modules_hydrate_scc_payload_reconciles_redirected_members_directly() -> None:
    solver = _make_solver(max_points_to_size=2)
    state = solver.state
    arena = state.arena
    ctx = CallStringContext(call_sites=(), k=1)
    scope = _make_scope("redir", ctx)
    pfg = state.pointer_flow_graph

    rep_var = state.get_variable(scope, ctx, Variable("rep"))
    mid_var = state.get_variable(scope, ctx, Variable("mid"))
    mem_var = state.get_variable(scope, ctx, Variable("mem"))
    rep_node = state.normal_node(rep_var)
    mid_node = state.normal_node(mid_var)
    mem_node = state.normal_node(mem_var)

    # Create a two-hop redirection chain to verify representative resolution.
    pfg.redirect_node(mid_node, rep_node)
    pfg._redirections[mem_node] = mid_node

    o1 = AbstractObject(ctx, AllocSite("o1", AllocKind.OBJECT))
    o2 = AbstractObject(ctx, AllocSite("o2", AllocKind.OBJECT))
    o3 = AbstractObject(ctx, AllocSite("o3", AllocKind.OBJECT))
    rep_pts = PointsToSet.from_objects((o1, o2), arena=arena)
    stale_mem_pts = PointsToSet.from_objects((o1, o2, o3), arena=arena)

    state.replace_points_to(rep_node, rep_pts)
    state.replace_points_to(rep_var, rep_pts)
    state.replace_points_to(mid_node, rep_pts)
    state.replace_points_to(mid_var, rep_pts)
    state.replace_points_to(mem_node, rep_pts)
    state.replace_points_to(mem_var, rep_pts)
    solver._widened_points_to_nodes.add(rep_node)

    payload = _make_payload(
        state,
        scope_vars={mem_var: stale_mem_pts},
        pfg_node_pts={mid_node: stale_mem_pts},
    )
    summary = _make_summary(payload)

    # Call the mixin implementation directly (bypassing PointerSolver's override).
    _SolverModulesMixin._hydrate_scc_payload(
        solver,
        payload,
        summary=summary,
        module_ir=None,
        is_summary_solver=False,
        handle_closability=False,
    )

    assert state._env[mem_var] == state._env[rep_var]
    assert state._env[mem_node] == state._env[rep_node]
    assert state._env[mid_var] == state._env[rep_var]
    assert state._env[mid_node] == state._env[rep_node]
    assert len(state._env[mem_var]) == 2

    queued = []
    while state._worklist:
        queued.append(state._worklist.pop())
    assert any(item[1] == rep_node and o3 in item[2] for item in queued)


def test_tuned_gc_threshold_nesting_exceptions_and_caller_preservation() -> None:
    orig = gc.get_threshold()
    was_enabled = gc.isenabled()
    try:
        gc.enable()
        gc.set_threshold(1500, 10, 10)

        # Nested contexts raise once and restore only when the outermost exits.
        with _tuned_gc_threshold():
            assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
            with _tuned_gc_threshold():
                assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
            assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
        assert gc.get_threshold() == (1500, 10, 10)

        # Exceptions at inner and outer levels still restore the exact threshold.
        with pytest.raises(RuntimeError, match="outer"):
            with _tuned_gc_threshold():
                assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
                with pytest.raises(ValueError, match="inner"):
                    with _tuned_gc_threshold():
                        assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
                        raise ValueError("inner")
                assert gc.get_threshold() == _SOLVER_GC_THRESHOLD
                raise RuntimeError("outer")
        assert gc.get_threshold() == (1500, 10, 10)

        # Higher caller thresholds are never lowered.
        high = (100_000, 80, 80)
        gc.set_threshold(*high)
        with _tuned_gc_threshold():
            assert gc.get_threshold() == high
        assert gc.get_threshold() == high

        # Disabled GC (either threshold0 == 0 or gc.disable()) is never re-enabled.
        gc.set_threshold(0, 10, 10)
        with _tuned_gc_threshold():
            assert gc.get_threshold() == (0, 10, 10)
        assert gc.get_threshold() == (0, 10, 10)

        gc.set_threshold(1500, 10, 10)
        gc.disable()
        with _tuned_gc_threshold():
            assert not gc.isenabled()
            assert gc.get_threshold() == (1500, 10, 10)
        assert not gc.isenabled()
        assert gc.get_threshold() == (1500, 10, 10)

        # PointerAnalysis.run() and direct solve_to_fixpoint() restore threshold.
        gc.enable()
        gc.set_threshold(1500, 10, 10)
        PointerAnalysis("x = [1, 2]\ny = x[0]\n").run()
        assert gc.get_threshold() == (1500, 10, 10)
        _make_solver().solve_to_fixpoint()
        assert gc.get_threshold() == (1500, 10, 10)
    finally:
        gc.set_threshold(*orig)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_config_defaults_and_persistent_rb_tree_removed() -> None:
    cfg = Config()
    assert cfg.context_policy == "2-cfa"
    assert cfg.index_sensitive is False
    assert importlib.util.find_spec("pyflow.analysis.alias.kcfa.utils.persistent_rb_tree") is None
