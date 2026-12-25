"""Read-only query interface over PointerSolver state."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph

from ..constraints import (
    AttrReadConstraint,
    AwaitConstraint,
    CallConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
)
from ..heap_model import Field
from ..object import AbstractObject, BuiltinClassObject, BuiltinFunctionObject, BuiltinMethodObject
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..solver_interface import ISolverQuery
from ..state import PointerAnalysisState
from ..unknown_tracker import UnknownKind, UnknownTracker
from ..variable import Variable


class SolverQuery(ISolverQuery):
    """Expose points-to, alias, call-graph, and diagnostic solver results."""

    def __init__(
        self,
        state: "PointerAnalysisState",
        stats: Dict[str, int],
        unknown_tracker: "UnknownTracker",
        fixpoint_complete: bool,
        frontend_complete: bool,
        semantic_complete: bool,
        incomplete_variables,
        incomplete_scopes,
        global_incomplete_reasons,
    ):
        self._state = state
        self._stats = stats
        self._unknown_tracker = unknown_tracker
        self._fixpoint_complete = fixpoint_complete
        self._frontend_complete = frontend_complete
        self._semantic_complete = semantic_complete
        self._incomplete_variables = incomplete_variables
        self._incomplete_scopes = incomplete_scopes
        self._global_incomplete_reasons = global_incomplete_reasons
        self._complete = fixpoint_complete and frontend_complete and semantic_complete
        self._statistics_cache: Dict[str, Any] | None = None
        self._completeness_predecessors = None
        self._completeness_index = None
        self._completeness_reason_tuple_cache: Dict[int, Tuple[Dict, ...]] = {}
        self._reason_list: List[Dict] = []
        self._reason_to_bit: Dict[Any, int] = {}

    def _reason_bit(self, reason: Dict) -> int:
        try:
            key = tuple(sorted(reason.items()))
        except TypeError:
            key = tuple(sorted((k, repr(v)) for k, v in reason.items()))
        bit = self._reason_to_bit.get(key)
        if bit is None:
            idx = len(self._reason_list)
            self._reason_list.append(reason)
            bit = 1 << idx
            self._reason_to_bit[key] = bit
        return bit

    def _reasons_mask(self, reasons) -> int:
        mask = 0
        for reason in reasons:
            mask |= self._reason_bit(reason)
        return mask

    def _mask_to_reasons(self, mask: int) -> Tuple[Dict, ...]:
        if not mask:
            return ()
        cached = self._completeness_reason_tuple_cache.get(mask)
        if cached is not None:
            return cached
        reason_list = self._reason_list
        out = []
        remaining = mask
        while remaining:
            lsb = remaining & -remaining
            out.append(reason_list[lsb.bit_length() - 1])
            remaining ^= lsb
        result = tuple(out)
        self._completeness_reason_tuple_cache[mask] = result
        return result

    def points_to(self, var: "Variable") -> "PointsToSet":
        return self._state.get_points_to(var)

    def get_field(self, obj: "AbstractObject", field: "Field") -> "PointsToSet":
        return self._state.raw_field_points_to(obj, field)

    def may_alias(self, v1: "Variable", v2: "Variable") -> bool:
        pts1 = self._state.get_points_to(v1)
        pts2 = self._state.get_points_to(v2)

        if not pts1.intersection(pts2).is_empty():
            return True
        # An unrelated unresolved call need not invalidate these bindings.
        if not all(hasattr(v, "scope") for v in (v1, v2)):
            return not self._complete
        complete, _ = self.completeness_for((v1, v2))
        return not complete

    def call_graph(self) -> "AbstractCallGraph":
        return self._state.call_graph

    def get_statistics(self) -> Dict[str, Any]:
        if self._statistics_cache is None:
            state_stats = self._state.get_statistics()
            unknown_stats = self._unknown_tracker.get_summary()
            stop_reason = "fixpoint" if self._fixpoint_complete else "solver_budget"
            if self._complete:
                incomplete_reason = None
            elif not self._fixpoint_complete:
                incomplete_reason = "solver_budget"
            elif not self._frontend_complete:
                incomplete_reason = "frontend_incomplete"
            else:
                incomplete_reason = "semantic_incomplete"
            self._statistics_cache = {
                **state_stats,
                **self._stats,
                "fixpoint_complete": self._fixpoint_complete,
                "frontend_complete": self._frontend_complete,
                "semantic_complete": self._semantic_complete,
                "complete": self._complete,
                "stop_reason": stop_reason,
                "incomplete_reason": incomplete_reason,
                **unknown_stats,
            }
        return dict(self._statistics_cache)

    def get_unknown_summary(self) -> Dict[str, int]:
        return self._unknown_tracker.get_summary()

    def get_unknown_details(self) -> List[Dict]:
        return self._unknown_tracker.get_detailed_report()

    def _load_completeness_predecessors(self):
        """Index dependencies backwards, including unresolved reads and calls."""
        if self._completeness_predecessors is not None:
            return self._completeness_predecessors
        graph = self._state.pointer_flow_graph
        predecessors = defaultdict(set)
        # Non-normal edges can still point to a node redirected during cycle
        # elimination. Normalize both ends before walking backwards.
        for source, edges in graph.succs.items():
            origin = graph.representative(source)
            for edge in edges:
                predecessors[graph.representative(edge.target)].add(origin)

        for scope, context, constraint in self._state.constraint_definitions:
            if isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                bases = (constraint.base,)
                target = constraint.target
            elif isinstance(constraint, LoadSubscrConstraint):
                bases = (constraint.base, constraint.index)
                target = constraint.target
            elif isinstance(constraint, CallConstraint) and constraint.target is not None:
                # A known alternative installs return edges only for that
                # callee. Missing alternatives may return additional aliases.
                bases = (constraint.callee,)
                # Builtin summaries can inspect an argument without installing
                # a copy edge (e.g. getattr's name or list's iterable). Missing
                # input facts then affect the result even if a fallback ran.
                callee = self._state.lookup_variable(scope, context, constraint.callee)
                if any(
                    isinstance(
                        obj, (BuiltinClassObject, BuiltinFunctionObject, BuiltinMethodObject)
                    )
                    for obj in self._state.get_points_to(callee)
                ):
                    bases += constraint.args + tuple(arg for _, arg in constraint.kwargs)
                target = constraint.target
            elif isinstance(constraint, AwaitConstraint) and constraint.target is not None:
                bases = (constraint.awaitable,)
                target = constraint.target
            else:
                continue
            target_node = graph.representative(
                NormalNode(self._state.lookup_variable(scope, context, target))
            )
            for base in bases:
                base_node = graph.representative(
                    NormalNode(self._state.lookup_variable(scope, context, base))
                )
                predecessors[target_node].add(base_node)
        self._completeness_predecessors = predecessors
        return predecessors

    def _ensure_completeness_index(self):
        """Precompute forward reason bitmasks (including object/field gaps) once."""
        if self._completeness_index is not None:
            return self._completeness_index

        state = self._state
        graph = state.pointer_flow_graph
        rep = graph.representative
        lookup_var = state.lookup_variable
        get_pts = state.get_points_to
        arena = state.arena
        nn_cache: Dict[Any, Any] = {}

        def rep_var_node(cvar):
            node = nn_cache.get(cvar)
            if node is None:
                node = rep(NormalNode(cvar))
                nn_cache[cvar] = node
            return node

        global_mask = self._reasons_mask(self._global_incomplete_reasons)
        if not self._fixpoint_complete:
            global_mask |= self._reason_bit(
                {
                    "kind": UnknownKind.SOLVER_BUDGET.value,
                    "message": "solver did not reach a fixed point",
                }
            )
        if not self._frontend_complete:
            global_mask |= self._reason_bit(
                {
                    "kind": UnknownKind.TRANSLATION_ERROR.value,
                    "message": "frontend translation was incomplete",
                }
            )

        scope_mask: Dict[Any, int] = {}
        node_mask: Dict[Any, int] = {}
        if not self._incomplete_scopes and not self._incomplete_variables:
            self._completeness_index = (global_mask, scope_mask, node_mask)
            return self._completeness_index

        for sc, sc_reasons in self._incomplete_scopes.items():
            if sc_reasons:
                scope_mask[sc] = self._reasons_mask(sc_reasons)

        successors: Dict[Any, set] = defaultdict(set)
        pfg_preds: Dict[Any, List[Any]] = defaultdict(list)
        for source, edges in graph.succs.items():
            origin = rep(source)
            succ_bucket = successors[origin]
            for edge in edges:
                dst = rep(edge.target)
                if dst != origin and dst not in succ_bucket:
                    succ_bucket.add(dst)
                    pfg_preds[dst].append(origin)

        field_read_bases: Dict[Any, set] = defaultdict(set)
        direct_receivers: Dict[Any, set] = defaultdict(set)
        invokes: List[Tuple[Any, Any, Any, Tuple[Any, ...]]] = []

        for scope, context, constraint in state.constraint_definitions:
            if isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                base_var = lookup_var(scope, context, constraint.base)
                target_var = lookup_var(scope, context, constraint.target)
                base_node = rep_var_node(base_var)
                target_node = rep_var_node(target_var)
                successors[base_node].add(target_node)
                field_read_bases[base_var].add(target_node)
                if isinstance(constraint, AttrReadConstraint):
                    direct_receivers[target_node].add(base_var)
            elif isinstance(constraint, LoadSubscrConstraint):
                base_var = lookup_var(scope, context, constraint.base)
                index_var = lookup_var(scope, context, constraint.index)
                target_var = lookup_var(scope, context, constraint.target)
                base_node = rep_var_node(base_var)
                index_node = rep_var_node(index_var)
                target_node = rep_var_node(target_var)
                successors[base_node].add(target_node)
                successors[index_node].add(target_node)
                field_read_bases[base_var].add(target_node)
            elif isinstance(constraint, CallConstraint):
                callee_var = lookup_var(scope, context, constraint.callee)
                arg_vars = tuple(
                    lookup_var(scope, context, v)
                    for v in (*constraint.args, *(arg for _, arg in constraint.kwargs))
                )
                target_var = (
                    lookup_var(scope, context, constraint.target)
                    if constraint.target is not None
                    else None
                )
                invokes.append((scope, callee_var, target_var, arg_vars))
                if target_var is not None:
                    target_node = rep_var_node(target_var)
                    callee_node = rep_var_node(callee_var)
                    successors[callee_node].add(target_node)
                    if arg_vars and any(
                        isinstance(
                            obj, (BuiltinClassObject, BuiltinFunctionObject, BuiltinMethodObject)
                        )
                        for obj in get_pts(callee_var)
                    ):
                        callee_objs = get_pts(callee_var)
                        is_getattr = any(
                            isinstance(obj, BuiltinFunctionObject)
                            and obj.function_name == "getattr"
                            for obj in callee_objs
                        )
                        for arg_var in arg_vars:
                            arg_node = rep_var_node(arg_var)
                            successors[arg_node].add(target_node)
                        if is_getattr:
                            field_read_bases[arg_vars[0]].add(target_node)
            elif isinstance(constraint, AwaitConstraint) and constraint.target is not None:
                await_node = rep_var_node(lookup_var(scope, context, constraint.awaitable))
                target_node = rep_var_node(lookup_var(scope, context, constraint.target))
                successors[await_node].add(target_node)

        var_queue = deque()
        var_in_queue = set()

        def mark_node(node, add_mask: int) -> None:
            if not add_mask:
                return
            old = node_mask.get(node, 0)
            new = old | add_mask
            if new != old:
                node_mask[node] = new
                if node not in var_in_queue:
                    var_in_queue.add(node)
                    var_queue.append(node)

        for source, source_reasons in self._incomplete_variables.items():
            if source_reasons:
                mark_node(rep_var_node(source), self._reasons_mask(source_reasons))

        if scope_mask:
            for node in state._normal_nodes.values():
                sm = scope_mask.get(node.var.scope)
                if sm:
                    mark_node(rep(node), sm)

        # Build object-field child adjacency lazily once for object gap propagation.
        field_cells_by_owner: Dict[Any, List[PointsToSet]] = defaultdict(list)
        if invokes and field_read_bases:
            from ..context import Ctx
            from ..variable import FieldAccess

            for k, pts in state._env.items():
                if (
                    type(k) is Ctx
                    and type(k.content) is FieldAccess
                    and (pts.objs_mask or pts.classmethods_mask or pts.instancemethods_mask)
                ):
                    field_cells_by_owner[k.content.obj].append(pts)

        field_reads_same_arena: List[Tuple[int, Tuple[Any, ...]]] = []
        field_reads_other_arena: List[Tuple[PointsToSet, Tuple[Any, ...]]] = []
        if field_read_bases:
            for base_var, target_nodes in field_read_bases.items():
                if not target_nodes:
                    continue
                pts = get_pts(base_var)
                all_mask = pts.objs_mask | pts.classmethods_mask | pts.instancemethods_mask
                if not all_mask:
                    continue
                targets = tuple(target_nodes)
                if pts.arena is arena:
                    field_reads_same_arena.append((all_mask, targets))
                else:
                    field_reads_other_arena.append((pts, targets))

        owner_child_masks: Dict[Any, Tuple[int, Optional[List[PointsToSet]]]] = {}
        obj_mask: Dict[Any, int] = {}
        obj_queue = deque()
        obj_in_queue = set()
        callee_gap_mask: Dict[Any, int] = {}
        recv_queue = deque()
        recv_in_queue = set()
        obj_to_id = arena._obj_to_id
        id_to_obj = arena._id_to_obj
        incomplete_vars = self._incomplete_variables
        invokes_by_callee: Dict[Any, List[Tuple[Any, Any, Any, Tuple[Any, ...]]]] = defaultdict(
            list
        )
        for inv in invokes:
            invokes_by_callee[rep_var_node(inv[1])].append(inv)
        pending_invokes = list(invokes)

        # Filter out implicit_exceptions_unmodeled when propagating object
        # mutation gaps: an unmodeled implicit exception flowing into a handler
        # variable cannot mutate unrelated heap objects read elsewhere.
        non_mutation_mask = 0
        for idx, reason in enumerate(self._reason_list):
            if reason.get("kind") == "implicit_exceptions_unmodeled":
                non_mutation_mask |= 1 << idx

        while True:
            touched_callees = set()
            while var_queue:
                cur = var_queue.popleft()
                var_in_queue.discard(cur)
                cur_mask = node_mask[cur]
                if cur in invokes_by_callee:
                    touched_callees.add(cur)
                for dst in successors.get(cur, ()):
                    old = node_mask.get(dst, 0)
                    new = old | cur_mask
                    if new != old:
                        node_mask[dst] = new
                        if dst not in var_in_queue:
                            var_in_queue.add(dst)
                            var_queue.append(dst)

            if not field_read_bases or not pending_invokes:
                break

            if touched_callees:
                for c_node in touched_callees:
                    pending_invokes.extend(invokes_by_callee[c_node])

            for scope, callee_var, target_var, arg_vars in pending_invokes:
                callee_node = rep_var_node(callee_var)
                gap = (
                    node_mask.get(callee_node, 0) | scope_mask.get(scope, 0)
                ) & ~non_mutation_mask
                if target_var is not None:
                    t_reasons = incomplete_vars.get(target_var)
                    if t_reasons:
                        gap |= self._reasons_mask(t_reasons) & ~non_mutation_mask
                if not gap:
                    continue
                for src_var in arg_vars:
                    for obj in get_pts(src_var):
                        old = obj_mask.get(obj, 0)
                        new = old | gap
                        if new != old:
                            obj_mask[obj] = new
                            if obj not in obj_in_queue:
                                obj_in_queue.add(obj)
                                obj_queue.append(obj)
                old_callee_gap = callee_gap_mask.get(callee_node, 0)
                new_callee_gap = old_callee_gap | gap
                if new_callee_gap != old_callee_gap:
                    callee_gap_mask[callee_node] = new_callee_gap
                    if callee_node not in recv_in_queue:
                        recv_in_queue.add(callee_node)
                        recv_queue.append(callee_node)
            pending_invokes.clear()

            while recv_queue:
                cur_recv = recv_queue.popleft()
                recv_in_queue.discard(cur_recv)
                r_gap = callee_gap_mask[cur_recv]
                for base_var in direct_receivers.get(cur_recv, ()):
                    for obj in get_pts(base_var):
                        old = obj_mask.get(obj, 0)
                        new = old | r_gap
                        if new != old:
                            obj_mask[obj] = new
                            if obj not in obj_in_queue:
                                obj_in_queue.add(obj)
                                obj_queue.append(obj)
                for pred in pfg_preds.get(cur_recv, ()):
                    old_pred_gap = callee_gap_mask.get(pred, 0)
                    new_pred_gap = old_pred_gap | r_gap
                    if new_pred_gap != old_pred_gap:
                        callee_gap_mask[pred] = new_pred_gap
                        if pred not in recv_in_queue:
                            recv_in_queue.add(pred)
                            recv_queue.append(pred)

            if not obj_queue:
                break

            step_all_bits = 0
            step_gap_objs = set() if field_reads_other_arena else None
            while obj_queue:
                owner = obj_queue.popleft()
                obj_in_queue.discard(owner)
                obj_id = obj_to_id.get(owner)
                if obj_id is not None:
                    step_all_bits |= 1 << obj_id
                if step_gap_objs is not None:
                    step_gap_objs.add(owner)
                owner_gap = obj_mask[owner]
                merged = owner_child_masks.get(owner)
                if merged is None:
                    cells = field_cells_by_owner.pop(owner, None)
                    if not cells:
                        merged = (0, None)
                    else:
                        c_all = 0
                        other_cells = None
                        for child_pts in cells:
                            if child_pts.arena is arena:
                                c_all |= (
                                    child_pts.objs_mask
                                    | child_pts.classmethods_mask
                                    | child_pts.instancemethods_mask
                                )
                            elif other_cells is None:
                                other_cells = [child_pts]
                            else:
                                other_cells.append(child_pts)
                        merged = (c_all, other_cells)
                    owner_child_masks[owner] = merged
                c_all, other_cells = merged
                mask = c_all
                while mask:
                    least = mask & -mask
                    child = id_to_obj[least.bit_length() - 1]
                    mask ^= least
                    old = obj_mask.get(child, 0)
                    new = old | owner_gap
                    if new != old:
                        obj_mask[child] = new
                        if child not in obj_in_queue:
                            obj_in_queue.add(child)
                            obj_queue.append(child)
                if other_cells is not None:
                    for child_pts in other_cells:
                        for child in child_pts:
                            old = obj_mask.get(child, 0)
                            new = old | owner_gap
                            if new != old:
                                obj_mask[child] = new
                                if child not in obj_in_queue:
                                    obj_in_queue.add(child)
                                    obj_queue.append(child)

            if step_all_bits:
                for all_mask, targets in field_reads_same_arena:
                    hit = all_mask & step_all_bits
                    if not hit:
                        continue
                    base_gap = 0
                    while hit:
                        least = hit & -hit
                        base_gap |= obj_mask.get(id_to_obj[least.bit_length() - 1], 0)
                        hit ^= least
                    if base_gap:
                        for tgt in targets:
                            mark_node(tgt, base_gap)

            if step_gap_objs:
                for pts, targets in field_reads_other_arena:
                    base_gap = 0
                    for obj in pts:
                        if obj in step_gap_objs:
                            base_gap |= obj_mask.get(obj, 0)
                    if base_gap:
                        for tgt in targets:
                            mark_node(tgt, base_gap)

            if not var_queue:
                break

        self._completeness_index = (global_mask, scope_mask, node_mask)
        return self._completeness_index

    def completeness_for(self, variables, *, scopes=()) -> Tuple[bool, Tuple[Dict, ...]]:
        """Return completeness for the dataflow region reaching variables."""
        global_mask, scope_mask, node_mask = self._ensure_completeness_index()
        mask = global_mask
        if scope_mask or node_mask:
            rep = self._state.pointer_flow_graph.representative
            for target in variables:
                mask |= node_mask.get(rep(NormalNode(target)), 0)
                t_scope = getattr(target, "scope", None)
                if t_scope is not None:
                    mask |= scope_mask.get(t_scope, 0)
            for scope in scopes:
                mask |= scope_mask.get(scope, 0)
        reasons = self._mask_to_reasons(mask)
        return not reasons, reasons
