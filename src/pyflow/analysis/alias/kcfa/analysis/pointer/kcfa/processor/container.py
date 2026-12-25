"""Model container allocation and element flow for pointer analysis."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    ConstOperand,
    ContainerKind,
    Reg,
)
from .processor import Processor
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ByteArrayObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    InstanceObject,
    ListObject,
    SetObject,
    TupleObject,
)
from ..heap_model import SEQUENCE_POSITION_LIMIT, attr, dict_keys, elem, elem_only, key
from ..points_to_set import PointsToSet
from ..constraints import (
    AllocConstraint,
    CallConstraint,
    CopyConstraint,
    LoadSubscrConstraint,
    StoreSubscrConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import CallSite
from ..variable import Variable, VariableKind
from ..stable_key import stable_token

if TYPE_CHECKING:
    from ..pointer_flow_graph import NormalNode
    from ..solver import PointerSolver
    from ..context import Ctx, Scope, AbstractContext
    from ..constraints import AllocConstraint, Constraint


class ContainerProcessor(Processor):
    """Handle container allocations and subscript load/store constraints.

    With index sensitivity enabled, constant keys receive precise synthetic
    fields while a generic element field preserves sound flow for unknown keys.
    """

    def __init__(self, index_sensitive: bool = True):
        """Initialize the processor and optionally retain constant indices."""
        self.index_sensitive = index_sensitive
        self._installed_slice_ops: set[tuple] = set()
        self._load_subscr_states: dict[tuple, dict[str, Any]] = {}

    def handle_allocation(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        context: "AbstractContext",
        c: "AllocConstraint",
    ) -> bool:
        state = solver.state

        obj = None

        if c.alloc_site.kind == AllocKind.LIST and self.index_sensitive:
            obj = self._alloc_list(scope, context, c)

        elif c.alloc_site.kind == AllocKind.TUPLE and self.index_sensitive:
            obj = self._alloc_tuple(scope, context, c)

        elif c.alloc_site.kind == AllocKind.DICT and self.index_sensitive:
            obj = self._alloc_dict(scope, context, c)

        elif c.alloc_site.kind == AllocKind.SET and self.index_sensitive:
            obj = self._alloc_set(scope, context, c)

        if obj is not None:
            state._heap.set_obj(scope, context, c.alloc_site, obj)
            state.obj_scope[obj] = scope
            if (
                self._literal_positions_are_complete(c.alloc_site)
                or target in state._precise_container_targets
            ):
                state._precise_container_objects.add(obj)
            solver.handle_new_points_to(
                target, scope, PointsToSet.singleton(obj, arena=state.arena)
            )
            return True

        return False

    def _alloc_list(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ListObject":
        """Allocate list object."""
        obj = ListObject(context, c.alloc_site)
        return obj

    def _alloc_tuple(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "TupleObject":
        """Allocate tuple object."""
        obj = TupleObject(context, c.alloc_site)
        return obj

    def _alloc_dict(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "DictObject":
        """Allocate dict object."""
        obj = DictObject(context, c.alloc_site)
        return obj

    def _alloc_set(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "SetObject":
        """Allocate set object."""
        obj = SetObject(context, c.alloc_site)
        return obj

    @staticmethod
    def _literal_positions_are_complete(alloc_site) -> bool:
        """Whether a literal has a key cell for every element."""
        explicit = getattr(alloc_site, "positions_complete", None)
        if explicit is not None:
            return explicit
        stmt = getattr(alloc_site, "stmt", None)
        if isinstance(stmt, AllocSequence) and stmt.kind in (
            ContainerKind.LIST,
            ContainerKind.TUPLE,
        ):
            return all(isinstance(op, Reg) and not starred for op, starred in stmt.elements)
        if isinstance(stmt, AllocDict):
            return all(
                isinstance(val, Reg) and isinstance(key_op, (ConstOperand, Reg))
                for key_op, val in stmt.entries
            )
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        if isinstance(constraint, LoadSubscrConstraint):
            return self._apply_load_subscr(solver, scope, target, constraint, pts)
        elif isinstance(constraint, StoreSubscrConstraint):
            return self._apply_store_subscr(solver, scope, target, constraint, pts)
        return False

    @staticmethod
    def _literal_sequence_length(obj: Any) -> Optional[int]:
        """Return the statically known length of a literal sequence object.

        ``None`` means the length cannot be determined (non-literal container,
        starred element, or an unsupported literal form).
        """
        alloc_site = getattr(obj, "alloc_site", None)
        explicit_len = getattr(alloc_site, "literal_length", None)
        if explicit_len is not None:
            return explicit_len
        if getattr(alloc_site, "positions_complete", None) is False:
            return None
        stmt = getattr(alloc_site, "stmt", None)
        if (
            isinstance(stmt, AllocSequence)
            and stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
            and not any(starred for _, starred in stmt.elements)
        ):
            return len(stmt.elements)
        return None

    @staticmethod
    def _propagate_sequence_copy_index(state, base_objects: PointsToSet, index: int) -> None:
        """Demand-propagate positional ``key(index)`` through ``list(src)``/``tuple(src)``."""
        for obj in base_objects:
            if obj in state._sequence_copy_sources:
                state.ensure_sequence_copy_index(obj, index)

    def _add_negative_index_loads(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        c: "LoadSubscrConstraint",
        index_value: Any,
        base_objects: PointsToSet,
    ) -> None:
        """Resolve ``seq[-n]`` against a literal sequence's known length."""
        if not isinstance(index_value, int) or isinstance(index_value, bool) or index_value >= 0:
            return
        for base_obj in base_objects:
            if not isinstance(base_obj, (ListObject, TupleObject)):
                continue
            if isinstance(base_obj, ListObject):
                state = solver.state

                def fallback_elem(b_obj=base_obj) -> None:
                    if state.is_list_length_mutated(b_obj):
                        solver.add_constraint(
                            scope,
                            scope.context,
                            LoadConstraint(c.base, elem(), c.target),
                        )

                state.dependencies.subscribe(
                    ("load-neg-list-len", scope, scope.context, c, base_obj),
                    (("list-length-mutated", base_obj),),
                    fallback_elem,
                    run_initial=True,
                )
            length = self._literal_sequence_length(base_obj)
            if length is None or index_value < -length:
                continue
            solver.add_constraint(
                scope,
                scope.context,
                LoadConstraint(c.base, key(length + index_value), c.target),
            )

    @staticmethod
    def _extract_constant_slice_bounds(
        slice_obj: "BuiltinInstanceObject",
    ) -> Optional[tuple[Optional[int], Optional[int]]]:
        """Return ``(start, stop)`` when a slice has literal step-1 integer/None bounds."""
        site = slice_obj.alloc_site.stmt
        if not isinstance(site, AllocSlice):
            return None

        def _const_int_or_none(bound) -> tuple[bool, Optional[int]]:
            if bound is None:
                return True, None
            if isinstance(bound, ConstOperand):
                val = bound.value
                if val is None:
                    return True, None
                if isinstance(val, int) and not isinstance(val, bool):
                    return True, val
            return False, None

        ok_step, step_val = _const_int_or_none(site.step)
        if not ok_step or (step_val is not None and step_val != 1):
            return None
        ok_start, start_val = _const_int_or_none(site.lower)
        ok_stop, stop_val = _const_int_or_none(site.upper)
        if not ok_start or not ok_stop:
            return None
        return start_val, stop_val

    def _install_slice_load_for_pair(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        c: "LoadSubscrConstraint",
        base_obj: "AbstractObject",
        slice_obj: "BuiltinInstanceObject",
    ) -> None:
        """Install precise or fallback slice result flow for one ``(base, slice)`` pair."""
        state = solver.state
        matched_kind = None
        matched_cls = None
        for kind, cls_type, builtin_name in (
            (AllocKind.LIST, ListObject, "list"),
            (AllocKind.TUPLE, TupleObject, "tuple"),
        ):
            if isinstance(base_obj, cls_type) and not isinstance(base_obj, ByteArrayObject):
                matched_kind = kind
                matched_cls = cls_type
                break
            if isinstance(base_obj, InstanceObject):
                if state.builtin_base_name(base_obj.class_obj) is None:
                    state.dependencies.subscribe(
                        ("load-subscr-builtin-base", scope, scope.context, c, base_obj.class_obj),
                        (("class-variants", base_obj.class_obj),),
                        lambda: self._apply_load_subscr(
                            solver,
                            scope,
                            state.get_variable(scope, scope.context, c.index),
                            c,
                            state.get_points_to(state.get_variable(scope, scope.context, c.index)),
                        ),
                    )
                if state.builtin_base_name(base_obj.class_obj) == builtin_name or (
                    kind is AllocKind.TUPLE and solver._is_namedtuple_class(base_obj.class_obj)
                ):
                    matched_kind = kind
                    matched_cls = None
                    break
        if matched_kind is None:
            return

        bounds = (
            self._extract_constant_slice_bounds(slice_obj)
            if matched_cls is not None
            and isinstance(base_obj, matched_cls)
            and base_obj in state._precise_container_objects
            and (not isinstance(base_obj, ListObject) or not state.is_list_length_mutated(base_obj))
            else None
        )
        length = self._literal_sequence_length(base_obj) if bounds is not None else None
        if bounds is not None and length is not None:
            start_val, stop_val = bounds
            s_idx, e_idx, _ = slice(start_val, stop_val, 1).indices(length)
            res_len = max(0, e_idx - s_idx)
            if res_len <= SEQUENCE_POSITION_LIMIT:
                p_key = ("precise-load-slice", scope, scope.context, c, base_obj, slice_obj)
                if p_key in self._installed_slice_ops:
                    return
                self._installed_slice_ops.add(p_key)
                c_tok = stable_token(
                    (scope, scope.context, c.base, c.index, c.target, base_obj, slice_obj)
                )
                slice_site = AllocSite.synthetic(
                    matched_kind,
                    ("load-slice-precise", c_tok, matched_kind.value),
                    site=c.site,
                    positions_complete=True,
                    literal_length=res_len,
                )
                slice_res = (
                    ListObject(scope.context, slice_site)
                    if matched_kind is AllocKind.LIST
                    else TupleObject(scope.context, slice_site)
                )
                state._heap.set_obj(scope, scope.context, slice_site, slice_res)
                state.obj_scope[slice_res] = scope
                state._precise_container_objects.add(slice_res)
                res_elem = state.raw_field(scope, scope.context, slice_res, elem())
                res_elem_only = state.raw_field(scope, scope.context, slice_res, elem_only())
                for j in range(res_len):
                    src_f = state.raw_field(scope, scope.context, base_obj, key(s_idx + j))
                    dst_f = state.raw_field(scope, scope.context, slice_res, key(j))
                    state._add_var_points_flow(src_f, dst_f)
                    state._add_var_points_flow(src_f, res_elem)
                src_elem_only = state.raw_field(scope, scope.context, base_obj, elem_only())
                state._add_var_points_flow(src_elem_only, res_elem_only)
                state._add_var_points_flow(src_elem_only, res_elem)
                if isinstance(base_obj, ListObject):

                    def invalidate_precise_slice(
                        b_obj=base_obj,
                        s_res=slice_res,
                        r_elem=res_elem,
                        r_elem_only=res_elem_only,
                    ) -> None:
                        if state.is_list_length_mutated(b_obj):
                            state._precise_container_objects.discard(s_res)
                            state.mark_list_length_mutated(s_res)
                            src_el = state.raw_field(scope, scope.context, b_obj, elem())
                            state._add_var_points_flow(src_el, r_elem)
                            state._add_var_points_flow(src_el, r_elem_only)

                    state.dependencies.subscribe(
                        ("precise-slice-len", p_key),
                        (("list-length-mutated", base_obj),),
                        invalidate_precise_slice,
                        run_initial=True,
                    )
                target_ctx = state.get_variable(scope, scope.context, c.target)
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(slice_res, arena=state.arena)
                )
                return

        slice_key = ("load-slice", scope, scope.context, c, matched_kind)
        if slice_key in self._installed_slice_ops:
            return
        self._installed_slice_ops.add(slice_key)
        c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
        slice_site = AllocSite.synthetic(
            matched_kind,
            ("load-slice", c_tok, matched_kind.value),
            site=c.site,
            positions_complete=False,
        )
        slice_var = Variable(
            name=f"$slice_result@{c_tok}@{matched_kind.value}", kind=VariableKind.TEMPORARY
        )
        slice_elem = Variable(
            name=f"$slice_elem@{c_tok}@{matched_kind.value}", kind=VariableKind.TEMPORARY
        )
        solver.add_constraint(
            scope,
            scope.context,
            AllocConstraint(target=slice_var, alloc_site=slice_site),
        )
        solver.add_constraint(scope, scope.context, LoadConstraint(c.base, elem(), slice_elem))
        solver.add_constraint(scope, scope.context, StoreConstraint(slice_var, elem(), slice_elem))
        solver.add_constraint(
            scope, scope.context, StoreConstraint(slice_var, elem_only(), slice_elem)
        )
        solver.add_constraint(scope, scope.context, CopyConstraint(slice_var, c.target))

    def _install_buffer_slice(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        c: "LoadSubscrConstraint",
        base: "AbstractObject",
    ) -> None:
        view = isinstance(base, BuiltinInstanceObject) and base.builtin_type == "memoryview"
        if not view and not isinstance(base, ByteArrayObject):
            return
        token = ("buffer-slice", scope, scope.context, c, base)
        if token in self._installed_slice_ops:
            return
        self._installed_slice_ops.add(token)
        state = solver.state
        site = AllocSite.synthetic(
            AllocKind.OBJECT if view else AllocKind.LIST,
            ("buffer-slice", stable_token(c)),
            site=c.site,
        )
        result = (
            BuiltinInstanceObject(scope.context, site, "memoryview")
            if view
            else ByteArrayObject(scope.context, site)
        )
        solver.handle_new_points_to(
            state.get_variable(scope, scope.context, c.target),
            scope,
            PointsToSet.singleton(result, arena=state.arena),
        )
        source_elem = state.raw_field(scope, scope.context, base, elem())
        result_elem = state.raw_field(scope, scope.context, result, elem())
        state._add_var_points_flow(source_elem, result_elem)
        if view:
            state._add_var_points_flow(result_elem, source_elem)
            state._add_var_points_flow(
                state.raw_field(scope, scope.context, base, attr("obj")),
                state.raw_field(scope, scope.context, result, attr("obj")),
            )

    def _install_subscript_hooks(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        c: "LoadSubscrConstraint",
        base_obj: "AbstractObject",
        index_obj: "InstanceObject",
    ) -> None:
        state = solver.state
        hook_name = (
            "__hash__"
            if (
                isinstance(base_obj, (DictObject, DictViewObject))
                or (
                    isinstance(base_obj, InstanceObject)
                    and state.builtin_base_name(base_obj.class_obj) == "dict"
                )
            )
            else "__index__"
        )
        token = ("subscript-hook", scope, c, index_obj, hook_name)
        if token not in self._installed_slice_ops:
            self._installed_slice_ops.add(token)
            solver.special_methods.probe(scope, index_obj, c.index, hook_name, c.site)

    def _apply_load_subscr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        variable: "Ctx",
        c: "LoadSubscrConstraint",
        pts: "PointsToSet",
    ):
        """Apply load constraint: target = base[index] using delta tracking."""
        state = solver.state
        entry_key = (scope, scope.context, c)
        entry = self._load_subscr_states.get(entry_key)
        base_ctx = state.get_variable(scope, scope.context, c.base)
        index_ctx = state.get_variable(scope, scope.context, c.index)
        if entry is None:
            entry = {
                "last_base_pts": None,
                "last_index_pts": None,
                "seen_bases": [],
                "seen_bases_set": set(),
                "seen_const_ints": [],
                "seen_const_ints_set": set(),
                "seen_slices": [],
                "seen_slices_set": set(),
                "seen_instances": [],
                "seen_instances_set": set(),
                "seen_indices": set(),
                "has_index": False,
                "has_slice": False,
                "has_non_slice_non_const": False,
                "has_str_base": False,
                "has_bytes_base": False,
                "has_non_precise_non_view": False,
                "has_dict_view": False,
                "has_non_str_const_idx": False,
                "has_int_const_idx": False,
                "has_unresolved_neg_idx": False,
                "emitted_elem": False,
                "emitted_elem_only": False,
            }
            self._load_subscr_states[entry_key] = entry
            state.dependencies.subscribe(
                ("load-subscr-base", scope, scope.context, c),
                (base_ctx,),
                lambda: self._apply_load_subscr(
                    solver, scope, index_ctx, c, state.get_points_to(index_ctx)
                ),
            )

        base_objects = state.get_points_to(base_ctx)
        if base_objects.is_empty():
            return True

        last_base_pts = entry["last_base_pts"]
        if base_objects != last_base_pts:
            new_bases = (
                base_objects - last_base_pts
                if last_base_pts is not None and base_objects.arena is last_base_pts.arena
                else base_objects
            )
            entry["last_base_pts"] = base_objects
            added_bases = []
            seen_bases_set = entry["seen_bases_set"]
            for base_obj in new_bases:
                if base_obj in seen_bases_set:
                    continue
                seen_bases_set.add(base_obj)
                entry["seen_bases"].append(base_obj)
                added_bases.append(base_obj)
                if not entry["has_str_base"] and (
                    (isinstance(base_obj, BuiltinInstanceObject) and base_obj.builtin_type == "str")
                    or (isinstance(base_obj, ConstantObject) and isinstance(base_obj.value, str))
                    or getattr(getattr(base_obj, "alloc_site", None), "kind", None)
                    is AllocKind.STRING
                ):
                    entry["has_str_base"] = True
                if not entry["has_bytes_base"] and (
                    (
                        isinstance(base_obj, BuiltinInstanceObject)
                        and base_obj.builtin_type == "bytes"
                    )
                    or (isinstance(base_obj, ConstantObject) and isinstance(base_obj.value, bytes))
                ):
                    entry["has_bytes_base"] = True
                if isinstance(base_obj, DictViewObject):
                    entry["has_dict_view"] = True
                elif base_obj not in state._precise_container_objects:
                    entry["has_non_precise_non_view"] = True
        else:
            added_bases = []

        last_index_pts = entry["last_index_pts"]
        if pts != last_index_pts:
            new_indices = (
                pts - last_index_pts
                if last_index_pts is not None and pts.arena is last_index_pts.arena
                else pts
            )
            entry["last_index_pts"] = pts
            added_indices = []
            seen_indices = entry["seen_indices"]
            for index_obj in new_indices:
                if index_obj in seen_indices:
                    continue
                seen_indices.add(index_obj)
                added_indices.append(index_obj)
        else:
            added_indices = []

        if pts:
            entry["has_index"] = True

        # Handle newly arrived index objects against all seen bases.
        all_bases = entry["seen_bases"]
        for index_obj in added_indices:
            if isinstance(index_obj, ConstantObject):
                val = index_obj.value
                solver.add_constraint(
                    scope, scope.context, LoadConstraint(c.base, key(val), c.target)
                )
                if not isinstance(val, str):
                    entry["has_non_str_const_idx"] = True
                if isinstance(val, int) and not isinstance(val, bool):
                    entry["has_int_const_idx"] = True
                    if val not in entry["seen_const_ints_set"]:
                        entry["seen_const_ints_set"].add(val)
                        entry["seen_const_ints"].append(val)
                    if val >= 0:
                        self._propagate_sequence_copy_index(state, all_bases, val)
                    else:
                        self._add_negative_index_loads(solver, scope, c, val, all_bases)
                        for base_obj in all_bases:
                            if isinstance(base_obj, (ListObject, TupleObject)) and (
                                self._literal_sequence_length(base_obj) is None
                                or (
                                    isinstance(base_obj, ListObject)
                                    and state.is_list_length_mutated(base_obj)
                                )
                            ):
                                entry["has_unresolved_neg_idx"] = True
            elif isinstance(index_obj, BuiltinInstanceObject) and index_obj.builtin_type == "slice":
                entry["has_slice"] = True
                if index_obj not in entry["seen_slices_set"]:
                    entry["seen_slices_set"].add(index_obj)
                    entry["seen_slices"].append(index_obj)
                for base_obj in all_bases:
                    self._install_slice_load_for_pair(solver, scope, c, base_obj, index_obj)
                    self._install_buffer_slice(solver, scope, c, base_obj)
            else:
                entry["has_non_slice_non_const"] = True
                for base_obj in all_bases:
                    self._install_buffer_slice(solver, scope, c, base_obj)
            if isinstance(index_obj, InstanceObject):
                if index_obj not in entry["seen_instances_set"]:
                    entry["seen_instances_set"].add(index_obj)
                    entry["seen_instances"].append(index_obj)
                for base_obj in all_bases:
                    self._install_subscript_hooks(solver, scope, c, base_obj, index_obj)

        # Handle newly arrived base objects against all previously seen indices.
        if added_bases:
            for val in entry["seen_const_ints"]:
                if val >= 0:
                    self._propagate_sequence_copy_index(state, added_bases, val)
                else:
                    self._add_negative_index_loads(solver, scope, c, val, added_bases)
                    for base_obj in added_bases:
                        if isinstance(base_obj, (ListObject, TupleObject)) and (
                            self._literal_sequence_length(base_obj) is None
                            or (
                                isinstance(base_obj, ListObject)
                                and state.is_list_length_mutated(base_obj)
                            )
                        ):
                            entry["has_unresolved_neg_idx"] = True
            for slice_obj in entry["seen_slices"]:
                for base_obj in added_bases:
                    self._install_slice_load_for_pair(solver, scope, c, base_obj, slice_obj)
                    self._install_buffer_slice(solver, scope, c, base_obj)
            if entry["has_non_slice_non_const"]:
                for base_obj in added_bases:
                    self._install_buffer_slice(solver, scope, c, base_obj)
            for index_obj in entry["seen_instances"]:
                for base_obj in added_bases:
                    self._install_subscript_hooks(solver, scope, c, base_obj, index_obj)

        if entry["has_index"]:
            if (
                entry["has_str_base"]
                and ("load-subscr-str", scope, scope.context, c) not in self._installed_slice_ops
            ):
                self._installed_slice_ops.add(("load-subscr-str", scope, scope.context, c))
                target_ctx = state.get_variable(scope, scope.context, c.target)
                c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
                str_obj = AbstractObject(
                    context=scope.context,
                    alloc_site=AllocSite(
                        stmt=c.site if c.site is not None else f"<str-subscr:{c_tok}>",
                        kind=AllocKind.STRING,
                    ),
                )
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(str_obj, arena=state.arena),
                )
            if entry["has_bytes_base"]:
                target_ctx = state.get_variable(scope, scope.context, c.target)
                c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
                if (entry["has_slice"] or entry["has_non_slice_non_const"]) and (
                    "load-subscr-bytes-slice",
                    scope,
                    scope.context,
                    c,
                ) not in self._installed_slice_ops:
                    self._installed_slice_ops.add(
                        ("load-subscr-bytes-slice", scope, scope.context, c)
                    )
                    bytes_obj = BuiltinInstanceObject(
                        context=scope.context,
                        alloc_site=AllocSite(
                            stmt=c.site if c.site is not None else f"<bytes-subscr:{c_tok}>",
                            kind=AllocKind.OBJECT,
                        ),
                        builtin_type="bytes",
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(bytes_obj, arena=state.arena),
                    )
                if (entry["has_non_slice_non_const"] or entry["has_int_const_idx"]) and (
                    "load-subscr-bytes-int",
                    scope,
                    scope.context,
                    c,
                ) not in self._installed_slice_ops:
                    self._installed_slice_ops.add(
                        ("load-subscr-bytes-int", scope, scope.context, c)
                    )
                    int_obj = AbstractObject(
                        context=scope.context,
                        alloc_site=AllocSite(
                            stmt=c.site if c.site is not None else f"<bytes-idx:{c_tok}>",
                            kind=AllocKind.INTEGER,
                        ),
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(int_obj, arena=state.arena),
                    )

        # Re-check whether any previously precise base list became imprecise
        # (e.g. via slice store invalidation).
        if not entry["has_non_precise_non_view"]:
            for base_obj in all_bases:
                if not isinstance(base_obj, DictViewObject) and (
                    base_obj not in state._precise_container_objects
                ):
                    entry["has_non_precise_non_view"] = True
                    break

        precise_non_slice = (
            entry["has_index"]
            and not entry["has_non_slice_non_const"]
            and not entry["has_unresolved_neg_idx"]
            and not entry["has_non_precise_non_view"]
            and not (entry["has_dict_view"] and entry["has_non_str_const_idx"])
        )
        if precise_non_slice and (not entry["has_slice"] or entry["has_int_const_idx"]):
            if not entry["emitted_elem_only"]:
                entry["emitted_elem_only"] = True
                solver.add_constraint(
                    scope,
                    scope.context,
                    LoadConstraint(c.base, elem_only(), c.target),
                )
        elif entry["has_non_slice_non_const"] or (
            not entry["has_slice"] or entry["has_int_const_idx"]
        ):
            if not entry["emitted_elem"]:
                entry["emitted_elem"] = True
                solver.add_constraint(
                    scope,
                    scope.context,
                    LoadConstraint(c.base, elem(), c.target),
                )
        return True

    def _apply_store_subscr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        variable: "Ctx",
        c: "StoreSubscrConstraint",
        pts: "PointsToSet",
    ):
        """Apply store constraint: base[index] = source."""

        # An empty index set means "the index is not known", not "no store
        # happens": keep the write visible through the generic element cell.
        unknown_index = len(pts) == 0
        negative_int_index = False
        stored_elem = False
        has_slice_index = False
        for index_obj in pts:
            if isinstance(index_obj, ConstantObject):
                field = key(index_obj.value)
                solver.add_constraint(
                    scope, scope.context, StoreConstraint(c.base, field, c.source)
                )
                stored_elem = True
                if (
                    isinstance(index_obj.value, int)
                    and not isinstance(index_obj.value, bool)
                    and index_obj.value < 0
                ):
                    negative_int_index = True
            elif isinstance(index_obj, BuiltinInstanceObject) and index_obj.builtin_type == "slice":
                has_slice_index = True
            else:
                unknown_index = True
        if has_slice_index:
            state = solver.state
            base_ctx = state.get_variable(scope, scope.context, c.base)

            def invalidate_list_slice(list_obj: "AbstractObject") -> None:
                if isinstance(list_obj, ByteArrayObject):
                    return
                state.mark_list_length_mutated(list_obj)
                state._precise_container_objects.discard(list_obj)
                src_el = state.raw_field(scope, scope.context, list_obj, elem())
                dst_el_only = state.raw_field(scope, scope.context, list_obj, elem_only())
                state._add_var_points_flow(src_el, dst_el_only)

            state.on_each_object(
                ("store-slice-list-invalidate", scope, scope.context, c),
                base_ctx,
                invalidate_list_slice,
                obj_types=ListObject,
                immediate=True,
            )
            c_tok = stable_token((scope, scope.context, c.base, c.index, c.source))
            slice_src = Variable(name=f"$slice_store_elem@{c_tok}", kind=VariableKind.TEMPORARY)
            solver.add_constraint(scope, scope.context, LoadConstraint(c.source, elem(), slice_src))
            handler = solver.builtin_manager.get_handler() if solver.builtin_manager else None
            if handler is not None:
                slice_call = CallConstraint(
                    callee=Variable(name=f"$slice_store_iter@{c_tok}", kind=VariableKind.TEMPORARY),
                    args=(c.source,),
                    kwargs=(),
                    target=slice_src,
                    call_site=CallSite(
                        statement=c.site if c.site is not None else scope.stmt,
                        scope_name=scope.stmt.get_qualname(),
                    ),
                )
                for sub_c in handler._emit_iterable_elem_reads(
                    scope, scope.context, slice_call, c.source, slice_src, f"slice_store_{c_tok}"
                ):
                    solver.add_constraint(scope, scope.context, sub_c)
            solver.add_constraint(scope, scope.context, StoreConstraint(c.base, elem(), slice_src))
            solver.add_constraint(
                scope, scope.context, StoreConstraint(c.base, elem_only(), slice_src)
            )
        if unknown_index or stored_elem:
            solver.add_constraint(scope, scope.context, StoreConstraint(c.base, elem(), c.source))
        if unknown_index:
            solver.add_constraint(
                scope, scope.context, StoreConstraint(c.base, elem_only(), c.source)
            )
        elif negative_int_index:
            state = solver.state
            base_ctx = state.get_variable(scope, scope.context, c.base)
            src_ctx = state.get_variable(scope, scope.context, c.source)

            def propagate_neg_elem_only(base_obj: "AbstractObject") -> None:
                if isinstance(base_obj, (DictObject, DictViewObject)):
                    return
                state._add_var_points_flow(
                    src_ctx, state.raw_field(scope, scope.context, base_obj, elem_only())
                )

            state.on_each_object(
                ("store-neg-elem-only", scope, scope.context, c),
                base_ctx,
                propagate_neg_elem_only,
                immediate=True,
            )
        # Remember the key objects so ``keys()``/``items()``/iteration can
        # enumerate them (``key(name)`` cells are not enumerable).
        solver.add_constraint(scope, scope.context, StoreConstraint(c.base, dict_keys(), c.index))
        return True

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        state = solver.state
        if isinstance(constraint, LoadSubscrConstraint):
            index = state.get_variable(scope, scope.context, constraint.index)
            state.constraints.add(scope, index, constraint)
            index_pts = state.get_points_to(index)
            if len(index_pts) > 0:
                self._apply_load_subscr(solver, scope, index, constraint, index_pts)
            else:
                solver.record_empty_subscript(scope, constraint)
            return True
        elif isinstance(constraint, StoreSubscrConstraint):
            index = state.get_variable(scope, scope.context, constraint.index)
            state.constraints.add(scope, index, constraint)
            index_pts = state.get_points_to(index)
            if len(index_pts) > 0:
                self._apply_store_subscr(solver, scope, index, constraint, index_pts)
            else:
                solver.record_empty_subscript(scope, constraint)
            return True
        return False
