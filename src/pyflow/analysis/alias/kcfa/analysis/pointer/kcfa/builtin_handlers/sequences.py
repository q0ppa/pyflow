"""List, tuple, set constructors, container accessors/mutators, and sequence operators."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Set

from pyflow.ir.canonical import AllocSequence, ContainerKind

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
)
from ..heap_model import SEQUENCE_POSITION_LIMIT, attr, dict_keys, elem, elem_only, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    FrozenSetObject,
    GeneratorObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable, VariableKind

if TYPE_CHECKING:
    from ..config import Config
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject
    from ..solver import PointerSolver
    from ..state import PointerAnalysisState
    from ..variable import FieldAccess

logger = logging.getLogger(__name__)
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES


class _SequenceBuiltinsMixin:
    """List, tuple, set constructors, container accessors/mutators, and sequence operators."""

    def _populate_sequence_from_iterable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        seq_obj: "AbstractObject",
        prefix: str,
    ) -> List["Constraint"]:
        """Populate a synchronous ``list(src)``/``tuple(src)`` while preserving positional keys."""
        target_ctx = self.state.get_variable(scope, context, call.target)
        self._solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(seq_obj, arena=self.state.arena)
        )
        self.state._precise_container_objects.add(seq_obj)
        if not call.args:
            return []

        source_var = call.args[0]
        elem_var = self._make_temp_var(f"{prefix}_elem", call)
        constraints = self._emit_iterable_elem_reads(
            scope, context, call, source_var, elem_var, prefix, note_target=call.target
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        entry = (scope, context, source_var, elem_var)
        entries = self.state._sequence_copy_sources[seq_obj]
        if entry not in entries:
            entries.append(entry)

        self._defer_on_source(
            (f"{prefix}-positional-copy", scope, context, call, seq_obj),
            scope,
            context,
            source_var,
            lambda: self.state.sync_sequence_copy_sources(seq_obj),
        )
        return constraints

    def _handle_list_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle list() constructor call.

        ``list(mapping)`` yields the mapping's **keys**; every other iterable
        contributes its ``elem()`` values.
        """
        constraints = []

        if not call.target:
            return constraints

        solver = self._solver
        if solver is None:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            if len(call.args) > 0:
                constraints.extend(
                    self._copy_iteration_values(scope, context, call, call.args[0], "list_ctor")
                )
            return constraints

        list_obj = ListObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
        return self._populate_sequence_from_iterable(scope, context, call, list_obj, "list_ctor")

    def _emit_iterable_elem_reads(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        elem_var: "Variable",
        prefix: str,
        *,
        note_target: Optional["Variable"] = None,
    ) -> List["Constraint"]:
        """Populate ``elem_var`` from containers, mappings, and custom iterables."""
        solver = self._solver
        if solver is None:
            return [LoadConstraint(base=source_var, field=elem(), target=elem_var)]

        def emit() -> None:
            source_ctx = self.state.get_variable(scope, context, source_var)
            points = self.state.get_points_to(source_ctx)
            if not points:
                return
            self._emit_string_iteration_values(scope, context, points, elem_var, call.stmt)
            for field in (elem(), dict_keys()):
                if field not in self._iteration_fields(points):
                    continue
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=source_var, field=field, target=elem_var),
                )
            needs_dunder_iter = False
            needs_getitem_iter = False
            for obj in points:
                if isinstance(obj, ClassObject):
                    if self._class_has_metaclass_dunder(obj, "__iter__"):
                        needs_dunder_iter = True
                    elif self._class_has_metaclass_dunder(obj, "__getitem__"):
                        needs_getitem_iter = True
                    continue
                if not isinstance(obj, InstanceObject):
                    continue
                if isinstance(getattr(obj, "class_obj", None), ClassObject):
                    self.state.dependencies.subscribe(
                        (
                            "iter-elem-cls",
                            scope,
                            context,
                            call,
                            source_var,
                            elem_var,
                            obj.class_obj,
                        ),
                        (("class-variants", obj.class_obj),),
                        emit,
                        run_initial=False,
                    )
                has_iter, has_getitem, is_container = self._instance_iter_capabilities(obj)
                if has_iter or (not has_getitem and not is_container):
                    needs_dunder_iter = True
                elif has_getitem and not is_container:
                    needs_getitem_iter = True
            if needs_getitem_iter:
                self._install_getitem_elem_call(
                    scope,
                    context,
                    call,
                    source_var,
                    elem_var,
                    context,
                    key_tag=f"{prefix}-getitem",
                )
            if needs_dunder_iter:
                install_key = ("iter-elem-dunder", scope, context, call, source_var, elem_var)
                if install_key not in self._installed_iteration_helpers:
                    self._installed_iteration_helpers.add(install_key)
                    iter_method = self._make_temp_var(f"optional_callee@{prefix}_iter_m", call)
                    iter_obj = self._make_temp_var(f"{prefix}_iter_obj", call)
                    next_method = self._make_temp_var(f"optional_callee@{prefix}_next_m", call)
                    direct_next = self._make_temp_var(f"optional_callee@{prefix}_direct_next", call)
                    for src, attr_name, fn_var, tgt in (
                        (source_var, "__iter__", iter_method, iter_obj),
                        (iter_obj, "__next__", next_method, elem_var),
                        (source_var, "__next__", direct_next, elem_var),
                    ):
                        solver.add_constraint(
                            scope,
                            context,
                            AttrReadConstraint(
                                base=src,
                                attr=attr_name,
                                target=fn_var,
                                call_site=call.call_site,
                            ),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            CallConstraint(
                                callee=fn_var,
                                args=(),
                                kwargs=(),
                                target=tgt,
                                call_site=call.call_site,
                            ),
                        )

                    def emit_iter_result(io=iter_obj) -> None:
                        iter_ctx = self.state.get_variable(scope, context, io)
                        iter_points = self.state.get_points_to(iter_ctx)
                        if not iter_points:
                            return
                        self._emit_string_iteration_values(
                            scope, context, iter_points, elem_var, call.stmt
                        )
                        for field in (elem(), dict_keys()):
                            if field not in self._iteration_fields(iter_points):
                                continue
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=io, field=field, target=elem_var),
                            )

                    self._defer_on_source(
                        (f"{prefix}-iter-result", scope, context, call, iter_obj, elem_var),
                        scope,
                        context,
                        iter_obj,
                        emit_iter_result,
                    )

        self._defer_on_source(
            (f"{prefix}-iter-elem", scope, context, call, source_var, elem_var),
            scope,
            context,
            source_var,
            emit,
        )
        return []

    def _copy_iteration_values(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        prefix: str,
    ) -> List["Constraint"]:
        """Copy a source iterable's iteration values onto ``call.target``."""
        elem_var = self._make_temp_var(f"{prefix}_elem", call)
        constraints = self._emit_iterable_elem_reads(
            scope, context, call, source_var, elem_var, prefix, note_target=call.target
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        return constraints

    def _handle_tuple_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle tuple() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        if self._solver is None:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            if len(call.args) > 0:
                constraints.extend(
                    self._copy_iteration_values(scope, context, call, call.args[0], "tuple_ctor")
                )

            return constraints

        tuple_obj = TupleObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE))
        return self._populate_sequence_from_iterable(scope, context, call, tuple_obj, "tuple_ctor")

    def _handle_frozenset_constructor(self, scope, context, call):
        if not call.target or self._solver is None:
            return self._handle_set_constructor(scope, context, call)
        target = self.state.get_variable(scope, context, call.target)
        result = FrozenSetObject(context, AllocSite(call.stmt, AllocKind.SET))
        self._solver.handle_new_points_to(
            target, scope, PointsToSet.singleton(result, arena=self.state.arena)
        )
        if not call.args:
            return []
        source = self.state.get_variable(scope, context, call.args[0])
        self.state.on_each_object(
            ("frozenset-identity", scope, context, call),
            source,
            lambda obj: self._solver.handle_new_points_to(
                target, scope, PointsToSet.singleton(obj, arena=self.state.arena)
            ),
            obj_types=FrozenSetObject,
        )
        return self._copy_iteration_values(scope, context, call, call.args[0], "frozenset_ctor")

    def _handle_set_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle set() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.SET)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        if len(call.args) > 0:
            constraints.extend(
                self._copy_iteration_values(scope, context, call, call.args[0], "set_ctor")
            )

        return constraints

    def _mark_receiver_list_length_mutated(
        self,
        scope: "Scope",
        context: "AbstractContext",
        receiver_var: "Variable",
        call: "CallConstraint",
    ) -> None:
        """Mark all current and future ``ListObject`` receivers as length-mutated."""
        if self.state is None:
            return
        base_ctx_var = self.state.get_variable(scope, context, receiver_var)

        def propagate() -> None:
            for obj in self.state.get_points_to(base_ctx_var):
                if isinstance(obj, ListObject):
                    self.state.mark_list_length_mutated(obj)

        self.state.dependencies.subscribe(
            ("list-len-mutate", scope, context, call, receiver_var),
            (base_ctx_var,),
            propagate,
            run_initial=True,
        )

    @staticmethod
    def _literal_seq_length(obj: "AbstractObject") -> Optional[int]:
        """Return statically known literal sequence length, or ``None``."""
        if isinstance(obj, ConstantObject) and isinstance(obj.value, tuple):
            return len(obj.value)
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

    def _store_list_tail_elem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        base_var: "Variable",
        elem_var: "Variable",
        tag: str,
    ) -> None:
        """Route ``list.append``/``extend`` items without poisoning literal prefix keys.

        For a precise literal ``ListObject`` with ``0 < lit_len < SEQUENCE_POSITION_LIMIT``,
        appended items flow to ``elem()`` and to a shared per-list tail node wired to
        ``key(lit_len .. SEQUENCE_POSITION_LIMIT - 1)``.  Any shrinking/shifting mutation
        (``pop``, ``insert``, ``remove``, ``clear``, ``sort``, ``reverse``, ``__delitem__``,
        ``__imul__``) calls ``_demote_positional_list`` which wires ``elem() -> elem_only()``,
        preserving soundness and FIFO/LIFO order-invariance.
        """
        base_ctx = self.state.get_variable(scope, context, base_var)
        elem_ctx = self.state.get_variable(scope, context, elem_var)

        def on_list_obj(base_obj: "AbstractObject") -> None:
            self.state._add_var_points_flow(
                elem_ctx, self.state.get_field(scope, context, base_obj, elem())
            )
            if (
                isinstance(base_obj, ListObject)
                and base_obj in self.state._precise_container_objects
            ):
                lit_len = self._literal_seq_length(base_obj)
                if lit_len is not None and 0 < lit_len < SEQUENCE_POSITION_LIMIT:
                    owner_scope = self.state.obj_scope.get(base_obj, scope)
                    tail_var = Variable(
                        f"$list_append_tail@{stable_token(base_obj)}",
                        VariableKind.TEMPORARY,
                    )
                    tail_ctx = self.state.get_variable(owner_scope, owner_scope.context, tail_var)
                    if base_obj not in self._list_append_tail_wired:
                        self._list_append_tail_wired.add(base_obj)
                        for idx in range(lit_len, SEQUENCE_POSITION_LIMIT):
                            self.state._add_var_points_flow(
                                tail_ctx,
                                self.state.raw_field(
                                    owner_scope, owner_scope.context, base_obj, key(idx)
                                ),
                            )
                    self.state._add_var_points_flow(elem_ctx, tail_ctx)
                    return
            self.state._add_var_points_flow(
                elem_ctx, self.state.get_field(scope, context, base_obj, elem_only())
            )

        self.state.on_each_object(
            (tag, scope, context, call, base_var, elem_var),
            base_ctx,
            on_list_obj,
            immediate=True,
        )

    def _handle_list_append(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.append(x).

        Stores x to list.elem() and either the unshifted literal tail cells or
        elem_only(), preserving prefix precision across non-shrinking appends.
        """
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            item_var = call.args[0]
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, item_var, "__index__")

            if self._solver is None:
                constraints.append(
                    StoreConstraint(base=method_obj.receiver_var, field=elem(), source=item_var)
                )
                constraints.append(
                    StoreConstraint(
                        base=method_obj.receiver_var, field=elem_only(), source=item_var
                    )
                )
            else:
                self._store_list_tail_elem(
                    scope, context, call, method_obj.receiver_var, item_var, "list-append-target"
                )

        return constraints

    def _handle_list_extend(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.extend(iterable).

        Loads from iterable.elem() and stores to list.elem() and tail cells or
        elem_only().
        """
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            iterable_var = call.args[0]
            elem_var = self._make_temp_var("list_extend_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, iterable_var, elem_var, "list_extend"
                )
            )
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
            if self._solver is None:
                constraints.append(
                    StoreConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        source=elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=method_obj.receiver_var,
                        field=elem_only(),
                        source=elem_var,
                    )
                )
            else:
                self._store_list_tail_elem(
                    scope, context, call, method_obj.receiver_var, elem_var, "list-extend-target"
                )

        return constraints

    def _handle_list_insert(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.insert(index, x).

        Stores x to list.elem().
        """
        constraints = []

        if len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if len(call.args) > 1 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            item_var = call.args[1]  # Second arg is the item
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, item_var, "__index__")
            # Add constraint to store item to receiver.elem()
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    source=item_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem_only(),
                    source=item_var,
                )
            )
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )

        return constraints

    def _handle_list_pop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.pop([index]).

        Loads from list.elem() to return value.
        """
        constraints = []

        if method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if len(call.args) > 0:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
                constraints.extend(
                    self._demote_positional_list(scope, context, call, method_obj.receiver_var)
                )
        if call.target and method_obj.receiver_var:
            if len(call.args) > 0:
                index_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=index_var,
                        site=call.stmt,
                    )
                )
            else:
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=call.target,
                    )
                )

        return constraints

    def _handle_container_getitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__getitem__(key).

        For lists/tuples: loads from elem()
        For dicts: loads from key(k) if constant, else elem()
        """
        constraints = []

        if call.target and len(call.args) > 0 and method_obj.receiver_var:
            index_var = call.args[0]
            # Add LoadSubscrConstraint which will be resolved based on index type
            # This will be handled in solver's _apply_load_subscr
            constraints.append(
                LoadSubscrConstraint(
                    target=call.target,
                    base=method_obj.receiver_var,
                    index=index_var,
                    site=call.stmt,
                )
            )

        return constraints

    def _handle_container_setitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__setitem__(key, value).

        Stores value to appropriate field based on key type.
        """
        constraints = []

        if len(call.args) > 1 and method_obj.receiver_var:
            key_var = call.args[0]
            value_var = call.args[1]
            container = self._infer_container_type(method_obj.receiver)
            if container in {"list", "bytearray", "memoryview"}:
                self._install_user_special_method_call(scope, context, call, key_var, "__index__")
            if (
                container in {"bytearray", "memoryview"}
                or self._binary_type(method_obj.receiver) == "bytearray"
            ):
                self._install_user_special_method_call(scope, context, call, value_var, "__index__")
                item = self._make_temp_var("byte_store_item", call)
                constraints.append(LoadConstraint(base=value_var, field=elem(), target=item))
                self._install_user_special_method_call(scope, context, call, item, "__index__")
            # Add StoreSubscrConstraint
            constraints.append(
                StoreSubscrConstraint(
                    base=method_obj.receiver_var,
                    index=key_var,
                    source=value_var,
                    site=call.stmt,
                )
            )

        return constraints

    def _demote_positional_list(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        list_var: "Variable",
    ) -> List["Constraint"]:
        """Mirror ``elem()`` into ``elem_only()`` per-list after index-shifting mutations.

        Wiring per-object edges (``obj.elem() -> obj.elem_only()``) preserves
        ``elem_only ⊆ elem`` without cross-contaminating unrelated objects
        sharing a polymorphic ``list_var``.
        """
        if self._solver is None:
            elem_var = self._make_temp_var("list_demoted_elem", call)
            return [
                LoadConstraint(base=list_var, field=elem(), target=elem_var),
                StoreConstraint(base=list_var, field=elem_only(), source=elem_var),
            ]
        list_ctx = self.state.get_variable(scope, context, list_var)
        wired: Set[object] = set()

        def sync_demote() -> None:
            for obj in self.state.get_points_to(list_ctx):
                if not isinstance(obj, ListObject) or obj in wired:
                    continue
                wired.add(obj)
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, obj, elem()),
                    self.state.raw_field(scope, context, obj, elem_only()),
                )

        self.state.dependencies.subscribe(
            ("list-demote-positional", scope, context, call, list_var),
            (list_ctx,),
            sync_demote,
            run_initial=True,
        )
        return []

    def _handle_container_delitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``del container[key]``: shift positional list reads or hash dict keys."""
        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict" and call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if container_type == "list" and method_obj.receiver_var is not None:
            if call.args:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            return self._demote_positional_list(scope, context, call, method_obj.receiver_var)
        return []

    def _handle_container_iter(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__iter__().

        Creates iterator object that yields container elements.
        """
        constraints = []

        if call.target and method_obj.receiver_var:
            if isinstance(method_obj.receiver, GeneratorObject) or (
                isinstance(method_obj.receiver, BuiltinInstanceObject)
                and method_obj.receiver.builtin_type in {"iterator", "file"}
            ):
                return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
            # Create iterator object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.ITERATOR)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            # Link iterator to container elements
            # The iterator's elem() field should point to container's elem()
            container_type = self._infer_container_type(method_obj.receiver)
            if container_type == "dict":
                key_var = self._make_temp_var("dict_iter_key", call)
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=dict_keys(),
                        target=key_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=call.target,
                        field=elem(),
                        source=key_var,
                    )
                )
            else:
                elem_var = self._make_temp_var("iter_elem", call)
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=call.target,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_container_inplace_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``list.__iadd__``, ``list.__imul__`` and ``X.__ior__``.

        In-place container operators mutate the receiver and return it.  The
        additional ``elem_only`` stores preserve soundness for later
        constant-index reads, which no longer fall back to ``elem()`` for
        literal containers.
        """
        container_type = self._infer_container_type(method_obj.receiver)
        if not method_obj.receiver_var:
            return []
        constraints: List["Constraint"] = []
        if container_type == "list" and call.args:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if method_obj.method_name == "__imul__":
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
                constraints.extend(
                    self._demote_positional_list(scope, context, call, method_obj.receiver_var)
                )
            else:
                for idx, argument in enumerate(call.args):
                    elem_var = self._make_temp_var(f"inplace_list_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, elem_var, f"list_iadd_{idx}"
                        )
                    )
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=elem_only(),
                            source=elem_var,
                        )
                    )
        elif container_type == "dict" and call.args:
            if method_obj.method_name == "__ior__":
                constraints.extend(self._handle_dict_update(scope, context, call, method_obj))
            else:
                for argument in call.args:
                    elem_var = self._make_temp_var("inplace_dict_elem", call)
                    keys_var = self._make_temp_var("inplace_dict_keys", call)
                    constraints.append(LoadConstraint(base=argument, field=elem(), target=elem_var))
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=elem_only(),
                            source=elem_var,
                        )
                    )
                    constraints.append(
                        LoadConstraint(base=argument, field=dict_keys(), target=keys_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=dict_keys(),
                            source=keys_var,
                        )
                    )
        elif container_type == "set" and call.args:
            store_into_recv = method_obj.method_name not in {
                "difference_update",
                "__isub__",
            }
            for idx, (argument, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    outer_var = self._make_temp_var(f"inplace_set_star_{idx}", call)
                    elem_var = self._make_temp_var(f"inplace_set_star_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, outer_var, f"iset_star_{idx}"
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, outer_var, elem_var, f"iset_elem_{idx}"
                        )
                    )
                else:
                    elem_var = self._make_temp_var(f"inplace_set_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, elem_var, f"iset_arg_{idx}"
                        )
                    )
                if store_into_recv:
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
        if call.target:
            constraints.append(CopyConstraint(source=method_obj.receiver_var, target=call.target))
        return constraints

    def _is_non_int_mul_operand(self, obj: "AbstractObject") -> bool:
        """Whether ``int.__mul__``/``__rmul__`` should return ``NotImplemented`` for ``obj``."""
        if self._is_string_like(obj) or self._binary_type(obj) is not None:
            return True
        if self._infer_container_type(obj) in {"list", "tuple", "dict", "set", "dict_values"}:
            return True
        if isinstance(obj, ConstantObject) and isinstance(obj.value, (float, complex)):
            return True
        if getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.FLOAT:
            return True
        if isinstance(obj, BuiltinInstanceObject) and obj.builtin_type in {"float", "complex"}:
            return True
        if isinstance(obj, InstanceObject) and self.state is not None:
            return self.state.builtin_base_name(obj.class_obj) not in {"int", "bool"}
        return False

    def _handle_container_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``seq + seq``, ``seq * n``, and ``dict | dict``.

        The result is a fresh container of the receiver's kind whose generic
        element field receives the element flow of every container operand.
        Without this, ``l = l + [x]`` and ``d = d | other`` produced empty
        points-to sets while still reporting the analysis as complete.
        """
        container_type = self._infer_container_type(method_obj.receiver)
        if method_obj.method_name in {"__or__", "__ror__"} and (
            isinstance(
                method_obj.receiver,
                (ClassObject, BuiltinClassObject, BuiltinFunctionObject),
            )
            or (
                isinstance(method_obj.receiver, BuiltinInstanceObject)
                and method_obj.receiver.builtin_type == "UnionType"
            )
        ):
            return self._handle_type_union_binop(scope, context, call, method_obj)
        kind = {
            "list": AllocKind.LIST,
            "tuple": AllocKind.TUPLE,
            "set": AllocKind.SET,
            "dict": AllocKind.DICT,
        }.get(container_type)
        if kind is None:
            # Numeric arithmetic produces a fresh scalar of the same kind.
            # Without this, ``n - 1`` (and every derived index/value) was an
            # empty points-to set while the result claimed to be complete.
            numeric_kind = getattr(getattr(method_obj.receiver, "alloc_site", None), "kind", None)
            if isinstance(method_obj.receiver, ConstantObject):
                value = method_obj.receiver.value
                if isinstance(value, bool):
                    numeric_kind = AllocKind.BOOLEAN
                elif isinstance(value, int):
                    numeric_kind = AllocKind.INTEGER
                elif isinstance(value, float):
                    numeric_kind = AllocKind.FLOAT
            if numeric_kind in (AllocKind.INTEGER, AllocKind.BOOLEAN):
                if method_obj.method_name in {"__truediv__", "__rtruediv__"}:
                    if call.target:
                        return [
                            AllocConstraint(
                                target=call.target,
                                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.FLOAT),
                            )
                        ]
                    return []
                if (
                    method_obj.method_name in {"__mul__", "__rmul__"}
                    and call.args
                    and self._solver is not None
                ):
                    if not call.target:
                        return []
                    rhs_ctx = self.state.get_variable(scope, context, call.args[0])
                    emitted_int = False

                    def on_int_mul_rhs(rhs_obj: "AbstractObject") -> None:
                        nonlocal emitted_int
                        if emitted_int or self._is_non_int_mul_operand(rhs_obj):
                            return
                        emitted_int = True
                        self._solver.add_constraint(
                            scope,
                            context,
                            AllocConstraint(
                                target=call.target,
                                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
                            ),
                        )

                    self.state.on_each_object(
                        ("int-mul-rhs", scope, context, call, method_obj),
                        rhs_ctx,
                        on_int_mul_rhs,
                        immediate=True,
                    )
                    return []
                if call.target:
                    return [
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
                        )
                    ]
                return []
            if numeric_kind is AllocKind.FLOAT:
                if call.target:
                    return [
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.FLOAT),
                        )
                    ]
                return []
            if self._is_string_like(method_obj.receiver):
                if method_obj.method_name in {"__mul__", "__rmul__"} and call.args:
                    self._install_user_special_method_call(
                        scope, context, call, call.args[0], "__index__"
                    )
                if method_obj.method_name == "__mod__" and call.args:
                    arg_var = call.args[0]
                    template = getattr(method_obj.receiver, "value", None)
                    forward = not self._binary_type(method_obj.receiver) and (
                        not isinstance(template, str)
                        or (template.startswith("%") and template.endswith(("s", "r", "a")))
                    )
                    self._emit_user_format_hooks(
                        scope, context, call, arg_var, include_format=False, forward_result=forward
                    )
                    elem_var = self._make_temp_var("str_mod_elem", call)
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=False, forward_result=forward
                    )
                    self._install_str_percent_mapping_reads(
                        scope, context, call, method_obj, arg_var, elem_var
                    )
                    constraints = [LoadConstraint(base=arg_var, field=elem(), target=elem_var)]
                else:
                    constraints = []
                if self._binary_type(method_obj.receiver):
                    return constraints + self._handle_binary_result(
                        scope, context, call, method_obj
                    )
                if call.target:
                    constraints.append(
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                        )
                    )
                return constraints
        if kind is None or not call.target or not method_obj.receiver_var:
            if method_obj.method_name in {"__mul__", "__rmul__"} and self._is_string_like(
                method_obj.receiver
            ):
                for arg in call.args:
                    self._install_user_special_method_call(scope, context, call, arg, "__index__")
            return []

        if method_obj.method_name in {"__mul__", "__rmul__"} and container_type in {
            "list",
            "tuple",
        }:
            for arg in call.args:
                self._install_user_special_method_call(scope, context, call, arg, "__index__")

        if isinstance(method_obj.receiver, ByteArrayObject):
            constraints = self._handle_binary_result(scope, context, call, method_obj)
        elif (
            container_type == "dict"
            and method_obj.method_name in {"copy", "__or__", "__ror__"}
            and self._solver is not None
        ):
            dict_obj = DictObject(
                context,
                AllocSite(stmt=call.stmt, kind=AllocKind.DICT, positions_complete=True),
            )
            self.state._precise_container_objects.add(dict_obj)
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(dict_obj, arena=self.state.arena)
            )
            dict_sources = [(method_obj.receiver_var, "recv")]
            dict_sources.extend(
                (argument, f"arg{index}") for index, argument in enumerate(call.args)
            )
            for source, label in dict_sources:
                self._sync_dict_source_into_target(
                    scope,
                    context,
                    call,
                    source,
                    call.target,
                    tag=f"dict-binop-{method_obj.method_name}-{label}",
                    copy_dict_subclass=True,
                )
            return []
        elif (
            container_type in {"list", "tuple"}
            and method_obj.method_name == "copy"
            and self._solver is not None
        ):
            seq_cls = ListObject if container_type == "list" else TupleObject
            seq_obj = seq_cls(context, AllocSite(stmt=call.stmt, kind=kind))
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(seq_obj, arena=self.state.arena)
            )
            self.state._precise_container_objects.add(seq_obj)
            elem_var = self._make_temp_var(f"seq_copy_{method_obj.method_name}_elem", call)
            entry = (scope, context, method_obj.receiver_var, elem_var)
            entries = self.state._sequence_copy_sources[seq_obj]
            if entry not in entries:
                entries.append(entry)
            self._defer_on_source(
                ("seq-copy-binop", scope, context, call, seq_obj),
                scope,
                context,
                method_obj.receiver_var,
                lambda: self.state.sync_sequence_copy_sources(seq_obj),
            )
            return [
                LoadConstraint(base=method_obj.receiver_var, field=elem(), target=elem_var),
                StoreConstraint(base=call.target, field=elem(), source=elem_var),
            ]
        elif (
            container_type in {"list", "tuple"}
            and method_obj.method_name == "__add__"
            and len(call.args) == 1
            and self._solver is not None
        ):
            return self._handle_precise_sequence_add(
                scope, context, call, method_obj.receiver_var, call.args[0], kind
            )
        elif (
            isinstance(method_obj.receiver, FrozenSetObject)
            or (
                isinstance(method_obj.receiver, ConstantObject)
                and isinstance(method_obj.receiver.value, frozenset)
            )
        ) and self._solver is not None:
            result = (
                method_obj.receiver
                if method_obj.method_name == "copy"
                else FrozenSetObject(context, AllocSite(call.stmt, AllocKind.SET))
            )
            self._solver.handle_new_points_to(
                self.state.get_variable(scope, context, call.target),
                scope,
                PointsToSet.singleton(result, arena=self.state.arena),
            )
            constraints = []
        else:
            constraints = [
                AllocConstraint(target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=kind))
            ]
        sources = [(method_obj.receiver_var, "recv")]
        is_set_filter_op = method_obj.method_name in {
            "difference",
            "__sub__",
        }
        if not is_set_filter_op:
            sources.extend((argument, f"arg{index}") for index, argument in enumerate(call.args))
        elif container_type in {"set", "frozenset"}:
            for index, argument in enumerate(call.args):
                rhs_elem = self._make_temp_var(f"set_filter_rhs_{index}", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, argument, rhs_elem, f"cbinop_filter_{index}"
                    )
                )
        for source, label in sources:
            elem_var = self._make_temp_var(f"container_binop_elem_{label}", call)
            if (
                label != "recv"
                and container_type in {"set", "frozenset"}
                and method_obj.method_name
                in {"union", "symmetric_difference", "intersection", "__and__", "__or__", "__xor__"}
            ):
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, source, elem_var, f"cbinop_{label}"
                    )
                )
            else:
                constraints.append(LoadConstraint(base=source, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
            if container_type == "dict":
                keys_var = self._make_temp_var(f"container_binop_keys_{label}", call)
                constraints.append(LoadConstraint(base=source, field=dict_keys(), target=keys_var))
                constraints.append(
                    StoreConstraint(base=call.target, field=dict_keys(), source=keys_var)
                )
        return constraints

    def _handle_precise_sequence_add(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        left_var: "Variable",
        right_var: "Variable",
        kind: AllocKind,
    ) -> List["Constraint"]:
        """Concatenate two lists or tuples while preserving positional keys when sound."""
        seq_cls = ListObject if kind is AllocKind.LIST else TupleObject
        target_ctx = self.state.get_variable(scope, context, call.target)
        left_elem = self._make_temp_var("seq_add_left_elem", call)
        right_elem = self._make_temp_var("seq_add_right_elem", call)
        left_ctx = self.state.get_variable(scope, context, left_var)
        right_ctx = self.state.get_variable(scope, context, right_var)
        left_elem_ctx = self.state.get_variable(scope, context, left_elem)
        right_elem_ctx = self.state.get_variable(scope, context, right_elem)
        sized_results: dict[int, "AbstractObject"] = {}
        fallback_obj: Optional["AbstractObject"] = None
        demoted_fallback = False

        def register_res(res_obj: "AbstractObject") -> None:
            self.state._precise_container_objects.add(res_obj)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(res_obj, arena=self.state.arena)
            )

        def get_sized_res(total_len: int) -> "AbstractObject":
            res_obj = sized_results.get(total_len)
            if res_obj is None:
                res_obj = seq_cls(
                    context,
                    AllocSite(
                        stmt=call.stmt,
                        kind=kind,
                        value=total_len,
                        literal_length=total_len,
                        positions_complete=True,
                    ),
                )
                sized_results[total_len] = res_obj
                register_res(res_obj)
            return res_obj

        def get_fallback_res() -> "AbstractObject":
            nonlocal fallback_obj
            if fallback_obj is None:
                fallback_obj = seq_cls(context, AllocSite(stmt=call.stmt, kind=kind))
                register_res(fallback_obj)
            return fallback_obj

        def demote_obj(
            res_obj: "AbstractObject", src_obj: Optional["AbstractObject"] = None
        ) -> None:
            nonlocal demoted_fallback
            res_elem_only = self.state.raw_field(scope, context, res_obj, elem_only())
            if src_obj is not None:
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, src_obj, elem()),
                    res_elem_only,
                )
            if isinstance(res_obj, ListObject):
                self.state.mark_list_length_mutated(res_obj)
            if res_obj is fallback_obj and not demoted_fallback:
                demoted_fallback = True
                self.state._add_var_points_flow(left_elem_ctx, res_elem_only)
                self.state._add_var_points_flow(right_elem_ctx, res_elem_only)

        def wire_pair(
            res_obj: "AbstractObject",
            left_obj: "AbstractObject",
            right_obj: "AbstractObject",
            left_len: int,
            right_len: Optional[int],
            right_mutated: bool,
        ) -> None:
            res_elem_only = self.state.raw_field(scope, context, res_obj, elem_only())
            if isinstance(left_obj, ListObject):

                def on_left_mut(
                    ro_res: "AbstractObject" = res_obj,
                    lo: "AbstractObject" = left_obj,
                    ro: "AbstractObject" = right_obj,
                ) -> None:
                    demote_obj(ro_res, lo)
                    self.state._add_var_points_flow(
                        self.state.raw_field(scope, context, ro, elem()),
                        self.state.raw_field(scope, context, ro_res, elem_only()),
                    )

                self.state.dependencies.subscribe_once_nonempty(
                    ("seq-add-left-len", scope, context, call, res_obj, left_obj, right_obj),
                    (("list-length-mutated", left_obj),),
                    on_left_mut,
                )
            self.state._add_var_points_flow(
                self.state.raw_field(scope, context, left_obj, elem_only()),
                res_elem_only,
            )
            for idx in range(min(left_len, SEQUENCE_POSITION_LIMIT)):
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, left_obj, key(idx)),
                    self.state.raw_field(scope, context, res_obj, key(idx)),
                )
            if (
                not isinstance(right_obj, (ListObject, TupleObject))
                or right_obj not in self.state._precise_container_objects
            ):
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, right_obj, elem()),
                    res_elem_only,
                )
                return
            if right_mutated:
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, right_obj, elem()),
                    res_elem_only,
                )
                if isinstance(res_obj, ListObject):
                    self.state.mark_list_length_mutated(res_obj)
            else:
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, right_obj, elem_only()),
                    res_elem_only,
                )
            max_rhs = max(0, SEQUENCE_POSITION_LIMIT - left_len)
            if right_len is not None:
                if isinstance(right_obj, ListObject):
                    self.state.dependencies.subscribe_once_nonempty(
                        ("seq-add-right-len", scope, context, call, res_obj, right_obj),
                        (("list-length-mutated", right_obj),),
                        lambda ro_res=res_obj, ro=right_obj: demote_obj(ro_res, ro),
                    )
                rhs_count = min(right_len, max_rhs)
            else:
                rhs_count = max_rhs
            for j in range(rhs_count):
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, right_obj, key(j)),
                    self.state.raw_field(scope, context, res_obj, key(left_len + j)),
                )

        def on_pair(left_obj: "AbstractObject", right_obj: "AbstractObject") -> None:
            left_precise = (
                isinstance(left_obj, (ListObject, TupleObject))
                and left_obj in self.state._precise_container_objects
            )
            left_len = self._literal_seq_length(left_obj) if left_precise else None
            left_mutated = isinstance(left_obj, ListObject) and self.state.is_list_length_mutated(
                left_obj
            )
            if not left_precise or left_len is None or left_mutated:
                demote_obj(get_fallback_res(), left_obj)
                return

            right_precise = (
                isinstance(right_obj, (ListObject, TupleObject))
                and right_obj in self.state._precise_container_objects
            )
            right_len = self._literal_seq_length(right_obj) if right_precise else None
            right_mutated = isinstance(right_obj, ListObject) and self.state.is_list_length_mutated(
                right_obj
            )
            if right_mutated:
                right_len = None

            left_complete = getattr(left_obj.alloc_site, "positions_complete", None) is not False
            right_complete = (
                right_precise
                and getattr(right_obj.alloc_site, "positions_complete", None) is not False
            )
            if (
                right_len is not None
                and left_complete
                and right_complete
                and left_len + right_len <= SEQUENCE_POSITION_LIMIT
            ):
                res_obj = get_sized_res(left_len + right_len)
            else:
                res_obj = get_fallback_res()
            wire_pair(res_obj, left_obj, right_obj, left_len, right_len, right_mutated)

        self.state.on_each_pair(
            ("seq-add-pair", scope, context, call),
            left_ctx,
            right_ctx,
            on_pair,
            immediate=True,
        )
        return [
            LoadConstraint(base=left_var, field=elem(), target=left_elem),
            StoreConstraint(base=call.target, field=elem(), source=left_elem),
            LoadConstraint(base=right_var, field=elem(), target=right_elem),
            StoreConstraint(base=call.target, field=elem(), source=right_elem),
        ]

    def _handle_type_union_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model PEP 604 ``A | B`` type unions (``types.UnionType``)."""
        if not call.target or self._solver is None:
            return []
        solver = self._solver
        state = self.state
        union_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="UnionType",
        )
        target_ctx = state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(union_obj, arena=state.arena)
        )
        args_tuple = TupleObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
        )
        args_attr_ctx = state.raw_field(scope, context, union_obj, attr("__args__"))
        solver.handle_new_points_to(
            args_attr_ctx, scope, PointsToSet.singleton(args_tuple, arena=state.arena)
        )
        union_elem_ctx = state.raw_field(scope, context, union_obj, elem())
        tuple_elem_ctx = state.raw_field(scope, context, args_tuple, elem())
        state._add_var_points_flow(union_elem_ctx, tuple_elem_ctx)

        def publish_member(member_obj: "AbstractObject") -> None:
            if (
                isinstance(member_obj, BuiltinInstanceObject)
                and member_obj.builtin_type == "UnionType"
            ):
                nested_elem = state.raw_field(scope, context, member_obj, elem())
                state._add_var_points_flow(nested_elem, union_elem_ctx)
            else:
                solver.handle_new_points_to(
                    union_elem_ctx,
                    scope,
                    PointsToSet.singleton(member_obj, arena=state.arena),
                )

        publish_member(method_obj.receiver)
        if call.args:
            rhs_var = call.args[0]
            rhs_ctx = state.get_variable(scope, context, rhs_var)
            seen_rhs: Set["AbstractObject"] = set()

            def sync_rhs() -> None:
                for obj in state.get_points_to(rhs_ctx):
                    if obj not in seen_rhs:
                        seen_rhs.add(obj)
                        publish_member(obj)

            state.dependencies.subscribe(
                ("type-union-rhs", scope, context, call, union_obj),
                (rhs_ctx,),
                sync_rhs,
                run_initial=True,
            )
        return []

    def _handle_container_pop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.pop(...) for list/dict/set."""
        constraints = []
        if not method_obj.receiver_var:
            return constraints

        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict" and len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if container_type == "list":
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if len(call.args) > 0:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )
        if not call.target:
            return constraints
        if container_type == "dict":
            if len(call.args) > 0:
                key_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=key_var,
                        site=call.stmt,
                    )
                )
                if len(call.args) > 1:
                    default_var = call.args[1]
                    constraints.append(
                        CopyConstraint(
                            source=default_var,
                            target=call.target,
                        )
                    )
        elif container_type in {"list", "tuple", "set"}:
            if len(call.args) > 0 and container_type == "list":
                index_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=index_var,
                        site=call.stmt,
                    )
                )
            else:
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=call.target,
                    )
                )
        return constraints

    def _handle_container_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle update() for dict/set by receiver type."""
        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict":
            return self._handle_dict_update(scope, context, call, method_obj)
        if container_type == "set":
            return self._handle_set_update(scope, context, call, method_obj)
        return []

    def _handle_set_add(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle set.add(x).

        Stores x to set.elem().
        """
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            item_var = call.args[0]
            # Store item to receiver.elem()
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    source=item_var,
                )
            )

        return constraints

    def _handle_set_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.update(*iterables)``."""
        constraints: List["Constraint"] = []

        if method_obj.receiver_var:
            for idx, (iterable_var, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    outer_var = self._make_temp_var(f"set_update_star_{idx}", call)
                    elem_var = self._make_temp_var(f"set_update_star_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, iterable_var, outer_var, f"set_upd_star_{idx}"
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, outer_var, elem_var, f"set_upd_elem_{idx}"
                        )
                    )
                else:
                    elem_var = self._make_temp_var(f"set_update_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, iterable_var, elem_var, f"set_upd_{idx}"
                        )
                    )
                constraints.append(
                    StoreConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_set_discard(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.discard(x)`` including key ``__hash__`` and element ``__eq__`` hooks."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        return self._emit_container_eq_hooks(scope, context, call, method_obj)

    def _handle_container_contains(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``x in container`` including ``__hash__`` and ``__eq__`` hooks."""
        constraints = self._handle_bool_method(scope, context, call, method_obj)
        if not call.args or method_obj.receiver_var is None:
            return constraints
        ctype = self._infer_container_type(method_obj.receiver)
        if self._binary_type(method_obj.receiver):
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if ctype in {"dict", "set", "frozenset"}:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
            member_field = dict_keys() if ctype == "dict" else elem()
            member_var = self._make_temp_var("contains_member", call)
            self._install_user_special_method_call(
                scope, context, call, member_var, "__eq__", call_args=(call.args[0],)
            )
            self._install_user_special_method_call(
                scope, context, call, call.args[0], "__eq__", call_args=(member_var,)
            )
            constraints.append(
                LoadConstraint(base=method_obj.receiver_var, field=member_field, target=member_var)
            )
        elif ctype in {"list", "tuple", "dict_values"}:
            constraints.extend(self._emit_container_eq_hooks(scope, context, call, method_obj))
        return constraints

    def _emit_container_eq_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Invoke ``__eq__`` between container elements and the searched value."""
        if method_obj.receiver_var is None or not call.args:
            return []
        if self._infer_container_type(method_obj.receiver) not in {
            "list",
            "tuple",
            "set",
            "frozenset",
            "dict_values",
        }:
            return []
        elem_var = self._make_temp_var(f"seq_eq_elem_{method_obj.method_name}", call)
        self._install_user_special_method_call(
            scope, context, call, elem_var, "__eq__", call_args=(call.args[0],)
        )
        self._install_user_special_method_call(
            scope, context, call, call.args[0], "__eq__", call_args=(elem_var,)
        )
        return [LoadConstraint(base=method_obj.receiver_var, field=elem(), target=elem_var)]

    def _handle_set_predicate(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.issubset`` / ``issuperset`` / ``isdisjoint(iterable)``."""
        constraints: List["Constraint"] = []
        if call.args:
            elem_var = self._make_temp_var(f"set_pred_elem_{method_obj.method_name}", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, f"set_{method_obj.method_name}"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__hash__")
        constraints.extend(self._handle_bool_method(scope, context, call, method_obj))
        return constraints

    def _handle_sequence_search(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``seq.index(x[, start[, stop]])`` and ``seq.count(x)``."""
        # Bytes accept an integer-like needle as well as integer bounds.
        start = 0 if self._binary_type(method_obj.receiver) else 1
        for arg in call.args[start:]:
            self._install_user_special_method_call(scope, context, call, arg, "__index__")
        constraints = []
        if method_obj.method_name in {"index", "count"} and start:
            constraints.extend(self._emit_container_eq_hooks(scope, context, call, method_obj))
        constraints.extend(self._handle_len_method(scope, context, call, method_obj))
        return constraints

    def _handle_set_remove(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.remove(x)`` and ``list.remove(x)``."""
        if call.args and self._binary_type(method_obj.receiver) == "bytearray":
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if call.args and self._infer_container_type(method_obj.receiver) == "set":
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        constraints = self._emit_container_eq_hooks(scope, context, call, method_obj)
        if (
            self._infer_container_type(method_obj.receiver) == "list"
            and method_obj.receiver_var is not None
        ):
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )
        return constraints

    def _handle_list_sort(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.sort(*, key=None, reverse=False)."""
        constraints: List["Constraint"] = []
        if method_obj.receiver_var is not None:
            elem_var = self._make_temp_var("sort_elem", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=elem_var,
                )
            )
            self._emit_key_callback_calls(scope, context, call, (elem_var,))
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )
        return constraints
