"""Dict constructors, mapping mutators/views, pair unpacking, and fromkeys/popitem."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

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
from ..heap_model import attr, dict_keys, dynamic_attr, elem, elem_only, is_dunder_name, key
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
    DictViewObject,
    InstanceObject,
    ListObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable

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
_MAPPING_CONST_KEY_TYPES = (
    str,
    bytes,
    int,
    float,
    bool,
    complex,
    type(None),
    type(Ellipsis),
)


class _MappingBuiltinsMixin:
    """Dict constructors, mapping mutators/views, pair unpacking, and fromkeys/popitem."""

    def _handle_dict_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle dict() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        if self._solver is not None:
            dict_obj = DictObject(
                context,
                AllocSite(stmt=call.stmt, kind=AllocKind.DICT, positions_complete=True),
            )
            self.state._precise_container_objects.add(dict_obj)
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(dict_obj, arena=self.state.arena)
            )
        else:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        constraints.extend(self.populate_dict_from_call_args(scope, context, call, call.target))
        return constraints

    def populate_dict_from_call_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        target_var: "Variable",
    ) -> List["Constraint"]:
        """Populate ``target_var`` using ``dict(*args, **kwargs)`` initialization semantics."""
        constraints: List["Constraint"] = []
        if len(call.args) > 0:
            constraints.extend(
                self._populate_dict_from_iterable(
                    scope, context, call, call.args[0], target_var=target_var
                )
            )

        for kw_idx, (kw_name, kw_var) in enumerate(call.kwargs):
            if kw_name is None:
                if self._solver is not None:
                    self._sync_dict_source_into_target(
                        scope,
                        context,
                        call,
                        kw_var,
                        target_var,
                        tag=f"dict-ctor-dstar-{kw_idx}",
                        copy_dict_subclass=True,
                    )
                    self._install_custom_mapping_watcher(
                        scope,
                        context,
                        call,
                        kw_var,
                        target_var=target_var,
                        tag=f"dict-ctor-dstar-{kw_idx}",
                    )
                    continue
                expanded_elem_var = self._make_temp_var(f"dict_ctor_kwargs_elem_{kw_idx}", call)
                expanded_keys = self._make_temp_var(f"dict_ctor_kwargs_keys_{kw_idx}", call)
                constraints.extend(
                    [
                        LoadConstraint(base=kw_var, field=dict_keys(), target=expanded_keys),
                        StoreConstraint(base=target_var, field=dict_keys(), source=expanded_keys),
                    ]
                )
                constraints.append(
                    LoadConstraint(
                        base=kw_var,
                        field=elem(),
                        target=expanded_elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=target_var,
                        field=elem(),
                        source=expanded_elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=target_var,
                        field=elem_only(),
                        source=expanded_elem_var,
                    )
                )
                continue

            kw_key = self._make_temp_var(f"dict_ctor_key_{kw_idx}", call)
            constraints.extend(
                [
                    AllocConstraint(
                        target=kw_key,
                        alloc_site=AllocSite.constant(
                            kw_name,
                            token=("dict-key", call.call_site.short_id(), kw_idx),
                            site=call.stmt,
                        ),
                    ),
                    StoreConstraint(base=target_var, field=dict_keys(), source=kw_key),
                ]
            )
            constraints.append(
                StoreConstraint(
                    base=target_var,
                    field=key(kw_name),
                    source=kw_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=target_var,
                    field=elem(),
                    source=kw_var,
                )
            )

        return constraints

    def _instance_has_mapping_keys(self, obj: "InstanceObject") -> bool:
        """Return True if ``obj`` is a user class instance whose MRO exposes ``keys``."""
        cls = getattr(obj, "class_obj", None)
        if not isinstance(cls, ClassObject):
            return False
        for type_ref in self.state.types.mro(self.state.types.ref(cls)):
            target = getattr(type_ref, "target", None)
            if isinstance(target, ClassObject):
                try:
                    if "keys" in target.ir.get_definitely_declared_names():
                        return True
                except Exception:
                    continue
                keys_f = self.state.raw_field(
                    target.container_scope,
                    target.container_scope.context,
                    target,
                    attr("keys"),
                )
                if not self.state.get_points_to(keys_f).is_empty():
                    return True
        return False

    def _install_custom_mapping_kv(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        tag: str,
    ) -> Tuple["Variable", "Variable"]:
        """Invoke ``source.keys()`` + ``source.__getitem__(k)`` once per ``(tag, site, source)``."""
        solver = self._solver
        assert solver is not None
        install_key = ("custom-mapping-kv", tag, scope, context, call, source_var)
        suffix = stable_token(install_key)
        key_var = self._make_temp_var(f"cmap_key_{suffix}", call)
        val_var = self._make_temp_var(f"cmap_val_{suffix}", call)
        if install_key in self._installed_iteration_helpers:
            return key_var, val_var
        self._installed_iteration_helpers.add(install_key)

        keys_fn = self._make_temp_var(f"optional_callee@cmap_keys_fn_{suffix}", call)
        keys_iter = self._make_temp_var(f"cmap_keys_iter_{suffix}", call)
        getitem_fn = self._make_temp_var(f"optional_callee@cmap_getitem_fn_{suffix}", call)
        solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(
                base=source_var,
                attr="keys",
                target=keys_fn,
                call_site=call.call_site,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=keys_fn,
                args=(),
                kwargs=(),
                target=keys_iter,
                call_site=call.call_site,
            ),
        )
        for sub_c in self._emit_iterable_elem_reads(
            scope, context, call, keys_iter, key_var, f"cmap_keys_{suffix}"
        ):
            solver.add_constraint(scope, context, sub_c)
        solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(
                base=source_var,
                attr="__getitem__",
                target=getitem_fn,
                call_site=call.call_site,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=getitem_fn,
                args=(key_var,),
                kwargs=(),
                target=val_var,
                call_site=call.call_site,
            ),
        )
        return key_var, val_var

    def _install_custom_mapping_into_dict(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: "Variable",
        tag: str,
    ) -> None:
        """Populate ``target_var`` from a custom mapping via ``keys()`` + ``__getitem__()``."""
        solver = self._solver
        assert solver is not None
        install_key = ("custom-mapping-dict", tag, scope, context, call, target_var, source_var)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)
        key_var, val_var = self._install_custom_mapping_kv(
            scope, context, call, source_var, tag=tag
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem_only(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=dict_keys(), source=key_var)
        )
        key_ctx = self.state.get_variable(scope, context, key_var)
        val_ctx = self.state.get_variable(scope, context, val_var)
        target_ctx = self.state.get_variable(scope, context, target_var)
        seen_keys: Set[Any] = set()
        seen_str_keys: List[str] = []
        seen_str_key_set: Set[str] = set()
        seen_views: List[DictViewObject] = []
        seen_view_set: Set[DictViewObject] = set()
        last_key_pts: Optional[PointsToSet] = None
        last_target_pts: Optional[PointsToSet] = None

        def _wire_view_key(dst_obj: DictViewObject, kv: str) -> None:
            dst_af = self.state.raw_field(scope, context, dst_obj.instance, attr(kv))
            self.state._add_var_points_flow(val_ctx, dst_af)
            if not is_dunder_name(kv):
                self.state.register_named_attr_writer(dst_obj.instance, dst_af)

        def emit_keyed() -> None:
            nonlocal last_key_pts, last_target_pts
            key_pts = self.state.get_points_to(key_ctx)
            target_pts = self.state.get_points_to(target_ctx)
            if key_pts == last_key_pts and target_pts == last_target_pts:
                return
            key_delta = (
                key_pts - last_key_pts
                if last_key_pts is not None and key_pts.arena is last_key_pts.arena
                else key_pts
            )
            target_delta = (
                target_pts - last_target_pts
                if last_target_pts is not None and target_pts.arena is last_target_pts.arena
                else target_pts
            )
            last_key_pts = key_pts
            last_target_pts = target_pts

            new_str_keys: List[str] = []
            for key_obj in key_delta:
                if not isinstance(key_obj, ConstantObject):
                    continue
                kv = key_obj.value
                if not isinstance(kv, _MAPPING_CONST_KEY_TYPES):
                    continue
                if kv not in seen_keys:
                    seen_keys.add(kv)
                    solver.add_constraint(
                        scope,
                        context,
                        StoreConstraint(base=target_var, field=key(kv), source=val_var),
                    )
                if isinstance(kv, str) and kv not in seen_str_key_set:
                    seen_str_key_set.add(kv)
                    new_str_keys.append(kv)

            new_views: List[DictViewObject] = []
            for dst_obj in target_delta:
                if isinstance(dst_obj, DictViewObject) and dst_obj not in seen_view_set:
                    seen_view_set.add(dst_obj)
                    new_views.append(dst_obj)

            if new_str_keys and seen_views:
                for kv in new_str_keys:
                    for dst_obj in seen_views:
                        _wire_view_key(dst_obj, kv)
            if new_views:
                seen_str_keys.extend(new_str_keys)
                for kv in seen_str_keys:
                    for dst_obj in new_views:
                        _wire_view_key(dst_obj, kv)
                seen_views.extend(new_views)
            elif new_str_keys:
                seen_str_keys.extend(new_str_keys)

        self.state.dependencies.subscribe(
            ("cmap-dict-key", install_key), (key_ctx, target_ctx), emit_keyed, run_initial=True
        )

    def _install_custom_mapping_watcher(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: "Variable",
        tag: str,
    ) -> None:
        """Watch ``source_var`` and populate ``target_var`` if it holds a custom mapping."""
        src_ctx = self.state.get_variable(scope, context, source_var)
        installed = False

        def on_obj(obj: "AbstractObject") -> None:
            nonlocal installed
            if installed:
                return
            if self.state.builtin_base_name(obj.class_obj) != "dict":
                installed = True
                self._install_custom_mapping_into_dict(
                    scope, context, call, source_var, target_var=target_var, tag=tag
                )

        self.state.on_each_object(
            ("cmap-watcher", tag, scope, context, call, target_var, source_var),
            src_ctx,
            on_obj,
            obj_types=InstanceObject,
            immediate=True,
        )

    def _populate_dict_from_iterable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: Optional["Variable"] = None,
    ) -> List["Constraint"]:
        """Populate ``dict(target)`` from a mapping or an iterable of pairs.

        ``dict(mapping)`` copies keys and values; ``dict(pairs)`` (for example
        ``dict(zip(keys, values))``) unpacks each pair.  Both forms used to be
        modelled as "the iterable's elements are the values", which silently
        returned the pair tuple for ``d[key]``.
        """
        dst_var = target_var if target_var is not None else call.target
        if dst_var is None:
            return []
        solver = self._solver
        if solver is None:
            elem_var = self._make_temp_var("dict_ctor_elem", call)
            return [
                LoadConstraint(base=source_var, field=elem(), target=elem_var),
                StoreConstraint(base=dst_var, field=elem(), source=elem_var),
                StoreConstraint(base=dst_var, field=elem_only(), source=elem_var),
            ]

        dict_like_installed = False
        custom_map_installed = False
        pair_unpack_installed = False
        source_ctx = self.state.get_variable(scope, context, source_var)
        last_pts: Optional[PointsToSet] = None
        pending_instances: List[InstanceObject] = []

        def _install_dict_sync() -> None:
            nonlocal dict_like_installed
            if dict_like_installed:
                return
            dict_like_installed = True
            self._sync_dict_source_into_target(
                scope,
                context,
                call,
                source_var,
                dst_var,
                tag="dict-ctor-dict",
                copy_dict_subclass=True,
            )

        def _check_instance(obj: InstanceObject) -> None:
            nonlocal custom_map_installed, pair_unpack_installed
            is_dict_sub = self.state.builtin_base_name(obj.class_obj) == "dict"
            if is_dict_sub:
                _install_dict_sync()
            if self._instance_has_mapping_keys(obj):
                if not custom_map_installed:
                    custom_map_installed = True
                    self._install_custom_mapping_into_dict(
                        scope,
                        context,
                        call,
                        source_var,
                        target_var=dst_var,
                        tag="dict-ctor-cmap",
                    )
            elif not is_dict_sub and not pair_unpack_installed:
                pair_unpack_installed = True
                self._install_pair_unpacking(
                    scope,
                    context,
                    call,
                    source_var,
                    target_var=dst_var,
                )

        def _recheck_instances() -> None:
            for inst in list(pending_instances):
                _check_instance(inst)

        def emit() -> None:
            nonlocal last_pts, pair_unpack_installed
            points = self.state.get_points_to(source_ctx)
            if not points or points == last_pts:
                return
            delta = (
                points - last_pts
                if last_pts is not None and points.arena is last_pts.arena
                else points
            )
            last_pts = points
            for obj in delta:
                if isinstance(obj, (DictObject, DictViewObject)):
                    _install_dict_sync()
                    continue
                if isinstance(obj, InstanceObject):
                    pending_instances.append(obj)
                    if isinstance(getattr(obj, "class_obj", None), ClassObject):
                        self.state.dependencies.subscribe(
                            ("dict-ctor-cls", scope, context, call, dst_var, obj.class_obj),
                            (("class-variants", obj.class_obj),),
                            _recheck_instances,
                            run_initial=False,
                        )
                    _check_instance(obj)
                    continue
                if not pair_unpack_installed:
                    pair_unpack_installed = True
                    self._install_pair_unpacking(
                        scope,
                        context,
                        call,
                        source_var,
                        target_var=dst_var,
                    )

        self._defer_on_source(
            ("dict-ctor-source", scope, context, call, dst_var), scope, context, source_var, emit
        )
        return []

    def _install_pair_unpacking(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: "Variable",
        tag: str = "dict-pair-unpack",
    ) -> None:
        """Unpack ``(key, value)`` pairs flowing from ``source_var`` into ``target_var``."""
        solver = self._solver
        assert solver is not None
        install_key = (tag, scope, context, call, target_var, source_var)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)

        # ``dict(xs)`` / ``d.update(xs)`` iterates ``xs`` and unpacks each
        # element, so unwrap one level before reading positions 0 and 1.
        suffix = stable_token(install_key)
        pair_src_var = self._make_temp_var(f"dict_pair_src_{suffix}", call)
        pair_src_ctx = self.state.get_variable(scope, context, pair_src_var)
        src_ctx = self.state.get_variable(scope, context, source_var)

        def on_pair_src(obj: "AbstractObject") -> None:
            if isinstance(obj, (DictObject, DictViewObject)):
                return
            solver.handle_new_points_to(
                pair_src_ctx,
                scope,
                PointsToSet.singleton(obj, arena=self.state.arena),
            )

        self.state.on_each_object(
            ("dict-pair-src", install_key),
            src_ctx,
            on_pair_src,
            immediate=True,
        )

        pair_var = self._make_temp_var(f"dict_pair_{suffix}", call)
        key_var = self._make_temp_var(f"dict_pair_key_{suffix}", call)
        val_var = self._make_temp_var(f"dict_pair_value_{suffix}", call)
        for sub_c in self._emit_iterable_elem_reads(
            scope, context, call, pair_src_var, pair_var, f"dict_pair_{suffix}"
        ):
            solver.add_constraint(scope, context, sub_c)
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=key(0), target=key_var)
        )
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=key(1), target=val_var)
        )
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=elem_only(), target=val_var)
        )

        pair_ctx = self.state.get_variable(scope, context, pair_var)
        custom_pair_var = self._make_temp_var(f"dict_pair_custom_{suffix}", call)
        custom_pair_ctx = self.state.get_variable(scope, context, custom_pair_var)
        pair_item_var = self._make_temp_var(f"dict_pair_item_{suffix}", call)
        custom_pair_installed = False

        def on_pair_obj(pair_obj: "AbstractObject") -> None:
            nonlocal custom_pair_installed
            if (
                isinstance(pair_obj, (ListObject, TupleObject))
                and pair_obj in self.state._precise_container_objects
            ):
                return
            solver.handle_new_points_to(
                custom_pair_ctx,
                scope,
                PointsToSet.singleton(pair_obj, arena=self.state.arena),
            )
            if not custom_pair_installed:
                custom_pair_installed = True
                for sub_c in self._emit_iterable_elem_reads(
                    scope, context, call, custom_pair_var, pair_item_var, f"dict_pair_item_{suffix}"
                ):
                    solver.add_constraint(scope, context, sub_c)
                solver.add_constraint(
                    scope, context, CopyConstraint(source=pair_item_var, target=key_var)
                )
                solver.add_constraint(
                    scope, context, CopyConstraint(source=pair_item_var, target=val_var)
                )

        self.state.on_each_object(
            ("dict-pair-custom", install_key),
            pair_ctx,
            on_pair_obj,
            immediate=True,
        )

        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem_only(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=dict_keys(), source=key_var)
        )

        key_ctx = self.state.get_variable(scope, context, key_var)
        seen_keys: Set[Any] = set()

        def on_key_obj(key_obj: "AbstractObject") -> None:
            value = key_obj.value
            if not isinstance(value, _MAPPING_CONST_KEY_TYPES):
                return
            if value in seen_keys:
                return
            seen_keys.add(value)
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=target_var, field=key(value), source=val_var),
            )

        self.state.on_each_object(
            ("dict-pair-key", install_key),
            key_ctx,
            on_key_obj,
            obj_types=ConstantObject,
            immediate=True,
        )

    def _handle_dict_get(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.get(key, default=None).

        Loads from dict.key(k) if constant, else dict.elem().
        """
        constraints = []

        if len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if call.target and len(call.args) > 0 and method_obj.receiver_var:
            key_var = call.args[0]
            # Add LoadSubscrConstraint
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

        return constraints

    def _sync_dict_source_into_target(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        src_var: "Variable",
        dst_var: "Variable",
        *,
        tag: str,
        copy_dict_subclass: bool = False,
    ) -> None:
        """Copy mapping entries from ``src_var`` to ``dst_var``, preserving precise keys."""
        install_key = ("sync-dict-src", tag, scope, context, call, dst_var, src_var)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)
        src_var_ctx = self.state.get_variable(scope, context, src_var)
        dst_ctx = self.state.get_variable(scope, context, dst_var)
        seen_src_list: List["AbstractObject"] = []
        seen_src_set: Set["AbstractObject"] = set()
        seen_dst_list: List["AbstractObject"] = []
        seen_dst_set: Set["AbstractObject"] = set()
        last_src_pts: Optional[PointsToSet] = None
        last_dst_pts: Optional[PointsToSet] = None
        seen_src_views: Dict[DictViewObject, "Ctx[Any]"] = {}
        wired_keys: Set[Tuple[DictObject, object, object]] = set()
        wired_unknown: Set[Tuple["AbstractObject", object]] = set()
        wired_views: Set[Tuple[DictViewObject, object]] = set()
        subscribed_view_unknown: Set[Tuple["AbstractObject", object]] = set()
        subscribed_src_dicts: Set[DictObject] = set()

        def _subscribe_src_dict(src_obj: DictObject) -> None:
            if src_obj in subscribed_src_dicts:
                return
            subscribed_src_dicts.add(src_obj)
            keys_field = self.state.raw_field(scope, context, src_obj, dict_keys())
            seen_keys_list: List[Any] = []
            seen_keys_set: Set[Any] = set()
            seen_copy_dst_list: List["AbstractObject"] = []
            seen_copy_dst_set: Set["AbstractObject"] = set()
            last_k_pts: Optional[PointsToSet] = None
            last_copy_dst_pts: Optional[PointsToSet] = None

            def _wire_one_key(k_val: Any, dst_obj: "AbstractObject") -> None:
                edge_id = (src_obj, dst_obj, k_val)
                if edge_id in wired_keys:
                    return
                wired_keys.add(edge_id)
                src_kf = self.state.raw_field(scope, context, src_obj, key(k_val))
                if isinstance(dst_obj, DictViewObject):
                    if isinstance(k_val, str):
                        dst_af = self.state.raw_field(scope, context, dst_obj.instance, attr(k_val))
                        self.state._add_var_points_flow(src_kf, dst_af)
                        if not is_dunder_name(k_val):
                            self.state.register_named_attr_writer(dst_obj.instance, dst_af)
                else:
                    dst_kf = self.state.raw_field(scope, context, dst_obj, key(k_val))
                    self.state._add_var_points_flow(src_kf, dst_kf)
                    self.state._add_var_points_flow(
                        src_kf, self.state.raw_field(scope, context, dst_obj, elem())
                    )

            def copy_keys(k_ctx: "Ctx[Any]" = keys_field) -> None:
                nonlocal last_k_pts, last_copy_dst_pts
                k_pts = self.state.get_points_to(k_ctx)
                d_pts = self.state.get_points_to(dst_ctx)
                if k_pts == last_k_pts and d_pts == last_copy_dst_pts:
                    return
                k_delta = (
                    k_pts - last_k_pts
                    if last_k_pts is not None and k_pts.arena is last_k_pts.arena
                    else k_pts
                )
                d_delta = (
                    d_pts - last_copy_dst_pts
                    if last_copy_dst_pts is not None and d_pts.arena is last_copy_dst_pts.arena
                    else d_pts
                )
                last_k_pts = k_pts
                last_copy_dst_pts = d_pts

                new_keys: List[Any] = []
                for k_obj in k_delta:
                    if not isinstance(k_obj, ConstantObject):
                        continue
                    k_val = k_obj.value
                    if not isinstance(k_val, _MAPPING_CONST_KEY_TYPES):
                        continue
                    if k_val not in seen_keys_set:
                        seen_keys_set.add(k_val)
                        new_keys.append(k_val)

                new_dsts: List["AbstractObject"] = []
                for dst_obj in d_delta:
                    if dst_obj not in seen_copy_dst_set:
                        seen_copy_dst_set.add(dst_obj)
                        new_dsts.append(dst_obj)

                if new_keys and seen_copy_dst_list:
                    for k_val in new_keys:
                        for dst_obj in seen_copy_dst_list:
                            _wire_one_key(k_val, dst_obj)
                if new_dsts:
                    seen_keys_list.extend(new_keys)
                    for k_val in seen_keys_list:
                        for dst_obj in new_dsts:
                            _wire_one_key(k_val, dst_obj)
                    seen_copy_dst_list.extend(new_dsts)
                elif new_keys:
                    seen_keys_list.extend(new_keys)

            self.state.dependencies.subscribe(
                (f"{tag}-known-keys", scope, context, call, dst_var, src_obj),
                (keys_field, dst_ctx),
                copy_keys,
                run_initial=True,
            )

        def _wire_pair(src_obj: "AbstractObject", dst_obj: "AbstractObject") -> None:
            if isinstance(src_obj, DictViewObject):
                view_pair = (src_obj, dst_obj)
                if view_pair in wired_views:
                    return
                wired_views.add(view_pair)
                val_ctx = seen_src_views.get(src_obj)
                if val_ctx is None:
                    val_var = self._make_temp_var(
                        f"dict_sync_view_val_{stable_token((tag, src_obj))}",
                        call,
                    )
                    val_ctx = self.state.get_variable(scope, context, val_var)
                    seen_src_views[src_obj] = val_ctx
                    inst = src_obj.instance
                    self.state._add_var_points_flow(
                        self.state.raw_field(scope, context, inst, elem()),
                        val_ctx,
                    )
                    self.state._add_var_points_flow(
                        self.state.raw_field(scope, context, inst, dynamic_attr()),
                        val_ctx,
                    )
                    self.state.register_dynamic_attr_wildcard_reader(inst, val_ctx)
                src_keys_ctx = self.state.raw_field(scope, context, src_obj.instance, dict_keys())
                if isinstance(dst_obj, DictViewObject):
                    dyn_field = self.state.activate_dynamic_attr_writer(
                        scope, context, dst_obj.instance
                    )
                    self.state._add_var_points_flow(val_ctx, dyn_field)
                    self.state._add_var_points_flow(
                        src_keys_ctx,
                        self.state.raw_field(scope, context, dst_obj.instance, dict_keys()),
                    )
                else:
                    self.state._add_var_points_flow(
                        src_keys_ctx,
                        self.state.raw_field(scope, context, dst_obj, dict_keys()),
                    )
                    self.state._add_var_points_flow(
                        val_ctx, self.state.raw_field(scope, context, dst_obj, elem())
                    )
                    self.state._add_var_points_flow(
                        val_ctx, self.state.raw_field(scope, context, dst_obj, elem_only())
                    )
                return

            if isinstance(src_obj, DictObject):
                is_precise_src = src_obj in self.state._precise_container_objects
                src_unk_field = elem_only() if is_precise_src else elem()
            elif (
                copy_dict_subclass
                and isinstance(src_obj, InstanceObject)
                and self.state.builtin_base_name(src_obj.class_obj) == "dict"
            ):
                src_unk_field = elem()
            else:
                return

            src_unk_ctx = self.state.raw_field(scope, context, src_obj, src_unk_field)
            src_keys_ctx = self.state.raw_field(scope, context, src_obj, dict_keys())
            pair = (src_obj, dst_obj)
            if isinstance(dst_obj, DictViewObject):
                if pair in subscribed_view_unknown:
                    return
                subscribed_view_unknown.add(pair)

                def sync_view_dynamic(
                    s_unk: "Ctx[Any]" = src_unk_ctx,
                    inst: "AbstractObject" = dst_obj.instance,
                ) -> None:
                    dyn_field = self.state.activate_dynamic_attr_writer(scope, context, inst)
                    self.state._add_var_points_flow(s_unk, dyn_field)

                self.state.dependencies.subscribe_once_nonempty(
                    (f"{tag}-view-dyn", scope, context, call, dst_var, src_obj, dst_obj),
                    (src_unk_ctx,),
                    sync_view_dynamic,
                    already_nonempty=not self.state.get_points_to(src_unk_ctx).is_empty(),
                )
            else:
                if pair in wired_unknown:
                    return
                wired_unknown.add(pair)
                self.state._add_var_points_flow(
                    src_keys_ctx,
                    self.state.raw_field(scope, context, dst_obj, dict_keys()),
                )
                self.state._add_var_points_flow(
                    src_unk_ctx,
                    self.state.raw_field(scope, context, dst_obj, elem()),
                )
                self.state._add_var_points_flow(
                    src_unk_ctx,
                    self.state.raw_field(scope, context, dst_obj, elem_only()),
                )

        def sync_known_keys() -> None:
            nonlocal last_src_pts, last_dst_pts
            src_pts = self.state.get_points_to(src_var_ctx)
            dst_pts = self.state.get_points_to(dst_ctx)
            if src_pts == last_src_pts and dst_pts == last_dst_pts:
                return
            src_delta = (
                src_pts - last_src_pts
                if last_src_pts is not None and src_pts.arena is last_src_pts.arena
                else src_pts
            )
            dst_delta = (
                dst_pts - last_dst_pts
                if last_dst_pts is not None and dst_pts.arena is last_dst_pts.arena
                else dst_pts
            )
            last_src_pts = src_pts
            last_dst_pts = dst_pts

            new_srcs: List["AbstractObject"] = []
            for src_obj in src_delta:
                if src_obj in seen_src_set:
                    continue
                if isinstance(src_obj, DictObject):
                    seen_src_set.add(src_obj)
                    _subscribe_src_dict(src_obj)
                    new_srcs.append(src_obj)
                elif isinstance(src_obj, DictViewObject) or (
                    copy_dict_subclass
                    and isinstance(src_obj, InstanceObject)
                    and self.state.builtin_base_name(src_obj.class_obj) == "dict"
                ):
                    seen_src_set.add(src_obj)
                    new_srcs.append(src_obj)

            new_dsts: List["AbstractObject"] = []
            for dst_obj in dst_delta:
                if dst_obj not in seen_dst_set:
                    seen_dst_set.add(dst_obj)
                    new_dsts.append(dst_obj)

            if new_srcs and seen_dst_list:
                for src_obj in new_srcs:
                    for dst_obj in seen_dst_list:
                        _wire_pair(src_obj, dst_obj)
            if new_dsts:
                seen_src_list.extend(new_srcs)
                for src_obj in seen_src_list:
                    for dst_obj in new_dsts:
                        _wire_pair(src_obj, dst_obj)
                seen_dst_list.extend(new_dsts)
            elif new_srcs:
                seen_src_list.extend(new_srcs)

        self.state.dependencies.subscribe(
            (f"{tag}-known-key-sources", scope, context, call, dst_var),
            (src_var_ctx, dst_ctx),
            sync_known_keys,
            run_initial=True,
        )

    def _handle_dict_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle mapping, pair-iterable, starred, and keyword dict updates."""
        constraints: List["Constraint"] = []
        recv_var = method_obj.receiver_var
        if not recv_var:
            return constraints

        sources = []
        for index, (argument, starred) in enumerate(call.iter_args()):
            source = argument
            if starred:
                source = self._make_temp_var(f"dict_update_star_{index}", call)
                constraints.append(LoadConstraint(base=argument, field=elem(), target=source))
            sources.append(source)

        named_kwargs: List[Tuple[str, "Variable"]] = []
        for name, argument in call.kwargs:
            if name is None:
                sources.append(argument)
            else:
                named_kwargs.append((name, argument))

        solver = self._solver
        if solver is not None:
            solver.summary_dependencies.watch_call(scope, call)
        if named_kwargs:
            if solver is None:
                for name, argument in named_kwargs:
                    constraints.extend(
                        [
                            StoreConstraint(base=recv_var, field=key(name), source=argument),
                            StoreConstraint(base=recv_var, field=elem(), source=argument),
                            StoreConstraint(base=recv_var, field=elem_only(), source=argument),
                        ]
                    )
            else:
                recv_ctx = self.state.get_variable(scope, context, recv_var)

                def on_named_kw_dst(dst_obj: "AbstractObject") -> None:
                    for kw_name, kw_arg in named_kwargs:
                        arg_ctx = self.state.get_variable(scope, context, kw_arg)
                        if isinstance(dst_obj, DictViewObject):
                            dst_af = self.state.raw_field(
                                scope, context, dst_obj.instance, attr(kw_name)
                            )
                            self.state._add_var_points_flow(arg_ctx, dst_af)
                            if not is_dunder_name(kw_name):
                                self.state.register_named_attr_writer(dst_obj.instance, dst_af)
                        else:
                            self.state._add_var_points_flow(
                                arg_ctx,
                                self.state.raw_field(scope, context, dst_obj, key(kw_name)),
                            )
                            self.state._add_var_points_flow(
                                arg_ctx, self.state.raw_field(scope, context, dst_obj, elem())
                            )
                            key_obj = ConstantObject(
                                context, AllocSite(call.stmt, AllocKind.CONSTANT), kw_name
                            )
                            dst_keys = self.state.raw_field(scope, context, dst_obj, dict_keys())
                            self.state._worklist.add(
                                (
                                    scope,
                                    self.state.normal_node(dst_keys),
                                    PointsToSet.singleton(key_obj, arena=self.state.arena),
                                )
                            )

                self.state.on_each_object(
                    ("dict-update-named-kwargs", scope, context, call, recv_var),
                    recv_ctx,
                    on_named_kw_dst,
                    immediate=True,
                )

        def _watch_update_source(src_idx: int, src_var: "Variable") -> None:
            src_ctx = self.state.get_variable(scope, context, src_var)
            last_pts: Optional[PointsToSet] = None
            pending_instances: List[InstanceObject] = []
            dict_sync_installed = False
            custom_map_installed = False
            pair_unpack_installed = False

            def _check_update_instance(obj: InstanceObject) -> None:
                nonlocal custom_map_installed, pair_unpack_installed
                if self._instance_has_mapping_keys(obj):
                    if not custom_map_installed:
                        custom_map_installed = True
                        self._install_custom_mapping_into_dict(
                            scope,
                            context,
                            call,
                            src_var,
                            target_var=recv_var,
                            tag=f"dict-update-cmap-{src_idx}",
                        )
                elif not pair_unpack_installed:
                    pair_unpack_installed = True
                    self._install_pair_unpacking(
                        scope,
                        context,
                        call,
                        src_var,
                        target_var=recv_var,
                        tag=f"dict-update-pair-{src_idx}",
                    )

            def _recheck_update_instances() -> None:
                for inst in list(pending_instances):
                    _check_update_instance(inst)

            def emit() -> None:
                nonlocal last_pts, dict_sync_installed, pair_unpack_installed
                points = self.state.get_points_to(src_ctx)
                if not points or points == last_pts:
                    return
                delta = (
                    points - last_pts
                    if last_pts is not None and points.arena is last_pts.arena
                    else points
                )
                last_pts = points
                for obj in delta:
                    if isinstance(obj, (DictObject, DictViewObject)):
                        if not dict_sync_installed:
                            dict_sync_installed = True
                            self._sync_dict_source_into_target(
                                scope,
                                context,
                                call,
                                src_var,
                                recv_var,
                                tag=f"dict-update-{src_idx}",
                            )
                        continue
                    if isinstance(obj, InstanceObject):
                        pending_instances.append(obj)
                        if isinstance(getattr(obj, "class_obj", None), ClassObject):
                            self.state.dependencies.subscribe(
                                (
                                    "dict-update-cls",
                                    scope,
                                    context,
                                    call,
                                    recv_var,
                                    src_idx,
                                    obj.class_obj,
                                ),
                                (("class-variants", obj.class_obj),),
                                _recheck_update_instances,
                                run_initial=False,
                            )
                        _check_update_instance(obj)
                        continue
                    if not pair_unpack_installed:
                        pair_unpack_installed = True
                        self._install_pair_unpacking(
                            scope,
                            context,
                            call,
                            src_var,
                            target_var=recv_var,
                            tag=f"dict-update-pair-{src_idx}",
                        )

            self._defer_on_source(
                ("dict-update-source", scope, context, call, recv_var, src_idx),
                scope,
                context,
                src_var,
                emit,
            )

        for index, source in enumerate(sources):
            if solver is None:
                value_var = self._make_temp_var(f"dict_update_value_{index}", call)
                constraints.append(LoadConstraint(base=source, field=elem(), target=value_var))
                constraints.append(StoreConstraint(base=recv_var, field=elem(), source=value_var))
                constraints.append(
                    StoreConstraint(base=recv_var, field=elem_only(), source=value_var)
                )
                continue
            _watch_update_source(index, source)

        return constraints

    def _handle_dict_setdefault(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.setdefault(key, default)."""
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            key_var = call.args[0]
            if len(call.args) > 1:
                default_var = call.args[1]
                constraints.append(
                    StoreSubscrConstraint(
                        base=method_obj.receiver_var,
                        index=key_var,
                        source=default_var,
                    )
                )
                if call.target:
                    constraints.append(
                        CopyConstraint(
                            source=default_var,
                            target=call.target,
                        )
                    )
            if call.target:
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=key_var,
                    )
                )

        return constraints

    def _dict_view(self, scope, context, call, method_obj, kind):
        """Create a live view and a distinct mapping proxy backed by its source."""
        if self._solver is None:
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(call.stmt, AllocKind.OBJECT)
                )
            ]
        view = BuiltinInstanceObject(context, AllocSite(call.stmt, AllocKind.OBJECT), kind)
        self._solver.handle_new_points_to(
            self.state.get_variable(scope, context, call.target),
            scope,
            PointsToSet.singleton(view, arena=self.state.arena),
        )
        proxy = DictObject(
            context,
            AllocSite.synthetic(
                AllocKind.DICT,
                ("view-mapping", stable_token(call)),
                site=call.stmt,
            ),
        )
        self._solver.handle_new_points_to(
            self.state.raw_field(scope, context, view, attr("mapping")),
            scope,
            PointsToSet.singleton(proxy, arena=self.state.arena),
        )
        # Keep the edges live for writes made after the view was created.
        # The proxy summarizes all keys; it is not a precise literal dict.
        receiver = method_obj.receiver
        if isinstance(receiver, DictViewObject):
            self.connect_attribute_mapping(scope, context, receiver.instance, receiver)
        for field in (dict_keys(), elem()):
            source = (
                receiver.instance
                if isinstance(receiver, DictViewObject) and field == dict_keys()
                else receiver
            )
            self.state._add_var_points_flow(
                self.state.raw_field(scope, context, source, field),
                self.state.raw_field(scope, context, proxy, field),
            )
        return []

    def _handle_dict_keys(self, scope, context, call, method_obj):
        return self._dict_view_elements(scope, context, call, method_obj, "dict_keys", dict_keys())

    def _handle_dict_values(self, scope, context, call, method_obj):
        return self._dict_view_elements(scope, context, call, method_obj, "dict_values", elem())

    def _dict_view_elements(self, scope, context, call, method_obj, kind, field):
        if not call.target or not method_obj.receiver_var:
            return []
        item = self._make_temp_var(f"{kind}_elem", call)
        return [
            *self._dict_view(scope, context, call, method_obj, kind),
            LoadConstraint(base=method_obj.receiver_var, field=field, target=item),
            StoreConstraint(base=call.target, field=elem(), source=item),
        ]

    def _alloc_precise_tuple(
        self,
        scope: "Scope",
        context: "AbstractContext",
        target_var: "Variable",
        alloc_stmt,
    ) -> Optional["Constraint"]:
        """Allocate a tuple with complete positional ``key(i)`` cells."""
        alloc_site = AllocSite(stmt=alloc_stmt, kind=AllocKind.TUPLE)
        if self._solver is not None:
            tuple_obj = TupleObject(context, alloc_site)
            target_ctx = self.state.get_variable(scope, context, target_var)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(tuple_obj, arena=self.state.arena)
            )
            self.state._precise_container_objects.add(tuple_obj)
            return None
        return AllocConstraint(target=target_var, alloc_site=alloc_site)

    def _handle_dict_items(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.items()."""
        constraints = []

        if call.target and method_obj.receiver_var:
            constraints.extend(self._dict_view(scope, context, call, method_obj, "dict_items"))
            tuple_var = self._make_temp_var("dict_items_tuple", call)
            alloc_constraint = self._alloc_precise_tuple(scope, context, tuple_var, call.stmt)
            if alloc_constraint is not None:
                constraints.append(alloc_constraint)
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=elem(),
                    source=tuple_var,
                )
            )

            value_var = self._make_temp_var("dict_items_value", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=value_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(1),
                    source=value_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=value_var,
                )
            )

            key_var = self._make_temp_var("dict_items_key", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=dict_keys(),
                    target=key_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(0),
                    source=key_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=key_var,
                )
            )

        return constraints

    def _handle_dict_popitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``dict.popitem()`` returning a ``(key, value)`` pair."""
        if not call.target or method_obj.receiver_var is None:
            return []
        key_var = self._make_temp_var("popitem_key", call)
        val_var = self._make_temp_var("popitem_val", call)
        constraints: List["Constraint"] = []
        alloc_constraint = self._alloc_precise_tuple(scope, context, call.target, call.stmt)
        if alloc_constraint is not None:
            constraints.append(alloc_constraint)
        constraints.extend(
            [
                LoadConstraint(base=method_obj.receiver_var, field=dict_keys(), target=key_var),
                LoadConstraint(base=method_obj.receiver_var, field=elem(), target=val_var),
                StoreConstraint(base=call.target, field=key(0), source=key_var),
                StoreConstraint(base=call.target, field=key(1), source=val_var),
                StoreConstraint(base=call.target, field=elem(), source=key_var),
                StoreConstraint(base=call.target, field=elem(), source=val_var),
            ]
        )
        return constraints

    def _handle_dict_fromkeys(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``dict.fromkeys(iterable, value=None)`` and dict subclasses."""
        recv = method_obj.receiver
        is_dict_subclass = (
            isinstance(recv, ClassObject)
            and self.state is not None
            and self.state.builtin_base_name(recv) == "dict"
        )
        is_dict_ctor = (
            (isinstance(recv, BuiltinFunctionObject) and recv.function_name == "dict")
            or (isinstance(recv, BuiltinClassObject) and recv.builtin_name == "dict")
            or is_dict_subclass
            or self._infer_container_type(recv) == "dict"
        )
        if not is_dict_ctor:
            return self._handle_generic_method(scope, context, call, method_obj)
        constraints: List["Constraint"] = []
        if not call.target or not call.args:
            return constraints
        if is_dict_subclass and self._solver is not None:
            inst = InstanceObject(
                context=context,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                class_obj=recv,
            )
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(inst, arena=self.state.arena)
            )
        else:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        key_var = self._make_temp_var("fromkeys_key", call)
        constraints.extend(
            self._emit_iterable_elem_reads(
                scope, context, call, call.args[0], key_var, "fromkeys_key"
            )
        )
        constraints.append(StoreConstraint(base=call.target, field=dict_keys(), source=key_var))
        if len(call.args) > 1:
            value_var = call.args[1]
        else:
            value_var = self._make_temp_var("fromkeys_default", call)
            default_ctx = self.state.get_variable(scope, context, value_var)
            none_obj = ConstantObject(context, AllocSite(call.stmt, AllocKind.CONSTANT), None)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(default_ctx),
                    PointsToSet.singleton(none_obj, arena=self.state.arena),
                )
            )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=value_var))
        constraints.append(StoreConstraint(base=call.target, field=elem_only(), source=value_var))
        return constraints
