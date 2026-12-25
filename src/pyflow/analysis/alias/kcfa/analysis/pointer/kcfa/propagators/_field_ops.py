"""Inheritance edges, field loads/stores, module __getattr__, and hashable-store hooks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..call_binding import default_owner
from ..constraints import (
    CallConstraint,
    InheritanceConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import AbstractContext, CallSite, Ctx, Scope
from ..events import PointerEvent, PointerEventKind
from ..heap_model import (
    Field,
    FieldKind,
    attr,
    dict_keys,
    dynamic_attr,
    elem,
    elem_only,
    is_dunder_name,
    key,
)
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    DictObject,
    FrozenSetObject,
    DictViewObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    MethodObject,
    ModuleObject,
    NativeModuleObject,
    NativeObject,
    SetObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode, PointerFlowEdge, PointerFlowKind
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)

_MODULE_GETATTR_VAR = Variable(name="__getattr__", kind=VariableKind.GLOBAL)
_ATTR_CLASS = attr("__class__")
_ATTR_DICT = attr("__dict__")
_ATTR_PATH = attr("__path__")
_ATTR_CALL = attr("__call__")
_DICT_KEYS_FIELD = dict_keys()
_ELEM_FIELD = elem()
_ELEM_ONLY_FIELD = elem_only()
_KEY_ZERO_FIELD = key(0)
_TYPE_OR_OBJECT = frozenset({"object", "type"})
_NUMERIC_TYPE_NAMES = frozenset({"int", "float", "bool", "complex"})
_BUILTIN_LIFECYCLE_ATTRS = frozenset(
    {"__new__", "__init__", "__class_getitem__", "__or__", "__ror__"}
)
_CONTAINER_GETITEM_TYPES = frozenset({"list", "dict", "tuple", "set", "frozenset", "type"})
_OBJECT_TYPE_HOOK_ATTRS = frozenset(
    {"__getattribute__", "__setattr__", "__delattr__", "__init_subclass__"}
)
_DICT_CLASS_ATTRS = frozenset({"fromkeys", "__init__"})
_BUILTIN_CLASS_TYPE_ATTRS = frozenset({"__call__", "__new__", "__init__", "__or__", "__ror__"})
_BUILTIN_CLASS_OBJ_TYPE_ATTRS = frozenset(
    {
        "__new__",
        "__init__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__init_subclass__",
        "__or__",
        "__ror__",
    }
)
_EXACT_BUILTIN_TYPES = {
    ListObject: "list",
    ByteArrayObject: "bytearray",
    DictObject: "dict",
    TupleObject: "tuple",
    SetObject: "set",
    FrozenSetObject: "frozenset",
}
_ALLOC_KIND_NUMERIC_TYPES = {
    AllocKind.INTEGER: "int",
    AllocKind.FLOAT: "float",
    AllocKind.BOOLEAN: "bool",
}


class _FieldOperationsMixin:
    """Inheritance edges, field loads/stores, module __getattr__, and hashable-store hooks."""

    @staticmethod
    def _dict_view_field(field: Optional["Field"]) -> "Field":
        """Map a ``__dict__`` view field to the owning instance's field."""
        if field is None:
            return dynamic_attr()
        if field == dict_keys():
            return field
        if field.kind in (FieldKind.KEY, FieldKind.ATTRIBUTE) and isinstance(field.name, str):
            return attr(field.name)
        if field.kind is FieldKind.KEY:
            # Keep non-string dict keys isolated instead of triggering wildcard
            # dynamic-attribute pollution on all instance attributes.
            return field
        if field.kind is FieldKind.ELEMENT:
            return field
        # elem_only()/value()/dynamic_attr() represent unknown keys; route them
        # through the dynamic attribute cell so unknown-key writes stay sound.
        return dynamic_attr()

    def _emit_module_getattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_obj: "ModuleObject",
        module_scope: "Scope",
        getattr_ctx: "Ctx",
        attr_name: str,
        target: "Variable",
    ) -> None:
        installed = self.__dict__.get("_installed_module_getattr")
        if installed is None:
            installed = set()
            self._installed_module_getattr = installed
        entry_key = (scope, context, module_obj, attr_name, target)
        if entry_key in installed:
            return
        installed.add(entry_key)
        state = self.state
        token = stable_token((scope, context, module_obj, target))
        name_var = Variable(
            name=f"$module_getattr_name@{token}:{attr_name}",
            kind=VariableKind.TEMPORARY,
        )
        name_ctx = state.get_variable(scope, context, name_var)
        const = ConstantObject(
            context,
            AllocSite(f"<module-getattr-name:{token}:{attr_name}>", AllocKind.CONSTANT),
            attr_name,
        )
        self.solver.handle_new_points_to(
            name_ctx, scope, PointsToSet.singleton(const, arena=state.arena)
        )
        callee_var = Variable(
            name=f"$module_getattr_callee@{token}:{attr_name}",
            kind=VariableKind.TEMPORARY,
        )
        callee_ctx = state.get_variable(scope, context, callee_var)
        state._add_var_points_flow(getattr_ctx, callee_ctx)
        self.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=callee_var,
                args=(name_var,),
                kwargs=(),
                target=target,
                call_site=CallSite(
                    statement=module_scope.stmt,
                    scope_name=module_scope.stmt.get_qualname(),
                    index=60,
                ),
            ),
        )

    def _flush_module_getattr(self, module_scope: "Scope", getattr_ctx: "Ctx") -> None:
        if self.state.get_points_to(getattr_ctx).is_empty():
            return
        pending_map = self.__dict__.get("_pending_module_getattr")
        if not pending_map:
            return
        pending = pending_map.pop(module_scope, None)
        if not pending:
            return
        emit = self._emit_module_getattr
        for scope, context, module_obj, attr_name, target in pending:
            emit(scope, context, module_obj, module_scope, getattr_ctx, attr_name, target)

    def _install_module_getattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_obj: "ModuleObject",
        module_scope: "Scope",
        attr_name: str,
        target: "Variable",
    ) -> None:
        """Model PEP 562 module-level ``__getattr__(name)`` fallbacks."""
        ctx_cache = self.__dict__.get("_module_getattr_ctxs")
        if ctx_cache is None:
            ctx_cache = {}
            self._module_getattr_ctxs = ctx_cache
        getattr_ctx = ctx_cache.get(module_scope)
        if getattr_ctx is None:
            getattr_ctx = self.state.get_variable(
                module_scope, module_scope.context, _MODULE_GETATTR_VAR
            )
            ctx_cache[module_scope] = getattr_ctx

        if not self.state.get_points_to(getattr_ctx).is_empty():
            self._emit_module_getattr(
                scope, context, module_obj, module_scope, getattr_ctx, attr_name, target
            )
            return

        pending_map = self.__dict__.get("_pending_module_getattr")
        if pending_map is None:
            pending_map = {}
            self._pending_module_getattr = pending_map
        pending = pending_map.get(module_scope)
        entry = (scope, context, module_obj, attr_name, target)
        if pending is None:
            pending = {entry: None}
            pending_map[module_scope] = pending
            self.state.dependencies.subscribe_once_nonempty(
                ("module-getattr-watch", module_scope),
                (getattr_ctx,),
                lambda _s=self, _ms=module_scope, _gc=getattr_ctx: _s._flush_module_getattr(
                    _ms, _gc
                ),
            )
        else:
            pending[entry] = None

    def _apply_load(self, scope: "Scope", variable: "Ctx", c: "LoadConstraint", pts: "PointsToSet"):
        """Apply load constraint: target = base.field or target = base[index]."""
        context = scope.context
        state = self.state
        arena = state.arena
        target_var = state.get_variable(scope, context, c.target)
        field = c.field
        field_kind = field.kind if field is not None else None
        field_name = field.name if field is not None else None
        is_attr_field = field_kind is FieldKind.ATTRIBUTE
        is_non_dunder_attr = is_attr_field and not is_dunder_name(field_name)
        is_class_field = field == _ATTR_CLASS
        dyn_field = self._DYNAMIC_ATTR_FIELD
        is_dyn_field = field == dyn_field
        get_builtin_methods = state._get_builtin_methods_for_type
        singleton = PointsToSet.singleton
        raw_field = state.raw_field
        add_flow = state._add_var_points_flow
        worklist_add = state._worklist.add
        register_dyn = state.register_dynamic_attr_reader
        exact_builtin_types = _EXACT_BUILTIN_TYPES
        record_events = self._record_semantic_events
        builtin_type_names = self.__dict__.get("_builtin_callable_type_names")
        if builtin_type_names is None:
            builtin_type_names = (
                _TYPE_OR_OBJECT
                | state.BUILTIN_METHOD_BASES
                | _NUMERIC_TYPE_NAMES
                | BUILTIN_EXCEPTION_NAMES
            )
            self._builtin_callable_type_names = builtin_type_names
        method_or_exc_names = self.__dict__.get("_method_or_exc_type_names")
        if method_or_exc_names is None:
            method_or_exc_names = (
                state.BUILTIN_METHOD_BASES | _NUMERIC_TYPE_NAMES | BUILTIN_EXCEPTION_NAMES
            )
            self._method_or_exc_type_names = method_or_exc_names
        method_bases = state.BUILTIN_METHOD_BASES
        for base_obj in pts:
            base_type = type(base_obj)
            if record_events:
                state.record_semantic_event(
                    PointerEvent(PointerEventKind.LOAD, scope, context, c, base_obj)
                )
            if is_class_field:
                builtin = state.types.runtime_builtin_class(
                    base_obj,
                    self.context_selector.empty_context() if self.context_selector else context,
                )
                if builtin is not None:
                    self.solver.handle_new_points_to(
                        target_var, scope, singleton(builtin, arena=arena)
                    )
                    if base_type is not BuiltinInstanceObject and base_type is not ModuleObject:
                        if not isinstance(base_obj, (BuiltinInstanceObject, ModuleObject)):
                            continue

            if is_non_dunder_attr:
                # ``setattr(obj, <non-constant name>, value)`` stores into the
                # unknown-attribute cell.  Any attribute read on such an object
                # may observe that value; without this join a dynamically
                # populated object (``__init__(**kwargs)``, dataclasses,
                # config/ORM models) lost every field it was given.
                register_dyn(scope, context, base_obj, target_var)

            if base_type is DictViewObject:
                if is_attr_field and field_name and field_name in get_builtin_methods("dict"):
                    method_obj = BuiltinMethodObject(
                        context=context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{field_name}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=field_name,
                        receiver=base_obj,
                        receiver_var=c.base,
                    )
                    worklist_add(
                        (
                            scope,
                            NormalNode(target_var),
                            singleton(method_obj, arena),
                        )
                    )
                    continue
                view_field = self._dict_view_field(field)
                if (
                    view_field == _DICT_KEYS_FIELD or view_field == _ELEM_FIELD
                ) and self.builtin_manager is not None:
                    handler = self.builtin_manager.get_handler()
                    handler.connect_attribute_mapping(scope, context, base_obj.instance, base_obj)
                    if view_field == _ELEM_FIELD:
                        add_flow(raw_field(scope, context, base_obj, _ELEM_FIELD), target_var)
                field_access = raw_field(scope, context, base_obj.instance, view_field)
                add_flow(field_access, target_var)
                vf_kind = view_field.kind
                if vf_kind is FieldKind.ATTRIBUTE and not is_dunder_name(view_field.name):
                    register_dyn(scope, context, base_obj.instance, target_var)
                elif vf_kind is FieldKind.KEY:
                    register_dyn(scope, context, base_obj.instance, target_var)
                elif vf_kind is FieldKind.ELEMENT:
                    dyn_access = raw_field(scope, context, base_obj.instance, dyn_field)
                    add_flow(dyn_access, target_var)
                    state.register_dynamic_attr_wildcard_reader(base_obj.instance, target_var)
                elif view_field == dyn_field:
                    state.register_dynamic_attr_wildcard_reader(base_obj.instance, target_var)
                continue

            if (
                base_type is NativeObject
                or base_type is NativeModuleObject
                or isinstance(base_obj, NativeObject)
            ):
                if field is None:
                    child_name = "*"
                elif field_kind is FieldKind.ATTRIBUTE or field_kind is FieldKind.KEY:
                    child_name = field_name or "*"
                else:
                    child_name = "*"
                child = base_obj.child(child_name)
                worklist_add(
                    (
                        scope,
                        NormalNode(target_var),
                        singleton(child, arena),
                    )
                )
                continue

            # Special handling for module imports: from module import name
            # Instead of using field access, directly copy from module's variable
            if base_type is ModuleObject and is_attr_field:
                # Get the module's internal scope
                module_scope = state.get_internal_scope(base_obj)
                if module_scope:
                    imported_var_name = field_name  # e.g., "foo" from module.foo
                    if imported_var_name == "__dict__" and self.builtin_manager is not None:
                        namespace = self.builtin_manager.get_handler().module_namespace(
                            module_scope
                        )
                        self.solver.handle_new_points_to(
                            target_var,
                            scope,
                            singleton(namespace, arena=arena),
                        )
                        continue
                    if imported_var_name == "__path__":
                        mod_file = getattr(getattr(base_obj, "ir", None), "filename", None)
                        if isinstance(mod_file, str) and mod_file.endswith("__init__.py"):
                            path_list = self._module_path_lists.get(base_obj)
                            if path_list is None:
                                pkg_dir = str(Path(mod_file).parent)
                                path_list = ListObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path:{base_obj.ir.get_qualname()}>",
                                        AllocKind.LIST,
                                    ),
                                )
                                path_const = ConstantObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path-str:{base_obj.ir.get_qualname()}>",
                                        AllocKind.CONSTANT,
                                    ),
                                    pkg_dir,
                                )
                                pkg_pts = singleton(path_const, arena=arena)
                                path_k0 = state.get_field(
                                    module_scope, module_scope.context, path_list, _KEY_ZERO_FIELD
                                )
                                path_elem = state.get_field(
                                    module_scope, module_scope.context, path_list, _ELEM_FIELD
                                )
                                self.solver.handle_new_points_to(path_k0, module_scope, pkg_pts)
                                self.solver.handle_new_points_to(path_elem, module_scope, pkg_pts)
                                self._module_path_lists[base_obj] = path_list
                                self._module_for_path_list[path_list] = base_obj
                            self.solver.handle_new_points_to(
                                target_var,
                                scope,
                                singleton(path_list, arena=arena),
                            )
                            continue
                    if imported_var_name == "*" or is_dyn_field:
                        # Reflective ``getattr(module, dynamic_name)`` reads
                        # from the module's exported globals/subscopes instead
                        # of failing on the literal synthetic name ``"*"``.
                        mod_ir = getattr(module_scope, "stmt", None)
                        bound_names = set(self.solver._module_bound_names(module_scope))
                        if mod_ir is not None and state.scope_manager is not None:
                            canon = state.scope_manager.get_ir(mod_ir, "canonical_ir")
                            subs = (
                                canon.subscopes
                                if canon is not None
                                else state.scope_manager.get_subscopes(mod_ir)
                            )
                            for sub in subs:
                                sub_name = getattr(sub, "name", None)
                                if sub_name:
                                    bound_names.add(sub_name)
                        for export_name in sorted(bound_names):
                            if export_name.startswith("__") and export_name.endswith("__"):
                                continue
                            mod_global = state.get_variable(
                                module_scope,
                                module_scope.context,
                                Variable(name=export_name, kind=VariableKind.GLOBAL),
                            )
                            add_flow(mod_global, target_var)
                        state.register_dynamic_attr_wildcard_reader(base_obj, target_var)
                        if self.builtin_manager is not None:
                            namespace = self.builtin_manager.get_handler().module_namespace(
                                module_scope
                            )
                            add_flow(raw_field(scope, context, namespace, _ELEM_FIELD), target_var)
                        self._install_module_getattr(
                            scope, context, base_obj, module_scope, imported_var_name, c.target
                        )
                        continue
                    # Create variable in module scope for the imported name
                    imported_var = Variable(name=imported_var_name, kind=VariableKind.GLOBAL)
                    # Get the contextualized variable from module scope
                    module_var = state.get_variable(
                        module_scope, module_scope.context, imported_var
                    )
                    # Direct copy: module.var -> local.var (bypass field mechanism)
                    add_flow(module_var, target_var)
                    if field_name not in {"__getattr__", "__class__"}:
                        # PEP 562: a module-level ``__getattr__`` supplies
                        # attributes that are not defined as globals.  A may
                        # analysis cannot prove absence, so always route the
                        # read through it when the module defines one.
                        self._install_module_getattr(
                            scope,
                            context,
                            base_obj,
                            module_scope,
                            field_name,
                            c.target,
                        )
                    continue

            # Special handling for builtin methods on container objects
            if is_attr_field and field_name:
                if (
                    base_type is GeneratorObject or base_type is CoroutineObject
                ) and field_name == (
                    "cr_frame"
                    if base_type is CoroutineObject
                    else "ag_frame" if base_obj.func_obj.ir.is_async else "gi_frame"
                ):
                    frame_scope = state.obj_scope.get(base_obj)
                    if frame_scope is not None:
                        frame = BuiltinInstanceObject(
                            frame_scope.context,
                            AllocSite.synthetic(
                                AllocKind.OBJECT, ("frame", stable_token(base_obj))
                            ),
                            "frame",
                        )
                        state.obj_scope[frame] = frame_scope
                        self.solver.handle_new_points_to(
                            target_var, scope, singleton(frame, arena=arena)
                        )
                        continue
                elif (
                    base_type is BuiltinInstanceObject
                    and base_obj.builtin_type == "frame"
                    and field_name in {"f_locals", "f_globals"}
                    and self.builtin_manager is not None
                ):
                    frame_scope = state.obj_scope.get(base_obj)
                    if frame_scope is not None:
                        handler = self.builtin_manager.get_handler()
                        namespace = (
                            handler.module_namespace(frame_scope.module)
                            if field_name == "f_globals" or frame_scope is frame_scope.module
                            else handler.frame_namespace(base_obj, frame_scope)
                        )
                        self.solver.handle_new_points_to(
                            target_var,
                            scope,
                            singleton(namespace, arena=arena),
                        )
                        continue
                builtin_type = exact_builtin_types.get(base_type)
                if builtin_type is None:
                    if base_type is BuiltinInstanceObject:
                        builtin_type = base_obj.builtin_type
                    elif base_type is InstanceObject:
                        builtin_type = state.builtin_base_name(base_obj.class_obj)
                        if builtin_type is None:
                            state.dependencies.subscribe(
                                ("load-builtin-base", scope, context, c, base_obj),
                                (("class-variants", base_obj.class_obj),),
                                lambda _s=self, scope=scope, context=context, c=c, base_obj=base_obj: (
                                    _s._apply_load(
                                        scope,
                                        _s.state.get_variable(scope, context, c.base),
                                        c,
                                        PointsToSet.singleton(base_obj, arena=_s.state.arena),
                                    )
                                    if _s.state.builtin_base_name(base_obj.class_obj) is not None
                                    else None
                                ),
                            )
                    elif base_type is ConstantObject:
                        cval = base_obj.value
                        ctype = type(cval)
                        if ctype is str:
                            builtin_type = "str"
                        elif ctype is bytes:
                            builtin_type = "bytes"
                        elif ctype is bool:
                            builtin_type = "bool"
                        elif ctype is int:
                            builtin_type = "int"
                        elif ctype is float:
                            builtin_type = "float"
                        elif isinstance(cval, bool):
                            builtin_type = "bool"
                        elif isinstance(cval, int):
                            builtin_type = "int"
                        elif isinstance(cval, float):
                            builtin_type = "float"
                        elif isinstance(cval, bytes):
                            builtin_type = "bytes"
                        elif isinstance(cval, str):
                            builtin_type = "str"
                    elif base_type is BuiltinFunctionObject:
                        fn_name = base_obj.function_name
                        if field_name == "__call__" and fn_name != "type":
                            worklist_add(
                                (
                                    scope,
                                    NormalNode(target_var),
                                    singleton(base_obj, arena),
                                )
                            )
                            continue
                        if (
                            (
                                fn_name in builtin_type_names
                                and field_name in _BUILTIN_LIFECYCLE_ATTRS
                            )
                            or (fn_name == "type" and field_name == "__call__")
                            or (fn_name in _CONTAINER_GETITEM_TYPES and field_name == "__getitem__")
                            or (
                                fn_name in _TYPE_OR_OBJECT and field_name in _OBJECT_TYPE_HOOK_ATTRS
                            )
                            or (fn_name == "dict" and field_name in _DICT_CLASS_ATTRS)
                            or (
                                fn_name in method_bases
                                and field_name in get_builtin_methods(fn_name)
                            )
                        ):
                            resolved_method_name = (
                                "__class_getitem__"
                                if field_name == "__getitem__" and fn_name == "type"
                                else field_name
                            )
                            method_obj = BuiltinMethodObject(
                                context=context,
                                alloc_site=AllocSite(
                                    stmt=f"<builtin_method:{resolved_method_name}>",
                                    kind=AllocKind.BUILTIN,
                                ),
                                method_name=resolved_method_name,
                                receiver=base_obj,
                                receiver_var=c.base,
                            )
                            worklist_add(
                                (
                                    scope,
                                    NormalNode(target_var),
                                    singleton(method_obj, arena),
                                )
                            )
                            continue
                    elif base_type is BuiltinClassObject:
                        bc_name = base_obj.builtin_name
                        if field_name == "__call__" and bc_name != "type":
                            worklist_add(
                                (
                                    scope,
                                    NormalNode(target_var),
                                    singleton(base_obj, arena),
                                )
                            )
                            continue
                        if (
                            (
                                bc_name in _TYPE_OR_OBJECT
                                and field_name in _BUILTIN_CLASS_OBJ_TYPE_ATTRS
                            )
                            or (bc_name == "type" and field_name in _BUILTIN_CLASS_TYPE_ATTRS)
                            or (
                                bc_name in method_or_exc_names
                                and (
                                    field_name in _BUILTIN_LIFECYCLE_ATTRS
                                    or (
                                        bc_name in method_bases
                                        and field_name in get_builtin_methods(bc_name)
                                    )
                                )
                            )
                        ):
                            method_obj = BuiltinMethodObject(
                                context=context,
                                alloc_site=AllocSite(
                                    stmt=f"<builtin_method:{field_name}>",
                                    kind=AllocKind.BUILTIN,
                                ),
                                method_name=field_name,
                                receiver=base_obj,
                                receiver_var=c.base,
                            )
                            worklist_add(
                                (
                                    scope,
                                    NormalNode(target_var),
                                    singleton(method_obj, arena),
                                )
                            )
                            continue
                    elif field_name == "__call__" and base_type is BuiltinMethodObject:
                        worklist_add(
                            (
                                scope,
                                NormalNode(target_var),
                                singleton(base_obj, arena),
                            )
                        )
                        continue
                    elif base_obj.alloc_site.site_name in BUILTIN_EXCEPTION_NAMES:
                        builtin_type = base_obj.alloc_site.site_name
                    elif base_type is GeneratorObject:
                        builtin_type = (
                            "async_generator" if base_obj.func_obj.ir.is_async else "generator"
                        )
                    elif base_type is CoroutineObject or (
                        base_obj.alloc_site.kind is AllocKind.COROUTINE
                    ):
                        builtin_type = "generator"
                    elif base_obj.alloc_site.kind in _ALLOC_KIND_NUMERIC_TYPES:
                        # Numeric results (``len(x)``, ``3``, ``2.5``, ``True``)
                        # must expose their arithmetic dunders; otherwise
                        # ``n - 1`` produced an empty points-to set.
                        builtin_type = _ALLOC_KIND_NUMERIC_TYPES[base_obj.alloc_site.kind]
                    elif base_obj.alloc_site.kind is AllocKind.STRING:
                        builtin_type = "str"
                    elif isinstance(base_obj, ListObject):
                        builtin_type = (
                            "bytearray" if isinstance(base_obj, ByteArrayObject) else "list"
                        )
                    elif isinstance(base_obj, SetObject):
                        builtin_type = (
                            "frozenset" if isinstance(base_obj, FrozenSetObject) else "set"
                        )

                if builtin_type:
                    builtin_methods = get_builtin_methods(builtin_type)
                    if field_name in builtin_methods:
                        method_alloc = AllocSite(
                            stmt=f"<builtin_method:{field_name}>",
                            kind=AllocKind.BUILTIN,
                        )
                        method_obj = BuiltinMethodObject(
                            context=context,
                            alloc_site=method_alloc,
                            method_name=field_name,
                            receiver=base_obj,
                            receiver_var=c.base,
                        )
                        worklist_add(
                            (
                                scope,
                                NormalNode(target_var),
                                singleton(method_obj, arena),
                            )
                        )
                        if base_type is not InstanceObject:
                            continue

                if self.processor.handle_field_read(
                    self.solver,
                    scope,
                    context,
                    base_obj,
                    field,
                    target_var,
                ):
                    continue
                if self.solver._custom_processor and self.handle_field_read(
                    self.solver,
                    scope,
                    context,
                    base_obj,
                    field,
                    target_var,
                ):
                    continue

            if base_type is MethodObject and is_attr_field:
                base_obj = default_owner(base_obj)
                register_dyn(scope, context, base_obj, target_var)
            field_access = raw_field(scope, context, base_obj, field)
            add_flow(field_access, target_var)

    def _apply_store(
        self, scope: "Scope", variable: "Ctx", c: "StoreConstraint", pts: "PointsToSet"
    ):
        """Apply store constraint: base.field = source or base[index] = source."""
        context = scope.context
        source_var = self.state.get_variable(scope, context, c.source)

        record_events = self._record_semantic_events
        for base_obj in pts:
            if record_events:
                self.state.record_semantic_event(
                    PointerEvent(PointerEventKind.STORE, scope, context, c, base_obj)
                )
            if (
                isinstance(base_obj, ModuleObject)
                and c.field
                and c.field.kind == FieldKind.ATTRIBUTE
            ):
                module_scope = self.state.get_internal_scope(base_obj)
                if module_scope is not None:
                    if c.field == self._DYNAMIC_ATTR_FIELD:
                        if self.builtin_manager is not None:
                            self.builtin_manager.get_handler().module_namespace(module_scope)
                        self.state._add_var_points_flow(
                            source_var,
                            self.state.activate_dynamic_attr_writer(scope, context, base_obj),
                        )
                        continue
                    module_var = self.state.get_variable(
                        module_scope,
                        module_scope.context,
                        Variable(name=c.field.name, kind=VariableKind.GLOBAL),
                    )
                    self.state._add_var_points_flow(source_var, module_var)
                    self.state.register_named_attr_writer(base_obj, module_var)
                    if self.builtin_manager is not None:
                        handler = self.builtin_manager.get_handler()
                        namespace = handler.module_namespace(module_scope)
                        handler.publish_module_key(module_scope, namespace, c.field.name)
                    continue
            if isinstance(base_obj, DictViewObject):
                view_field = self._dict_view_field(c.field)
                if view_field == self._DYNAMIC_ATTR_FIELD:
                    field_access = self.state.activate_dynamic_attr_writer(
                        scope, context, base_obj.instance
                    )
                else:
                    field_access = self.state.raw_field(
                        scope, context, base_obj.instance, view_field
                    )
                    if (
                        view_field.kind is FieldKind.ATTRIBUTE
                        and isinstance(view_field.name, str)
                        and not is_dunder_name(view_field.name)
                    ):
                        self.state.register_named_attr_writer(base_obj.instance, field_access)
                self.state._add_var_points_flow(source_var, field_access)
                continue
            if c.field == self._DYNAMIC_ATTR_FIELD:
                field_access = self.state.activate_dynamic_attr_writer(scope, context, base_obj)
                if isinstance(base_obj, MethodObject):
                    owner = default_owner(base_obj)
                    if owner != base_obj:
                        self.state._add_var_points_flow(
                            source_var,
                            self.state.activate_dynamic_attr_writer(scope, context, owner),
                        )
            elif isinstance(base_obj, FunctionObject) and c.field.kind is FieldKind.ATTRIBUTE:
                owner = default_owner(base_obj)
                field_access = self.state.raw_field(scope, context, owner, c.field)
                if not is_dunder_name(c.field.name) and not c.field.name.startswith("$"):
                    self.state.register_named_attr_writer(owner, field_access)
            else:
                field_access = self.state.raw_field(scope, context, base_obj, c.field)
            self.state._add_var_points_flow(source_var, field_access)
            if c.field == elem_only():
                # Preserve the soundness invariant ``elem_only ⊆ elem`` so
                # switching between precise (elem_only) and generic (elem)
                # container loads is always worklist-order invariant.
                self.state._add_var_points_flow(
                    source_var, self.state.raw_field(scope, context, base_obj, elem())
                )
            if (isinstance(base_obj, DictObject) and c.field == dict_keys()) or (
                isinstance(base_obj, SetObject) and c.field == elem()
            ):
                self._watch_hashable_store(scope, context, c, source_var, base_obj)

    def _dispatch_hashable_store(
        self,
        scope: "Scope",
        c: "StoreConstraint",
        container: AbstractObject,
        obj: AbstractObject,
    ) -> None:
        if self.builtin_manager is not None:
            self.builtin_manager.get_handler().watch_key_comparisons(scope, container)
        self.solver.special_methods.probe(scope, obj, c.source, "__hash__", c.site)

    def _watch_hashable_store(
        self,
        scope: "Scope",
        context: "AbstractContext",
        c: "StoreConstraint",
        source_ctx: "Ctx",
        container: AbstractObject,
    ) -> None:
        """Invoke user-defined ``__hash__`` when instances are used as dict keys or set elements."""
        dep_key = ("hashable-store", scope, context, c, container)
        if dep_key in self.state.dependencies._dependencies:
            return
        self.state.on_each_object(
            dep_key,
            source_ctx,
            lambda obj, _s=self, _sc=scope, _c=c, _ct=container: _s._dispatch_hashable_store(
                _sc, _c, _ct, obj
            ),
            obj_types=InstanceObject,
            immediate=True,
        )
