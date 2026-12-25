"""Semantic propagator abstractions and composer for the minimal PointerSolver kernel."""

from __future__ import annotations

from typing import Any, List, Optional, TYPE_CHECKING

from ..processor.compose_processor import ComposeProcessor
from ..processor.processor import Processor

if TYPE_CHECKING:
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

__all__ = [
    "SemanticPropagator",
    "PropagatorChain",
    "build_default_propagators",
]


class SemanticPropagator(Processor):
    """Cohesive Python-semantics propagator attached to a ``PointerSolver`` kernel."""

    domain: str = "generic"

    _SOLVER_ATTRS: tuple[str, ...] = (
        "state",
        "config",
        "context_selector",
        "class_hierarchy",
        "builtin_manager",
        "ir_translator",
        "variable_factory",
        "processor",
        "_unknown_tracker",
        "_debug_monitor",
        "_summarized_constraints",
        "_module_objects",
        "BUILTIN_FUNCTIONS",
        "_DYNAMIC_ATTR_FIELD",
        "_dead_guarded_vars",
        "_guard_target_sources",
        "_module_path_lists",
        "_module_for_path_list",
        "_dispatched_class_factories",
        "_class_original_bases",
        "_class_namespaces",
        "_class_name_variables",
        "_class_object_variables",
        "_installed_class_variant_hooks",
        "_installed_class_owner_hooks",
        "_published_type_new",
        "_scheduled_optional_calls",
        "_installed_slot_descriptors",
        "_dynamic_type_irs",
        "_dynamic_type_classes",
        "_expanded_dynamic_code",
        "_compiled_code_sources",
        "_sys_modules_watched",
        "_pending_sys_modules_subs",
        "_enum_members_installed",
        "_enum_bound_classes",
        "_opaque_isinstance_classes",
        "_enum_member_names",
        "_dataclass_field_names",
    )
    _SOLVER_ATTR_SET: frozenset[str] = frozenset(
        _SOLVER_ATTRS + ("attributes", "classes", "containers", "calls", "dynamic")
    )

    def __init__(self) -> None:
        self._solver: Optional["PointerSolver"] = None

    def attach(self, solver: "PointerSolver") -> None:
        """Bind this propagator to its owning ``PointerSolver`` kernel."""
        d = self.__dict__
        d["_solver"] = solver
        d["solver"] = solver
        for name in self._SOLVER_ATTRS:
            if hasattr(solver, name):
                d[name] = getattr(solver, name)
        chain = getattr(solver, "_kernel_chain", None)
        if chain is not None:
            d["attributes"] = chain.attributes
            d["classes"] = chain.classes
            d["containers"] = chain.containers
            d["calls"] = chain.calls
            d["dynamic"] = chain.dynamic
        d["_record_semantic_events"] = bool(
            getattr(getattr(solver, "config", None), "record_semantic_events", True)
        )

    def on_fixpoint_complete(self, solver: "PointerSolver") -> None:
        """Run optional post-fixpoint checks once the solver worklist drains."""
        pass

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Optional["Scope"],
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        """Handle registration of a new constraint with explicit defining ``context``."""
        return False

    def __getattr__(self, name: str) -> Any:
        if name == "solver" or name in self._SOLVER_ATTR_SET:
            solver = self.__dict__.get("_solver")
            if solver is None:
                raise RuntimeError(f"{type(self).__name__} is not attached to a PointerSolver")
            return getattr(solver, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def add_constraint(
        self, scope: "Scope", context: "AbstractContext", constraint: "Constraint"
    ) -> None:
        self.solver.add_constraint(scope, context, constraint)

    def schedule_fallback(self, key: Any, callback: Any, *, stratum: int = 1) -> bool:
        return self.solver.schedule_fallback(key, callback, stratum=stratum)

    def mark_semantic_incomplete(self, **kwargs: Any) -> None:
        self.solver.mark_semantic_incomplete(**kwargs)

    def materialize_module(
        self, scope: "Scope", context: "AbstractContext", module_ir: Any, alloc_site: Any
    ):
        return self.solver.materialize_module(scope, context, module_ir, alloc_site)


class PropagatorChain(ComposeProcessor):
    """Compose the five cohesive semantic propagators into an ordered kernel hook chain."""

    def __init__(
        self,
        *,
        calls: Any,
        attributes: Any,
        classes: Any,
        containers: Any,
        dynamic: Any,
    ) -> None:
        self.calls = calls
        self.attributes = attributes
        self.classes = classes
        self.containers = containers
        self.dynamic = dynamic
        self.semantic_propagators: tuple[SemanticPropagator, ...] = (
            calls,
            attributes,
            classes,
            containers,
            dynamic,
        )
        # Keep dispatch precedence identical to PythonCallService / Generator /
        # AttributeResolver / BaseResolution / Container / SuperResolve.
        ordered: List[Processor] = [
            calls,
            attributes,
            classes,
            containers,
            dynamic,
        ]
        self._constraint_dispatch = self._build_constraint_dispatch()
        super().__init__(ordered)

    def _build_constraint_dispatch(self) -> Optional[dict[type, Any]]:
        from ..constraints import (
            AllocConstraint,
            AttrDeleteConstraint,
            AttrReadConstraint,
            AttrWriteConstraint,
            AwaitConstraint,
            BaseResolutionConstraint,
            CallConstraint,
            ContainerPreciseConstraint,
            CopyConstraint,
            GuardNarrowConstraint,
            InheritanceConstraint,
            LoadConstraint,
            LoadSubscrConstraint,
            RaiseConstraint,
            StoreConstraint,
            StoreSubscrConstraint,
            SuperResolveConstraint,
        )
        from .attributes import AttributeAndDescriptorPropagator
        from .calls import CallAndCoroutinePropagator
        from .classes import ClassAndMetaclassPropagator
        from .containers import ContainerAndSlicePropagator
        from .dynamic import DynamicAndSuperPropagator

        expected = (
            (self.calls, CallAndCoroutinePropagator),
            (self.attributes, AttributeAndDescriptorPropagator),
            (self.classes, ClassAndMetaclassPropagator),
            (self.containers, ContainerAndSlicePropagator),
            (self.dynamic, DynamicAndSuperPropagator),
        )
        if not all(type(prop) is cls for prop, cls in expected):
            return None
        calls_fn = self.calls.on_new_constraint
        attrs_fn = self.attributes.on_new_constraint
        classes_fn = self.classes.on_new_constraint
        containers_fn = self.containers.on_new_constraint
        dynamic_fn = self.dynamic.on_new_constraint
        return {
            RaiseConstraint: calls_fn,
            AwaitConstraint: calls_fn,
            CallConstraint: calls_fn,
            AttrReadConstraint: attrs_fn,
            AttrWriteConstraint: attrs_fn,
            AttrDeleteConstraint: attrs_fn,
            LoadConstraint: attrs_fn,
            StoreConstraint: attrs_fn,
            BaseResolutionConstraint: classes_fn,
            InheritanceConstraint: classes_fn,
            ContainerPreciseConstraint: containers_fn,
            LoadSubscrConstraint: containers_fn,
            StoreSubscrConstraint: containers_fn,
            SuperResolveConstraint: dynamic_fn,
            CopyConstraint: None,
            AllocConstraint: None,
            GuardNarrowConstraint: None,
        }

    def attach(self, solver: "PointerSolver") -> None:
        for prop in self.semantic_propagators:
            prop.attach(solver)

    def on_fixpoint_complete(self, solver: "PointerSolver") -> None:
        for prop in self.semantic_propagators:
            prop.on_fixpoint_complete(solver)

    def dispatch_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Optional["Scope"],
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        dispatch = self._constraint_dispatch
        if dispatch is not None:
            ctype = type(constraint)
            if ctype in dispatch:
                handler = dispatch[ctype]
                if handler is None:
                    return False
                return handler(solver, scope, context, constraint)
        for prop in self.semantic_propagators:
            if prop.on_new_constraint(solver, scope, context, constraint):
                return True
        return False


def build_default_propagators(*, index_sensitive: bool = True) -> PropagatorChain:
    """Construct the default five-propagator semantic suite for ``PointerSolver``."""
    from .attributes import AttributeAndDescriptorPropagator
    from .calls import CallAndCoroutinePropagator
    from .classes import ClassAndMetaclassPropagator
    from .containers import ContainerAndSlicePropagator
    from .dynamic import DynamicAndSuperPropagator

    return PropagatorChain(
        calls=CallAndCoroutinePropagator(),
        attributes=AttributeAndDescriptorPropagator(),
        classes=ClassAndMetaclassPropagator(),
        containers=ContainerAndSlicePropagator(index_sensitive=index_sensitive),
        dynamic=DynamicAndSuperPropagator(),
    )
