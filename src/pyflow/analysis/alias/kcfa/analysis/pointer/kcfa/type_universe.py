"""Operations over user, builtin, native, and opaque abstract types."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Set, Tuple

from .object import (
    AbstractObject,
    AllocKind,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ByteArrayObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    DictObject,
    DictViewObject,
    FrozenSetObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    MethodObject,
    ModuleObject,
    NativeObject,
    ObjectFactory,
    SetObject,
    TupleObject,
)
from .type_ref import TypeRef, TypeRefKind
from .builtin_types import BUILTIN_EXCEPTION_NAMES
from .stable_key import stable_token

if TYPE_CHECKING:
    from .heap_model import Field
    from .points_to_set import PointsToSet
    from .state import PointerAnalysisState


class TypeUniverse:
    """Single abstraction boundary for type-like semantic operations."""

    _BUILTIN_TYPE_NAMES = {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "int",
        "list",
        "map",
        "memoryview",
        "object",
        "range",
        "reversed",
        "set",
        "slice",
        "str",
        "tuple",
        "type",
        "zip",
        "BaseException",
        "Exception",
        "AssertionError",
        "AttributeError",
        "FileNotFoundError",
        "ImportError",
        "IndexError",
        "KeyError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
    } | BUILTIN_EXCEPTION_NAMES

    def __init__(self, state: "PointerAnalysisState") -> None:
        self._state = state
        self._user_ref_cache: Dict[ClassObject, TypeRef] = {}
        self._user_mro_cache: Dict[ClassObject, Tuple[TypeRef, ...]] = {}
        self._builtin_mro_cache: Dict[str, Tuple[TypeRef, ...]] = {}
        self._ref_token_cache: Dict[TypeRef, str] = {}
        self._mro_sort_key_cache: Dict[Tuple[TypeRef, ...], Tuple[str, ...]] = {}
        self._variant_sort_key_cache: Dict[object, Tuple[Tuple[str, ...], str]] = {}
        self._object_ref = TypeRef.builtin("object")

    def ref_token(self, type_ref: TypeRef) -> str:
        cached = self._ref_token_cache.get(type_ref)
        if cached is None:
            cached = stable_token(type_ref)
            self._ref_token_cache[type_ref] = cached
        return cached

    def mro_sort_key(self, mro: Tuple[TypeRef, ...]) -> Tuple[str, ...]:
        cached = self._mro_sort_key_cache.get(mro)
        if cached is None:
            cached = tuple(self.ref_token(r) for r in mro)
            self._mro_sort_key_cache[mro] = cached
        return cached

    def variant_sort_key(self, variant) -> Tuple[Tuple[str, ...], str]:
        cached = self._variant_sort_key_cache.get(variant)
        if cached is None:
            cached = (self.mro_sort_key(variant.mro), self.ref_token(variant.metaclass))
            self._variant_sort_key_cache[variant] = cached
        return cached

    @classmethod
    def runtime_builtin_class(cls, obj: AbstractObject, context):
        """Return the same callable identity that a builtin name resolves to."""
        if isinstance(obj, BuiltinInstanceObject):
            name = obj.builtin_type
        elif isinstance(obj, ConstantObject):
            name = type(obj.value).__name__
        elif isinstance(obj, BuiltinFunctionObject):
            name = (
                "type"
                if obj.function_name in cls._BUILTIN_TYPE_NAMES
                else "builtin_function_or_method"
            )
        elif isinstance(obj, BuiltinClassObject):
            name = "type"
        elif isinstance(obj, BuiltinMethodObject):
            name = "builtin_function_or_method"
        elif isinstance(obj, MethodObject):
            name = "method"
        elif isinstance(obj, FunctionObject):
            name = "function"
        elif isinstance(obj, GeneratorObject):
            name = "async_generator" if obj.func_obj.ir.is_async else "generator"
        elif isinstance(obj, CoroutineObject):
            name = "coroutine"
        elif isinstance(obj, ModuleObject):
            name = "module"
        elif isinstance(obj, ListObject):
            name = "bytearray" if isinstance(obj, ByteArrayObject) else "list"
        elif isinstance(obj, (DictObject, DictViewObject)):
            name = "dict"
        elif isinstance(obj, TupleObject):
            name = "tuple"
        elif isinstance(obj, SetObject):
            name = "frozenset" if isinstance(obj, FrozenSetObject) else "set"
        else:
            name = {
                AllocKind.STRING: "str",
                AllocKind.INTEGER: "int",
                AllocKind.FLOAT: "float",
                AllocKind.BOOLEAN: "bool",
            }.get(obj.kind)
        if name is None:
            return None
        if name in cls._BUILTIN_TYPE_NAMES:
            return ObjectFactory.create_builtin_function(name, context)
        return ObjectFactory.create_builtin_class(name, context)

    def ref(self, obj: AbstractObject) -> TypeRef:
        if isinstance(obj, ClassObject):
            cached = self._user_ref_cache.get(obj)
            if cached is None:
                cached = TypeRef.user(obj)
                self._user_ref_cache[obj] = cached
            return cached
        if isinstance(obj, BuiltinClassObject):
            return TypeRef.builtin(obj.builtin_name, obj)
        if isinstance(obj, BuiltinFunctionObject):
            if obj.function_name in self._BUILTIN_TYPE_NAMES:
                return TypeRef.builtin(obj.function_name, obj)
            return TypeRef.opaque(obj.function_name, obj)
        if isinstance(obj, NativeObject):
            return TypeRef.native(obj, obj.access_path)
        return TypeRef.opaque(str(obj), obj)

    def instance_type(self, obj: AbstractObject) -> TypeRef:
        """Return the MRO-bearing type used to look up attributes on ``obj``."""
        if isinstance(obj, InstanceObject):
            return TypeRef.user(obj.class_obj)
        if isinstance(obj, ClassObject):
            # A class supplied as super's second argument contributes its own
            # class hierarchy, not the hierarchy of its metaclass.
            return TypeRef.user(obj)
        if isinstance(obj, BuiltinInstanceObject):
            return TypeRef.builtin(obj.builtin_type)
        return TypeRef.opaque(f"type({obj})", obj)

    def mro(self, type_ref: TypeRef) -> Tuple[TypeRef, ...]:
        if type_ref.kind is TypeRefKind.USER and isinstance(type_ref.target, ClassObject):
            target = type_ref.target
            cached = self._user_mro_cache.get(target)
            if cached is not None:
                return cached
            variants = self._state.classes.variants(target)
            if variants:
                # Callers needing alternative-sensitive behavior iterate the
                # variants directly.  This merged view remains conservative and
                # deterministic across PYTHONHASHSEED values.
                if len(variants) == 1:
                    result = next(iter(variants)).mro
                else:
                    ordered_variants = sorted(variants, key=self.variant_sort_key)
                    refs = []
                    for variant in ordered_variants:
                        refs.extend(variant.mro)
                    result = tuple(dict.fromkeys(refs))
                self._user_mro_cache[target] = result
                return result
            hierarchy = self._state.class_hierarchy
            if hierarchy is not None:
                try:
                    return tuple(TypeRef.user(obj) for obj in hierarchy.get_mro(target))
                except Exception:
                    pass
            return (type_ref,)
        if type_ref.kind is TypeRefKind.BUILTIN:
            name = type_ref.name
            if type_ref.target is None:
                cached = self._builtin_mro_cache.get(name)
                if cached is not None:
                    return cached
            result = (type_ref,) if name == "object" else (type_ref, self._object_ref)
            if type_ref.target is None:
                self._builtin_mro_cache[name] = result
            return result
        return (type_ref,)

    def c3_mro_for_bases(
        self,
        bases: Tuple[TypeRef, ...],
        parent_mros: Optional[Tuple[Tuple[TypeRef, ...], ...]] = None,
    ) -> Tuple[TypeRef, ...]:
        """Compute the C3 tail for a concrete sequence of type references."""
        from .class_hierarchy import MROError

        sequences = [
            seq
            for seq in (
                parent_mros if parent_mros is not None else (self.mro(base) for base in bases)
            )
            if seq
        ]
        if bases:
            sequences.append(bases)
        if not sequences:
            return ()
        n_seqs = len(sequences)
        positions = [0] * n_seqs
        lengths = [len(seq) for seq in sequences]
        tail_counts: Dict[TypeRef, int] = {}
        for seq_idx, seq in enumerate(sequences):
            seq_len = lengths[seq_idx]
            for i in range(1, seq_len):
                item = seq[i]
                tail_counts[item] = tail_counts.get(item, 0) + 1
        result = []
        active = list(range(n_seqs))
        while active:
            candidate = None
            for idx in active:
                head = sequences[idx][positions[idx]]
                if tail_counts.get(head, 0) == 0:
                    candidate = head
                    break
            if candidate is None:
                raise MROError("inconsistent abstract C3 linearization")
            result.append(candidate)
            next_active = []
            for idx in active:
                pos = positions[idx]
                seq = sequences[idx]
                if seq[pos] == candidate:
                    pos += 1
                    if pos < lengths[idx]:
                        positions[idx] = pos
                        new_head = seq[pos]
                        tail_counts[new_head] -= 1
                        next_active.append(idx)
                else:
                    next_active.append(idx)
            active = next_active
        return tuple(result)

    def metaclass(
        self, type_ref: TypeRef, seen: Optional[Set[ClassObject]] = None
    ) -> Tuple[TypeRef, ...]:
        if type_ref.kind is TypeRefKind.USER and isinstance(type_ref.target, ClassObject):
            variants = self._state.classes.variants(type_ref.target)
            if variants:
                if len(variants) == 1:
                    return (next(iter(variants)).metaclass,)
                ordered_variants = sorted(variants, key=self.variant_sort_key)
                return tuple(dict.fromkeys(v.metaclass for v in ordered_variants))
            return self._state.classes.metaclass_refs_for_class(type_ref.target, seen)
        if type_ref.kind is TypeRefKind.BUILTIN:
            return (TypeRef.builtin("type"),)
        return (TypeRef.opaque("unknown-metaclass"),)

    def raw_member(self, type_ref: TypeRef, field: "Field") -> "PointsToSet":
        if type_ref.target is None:
            from .points_to_set import PointsToSet

            return PointsToSet.empty(self._state.arena)
        return self._state.raw_field_points_to(type_ref.target, field)

    def is_subtype(self, candidate: TypeRef, expected: TypeRef) -> bool:
        return expected in self.mro(candidate)

    @staticmethod
    def is_subclassable(type_ref: TypeRef) -> Optional[bool]:
        if type_ref.kind in (TypeRefKind.USER, TypeRefKind.BUILTIN):
            return True
        if type_ref.kind is TypeRefKind.OPAQUE:
            return None
        return False
