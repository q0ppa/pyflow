"""Bitset-backed points-to sets with analysis-local object interning.

Python integers provide a compact and fast bitset representation, but the bits
only have meaning relative to the object table that assigned them.  Earlier
versions kept that table in a module global and reset it before every run.  Two
overlapping analyses could therefore reinterpret each other's points-to sets.

``AnalysisArena`` makes the ownership explicit.  A normal analysis owns one
arena through :class:`PointerAnalysisState`; standalone sets created by tests or
clients can still be combined because operations transparently rebase the
right-hand operand into the left-hand arena.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .object import AbstractObject, ClassObject, InstanceObject, MethodObject

__all__ = ["AnalysisArena", "PointsToSet"]


_FUNCTION_OBJECT_TYPE = None
_METHOD_OBJECT_TYPE = None
_ARENA_OBJECT_TYPES = None


def _get_function_object_type():
    global _FUNCTION_OBJECT_TYPE
    if _FUNCTION_OBJECT_TYPE is None:
        from .object import FunctionObject

        _FUNCTION_OBJECT_TYPE = FunctionObject
    return _FUNCTION_OBJECT_TYPE


def _get_method_object_type():
    global _METHOD_OBJECT_TYPE
    if _METHOD_OBJECT_TYPE is None:
        from .object import MethodObject

        _METHOD_OBJECT_TYPE = MethodObject
    return _METHOD_OBJECT_TYPE


def _get_arena_object_types():
    global _ARENA_OBJECT_TYPES
    if _ARENA_OBJECT_TYPES is None:
        from .object import (
            BuiltinClassObject,
            BuiltinFunctionObject,
            BuiltinMethodObject,
            ClassObject,
            FunctionObject,
            MethodObject,
            SuperObject,
            summarize_object,
        )

        _ARENA_OBJECT_TYPES = (
            FunctionObject,
            MethodObject,
            SuperObject,
            (
                FunctionObject,
                MethodObject,
                ClassObject,
                BuiltinFunctionObject,
                BuiltinMethodObject,
                BuiltinClassObject,
            ),
            summarize_object,
        )
    return _ARENA_OBJECT_TYPES


class AnalysisArena:
    """Analysis-local interner assigning dense bit positions to objects.

    The mapping is intentionally owned by a single analysis state.  Dense IDs
    are an implementation detail; semantic identity remains the immutable
    ``AbstractObject`` value, so rebasing between arenas is lossless.
    """

    def __init__(self) -> None:
        self._obj_to_id: Dict["AbstractObject", int] = {}
        self._id_to_obj: List["AbstractObject"] = []
        self._summarized_ids: List[int] = []
        self._singletons: List[Optional["PointsToSet"]] = []
        # Bitset of interned function/method objects.  Method rebinding checks
        # this before scanning a points-to set, which keeps class lookups cheap
        # on large programs where most objects are not callables.
        self.callable_mask = 0
        self.super_mask = 0
        self.callable_target_mask = 0
        self._classmethod_mask = 0
        self._instancemethod_mask = 0
        self._summary_self_mask = 0

    def intern(self, obj: "AbstractObject") -> int:
        existing = self._obj_to_id.get(obj)
        if existing is not None:
            return existing
        object_id = len(self._id_to_obj)
        self._obj_to_id[obj] = object_id
        self._id_to_obj.append(obj)
        self._summarized_ids.append(-1)
        self._singletons.append(None)
        bit = 1 << object_id
        func_t, method_t, super_t, callable_targets, _summarize = _get_arena_object_types()
        if isinstance(obj, func_t):
            self.callable_mask |= bit
        if isinstance(obj, method_t):
            if obj.instance_obj is None:
                self.callable_mask |= bit
            if obj.alloc_site.stmt.is_class_method:
                self._classmethod_mask |= bit
            else:
                self._instancemethod_mask |= bit
        if isinstance(obj, super_t):
            self.super_mask |= bit
        if isinstance(obj, callable_targets):
            self.callable_target_mask |= bit
        return object_id

    def summarize(self, pts: "PointsToSet") -> "PointsToSet":
        """Summarize every object in ``pts`` using cached arena bitmasks."""
        if pts.is_empty():
            return PointsToSet.empty(self)
        if pts.arena is not self:
            pts = pts.rebase(self)
        self_mask = self._summary_self_mask
        total_mask = pts.objs_mask | pts.classmethods_mask | pts.instancemethods_mask
        todo_mask = total_mask & ~self_mask
        if todo_mask == 0:
            return pts
        new_objs = pts.objs_mask & self_mask
        new_cm = pts.classmethods_mask & self_mask
        new_im = pts.instancemethods_mask & self_mask
        summarized_ids = self._summarized_ids
        id_to_obj = self._id_to_obj
        summarize_object = _get_arena_object_types()[4]
        cm_mask = self._classmethod_mask
        im_mask = self._instancemethod_mask
        mask = todo_mask
        while mask:
            least = mask & -mask
            object_id = least.bit_length() - 1
            mask ^= least
            sum_id = summarized_ids[object_id]
            if sum_id < 0:
                obj = id_to_obj[object_id]
                sum_obj = summarize_object(obj)
                if sum_obj is obj:
                    sum_id = object_id
                else:
                    sum_id = self.intern(sum_obj)
                    # refresh local bindings in case intern appended to list
                    summarized_ids = self._summarized_ids
                    id_to_obj = self._id_to_obj
                    cm_mask = self._classmethod_mask
                    im_mask = self._instancemethod_mask
                summarized_ids[object_id] = sum_id
                summarized_ids[sum_id] = sum_id
                self._summary_self_mask |= 1 << sum_id
            sum_bit = 1 << sum_id
            if cm_mask & sum_bit:
                new_cm |= sum_bit
            elif im_mask & sum_bit:
                new_im |= sum_bit
            else:
                new_objs |= sum_bit
        if (
            new_objs == pts.objs_mask
            and new_cm == pts.classmethods_mask
            and new_im == pts.instancemethods_mask
        ):
            return pts
        return _make_pts(new_objs, new_cm, new_im, self)

    def object_at(self, object_id: int) -> "AbstractObject":
        return self._id_to_obj[object_id]

    def lookup(self, obj: "AbstractObject") -> Optional[int]:
        return self._obj_to_id.get(obj)

    def __len__(self) -> int:
        return len(self._id_to_obj)


def _popcount(value: int) -> int:
    return value.bit_count()


def _iter_bits(mask: int) -> Iterator[int]:
    while mask:
        least_bit = mask & -mask
        yield least_bit.bit_length() - 1
        mask ^= least_bit


def _iter_masks(
    id_to_obj: List["AbstractObject"], cm_mask: int, im_mask: int, objs_mask: int
) -> Iterator["AbstractObject"]:
    mask = cm_mask
    while mask:
        least = mask & -mask
        yield id_to_obj[least.bit_length() - 1]
        mask ^= least
    mask = im_mask
    while mask:
        least = mask & -mask
        yield id_to_obj[least.bit_length() - 1]
        mask ^= least
    mask = objs_mask
    while mask:
        least = mask & -mask
        yield id_to_obj[least.bit_length() - 1]
        mask ^= least


_EMPTY_FROZENSET: FrozenSet[Any] = frozenset()


def _frozenset_for_mask(id_to_obj: List["AbstractObject"], mask: int) -> FrozenSet[Any]:
    if not mask:
        return _EMPTY_FROZENSET
    if (mask & (mask - 1)) == 0:
        return frozenset((id_to_obj[mask.bit_length() - 1],))
    items = []
    append = items.append
    while mask:
        least = mask & -mask
        append(id_to_obj[least.bit_length() - 1])
        mask ^= least
    return frozenset(items)


@dataclass(frozen=True, repr=False, eq=False, slots=True)
class PointsToSet:
    """Immutable bitset-backed set of abstract objects.

    Empty sets may be arena-neutral.  Every non-empty set has an arena, and all
    operations preserve or explicitly convert arena ownership.
    """

    objs_mask: int
    classmethods_mask: int
    instancemethods_mask: int
    arena: Optional[AnalysisArena] = None
    _iter_tuple: Optional[Tuple["AbstractObject", ...]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.is_empty() and self.arena is None:
            raise ValueError("a non-empty points-to set requires an AnalysisArena")

    @staticmethod
    def empty(arena: Optional[AnalysisArena] = None) -> "PointsToSet":
        if arena is None:
            return _EMPTY_PTS
        return _make_pts(0, 0, 0, arena)

    @staticmethod
    def singleton(
        obj: "AbstractObject",
        arena: Optional[AnalysisArena] = None,
    ) -> "PointsToSet":
        if arena is None:
            owner = AnalysisArena()
            object_id = owner.intern(obj)
            singletons = owner._singletons
        else:
            owner = arena
            object_id = owner._obj_to_id.get(obj)
            if object_id is None:
                object_id = owner.intern(obj)
                singletons = owner._singletons
            else:
                singletons = owner._singletons
                cached = singletons[object_id]
                if cached is not None:
                    return cached
        bit = 1 << object_id
        if owner._classmethod_mask & bit:
            pts = _make_pts(0, bit, 0, owner)
        elif owner._instancemethod_mask & bit:
            pts = _make_pts(0, 0, bit, owner)
        else:
            pts = _make_pts(bit, 0, 0, owner)
        singletons[object_id] = pts
        return pts

    @staticmethod
    def from_objects(
        objs: Iterable["AbstractObject"],
        arena: Optional[AnalysisArena] = None,
    ) -> "PointsToSet":
        owner = arena
        objs_mask = 0
        classmethods_mask = 0
        instancemethods_mask = 0
        if owner is not None:
            obj_to_id = owner._obj_to_id
            intern = owner.intern
            for obj in objs:
                oid = obj_to_id.get(obj)
                if oid is None:
                    oid = intern(obj)
                bit = 1 << oid
                if owner._classmethod_mask & bit:
                    classmethods_mask |= bit
                elif owner._instancemethod_mask & bit:
                    instancemethods_mask |= bit
                else:
                    objs_mask |= bit
        else:
            for obj in objs:
                if owner is None:
                    owner = AnalysisArena()
                bit = 1 << owner.intern(obj)
                if owner._classmethod_mask & bit:
                    classmethods_mask |= bit
                elif owner._instancemethod_mask & bit:
                    instancemethods_mask |= bit
                else:
                    objs_mask |= bit
        if not (objs_mask or classmethods_mask or instancemethods_mask):
            return PointsToSet.empty(owner)
        return _make_pts(
            objs_mask,
            classmethods_mask,
            instancemethods_mask,
            owner,
        )

    def rebase(self, arena: AnalysisArena) -> "PointsToSet":
        """Return an equivalent set whose bits belong to ``arena``."""
        if self.arena is arena:
            return self
        if self.is_empty():
            return PointsToSet.empty(arena)
        src_objs = self.arena._id_to_obj
        objs_mask = self.objs_mask
        cm_mask = self.classmethods_mask
        im_mask = self.instancemethods_mask
        # Fast path for singleton sets (the overwhelming majority of rebases).
        total_mask = objs_mask | cm_mask | im_mask
        if (total_mask & (total_mask - 1)) == 0:
            obj = src_objs[total_mask.bit_length() - 1]
            bit = 1 << arena.intern(obj)
            if objs_mask:
                return _make_pts(bit, 0, 0, arena)
            if cm_mask:
                return _make_pts(0, bit, 0, arena)
            return _make_pts(0, 0, bit, arena)
        new_objs = 0
        mask = objs_mask
        while mask:
            least = mask & -mask
            new_objs |= 1 << arena.intern(src_objs[least.bit_length() - 1])
            mask ^= least
        new_cm = 0
        mask = cm_mask
        while mask:
            least = mask & -mask
            new_cm |= 1 << arena.intern(src_objs[least.bit_length() - 1])
            mask ^= least
        new_im = 0
        mask = im_mask
        while mask:
            least = mask & -mask
            new_im |= 1 << arena.intern(src_objs[least.bit_length() - 1])
            mask ^= least
        return _make_pts(new_objs, new_cm, new_im, arena)

    def _common_arena(self, other: "PointsToSet") -> Optional[AnalysisArena]:
        if self.arena is not None:
            return self.arena
        return other.arena

    def _bind_plain_functions(
        self,
        class_obj: "ClassObject",
        instance_obj: Optional["InstanceObject"],
    ) -> int:
        """Bind plain functions stored through attribute assignment.

        ``A.m = f`` / ``a.m = f`` store a bare ``FunctionObject`` in the class
        (or instance) namespace rather than the ``MethodObject`` produced by a
        ``def`` in a class body.  Python still binds such functions on
        attribute access, so they must be rebound here; otherwise the call is
        dropped (arity check) or resolves to a stale method.
        """
        from .object import FunctionObject, MethodObject

        if self.objs_mask == 0 or self.arena is None:
            return self.objs_mask
        if not (self.objs_mask & self.arena.callable_mask):
            return self.objs_mask
        rebound = 0
        changed = False
        for object_id in _iter_bits(self.objs_mask):
            obj = self.arena.object_at(object_id)
            bound = obj
            if isinstance(obj, MethodObject):
                # Method objects can reach the plain-object mask through raw
                # pointer-flow joins.  Bind an unbound instance method to the
                # current receiver; never re-bind an already-bound method.
                if (
                    obj.instance_obj is None
                    and not getattr(obj.ir, "is_static_method", False)
                    and not getattr(obj.ir, "is_class_method", False)
                ):
                    if instance_obj is not None:
                        bound = obj.deliver_into(instance_obj)
                    elif obj.class_obj is not class_obj:
                        bound = obj.inherit_into(class_obj)
            elif isinstance(obj, FunctionObject):
                ir = getattr(obj, "ir", None)
                if not getattr(ir, "is_static_method", False):
                    holder = None if getattr(ir, "is_class_method", False) else instance_obj
                    bound = MethodObject(
                        obj.context,
                        obj.alloc_site,
                        obj.container_scope,
                        obj.ir,
                        class_obj,
                        holder,
                    )
            if bound is obj:
                rebound |= 1 << object_id
            else:
                rebound |= 1 << self.arena.intern(bound)
                changed = True
        return rebound if changed else self.objs_mask

    def inherit_to(self, new_cls: "ClassObject") -> "PointsToSet":
        new_objs = self._bind_plain_functions(new_cls, None)
        if (
            self.classmethods_mask == 0
            and self.instancemethods_mask == 0
            and new_objs == self.objs_mask
        ):
            return self
        assert self.arena is not None
        new_classmethods = 0
        new_instancemethods = 0
        for object_id in _iter_bits(self.classmethods_mask):
            method = self.arena.object_at(object_id)
            new_classmethods |= 1 << self.arena.intern(method.inherit_into(new_cls))
        for object_id in _iter_bits(self.instancemethods_mask):
            method = self.arena.object_at(object_id)
            new_instancemethods |= 1 << self.arena.intern(method.inherit_into(new_cls))
        return _make_pts(
            new_objs,
            new_classmethods,
            new_instancemethods,
            self.arena,
        )

    def bind_to_holder(self, bind_class: Any, holder: Any) -> "PointsToSet":
        new_objs = self._bind_plain_functions(bind_class, holder)
        if self.instancemethods_mask == 0 and new_objs == self.objs_mask:
            return self
        assert self.arena is not None
        new_instancemethods = 0
        for object_id in _iter_bits(self.instancemethods_mask):
            method = self.arena.object_at(object_id)
            if holder is None:
                rebound = method.inherit_into(bind_class)
            else:
                rebound = method.deliver_into(holder)
            new_instancemethods |= 1 << self.arena.intern(rebound)
        return _make_pts(
            new_objs,
            self.classmethods_mask,
            new_instancemethods,
            self.arena,
        )

    def deliver_into(self, new_inst: "InstanceObject") -> "PointsToSet":
        from .object import InstanceObject

        if isinstance(new_inst, InstanceObject):
            bind_class = new_inst.class_obj
            holder = new_inst
        else:
            # Some callers pass a class object where an instance is expected
            # (for example a pending ``super()`` variant).  Binding to the
            # class that owns the attribute is the sound approximation.
            bind_class = new_inst
            holder = None
        return self.bind_to_holder(bind_class, holder)

    def union(self, other: "PointsToSet") -> "PointsToSet":
        if self is other:
            return self
        arena = self.arena
        other_arena = other.arena
        if arena is other_arena:
            if arena is None:
                return _EMPTY_PTS
            if not (other.objs_mask or other.classmethods_mask or other.instancemethods_mask):
                return self
            if not (self.objs_mask or self.classmethods_mask or self.instancemethods_mask):
                return other
            left = self
            right = other
        elif arena is not None:
            if not (other.objs_mask or other.classmethods_mask or other.instancemethods_mask):
                return self
            left = self
            right = other.rebase(arena)
        else:
            arena = other_arena
            left = self.rebase(arena)
            right = other
        om = left.objs_mask | right.objs_mask
        cm = left.classmethods_mask | right.classmethods_mask
        im = left.instancemethods_mask | right.instancemethods_mask
        if (
            om == left.objs_mask
            and cm == left.classmethods_mask
            and im == left.instancemethods_mask
        ):
            return left
        if (
            om == right.objs_mask
            and cm == right.classmethods_mask
            and im == right.instancemethods_mask
        ):
            return right
        return _make_pts(om, cm, im, arena)

    def intersection(self, other: "PointsToSet") -> "PointsToSet":
        arena = self.arena
        other_arena = other.arena
        if arena is other_arena:
            if arena is None:
                return _EMPTY_PTS
            left = self
            right = other
        elif arena is not None:
            left = self
            right = other.rebase(arena)
        else:
            arena = other_arena
            left = self.rebase(arena)
            right = other
        return _make_pts(
            left.objs_mask & right.objs_mask,
            left.classmethods_mask & right.classmethods_mask,
            left.instancemethods_mask & right.instancemethods_mask,
            arena,
        )

    def is_empty(self) -> bool:
        return not (self.objs_mask or self.classmethods_mask or self.instancemethods_mask)

    def __len__(self) -> int:
        return (
            _popcount(self.objs_mask)
            + _popcount(self.classmethods_mask)
            + _popcount(self.instancemethods_mask)
        )

    def __iter__(self) -> Iterator["AbstractObject"]:
        cached = self._iter_tuple
        if cached is not None:
            return iter(cached)
        objs_mask = self.objs_mask
        cm_mask = self.classmethods_mask
        im_mask = self.instancemethods_mask
        if not (objs_mask or cm_mask or im_mask):
            return iter(())
        id_to_obj = self.arena._id_to_obj
        if not (cm_mask or im_mask) and (objs_mask & (objs_mask - 1)) == 0:
            return iter((id_to_obj[objs_mask.bit_length() - 1],))
        if not (objs_mask or im_mask) and (cm_mask & (cm_mask - 1)) == 0:
            return iter((id_to_obj[cm_mask.bit_length() - 1],))
        if not (objs_mask or cm_mask) and (im_mask & (im_mask - 1)) == 0:
            return iter((id_to_obj[im_mask.bit_length() - 1],))
        items: List["AbstractObject"] = []
        append = items.append
        mask = cm_mask
        while mask:
            least = mask & -mask
            append(id_to_obj[least.bit_length() - 1])
            mask ^= least
        mask = im_mask
        while mask:
            least = mask & -mask
            append(id_to_obj[least.bit_length() - 1])
            mask ^= least
        mask = objs_mask
        while mask:
            least = mask & -mask
            append(id_to_obj[least.bit_length() - 1])
            mask ^= least
        cached = tuple(items)
        _PTS_SET_ITER(self, cached)
        return iter(cached)

    def __contains__(self, obj: "AbstractObject") -> bool:
        if self.arena is None:
            return False
        object_id = self.arena.lookup(obj)
        if object_id is None:
            return False
        mask = self.objs_mask | self.classmethods_mask | self.instancemethods_mask
        return bool(mask & (1 << object_id))

    def __sub__(self, other: "PointsToSet") -> "PointsToSet":
        if not (self.objs_mask or self.classmethods_mask or self.instancemethods_mask):
            return self
        if self is other:
            return _EMPTY_PTS if self.arena is None else PointsToSet.empty(self.arena)
        if not (other.objs_mask or other.classmethods_mask or other.instancemethods_mask):
            return self
        arena = self.arena
        other_arena = other.arena
        if arena is other_arena:
            if arena is None:
                return _EMPTY_PTS
            left = self
            right = other
        elif arena is not None:
            if not (other.objs_mask or other.classmethods_mask or other.instancemethods_mask):
                return self
            left = self
            right = other.rebase(arena)
        else:
            arena = other_arena
            left = self.rebase(arena)
            right = other
        om = left.objs_mask & ~right.objs_mask
        cm = left.classmethods_mask & ~right.classmethods_mask
        im = left.instancemethods_mask & ~right.instancemethods_mask
        if (
            om == left.objs_mask
            and cm == left.classmethods_mask
            and im == left.instancemethods_mask
        ):
            return left
        return _make_pts(om, cm, im, arena)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, PointsToSet):
            return NotImplemented
        if self.is_empty() and other.is_empty():
            return True
        if self.arena is other.arena:
            return (
                self.objs_mask == other.objs_mask
                and self.classmethods_mask == other.classmethods_mask
                and self.instancemethods_mask == other.instancemethods_mask
            )
        return frozenset(self) == frozenset(other)

    def __hash__(self) -> int:
        return hash(frozenset(self))

    def __str__(self) -> str:
        if self.is_empty():
            return "{}"
        return "{" + ", ".join(sorted(str(obj) for obj in self)) + "}"

    def __repr__(self) -> str:
        return f"PointsToSet({self})"

    @property
    def objects(self) -> FrozenSet["AbstractObject"]:
        if self.arena is None or not self.objs_mask:
            return _EMPTY_FROZENSET
        return _frozenset_for_mask(self.arena._id_to_obj, self.objs_mask)

    @property
    def classmethods(self) -> FrozenSet["MethodObject"]:
        if self.arena is None or not self.classmethods_mask:
            return _EMPTY_FROZENSET
        return _frozenset_for_mask(self.arena._id_to_obj, self.classmethods_mask)

    @property
    def instancemethods(self) -> FrozenSet["MethodObject"]:
        if self.arena is None or not self.instancemethods_mask:
            return _EMPTY_FROZENSET
        return _frozenset_for_mask(self.arena._id_to_obj, self.instancemethods_mask)


_PTS_NEW = object.__new__
_PTS_SET_OBJS = PointsToSet.objs_mask.__set__
_PTS_SET_CM = PointsToSet.classmethods_mask.__set__
_PTS_SET_IM = PointsToSet.instancemethods_mask.__set__
_PTS_SET_ARENA = PointsToSet.arena.__set__
_PTS_SET_ITER = PointsToSet._iter_tuple.__set__


def _make_pts(
    objs_mask: int, cm_mask: int, im_mask: int, arena: Optional[AnalysisArena]
) -> PointsToSet:
    pts = _PTS_NEW(PointsToSet)
    _PTS_SET_OBJS(pts, objs_mask)
    _PTS_SET_CM(pts, cm_mask)
    _PTS_SET_IM(pts, im_mask)
    _PTS_SET_ARENA(pts, arena)
    _PTS_SET_ITER(pts, None)
    return pts


_EMPTY_PTS = PointsToSet(0, 0, 0)
