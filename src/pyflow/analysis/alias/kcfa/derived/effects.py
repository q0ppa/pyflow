"""Context-specific effects inferred from a solved pointer analysis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from pyflow.ir.canonical import (
    RETURN_VAR,
    Annotate,
    ConstOperand,
    DeleteVar,
    IRScopeGraph,
    LoadAttr,
    LoadSubscr,
    Raise,
    Reg,
    StorageKind,
    StoreAttr,
    StoreSubscr,
    DeleteAttr,
    DeleteSubscr,
)

from ..analysis.pointer.kcfa.events import PointerEventKind
from ..analysis.pointer.kcfa.object import (
    BuiltinFunctionObject,
    BuiltinMethodObject,
    DictObject,
    InstanceObject,
    ListObject,
    NativeObject,
    SetObject,
)
from .modref import ModRefQuery, is_mutable


@dataclass(frozen=True, order=True)
class FunctionEffect:
    """One witnessed operation, relative to the summarized function's roots."""

    kind: str
    root: str
    path: tuple[str, ...]
    write: bool
    operation: str
    scope: str
    context: str
    line: int
    column: int

    @property
    def location(self) -> str:
        return f"{self.kind}:{self.root}{''.join(self.path)}"


@dataclass(frozen=True)
class FunctionEffectSummary:
    function: str
    context: str
    effects: tuple[FunctionEffect, ...]
    return_aliases: tuple[str, ...]
    returns_fresh: bool | None
    shares_input: bool | None
    unknown: tuple[str, ...]
    decorators: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.unknown

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(sorted({e.location for e in self.effects if not e.write}))

    @property
    def writes(self) -> tuple[str, ...]:
        return tuple(sorted({e.location for e in self.effects if e.write}))

    @property
    def modified_arguments(self) -> tuple[str, ...]:
        return tuple(sorted({e.root for e in self.effects if e.kind == "argument" and e.write}))

    @property
    def modifies_receiver(self) -> bool:
        return any(e.kind == "receiver" and e.write for e in self.effects)

    @property
    def modified_globals(self) -> tuple[str, ...]:
        return tuple(sorted({e.root for e in self.effects if e.kind == "global" and e.write}))

    @property
    def readonly(self) -> bool | None:
        """No observed writes to borrowed or shared state."""
        if any(
            e.write and e.kind in {"receiver", "argument", "global", "capture", "default"}
            for e in self.effects
        ):
            return False
        return True if self.complete else None

    @property
    def side_effect_free(self) -> bool | None:
        """Relative to modeled effects only; not a proof of referential transparency."""
        if any(e.kind == "external" for e in self.effects):
            return False
        return self.readonly

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "reads": self.reads,
            "writes": self.writes,
            "complete": self.complete,
            "modified_arguments": self.modified_arguments,
            "modifies_receiver": self.modifies_receiver,
            "modified_globals": self.modified_globals,
            "readonly": self.readonly,
            "side_effect_free": self.side_effect_free,
        }


@dataclass(frozen=True)
class FunctionFacts:
    summaries: tuple[FunctionEffectSummary, ...]
    solver_complete: bool

    def for_function(self, qualname: str) -> tuple[FunctionEffectSummary, ...]:
        return tuple(s for s in self.summaries if s.function == qualname)

    def to_dict(self) -> dict:
        return {
            "solver_complete": self.solver_complete,
            "summaries": [s.to_dict() for s in self.summaries],
        }


def _operation(scope, site, kind, name, operation, *, write=True, path=()):
    span = getattr(site, "resolved_span", None) or site.span
    return FunctionEffect(
        kind,
        name,
        path,
        write,
        operation,
        scope.stmt.get_qualname(),
        str(scope.context),
        span.lineno,
        span.col_offset,
    )


def _field(site):
    if isinstance(site, (StoreAttr, DeleteAttr, LoadAttr)):
        return ("." + site.attr,)
    if isinstance(site, (StoreSubscr, DeleteSubscr, LoadSubscr)):
        if isinstance(site.index, ConstOperand):
            return (f"[{site.index.value!r}]",)
        return ("[*]",)
    return ()


def _binding_write(site):
    if isinstance(site, Annotate) and not site.has_value:
        return None
    target = site if isinstance(site, DeleteVar) else getattr(site, "target", None)
    if isinstance(target, (Reg, DeleteVar)) and target.storage in (
        StorageKind.GLOBAL_SLOT,
        StorageKind.CELL_SLOT,
    ):
        return target.name
    return None


def _captured_owner(query, scope, name):
    var = query.result.relations.captured_binding(scope.obj, name)
    if var is not None:
        return var.scope
    parent = scope.parent
    while parent is not None and isinstance(parent.stmt, IRScopeGraph):
        if name in parent.stmt.lexical.locals:
            return parent
        parent = parent.parent
    return scope.module


def _roots(query, scope, reached):
    """Only consider global names referenced by this call tree.

    A caller assigning the result to a module variable must not turn a new
    object's initialization into an apparent write to a preexisting global.
    """
    graph = scope.stmt
    for i, param in enumerate(graph.func_meta.params):
        receiver = i == 0 and (graph.is_instance_method or graph.is_class_method)
        kind = "receiver" if receiver else "argument"
        yield kind, param.name, query.entry_objects(scope, param.name)

    seen = set()
    for child in reached:
        lex = child.stmt.lexical
        # Omitted arguments can mutate state retained by a function across
        # calls even if none of the caller's own parameters are involved.
        if child != scope and child.parent not in reached and child.stmt.func_meta:
            for param in child.stmt.func_meta.params:
                if isinstance(param.default, Reg):
                    default = query.register_objects(child.parent, param.default)
                    used = default & query.entry_objects(child, param.name)
                    if used:
                        yield "default", f"{lex.qualname}.{param.name}", used
        for name in lex.globals | lex.implicit_globals | lex.free_vars | lex.nonlocals:
            owner = child.module
            if name in lex.free_vars or name in lex.nonlocals:
                owner = _captured_owner(query, child, name)
            if owner in reached or (owner, name) in seen:
                continue
            seen.add((owner, name))
            kind = "global" if owner == child.module else "capture"
            yield kind, f"{owner.stmt.get_qualname()}.{name}", query.entry_objects(owner, name)


def _binding_effects(query, child, reached):
    graph = child.stmt
    lex = graph.lexical
    for _, site in graph.iter_instrs():
        name = _binding_write(site)
        if name is None:
            continue
        if name in lex.globals:
            owner = child.module
        elif name in lex.nonlocals:
            owner = _captured_owner(query, child, name)
        else:
            continue
        # A closure writing a local of the enclosing function does not
        # cause a nonlocal write from the enclosing function's perspective.
        if owner in reached:
            continue
        kind = "global" if owner == child.module else "capture"
        yield _operation(
            child,
            site,
            kind,
            f"{owner.stmt.get_qualname()}.{name}",
            "delete" if isinstance(site, DeleteVar) else "rebind",
        )


def _call_effects(query):
    external = defaultdict(set)
    gaps = defaultdict(set)
    for event in query.result.semantic_events:
        if event.kind != PointerEventKind.CALL:
            continue
        scope, obj = event.scope, event.abstract_object
        site = event.constraint.call_site
        if isinstance(obj, NativeObject):
            gaps[scope].add(f"native call: {obj.access_path}")
        elif isinstance(obj, BuiltinFunctionObject):
            name = obj.function_name
            if name in {"print", "input", "open", "breakpoint"}:
                external[scope].add(_operation(scope, site, "external", name, "call"))
            elif name in {"eval", "exec", "compile", "__import__"}:
                gaps[scope].add(f"dynamic operation: {name}")
        elif isinstance(obj, BuiltinMethodObject):
            if obj.method_name in {"write", "writelines", "read", "readline", "flush", "close"}:
                external[scope].add(_operation(scope, site, "external", obj.method_name, "call"))
    return external, gaps


class _EffectsCache:
    """Per-run caches eliminating repeated string/span/path/binding work."""

    __slots__ = (
        "scope_info",
        "site_info",
        "access_info",
        "obj_str",
        "child_flags",
        "binding_raw",
        "paths_by_roots",
        "field_cache",
        "completeness_for_fn",
        "owners_cache",
        "allocators_get",
        "obj_scope_get",
        "query",
    )

    def __init__(self, query: ModRefQuery):
        self.query = query
        self.scope_info: dict = {}
        self.site_info: dict = {}
        self.access_info: dict = {}
        self.obj_str: dict = {}
        self.child_flags: dict = {}
        self.binding_raw: dict = {}
        self.paths_by_roots: dict = {}
        self.field_cache: dict = {}
        self.completeness_for_fn: dict = {}
        self.owners_cache: dict = {}
        self.allocators_get = query.allocators.get
        self.obj_scope_get = query.result.state.obj_scope.get

    def get_scope_info(self, scope) -> tuple[str, str]:
        info = self.scope_info.get(scope)
        if info is None:
            info = (scope.stmt.get_qualname(), str(scope.context))
            self.scope_info[scope] = info
        return info

    def get_site_info(self, site) -> tuple[int, int, tuple[str, ...]]:
        info = self.site_info.get(site)
        if info is None:
            span = getattr(site, "resolved_span", None) or site.span
            field = self.field_cache.get(site)
            if field is None:
                field = _field(site)
                self.field_cache[site] = field
            info = (span.lineno, span.col_offset, field)
            self.site_info[site] = info
        return info

    def get_access_info(self, access) -> tuple[str, str, int, int, str, bool, tuple[str, ...]]:
        info = self.access_info.get(access)
        if info is None:
            qname, ctx_str = self.get_scope_info(access.scope)
            lineno, col_offset, field = self.get_site_info(access.site)
            info = (qname, ctx_str, lineno, col_offset, access.operation, access.write, field)
            self.access_info[access] = info
        return info

    def get_obj_str(self, obj) -> str:
        text = self.obj_str.get(obj)
        if text is None:
            text = str(obj)
            self.obj_str[obj] = text
        return text

    def get_child_flags(self, child) -> tuple[bool, bool, bool]:
        flags = self.child_flags.get(child)
        if flags is None:
            st = child.stmt
            flags = (
                bool(st.is_generator or st.is_async),
                any(isinstance(b.terminator, Raise) for b in st.blocks),
                bool(st.lexical.has_dynamic_exec),
            )
            self.child_flags[child] = flags
        return flags

    def get_binding_raw(self, child) -> tuple:
        raw = self.binding_raw.get(child)
        if raw is None:
            graph = child.stmt
            lex = graph.lexical
            qname, ctx_str = self.get_scope_info(child)
            items = []
            for _, site in graph.iter_instrs():
                name = _binding_write(site)
                if name is None:
                    continue
                if name in lex.globals:
                    owner = child.module
                elif name in lex.nonlocals:
                    owner = _captured_owner(self.query, child, name)
                else:
                    continue
                kind = "global" if owner == child.module else "capture"
                owner_qname, _ = self.get_scope_info(owner)
                span = getattr(site, "resolved_span", None) or site.span
                op = "delete" if isinstance(site, DeleteVar) else "rebind"
                items.append(
                    (
                        owner,
                        (
                            kind,
                            f"{owner_qname}.{name}",
                            (),
                            True,
                            op,
                            qname,
                            ctx_str,
                            span.lineno,
                            span.col_offset,
                        ),
                    )
                )
            raw = tuple(items)
            self.binding_raw[child] = raw
        return raw

    def get_paths(self, objects) -> dict:
        if not objects:
            return {}
        cached = self.paths_by_roots.get(objects)
        if cached is None:
            cached = self.query.paths(objects)
            self.paths_by_roots[objects] = cached
        return cached

    def get_fn_reasons(self, scope) -> tuple[str, ...]:
        reasons = self.completeness_for_fn.get(scope)
        if reasons is None:
            reasons = self.query.result.completeness.for_function(scope).reasons
            self.completeness_for_fn[scope] = reasons
        return reasons


def _summarize(query, scope, external, gaps, *, _cache: _EffectsCache | None = None):
    if _cache is None:
        _cache = _EffectsCache(query)
    graph = scope.stmt
    callees = query.reachable_scopes(scope)
    query_scopes = query.scopes
    reached = {s for s in callees if s in query_scopes and isinstance(s.stmt, IRScopeGraph)}
    effect_keys: set[tuple] = set()
    unknown = set(_cache.get_fn_reasons(scope))
    get_scope_info = _cache.get_scope_info
    for child in callees - reached:
        child_qname, _ = get_scope_info(child)
        unknown.add(f"excluded callee: {child_qname}")
    get_child_flags = _cache.get_child_flags
    get_binding_raw = _cache.get_binding_raw
    for child in reached:
        ext_ops = external.get(child)
        if ext_ops:
            for e in ext_ops:
                effect_keys.add(
                    (
                        e.kind,
                        e.root,
                        e.path,
                        e.write,
                        e.operation,
                        e.scope,
                        e.context,
                        e.line,
                        e.column,
                    )
                )
        for owner, raw_effect in get_binding_raw(child):
            # A closure writing a local of the enclosing function does not
            # cause a nonlocal write from the enclosing function's perspective.
            if owner not in reached:
                effect_keys.add(raw_effect)
        child_gaps = gaps.get(child)
        if child_gaps:
            unknown.update(child_gaps)
        is_deferred, has_raise, has_dynamic_exec = get_child_flags(child)
        if is_deferred:
            unknown.add("deferred execution")
        if has_raise:
            unknown.add("possible exception escape")
        if has_dynamic_exec:
            unknown.add("dynamic scope")

    paths = defaultdict(list)
    inputs = set()
    get_paths = _cache.get_paths
    for kind, name, objects in _roots(query, scope, reached):
        if kind in {"argument", "receiver"} and not objects:
            unknown.add(f"unresolved input: {name}")
        is_arg = kind in {"argument", "receiver"}
        for obj, path in get_paths(objects).items():
            paths[obj].append((kind, name, path))
            if is_arg and is_mutable(obj):
                inputs.add(obj)

    # Some constructor models record only the source span, not obj_scope.
    owners = None
    allocators_get = _cache.allocators_get
    obj_scope_get = _cache.obj_scope_get

    def allocated_here(obj):
        nonlocal owners
        # Several calling contexts may deliberately share a heap identity.
        # A single last-writer owner would make freshness schedule-dependent.
        origins = allocators_get(obj)
        if origins:
            return origins.issubset(reached)
        owner = obj_scope_get(obj)
        if owner is not None:
            return owner in reached
        if owners is None:
            owners = {(get_scope_info(s)[0], s.context) for s in reached}
        return (obj.alloc_site.resolved_span.qualname, obj.context) in owners

    get_access_info = _cache.get_access_info
    get_obj_str = _cache.get_obj_str
    accesses_get = query.accesses.get
    paths_get = paths.get
    add_effect = effect_keys.add
    for child in reached:
        child_accesses = accesses_get(child)
        if not child_accesses:
            continue
        for access in child_accesses:
            obj = access.target
            locations = paths_get(obj)
            if not locations:
                if allocated_here(obj):
                    locations = (("local", get_obj_str(obj), ()),)
                elif access.write:
                    acc_qname, _, _, _, _, _, _ = get_access_info(access)
                    unknown.add(f"unclassified write: {acc_qname}:{access.site.span.lineno}")
                    locations = (("unknown", get_obj_str(obj), ()),)
                else:
                    continue
            qname, ctx_str, lineno, col_offset, operation, write, field = get_access_info(access)
            for kind, name, path in locations:
                add_effect(
                    (
                        kind,
                        name,
                        path + field,
                        write,
                        operation,
                        qname,
                        ctx_str,
                        lineno,
                        col_offset,
                    )
                )

    returns = query.entry_objects(scope, RETURN_VAR)
    aliases = {
        f"{kind}:{name}{''.join(path)}"
        for obj in returns
        for kind, name, path in paths.get(obj, ())
    }
    ret_paths = get_paths(returns)
    if len(inputs) <= len(ret_paths):
        shares = any(obj in ret_paths for obj in inputs)
    else:
        shares = any(obj in inputs for obj in ret_paths)
    fresh = None
    if returns and not unknown:
        if all(obj in paths for obj in returns):
            fresh = False
        elif not aliases and all(
            isinstance(obj, (ListObject, SetObject, DictObject, InstanceObject))
            and allocated_here(obj)
            for obj in returns
        ):
            fresh = True
    _, scope_ctx_str = get_scope_info(scope)
    effects = tuple(FunctionEffect(*key) for key in sorted(effect_keys))
    return FunctionEffectSummary(
        graph.qualname,
        scope_ctx_str,
        effects,
        tuple(sorted(aliases)),
        fresh,
        shares if shares or not unknown else None,
        tuple(sorted(unknown)),
        graph.func_meta.decorator_labels,
    )


def infer_function_effects(query: ModRefQuery) -> FunctionFacts:
    """Derive per-context effects without selecting any contract policy."""
    external, gaps = _call_effects(query)
    cache = _EffectsCache(query)
    functions = (s for s in query.scopes if isinstance(s.stmt, IRScopeGraph) and s.stmt.func_meta)
    summaries = [_summarize(query, s, external, gaps, _cache=cache) for s in functions]
    summaries.sort(key=lambda s: (s.function, s.context, s.effects))
    return FunctionFacts(tuple(summaries), query.result.complete)
