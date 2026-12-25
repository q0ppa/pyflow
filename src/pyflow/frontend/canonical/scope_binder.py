"""Single-pass lexical symbol binding and closure capture analysis (Pass C1)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Literal, Optional, Sequence, Set, Tuple

from pyflow.ir.canonical import ClassFieldSpec, ScopeLexicalInfo, SourceSpan

_DYNAMIC_EXEC_NAMES: FrozenSet[str] = frozenset({"exec", "eval", "locals", "globals", "vars"})
_EMPTY_FROZENSET: FrozenSet[str] = frozenset()
_EMPTY_INT_FROZENSET: FrozenSet[int] = frozenset()
_TYPING_MODULES: FrozenSet[str] = frozenset({"typing", "typing_extensions"})
_DESCRIPTOR_NAMES: FrozenSet[str] = frozenset({"classmethod", "staticmethod", "property"})
_ACCESSOR_ATTRS: FrozenSet[str] = frozenset({"getter", "setter", "deleter"})

_Name = ast.Name
_Load = ast.Load
_Store = ast.Store
_Del = ast.Del
_Constant = ast.Constant
_NamedExpr = ast.NamedExpr
_Lambda = ast.Lambda
_GeneratorExp = ast.GeneratorExp
_ListComp = ast.ListComp
_SetComp = ast.SetComp
_DictComp = ast.DictComp
_Attribute = ast.Attribute
_Yield = ast.Yield
_YieldFrom = ast.YieldFrom
_Call = ast.Call
_BinOp = ast.BinOp
_BoolOp = ast.BoolOp
_Compare = ast.Compare
_UnaryOp = ast.UnaryOp
_Subscript = ast.Subscript
_Tuple = ast.Tuple
_List = ast.List
_Dict = ast.Dict
_Set = ast.Set
_IfExp = ast.IfExp
_JoinedStr = ast.JoinedStr
_FormattedValue = ast.FormattedValue
_Await = ast.Await
_Starred = ast.Starred
_Slice = ast.Slice
_Keyword = ast.keyword
_FunctionDef = ast.FunctionDef
_AsyncFunctionDef = ast.AsyncFunctionDef
_ClassDef = ast.ClassDef
_Global = ast.Global
_Nonlocal = ast.Nonlocal
_Import = ast.Import
_ImportFrom = ast.ImportFrom
_Assign = ast.Assign
_AnnAssign = ast.AnnAssign
_AugAssign = ast.AugAssign
_Delete = ast.Delete
_For = ast.For
_AsyncFor = ast.AsyncFor
_While = ast.While
_If = ast.If
_With = ast.With
_AsyncWith = ast.AsyncWith
_Try = ast.Try
_TryStar = ast.TryStar
_Return = ast.Return
_Raise = ast.Raise
_Assert = ast.Assert
_Expr = ast.Expr
_TypeAlias = getattr(ast, "TypeAlias", None)
_Match = getattr(ast, "Match", None)
_ITER_CHILD_NODES = ast.iter_child_nodes


def _has_docstring_candidate(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts:
        return False
    first = stmts[0]
    if type(first) is not _Expr:
        return False
    val = first.value
    return type(val) is _Constant and type(val.value) is str


def _contains_await(roots: Sequence[ast.AST]) -> bool:
    stack: List[ast.AST] = list(roots)
    while stack:
        cur = stack.pop()
        cur_type = type(cur)
        if cur_type is _Await:
            return True
        if cur_type is _Name or cur_type is _Constant:
            continue
        stack.extend(_ITER_CHILD_NODES(cur))
    return False


_BASE_BUILTIN_TYPES = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "set",
        "str",
        "tuple",
    }
)


def safe_unparse(node: Optional[ast.AST]) -> Optional[str]:
    """Safely unparse an AST node into stripped Python source text."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        # Preserve string annotations verbatim inside outer quotes so downstream
        # forward-ref detection matches Python AST unparse output.
        return repr(node.value)
    try:
        return ast.unparse(node).strip()
    except Exception:
        return None


def is_stub_body_stmts(stmts: Sequence[ast.stmt]) -> bool:
    """Return True when a function body consists solely of ``...`` / ``pass`` placeholders."""
    if not stmts:
        return False
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        return False
    return True


def _iter_target_names(target: Optional[ast.AST]) -> List[str]:
    names: List[str] = []
    if target is None:
        return names
    stack: List[ast.AST] = [target]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name):
            names.append(cur.id)
        elif isinstance(cur, (ast.Tuple, ast.List)):
            stack.extend(reversed(cur.elts))
        elif isinstance(cur, ast.Starred):
            stack.append(cur.value)
    return names


def _collect_match_pattern_names(pattern: ast.AST) -> List[str]:
    names: List[str] = []
    stack: List[ast.AST] = [pattern]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.MatchAs):
            if cur.name:
                names.append(cur.name)
            if cur.pattern is not None:
                stack.append(cur.pattern)
        elif isinstance(cur, ast.MatchStar):
            if cur.name:
                names.append(cur.name)
        elif isinstance(cur, ast.MatchMapping):
            if cur.rest:
                names.append(cur.rest)
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchSequence):
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchClass):
            stack.extend(reversed(cur.kwd_patterns))
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchOr):
            stack.extend(reversed(cur.patterns))
    return names


def _dataclass_annotation_terminal(annotation: Optional[ast.expr]) -> Optional[str]:
    cur = annotation
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    if isinstance(cur, ast.Attribute):
        return cur.attr
    return None


def _is_overload_decorator(
    dec: ast.expr,
    typing_mod_names: Set[str],
    overload_names: Set[str],
) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id == "overload" or dec.id in overload_names
    if isinstance(dec, ast.Attribute) and dec.attr == "overload":
        if isinstance(dec.value, ast.Name):
            return (
                dec.value.id in ("typing", "typing_extensions") or dec.value.id in typing_mod_names
            )
    return False


def shadowed_overload_indices(
    stmts: Sequence[ast.stmt],
    typing_mod_names: Optional[Set[str]] = None,
    overload_names: Optional[Set[str]] = None,
) -> FrozenSet[int]:
    """Return statement indices of ``@overload`` stubs overridden by concrete definitions."""
    if not stmts:
        return _EMPTY_INT_FROZENSET
    mod_names: Set[str] | FrozenSet[str] = (
        typing_mod_names if typing_mod_names else _EMPTY_FROZENSET
    )
    ovl_names: Set[str] | FrozenSet[str] = overload_names if overload_names else _EMPTY_FROZENSET
    mod_copied = False
    ovl_copied = False
    overload_idx: Optional[Dict[str, List[int]]] = None
    last_concrete: Optional[Dict[str, int]] = None
    typing_mods = _TYPING_MODULES
    func_def = _FunctionDef
    async_func_def = _AsyncFunctionDef
    import_cls = _Import
    import_from_cls = _ImportFrom
    name_cls = _Name
    attr_cls = _Attribute
    for idx, stmt in enumerate(stmts):
        stmt_type = type(stmt)
        if stmt_type is func_def or stmt_type is async_func_def:
            decs = stmt.decorator_list
            is_ovl = False
            if decs:
                for dec in decs:
                    dec_type = type(dec)
                    if dec_type is name_cls:
                        did = dec.id
                        if did == "overload" or did in ovl_names:
                            is_ovl = True
                            break
                    elif dec_type is attr_cls and dec.attr == "overload":
                        val = dec.value
                        if type(val) is name_cls:
                            vid = val.id
                            if vid in typing_mods or vid in mod_names:
                                is_ovl = True
                                break
            if is_ovl:
                if overload_idx is None:
                    overload_idx = {}
                indices = overload_idx.get(stmt.name)
                if indices is None:
                    overload_idx[stmt.name] = [idx]
                else:
                    indices.append(idx)
            elif overload_idx is not None and stmt.name in overload_idx:
                if last_concrete is None:
                    last_concrete = {}
                last_concrete[stmt.name] = idx
        elif stmt_type is import_cls:
            for alias in stmt.names:
                aname = alias.name
                if aname in typing_mods:
                    bound = alias.asname or aname
                    if bound not in mod_names:
                        if not mod_copied:
                            mod_names = set(mod_names)
                            mod_copied = True
                        mod_names.add(bound)
        elif stmt_type is import_from_cls:
            if stmt.level == 0 and stmt.module in typing_mods:
                for alias in stmt.names:
                    aname = alias.name
                    if aname == "overload":
                        bound = alias.asname or aname
                    elif aname == "*":
                        bound = "overload"
                    else:
                        continue
                    if bound not in ovl_names:
                        if not ovl_copied:
                            ovl_names = set(ovl_names)
                            ovl_copied = True
                        ovl_names.add(bound)
    if not overload_idx or not last_concrete:
        return _EMPTY_INT_FROZENSET
    skipped: List[int] = []
    for name, indices in overload_idx.items():
        concrete_idx = last_concrete.get(name, -1)
        if concrete_idx >= 0:
            for idx in indices:
                if idx < concrete_idx:
                    skipped.append(idx)
    return frozenset(skipped) if skipped else _EMPTY_INT_FROZENSET


def _compute_definitely_declared_names(stmts: Sequence[ast.stmt]) -> FrozenSet[str]:
    """Return names bound on every normal exit from ``stmts``."""

    def analyze_block(statements: Sequence[ast.stmt], incoming: Set[str]) -> Set[str]:
        present = set(incoming)
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                present.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    present.update(_iter_target_names(target))
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    present.update(_iter_target_names(stmt.target))
            elif isinstance(stmt, ast.AugAssign):
                present.update(_iter_target_names(stmt.target))
            elif isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    present.difference_update(_iter_target_names(target))
            elif isinstance(stmt, ast.If):
                body = analyze_block(stmt.body, present)
                alternative = analyze_block(stmt.orelse, present)
                present = body & alternative
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                body = analyze_block(stmt.body, present)
                alternative = analyze_block(stmt.orelse, present)
                present &= body & alternative
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                body = analyze_block(stmt.body, present)
                present &= body
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                exits = [analyze_block(stmt.body, present)]
                exits.extend(analyze_block(handler.body, present) for handler in stmt.handlers)
                if stmt.orelse:
                    exits[0] = analyze_block(stmt.orelse, exits[0])
                present = set.intersection(*exits) if exits else present
                present = analyze_block(stmt.finalbody, present)
            elif isinstance(stmt, ast.Match):
                exits = [analyze_block(case.body, present) for case in stmt.cases]
                exits.append(present)
                present = set.intersection(*exits)
        return present

    return frozenset(analyze_block(stmts, set()))


def _expr_terminal_name(expr: Optional[ast.expr]) -> Optional[str]:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _is_dataclass_decorator(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call):
        expr = expr.func
    return _expr_terminal_name(expr) == "dataclass"


_TYPING_ONLY_BASES = frozenset({"Generic", "Protocol", "NamedTuple", "TypedDict"})


def _is_namedtuple_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "NamedTuple" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "NamedTuple"
    )


def _is_protocol_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "Protocol" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "Protocol"
    )


def _is_typeddict_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "TypedDict" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "TypedDict"
    )


def _extract_class_metadata(
    cls_node: ast.ClassDef,
    *,
    typing_namedtuple_names: FrozenSet[str] = frozenset(),
    typing_typeddict_names: FrozenSet[str] = frozenset(),
    typing_protocol_names: FrozenSet[str] = frozenset(),
) -> Tuple[bool, bool, bool, bool, bool, Tuple[ClassFieldSpec, ...], Optional[Tuple[str, ...]]]:
    is_dataclass = any(_is_dataclass_decorator(dec) for dec in cls_node.decorator_list)
    is_namedtuple = any(
        _is_namedtuple_base(base, typing_namedtuple_names) for base in cls_node.bases
    )
    is_typeddict = any(_is_typeddict_base(base, typing_typeddict_names) for base in cls_node.bases)
    is_protocol = any(_is_protocol_base(base, typing_protocol_names) for base in cls_node.bases)
    defines_init = any(
        isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__"
        for stmt in cls_node.body
    )

    match_args: Optional[Tuple[str, ...]] = None
    assigned_values: Dict[str, ast.expr] = {}
    enum_order: List[str] = []
    enum_aliases: Dict[str, Optional[str]] = {}
    enum_tuple_lens: Dict[str, Optional[int]] = {}
    ann_specs: Dict[str, ClassFieldSpec] = {}
    ann_order: List[str] = []

    for stmt in cls_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigned_values[target.id] = stmt.value
                    if target.id == "__match_args__":
                        val = stmt.value
                        if isinstance(val, (ast.Tuple, ast.List)) and all(
                            isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            for elt in val.elts
                        ):
                            match_args = tuple(elt.value for elt in val.elts)
                    if not target.id.startswith("_"):
                        if target.id not in enum_aliases:
                            enum_order.append(target.id)
                        alias_target = (
                            stmt.value.id
                            if isinstance(stmt.value, ast.Name) and stmt.value.id in enum_aliases
                            else None
                        )
                        enum_aliases[target.id] = alias_target
                        enum_tuple_lens[target.id] = (
                            len(stmt.value.elts)
                            if isinstance(stmt.value, ast.Tuple)
                            and not any(isinstance(e, ast.Starred) for e in stmt.value.elts)
                            else None
                        )

    for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        name = stmt.target.id
        if name == "__match_args__" and isinstance(stmt.value, (ast.Tuple, ast.List)):
            if all(
                isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                for elt in stmt.value.elts
            ):
                match_args = tuple(elt.value for elt in stmt.value.elts)
        if name in ann_specs:
            continue
        terminal = _dataclass_annotation_terminal(stmt.annotation)
        is_classvar = terminal == "ClassVar"
        is_initvar = terminal == "InitVar"
        value = stmt.value if stmt.value is not None else assigned_values.get(name)

        has_default = value is not None
        has_factory_call = False
        factory_name: Optional[str] = None
        default_name: Optional[str] = None
        init = True
        kw_only = False
        has_default_const = False
        default_const_value = None

        if isinstance(value, ast.Constant):
            has_default_const = True
            default_const_value = value.value
        elif isinstance(value, ast.Name):
            default_name = value.id
        elif isinstance(value, ast.Call) and _expr_terminal_name(value.func) == "field":
            has_factory_call = not bool(value.args)
            for kw in value.keywords:
                if kw.arg is None:
                    has_factory_call = False
                elif kw.arg == "default_factory":
                    factory_name = _expr_terminal_name(kw.value)
                    has_default = True
                elif kw.arg == "default":
                    if isinstance(kw.value, ast.Constant):
                        has_default_const = True
                        default_const_value = kw.value.value
                    elif isinstance(kw.value, ast.Name):
                        default_name = kw.value.id
                    has_default = True
                elif (
                    kw.arg == "init"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, bool)
                ):
                    init = kw.value.value
                elif (
                    kw.arg == "kw_only"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, bool)
                ):
                    kw_only = kw.value.value

        ann_order.append(name)
        ann_specs[name] = ClassFieldSpec(
            name=name,
            has_annotation=True,
            is_classvar=is_classvar,
            is_initvar=is_initvar,
            has_default=has_default,
            has_factory_call=has_factory_call,
            init=init,
            kw_only=kw_only,
            factory_name=factory_name,
            default_name=default_name,
            has_default_const=has_default_const,
            default_const_value=default_const_value,
        )

    fields_out: List[ClassFieldSpec] = [ann_specs[n] for n in ann_order]
    for name in enum_order:
        if name not in ann_specs:
            fields_out.append(
                ClassFieldSpec(
                    name=name,
                    alias_of=enum_aliases.get(name),
                    enum_value_tuple_len=enum_tuple_lens.get(name),
                )
            )

    return (
        is_dataclass,
        is_namedtuple,
        is_typeddict,
        is_protocol,
        defines_init,
        tuple(fields_out),
        match_args,
    )


@dataclass
class BoundScope:
    """Mutable lexical binding summary built in Pass C1 and frozen into ``ScopeLexicalInfo``."""

    node: Optional[ast.AST]
    qualname: str
    name: str
    kind: Literal["module", "function", "class"]
    span: SourceSpan
    parent: Optional["BoundScope"] = None
    arg_names: Tuple[str, ...] = ()
    param_kinds: Tuple[
        Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]], ...
    ] = ()
    type_param_names: Tuple[str, ...] = ()
    is_async: bool = False
    is_generator: bool = False
    is_lambda: bool = False
    is_method: bool = False
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_property_getter: bool = False
    is_property_setter: bool = False
    is_property_deleter: bool = False
    is_stub_body: bool = False
    param_annotation_texts: Dict[str, str] = field(default_factory=dict)
    return_annotation_text: Optional[str] = None
    raw_base_texts: Tuple[str, ...] = ()
    metaclass_text: Optional[str] = None
    decorator_labels: Tuple[str, ...] = ()
    bound_names: Set[str] = field(default_factory=set)
    loaded_names: Set[str] = field(default_factory=set)
    non_descriptor_loaded_names: Set[str] = field(default_factory=set)
    deleted_names: Set[str] = field(default_factory=set)
    globals: Set[str] = field(default_factory=set)
    nonlocals: Set[str] = field(default_factory=set)
    locals: Set[str] = field(default_factory=set)
    cell_vars: Set[str] = field(default_factory=set)
    free_vars: Set[str] = field(default_factory=set)
    definitely_declared_names: Set[str] = field(default_factory=set)
    has_dynamic_exec: bool = False
    docstring: Optional[str] = None
    has_star_import: bool = False
    subscope_mutated_globals: Set[str] = field(default_factory=set)
    subscope_read_globals: Set[str] = field(default_factory=set)
    implicit_globals: Set[str] = field(default_factory=set)
    write_counts: Dict[str, int] = field(default_factory=dict)
    is_dataclass: bool = False
    is_namedtuple: bool = False
    is_typeddict: bool = False
    is_protocol: bool = False
    is_overload: bool = False
    defines_init: bool = False
    class_fields: Tuple[ClassFieldSpec, ...] = ()
    match_args: Optional[Tuple[str, ...]] = None
    typing_module_names: Set[str] = field(default_factory=set)
    typing_overload_names: Set[str] = field(default_factory=set)
    type_checking_names: Set[str] = field(default_factory=set)
    typing_base_names: Set[str] = field(default_factory=set)
    typing_namedtuple_names: Set[str] = field(default_factory=set)
    typing_typeddict_names: Set[str] = field(default_factory=set)
    typing_protocol_names: Set[str] = field(default_factory=set)
    children: List["BoundScope"] = field(default_factory=list)
    node_map: Dict[int, "BoundScope"] = field(default_factory=dict)

    def single_write_globals(self) -> FrozenSet[str]:
        if self.kind != "module":
            return _EMPTY_FROZENSET
        write_counts = self.write_counts
        if not write_counts:
            return _EMPTY_FROZENSET
        sub_read = self.subscope_read_globals
        sub_mut = self.subscope_mutated_globals
        globs = self.globals
        result = [
            name
            for name, cnt in write_counts.items()
            if cnt == 1 and name not in sub_read and name not in sub_mut and name not in globs
        ]
        return frozenset(result) if result else _EMPTY_FROZENSET

    def to_lexical_info(self) -> ScopeLexicalInfo:
        empty = _EMPTY_FROZENSET
        return ScopeLexicalInfo(
            qualname=self.qualname,
            name=self.name,
            kind=self.kind,
            span=self.span,
            arg_names=frozenset(self.arg_names) if self.arg_names else empty,
            locals=frozenset(self.locals) if self.locals else empty,
            globals=frozenset(self.globals) if self.globals else empty,
            nonlocals=frozenset(self.nonlocals) if self.nonlocals else empty,
            cell_vars=frozenset(self.cell_vars) if self.cell_vars else empty,
            free_vars=frozenset(self.free_vars) if self.free_vars else empty,
            definitely_declared_names=(
                frozenset(self.definitely_declared_names)
                if self.definitely_declared_names
                else empty
            ),
            single_write_globals=(self.single_write_globals() if self.kind == "module" else empty),
            implicit_globals=frozenset(self.implicit_globals) if self.implicit_globals else empty,
            has_dynamic_exec=self.has_dynamic_exec,
            docstring=self.docstring,
            loaded_names=frozenset(self.loaded_names) if self.loaded_names else empty,
            non_descriptor_loaded_names=(
                frozenset(self.non_descriptor_loaded_names)
                if self.non_descriptor_loaded_names
                else empty
            ),
        )


def _extract_param_specs(
    args_node: Optional[ast.arguments],
) -> Tuple[
    Tuple[str, ...],
    Tuple[Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]], ...],
]:
    if args_node is None:
        return (), ()
    names: List[str] = []
    specs: List[Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]]] = []
    for arg in args_node.posonlyargs:
        names.append(arg.arg)
        specs.append((arg.arg, "posonly"))
    for arg in args_node.args:
        names.append(arg.arg)
        specs.append((arg.arg, "pos_or_kw"))
    if args_node.vararg is not None:
        names.append(args_node.vararg.arg)
        specs.append((args_node.vararg.arg, "vararg"))
    for arg in args_node.kwonlyargs:
        names.append(arg.arg)
        specs.append((arg.arg, "kwonly"))
    if args_node.kwarg is not None:
        names.append(args_node.kwarg.arg)
        specs.append((args_node.kwarg.arg, "varkw"))
    return tuple(names), tuple(specs)


class _ScopeBinder:
    """Internal walker constructing ``BoundScope`` trees in one AST traversal."""

    def __init__(self, filename: str, parent_lexical: Optional[ScopeLexicalInfo] = None) -> None:
        self.filename = filename
        self.root_parent_lexical = parent_lexical
        self.used_qualnames: Set[str] = set()
        self.node_map: Dict[int, BoundScope] = {}
        self._cf_depth: int = 0

    def _record_module_write(self, scope: BoundScope, name: str) -> None:
        if scope.kind == "module" and name and not name.startswith("$"):
            inc = 2 if self._cf_depth > 0 else 1
            scope.write_counts[name] = scope.write_counts.get(name, 0) + inc

    def _unique_qualname(self, base_qualname: str) -> str:
        candidate = base_qualname
        if candidate not in self.used_qualnames:
            self.used_qualnames.add(candidate)
            return candidate
        suffix = 2
        while f"{base_qualname}#{suffix}" in self.used_qualnames:
            suffix += 1
        candidate = f"{base_qualname}#{suffix}"
        self.used_qualnames.add(candidate)
        return candidate

    def bind_module(self, tree: ast.Module, qualname: str, name: str) -> BoundScope:
        span = SourceSpan(filename=self.filename, lineno=1, col_offset=0, qualname=qualname)
        root = BoundScope(
            node=tree,
            qualname=qualname,
            name=name,
            kind="module",
            span=span,
            docstring=ast.get_docstring(tree) if _has_docstring_candidate(tree.body) else None,
        )
        self.used_qualnames.add(qualname)
        self.node_map[id(tree)] = root
        self._scan_stmt_list(tree.body, root, _EMPTY_FROZENSET)
        root.definitely_declared_names = set(_compute_definitely_declared_names(tree.body))
        self._finalize_tree(root)
        root.node_map = self.node_map
        return root

    def bind_statements(
        self,
        stmts: Sequence[ast.stmt],
        qualname: str,
        name: str,
        kind: Literal["module", "function", "class"],
    ) -> BoundScope:
        first_node = stmts[0] if stmts else None
        span = SourceSpan.from_node(first_node, filename=self.filename, qualname=qualname)
        root = BoundScope(
            node=None,
            qualname=qualname,
            name=name,
            kind=kind,
            span=span,
        )
        if self.root_parent_lexical is not None:
            root.globals.update(self.root_parent_lexical.globals)
            root.nonlocals.update(self.root_parent_lexical.nonlocals)
        self.used_qualnames.add(qualname)
        self._scan_stmt_list(stmts, root, _EMPTY_FROZENSET)
        root.definitely_declared_names = set(_compute_definitely_declared_names(stmts))
        self._finalize_tree(root)
        root.node_map = self.node_map
        return root

    @staticmethod
    def _walrus_target_scope(scope: BoundScope) -> BoundScope:
        # GeneratorExp creates a nested function scope, so PEP 572 bindings target the enclosing non-genexpr scope.
        cur = scope
        while cur.parent is not None and cur.name == "<genexpr>":
            cur = cur.parent
        return cur

    @staticmethod
    def _type_checking_constant(node: ast.expr, scope: BoundScope) -> Optional[bool]:
        if isinstance(node, ast.Name) and node.id in scope.type_checking_names:
            return False
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "TYPE_CHECKING"
            and isinstance(node.value, ast.Name)
            and node.value.id in scope.typing_module_names
        ):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sub = _ScopeBinder._type_checking_constant(node.operand, scope)
            return None if sub is None else not sub
        return None

    def _scan_expr(
        self,
        expr: Optional[ast.expr],
        scope: BoundScope,
        comp_targets: FrozenSet[str] = _EMPTY_FROZENSET,
        in_bare_descriptor_decorator: bool = False,
    ) -> None:
        if expr is None:
            return
        if in_bare_descriptor_decorator and type(expr) is _Name:
            nid = expr.id
            if not comp_targets or nid not in comp_targets:
                if nid in _DYNAMIC_EXEC_NAMES:
                    scope.has_dynamic_exec = True
                ctx_type = type(expr.ctx)
                if ctx_type is _Load:
                    scope.loaded_names.add(nid)
                elif ctx_type is _Store:
                    scope.bound_names.add(nid)
                elif ctx_type is _Del:
                    scope.deleted_names.add(nid)
                    scope.bound_names.add(nid)
            return

        dyn_names = _DYNAMIC_EXEC_NAMES
        loaded_add = scope.loaded_names.add
        non_desc_add = scope.non_descriptor_loaded_names.add
        bound_add = scope.bound_names.add
        deleted_add = scope.deleted_names.add
        has_ct = bool(comp_targets)

        name_cls = _Name
        load_cls = _Load
        store_cls = _Store
        del_cls = _Del
        const_cls = _Constant
        attr_cls = _Attribute
        call_cls = _Call
        binop_cls = _BinOp
        boolop_cls = _BoolOp
        compare_cls = _Compare
        unary_cls = _UnaryOp
        subscr_cls = _Subscript
        tuple_cls = _Tuple
        list_cls = _List
        dict_cls = _Dict
        set_cls = _Set
        ifexp_cls = _IfExp
        joined_cls = _JoinedStr
        fval_cls = _FormattedValue
        await_cls = _Await
        starred_cls = _Starred
        slice_cls = _Slice
        kw_cls = _Keyword
        named_cls = _NamedExpr
        lambda_cls = _Lambda
        genexp_cls = _GeneratorExp
        listcomp_cls = _ListComp
        setcomp_cls = _SetComp
        dictcomp_cls = _DictComp
        yield_cls = _Yield
        yieldfrom_cls = _YieldFrom

        stack: List[ast.AST] = [expr]
        stack_pop = stack.pop
        stack_append = stack.append
        stack_extend = stack.extend

        while stack:
            cur = stack_pop()
            cur_type = type(cur)
            if cur_type is name_cls:
                nid = cur.id
                if has_ct and nid in comp_targets:
                    continue
                if nid in dyn_names:
                    scope.has_dynamic_exec = True
                ctx_type = type(cur.ctx)
                if ctx_type is load_cls:
                    loaded_add(nid)
                    non_desc_add(nid)
                elif ctx_type is store_cls:
                    bound_add(nid)
                elif ctx_type is del_cls:
                    deleted_add(nid)
                    bound_add(nid)
                continue
            if cur_type is const_cls:
                continue
            if cur_type is attr_cls:
                if cur.attr in dyn_names:
                    scope.has_dynamic_exec = True
                stack_append(cur.value)
                continue
            if cur_type is call_cls:
                kws = cur.keywords
                if kws:
                    for i in range(len(kws) - 1, -1, -1):
                        stack_append(kws[i].value)
                args = cur.args
                if args:
                    stack_extend(reversed(args))
                stack_append(cur.func)
                continue
            if cur_type is binop_cls:
                stack_append(cur.right)
                stack_append(cur.left)
                continue
            if cur_type is subscr_cls:
                stack_append(cur.slice)
                stack_append(cur.value)
                continue
            if cur_type is tuple_cls or cur_type is list_cls or cur_type is set_cls:
                elts = cur.elts
                if elts:
                    stack_extend(reversed(elts))
                continue
            if cur_type is dict_cls:
                keys = cur.keys
                values = cur.values
                for i in range(len(keys) - 1, -1, -1):
                    v = values[i]
                    if v is not None:
                        stack_append(v)
                    k = keys[i]
                    if k is not None:
                        stack_append(k)
                continue
            if cur_type is compare_cls:
                comps = cur.comparators
                if comps:
                    stack_extend(reversed(comps))
                stack_append(cur.left)
                continue
            if cur_type is boolop_cls:
                vals = cur.values
                if vals:
                    stack_extend(reversed(vals))
                continue
            if cur_type is unary_cls:
                stack_append(cur.operand)
                continue
            if cur_type is ifexp_cls:
                stack_append(cur.orelse)
                stack_append(cur.body)
                stack_append(cur.test)
                continue
            if cur_type is joined_cls:
                vals = cur.values
                if vals:
                    stack_extend(reversed(vals))
                continue
            if cur_type is fval_cls:
                fspec = cur.format_spec
                if fspec is not None:
                    stack_append(fspec)
                stack_append(cur.value)
                continue
            if cur_type is await_cls or cur_type is starred_cls:
                stack_append(cur.value)
                continue
            if cur_type is slice_cls:
                if cur.step is not None:
                    stack_append(cur.step)
                if cur.upper is not None:
                    stack_append(cur.upper)
                if cur.lower is not None:
                    stack_append(cur.lower)
                continue
            if cur_type is kw_cls:
                stack_append(cur.value)
                continue
            if cur_type is named_cls:
                if type(cur.target) is name_cls:
                    walrus_owner = self._walrus_target_scope(scope)
                    walrus_owner.bound_names.add(cur.target.id)
                    self._record_module_write(walrus_owner, cur.target.id)
                    if walrus_owner is not scope:
                        if walrus_owner.kind in ("function", "class"):
                            scope.nonlocals.add(cur.target.id)
                        else:
                            scope.globals.add(cur.target.id)
                stack_append(cur.value)
                continue
            if cur_type is lambda_cls:
                for default_expr in cur.args.defaults:
                    self._scan_expr(default_expr, scope, comp_targets)
                for kw_default in cur.args.kw_defaults:
                    if kw_default is not None:
                        self._scan_expr(kw_default, scope, comp_targets)
                line = getattr(cur, "lineno", 0)
                col = getattr(cur, "col_offset", 0)
                qual = self._unique_qualname(f"{scope.qualname}.<lambda>@{line}:{col}")
                arg_names, param_kinds = _extract_param_specs(cur.args)
                child = BoundScope(
                    node=cur,
                    qualname=qual,
                    name="<lambda>",
                    kind="function",
                    span=SourceSpan.from_node(cur, filename=self.filename, qualname=qual),
                    parent=scope,
                    arg_names=arg_names,
                    param_kinds=param_kinds,
                    is_lambda=True,
                    typing_module_names=(
                        scope.typing_module_names.copy() if scope.typing_module_names else set()
                    ),
                    typing_overload_names=(
                        scope.typing_overload_names.copy() if scope.typing_overload_names else set()
                    ),
                    type_checking_names=(
                        scope.type_checking_names.copy() if scope.type_checking_names else set()
                    ),
                )
                scope.children.append(child)
                self.node_map[id(cur)] = child
                self._scan_expr(cur.body, child, _EMPTY_FROZENSET)
                continue
            if cur_type is genexp_cls:
                if cur.generators:
                    self._scan_expr(cur.generators[0].iter, scope, comp_targets)
                line = getattr(cur, "lineno", 0)
                col = getattr(cur, "col_offset", 0)
                qual = self._unique_qualname(f"{scope.qualname}.<genexpr>@{line}:{col}")
                is_async = any(getattr(gen, "is_async", 0) for gen in cur.generators)
                if not is_async:
                    roots: List[ast.AST] = [cur.elt]
                    for g in cur.generators:
                        if g.ifs:
                            roots.extend(g.ifs)
                    is_async = _contains_await(roots)
                child = BoundScope(
                    node=cur,
                    qualname=qual,
                    name="<genexpr>",
                    kind="function",
                    span=SourceSpan.from_node(cur, filename=self.filename, qualname=qual),
                    parent=scope,
                    is_async=is_async,
                    is_generator=True,
                    typing_module_names=(
                        scope.typing_module_names.copy() if scope.typing_module_names else set()
                    ),
                    typing_overload_names=(
                        scope.typing_overload_names.copy() if scope.typing_overload_names else set()
                    ),
                    type_checking_names=(
                        scope.type_checking_names.copy() if scope.type_checking_names else set()
                    ),
                )
                scope.children.append(child)
                self.node_map[id(cur)] = child
                inner_targets: Set[str] = set()
                for idx, comp in enumerate(cur.generators):
                    if idx > 0:
                        self._scan_expr(
                            comp.iter,
                            child,
                            frozenset(inner_targets) if inner_targets else _EMPTY_FROZENSET,
                        )
                    t_names = _iter_target_names(comp.target)
                    inner_targets.update(t_names)
                    child.bound_names.update(t_names)
                    inner_frozen = frozenset(inner_targets) if inner_targets else _EMPTY_FROZENSET
                    for cond in comp.ifs:
                        self._scan_expr(cond, child, inner_frozen)
                self._scan_expr(
                    cur.elt,
                    child,
                    frozenset(inner_targets) if inner_targets else _EMPTY_FROZENSET,
                )
                continue
            if cur_type is listcomp_cls or cur_type is setcomp_cls or cur_type is dictcomp_cls:
                local_targets = set(comp_targets)
                for comp in cur.generators:
                    local_frozen = frozenset(local_targets) if local_targets else _EMPTY_FROZENSET
                    self._scan_expr(comp.iter, scope, local_frozen)
                    local_targets.update(_iter_target_names(comp.target))
                    local_frozen = frozenset(local_targets) if local_targets else _EMPTY_FROZENSET
                    for cond in comp.ifs:
                        self._scan_expr(cond, scope, local_frozen)
                local_frozen = frozenset(local_targets) if local_targets else _EMPTY_FROZENSET
                if cur_type is dictcomp_cls:
                    self._scan_expr(cur.key, scope, local_frozen)
                    self._scan_expr(cur.value, scope, local_frozen)
                else:
                    self._scan_expr(cur.elt, scope, local_frozen)
                continue
            if cur_type is yield_cls or cur_type is yieldfrom_cls:
                scope.is_generator = True
                if cur.value is not None:
                    stack_append(cur.value)
                continue
            children = list(_ITER_CHILD_NODES(cur))
            if children:
                stack_extend(reversed(children))

    def _scan_stmt_list(
        self,
        stmts: Sequence[ast.stmt],
        scope: BoundScope,
        comp_targets: FrozenSet[str] = _EMPTY_FROZENSET,
    ) -> None:
        if not stmts:
            return
        skipped = shadowed_overload_indices(
            stmts, scope.typing_module_names, scope.typing_overload_names
        )
        if not skipped:
            for stmt in stmts:
                self._scan_stmt(stmt, scope, comp_targets)
            return
        for idx, stmt in enumerate(stmts):
            if idx in skipped:
                continue
            self._scan_stmt(stmt, scope, comp_targets)

    def _scan_stmt(
        self,
        stmt: ast.stmt,
        scope: BoundScope,
        comp_targets: FrozenSet[str] = _EMPTY_FROZENSET,
    ) -> None:
        stmt_type = type(stmt)
        if stmt_type is _Expr:
            self._scan_expr(stmt.value, scope, comp_targets)
            return

        if stmt_type is _Assign:
            self._scan_expr(stmt.value, scope, comp_targets)
            for target in stmt.targets:
                self._scan_target(target, scope, comp_targets)
            return

        if stmt_type is _Return:
            if stmt.value is not None:
                self._scan_expr(stmt.value, scope, comp_targets)
            return

        if stmt_type is _If:
            cur_if: Optional[ast.If] = stmt
            while cur_if is not None:
                tc_val = self._type_checking_constant(cur_if.test, scope)
                if tc_val is not None:
                    chosen = cur_if.body if tc_val else cur_if.orelse
                    if len(chosen) == 1 and type(chosen[0]) is _If:
                        cur_if = chosen[0]
                        continue
                    self._scan_stmt_list(chosen, scope, comp_targets)
                    return
                self._scan_expr(cur_if.test, scope, comp_targets)
                self._cf_depth += 1
                try:
                    self._scan_stmt_list(cur_if.body, scope, comp_targets)
                finally:
                    self._cf_depth -= 1
                if len(cur_if.orelse) == 1 and type(cur_if.orelse[0]) is _If:
                    cur_if = cur_if.orelse[0]
                    continue
                self._cf_depth += 1
                try:
                    self._scan_stmt_list(cur_if.orelse, scope, comp_targets)
                finally:
                    self._cf_depth -= 1
                return
            return

        if stmt_type is _FunctionDef or stmt_type is _AsyncFunctionDef:
            scope.bound_names.add(stmt.name)
            self._record_module_write(scope, stmt.name)
            decs = stmt.decorator_list
            is_staticmethod = False
            is_classmethod = False
            is_property_getter = False
            is_getter = is_setter = is_deleter = False
            is_overload = False
            base_qual = f"{scope.qualname}.{stmt.name}"
            if decs:
                desc_names = _DESCRIPTOR_NAMES
                acc_attrs = _ACCESSOR_ATTRS
                ovl_names = scope.typing_overload_names
                mod_names = scope.typing_module_names
                has_non_descriptor_decorator = False
                saw_staticmethod = False
                saw_classmethod = False
                saw_property = False
                saw_accessor = False
                for dec in decs:
                    dec_type = type(dec)
                    if dec_type is _Name:
                        did = dec.id
                        if did in desc_names:
                            if did == "staticmethod":
                                saw_staticmethod = True
                            elif did == "classmethod":
                                saw_classmethod = True
                            else:
                                saw_property = True
                        else:
                            has_non_descriptor_decorator = True
                        if did in ovl_names:
                            is_overload = True
                    elif dec_type is _Attribute:
                        dattr = dec.attr
                        if dattr in acc_attrs:
                            if not saw_accessor:
                                saw_accessor = True
                                base_qual = f"{base_qual}.{dattr}"
                                if dattr == "getter":
                                    is_getter = True
                                elif dattr == "setter":
                                    is_setter = True
                                else:
                                    is_deleter = True
                        else:
                            has_non_descriptor_decorator = True
                        if dattr == "overload" and type(dec.value) is _Name:
                            if dec.value.id in mod_names:
                                is_overload = True
                    else:
                        has_non_descriptor_decorator = True
                all_desc = not has_non_descriptor_decorator
                for dec in decs:
                    self._scan_expr(
                        dec,
                        scope,
                        comp_targets,
                        all_desc and type(dec) is _Name and dec.id in desc_names,
                    )
                if all_desc:
                    is_staticmethod = saw_staticmethod
                    is_classmethod = saw_classmethod
                    is_property_getter = is_getter or saw_property
                else:
                    is_property_getter = is_getter
            if not is_classmethod and (
                scope.kind == "class"
                and stmt.name in {"__class_getitem__", "__init_subclass__"}
                and not (
                    decs
                    and any(
                        not (
                            (type(d) is _Name and d.id in _DESCRIPTOR_NAMES)
                            or (type(d) is _Attribute and d.attr in _ACCESSOR_ATTRS)
                        )
                        for d in decs
                    )
                )
            ):
                is_classmethod = True

            s_args = stmt.args
            for default_expr in s_args.defaults:
                self._scan_expr(default_expr, scope, comp_targets)
            for kw_default in s_args.kw_defaults:
                if kw_default is not None:
                    self._scan_expr(kw_default, scope, comp_targets)
            all_args: List[ast.arg] = []
            if s_args.posonlyargs:
                all_args.extend(s_args.posonlyargs)
            if s_args.args:
                all_args.extend(s_args.args)
            if s_args.kwonlyargs:
                all_args.extend(s_args.kwonlyargs)
            if s_args.vararg is not None:
                all_args.append(s_args.vararg)
            if s_args.kwarg is not None:
                all_args.append(s_args.kwarg)
            param_annotation_texts: Dict[str, str] = {}
            for arg in all_args:
                ann = arg.annotation
                if ann is not None:
                    self._scan_expr(ann, scope, comp_targets)
                    ann_text = safe_unparse(ann)
                    if ann_text is not None:
                        param_annotation_texts[arg.arg] = ann_text
            if stmt.returns is not None:
                self._scan_expr(stmt.returns, scope, comp_targets)

            type_params = getattr(stmt, "type_params", ()) or ()
            tp_names: List[str] = []
            for tp in type_params:
                tp_names.append(tp.name)
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets)

            qual = self._unique_qualname(base_qual)
            arg_names, param_kinds = _extract_param_specs(s_args)
            return_annotation_text = (
                safe_unparse(stmt.returns) if stmt.returns is not None else None
            )
            is_stub_body = is_stub_body_stmts(stmt.body)
            child = BoundScope(
                node=stmt,
                qualname=qual,
                name=stmt.name,
                kind="function",
                span=SourceSpan.from_node(stmt, filename=self.filename, qualname=qual),
                parent=scope,
                docstring=ast.get_docstring(stmt) if _has_docstring_candidate(stmt.body) else None,
                arg_names=arg_names,
                param_kinds=param_kinds,
                type_param_names=tuple(tp_names) if tp_names else (),
                is_async=stmt_type is _AsyncFunctionDef,
                is_method=scope.kind == "class",
                is_staticmethod=is_staticmethod,
                is_classmethod=is_classmethod,
                is_property_getter=is_property_getter,
                is_property_setter=is_setter,
                is_property_deleter=is_deleter,
                is_overload=is_overload,
                is_stub_body=is_stub_body,
                param_annotation_texts=param_annotation_texts,
                return_annotation_text=return_annotation_text,
                decorator_labels=(tuple(safe_unparse(d) or "" for d in decs) if decs else ()),
                typing_module_names=(
                    scope.typing_module_names.copy() if scope.typing_module_names else set()
                ),
                typing_overload_names=(
                    scope.typing_overload_names.copy() if scope.typing_overload_names else set()
                ),
                type_checking_names=(
                    scope.type_checking_names.copy() if scope.type_checking_names else set()
                ),
                typing_base_names=(
                    scope.typing_base_names.copy() if scope.typing_base_names else set()
                ),
                typing_namedtuple_names=(
                    scope.typing_namedtuple_names.copy() if scope.typing_namedtuple_names else set()
                ),
                typing_typeddict_names=(
                    scope.typing_typeddict_names.copy() if scope.typing_typeddict_names else set()
                ),
                typing_protocol_names=(
                    scope.typing_protocol_names.copy() if scope.typing_protocol_names else set()
                ),
            )
            scope.children.append(child)
            self.node_map[id(stmt)] = child
            self._scan_stmt_list(stmt.body, child, _EMPTY_FROZENSET)
            return

        if stmt_type is _ClassDef:
            scope.bound_names.add(stmt.name)
            self._record_module_write(scope, stmt.name)
            decs = stmt.decorator_list
            for dec in decs:
                self._scan_expr(dec, scope, comp_targets)
            for base in stmt.bases:
                self._scan_expr(base, scope, comp_targets)
            for kw in stmt.keywords:
                self._scan_expr(kw.value, scope, comp_targets)

            type_params = getattr(stmt, "type_params", ()) or ()
            tp_names = []
            for tp in type_params:
                tp_names.append(tp.name)
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets)

            qual = self._unique_qualname(f"{scope.qualname}.{stmt.name}")
            raw_base_texts = tuple(
                text for base in stmt.bases if (text := safe_unparse(base)) is not None
            )
            metaclass_text = next(
                (safe_unparse(kw.value) for kw in stmt.keywords if kw.arg == "metaclass"),
                None,
            )
            is_dc, is_nt, is_td, is_proto, defines_init, fields, match_args = (
                _extract_class_metadata(
                    stmt,
                    typing_namedtuple_names=(
                        frozenset(scope.typing_namedtuple_names)
                        if scope.typing_namedtuple_names
                        else _EMPTY_FROZENSET
                    ),
                    typing_typeddict_names=(
                        frozenset(scope.typing_typeddict_names)
                        if scope.typing_typeddict_names
                        else _EMPTY_FROZENSET
                    ),
                    typing_protocol_names=(
                        frozenset(scope.typing_protocol_names)
                        if scope.typing_protocol_names
                        else _EMPTY_FROZENSET
                    ),
                )
            )
            child = BoundScope(
                node=stmt,
                qualname=qual,
                name=stmt.name,
                kind="class",
                span=SourceSpan.from_node(stmt, filename=self.filename, qualname=qual),
                parent=scope,
                docstring=ast.get_docstring(stmt) if _has_docstring_candidate(stmt.body) else None,
                type_param_names=tuple(tp_names) if tp_names else (),
                definitely_declared_names=set(_compute_definitely_declared_names(stmt.body)),
                is_dataclass=is_dc,
                is_namedtuple=is_nt,
                is_typeddict=is_td,
                is_protocol=is_proto,
                defines_init=defines_init,
                class_fields=fields,
                match_args=match_args,
                raw_base_texts=raw_base_texts,
                metaclass_text=metaclass_text,
                decorator_labels=(tuple(safe_unparse(d) or "" for d in decs) if decs else ()),
                typing_module_names=(
                    scope.typing_module_names.copy() if scope.typing_module_names else set()
                ),
                typing_overload_names=(
                    scope.typing_overload_names.copy() if scope.typing_overload_names else set()
                ),
                type_checking_names=(
                    scope.type_checking_names.copy() if scope.type_checking_names else set()
                ),
                typing_base_names=(
                    scope.typing_base_names.copy() if scope.typing_base_names else set()
                ),
                typing_namedtuple_names=(
                    scope.typing_namedtuple_names.copy() if scope.typing_namedtuple_names else set()
                ),
                typing_typeddict_names=(
                    scope.typing_typeddict_names.copy() if scope.typing_typeddict_names else set()
                ),
                typing_protocol_names=(
                    scope.typing_protocol_names.copy() if scope.typing_protocol_names else set()
                ),
            )
            scope.children.append(child)
            self.node_map[id(stmt)] = child
            self._scan_stmt_list(stmt.body, child, _EMPTY_FROZENSET)
            return

        if stmt_type is _Global:
            scope.globals.update(stmt.names)
            return

        if stmt_type is _Nonlocal:
            scope.nonlocals.update(stmt.names)
            return

        if stmt_type is _Import:
            for alias in stmt.names:
                if alias.asname:
                    bound = alias.asname
                else:
                    bound = alias.name.split(".", 1)[0]
                scope.bound_names.add(bound)
                self._record_module_write(scope, bound)
                if alias.name in _TYPING_MODULES:
                    scope.typing_module_names.add(alias.asname or alias.name)
            return

        if stmt_type is _ImportFrom:
            for alias in stmt.names:
                if alias.name == "*":
                    scope.has_star_import = True
                else:
                    bound = alias.asname or alias.name
                    scope.bound_names.add(bound)
                    self._record_module_write(scope, bound)
                if stmt.level == 0 and stmt.module in _TYPING_MODULES:
                    bound = alias.asname or alias.name
                    if alias.name == "TYPE_CHECKING":
                        scope.type_checking_names.add(bound)
                    elif alias.name == "overload":
                        scope.typing_overload_names.add(bound)
                    if alias.name in _TYPING_ONLY_BASES:
                        scope.typing_base_names.add(bound)
                    if alias.name == "NamedTuple":
                        scope.typing_namedtuple_names.add(bound)
                    elif alias.name == "TypedDict":
                        scope.typing_typeddict_names.add(bound)
                    elif alias.name == "Protocol":
                        scope.typing_protocol_names.add(bound)
                    if alias.name == "*":
                        scope.type_checking_names.add("TYPE_CHECKING")
                        scope.typing_overload_names.add("overload")
                        scope.typing_base_names.update(_TYPING_ONLY_BASES)
                        scope.typing_namedtuple_names.add("NamedTuple")
                        scope.typing_typeddict_names.add("TypedDict")
                        scope.typing_protocol_names.add("Protocol")
            return

        if stmt_type is _AnnAssign:
            if stmt.value is not None:
                self._scan_expr(stmt.value, scope, comp_targets)
            self._scan_expr(stmt.annotation, scope, comp_targets)
            if type(stmt.target) is _Name:
                scope.bound_names.add(stmt.target.id)
                if stmt.value is not None:
                    self._record_module_write(scope, stmt.target.id)
            else:
                self._scan_target(stmt.target, scope, comp_targets)
            return

        if stmt_type is _AugAssign:
            if type(stmt.target) is _Name:
                scope.loaded_names.add(stmt.target.id)
                scope.non_descriptor_loaded_names.add(stmt.target.id)
                scope.bound_names.add(stmt.target.id)
                self._record_module_write(scope, stmt.target.id)
            else:
                self._scan_target(stmt.target, scope, comp_targets)
            self._scan_expr(stmt.value, scope, comp_targets)
            return

        if _TypeAlias is not None and stmt_type is _TypeAlias:
            scope.bound_names.add(stmt.name.id)
            self._record_module_write(scope, stmt.name.id)
            for tp in getattr(stmt, "type_params", ()) or ():
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets)
            self._scan_expr(stmt.value, scope, comp_targets)
            return

        if stmt_type is _Delete:
            for target in stmt.targets:
                self._scan_target(target, scope, comp_targets)
            return

        if stmt_type is _For or stmt_type is _AsyncFor:
            self._scan_expr(stmt.iter, scope, comp_targets)
            self._cf_depth += 1
            try:
                self._scan_target(stmt.target, scope, comp_targets)
                self._scan_stmt_list(stmt.body, scope, comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if stmt_type is _While:
            self._scan_expr(stmt.test, scope, comp_targets)
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if stmt_type is _With or stmt_type is _AsyncWith:
            for item in stmt.items:
                self._scan_expr(item.context_expr, scope, comp_targets)
                if item.optional_vars is not None:
                    self._scan_target(item.optional_vars, scope, comp_targets)
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if stmt_type is _Try or stmt_type is _TryStar:
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets)
                for handler in stmt.handlers:
                    if handler.type is not None:
                        self._scan_expr(handler.type, scope, comp_targets)
                    if handler.name:
                        scope.bound_names.add(handler.name)
                        self._record_module_write(scope, handler.name)
                    self._scan_stmt_list(handler.body, scope, comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets)
                self._scan_stmt_list(stmt.finalbody, scope, comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if _Match is not None and stmt_type is _Match:
            self._scan_expr(stmt.subject, scope, comp_targets)
            self._cf_depth += 1
            try:
                for case in stmt.cases:
                    matched_names = _collect_match_pattern_names(case.pattern)
                    scope.bound_names.update(matched_names)
                    for mname in matched_names:
                        self._record_module_write(scope, mname)
                    self._scan_match_pattern_exprs(case.pattern, scope, comp_targets)
                    if case.guard is not None:
                        self._scan_expr(case.guard, scope, comp_targets)
                    self._scan_stmt_list(case.body, scope, comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if stmt_type is _Raise:
            if stmt.exc is not None:
                self._scan_expr(stmt.exc, scope, comp_targets)
            if stmt.cause is not None:
                self._scan_expr(stmt.cause, scope, comp_targets)
            return

        if stmt_type is _Assert:
            self._scan_expr(stmt.test, scope, comp_targets)
            if stmt.msg is not None:
                self._scan_expr(stmt.msg, scope, comp_targets)
            return

    def _scan_target(
        self,
        target: ast.AST,
        scope: BoundScope,
        comp_targets: FrozenSet[str] = _EMPTY_FROZENSET,
    ) -> None:
        t_type = type(target)
        if t_type is _Name:
            if not comp_targets or target.id not in comp_targets:
                scope.bound_names.add(target.id)
                if type(target.ctx) is _Del:
                    scope.deleted_names.add(target.id)
                else:
                    self._record_module_write(scope, target.id)
            return
        if t_type is _Tuple or t_type is _List:
            for elt in target.elts:
                self._scan_target(elt, scope, comp_targets)
            return
        if t_type is _Starred:
            self._scan_target(target.value, scope, comp_targets)
            return
        if t_type is _Attribute:
            self._scan_expr(target.value, scope, comp_targets)
            return
        if t_type is _Subscript:
            self._scan_expr(target.value, scope, comp_targets)
            self._scan_expr(target.slice, scope, comp_targets)
            return

    def _scan_match_pattern_exprs(
        self,
        pattern: ast.AST,
        scope: BoundScope,
        comp_targets: FrozenSet[str] = _EMPTY_FROZENSET,
    ) -> None:
        if isinstance(pattern, ast.MatchValue):
            self._scan_expr(pattern.value, scope, comp_targets)
        elif isinstance(pattern, ast.MatchClass):
            scope.loaded_names.add("isinstance")
            self._scan_expr(pattern.cls, scope, comp_targets)
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets)
            for p in pattern.kwd_patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets)
        elif isinstance(pattern, ast.MatchMapping):
            for k in pattern.keys:
                self._scan_expr(k, scope, comp_targets)
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets)
        elif isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets)
        elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
            self._scan_match_pattern_exprs(pattern.pattern, scope, comp_targets)

    def _finalize_tree(self, root: BoundScope) -> None:
        all_scopes: List[BoundScope] = []
        stack = [root]
        while stack:
            cur = stack.pop()
            all_scopes.append(cur)
            cur.locals = (cur.bound_names | set(cur.arg_names) | set(cur.type_param_names)) - (
                cur.globals | cur.nonlocals
            )
            if cur is not root:
                root.subscope_mutated_globals.update(cur.globals)
                if cur.has_dynamic_exec:
                    root.has_dynamic_exec = True
            stack.extend(reversed(cur.children))

        # Bottom-up free/cell variable propagation respecting Python class-body exclusion.
        for scope in reversed(all_scopes):
            if scope.parent is None:
                continue
            referenced = (
                (scope.loaded_names | scope.bound_names | scope.deleted_names | scope.nonlocals)
                - scope.locals
                - scope.globals
            )
            referenced.update(scope.nonlocals)
            for name in referenced:
                is_nonlocal = name in scope.nonlocals
                anc = scope.parent
                path: List[BoundScope] = []
                owner: Optional[BoundScope] = None
                while anc is not None:
                    if name in anc.globals and not is_nonlocal:
                        break
                    if anc.kind == "function" and name in anc.locals:
                        owner = anc
                        break
                    path.append(anc)
                    anc = anc.parent
                if owner is not None:
                    owner.cell_vars.add(name)
                    scope.free_vars.add(name)
                    for mid in path:
                        if mid.kind != "class":
                            mid.free_vars.add(name)
                elif not is_nonlocal:
                    root.subscope_read_globals.add(name)
                    scope.implicit_globals.add(name)
            root.subscope_read_globals.update(scope.globals)
            # Propagate nested child's already-resolved free variables upwards if not locally bound here.
            for name in list(scope.free_vars):
                if name in scope.locals or name in scope.globals:
                    continue
                if scope.parent is not None and scope.parent.kind == "function":
                    if name in scope.parent.locals:
                        scope.parent.cell_vars.add(name)
                    elif name not in scope.parent.globals:
                        scope.parent.free_vars.add(name)


def bind_module_scopes(
    tree: ast.Module,
    *,
    qualname: str,
    name: Optional[str] = None,
    filename: str = "<module>",
) -> BoundScope:
    """Run Pass C1 lexical scope binding over a module AST."""
    mod_name = name if name is not None else qualname.rsplit(".", 1)[-1]
    return _ScopeBinder(filename).bind_module(tree, qualname, mod_name)


def bind_statements_scope(
    stmts: Sequence[ast.stmt],
    *,
    qualname: str,
    filename: str = "<dynamic>",
    kind: Literal["module", "function", "class"] = "module",
    parent_lexical: Optional[ScopeLexicalInfo] = None,
) -> BoundScope:
    """Run Pass C1 lexical scope binding over dynamic ``eval``/``exec`` statements."""
    return _ScopeBinder(filename, parent_lexical=parent_lexical).bind_statements(
        stmts, qualname, qualname.rsplit(".", 1)[-1], kind
    )
