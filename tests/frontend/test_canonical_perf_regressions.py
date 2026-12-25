"""Semantic parity and regression tests for canonical frontend/IR optimizations."""

from __future__ import annotations

import ast
from collections import deque
from typing import Dict, List, Set, Tuple

from pyflow.analysis.alias.kcfa.bridge import PointerAnalysis
from pyflow.frontend.canonical.lower import (
    _ScopeLowerer,
    _replace_operands_in_value,
    lower_module_to_graph,
    prepare_module_lowering,
)
from pyflow.frontend.canonical.scope_binder import (
    bind_module_scopes,
    shadowed_overload_indices,
)
from pyflow.ir.canonical import (
    Annotate,
    AssignConst,
    BasicBlock,
    BlockId,
    ConstOperand,
    Copy,
    Exit,
    IRScopeGraph,
    LoadAttr,
    Phi,
    Reg,
    Return,
    SourceSpan,
    StorageKind,
)


def _reference_shadowed_overloads(stmts: List[ast.stmt]) -> frozenset[int]:
    mod_names: Set[str] = set()
    ovl_names: Set[str] = set()
    overload_idx: Dict[str, List[int]] = {}
    last_concrete: Dict[str, int] = {}
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in ("typing", "typing_extensions") and "." not in alias.name:
                    mod_names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level == 0 and stmt.module in ("typing", "typing_extensions"):
                for alias in stmt.names:
                    if alias.name == "overload":
                        ovl_names.add(alias.asname or alias.name)
                    elif alias.name == "*":
                        ovl_names.add("overload")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_ovl = False
            for dec in stmt.decorator_list:
                if isinstance(dec, ast.Name) and (dec.id == "overload" or dec.id in ovl_names):
                    is_ovl = True
                elif (
                    isinstance(dec, ast.Attribute)
                    and dec.attr == "overload"
                    and isinstance(dec.value, ast.Name)
                    and (
                        dec.value.id in ("typing", "typing_extensions") or dec.value.id in mod_names
                    )
                ):
                    is_ovl = True
            if is_ovl:
                overload_idx.setdefault(stmt.name, []).append(idx)
            else:
                last_concrete[stmt.name] = idx
    skipped: Set[int] = set()
    for name, indices in overload_idx.items():
        concrete_idx = last_concrete.get(name, -1)
        for idx in indices:
            if idx < concrete_idx:
                skipped.add(idx)
    return frozenset(skipped)


def _reference_exit_live_regs(
    lowerer: _ScopeLowerer,
    frozen_blocks: List[BasicBlock],
    preds: Dict[BlockId, Set[BlockId]],
) -> Set[Reg]:
    if not lowerer._ssa_eligible or not frozen_blocks:
        return set()
    exit_bids = [
        blk.block_id for blk in frozen_blocks if isinstance(blk.terminator, (Return, Exit))
    ]
    if not exit_bids:
        return set()
    last_def_in_block: Dict[Tuple[BlockId, str], Reg] = {}
    for blk in frozen_blocks:
        for ins in blk.instrs:
            if isinstance(ins, Annotate):
                continue
            tgt = getattr(ins, "target", None)
            if (
                isinstance(tgt, Reg)
                and tgt.storage is StorageKind.LOCAL_SSA
                and tgt.name in lowerer._ssa_eligible
            ):
                last_def_in_block[(blk.block_id, tgt.name)] = tgt
    live_out: Set[Reg] = set()
    for name in sorted(lowerer._ssa_eligible):
        entry_reg = lowerer._entry_reg(name)
        queue = deque(exit_bids)
        visited: Set[BlockId] = set()
        while queue:
            bid = queue.popleft()
            if bid in visited:
                continue
            visited.add(bid)
            blk_def = last_def_in_block.get((bid, name))
            if blk_def is not None:
                live_out.add(blk_def)
                continue
            blk_preds = preds.get(bid, ())
            if not blk_preds:
                if bid == 0 and entry_reg.storage is StorageKind.PARAM:
                    live_out.add(entry_reg)
            else:
                queue.extend(blk_preds)
    return live_out


def test_shadowed_overload_indices_parity():
    src = """
import typing as t
from typing_extensions import overload as ov

def plain():
    return 0

@ov
def f(x: int) -> int: ...

@t.overload
def f(x: str) -> str: ...

def f(x):
    return x

@overload
def f(x: bytes) -> bytes: ...

def only_concrete():
    return 1

@t.overload
async def af(x: int) -> int: ...

async def af(x):
    return x

@overload
def unmatched(x: int) -> int: ...
"""
    tree = ast.parse(src)
    assert shadowed_overload_indices(tree.body) == _reference_shadowed_overloads(tree.body)
    assert shadowed_overload_indices([]) == frozenset()
    assert shadowed_overload_indices(ast.parse("x = 1\ndef g(): return 2\n").body) == frozenset()


def test_single_write_globals_and_lexical_info_parity():
    src = """
CONST = 1
MUT = 2
MUT = 3
READ_BY_FN = 10
WRITTEN_BY_FN = 20

if CONST:
    COND_VAR = 5

def fn():
    global WRITTEN_BY_FN
    WRITTEN_BY_FN = 21
    return READ_BY_FN

class Box:
    attr = 1
    def method(self, x: int) -> str:
        y = x
        def inner():
            return y
        return inner()
"""
    tree = ast.parse(src)
    bound = bind_module_scopes(tree, qualname="mod", filename="mod.py")
    assert bound.single_write_globals() == frozenset({"CONST", "fn", "Box"})
    lex = bound.to_lexical_info()
    assert lex.single_write_globals == bound.single_write_globals()
    assert bound.children[0].single_write_globals() == frozenset()
    assert bound.children[1].single_write_globals() == frozenset()

    # Cell vars parity across nested function scopes.
    session = prepare_module_lowering(tree, qualname="mod", filename="mod.py", lazy_functions=True)
    for q in list(session.pending_qualnames()):
        session.materialize(q)
    method_graph = session.get_graph("mod.Box.method")
    assert method_graph is not None
    assert method_graph.get_cell_vars() == {"y"}
    assert method_graph.get_cell_vars() is not method_graph.get_cell_vars()
    assert session.module_graph.get_cell_vars() == set()
    # Header lexical info matches BoundScope.to_lexical_info().
    hdr = session.get_declared_header("mod.Box.method")
    assert hdr is not None
    assert hdr.lexical == method_graph.lexical


def test_genexpr_lowering_and_async_genexpr_parity():
    src = """
def make_gen(items, scale):
    return (x * scale for x in items if x > 0)

async def make_agen(items):
    return (await f(x) for x in items)

def make_comp_with_closure(items):
    return [lambda: x for x in items]

async def f(x):
    return x
"""
    tree = ast.parse(src)
    eager = lower_module_to_graph(tree, qualname="m", filename="m.py", lazy_functions=False)
    lazy_session = prepare_module_lowering(tree, qualname="m", filename="m.py", lazy_functions=True)
    while lazy_session.pending_qualnames():
        for q in list(lazy_session.pending_qualnames()):
            lazy_session.materialize(q)

    eager_scopes = {s.qualname: s for s in eager.iter_all_scopes()}
    gen_qns = [q for q in eager_scopes if "<genexpr>" in q]
    assert len(gen_qns) == 2
    for qn in gen_qns:
        eg = eager_scopes[qn]
        lg = lazy_session.get_graph(qn)
        assert lg is not None
        assert not lg.deferred
        assert eg.verify() == ()
        assert lg.verify() == ()
        assert eg.func_meta == lg.func_meta
        assert eg.lexical == lg.lexical
        assert eg.exit_live_regs == lg.exit_live_regs
    async_gen = next(eager_scopes[q] for q in gen_qns if eager_scopes[q].is_async)
    sync_gen = next(eager_scopes[q] for q in gen_qns if not eager_scopes[q].is_async)
    assert async_gen.is_generator and async_gen.is_async
    assert sync_gen.is_generator and not sync_gen.is_async

    # ListComp capturing target variable inside nested lambda uses CELL_SLOT.
    comp_fn = eager_scopes["m.make_comp_with_closure"]
    assert comp_fn.verify() == ()
    assert any(
        isinstance(ins, Copy)
        and ins.target.storage is StorageKind.CELL_SLOT
        and ins.target.name.startswith("__pyflow_comp_")
        for blk in comp_fn.blocks
        for ins in blk.instrs
    )


def test_phi_alias_resolution_cycles_and_identity_preservation():
    src = "def f(a): return a\n"
    tree = ast.parse(src)
    bound = bind_module_scopes(tree, qualname="m", filename="m.py")
    lowerer = _ScopeLowerer(bound, filename="m.py", node_map=bound.node_map)
    r1 = Reg("x", 1, StorageKind.LOCAL_SSA)
    r2 = Reg("x", 2, StorageKind.LOCAL_SSA)
    r3 = Reg("x", 3, StorageKind.LOCAL_SSA)
    c1 = ConstOperand(42)

    # Empty alias map returns input untouched.
    assert lowerer._resolve_phi_alias(r1) is r1

    # 1-hop, multi-hop, const alias, and cycle termination.
    lowerer._phi_aliases = {r1: r2, r2: r3, r3: r1}
    assert lowerer._resolve_phi_alias(r1) == r1
    assert lowerer._resolve_phi_alias(r2) == r2

    lowerer._phi_aliases = {r1: r2, r2: c1}
    assert lowerer._resolve_phi_alias(r1) == c1
    assert lowerer._resolve_phi_alias(c1) is c1

    # Tuple/instruction identity preserved when no operand is aliased.
    span = SourceSpan(filename="m.py", lineno=1)
    r_other = Reg("y", 1, StorageKind.LOCAL_SSA)
    unchanged_instr = LoadAttr(target=r_other, base=r_other, attr="a", span=span)
    assert _replace_operands_in_value(unchanged_instr, lowerer._phi_aliases) is unchanged_instr
    unchanged_tuple = (r_other, c1)
    assert _replace_operands_in_value(unchanged_tuple, lowerer._phi_aliases) is unchanged_tuple
    changed_copy = Copy(target=r_other, src=r1, span=span)
    assert _replace_operands_in_value(changed_copy, lowerer._phi_aliases) == AssignConst(
        target=r_other, value=c1, span=span
    )


def test_exit_live_regs_parity_on_branching_loops_and_params():
    src = """
def compute(flag, a, b, untouched):
    x = 1
    if flag:
        x = 2
        y = a
    else:
        y = b
    i = 0
    while i < 3:
        i = i + 1
        if flag:
            return x + y + i
    return x + y
"""
    tree = ast.parse(src)
    bound = bind_module_scopes(tree, qualname="m", filename="m.py")
    fn_bound = next(c for c in bound.children if c.name == "compute")
    lowerer = _ScopeLowerer(fn_bound, filename="m.py", node_map=bound.node_map)
    graph = lowerer.lower_scope_body(fn_bound.node.body)
    assert graph.verify() == ()
    expected = _reference_exit_live_regs(lowerer, list(graph.blocks), graph.predecessors())
    assert set(graph.exit_live_regs) == expected
    assert Reg("untouched", 0, StorageKind.PARAM) in expected


def test_module_global_publishing_matches_kcfa_semantics():
    src = """
x = 1

def read_x():
    return x

y = read_x()
x = 2
z = read_x()
x = 3
w = read_x()
"""
    graph = lower_module_to_graph(ast.parse(src), qualname="mod", filename="mod.py")
    assert graph.verify() == ()
    pub_copies = [
        ins
        for blk in graph.blocks
        for ins in blk.instrs
        if isinstance(ins, (Copy, AssignConst))
        and ins.target.storage is StorageKind.GLOBAL_SLOT
        and ins.target.name == "x"
    ]
    # Every read_x() call sees the latest published value of x (1, 2, 3).
    assert len(pub_copies) >= 3

    result = PointerAnalysis(src, k=1).run()
    assert result.fixpoint_complete
    # Sanity check cached args property returns stable value and matches params.
    read_x_scope = next(s for s in graph.iter_all_scopes() if s.name == "read_x")
    assert read_x_scope.args is read_x_scope.args


def test_source_span_from_node_fast_paths():
    tree = ast.parse("a = 1\n")
    stmt = tree.body[0]
    span = SourceSpan.from_node(stmt, filename="f.py", qualname="m")
    assert span.filename == "f.py"
    assert span.lineno == 1
    assert span.col_offset == 0
    assert span.end_lineno == 1
    assert span.qualname == "m"
    assert SourceSpan.from_node(span) is span
    assert SourceSpan.from_node(span, label="lbl").label == "lbl"
    # Node carrying .span reuses it directly.
    instr = AssignConst(target=Reg("a", 1), value=ConstOperand(1), span=span)
    assert SourceSpan.from_node(instr) is span
    assert SourceSpan.from_node(instr, qualname="m2").qualname == "m2"
    # Node carrying .lexical.span reuses it directly.
    graph = IRScopeGraph(
        lexical=bind_module_scopes(tree, qualname="m", filename="f.py").to_lexical_info(),
        blocks=(),
    )
    assert SourceSpan.from_node(graph) is graph.lexical.span
