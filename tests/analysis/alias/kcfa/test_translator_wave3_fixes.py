"""Regression and soundness tests for k-CFA translator wave-3 optimizations and P2 ops."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import AllocConstraint
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import AllocKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator import IRTranslator
from pyflow.ir.canonical import (
    AllocDict,
    BasicBlock,
    ConstOperand,
    Exit,
    IRScopeGraph,
    Reg,
    ScopeLexicalInfo,
    SourceSpan,
    StorageKind,
)


def _kinds(result, name: str) -> set[AllocKind]:
    out: set[AllocKind] = set()
    for obj in result.points_to(name):
        site = getattr(obj, "alloc_site", None)
        kind = getattr(site, "kind", None)
        if kind is not None:
            out.add(kind)
    if out:
        return out
    # Fallback when result.points_to() returns formatted descriptors instead of raw objects.
    for desc in result.points_to_name_union(name):
        for kind in AllocKind:
            if f"AllocKind.{kind.name}" in desc:
                out.add(kind)
    return out


def _has_alloc(result, name: str, marker: str) -> bool:
    return any(marker in desc for desc in result.points_to_name_union(name))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_operator_dict_list_tuple_precision_without_unknown(policy: str) -> None:
    src = """
class A: pass
class B: pass
class C: pass
class D: pass

def f(flag):
    a = A()
    b = B()
    c = C()
    d = D()

    d1 = {"a": a}
    d2 = {"b": b}
    m = d1 | d2
    ma = m["a"]
    mb = m["b"]
    m3 = m | {"c": c}
    m3a = m3["a"]
    m3c = m3["c"]

    d_same = {"a": a} | {"a": b}
    d_same_a = d_same["a"]

    xs = [a, b]
    ys = xs + [c]
    y0 = ys[0]
    y2 = ys[2]
    zs = ys + [d]
    z0 = zs[0]
    z3 = zs[3]

    t1 = (a, b)
    t2 = (c,)
    t = t1 + t2
    t0 = t[0]
    t2_v = t[2]
    t3 = t + (d,)
    t3_0 = t3[0]
    t3_3 = t3[3]

    # Phi of proven containers stays exact and avoids UNKNOWN.
    dp = d1 if flag else {"a": a}
    mp = dp | d2
    mpa = mp["a"]
    return m

res = f(True)
"""
    res = PointerAnalysis(src, k=1, worklist_policy=policy).run()
    pts_a = res.points_to_name_union("a")
    pts_b = res.points_to_name_union("b")
    pts_c = res.points_to_name_union("c")
    pts_d = res.points_to_name_union("d")
    if not pts_a:
        # Inspect local bindings directly via suffix match.
        pts_a = {s for s in res.points_to_name_union("ma") if ".A>" in s}
        pts_b = {s for s in res.points_to_name_union("mb") if ".B>" in s}
        pts_c = {s for s in res.points_to_name_union("y2") if ".C>" in s}
        pts_d = {s for s in res.points_to_name_union("z3") if ".D>" in s}
    assert pts_a and pts_b and pts_c and pts_d

    for name in ("m", "m3", "mp", "ys", "zs", "t", "t3"):
        assert AllocKind.UNKNOWN not in _kinds(res, name), name
    assert res.points_to_name_union("ma") == pts_a
    assert res.points_to_name_union("mb") == pts_b
    assert res.points_to_name_union("m3a") == pts_a
    assert res.points_to_name_union("m3c") == pts_c
    assert res.points_to_name_union("mpa") == pts_a
    assert res.points_to_name_union("d_same_a") == (pts_a | pts_b)

    assert res.points_to_name_union("y0") == pts_a
    assert res.points_to_name_union("y2") == pts_c
    # Chained ys + [d] / t + (d,) omit UNKNOWN, while builtin_handlers/sequences.py:1156
    # does not yet propagate literal_length onto the result ListObject/TupleObject.
    assert pts_a <= res.points_to_name_union("z0")
    assert pts_d <= res.points_to_name_union("z3")

    assert res.points_to_name_union("t0") == pts_a
    assert res.points_to_name_union("t2_v") == pts_c
    assert pts_a <= res.points_to_name_union("t3_0")
    assert pts_d <= res.points_to_name_union("t3_3")


def test_module_pure_prefix_operators_are_exact() -> None:
    dict_res = PointerAnalysis("""
class A: pass
class B: pass
d1 = {"a": A()}
d2 = {"b": B()}
m = d1 | d2
ma = m["a"]
mb = m["b"]
""").run()
    assert AllocKind.UNKNOWN not in _kinds(dict_res, "m")
    assert _has_alloc(dict_res, "ma", ".A>") and not _has_alloc(dict_res, "ma", ".B>")
    assert _has_alloc(dict_res, "mb", ".B>") and not _has_alloc(dict_res, "mb", ".A>")

    list_res = PointerAnalysis("""
class A: pass
class B: pass
class C: pass
xs = [A(), B()]
ys = xs + [C()]
y0 = ys[0]
y2 = ys[2]
""").run()
    assert AllocKind.UNKNOWN not in _kinds(list_res, "ys")
    assert _has_alloc(list_res, "y0", ".A>")
    assert not _has_alloc(list_res, "y0", ".B>")
    assert not _has_alloc(list_res, "y0", ".C>")
    assert _has_alloc(list_res, "y2", ".C>")

    tuple_res = PointerAnalysis("""
class A: pass
class B: pass
class C: pass
t1 = (A(), B())
t2 = (C(),)
t = t1 + t2
t0 = t[0]
t2_v = t[2]
""").run()
    assert AllocKind.UNKNOWN not in _kinds(tuple_res, "t")
    assert _has_alloc(tuple_res, "t0", ".A>")
    assert not _has_alloc(tuple_res, "t0", ".B>")
    assert not _has_alloc(tuple_res, "t0", ".C>")
    assert _has_alloc(tuple_res, "t2_v", ".C>")


def test_set_bytes_scalar_and_cycle_ops_omit_unknown() -> None:
    res = PointerAnalysis("""
class A: pass
class B: pass
class C: pass

def f(flag, x):
    a = A()
    b = B()
    c = C()
    s1 = {a}
    s2 = {b}
    su = s1 | s2
    si = s1 & s2
    sd = s1 - s2
    sx = s1 ^ s2

    bb = b"x" + b"y"
    bm = b"x" * 3

    n = 1 + 2
    n2 = n + 3
    fl = n / 2
    eq = n == 3
    neg = -n
    mem = a in [a, b]
    inv_flag = not x
    cmp_flag = inv_flag == True

    loop_xs = [a]
    while flag:
        loop_xs = loop_xs + [c]

    b_add = True + False
    return su

out = f(True, object())
""").run()
    for name in ("su", "si", "sd", "sx"):
        assert AllocKind.UNKNOWN not in _kinds(res, name), name
        assert AllocKind.SET in _kinds(res, name), name
    assert AllocKind.UNKNOWN not in _kinds(res, "bb")
    assert any("bytes" in desc for desc in res.points_to_name_union("bb"))
    assert AllocKind.UNKNOWN not in _kinds(res, "bm")
    assert any("bytes" in desc for desc in res.points_to_name_union("bm"))

    for name in ("n", "n2", "neg", "b_add"):
        assert AllocKind.UNKNOWN not in _kinds(res, name), name
        assert AllocKind.INTEGER in _kinds(res, name), name
    assert AllocKind.BOOLEAN not in _kinds(res, "b_add")
    assert AllocKind.UNKNOWN not in _kinds(res, "fl")
    assert AllocKind.FLOAT in _kinds(res, "fl")
    for name in ("eq", "mem", "cmp_flag"):
        assert AllocKind.UNKNOWN not in _kinds(res, name), name
        assert AllocKind.BOOLEAN in _kinds(res, name), name
    assert AllocKind.UNKNOWN not in _kinds(res, "loop_xs")
    assert AllocKind.LIST in _kinds(res, "loop_xs")


def test_subclass_param_mixed_phi_and_ambiguous_scalars_keep_unknown() -> None:
    res = PointerAnalysis("""
class Ret: pass
class SubDict(dict):
    def __or__(self, other):
        return Ret()
    def __ror__(self, other):
        return Ret()
class SubList(list):
    def __radd__(self, other):
        return Ret()
class SubTuple(tuple):
    def __radd__(self, other):
        return Ret()
class SubSet(set):
    def __or__(self, other):
        return Ret()
    def __ror__(self, other):
        return Ret()
class SubStr(str):
    def __radd__(self, other):
        return Ret()

def f(flag, param_d, dyn_exp, dyn_f, unknown_fn):
    d1 = {"a": 1}
    d2 = {"b": 2}
    xs = [1, 2]
    t1 = (1, 2)
    s1 = {1}

    sd_l = SubDict() | d1
    sd_r = d1 | SubDict()
    sl_r = xs + SubList()
    st_r = t1 + SubTuple()
    ss_l = SubSet() | s1
    ss_r = s1 | SubSet()
    md = (d1 if flag else SubDict()) | d2
    pd = param_d | d2
    ud = unknown_fn() | d2
    const_tup = (1, 2) + (3,)
    fstr_add = "a" + f"{SubStr()}"
    pow_dyn = 2 ** dyn_exp
    pow_float = 2.0 ** dyn_f
    return sd_l

res = f(True, {}, 1, 0.5, lambda: {})
""").run()
    for name in ("sd_l", "sd_r", "sl_r", "st_r", "ss_l", "ss_r"):
        assert _has_alloc(res, name, ".Ret>"), name
        assert AllocKind.UNKNOWN in _kinds(res, name), name
    assert _has_alloc(res, "md", ".Ret>")
    assert AllocKind.UNKNOWN in _kinds(res, "md")
    for name in ("pd", "ud", "pow_dyn", "pow_float", "fstr_add"):
        assert AllocKind.UNKNOWN in _kinds(res, name), name
    # (1, 2) and (3,) lower to AllocSequence(TUPLE), so const_tup is exact TUPLE.
    assert AllocKind.UNKNOWN not in _kinds(res, "const_tup")
    assert AllocKind.TUPLE in _kinds(res, "const_tup")


@pytest.mark.parametrize("modular_summaries", [False, True])
def test_circular_import_global_rebind_keeps_unknown_and_subclass_result(
    tmp_path, modular_summaries: bool
) -> None:
    (tmp_path / "helper.py").write_text("""
class A: pass
class B: pass
class C: pass
class SubDict(dict):
    def __or__(self, other):
        return C()
class SubList(list):
    def __add__(self, other):
        return C()
class SubTuple(tuple):
    def __add__(self, other):
        return C()
d1 = {"a": A()}
xs = [A()]
t1 = (A(),)
import mutator
m = d1 | {"b": B()}
ys = xs + [B()]
ts = t1 + (B(),)
""")
    (tmp_path / "mutator.py").write_text("""
import helper
helper.d1 = helper.SubDict()
helper.xs = helper.SubList()
helper.t1 = helper.SubTuple()
""")
    (tmp_path / "main.py").write_text("""
import helper
rm = helper.m
ry = helper.ys
rt = helper.ts
""")
    res = PointerAnalysis.from_project(
        str(tmp_path / "main.py"), modular_summaries=modular_summaries
    ).run()
    for name in ("rm", "ry", "rt"):
        assert _has_alloc(res, name, ".C>"), name
        assert AllocKind.UNKNOWN in _kinds(res, name), name


def test_nested_global_write_prevents_pure_prefix_optimization() -> None:
    res = PointerAnalysis("""
class A: pass
class B: pass
class SubDict(dict):
    def __or__(self, other):
        return B()
d1 = {"a": A()}
def mutate():
    global d1
    d1 = SubDict()
m = d1 | {"c": A()}
""").run()
    assert AllocKind.UNKNOWN in _kinds(res, "m")


def test_mutation_after_operator_add_and_or_stays_sound() -> None:
    res = PointerAnalysis("""
class A: pass
class B: pass
class C: pass
class D: pass

def f():
    a = A()
    b = B()
    c = C()
    d = D()
    lhs = [a, b]
    cat = lhs + [c]
    lhs.append(d)
    cat0 = cat[0]
    cat2 = cat[2]
    d1 = {"a": a}
    d2 = {"b": b}
    merged = d1 | d2
    d1["a"] = c
    ma = merged["a"]
    return cat

r = f()
""").run()
    assert AllocKind.UNKNOWN not in _kinds(res, "cat")
    assert AllocKind.UNKNOWN not in _kinds(res, "merged")
    assert _has_alloc(res, "cat0", ".A>")
    assert _has_alloc(res, "cat2", ".C>")
    assert _has_alloc(res, "cat2", ".D>")
    assert _has_alloc(res, "ma", ".A>")
    assert _has_alloc(res, "ma", ".C>")


def test_translate_alloc_dict_empty_and_span_reuse() -> None:
    tr = IRTranslator(Config(index_sensitive=True))
    empty_instr = AllocDict(
        target=Reg("d0", version=0, storage=StorageKind.LOCAL_SSA),
        entries=(),
        span=SourceSpan(filename="x.py", lineno=1, col_offset=0),
    )
    large_entries = tuple((ConstOperand(f"k{i}"), ConstOperand(i)) for i in range(60))
    large_instr = AllocDict(
        target=Reg("d1", version=0, storage=StorageKind.LOCAL_SSA),
        entries=large_entries,
        span=SourceSpan(filename="x.py", lineno=2, col_offset=0),
    )
    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(kind="function", name="f", qualname="f"),
        blocks=(BasicBlock(block_id=0, instrs=(empty_instr, large_instr), terminator=Exit()),),
        entry_block=0,
    )
    tr._current_graph = graph
    tr._current_scope = graph
    tr._current_name_vars = {}
    tr._scope_const_values = {}

    with patch(
        "pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator.assignments.stable_token",
        wraps=lambda x: "tok123",
    ) as mock_tok:
        empty_cs = tr._translate_alloc_dict(empty_instr)
    assert mock_tok.call_count == 0
    assert len(empty_cs) == 1
    assert isinstance(empty_cs[0], AllocConstraint)
    assert empty_cs[0].alloc_site.positions_complete is True
    assert empty_cs[0].alloc_site.literal_keys == ()

    with patch.object(SourceSpan, "from_node", wraps=SourceSpan.from_node) as mock_span:
        large_cs = tr._translate_alloc_dict(large_instr)
    # AllocSite.from_ir_node resolves SourceSpan once for the whole 60-entry dict
    # (not once per constant key/value entry); <= 2 accounts for from_ir_node internals.
    assert mock_span.call_count <= 2
    alloc_dict_c = large_cs[0]
    assert isinstance(alloc_dict_c, AllocConstraint)
    assert alloc_dict_c.alloc_site.literal_keys == tuple(f"k{i}" for i in range(60))
    assert any(
        isinstance(c, AllocConstraint) and c.target.name.startswith("$dict_key_")
        for c in large_cs[1:]
    )


def test_graph_def_index_cache_and_deep_binop_budget() -> None:
    src = "\n".join(
        [
            "def f(a):",
            "    x0 = [a]",
            *[f"    x{i} = x{i - 1} + x{i - 1}" for i in range(1, 25)],
            "    return x24",
            "r = f(1)",
        ]
    )
    # Must terminate quickly without exponential DAG blowup and keep sound UNKNOWN.
    res = PointerAnalysis(src, k=1).run()
    assert AllocKind.UNKNOWN in _kinds(res, "x24")


def test_assign_const_tuple_binop_keeps_unknown() -> None:
    from pyflow.ir.canonical import AssignConst, BinaryOp, BinaryOpKind

    span = SourceSpan(filename="t.py", lineno=1, col_offset=0)
    r1 = Reg("t1", version=0, storage=StorageKind.LOCAL_SSA)
    r2 = Reg("t2", version=0, storage=StorageKind.LOCAL_SSA)
    r3 = Reg("t3", version=0, storage=StorageKind.LOCAL_SSA)
    ins1 = AssignConst(target=r1, value=ConstOperand((1, 2)), span=span)
    ins2 = AssignConst(target=r2, value=ConstOperand((3,)), span=span)
    ins3 = BinaryOp(target=r3, op=BinaryOpKind.ADD, left=r1, right=r2, span=span)
    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(kind="function", name="f", qualname="f"),
        blocks=(BasicBlock(block_id=0, instrs=(ins1, ins2, ins3), terminator=Exit()),),
        entry_block=0,
    )
    tr = IRTranslator(Config(index_sensitive=True))
    tr._current_graph = graph
    tr._current_scope = graph
    tr._current_name_vars = {}
    tr._scope_const_values = {}
    cs = tr._translate_binary_op_instr(ins3)
    assert any(
        isinstance(c, AllocConstraint) and c.alloc_site.kind is AllocKind.UNKNOWN for c in cs
    )
