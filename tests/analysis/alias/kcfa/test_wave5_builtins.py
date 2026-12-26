# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.builtin_handlers import BuiltinAPIHandler
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.builtin_handlers.sequences import (
    _SequenceBuiltinsMixin,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ConstantObject,
)


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


def _raw_objs(result, name: str) -> list:
    objs = []
    for _bid, _cvar, pts in result._iter_named_bindings(name):
        objs.extend(pts)
    return objs


def _const_values(result, name: str) -> set:
    return {obj.value for obj in _raw_objs(result, name) if isinstance(obj, ConstantObject)}


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_string_and_bytes_constant_folding(policy: str) -> None:
    source = """
chain = "  --max-results  ".strip().lstrip("-").replace("-", "_")
rstripped = "hello___".rstrip("_")
trimmed = "foobar".removeprefix("foo").removesuffix("bar")
replaced_n = "aaa".replace("a", "b", 1)
strip_none = "  abc  ".strip(None)
unbound = str.replace("a-b-c", "-", "_", 1)
b_chain = b"  --hi  ".strip().lstrip(b"-").replace(b"-", b"_")
b_trimmed = b"foobar".removeprefix(b"foo").removesuffix(b"bar")
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert _const_values(res, "chain") == {"max_results"}
    assert _const_values(res, "rstripped") == {"hello"}
    assert _const_values(res, "trimmed") == {""}
    assert _const_values(res, "replaced_n") == {"baa"}
    assert _const_values(res, "strip_none") == {"abc"}
    assert _const_values(res, "unbound") == {"a_b-c"}
    assert _const_values(res, "b_chain") == {b"hi"}
    assert _const_values(res, "b_trimmed") == {b""}
    for name in ("chain", "rstripped", "trimmed", "replaced_n", "strip_none", "unbound"):
        assert all(
            isinstance(obj, ConstantObject) for obj in _raw_objs(res, name)
        ), f"unexpected fallback for {name}: {_raw_objs(res, name)}"
    for name in ("b_chain", "b_trimmed"):
        assert all(
            isinstance(obj, ConstantObject) for obj in _raw_objs(res, name)
        ), f"unexpected fallback for {name}: {_raw_objs(res, name)}"


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_string_folding_fallbacks_and_caps(policy: str) -> None:
    branch_lines = "\n".join(
        f'    s = "opt_{i}"' if i == 0 else f'elif c: s = "opt_{i}"' for i in range(40)
    )
    # First branch uses `if`, remainder use `elif`
    branch_lines = "if c:\n" + branch_lines
    source = f"""
c = bool(input())
{branch_lines}
too_many = s.replace("opt_", "x_")
too_long = "a".replace("a", "{"b" * 200}")
dyn_recv = input().strip()
dyn_arg = "a-b".replace(input(), "_")
ba = bytearray(b"  hi  ").strip()

class Marker: pass
class Idx:
    def __index__(self):
        global seen_idx
        seen_idx = Marker()
        return 1

seen_idx = None
with_idx = "aaa".replace("a", "b", Idx())
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "too_many"))
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "too_long"))
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "dyn_recv"))
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "dyn_arg"))
    assert not any(isinstance(obj, ConstantObject) for obj in _raw_objs(res, "ba"))
    assert any("Marker()" in o for o in _points(res, "seen_idx"))
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "with_idx"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_string_folding_late_non_const_arg_fallback(policy: str) -> None:
    source = """
def apply_rep(old):
    return "a-b".replace(old, "_")

r = apply_rep("-")
r2 = apply_rep(input())
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert _const_values(res, "r") == {"a_b"}
    assert any(obj.alloc_site.kind is AllocKind.STRING for obj in _raw_objs(res, "r2"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_argparse_constant_dest_isolation_and_dynamic_soundness(policy: str) -> None:
    static_src = """
import argparse

class Exp: pass
class Hyph: pass
class Pair: pass

p = argparse.ArgumentParser()
p.add_argument("--explicit", dest="exp", default=Exp())
p.add_argument("--max-results", default=Hyph())
p.add_argument("--output_dir", "-o", default=Pair())
ns = p.parse_args()
out_exp = ns.exp
out_hyph = ns.max_results
out_pair = ns.output_dir
"""
    res = PointerAnalysis(static_src, k=1, worklist_policy=policy).run()
    assert any("Exp()" in o for o in _points(res, "out_exp"))
    assert not any("Hyph()" in o or "Pair()" in o for o in _points(res, "out_exp"))
    assert any("Hyph()" in o for o in _points(res, "out_hyph"))
    assert not any("Exp()" in o or "Pair()" in o for o in _points(res, "out_hyph"))
    assert any("Pair()" in o for o in _points(res, "out_pair"))
    assert not any("Exp()" in o or "Hyph()" in o for o in _points(res, "out_pair"))

    dyn_src = """
import argparse

class Exp: pass
class Hyph: pass
class Dyn: pass

dyn_flag = input()
p = argparse.ArgumentParser()
p.add_argument("--explicit", dest="exp", default=Exp())
p.add_argument("--max-results", default=Hyph())
p.add_argument(dyn_flag, default=Dyn())
ns = p.parse_args()
d = ns.__dict__
out_exp = ns.exp
out_hyph = ns.max_results
out_dyn = d["arbitrary"]
"""
    dyn_res = PointerAnalysis(dyn_src, k=1, worklist_policy=policy).run()
    assert any("Exp()" in o for o in _points(dyn_res, "out_exp"))
    assert any("Dyn()" in o for o in _points(dyn_res, "out_exp"))
    assert not any("Hyph()" in o for o in _points(dyn_res, "out_exp"))
    assert any("Hyph()" in o for o in _points(dyn_res, "out_hyph"))
    assert any("Dyn()" in o for o in _points(dyn_res, "out_hyph"))
    assert not any("Exp()" in o for o in _points(dyn_res, "out_hyph"))
    assert any("Dyn()" in o for o in _points(dyn_res, "out_dyn"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_chained_sequence_add_precision_and_reactive_demotion(policy: str) -> None:
    source = """
class A: pass
class B: pass
class C: pass
class D: pass
class X: pass
class Y: pass

lst = ([A()] + [B()]) + [C()]
l0, l1, l2, l_neg = lst[0], lst[1], lst[2], lst[-1]

empty_lst = ([] + [A()]) + [B()]
el0, el1 = empty_lst[0], empty_lst[1]

tup = ((A(), B()) + (C(),)) + (D(),)
t0, t1, t2, t3, t_neg = tup[0], tup[1], tup[2], tup[3], tup[-1]

xs = [A()]
ys = xs + [B()]
zs = ys + [C()]
xs.append(X())
z0, z1, z2, z_neg = zs[0], zs[1], zs[2], zs[-1]

rhs = [B()]
ws = [A()] + rhs
rhs.append(Y())
w0, w_neg = ws[0], ws[-1]

cond = bool(input())
if cond:
    branch_left = (A(),)
else:
    branch_left = (A(), B())
branch_res = branch_left + (C(),)
branch_last = branch_res[-1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("A()" in o for o in _points(res, "l0")) and not any(
        "B()" in o or "C()" in o for o in _points(res, "l0")
    )
    assert any("B()" in o for o in _points(res, "l1")) and not any(
        "A()" in o or "C()" in o for o in _points(res, "l1")
    )
    assert any("C()" in o for o in _points(res, "l2")) and not any(
        "A()" in o or "B()" in o for o in _points(res, "l2")
    )
    assert any("C()" in o for o in _points(res, "l_neg")) and not any(
        "A()" in o or "B()" in o for o in _points(res, "l_neg")
    )
    assert any("A()" in o for o in _points(res, "el0")) and not any(
        "B()" in o for o in _points(res, "el0")
    )
    assert any("B()" in o for o in _points(res, "el1")) and not any(
        "A()" in o for o in _points(res, "el1")
    )
    for var_name, expected, forbidden in (
        ("t0", "A()", ("B()", "C()", "D()")),
        ("t1", "B()", ("A()", "C()", "D()")),
        ("t2", "C()", ("A()", "B()", "D()")),
        ("t3", "D()", ("A()", "B()", "C()")),
        ("t_neg", "D()", ("A()", "B()", "C()")),
    ):
        pts = _points(res, var_name)
        assert any(expected in o for o in pts), var_name
        assert not any(bad in o for bad in forbidden for o in pts), var_name
    for var_name in ("z0", "z1", "z2", "z_neg"):
        assert any("X()" in o for o in _points(res, var_name)), var_name
    assert any("A()" in o for o in _points(res, "w0"))
    assert any("Y()" in o for o in _points(res, "w_neg"))
    assert any("C()" in o for o in _points(res, "branch_last"))
    assert not any("A()" in o for o in _points(res, "branch_last"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_chained_sequence_add_over_position_limit_falls_back_soundly(policy: str) -> None:
    head = ", ".join(f"A()" if i == 0 else "B()" for i in range(20))
    tail = ", ".join("C()" for _ in range(15))
    source = f"""
class A: pass
class B: pass
class C: pass

xs = [{head}] + [{tail}]
first = xs[0]
last = xs[-1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("A()" in o for o in _points(res, "first"))
    assert any("C()" in o for o in _points(res, "last"))
    assert any("A()" in o for o in _points(res, "last"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_int_truediv_and_rmul_types(policy: str) -> None:
    source = """
class A: pass
a = A()
n = int(input())
div1 = n / 2
div2 = 2 / n
b_mul1 = b"x" * 3
b_mul2 = 3 * b"x"
b_mul3 = b"x" * n
b_mul4 = n * b"x"
s_mul1 = "x" * 3
s_mul2 = 3 * "x"
l_mul1 = [a] * 3
l_mul2 = 3 * [a]
t_mul1 = (a,) * 3
t_mul2 = 3 * (a,)
i_mul = n * 3
l_mul_elem = l_mul1[0]
t_mul_elem = t_mul1[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    for name in ("div1", "div2"):
        objs = _raw_objs(res, name)
        assert any(obj.alloc_site.kind is AllocKind.FLOAT for obj in objs), name
        assert not any(obj.alloc_site.kind is AllocKind.INTEGER for obj in objs), name
    for name in ("b_mul1", "b_mul2", "b_mul3", "b_mul4"):
        objs = _raw_objs(res, name)
        assert any(
            isinstance(obj, BuiltinInstanceObject) and obj.builtin_type == "bytes" for obj in objs
        ), name
        assert not any(obj.alloc_site.kind is AllocKind.INTEGER for obj in objs), name
    for name in ("s_mul1", "s_mul2"):
        objs = _raw_objs(res, name)
        assert any(obj.alloc_site.kind is AllocKind.STRING for obj in objs), name
        assert not any(obj.alloc_site.kind is AllocKind.INTEGER for obj in objs), name
    for name in ("l_mul1", "l_mul2"):
        objs = _raw_objs(res, name)
        assert any(obj.alloc_site.kind is AllocKind.LIST for obj in objs), name
        assert not any(obj.alloc_site.kind is AllocKind.INTEGER for obj in objs), name
    for name in ("t_mul1", "t_mul2"):
        objs = _raw_objs(res, name)
        assert any(obj.alloc_site.kind is AllocKind.TUPLE for obj in objs), name
        assert not any(obj.alloc_site.kind is AllocKind.INTEGER for obj in objs), name
    assert any(obj.alloc_site.kind is AllocKind.INTEGER for obj in _raw_objs(res, "i_mul"))
    assert any("A()" in o for o in _points(res, "l_mul_elem"))
    assert any("A()" in o for o in _points(res, "t_mul_elem"))


def test_constant_object_tuple_and_frozenset_helpers() -> None:
    ctx = CallStringContext((), k=0)
    const_tuple = ConstantObject(ctx, AllocSite.constant((1, 2, 3)), (1, 2, 3))
    const_fs = ConstantObject(ctx, AllocSite.constant(frozenset({1, 2})), frozenset({1, 2}))
    const_str = ConstantObject(ctx, AllocSite.constant("abc"), "abc")

    handler = BuiltinAPIHandler.__new__(BuiltinAPIHandler)
    handler.state = None
    assert handler._infer_container_type(const_tuple) == "tuple"
    assert handler._infer_container_type(const_fs) == "set"
    assert handler._infer_container_type(const_str) is None
    assert _SequenceBuiltinsMixin._literal_seq_length(const_tuple) == 3
    assert _SequenceBuiltinsMixin._literal_seq_length(const_fs) is None


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_typing_match_groups_sound_and_isolated(policy: str) -> None:
    source = """
import typing

class E: pass
class F: pass

m = typing.Match()
g1 = m.groups(E())
g2 = m.groups(F())
g1_0, g1_1 = g1[0], g1[1]
g2_0, g2_1 = g2[0], g2[1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    for name in ("g1_0", "g1_1"):
        pts = _points(res, name)
        assert any("E()" in o for o in pts), name
        assert not any("F()" in o for o in pts), name
        assert "" in _const_values(res, name), name
    for name in ("g2_0", "g2_1"):
        pts = _points(res, name)
        assert any("F()" in o for o in pts), name
        assert not any("E()" in o for o in pts), name
        assert "" in _const_values(res, name), name
