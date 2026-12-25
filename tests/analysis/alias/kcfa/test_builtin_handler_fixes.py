# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT
"""Regression tests for builtin_handlers soundness, precision, and delta-iteration fixes."""

from __future__ import annotations

import sys

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _has(points: set[str], marker: str) -> bool:
    return any(marker in obj for obj in points)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
@pytest.mark.parametrize(
    ("key_literal", "lookup_literal"),
    [
        ("None", "None"),
        ("b'k'", "b'k'"),
        ("1j", "1j"),
        ("...", "..."),
    ],
)
def test_dict_update_preserves_non_str_int_literal_keys(
    policy: str, key_literal: str, lookup_literal: str
) -> None:
    res = PointerAnalysis(
        f"""
class Marker: pass
m = Marker()
src = {{{key_literal}: m}}
dst = {{}}
dst.update(src)
out = dst[{lookup_literal}]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to_query("out").complete
    assert res.points_to("m") and res.points_to("m") <= res.points_to("out")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dict_and_update_handle_custom_pair_iterables(policy: str) -> None:
    res = PointerAnalysis(
        """
class M1: pass
class M2: pass
class M3: pass
m1 = M1()
m2 = M2()
m3 = M3()

class Pairs:
    def __iter__(self):
        yield ("k", m1)

class Pair:
    def __iter__(self):
        return iter(("k", m2))

class PairsUpdate:
    def __iter__(self):
        yield ("k", m3)

d1 = dict(Pairs())
out1 = d1["k"]

d2 = dict([Pair()])
out2 = d2["k"]

d3 = {}
d3.update(PairsUpdate())
out3 = d3["k"]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    for out_name, m_name in (("out1", "m1"), ("out2", "m2"), ("out3", "m3")):
        assert res.points_to_query(out_name).complete
        assert res.points_to(m_name) and res.points_to(m_name) <= res.points_to(out_name)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dict_constructor_invokes_overridden_keys_on_dict_subclass(policy: str) -> None:
    res = PointerAnalysis(
        """
class Marker: pass
m = Marker()

class D(dict):
    def keys(self):
        return ["k"]
    def __getitem__(self, k):
        return m

out = dict(D())["k"]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to_query("out").complete
    assert res.points_to("m") and res.points_to("m") <= res.points_to("out")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_sum_flattens_custom_iterable(policy: str) -> None:
    res = PointerAnalysis(
        """
class Marker: pass
m = Marker()

class Gen:
    def __iter__(self):
        yield [m]

r = sum(Gen(), [])
out = r[0]

class A: pass
class B: pass
a = A()
b = B()
flat = sum([[a], [b]], [])
flat0 = flat[0]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to_query("out").complete
    assert res.points_to("m") and res.points_to("m") <= res.points_to("out")
    flat_pts = res.points_to("flat0")
    assert res.points_to("a") | res.points_to("b") == flat_pts
    assert not any("AllocKind.LIST" in obj for obj in flat_pts)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_isinstance_issubclass_inherited_and_dynamic_metaclass_hooks(policy: str) -> None:
    res = PointerAnalysis(
        """
class M1: pass
class M2: pass
class M3: pass
class M4: pass
m1 = M1()
m2 = M2()
m3 = M3()
m4 = M4()
seen_inst_inh = None
seen_sub_inh = None
seen_inst_dyn = None
seen_sub_dyn = None

class BaseMeta(type):
    def __instancecheck__(cls, inst):
        global seen_inst_inh
        seen_inst_inh = m1
        return False
    def __subclasscheck__(cls, sub):
        global seen_sub_inh
        seen_sub_inh = m2
        return False

class SubMeta(BaseMeta):
    pass

class TargetInh(metaclass=SubMeta):
    pass

class DynMeta(type):
    pass

class TargetDyn(metaclass=DynMeta):
    pass

def dyn_ic(cls, inst):
    global seen_inst_dyn
    seen_inst_dyn = m3
    return False

def dyn_sc(cls, sub):
    global seen_sub_dyn
    seen_sub_dyn = m4
    return False

_a = isinstance(1, TargetInh)
_b = issubclass(int, TargetInh)
_c = isinstance(1, TargetDyn)
_d = issubclass(int, TargetDyn)
DynMeta.__instancecheck__ = dyn_ic
DynMeta.__subclasscheck__ = dyn_sc
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to("m1") <= res.points_to("seen_inst_inh")
    assert res.points_to("m2") <= res.points_to("seen_sub_inh")
    assert res.points_to("m3") <= res.points_to("seen_inst_dyn")
    assert res.points_to("m4") <= res.points_to("seen_sub_dyn")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_class_body_locals_aliases_class_namespace(policy: str) -> None:
    res = PointerAnalysis(
        """
class Marker: pass
class Existing: pass
m = Marker()
ex = Existing()

class C:
    existing = ex
    read_ex = locals()["existing"]
    locals()["dyn"] = m

out_dyn = C.dyn
out_ex = C.read_ex
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to_query("out_dyn").complete
    assert res.points_to("m") and res.points_to("m") <= res.points_to("out_dyn")
    assert res.points_to("ex") and res.points_to("ex") <= res.points_to("out_ex")


@pytest.mark.skipif(sys.version_info < (3, 11), reason="ExceptionGroup requires Python 3.11+")
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_exception_group_handles_custom_iterable(policy: str) -> None:
    res = PointerAnalysis(
        """
err = ValueError("x")

class Errs:
    def __iter__(self):
        yield err

out = ExceptionGroup("boom", Errs()).exceptions[0]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to_query("out").complete
    assert res.points_to("err") and res.points_to("err") <= res.points_to("out")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_int_trunc_and_pow_round_keyword_hooks(policy: str) -> None:
    res = PointerAnalysis(
        """
class M1: pass
class M2: pass
class M3: pass
class M4: pass
class M5: pass
m1 = M1()
m2 = M2()
m3 = M3()
m4 = M4()
m5 = M5()
seen_trunc = None
seen_pow = None
seen_pow_mod = None
seen_rpow = None
seen_round = None

class TruncObj:
    def __trunc__(self):
        global seen_trunc
        seen_trunc = m1
        return 1

class PowObj:
    def __pow__(self, exp, mod=None):
        global seen_pow, seen_pow_mod
        seen_pow = m2
        seen_pow_mod = mod
        return 1

class RPowObj:
    def __rpow__(self, base):
        global seen_rpow
        seen_rpow = m4
        return 1

class RoundObj:
    def __round__(self, ndigits=None):
        global seen_round
        seen_round = m5
        return 1

_a = int(TruncObj())
_b = pow(base=PowObj(), exp=2, mod=m3)
_c = pow(base=2, exp=RPowObj())
_d = round(number=RoundObj())
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert res.points_to("m1") <= res.points_to("seen_trunc")
    assert res.points_to("m2") <= res.points_to("seen_pow")
    assert res.points_to("m3") <= res.points_to("seen_pow_mod")
    assert res.points_to("m4") <= res.points_to("seen_rpow")
    assert res.points_to("m5") <= res.points_to("seen_round")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dict_precision_across_ctor_copy_union_and_update(policy: str) -> None:
    res = PointerAnalysis(
        """
class A: pass
class B: pass
class C: pass
a = A()
b = B()
c = C()

d1 = {"a": a, "b": b}
from_ctor_dict = dict(d1)["a"]
from_copy = d1.copy()["a"]
# Use explicit __or__ so translator BinaryOp's unconditional AllocKind.UNKNOWN
# (P2, outside builtin_handlers/) does not mask dict precision in _apply_load_subscr.
from_union_a = d1.__or__({"c": c})["a"]
from_union_c = d1.__or__({"c": c})["c"]
from_kwargs = dict(a=a, b=b)["a"]
from_dstar = dict(**d1)["a"]

d_dst = {"a": a}
d_dst.update(dict(b=b))
from_update_a = d_dst["a"]
from_update_b = d_dst["b"]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    pts_a = res.points_to("a")
    pts_b = res.points_to("b")
    pts_c = res.points_to("c")
    assert pts_a and pts_b and pts_c
    for name in (
        "from_ctor_dict",
        "from_copy",
        "from_union_a",
        "from_kwargs",
        "from_dstar",
        "from_update_a",
    ):
        assert res.points_to(name) == pts_a, name
    assert res.points_to("from_union_c") == pts_c
    assert res.points_to("from_update_b") == pts_b


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_sequence_position_precision_and_mutation_soundness(policy: str) -> None:
    res = PointerAnalysis(
        """
class A: pass
class B: pass
class C: pass
class D: pass
a = A()
b = B()
c = C()
d = D()

xs = [a, b]
copy0 = xs.copy()[0]
# Use explicit __add__ so translator BinaryOp's unconditional AllocKind.UNKNOWN
# (P2, outside builtin_handlers/) does not mask sequence precision in _apply_load_subscr.
add_list = xs.__add__([c])
add_list0 = add_list[0]
add_list2 = add_list[2]
add_tuple = (a, b).__add__((c,))
add_tuple0 = add_tuple[0]
add_tuple2 = add_tuple[2]

app = [a, b]
app.append(c)
app0 = app[0]
app2 = app[2]
app_neg = app[-1]
app_tup0 = tuple(app)[0]

ext = [a, b]
ext.extend([c])
ext0 = ext[0]
ext2 = ext[2]

cleared = [a, b]
cleared.append(c)
cleared.clear()
cleared.append(d)
cleared0 = cleared[0]

popped = [a, b]
popped.pop()
popped.append(c)
popped1 = popped[1]

mut_lhs = [a, b]
cat_mut = mut_lhs.__add__([c])
mut_lhs.append(d)
cat_mut2 = cat_mut[2]

aliased = [a, b]
alias_ref = aliased
aliased.append(c)
alias_ref.insert(0, d)
aliased0 = aliased[0]

aliased_rm = [a, b]
alias_rm_ref = aliased_rm
aliased_rm.append(c)
alias_rm_ref.remove(a)
aliased_rm0 = aliased_rm[0]

aliased_mul = [a, b]
alias_mul_ref = aliased_mul
aliased_mul.append(c)
alias_mul_ref *= 0
aliased_mul.append(d)
aliased_mul0 = aliased_mul[0]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    pa = res.points_to("a")
    pb = res.points_to("b")
    pc = res.points_to("c")
    pd = res.points_to("d")
    assert pa and pb and pc and pd
    for name in ("copy0", "add_list0", "add_tuple0", "app0", "app_tup0", "ext0"):
        assert res.points_to(name) == pa, name
    for name in ("add_list2", "add_tuple2", "app2", "ext2"):
        assert res.points_to(name) == pc, name
    assert pc <= res.points_to("app_neg")
    assert (pa | pb | pc | pd) <= res.points_to("cleared0")
    assert pc <= res.points_to("popped1")
    assert (pc | pd) <= res.points_to("cat_mut2")
    assert (pa | pb | pc | pd) <= res.points_to("aliased0")
    assert (pa | pb | pc) <= res.points_to("aliased_rm0")
    assert (pa | pb | pc | pd) <= res.points_to("aliased_mul0")


def test_hash_id_ord_return_integer_alloc_kind() -> None:
    res = PointerAnalysis(
        """
r_id = id(1)
r_ord = ord("a")
r_hash = hash("a")
""",
        k=1,
    ).run()
    for name in ("r_id", "r_ord", "r_hash"):
        pts = res.points_to(name)
        assert pts, name
        assert all("AllocKind.INTEGER" in obj for obj in pts), (name, pts)
        assert not any("AllocKind.OBJECT" in obj for obj in pts), (name, pts)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_delta_handlers_preserve_multi_value_string_dir_getattr_and_getitem_iter(
    policy: str,
) -> None:
    res = PointerAnalysis(
        """
class A: pass
class B: pass
a = A()
b = B()

class Holder:
    def __init__(self):
        self.x = a
        self.y = b

def pick(flag):
    if flag:
        return "%(x)s"
    return "%(y)s"

def pick_fmt(flag):
    if flag:
        return "{0.x}"
    return "{0.y}"

def pick_name(flag):
    if flag:
        return "x"
    return "y"

h = Holder()
tpl = pick(True)
m = {"x": a, "y": b}
_pct = tpl % m

class MapProbe:
    def __getitem__(self, k):
        self.seen = m[k]
        return ""

mp = MapProbe()
_pct2 = tpl % mp
pct_seen = mp.seen

ftpl = pick_fmt(True)
_fmt = ftpl.format(h)

name = pick_name(True)
ga = getattr(h, name)

names = dir(h)
dir_elem = names[0]

class SeqIter:
    def __getitem__(self, i):
        return a

seq_it = list(SeqIter())[0]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    pa = res.points_to("a")
    pb = res.points_to("b")
    assert (pa | pb) <= res.points_to("pct_seen")
    assert (pa | pb) <= res.points_to("ga")
    assert pa <= res.points_to("seq_it")
    dir_pts = res.points_to("dir_elem")
    assert _has(dir_pts, "<dir-name:x>") and _has(dir_pts, "<dir-name:y>")
