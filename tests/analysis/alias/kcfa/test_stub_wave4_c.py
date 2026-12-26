# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_functools_cache_isolated_per_site(policy: str) -> None:
    source = """
import functools

class A: pass
class B: pass

@functools.cache
def fa(x):
    return x

@functools.cache
def fb(x):
    return x

ra = fa(A())
rb = fb(B())
wa = fa.__wrapped__
wb = fb.__wrapped__
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    ra = _points(res, "ra")
    rb = _points(res, "rb")
    assert any("A()" in o for o in ra)
    assert not any("B()" in o for o in ra)
    assert any("B()" in o for o in rb)
    assert not any("A()" in o for o in rb)
    assert _points(res, "wa").isdisjoint(_points(res, "wb"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_functools_bare_and_factory_lru_cache(policy: str) -> None:
    source = """
import functools

class A: pass
class B: pass
class C: pass

@functools.lru_cache
def bare(x):
    return x

@functools.lru_cache(maxsize=4)
def bounded(x):
    return x

@functools.lru_cache(maxsize=None)
def unbounded(x):
    return x

def plain(x):
    return x

direct = functools.lru_cache(plain, typed=False)

ra = bare(A())
rb = bounded(B())
rc = unbounded(C())
rd = direct(A())
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    assert any("A()" in o for o in _points(res, "ra"))
    assert not any("B()" in o or "C()" in o for o in _points(res, "ra"))
    assert any("B()" in o for o in _points(res, "rb"))
    assert not any("A()" in o or "C()" in o for o in _points(res, "rb"))
    assert any("C()" in o for o in _points(res, "rc"))
    assert not any("A()" in o or "B()" in o for o in _points(res, "rc"))
    assert any("A()" in o for o in _points(res, "rd"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_functools_cached_property_isolated_per_method(policy: str) -> None:
    source = """
from functools import cached_property

class A: pass
class B: pass
class C: pass

class Box:
    @cached_property
    def pa(self):
        return A()

    @cached_property
    def pb(self):
        return B()

    @cached_property
    def pc(self):
        return C()

box = Box()
va = box.pa
vb = box.pb
vc = box.pc
desc = Box.pa
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    va = _points(res, "va")
    vb = _points(res, "vb")
    vc = _points(res, "vc")
    assert any("A()" in o for o in va) and not any("B()" in o or "C()" in o for o in va)
    assert any("B()" in o for o in vb) and not any("A()" in o or "C()" in o for o in vb)
    assert any("C()" in o for o in vc) and not any("A()" in o or "B()" in o for o in vc)
    assert _points(res, "desc")
    assert not any("A()" in o for o in _points(res, "desc"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_argparse_soundness_and_subparser_isolation(policy: str) -> None:
    source = """
import argparse

class ExplicitVal: pass
class PairVal: pass
class HyphenVal: pass
class DynVal: pass
class SubA: pass
class SubB: pass

dyn_flag = input()

p = argparse.ArgumentParser()
p.add_argument("--explicit", dest="exp", default=ExplicitVal())
p.add_argument("--output_dir", "-o", default=PairVal())
p.add_argument("--max-results", default=HyphenVal())
p.add_argument(dyn_flag, default=DynVal())
ns = p.parse_args()
d = ns.__dict__
out_exp = ns.exp
out_pair = ns.output_dir
out_hyphen = ns.max_results
out_dyn = d["arbitrary"]

root = argparse.ArgumentParser()
subs = root.add_subparsers()
sa = subs.add_parser("a")
sb = subs.add_parser("b")
sa.set_defaults(only_a=SubA())
sb.set_defaults(only_b=SubB())
da = sa._defaults
db = sb._defaults
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("ExplicitVal()" in o for o in _points(res, "out_exp"))
    assert any("PairVal()" in o for o in _points(res, "out_pair"))
    assert any("HyphenVal()" in o for o in _points(res, "out_hyphen"))
    assert any("DynVal()" in o for o in _points(res, "out_dyn"))
    assert _points(res, "da").isdisjoint(_points(res, "db"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_itertools_tuple_iter_soundness(policy: str) -> None:
    source = """
import itertools

class Item: pass
items = [Item()]
t1, t2 = itertools.tee(items, 2)
tee_elem = t1[0]
tee_elem2 = t2[0]
perm = itertools.permutations(items, 2)[0][1]
comb = itertools.combinations(items, 2)[0][1]
cwr = itertools.combinations_with_replacement(items, 3)[0][2]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    for name in ("tee_elem", "tee_elem2", "perm", "comb", "cwr"):
        assert any("Item()" in o for o in _points(res, name)), name
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_random_getstate_setstate_soundness(policy: str) -> None:
    source = """
import random

class SeedObj: pass
seed_obj = SeedObj()
r1 = random.Random(seed_obj)
st = r1.getstate()
recovered = st[1][0]
r2 = random.Random()
r2.setstate(st)
restored = r2._seed
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("SeedObj()" in o for o in _points(res, "recovered"))
    assert any("SeedObj()" in o for o in _points(res, "restored"))
    assert not res.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_os_scandir_popen_isolation_and_environ_sentinel(policy: str) -> None:
    source = """
import os

class PathA: pass
class PathB: pass
class CmdA: pass
class CmdB: pass

with os.scandir(PathA()) as it_a:
    for entry_a in it_a:
        pa = entry_a.path
        fspath_a = entry_a.__fspath__()

with os.scandir(PathB()) as it_b:
    for entry_b in it_b:
        pb = entry_b.path
        fspath_b = entry_b.__fspath__()

proc_a = os.popen(CmdA())
proc_b = os.popen(CmdB())
ca = proc_a.command
cb = proc_b.command
env = os.environ
env_sentinel = os._pyflow_os_environ
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("PathA()" in o for o in _points(res, "pa"))
    assert not any("PathB()" in o for o in _points(res, "pa"))
    assert any("PathB()" in o for o in _points(res, "pb"))
    assert not any("PathA()" in o for o in _points(res, "pb"))
    assert any("PathA()" in o for o in _points(res, "fspath_a"))
    assert any("PathB()" in o for o in _points(res, "fspath_b"))
    assert any("CmdA()" in o for o in _points(res, "ca"))
    assert not any("CmdB()" in o for o in _points(res, "ca"))
    assert any("CmdB()" in o for o in _points(res, "cb"))
    assert not any("CmdA()" in o for o in _points(res, "cb"))
    assert _points(res, "env") and _points(res, "env") == _points(res, "env_sentinel")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_pathlib_fluent_helpers_isolated_and_preserve_path_type(policy: str) -> None:
    source = """
from pathlib import Path, PurePath

p1 = Path("alpha/one.txt")
p2 = Path("beta/two.md")

j1 = p1 / "sub"
j2 = p2 / "other"
par1 = p1.parent
par2 = p2.parent
jp1 = p1.joinpath("x", "y")
jp2 = p2.joinpath("z")
wn1 = p1.with_name("r1.txt")
wn2 = p2.with_name("r2.txt")
ws1 = p1.with_suffix(".py")
ws2 = p2.with_suffix(".rs")
rel1 = p1.relative_to("alpha")
rel2 = p2.relative_to("beta")

is_p1 = isinstance(j1, Path)
is_par1 = isinstance(par1, Path)
is_rel1 = isinstance(rel1, Path)
pp = PurePath("g/h") / "i"
is_pp = isinstance(pp, PurePath)
s1 = j1._path
s2 = j2._path
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    for a, b in (
        ("j1", "j2"),
        ("jp1", "jp2"),
        ("wn1", "wn2"),
        ("ws1", "ws2"),
        ("rel1", "rel2"),
        ("s1", "s2"),
    ):
        assert _points(res, a) and _points(res, b), (a, b)
        assert _points(res, a).isdisjoint(_points(res, b)), (a, b)
    # ``Path.parent`` is a ``@property`` whose getter shares one property
    # access context in kCFA, so verify it stays isolated from ``PurePath.__init__``
    # and the other fluent helpers.
    par1 = _points(res, "par1")
    assert par1 and par1.isdisjoint(_points(res, "p1"))
    assert par1.isdisjoint(_points(res, "j1"))
    assert par1.isdisjoint(_points(res, "wn1"))
    assert par1.isdisjoint(_points(res, "ws1"))
    assert par1.isdisjoint(_points(res, "rel1"))
    for flag in ("is_p1", "is_par1", "is_rel1", "is_pp"):
        assert _points(res, flag), flag


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_urllib_request_urlopen_and_open_isolated(policy: str) -> None:
    source = """
import urllib.request as u

class UrlA: pass
class UrlB: pass
class DataA: pass
class DataB: pass
class Marker: pass

r1 = u.urlopen(UrlA(), data=DataA())
r2 = u.urlopen(UrlB(), data=DataB())
u1 = r1.geturl()
u2 = r2.geturl()
d1 = r1.read()
d2 = r2.read()

class CustomHandler(u.BaseHandler):
    def http_open(self, request):
        return Marker()

opener = u.build_opener(CustomHandler())
u.install_opener(opener)
installed_resp = u.urlopen("http://example.org")
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("UrlA()" in o for o in _points(res, "u1"))
    assert not any("UrlB()" in o for o in _points(res, "u1"))
    assert any("UrlB()" in o for o in _points(res, "u2"))
    assert not any("UrlA()" in o for o in _points(res, "u2"))
    assert any("DataA()" in o for o in _points(res, "d1"))
    assert not any("DataB()" in o for o in _points(res, "d1"))
    assert any("DataB()" in o for o in _points(res, "d2"))
    assert not any("DataA()" in o for o in _points(res, "d2"))
    assert any("Marker()" in o for o in _points(res, "installed_resp"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dataclasses_field_isolated_and_preserves_field_identity(policy: str) -> None:
    source = """
import dataclasses

class A: pass
class B: pass
class C: pass

f1 = dataclasses.field(default=A())
f2 = dataclasses.field(default=B())
d1 = f1.default
d2 = f2.default
is_f1 = isinstance(f1, dataclasses.Field)

@dataclasses.dataclass
class Item:
    x: object = dataclasses.field(default_factory=C)

it = Item()
ix = it.x
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert any("A()" in o for o in _points(res, "d1"))
    assert not any("B()" in o for o in _points(res, "d1"))
    assert any("B()" in o for o in _points(res, "d2"))
    assert not any("A()" in o for o in _points(res, "d2"))
    assert _points(res, "is_f1")
    assert any("<__main__.C>" in o for o in _points(res, "ix"))
