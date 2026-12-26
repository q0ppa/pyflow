# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _pts(res, name: str) -> set[str]:
    return set(res.points_to(name))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dict_items_unpacking_isolation_and_reader_soundness(policy: str) -> None:
    source = """
class K: pass
class V: pass

d = {K(): V()}
for k, v in d.items():
    unpacked_k = k
    unpacked_v = v

pair = next(iter(d.items()))
idx0 = pair[0]
idx1 = pair[1]

dyn_i = int(input())
idx_dyn = pair[dyn_i]

for elem in pair:
    iter_elem = elem

rebuilt = dict(d.items())
rebuilt_k = next(iter(rebuilt.keys()))
rebuilt_v = next(iter(rebuilt.values()))

as_list = list(d.items())
list_k = as_list[0][0]
list_v = as_list[0][1]

as_tuple = tuple(d.items())
tuple_k = as_tuple[0][0]
tuple_v = as_tuple[0][1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    for name in ("unpacked_k", "idx0", "rebuilt_k", "list_k", "tuple_k"):
        pts = _pts(res, name)
        assert any("K()" in o for o in pts), name
        assert not any("V()" in o for o in pts), name

    for name in ("unpacked_v", "idx1", "rebuilt_v", "list_v", "tuple_v"):
        pts = _pts(res, name)
        assert any("V()" in o for o in pts), name
        assert not any("K()" in o for o in pts), name

    for name in ("idx_dyn", "iter_elem"):
        pts = _pts(res, name)
        assert any("K()" in o for o in pts), name
        assert any("V()" in o for o in pts), name


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_json_loads_and_load_isolate_callbacks_and_preserve_custom_cls(policy: str) -> None:
    source = """
import io
import json

class A: pass
class B: pass
class C: pass
class D: pass
class CustomRes: pass

def hook1(d):
    return A()

def hook2(d):
    return B()

def p_int(s):
    return C()

def p_pairs(pairs):
    return D()

r1 = json.loads('{"a": 1}', object_hook=hook1)
r2 = json.loads('{"b": 2}', object_hook=hook2, parse_int=p_int, object_pairs_hook=p_pairs)
r_none = json.loads('{"n": 3}', cls=None)

l1 = json.load(io.StringIO('{"x": 1}'), object_hook=hook1)
l2 = json.load(io.StringIO('{"y": 2}'), object_hook=hook2)

class CustomDecoder(json.JSONDecoder):
    def decode(self, s):
        return CustomRes()

r_custom = json.loads('{}', cls=CustomDecoder)
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    r1, r2, l1, l2 = (_pts(res, n) for n in ("r1", "r2", "l1", "l2"))
    assert any("A()" in o for o in r1)
    assert not any("B()" in o or "C()" in o or "D()" in o for o in r1)
    assert any("B()" in o for o in r2)
    assert any("C()" in o for o in r2)
    assert any("D()" in o for o in r2)
    assert not any("A()" in o for o in r2)

    assert any("A()" in o for o in l1)
    assert not any("B()" in o for o in l1)
    assert any("B()" in o for o in l2)
    assert not any("A()" in o for o in l2)

    r_none = _pts(res, "r_none")
    assert r_none
    assert not any("A()" in o or "B()" in o or "CustomRes()" in o for o in r_none)

    assert any("CustomRes()" in o for o in _pts(res, "r_custom"))
    assert not any("A()" in o or "B()" in o for o in _pts(res, "r_custom"))
    assert not [u for u in res.unknown_details() if u.get("kind") == "callee_empty"]


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_json_dumps_and_dump_isolate_default_callbacks_and_custom_cls(policy: str) -> None:
    source = """
import io
import json

class Payload1: pass
class Payload2: pass
class Payload3: pass
class Payload4: pass
class CustomOut: pass

seen1, seen2, seen3, seen4, seen_cls = [], [], [], [], []

def def1(o):
    seen1.append(o)
    return "one"

def def2(o):
    seen2.append(o)
    return "two"

def def3(o):
    seen3.append(o)
    return "three"

def def4(o):
    seen4.append(o)
    return "four"

s1 = json.dumps({"a": [Payload1()]}, default=def1)
s2 = json.dumps({"b": (Payload2(),)}, default=def2)
s_plain = json.dumps({"c": Payload3()})

json.dump({"x": [Payload3()]}, io.StringIO(), default=def3)
json.dump({"y": [Payload4()]}, io.StringIO(), default=def4)

class CustomEncoder(json.JSONEncoder):
    def default(self, o):
        seen_cls.append(o)
        return CustomOut()

s_custom = json.dumps({"z": Payload1()}, cls=CustomEncoder)

got1 = seen1[0]
got2 = seen2[0]
got3 = seen3[0]
got4 = seen4[0]
got_cls = seen_cls[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    assert any("Payload1()" in o for o in _pts(res, "got1"))
    assert not any(
        "Payload2()" in o or "Payload3()" in o or "Payload4()" in o for o in _pts(res, "got1")
    )
    assert any("Payload2()" in o for o in _pts(res, "got2"))
    assert not any(
        "Payload1()" in o or "Payload3()" in o or "Payload4()" in o for o in _pts(res, "got2")
    )
    assert any("Payload3()" in o for o in _pts(res, "got3"))
    assert not any(
        "Payload1()" in o or "Payload2()" in o or "Payload4()" in o for o in _pts(res, "got3")
    )
    assert any("Payload4()" in o for o in _pts(res, "got4"))
    assert not any(
        "Payload1()" in o or "Payload2()" in o or "Payload3()" in o for o in _pts(res, "got4")
    )
    assert any("Payload1()" in o for o in _pts(res, "got_cls"))
    assert any("AllocKind.STRING" in o for o in _pts(res, "s1"))
    assert any("AllocKind.STRING" in o for o in _pts(res, "s2"))
    assert any("AllocKind.STRING" in o for o in _pts(res, "s_plain"))
    assert not any("Payload3()" in o for o in _pts(res, "s_plain"))
    assert any("AllocKind.STRING" in o for o in _pts(res, "s_custom"))
    assert not [u for u in res.unknown_details() if u.get("kind") == "callee_empty"]


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_logging_handlers_and_loggers_isolate_filters_and_share_named_logger(policy: str) -> None:
    source = """
import logging

class F1: pass
class F2: pass
class S1: pass
class S2: pass
class SubF1: pass
class SubF2: pass
class SharedF: pass

sh1 = logging.StreamHandler(S1())
sh2 = logging.StreamHandler(S2())
sh1.addFilter(F1())
sh2.addFilter(F2())
sh1_f = sh1.filters[0]
sh2_f = sh2.filters[0]
sh1_s = sh1.stream
sh2_s = sh2.stream

fh1 = logging.FileHandler("one.log")
fh2 = logging.FileHandler("two.log")
fh1.addFilter(F1())
fh2.addFilter(F2())
fh1_f = fh1.filters[0]
fh2_f = fh2.filters[0]

h1 = logging.Handler()
h2 = logging.Handler()
h1.addFilter(F1())
h2.addFilter(F2())
h1_f = h1.filters[0]
h2_f = h2.filters[0]

class SubH1(logging.Handler):
    def __init__(self):
        super().__init__()

class SubH2(logging.Handler):
    def __init__(self):
        super().__init__()

sub1 = SubH1()
sub2 = SubH2()
sub1.addFilter(SubF1())
sub2.addFilter(SubF2())
sub1_f = sub1.filters[0]
sub2_f = sub2.filters[0]

l1 = logging.Logger("a")
l2 = logging.Logger("b")
l1.addFilter(F1())
l2.addFilter(F2())
l1_f = l1.filters[0]
l2_f = l2.filters[0]

shared_a = logging.getLogger("shared")
shared_b = logging.getLogger("shared")
shared_a.addFilter(SharedF())
shared_f = shared_b.filters[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    for f1_name, f2_name in (
        ("sh1_f", "sh2_f"),
        ("fh1_f", "fh2_f"),
        ("h1_f", "h2_f"),
        ("l1_f", "l2_f"),
    ):
        assert any("F1()" in o for o in _pts(res, f1_name)), f1_name
        assert not any("F2()" in o for o in _pts(res, f1_name)), f1_name
        assert any("F2()" in o for o in _pts(res, f2_name)), f2_name
        assert not any("F1()" in o for o in _pts(res, f2_name)), f2_name

    assert any("S1()" in o for o in _pts(res, "sh1_s"))
    assert not any("S2()" in o for o in _pts(res, "sh1_s"))
    assert any("S2()" in o for o in _pts(res, "sh2_s"))
    assert not any("S1()" in o for o in _pts(res, "sh2_s"))

    assert any("SubF1()" in o for o in _pts(res, "sub1_f"))
    assert not any("SubF2()" in o for o in _pts(res, "sub1_f"))
    assert any("SubF2()" in o for o in _pts(res, "sub2_f"))
    assert not any("SubF1()" in o for o in _pts(res, "sub2_f"))

    assert any("SharedF()" in o for o in _pts(res, "shared_f"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_contextmanager_and_asynccontextmanager_isolate_yielded_values(policy: str) -> None:
    source = """
import asyncio
import contextlib

class Res1: pass
class Res2: pass
class Exc1: pass
class Exc2: pass

caught1, caught2 = [], []

@contextlib.contextmanager
def cm1():
    try:
        yield Res1()
    except Exception as exc:
        caught1.append(exc)

@contextlib.contextmanager
def cm2():
    try:
        yield Res2()
    except Exception as exc:
        caught2.append(exc)

def use1():
    with cm1() as v:
        raise Exc1()
    return v

def use2():
    with cm2() as v:
        raise Exc2()
    return v

v1 = use1()
v2 = use2()

c1 = caught1[0]
c2 = caught2[0]

@contextlib.asynccontextmanager
async def acm1():
    yield Res1()

@contextlib.asynccontextmanager
async def acm2():
    yield Res2()

async def run():
    async with acm1() as av1:
        pass
    async with acm2() as av2:
        pass
    return av1, av2

pair = asyncio.run(run())
av1 = pair[0]
av2 = pair[1]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()

    for name in ("v1", "av1"):
        pts = _pts(res, name)
        assert any("Res1()" in o for o in pts), name
        assert not any("Res2()" in o for o in pts), name

    for name in ("v2", "av2"):
        pts = _pts(res, name)
        assert any("Res2()" in o for o in pts), name
        assert not any("Res1()" in o for o in pts), name

    assert any("Exc1()" in o for o in _pts(res, "c1"))
    assert not any("Exc2()" in o for o in _pts(res, "c1"))
    assert any("Exc2()" in o for o in _pts(res, "c2"))
    assert not any("Exc1()" in o for o in _pts(res, "c2"))
