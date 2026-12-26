# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_click_commands_and_groups_stay_isolated(policy: str) -> None:
    source = """
import click

class A: pass
class B: pass
class C: pass
class D: pass

@click.command()
def cmd_a(x):
    return x

@click.command()
def cmd_b(x):
    return x

@click.command
def bare_a(x):
    return x

@click.command
def bare_b(x):
    return x

alias_cmd = click.command

@alias_cmd
def aliased_a(x):
    return x

@click.group()
def grp_a():
    return A()

@click.group
def grp_b():
    return B()

@grp_a.command()
def sub_a(x):
    return x

@grp_a.command()
def sub_b(x):
    return x

@grp_a.command
def sub_bare_a(x):
    return x

@grp_a.command
def sub_bare_b(x):
    return x

cb_a, cb_b = cmd_a.callback, cmd_b.callback
bcb_a, bcb_b = bare_a.callback, bare_b.callback
acb = aliased_a.callback
scb_a, scb_b = sub_a.callback, sub_b.callback
sbcb_a, sbcb_b = sub_bare_a.callback, sub_bare_b.callback
params_a = cmd_a.params
params_b = cmd_b.params
main_a = cmd_a.main(A())
main_b = cmd_b.main(B())
bare_res_a = bare_a(C())
aliased_res_a = aliased_a(D())
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa", worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for left, right in (
        ("cmd_a", "cmd_b"),
        ("cb_a", "cb_b"),
        ("bare_a", "bare_b"),
        ("bcb_a", "bcb_b"),
        ("grp_a", "grp_b"),
        ("sub_a", "sub_b"),
        ("scb_a", "scb_b"),
        ("sub_bare_a", "sub_bare_b"),
        ("sbcb_a", "sbcb_b"),
    ):
        lp, rp = _points(res, left), _points(res, right)
        assert lp and rp
        assert lp.isdisjoint(rp), f"{left} and {right} merged: {lp} vs {rp}"

    assert _points(res, "acb") and any("aliased_a" in o for o in _points(res, "acb"))
    assert not any("<const:None:" in o for o in _points(res, "params_a"))
    assert not any("<const:None:" in o for o in _points(res, "params_b"))

    main_a = _points(res, "main_a")
    main_b = _points(res, "main_b")
    assert any("A()" in o for o in main_a) and not any("B()" in o for o in main_a)
    assert any("B()" in o for o in main_b) and not any("A()" in o for o in main_b)
    assert any("C()" in o for o in _points(res, "bare_res_a"))
    assert any("D()" in o for o in _points(res, "aliased_res_a"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_typer_commands_stay_isolated(policy: str) -> None:
    source = """
import typer

class A: pass
class B: pass

app = typer.Typer()

@app.command()
def cmd_a(x):
    return x

@app.command()
def cmd_b(x):
    return x

@app.command
def bare_a(x):
    return x

@app.command
def bare_b(x):
    return x

alias_dec = app.command

@alias_dec
def aliased_a(x):
    return x

cb_a, cb_b = cmd_a.callback, cmd_b.callback
bcb_a, bcb_b = bare_a.callback, bare_b.callback
acb = aliased_a.callback
ra = cmd_a(A())
rb = bare_b(B())
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa", worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for left, right in (
        ("cmd_a", "cmd_b"),
        ("cb_a", "cb_b"),
        ("bare_a", "bare_b"),
        ("bcb_a", "bcb_b"),
    ):
        lp, rp = _points(res, left), _points(res, right)
        assert lp and rp
        assert lp.isdisjoint(rp), f"{left} and {right} merged: {lp} vs {rp}"

    assert any("aliased_a" in o for o in _points(res, "acb"))
    assert any("A()" in o for o in _points(res, "ra"))
    assert not any("B()" in o for o in _points(res, "ra"))
    assert any("B()" in o for o in _points(res, "rb"))
    assert not any("A()" in o for o in _points(res, "rb"))


def test_torch_device_type_is_not_builtin_type() -> None:
    source = """
import torch

d_str = torch.device("cuda")
d_idx = torch.device("cuda", 0)
d_kw = torch.device(type="cpu", index=1)
t_str = d_str.type
t_idx = d_idx.type
i_idx = d_idx.index
t_kw = d_kw.type
"""
    res = PointerAnalysis(source, k=1).run()
    assert res.complete
    assert not res.unknown_details()

    for name, expected in (("t_str", "cuda"), ("t_idx", "cuda"), ("t_kw", "cpu")):
        pts = _points(res, name)
        assert pts
        assert not any("builtin_function 'type'" in o for o in pts), pts
        assert any(expected in o for o in pts), pts
    assert any("0" in o for o in _points(res, "i_idx"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_torch_nn_module_subclasses_isolate_state_dicts(policy: str) -> None:
    source = """
import torch.nn as nn

l1 = nn.Linear(4, 4)
l2 = nn.Linear(8, 8)
c1 = nn.Conv2d(3, 8, 3)
c2 = nn.Conv2d(8, 16, 3)
ln1 = nn.LayerNorm(4)
ln2 = nn.LayerNorm(8)
s1 = nn.Sequential(l1)
s2 = nn.Sequential(l2)
ml1 = nn.ModuleList([l1])
ml2 = nn.ModuleList([l2])
md1 = nn.ModuleDict({"a": l1})
md2 = nn.ModuleDict({"b": l2})

l1_m, l2_m = l1._modules, l2._modules
l1_p, l2_p = l1._parameters, l2._parameters
l1_b, l2_b = l1._buffers, l2._buffers
c1_m, c2_m = c1._modules, c2._modules
c1_p, c2_p = c1._parameters, c2._parameters
c1_b, c2_b = c1._buffers, c2._buffers
ln1_m, ln2_m = ln1._modules, ln2._modules
s1_m, s2_m = s1._modules, s2._modules
ml1_m, ml2_m = ml1._modules, ml2._modules
md1_m, md2_m = md1._modules, md2._modules
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa", worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for left, right in (
        ("l1_m", "l2_m"),
        ("l1_p", "l2_p"),
        ("l1_b", "l2_b"),
        ("c1_m", "c2_m"),
        ("c1_p", "c2_p"),
        ("c1_b", "c2_b"),
        ("ln1_m", "ln2_m"),
        ("s1_m", "s2_m"),
        ("ml1_m", "ml2_m"),
        ("md1_m", "md2_m"),
    ):
        lp, rp = _points(res, left), _points(res, right)
        assert lp and rp
        assert lp.isdisjoint(rp), f"{left} and {right} collapsed: {lp} vs {rp}"


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_celery_tasks_and_async_results_stay_isolated(policy: str) -> None:
    source = """
from celery import AsyncResult, Celery, shared_task

class A: pass
class B: pass
class C: pass
class D: pass

app = Celery("worker")

@app.task()
def t1(x):
    return x

@app.task()
def t2(x):
    return x

@app.task
def tb1(x):
    return x

@app.task
def tb2(x):
    return x

@shared_task()
def s1(x):
    return x

@shared_task()
def s2(x):
    return x

@shared_task
def sb1(x):
    return x

@shared_task
def sb2(x):
    return x

alias_shared = shared_task

@alias_shared
def sa1(x):
    return x

f1, f2 = t1._fn, t2._fn
ar1 = t1.delay(A())
ar2 = t2.delay(B())
r1 = ar1.get()
r2 = ar2.get()
rb1 = tb1.apply_async(args=(A(),)).get()
rb2 = tb2.apply_async(args=(B(),)).get()
rs1 = s1.delay(C()).get()
rs2 = s2.delay(D()).get()
rsb1 = sb1.delay(C()).get()
rsb2 = sb2.delay(D()).get()
rsa1 = sa1.delay(A()).get()
explicit_id = AsyncResult(result=A()).id
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa", worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for left, right in (
        ("t1", "t2"),
        ("f1", "f2"),
        ("tb1", "tb2"),
        ("s1", "s2"),
        ("sb1", "sb2"),
    ):
        lp, rp = _points(res, left), _points(res, right)
        assert lp and rp
        assert lp.isdisjoint(rp), f"{left} and {right} merged: {lp} vs {rp}"

    assert not any("_default_task_fn" in o for o in _points(res, "f1"))
    assert not any("_default_task_fn" in o for o in _points(res, "f2"))
    assert not any("builtin_function 'id'" in o for o in _points(res, "explicit_id"))

    for only_a, only_b, tok_a, tok_b in (
        ("r1", "r2", "A()", "B()"),
        ("rb1", "rb2", "A()", "B()"),
        ("rs1", "rs2", "C()", "D()"),
        ("rsb1", "rsb2", "C()", "D()"),
    ):
        pa, pb = _points(res, only_a), _points(res, only_b)
        assert any(tok_a in o for o in pa) and not any(tok_b in o for o in pa), pa
        assert any(tok_b in o for o in pb) and not any(tok_a in o for o in pb), pb
    assert any("A()" in o for o in _points(res, "rsa1"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_bare_and_aliased_decorators_tenacity_triton_jit_fastmcp(policy: str) -> None:
    source = """
from mcp.server.fastmcp import FastMCP
from tenacity import retry
import torch.jit
import triton

class A: pass
class B: pass

@retry
def r1(x):
    return x

@retry()
def r2(x):
    return x

alias_retry = retry

@alias_retry
def r3(x):
    return x

@triton.jit
def k1(x):
    return x

@triton.jit()
def k2(x):
    return x

alias_jit = triton.jit

@alias_jit
def k3(x):
    return x

@torch.jit.ignore
def j1(x):
    return x

@torch.jit.ignore(drop=True)
def j2(x):
    return x

alias_ignore = torch.jit.ignore

@alias_ignore
def j3(x):
    return x

mcp = FastMCP("demo")

@mcp.tool
def m1(x):
    return x

@mcp.tool()
def m2(x):
    return x

alias_tool = mcp.tool

@alias_tool
def m3(x):
    return x

out_r1, out_r2, out_r3 = r1(A()), r2(B()), r3(A())
out_k1, out_k2, out_k3 = k1(A()), k2(B()), k3(A())
out_j1, out_j2, out_j3 = j1(A()), j2(B()), j3(A())
out_m1, out_m2, out_m3 = m1(A()), m2(B()), m3(A())
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa", worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for only_a, only_b, also_a in (
        ("out_r1", "out_r2", "out_r3"),
        ("out_k1", "out_k2", "out_k3"),
        ("out_j1", "out_j2", "out_j3"),
        ("out_m1", "out_m2", "out_m3"),
    ):
        pa, pb, pc = _points(res, only_a), _points(res, only_b), _points(res, also_a)
        assert any("A()" in o for o in pa) and not any("B()" in o for o in pa), pa
        assert any("B()" in o for o in pb) and not any("A()" in o for o in pb), pb
        assert any("A()" in o for o in pc) and not any("B()" in o for o in pc), pc


def test_sqlalchemy_declarative_base_field_isolation() -> None:
    source = """
from sqlalchemy.orm import DeclarativeBase, declarative_base

class A: pass
class B: pass

class M1(DeclarativeBase):
    pass

class M2(DeclarativeBase):
    pass

Base = declarative_base()

class R1(Base):
    pass

class R2(Base):
    pass

m1 = M1(x=A())
m2 = M2(x=B())
r1 = R1(x=A())
r2 = R2(x=B())
m1_x, m2_x = m1.x, m2.x
r1_x, r2_x = r1.x, r2.x
"""
    res = PointerAnalysis(source, k=1, h=1, context_policy="1-cfa").run()
    assert res.complete
    assert not res.unknown_details()
    assert _points(res, "m1_x").isdisjoint(_points(res, "m2_x"))
    assert _points(res, "r1_x").isdisjoint(_points(res, "r2_x"))
