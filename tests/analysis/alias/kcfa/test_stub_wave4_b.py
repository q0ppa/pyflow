# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
@pytest.mark.parametrize("executor_cls", ["ThreadPoolExecutor", "ProcessPoolExecutor"])
def test_executor_submit_isolates_results_and_callbacks(policy: str, executor_cls: str) -> None:
    source = f"""
from concurrent.futures import {executor_cls}

class TagA:
    pass

class TagB:
    pass

def make_a():
    return TagA()

def make_b():
    return TagB()

seen_a = []
seen_b = []

def cb_a(fut):
    seen_a.append(fut.result())

def cb_b(fut):
    seen_b.append(fut.result())

with {executor_cls}(max_workers=2) as executor:
    fut_a = executor.submit(make_a)
    fut_b = executor.submit(make_b)
    fut_a.add_done_callback(cb_a)
    fut_b.add_done_callback(cb_b)
    res_a = fut_a.result()
    res_b = fut_b.result()
    cb_res_a = seen_a[0]
    cb_res_b = seen_b[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    fut_a = res.points_to("fut_a")
    fut_b = res.points_to("fut_b")
    assert fut_a and fut_b
    assert fut_a.isdisjoint(fut_b)

    res_a = res.points_to("res_a")
    res_b = res.points_to("res_b")
    assert any("TagA()" in obj for obj in res_a)
    assert not any("TagB()" in obj for obj in res_a)
    assert any("TagB()" in obj for obj in res_b)
    assert not any("TagA()" in obj for obj in res_b)

    cb_res_a = res.points_to("cb_res_a")
    cb_res_b = res.points_to("cb_res_b")
    assert any("TagA()" in obj for obj in cb_res_a)
    assert not any("TagB()" in obj for obj in cb_res_a)
    assert any("TagB()" in obj for obj in cb_res_b)
    assert not any("TagA()" in obj for obj in cb_res_b)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_create_task_and_ensure_future_isolate_tasks(policy: str) -> None:
    source = """
import asyncio

class TagA:
    pass

class TagB:
    pass

class TagC:
    pass

class TagD:
    pass

async def work_a():
    return TagA()

async def work_b():
    return TagB()

async def work_c():
    return TagC()

async def work_d():
    return TagD()

seen_a = []
seen_b = []

def cb_a(fut):
    seen_a.append(fut.result())

def cb_b(fut):
    seen_b.append(fut.result())

async def main():
    task_a = asyncio.create_task(work_a())
    task_b = asyncio.create_task(work_b())
    task_a.add_done_callback(cb_a)
    task_b.add_done_callback(cb_b)
    task_a.set_result(TagA())
    task_b.set_result(TagB())

    coro_c = work_c()
    coro_d = work_d()
    loop = asyncio.get_event_loop()
    loop_task_c = loop.create_task(coro_c)
    loop_task_d = loop.create_task(coro_d)

    ensured_c = asyncio.ensure_future(work_c())
    ensured_d = asyncio.ensure_future(work_d())

    return (
        task_a,
        task_b,
        task_a.result(),
        task_b.result(),
        seen_a[0],
        seen_b[0],
        coro_c,
        coro_d,
        loop_task_c,
        loop_task_d,
        loop_task_c.result(),
        loop_task_d.result(),
        ensured_c,
        ensured_d,
        ensured_c.result(),
        ensured_d.result(),
    )

(
    task_a,
    task_b,
    res_a,
    res_b,
    cb_res_a,
    cb_res_b,
    coro_c,
    coro_d,
    loop_task_c,
    loop_task_d,
    res_c,
    res_d,
    ensured_c,
    ensured_d,
    ens_res_c,
    ens_res_d,
) = asyncio.run(main())
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    assert res.points_to("task_a") and res.points_to("task_b")
    assert res.points_to("task_a").isdisjoint(res.points_to("task_b"))
    assert res.points_to("loop_task_c") and res.points_to("loop_task_d")
    assert res.points_to("loop_task_c").isdisjoint(res.points_to("loop_task_d"))
    assert res.points_to("coro_c") and res.points_to("coro_d")
    assert res.points_to("loop_task_c").isdisjoint(res.points_to("coro_c"))
    assert res.points_to("loop_task_d").isdisjoint(res.points_to("coro_d"))
    assert res.points_to("ensured_c") and res.points_to("ensured_d")
    assert res.points_to("ensured_c").isdisjoint(res.points_to("ensured_d"))

    for name, want, forbid in (
        ("res_a", "TagA()", "TagB()"),
        ("res_b", "TagB()", "TagA()"),
        ("cb_res_a", "TagA()", "TagB()"),
        ("cb_res_b", "TagB()", "TagA()"),
        ("res_c", "TagC()", "TagD()"),
        ("res_d", "TagD()", "TagC()"),
        ("ens_res_c", "TagC()", "TagD()"),
        ("ens_res_d", "TagD()", "TagC()"),
    ):
        pts = res.points_to(name)
        assert any(want in obj for obj in pts), f"{name} missing {want}: {pts}"
        assert not any(forbid in obj for obj in pts), f"{name} leaked {forbid}: {pts}"


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_task_direct_init_isolates_instances_and_callbacks(policy: str) -> None:
    source = """
import asyncio

class TagA:
    pass

class TagB:
    pass

async def work_a():
    return TagA()

async def work_b():
    return TagB()

seen_a = []
seen_b = []

def cb_a(fut):
    seen_a.append(fut.result())

def cb_b(fut):
    seen_b.append(fut.result())

task_a = asyncio.Task(work_a(), name="a")
task_b = asyncio.Task(work_b(), name="b")
task_a.add_done_callback(cb_a)
task_b.add_done_callback(cb_b)
task_a.set_result(TagA())
task_b.set_result(TagB())
cb_res_a = seen_a[0]
cb_res_b = seen_b[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    assert res.points_to("task_a") and res.points_to("task_b")
    assert res.points_to("task_a").isdisjoint(res.points_to("task_b"))
    assert any("TagA()" in obj for obj in res.points_to("cb_res_a"))
    assert not any("TagB()" in obj for obj in res.points_to("cb_res_a"))
    assert any("TagB()" in obj for obj in res.points_to("cb_res_b"))
    assert not any("TagA()" in obj for obj in res.points_to("cb_res_b"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_loop_create_future_isolates_results_and_callbacks(policy: str) -> None:
    source = """
import asyncio

class TagA:
    pass

class TagB:
    pass

loop = asyncio.get_event_loop()
fut_a = loop.create_future()
fut_b = loop.create_future()

seen_a = []
seen_b = []

def cb_a(fut):
    seen_a.append(fut.result())

def cb_b(fut):
    seen_b.append(fut.result())

fut_a.add_done_callback(cb_a)
fut_b.add_done_callback(cb_b)
fut_a.set_result(TagA())
fut_b.set_result(TagB())

res_a = fut_a.result()
res_b = fut_b.result()
cb_res_a = seen_a[0]
cb_res_b = seen_b[0]
loop_a = fut_a.get_loop()
loop_b = fut_b.get_loop()
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    loop_pts = res.points_to("loop")
    assert loop_pts <= res.points_to("loop_a")
    assert loop_pts <= res.points_to("loop_b")
    assert res.points_to("fut_a") and res.points_to("fut_b")
    assert res.points_to("fut_a").isdisjoint(res.points_to("fut_b"))

    for name, want, forbid in (
        ("res_a", "TagA()", "TagB()"),
        ("res_b", "TagB()", "TagA()"),
        ("cb_res_a", "TagA()", "TagB()"),
        ("cb_res_b", "TagB()", "TagA()"),
    ):
        pts = res.points_to(name)
        assert any(want in obj for obj in pts), f"{name} missing {want}: {pts}"
        assert not any(forbid in obj for obj in pts), f"{name} leaked {forbid}: {pts}"


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_loop_call_handles_stay_isolated(policy: str) -> None:
    source = """
import asyncio

class TagA:
    pass

class TagB:
    pass

def cb_a(x):
    return x

def cb_b(x):
    return x

loop = asyncio.get_event_loop()
h_a = loop.call_soon(cb_a, TagA())
h_b = loop.call_soon(cb_b, TagB())
th_a = loop.call_later(1.0, cb_a, TagA())
th_b = loop.call_later(2.0, cb_b, TagB())
fn_a = h_a._callback
fn_b = h_b._callback
tfn_a = th_a._callback
tfn_b = th_b._callback
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    assert res.points_to("h_a") and res.points_to("h_b")
    assert res.points_to("th_a") and res.points_to("th_b")
    assert res.points_to("fn_a") and res.points_to("fn_b")
    assert res.points_to("tfn_a") and res.points_to("tfn_b")
    assert res.points_to("h_a").isdisjoint(res.points_to("h_b"))
    assert res.points_to("th_a").isdisjoint(res.points_to("th_b"))
    assert res.points_to("fn_a").isdisjoint(res.points_to("fn_b"))
    assert res.points_to("tfn_a").isdisjoint(res.points_to("tfn_b"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_run_in_executor_soundness_and_none_isolation(policy: str) -> None:
    source = """
import asyncio
from concurrent.futures import Future

class TagA:
    pass

class TagB:
    pass

class TagCustom:
    pass

class CustomExecutor:
    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)
        fut = Future()
        fut.set_result(TagCustom())
        return fut

def fn_a(x):
    return x

def fn_b(x):
    return x

async def main():
    loop = asyncio.get_event_loop()
    none_a = await loop.run_in_executor(None, fn_a, TagA())
    none_b = await loop.run_in_executor(None, fn_b, TagB())
    custom = await loop.run_in_executor(CustomExecutor(), fn_a, TagA())
    return (none_a, none_b, custom)

none_a, none_b, custom = asyncio.run(main())
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    unexpected_unknowns = [
        detail
        for detail in res.unknown_details()
        if not (
            detail.get("kind") == "callee_empty"
            and "AbstractEventLoop.run_in_executor" in str(detail.get("location", ""))
        )
    ]
    assert not unexpected_unknowns

    assert any("TagA()" in obj for obj in res.points_to("none_a"))
    assert not any("TagB()" in obj for obj in res.points_to("none_a"))
    assert any("TagB()" in obj for obj in res.points_to("none_b"))
    assert not any("TagA()" in obj for obj in res.points_to("none_b"))
    assert any("TagCustom()" in obj for obj in res.points_to("custom"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_threading_timer_isolates_targets_args_and_kwargs(policy: str) -> None:
    source = """
import threading

class TagA:
    pass

class TagB:
    pass

class KwA:
    pass

class KwB:
    pass

seen_a = []
seen_b = []
kw_seen_a = []
kw_seen_b = []
called_default = []

def run_a(x, k=None):
    seen_a.append(x)
    kw_seen_a.append(k)

def run_b(x, k=None):
    seen_b.append(x)
    kw_seen_b.append(k)

def run_default():
    called_default.append(TagA())

timer_a = threading.Timer(1.0, run_a, args=(TagA(),), kwargs={"k": KwA()})
timer_b = threading.Timer(2.0, run_b, args=(TagB(),), kwargs={"k": KwB()})
timer_default = threading.Timer(3.0, run_default)

timer_a.start()
timer_b.start()
timer_default.start()

target_a = timer_a._target
target_b = timer_b._target
arg_a = seen_a[0]
arg_b = seen_b[0]
kw_a = kw_seen_a[0]
kw_b = kw_seen_b[0]
default_res = called_default[0]
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    assert res.points_to("timer_a") and res.points_to("timer_b")
    assert res.points_to("target_a") and res.points_to("target_b")
    assert res.points_to("timer_a").isdisjoint(res.points_to("timer_b"))
    assert res.points_to("target_a").isdisjoint(res.points_to("target_b"))

    for name, want, forbid in (
        ("arg_a", "TagA()", "TagB()"),
        ("arg_b", "TagB()", "TagA()"),
        ("kw_a", "KwA()", "KwB()"),
        ("kw_b", "KwB()", "KwA()"),
    ):
        pts = res.points_to(name)
        assert any(want in obj for obj in pts), f"{name} missing {want}: {pts}"
        assert not any(forbid in obj for obj in pts), f"{name} leaked {forbid}: {pts}"
    assert any("TagA()" in obj for obj in res.points_to("default_res"))
