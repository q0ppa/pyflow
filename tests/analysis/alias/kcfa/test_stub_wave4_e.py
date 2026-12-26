# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

"""Regression tests for Wave 4 Group E web framework stub fixes."""

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_fastapi_and_starlette_request_dicts_and_state_do_not_alias(policy: str) -> None:
    source = """
from fastapi import Request as FastAPIRequest, Response as FastAPIResponse
from starlette.requests import HTTPConnection, Request as StarletteRequest

class A: pass
class B: pass
class C: pass
class D: pass

r1 = FastAPIRequest()
r2 = StarletteRequest()
r1.query_params["k"] = A()
r2.query_params["k"] = B()
r1.path_params["p"] = A()
r2.path_params["p"] = B()
r1.headers["h"] = A()
r2.headers["h"] = B()
r1.cookies["c"] = A()
r2.cookies["c"] = B()
r1.state.user = C()
r2.state.user = D()

q1, q2 = r1.query_params, r2.query_params
p1, p2 = r1.path_params, r2.path_params
h1, h2 = r1.headers, r2.headers
c1, c2 = r1.cookies, r2.cookies
s1, s2 = r1.state, r2.state

qv1, qv2 = r1.query_params["k"], r2.query_params["k"]
pv1, pv2 = r1.path_params["p"], r2.path_params["p"]
hv1, hv2 = r1.headers["h"], r2.headers["h"]
cv1, cv2 = r1.cookies["c"], r2.cookies["c"]
sv1, sv2 = r1.state.user, r2.state.user

conn = HTTPConnection()
conn.state.user = C()
conn_user = conn.state.user

resp = FastAPIResponse(content=A(), status_code=202)
resp_content = resp.content
resp_status = resp.status_code

async def read_body(req):
    return await req.json()

async_json = read_body(r1)
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    for left, right in (("q1", "q2"), ("p1", "p2"), ("h1", "h2"), ("c1", "c2"), ("s1", "s2")):
        assert _points(res, left) and _points(res, right)
        assert _points(res, left).isdisjoint(_points(res, right))

    for left, right in (("qv1", "qv2"), ("pv1", "pv2"), ("hv1", "hv2"), ("cv1", "cv2")):
        assert any("A()" in o for o in _points(res, left))
        assert any("B()" in o for o in _points(res, right))
        assert _points(res, left).isdisjoint(_points(res, right))

    assert any("C()" in o for o in _points(res, "sv1"))
    assert any("D()" in o for o in _points(res, "sv2"))
    assert _points(res, "sv1").isdisjoint(_points(res, "sv2"))
    assert any("C()" in o for o in _points(res, "conn_user"))
    assert any("A()" in o for o in _points(res, "resp_content"))
    assert any("202" in o for o in _points(res, "resp_status"))
    assert res.points_to("async_json")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_starlette_uploadfile_filename_and_state_isolation(policy: str) -> None:
    source = """
from starlette.datastructures import State, UploadFile

class A: pass
class B: pass
class FileObj: pass

u1 = UploadFile(filename="first.txt", file=FileObj())
u2 = UploadFile(filename="second.txt")
fn1 = u1.filename
fn2 = u2.filename
fobj = u1.file

s1 = State({"item": A()})
s2 = State({"item": B()})
s3 = State()
s3.extra = A()
it1 = s1.item
it2 = s2.item
ex3 = s3.extra
missing = s3.unknown_attr
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    fn1 = _points(res, "fn1")
    fn2 = _points(res, "fn2")
    assert any("first.txt" in o for o in fn1)
    assert any("second.txt" in o for o in fn2)
    assert not any("METHOD" in o or "filename(" in o for o in fn1 | fn2)
    assert fn1.isdisjoint(fn2)
    assert any("FileObj()" in o for o in _points(res, "fobj"))

    assert any("A()" in o for o in _points(res, "it1"))
    assert any("B()" in o for o in _points(res, "it2"))
    assert _points(res, "it1").isdisjoint(_points(res, "it2"))
    assert any("A()" in o for o in _points(res, "ex3"))
    assert res.points_to("missing")


def test_requests_sessions_models_and_fastapi_responses_preserve_parents() -> None:
    source = """
from requests.sessions import Session
from requests.models import PreparedRequest, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

class Payload: pass
class Body: pass

s = Session()
r = s.get("https://example.com")
data = r.json()
text = r.text
status = r.status_code

req = Request(method="POST", url="https://example.com", json=Body())
req_method = req.method
req_json = req.json
prep = PreparedRequest()
prep_headers = prep.headers

jr = JSONResponse(content=Payload(), status_code=201, media_type="application/json", headers={"x": "1"})
jc = jr.content
js = jr.status_code
jm = jr.media_type
jh = jr.headers

hr = HTMLResponse(content="<p>ok</p>", status_code=200)
rr = RedirectResponse(content="/next", status_code=307)
fr = FileResponse(content="file.bin", status_code=200)
hc = hr.content
rs = rr.status_code
fc = fr.content
"""
    res = PointerAnalysis(source, k=1).run()
    assert res.complete
    assert not res.unknown_details()

    assert any("requests.Response" in o for o in _points(res, "r"))
    assert any("DICT" in o for o in _points(res, "data"))
    assert any("''" in o for o in _points(res, "text"))
    assert any("200" in o for o in _points(res, "status"))
    assert any("POST" in o for o in _points(res, "req_method"))
    assert any("Body()" in o for o in _points(res, "req_json"))
    assert any("DICT" in o for o in _points(res, "prep_headers"))

    assert any("Payload()" in o for o in _points(res, "jc"))
    assert any("201" in o for o in _points(res, "js"))
    assert any("application/json" in o for o in _points(res, "jm"))
    assert any("dict()" in o for o in _points(res, "jh"))
    assert any("<p>ok</p>" in o for o in _points(res, "hc"))
    assert any("307" in o for o in _points(res, "rs"))
    assert any("file.bin" in o for o in _points(res, "fc"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_flask_redirect_without_response_returns_default_response(policy: str) -> None:
    source = """
from flask import redirect

class CustomResponse:
    pass

r_default = redirect("/login")
r_explicit_none = redirect("/home", code=301, Response=None)
r_custom = redirect("/next", code=302, Response=CustomResponse)
"""
    res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert res.complete
    assert not res.unknown_details()

    default_pts = _points(res, "r_default")
    none_pts = _points(res, "r_explicit_none")
    custom_pts = _points(res, "r_custom")
    assert any("flask.Response" in o for o in default_pts)
    assert any("flask.Response" in o for o in none_pts)
    assert any("CustomResponse" in o for o in custom_pts)
    assert not any("None" in o for o in default_pts | none_pts | custom_pts)
