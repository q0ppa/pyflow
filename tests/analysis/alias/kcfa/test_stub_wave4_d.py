"""Wave 4 Group D isolation & soundness regressions for pydantic, pytest, and typing_extensions stubs."""

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def test_pydantic_basemodel_has_no_shared_class_level_model_fields() -> None:
    source = """
from pydantic import BaseModel

class Alpha: pass
class Beta: pass

class ModelA(BaseModel):
    pass

class ModelB(BaseModel):
    pass

class ModelASub(ModelA):
    pass

alpha = Alpha()
beta = Beta()

ModelA.model_fields["only_a"] = alpha
ModelASub.model_fields["only_sub"] = beta

a_cls = ModelA.model_fields
b_cls = ModelB.model_fields
sub_cls = ModelASub.model_fields
a_from_b = ModelB.model_fields.get("only_a")
sub_from_b = ModelB.model_fields.get("only_sub")
a_inst = ModelA().model_fields.get("only_a")
b_inst = ModelB().model_fields.get("only_a")
"""
    result = PointerAnalysis(source, k=1).run()
    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "a_cls").isdisjoint(_points(result, "b_cls"))
    # ``__init_subclass__`` allocates a distinct dict for ``ModelASub`` even though
    # k-CFA MRO lookup conservatively retains the inherited ``ModelA.model_fields`` entry.
    assert _points(result, "sub_cls") - _points(result, "a_cls")
    assert _points(result, "sub_cls").isdisjoint(_points(result, "b_cls"))
    assert _points(result, "alpha") <= _points(result, "a_inst")
    assert not _points(result, "a_from_b")
    assert not _points(result, "sub_from_b")
    assert not _points(result, "b_inst")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_pydantic_classmethods_do_not_funnel_through_shared_init(policy: str) -> None:
    source = """
from pydantic import BaseModel, Field

class Alpha: pass
class Beta: pass
class DefaultA: pass
class DefaultB: pass

ma = Alpha()
mb = Beta()

class ModelA(BaseModel):
    x: object
    da: object = Field(default_factory=DefaultA)

class ModelB(BaseModel):
    x: object
    db: object = Field(default_factory=DefaultB)

v1 = ModelA.model_validate({"x": ma})
v2 = ModelB.model_validate({"x": mb})
v1x, v2x = v1.x, v2.x
v1d, v2d = v1.da, v2.db

v_non_dict = ModelA.model_validate(object())
v_nd_d = v_non_dict.da

vj1 = ModelA.model_validate_json('{"x": 1}')
vj2 = ModelB.model_validate_json('{"x": 2}')
vj1d, vj2d = vj1.da, vj2.db

c1 = ModelA.model_construct(x=ma)
c2 = ModelB.model_construct(x=mb)
c1x, c2x = c1.x, c2.x

p1 = ModelA.parse_obj({"x": ma})
p2 = ModelB.parse_obj({"x": mb})
p1x, p2x = p1.x, p2.x

p_non_dict = ModelB.parse_obj(object())
p_nd_d = p_non_dict.db

pr1 = ModelA.parse_raw(b"{}")
pr2 = ModelB.parse_raw(b"{}")
pr1d, pr2d = pr1.da, pr2.db

d1 = v1.dict()["x"]
d2 = v2.dict()["x"]
"""
    result = PointerAnalysis(source, k=1, worklist_policy=policy).run()
    assert result.complete
    assert not result.unknown_details()

    alpha = _points(result, "ma")
    beta = _points(result, "mb")
    assert alpha and beta

    for left, right in (("v1", "v2"), ("vj1", "vj2"), ("c1", "c2"), ("p1", "p2"), ("pr1", "pr2")):
        assert _points(result, left).isdisjoint(_points(result, right))

    for a_field, b_field in (("v1x", "v2x"), ("c1x", "c2x"), ("p1x", "p2x")):
        assert _points(result, a_field) == alpha
        assert _points(result, b_field) == beta

    assert any("DefaultA" in obj for obj in _points(result, "v1d"))
    assert not any("DefaultB" in obj for obj in _points(result, "v1d"))
    assert any("DefaultB" in obj for obj in _points(result, "v2d"))
    assert not any("DefaultA" in obj for obj in _points(result, "v2d"))

    assert any("DefaultA" in obj for obj in _points(result, "v_nd_d"))
    assert not any("DefaultB" in obj for obj in _points(result, "v_nd_d"))
    assert any("DefaultB" in obj for obj in _points(result, "p_nd_d"))
    assert not any("DefaultA" in obj for obj in _points(result, "p_nd_d"))

    assert any("DefaultA" in obj for obj in _points(result, "vj1d"))
    assert not any("DefaultB" in obj for obj in _points(result, "vj1d"))
    assert any("DefaultB" in obj for obj in _points(result, "vj2d"))
    assert not any("DefaultA" in obj for obj in _points(result, "vj2d"))

    assert any("DefaultA" in obj for obj in _points(result, "pr1d"))
    assert not any("DefaultB" in obj for obj in _points(result, "pr1d"))
    assert any("DefaultB" in obj for obj in _points(result, "pr2d"))
    assert not any("DefaultA" in obj for obj in _points(result, "pr2d"))

    assert alpha <= _points(result, "d1")
    assert not any("Beta" in obj or "DefaultB" in obj for obj in _points(result, "d1"))
    assert beta <= _points(result, "d2")
    assert not any("Alpha" in obj or "DefaultA" in obj for obj in _points(result, "d2"))


def test_pydantic_model_copy_and_copy_stay_isolated() -> None:
    source = """
from pydantic import BaseModel, Field

class OrigA: pass
class OrigB: pass
class ReplA: pass
class ReplB: pass
class DefA: pass
class DefB: pass

class ModelA(BaseModel):
    item: object
    da: object = Field(default_factory=DefA)

class ModelB(BaseModel):
    item: object
    db: object = Field(default_factory=DefB)

a = ModelA(item=OrigA())
b = ModelB(item=OrigB())

mc_a = a.model_copy(update={"item": ReplA()})
mc_b = b.model_copy(update={"item": ReplB()})
cp_a = a.copy(update={"item": ReplA()})
cp_b = b.copy(update={"item": ReplB()})

mc_a_item, mc_b_item = mc_a.item, mc_b.item
cp_a_item, cp_b_item = cp_a.item, cp_b.item
"""
    result = PointerAnalysis(source, k=1).run()
    assert result.complete
    assert not result.unknown_details()

    assert _points(result, "a").isdisjoint(_points(result, "mc_a"))
    assert _points(result, "b").isdisjoint(_points(result, "mc_b"))
    assert _points(result, "mc_a").isdisjoint(_points(result, "mc_b"))
    assert _points(result, "cp_a").isdisjoint(_points(result, "cp_b"))
    assert _points(result, "a").isdisjoint(_points(result, "cp_a"))
    assert _points(result, "b").isdisjoint(_points(result, "cp_b"))

    for name in ("mc_a_item", "cp_a_item"):
        pts = _points(result, name)
        assert any("ReplA" in obj for obj in pts)
        assert not any("ReplB" in obj or "OrigB" in obj or "DefB" in obj for obj in pts)

    for name in ("mc_b_item", "cp_b_item"):
        pts = _points(result, name)
        assert any("ReplB" in obj for obj in pts)
        assert not any("ReplA" in obj or "OrigA" in obj or "DefA" in obj for obj in pts)


def test_pydantic_field_info_missing_guard_preserved() -> None:
    source = """
from pydantic import BaseModel, Field

class Value: pass

class Model(BaseModel):
    req: Value = Field(description="required")
    opt: Value = Field(default=Value())

m = Model(req=Value())
req_val = m.req
opt_val = m.opt
"""
    result = PointerAnalysis(source, k=1).run()
    assert result.complete
    assert not result.unknown_details()
    for name in ("req_val", "opt_val"):
        pts = _points(result, name)
        assert any("Value" in obj for obj in pts)
        assert not any("_MissingSentinel" in obj for obj in pts)


def test_pytest_fixture_bare_and_factory_forms_do_not_share_wrapper() -> None:
    source = """
import pytest

@pytest.fixture
def bare_a():
    return "a"

@pytest.fixture
def bare_b():
    return "b"

@pytest.fixture()
def empty_parens():
    return "empty"

@pytest.fixture(scope="module")
def scoped():
    return "scoped"

@pytest.fixture("module")
def legacy_scoped():
    return "legacy"

def raw_fixture():
    return "raw"

direct = pytest.fixture(raw_fixture, scope="module")
dec_a = pytest.fixture()
dec_b = pytest.fixture(scope="session")

@dec_a
def via_dec_a():
    return 1

@dec_b
def via_dec_b():
    return 2
"""
    result = PointerAnalysis(source, k=1).run()
    assert result.complete
    assert not result.unknown_details()

    bare_a = _points(result, "bare_a")
    bare_b = _points(result, "bare_b")
    assert any("bare_a" in obj for obj in bare_a)
    assert not any("bare_b" in obj or "_wrap_fixture" in obj for obj in bare_a)
    assert any("bare_b" in obj for obj in bare_b)
    assert not any("bare_a" in obj or "_wrap_fixture" in obj for obj in bare_b)

    for name in ("empty_parens", "scoped", "legacy_scoped"):
        pts = _points(result, name)
        assert any(name in obj for obj in pts)
        assert not any("_wrap_fixture" in obj or "None" in obj for obj in pts)

    direct = _points(result, "direct")
    assert any("raw_fixture" in obj for obj in direct)
    assert not any("_wrap_fixture" in obj for obj in direct)

    dec_a = _points(result, "dec_a")
    dec_b = _points(result, "dec_b")
    assert dec_a and dec_b
    assert dec_a.isdisjoint(dec_b)
    assert not any("_wrap_fixture" in obj or "None" in obj for obj in dec_a | dec_b)

    assert any("via_dec_a" in obj for obj in _points(result, "via_dec_a"))
    assert not any("via_dec_b" in obj for obj in _points(result, "via_dec_a"))
    assert any("via_dec_b" in obj for obj in _points(result, "via_dec_b"))
    assert not any("via_dec_a" in obj for obj in _points(result, "via_dec_b"))


def test_typing_extensions_dataclass_transform_inlines_decorator_closure() -> None:
    source = """
from typing_extensions import dataclass_transform

@dataclass_transform
class BareA:
    pass

@dataclass_transform
class BareB:
    pass

@dataclass_transform()
class EmptyParens:
    pass

@dataclass_transform(eq_default=False)
class WithKwargs:
    pass

dt_a = dataclass_transform()
dt_b = dataclass_transform(frozen_default=True)

@dt_a
class ClassA:
    pass

@dt_b
class ClassB:
    pass
"""
    result = PointerAnalysis(source, k=1).run()
    assert result.complete
    assert not result.unknown_details()

    bare_a = _points(result, "BareA")
    bare_b = _points(result, "BareB")
    assert any("BareA" in obj for obj in bare_a)
    assert not any("BareB" in obj for obj in bare_a)
    assert any("BareB" in obj for obj in bare_b)
    assert not any("BareA" in obj for obj in bare_b)

    assert any("EmptyParens" in obj for obj in _points(result, "EmptyParens"))
    assert any("WithKwargs" in obj for obj in _points(result, "WithKwargs"))

    dt_a = _points(result, "dt_a")
    dt_b = _points(result, "dt_b")
    assert dt_a and dt_b
    assert dt_a.isdisjoint(dt_b)
    assert not any("_wrap_dataclass_transform" in obj for obj in dt_a | dt_b)

    assert any("ClassA" in obj for obj in _points(result, "ClassA"))
    assert not any("ClassB" in obj for obj in _points(result, "ClassA"))
    assert any("ClassB" in obj for obj in _points(result, "ClassB"))
    assert not any("ClassA" in obj for obj in _points(result, "ClassB"))
