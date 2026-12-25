"""Regression tests for k-CFA processor soundness, precision, and order-invariance fixes."""

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


def _has(result, name: str, needle: str) -> bool:
    return any(needle in obj for obj in _points(result, name))


# 1. Soundness #3: order-dependent desc_guard & non-reactive descriptor magic checks
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_late_class_descriptor_get_order_invariant(policy: str) -> None:
    code = """
class Sentinel: pass
class Ready:
    def __get__(self, inst, owner):
        return None
class Late:
    pass
class C:
    d = Ready()

def f1():
    return C.d

def f2():
    return C.d

def late_get(self, inst, owner):
    return Sentinel()

r1 = f1()
C.d = Late()
r2 = f2()
Late.__get__ = late_get
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r2", "Sentinel()")
    assert _has(res, "r1", "Sentinel()")


def test_late_class_descriptor_fifo_equals_lifo() -> None:
    code = """
class Sentinel: pass
class Ready:
    def __get__(self, inst, owner):
        return None
class Late:
    pass
class C:
    d = Ready()

def f2():
    return C.d

def late_get(self, inst, owner):
    return Sentinel()

C.d = Late()
r2 = f2()
Late.__get__ = late_get
"""
    fifo = PointerAnalysis(code, k=1, worklist_policy="fifo").run()
    lifo = PointerAnalysis(code, k=1, worklist_policy="lifo").run()
    assert _has(fifo, "r2", "Sentinel()")
    assert _points(fifo, "r2") == _points(lifo, "r2")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_meta_descriptor_late_get_set_delete_and_conditional_get(policy: str) -> None:
    code = """
class GetS: pass
class SetS: pass
class DelS: pass
class CondS: pass

class DescGet: pass
class DescSet: pass
class DescDel: pass
class DescCond:
    if True:
        def __get__(self, inst, owner):
            return CondS()

class Meta(type):
    g = DescGet()
    s = DescSet()
    d = DescDel()
    c = DescCond()

class C(metaclass=Meta):
    pass

def dg(self, inst, owner):
    return GetS()

def ds(self, inst, val):
    inst.written = val

def dd(self, inst):
    inst.deleted = DelS()

rg = C.g
C.s = SetS()
rs = C.written
del C.d
rd = C.deleted
rc = C.c

DescGet.__get__ = dg
DescSet.__set__ = ds
DescDel.__delete__ = dd
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "rg", "GetS()")
    assert _has(res, "rs", "SetS()")
    assert _has(res, "rd", "DelS()")
    assert _has(res, "rc", "CondS()")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_super_descriptor_late_get_reactive(policy: str) -> None:
    code = """
class Sentinel: pass
class Desc: pass
class Base:
    x = Desc()
class Sub(Base):
    def get(self):
        return super().x

def late_get(self, inst, owner):
    return Sentinel()

r = Sub().get()
Desc.__get__ = late_get
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r", "Sentinel()")


# 2. Soundness #4: _installed_metaclass_call_edges missing scope
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_metaclass_call_edge_multiple_calling_contexts(policy: str) -> None:
    code = """
class MarkerA: pass
class MarkerB: pass
class Meta(type):
    def __call__(cls, x):
        return x
class Box(metaclass=Meta):
    pass
def make(v):
    return Box(v)

r1 = make(MarkerA())
r2 = make(MarkerB())
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r1", "MarkerA()")
    assert _has(res, "r2", "MarkerB()")


# 3. Soundness #6: dynamic slice(...) store into a list invalidates shifted/deleted positions
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dynamic_slice_store_invalidates_list_positions(policy: str) -> None:
    code = """
class A: pass
class C: pass
class S: pass

xs1 = [A(), S()]
sl1 = slice(0, 1)
xs1[sl1] = []
r1 = xs1[0]

xs2 = [A(), S()]
sl2 = slice(0, 0)
xs2[sl2] = [C()]
r2 = xs2[2]

xs3 = [A(), C(), S()]
sl3 = slice(1, 2)
xs3[sl3] = []
r3 = xs3[1]

xs4 = [S(), A()]
sl4 = slice(1, 2)
xs4[sl4] = []
r4 = xs4[-1]

def mutate(seq, sl):
    seq[sl] = []

xs5 = [A(), S()]
mutate(xs5, slice(0, 1))
r5 = xs5[0]
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    for var in ("r1", "r2", "r3", "r4", "r5"):
        assert _has(res, var, "S()"), (var, _points(res, var))


# 4. Soundness #10: inherited/dynamic/conditional metaclass hooks & del C.x suppressing __getattr__
def test_inherited_and_dynamic_metaclass_getattribute_marks_incomplete() -> None:
    code_inh = """
class MetaGA(type):
    def __getattribute__(cls, name):
        return name
class Base(metaclass=MetaGA):
    pass
class Sub(Base):
    pass
r = Sub.foo
"""
    res_inh = PointerAnalysis(code_inh, k=1).run()
    assert not res_inh.complete
    assert any(
        reason.get("kind") == "metaclass_getattr_unmodeled"
        for reason in res_inh.incomplete_reasons()
    )

    code_dyn = """
class Meta(type):
    pass
def ga(cls, name):
    return name
class C(metaclass=Meta):
    pass
Meta.__getattribute__ = ga
r = C.foo
"""
    res_dyn = PointerAnalysis(code_dyn, k=1).run()
    assert not res_dyn.complete
    assert any(
        reason.get("kind") == "metaclass_getattr_unmodeled"
        for reason in res_dyn.incomplete_reasons()
    )


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dynamic_metaclass_getattr_setattr_delattr_and_new(policy: str) -> None:
    code = """
class GetS: pass
class SetS: pass
class DelS: pass
class NewS: pass

class Meta(type):
    pass

def m_getattr(cls, name):
    return GetS()
def m_setattr(cls, name, val):
    cls.set_seen = val
def m_delattr(cls, name):
    cls.del_seen = DelS()

class C(metaclass=Meta):
    pass

Meta.__getattr__ = m_getattr
Meta.__setattr__ = m_setattr
Meta.__delattr__ = m_delattr

rg = C.missing
C.item = SetS()
rs = C.set_seen
del C.item
rd = C.del_seen

class NewMeta(type):
    pass

def m_new(mcs, name, bases, ns):
    out = type(name, bases, ns)
    out.new_seen = NewS()
    return out

NewMeta.__new__ = m_new
Dyn = NewMeta("Dyn", (), {})
rn = Dyn.new_seen
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "rg", "GetS()")
    assert _has(res, "rs", "SetS()")
    assert _has(res, "rd", "DelS()")
    assert _has(res, "rn", "NewS()")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_deleted_class_attr_does_not_suppress_getattr(policy: str) -> None:
    code = """
class Old: pass
class Sentinel: pass
class C:
    x = Old()
    def __getattr__(self, name):
        return Sentinel()

del C.x
r = C().x
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r", "Sentinel()")


# 5. Soundness #14: zero-arg super() inside nested function / lambda
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_zero_arg_super_in_nested_function_and_lambda(policy: str) -> None:
    code = """
class Sentinel: pass
class Base:
    def foo(self):
        return Sentinel()
class Sub(Base):
    def bar(self):
        def inner():
            return super().foo()
        return inner()
    def bar_arg(self):
        def inner(x):
            return super().foo()
        return inner(1)
    def baz(self):
        fn = lambda: super().foo()
        return fn()

r1 = Sub().bar()
r2 = Sub().bar_arg()
r3 = Sub().baz()
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r1", "Sentinel()")
    assert _has(res, "r2", "Sentinel()")
    assert _has(res, "r3", "Sentinel()")


# 6. Soundness #15: metaclass data descriptor takes precedence over class body attr
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_metaclass_data_descriptor_not_skipped_by_class_attr(policy: str) -> None:
    code = """
class Sentinel: pass
class Other: pass
class DataDesc:
    def __get__(self, inst, owner):
        return Sentinel()
    def __set__(self, inst, val):
        pass
class Meta(type):
    x = DataDesc()
    @property
    def p(cls):
        return Sentinel()
    @p.setter
    def p(cls, val):
        pass

class C(metaclass=Meta):
    x = Other()
    p = Other()

rx = C.x
rp = C.p
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "rx", "Sentinel()")
    assert _has(res, "rp", "Sentinel()")


# 7. Soundness #16: super() supports property(fget) and class-bound custom descriptor __get__
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_super_property_ctor_and_class_bound_descriptor(policy: str) -> None:
    code = """
class PropS: pass
class DescS: pass

def get_x(self):
    return PropS()

class Desc:
    def __get__(self, inst, owner):
        return DescS()

class Base:
    x = property(get_x)
    d = Desc()

class Sub(Base):
    def read_x(self):
        return super().x
    @classmethod
    def read_d(cls):
        return super().d

rx = Sub().read_x()
rd = Sub.read_d()
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "rx", "PropS()")
    assert _has(res, "rd", "DescS()")


# 8. Soundness #17: instance __dict__ read does not bypass __getattribute__ or data descriptor
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_instance_dict_read_invokes_getattribute_and_descriptor(policy: str) -> None:
    code = """
class S1: pass
class S2: pass
class C1:
    def __getattribute__(self, name):
        return S1()
class DataDesc:
    def __get__(self, inst, owner):
        return S2()
    def __set__(self, inst, val):
        pass
class C2:
    __dict__ = DataDesc()

r1 = C1().__dict__
r2 = C2().__dict__
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r1", "S1()")
    assert _has(res, "r2", "S2()")


# 9. Soundness #18: dynamic attr hooks do not receive literal ConstantObject("<unknown>")
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dynamic_attr_hooks_receive_unknown_string_not_literal_sentinel(policy: str) -> None:
    code = """
class Sentinel: pass
class Init: pass
DATA = {"real": Sentinel()}
WRITE_DATA = {"real": Init()}

class C:
    def __getattr__(self, n):
        return DATA[n]
    def __setattr__(self, n, val):
        WRITE_DATA[n] = val

c = C()
key_name = "re" + "al"
r = getattr(c, key_name)
setattr(c, key_name, Sentinel())
w = WRITE_DATA["real"]
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r", "Sentinel()")
    assert _has(res, "w", "Sentinel()")


# 10. Soundness #21: dynamic imports and fastapi.Depends
def test_import_module_unresolved_package_and_builtin_import_bugs(tmp_path) -> None:
    pkg1 = tmp_path / "pkg1"
    pkg2 = tmp_path / "pkg2"
    pkg1.mkdir()
    pkg2.mkdir()
    (pkg1 / "__init__.py").write_text("")
    (pkg1 / "sub.py").write_text("class P1: pass\nV = P1()\n")
    (pkg2 / "__init__.py").write_text("")
    (pkg2 / "helper.py").write_text("class H: pass\nVAL = H()\n")
    (pkg2 / "mod.py").write_text("""
def load():
    return __import__("helper", fromlist=["VAL"], level=1)
def load_no_fromlist():
    return __import__("missing_mod", level=1)
m_ok = load()
v_ok = m_ok.VAL
m_miss = load_no_fromlist()
""")
    (pkg2 / "target.py").write_text("class Level2: pass\nV = Level2()\n")
    sub = pkg2 / "sub"
    sub.mkdir()
    (sub / "__init__.py").write_text("")
    (sub / "target.py").write_text("class Level1: pass\nV = Level1()\n")
    (sub / "runner.py").write_text("""
def pick_level(flag):
    if flag:
        return 1
    return 2
lvl = pick_level(__name__)
m_lvl = __import__("target", fromlist=["V"], level=lvl)
v_lvl = m_lvl.V
""")
    entry = tmp_path / "main.py"
    entry.write_text("""
import importlib
import os
import pkg2.mod
import pkg2.sub.runner

p = "pkg1" if __name__ else object()
m_dyn = importlib.import_module(".sub", package=p)

fl = {"VAL"}
m_set = __import__("pkg2.helper", fromlist=fl)
v_set = m_set.VAL

v_ok = pkg2.mod.v_ok
m_miss = pkg2.mod.m_miss
v_lvl = pkg2.sub.runner.v_lvl
""")
    res = PointerAnalysis.from_project(entry, project_path=tmp_path, max_import_depth=-1).run()
    assert not res.points_to_query("m_dyn").complete
    assert _has(res, "v_set", "H()")
    assert _has(res, "v_ok", "H()")
    assert not res.points_to_query("m_miss").complete
    assert _has(res, "v_lvl", "Level1()")
    assert _has(res, "v_lvl", "Level2()")


def test_fastapi_depends_callable_instance_and_class() -> None:
    code = """
import fastapi

class M1: pass
class M2: pass

class CallableDep:
    def __init__(self, val):
        self.val = val
    def __call__(self, q):
        return self.val

class ClassDep:
    def __init__(self, x):
        self.x = M2()

out1 = fastapi.Depends(CallableDep(M1()))
out2 = fastapi.Depends(ClassDep).x
"""
    res = PointerAnalysis(code, k=1).run()
    assert _has(res, "out1", "M1()")
    assert _has(res, "out2", "M2()")


# 11. Soundness Medium: Enum(*args/**kw), Meta(*args), handle_dunder_read desc, ClassObject.__class__
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_functional_enum_and_metaclass_starred_calls(policy: str) -> None:
    code = """
import enum
class M1: pass
class M2: pass
class M3: pass

E1 = enum.Enum(*("Color1", {"RED": M1()}))
v1 = E1.RED._value_

E2 = enum.Enum(value="Color2", names={"RED": M2()})
v2 = E2.RED._value_

class Meta(type):
    pass
Dyn = Meta(*("Dyn", (), {"x": M3()}))
out = Dyn.x
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "v1", "M1()")
    assert _has(res, "v2", "M2()")
    assert _has(res, "out", "M3()")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dunder_read_custom_descriptor_and_class_reassigned_truth_fallback(policy: str) -> None:
    code = """
class EnterS: pass
class GetAttrS: pass
class BoolS: pass

class EnterDesc:
    def __get__(self, inst, owner):
        def enter():
            return EnterS()
        return enter

class GetAttrDesc:
    def __get__(self, inst, owner):
        def ga(name):
            return GetAttrS()
        return ga

class C1:
    __enter__ = EnterDesc()
    def __exit__(self, *args):
        return False

with C1() as r_enter:
    pass

class C2:
    __getattr__ = GetAttrDesc()

r_ga = C2().missing

class MetaTrue(type):
    def __bool__(cls):
        return True

class MetaSide(type):
    def __bool__(cls):
        cls.seen = BoolS()
        return True

class C3(metaclass=MetaTrue):
    pass

if C3:
    pass
C3.__class__ = MetaSide
seen = C3.seen
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r_enter", "EnterS()")
    assert _has(res, "r_ga", "GetAttrS()")
    assert _has(res, "seen", "BoolS()")


# 12. Precision P3 part: d[-1] = v must NOT poison precise keys on DictObject
def test_dict_negative_int_store_does_not_poison_other_keys() -> None:
    code = """
class A: pass
class B: pass
d = {"a": A(), 0: A()}
d[-1] = B()
ra = d["a"]
r0 = d[0]
rn = d[-1]
"""
    res = PointerAnalysis(code, k=1).run()
    assert _has(res, "ra", "A()") and not _has(res, "ra", "B()")
    assert _has(res, "r0", "A()") and not _has(res, "r0", "B()")
    assert _has(res, "rn", "B()")


# 13. Precision P5 part: constant-bound step-1 slices preserve positional keys soundly
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_constant_slice_preserves_positions_and_invalidates_on_mutation(policy: str) -> None:
    code = """
class A: pass
class B: pass
class C: pass

xs = [A(), B(), C()]
r_head = xs[:2][0]
r_mid = xs[1:3][0]
r_neg = xs[-2:][0]

ys = [A(), B(), C()]
ys_slice = ys[:2]
ys[slice(0, 1)] = []
r_mut = ys_slice[0]
"""
    res = PointerAnalysis(code, k=1, worklist_policy=policy).run()
    assert _has(res, "r_head", "A()") and not _has(res, "r_head", "C()")
    assert _has(res, "r_mid", "B()") and not _has(res, "r_mid", "A()")
    assert _has(res, "r_neg", "B()") and not _has(res, "r_neg", "A()")
    assert _has(res, "r_mut", "B()") and _has(res, "r_mut", "C()")


def test_dstar_forward_cm_keys_distinct_per_kwarg_dict_obj() -> None:
    code = """
class M1: pass
class M2: pass
class Map1:
    def keys(self):
        return ["a"]
    def __getitem__(self, k):
        return M1()
class Map2:
    def keys(self):
        return ["b"]
    def __getitem__(self, k):
        return M2()
class Box:
    def run(self, **kwargs):
        return kwargs

b1 = Box()
b2 = Box()
r1 = b1.run(**Map1())
r2 = b2.run(**Map2())
"""
    res = PointerAnalysis(code, k=1).run()
    cm_keys = [
        dep_key
        for dep_key in res.state.dependencies._dependencies
        if isinstance(dep_key, tuple) and dep_key[0] == "dstar-forward-cm-keys"
    ]
    assert len(cm_keys) >= 2
    assert len({dep_key[-1] for dep_key in cm_keys}) >= 2
    assert _has(res, "r1", "DictObject") or bool(_points(res, "r1"))
    assert _has(res, "r2", "DictObject") or bool(_points(res, "r2"))
