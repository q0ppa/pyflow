"""Regression tests for semantic propagator soundness, precision, and performance fixes."""

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators.base import (
    SemanticPropagator,
    build_default_propagators,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.propagators._callable_allocs import (
    _CallableAllocMixin,
)


def _pts(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def _has_kind(result, name: str, substr: str) -> bool:
    return any(substr in str(obj) for obj in result.points_to(name))


# 1. Soundness #1: live NameError crash in schedule_unbound_init


@pytest.mark.parametrize("assign_result", [True, False])
def test_schedule_unbound_init_no_name_error(assign_result: bool):
    call_line = "c = C(s)" if assign_result else "C(s)"
    source = f"""
class S: pass
s = S()
def my_init(self, x):
    self.x = x
class C:
    def __new__(cls, x):
        inst = object.__new__(cls)
        inst.__init__ = my_init
        return inst
{call_line}
"""
    res = PointerAnalysis(source, k=1).run()
    assert res.complete
    if assign_result:
        assert _pts(res, "c")


# 2. Soundness #11: init_may_return_none, non-FunctionObject __init__, dynamic __new__


def test_init_returning_none_reg_and_noop_preserves_instance():
    source_reg = """
class S: pass
s = S()
class Box:
    def __init__(self, x):
        self.x = x
        res = None
        return res
b = Box(s)
got = b.x
"""
    res_reg = PointerAnalysis(source_reg, k=1).run()
    assert _pts(res_reg, "b")
    assert _pts(res_reg, "got") == _pts(res_reg, "s")

    source_noop = """
class S: pass
s = S()
def noop():
    pass
class Box:
    def __init__(self, x):
        self.x = x
        return noop()
b = Box(s)
got = b.x
"""
    res_noop = PointerAnalysis(source_noop, k=1).run()
    assert _pts(res_noop, "b")
    assert _pts(res_noop, "got") == _pts(res_noop, "s")

    source_non_none = """
class C:
    def __init__(self):
        return object()
x = C()
"""
    res_bad = PointerAnalysis(source_non_none, k=1).run()
    assert not res_bad.points_to("x")
    assert any(
        d["kind"] == "invalid_call" and "non-None" in d["message"]
        for d in res_bad.unknown_details()
    )


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_check_constructor_accepts_callable_instance_init_and_dynamic_new(policy: str):
    source_callable_init = """
class S: pass
s = S()
class InitFn:
    def __call__(self, x):
        global got
        got = x
got = None
class C:
    def __init__(self):
        pass
C.__init__ = InitFn()
c = C(s)
"""
    res = PointerAnalysis(source_callable_init, k=1, worklist_policy=policy).run()
    assert _pts(res, "c")
    assert _pts(res, "s").issubset(_pts(res, "got"))

    source_dynamic_new = """
class F: pass
f = F()
def make(cls, x):
    return f
class C:
    def __init__(self, a, b, c):
        pass
C.__new__ = make
c = C(1)
"""
    res_new = PointerAnalysis(source_dynamic_new, k=1, worklist_policy=policy).run()
    assert _pts(res_new, "f").issubset(_pts(res_new, "c"))


# 3. Soundness #10 + Precision P1 + Speed S2: _guards.py


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_guards_sound_for_dynamic_instancecheck_and_proxy_hooks(policy: str):
    cases = [
        # Dynamic Meta.__instancecheck__
        """
class Meta(type): pass
class Target(metaclass=Meta): pass
class Other: pass
def chk(cls, inst): return True
Meta.__instancecheck__ = chk
o = Other()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(o)
""",
        # Conditional Meta.__instancecheck__
        """
flag = True
class Meta(type):
    if flag:
        def __instancecheck__(cls, inst):
            return True
class Target(metaclass=Meta): pass
class Other: pass
o = Other()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(o)
""",
        # Dynamic Proxy.__getattribute__
        """
class Target: pass
class Proxy: pass
def ga(self, name): return Target
Proxy.__getattribute__ = ga
p = Proxy()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(p)
""",
        # Conditional Proxy.__getattribute__
        """
flag = True
class Target: pass
class Proxy:
    if flag:
        def __getattribute__(self, name):
            return Target
p = Proxy()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(p)
""",
        # Opaque metaclass base
        """
from missing_mod import UnknownMeta
class Meta(UnknownMeta): pass
class Target(metaclass=Meta): pass
class Other: pass
o = Other()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(o)
""",
        # Opaque proxy base
        """
from missing_mod import UnknownBase
class Target: pass
class Proxy(UnknownBase): pass
p = Proxy()
def check(x):
    if isinstance(x, Target):
        return x
    return None
y = check(p)
""",
        # Negated isinstance with dynamic Meta.__instancecheck__
        """
class Meta(type): pass
class Target(metaclass=Meta): pass
def chk(cls, inst): return False
Meta.__instancecheck__ = chk
t = Target()
def check(x):
    if not isinstance(x, Target):
        return x
    return None
y = check(t)
""",
        # Module __class__ reassignment in isinstance guard
        """
import math
class MyMod: pass
math.__class__ = MyMod
def check(x):
    if isinstance(x, MyMod):
        return x
    return None
y = check(math)
""",
    ]
    for source in cases:
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        y_pts = res.points_to("y")
        assert any(
            not (getattr(obj, "value", ...) is None and "ConstantObject" in type(obj).__name__)
            for obj in y_pts
        ), f"guard unsoundly dropped live object for policy={policy}:\n{source}\ngot y={y_pts}"


def test_guards_precision_narrows_builtin_types_and_callables():
    source = """
class A: pass
def helper():
    pass
a = A()
y_str = None
z_str = None
y_union = None
z_union = None
y_not_int = None
y_cls = None
def g(x):
    global y_str, z_str, y_union, z_union, y_not_int, y_cls
    if isinstance(x, str):
        y_str = x
    else:
        z_str = x
    if isinstance(x, (str, int)):
        y_union = x
    else:
        z_union = x
    if not isinstance(x, int):
        y_not_int = x
    if isinstance(x, A):
        y_cls = x
g("hi")
g(1)
g(a)
g(helper)
"""
    res = PointerAnalysis(source, k=1).run()
    assert _has_kind(res, "y_str", "hi")
    assert not _has_kind(res, "y_str", "A()")
    assert not _has_kind(res, "y_str", "helper")

    assert _has_kind(res, "y_union", "hi")
    assert _has_kind(res, "y_union", "1")
    assert not _has_kind(res, "y_union", "A()")
    assert not _has_kind(res, "y_union", "helper")

    assert not _has_kind(res, "y_not_int", "'1'") and not any(
        getattr(o, "value", None) == 1 and type(o).__name__ == "ConstantObject"
        for o in res.points_to("y_not_int")
    )
    assert _has_kind(res, "y_not_int", "A()")

    assert _has_kind(res, "y_cls", "A()")
    assert not _has_kind(res, "y_cls", "helper")
    assert not _has_kind(res, "y_cls", "hi")


def test_guards_keep_class_instance_of_metaclass():
    source = """
class Meta(type): pass
class C(metaclass=Meta): pass
def helper(): pass
def check(x):
    if isinstance(x, Meta):
        return x
    return None
y1 = check(C)
y2 = check(helper)
"""
    res = PointerAnalysis(source, k=1).run()
    assert _has_kind(res, "y1", "C")
    assert not _has_kind(res, "y2", "helper")


# 4 & 5. Soundness #12 & Medium: _class_construction.py


def test_metaclass_keywords_reach_new_and_init():
    source_init = """
class S: pass
s = S()
class Meta(type):
    def __init__(cls, name, bases, ns, tag=None):
        cls.tag = tag
class C(metaclass=Meta, tag=s):
    pass
got = C.tag
"""
    res_init = PointerAnalysis(source_init, k=1).run()
    assert _pts(res_init, "s").issubset(_pts(res_init, "got"))

    source_new = """
class S: pass
s = S()
reg = []
class Meta(type):
    def __new__(mcls, name, bases, ns, *, registry):
        cls = super().__new__(mcls, name, bases, ns)
        registry.append(s)
        registry.append(cls)
        return cls
class C(metaclass=Meta, registry=reg):
    pass
got = reg[0]
"""
    res_new = PointerAnalysis(source_new, k=1).run()
    assert _pts(res_new, "C")
    assert _pts(res_new, "s").issubset(_pts(res_new, "got"))


def test_conditional_metaclass_new_and_prepare():
    source = """
flag = True
class S: pass
s = S()
class Meta(type):
    if flag:
        def __prepare__(name, bases):
            return {"prepared": s}
        def __new__(mcls, name, bases, ns):
            ns["injected"] = s
            return type.__new__(mcls, name, bases, ns)
class C(metaclass=Meta):
    pass
got_inj = C.injected
got_prep = C.prepared
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "s").issubset(_pts(res, "got_inj"))
    assert _pts(res, "s").issubset(_pts(res, "got_prep"))


def test_enum_indirect_inheritance_and_annotated_members():
    source = """
import enum
class BaseEnum(enum.Enum):
    pass
class Color(BaseEnum):
    RED: int = 1
    GREEN = 2
    BARE: int
v_red = Color.RED.value
v_green = Color.GREEN.value
bare_pts = Color.BARE
"""
    res = PointerAnalysis(source, k=1).run()
    assert any("const:1:" in o for o in res.points_to("v_red"))
    assert any("const:2:" in o for o in res.points_to("v_green"))
    assert not res.points_to("bare_pts")


def test_dynamic_namespace_keys_in_metaclass_new_and_type():
    source_meta = """
from missing_mod import get_key
class S: pass
s = S()
class Meta(type):
    def __new__(mcls, name, bases, ns):
        ns[get_key()] = s
        return type.__new__(mcls, name, bases, ns)
class C(metaclass=Meta):
    pass
got = C.x
"""
    res_meta = PointerAnalysis(source_meta, k=1).run()
    assert _pts(res_meta, "s").issubset(_pts(res_meta, "got"))

    source_type = """
from missing_mod import get_key
class S: pass
s = S()
ns = {}
ns[get_key()] = s
C = type("C", (), ns)
got = C.x
"""
    res_type = PointerAnalysis(source_type, k=1).run()
    assert _pts(res_type, "s").issubset(_pts(res_type, "got"))


# 6. Soundness #13 & Medium: _call_effects.py


def test_builtin_container_subclass_init_super_and_unbound():
    source = """
class S: pass
s = S()
class MyList(list):
    def __init__(self, tag, items):
        self.tag = tag
        super().__init__(items)
class MyList2(list):
    def __init__(self, tag, items):
        self.tag = tag
        list.__init__(self, items)
class MySet(set):
    def __init__(self, tag, items):
        super().__init__(items)
class MyDict(dict):
    def __init__(self, **kw):
        super().__init__(**kw)
class MyDict2(dict):
    def __init__(self, tag, data):
        super().__init__(data)
ml1 = MyList(s, [s])
ml2 = MyList2(s, [s])
ms = MySet(s, [s])
md1 = MyDict(a=s)
md2 = MyDict2(s, {"a": s})
g1 = ml1[0]
g2 = ml2[0]
gs = next(iter(ms))
gd1 = md1["a"]
gd2 = md2["a"]
"""
    res = PointerAnalysis(source, k=1).run()
    for name in ("g1", "g2", "gs", "gd1", "gd2"):
        assert _pts(res, "s").issubset(_pts(res, name)), f"missing s in {name}: {_pts(res, name)}"


def test_inspect_signature_class_and_callable_instance():
    source = """
import inspect
class S: pass
s = S()
class Foo:
    def __init__(self, a=s):
        pass
class Callable:
    def __call__(self, a=s):
        pass
d_cls = inspect.signature(Foo).parameters["a"].default
d_inst = inspect.signature(Callable()).parameters["a"].default
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "s").issubset(_pts(res, "d_cls"))
    assert _pts(res, "s").issubset(_pts(res, "d_inst"))


def test_copy_deepcopy_and_pickle_nested_hooks():
    source = """
import copy
import pickle
seen_copy = None
seen_pickle = None
class Leaf:
    def __deepcopy__(self, memo):
        global seen_copy
        seen_copy = self
        return self
    def __getstate__(self):
        global seen_pickle
        seen_pickle = self
        return {}
leaf = Leaf()
out_copy = copy.deepcopy([leaf])
pickle.dumps([leaf])
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "leaf").issubset(_pts(res, "seen_copy"))
    assert _pts(res, "leaf").issubset(_pts(res, "seen_pickle"))
    assert not any("Leaf" in str(o) for o in res.points_to("out_copy"))


def test_builtin_new_returns_abstract_object():
    source = """
xl = list.__new__(list)
xd = dict.__new__(dict)
xo = object.__new__(int)
"""
    res = PointerAnalysis(source, k=1).run()
    assert res.points_to("xl")
    assert res.points_to("xd")
    assert res.points_to("xo")


# 7. Soundness #19 & Medium: _dataclasses.py


def test_local_dataclass_default_and_default_factory():
    source = """
from dataclasses import dataclass, field
class S: pass
s = S()
def build(val):
    def make_val():
        return val
    @dataclass
    class D:
        x: object = field(default_factory=make_val)
        y: object = field(default=val)
    return D()
d = build(s)
gx = d.x
gy = d.y
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "s").issubset(_pts(res, "gx"))
    assert _pts(res, "s").issubset(_pts(res, "gy"))


def test_dataclass_asdict_and_astuple_recurse_into_containers():
    source = """
from dataclasses import dataclass, asdict, astuple
class S: pass
s = S()
@dataclass
class Inner:
    v: object
@dataclass
class Outer:
    items: list
    mapping: dict
o = Outer([Inner(s)], {"a": Inner(s)})
d = asdict(o)
g_list = d["items"][0]["v"]
g_dict = d["mapping"]["a"]["v"]
t = astuple(o)
g_tup = t[0][0][0]
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "s").issubset(_pts(res, "g_list"))
    assert _pts(res, "s").issubset(_pts(res, "g_dict"))
    assert _pts(res, "s").issubset(_pts(res, "g_tup"))


def test_dataclass_post_init_plain_function():
    source = """
from dataclasses import dataclass
class S: pass
s = S()
def post(self):
    self.x = s
@dataclass
class D:
    x: object = None
D.__post_init__ = post
d = D()
got = d.x
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "s").issubset(_pts(res, "got"))


# 8. Soundness Medium: _dynamic_eval.py


def test_dynamic_type_keeps_resolvable_bases_when_one_is_missing():
    source = """
from missing_mod import Unknown
class Marker: pass
m = Marker()
class Base:
    marker = m
C = type("C", (Base, Unknown), {})
got = C.marker
"""
    res = PointerAnalysis(source, k=1).run()
    assert _pts(res, "m").issubset(_pts(res, "got"))


def test_exec_eval_namespace_marks_ns_variable_incomplete():
    source = """
ns = {}
exec("x = 1", ns)
"""
    res = PointerAnalysis(source, k=1).run()
    assert not res.complete
    assert any(
        "dynamic_code_namespace" in str(r) or "namespace" in str(r)
        for r in res.incomplete_reasons()
    )


# 9. Soundness Medium: _field_ops.py


def test_module_dunder_class_reassignment():
    source = """
import math
class MyMod: pass
math.__class__ = MyMod
cls = math.__class__
"""
    res = PointerAnalysis(source, k=1).run()
    assert _has_kind(res, "cls", "MyMod")
    assert _has_kind(res, "cls", "module")


# 10 & 11. Speed S4, S5, S6: record_semantic_events flag, plain attrs, fast dispatch, _visit


def test_propagator_chain_unattached_error_and_plain_attrs_after_attach():
    prop = SemanticPropagator()
    with pytest.raises(RuntimeError, match="not attached"):
        _ = prop.state

    chain = build_default_propagators(index_sensitive=True)
    assert chain._constraint_dispatch is not None

    res = PointerAnalysis("x = 1\ny = x\n", context_policy="1-cfa").run()
    assert res.complete


def test_record_semantic_events_false_skips_event_allocation():
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver.core import PointerSolver

    class QuietConfig(Config):
        record_semantic_events: bool = False

    base_cfg = Config(context_policy="1-cfa", index_sensitive=True)
    quiet_cfg = QuietConfig(**{f: getattr(base_cfg, f) for f in base_cfg.__dataclass_fields__})
    pa = PointerAnalysis(
        "class Box:\n    def __init__(self, x):\n        self.x = x\nb = Box(1)\ny = b.x\n", k=1
    )
    orig_init = PointerSolver.__init__

    def patched_init(self, state, config, *args, **kwargs):
        return orig_init(self, state, quiet_cfg, *args, **kwargs)

    PointerSolver.__init__ = patched_init
    try:
        res = pa.run()
    finally:
        PointerSolver.__init__ = orig_init
    assert res.complete
    assert len(res._state._semantic_events) == 0


def test_collect_global_slot_names_iterative_matches_expected():
    from pyflow.frontend.canonical.lower import lower_code_string_to_graph

    graph = lower_code_string_to_graph(
        "def f(a):\n    return GLOB_X + a + GLOB_Y\n",
        mode="exec",
        qualname="m",
        kind="module",
        flow_sensitive_ssa=False,
    )
    fn_graph = next(s for s in graph.subscopes if s.name == "f")
    names = _CallableAllocMixin._collect_global_slot_names(fn_graph)
    assert "GLOB_X" in names
    assert "GLOB_Y" in names
    assert "a" not in names
