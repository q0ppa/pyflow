"""Regression tests for k-CFA translator and dataflow soundness/precision/speed fixes."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.dataflow import solver as df_solver
from pyflow.analysis.alias.kcfa.analysis.dataflow.liveness import LivenessAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import AllocKind


def _raw_objects(result, name: str):
    objs = set()
    for _, _, pts in result._iter_named_bindings(name):
        objs.update(pts)
    return objs


def _kinds(result, name: str):
    return {obj.alloc_site.kind for obj in _raw_objects(result, name)}


def _class_names(result, name: str):
    out = set()
    for obj in _raw_objects(result, name):
        cls_obj = getattr(obj, "class_obj", None)
        ir = getattr(cls_obj, "ir", None)
        if ir is not None:
            out.add(ir.name)
    return out


# ---------------------------------------------------------------------------
# 1. Soundness #22: _translate_raise shadowing & dynamic/lowercase targets
# ---------------------------------------------------------------------------


def test_raise_shadowed_builtin_exception_name_preserves_instance():
    source = """
class Marker:
    pass

def f(ValueError):
    raise ValueError

m = Marker()
try:
    f(m)
except Exception as caught:
    out = caught
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "out")


def test_raise_shadowed_custom_class_name_preserves_instance():
    source = """
class Marker:
    pass

class CustomError(Exception):
    pass

def f(CustomError):
    raise CustomError

m = Marker()
try:
    f(m)
except Exception as caught:
    out = caught
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "out")


def test_raise_unrelated_scope_class_name_is_not_assumed_class():
    source = """
class Marker:
    pass

def other():
    class CustomError(Exception):
        pass
    return CustomError

def fail(x):
    raise x

try:
    fail(Marker())
except Exception as caught:
    out = caught
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "out")


def test_raise_dynamic_call_target_runs_init_and_instantiates():
    source = """
class Marker:
    pass

seen = None

class CustomError(Exception):
    def __init__(self):
        global seen
        seen = Marker()
        self.payload = Marker()

def get_cls():
    return CustomError

try:
    raise get_cls()
except Exception as caught:
    out_payload = caught.payload
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "seen")
    assert "Marker" in _class_names(result, "out_payload")


def test_raise_lowercase_local_class_var_runs_init():
    source = """
class Marker:
    pass

seen = None

class CustomError(Exception):
    def __init__(self):
        global seen
        seen = Marker()
        self.payload = Marker()

err_cls = CustomError
try:
    raise err_cls
except Exception as caught:
    out_payload = caught.payload
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "seen")
    assert "Marker" in _class_names(result, "out_payload")


def test_raise_subscript_class_target_runs_init():
    source = """
class Marker:
    pass

seen = None

class CustomError(Exception):
    def __init__(self):
        global seen
        seen = Marker()
        self.payload = Marker()

errs = [CustomError]
try:
    raise errs[0]
except Exception as caught:
    out_payload = caught.payload
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "seen")
    assert "Marker" in _class_names(result, "out_payload")


# ---------------------------------------------------------------------------
# 2. Soundness #23: relative from .sub import sub & shadowed @dataclass
# ---------------------------------------------------------------------------


def test_relative_import_same_name_attribute_binds_attribute(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub.py").write_text(
        "class Marker:\n    pass\n\ndef sub():\n    return Marker()\n",
        encoding="utf-8",
    )
    entry = pkg / "main.py"
    entry.write_text("from .sub import sub\nout = sub()\n", encoding="utf-8")

    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()
    assert "Marker" in _class_names(result, "out")


def test_relative_import_submodule_binds_module(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub.py").write_text(
        "class Marker:\n    pass\n\ndef make():\n    return Marker()\n",
        encoding="utf-8",
    )
    entry = pkg / "main.py"
    entry.write_text("from . import sub\nout = sub.make()\n", encoding="utf-8")

    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()
    assert "Marker" in _class_names(result, "out")


def test_shadowed_dataclass_decorator_preserves_return_value():
    source = """
class Wrapper:
    pass

w = Wrapper()

def dataclass(cls):
    return w

@dataclass
class C:
    pass

out = C
"""
    result = PointerAnalysis(source).run()
    assert "Wrapper" in _class_names(result, "out")


def test_rebound_imported_dataclass_decorator_preserves_return_value():
    source = """
from dataclasses import dataclass

class Wrapper:
    pass

w = Wrapper()

def fake_dc(cls):
    return w

dataclass = fake_dc

@dataclass
class C:
    pass

out = C
"""
    result = PointerAnalysis(source).run()
    assert "Wrapper" in _class_names(result, "out")


# ---------------------------------------------------------------------------
# 3. Soundness Medium: `in`/`not in` element __eq__ & indirect Enum subclass
# ---------------------------------------------------------------------------


def test_in_and_not_in_custom_iter_preserve_element_eq_side_effects():
    source = """
class Marker:
    pass

seen_in = None
seen_not_in = None

class ItemIn:
    def __eq__(self, other):
        global seen_in
        seen_in = Marker()
        return False

class ItemNotIn:
    def __eq__(self, other):
        global seen_not_in
        seen_not_in = Marker()
        return False

class BagIn:
    def __iter__(self):
        yield ItemIn()

class BagNotIn:
    def __iter__(self):
        yield ItemNotIn()

r1 = object() in BagIn()
r2 = object() not in BagNotIn()
"""
    result = PointerAnalysis(source).run()
    assert "Marker" in _class_names(result, "seen_in")
    assert "Marker" in _class_names(result, "seen_not_in")


def test_indirect_enum_subclass_is_detected_by_translator():
    import ast
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator import IRTranslator
    from pyflow.analysis.alias.kcfa.world import World
    from pyflow.frontend.canonical.lower import lower_module_to_graph

    source = """
from enum import Enum

class Base(Enum):
    pass

class Color(Base):
    RED = 1
"""
    prev_world = World()
    world = World.fresh()
    try:
        world.setup()
        world.scope_manager.build()
        module_graph = lower_module_to_graph(ast.parse(source), qualname="enum_mod")
        translator = IRTranslator(Config())
        translator._register_subscopes(module_graph)
        base_graph = next(s for s in module_graph.subscopes if s.name == "Base")
        color_graph = next(s for s in module_graph.subscopes if s.name == "Color")
        translator._subscope_parents[base_graph] = module_graph
        translator._subscope_parents[color_graph] = module_graph
        assert translator._class_has_enum_base(color_graph, color_graph) is True
        translator.translate_class(color_graph)
        assert translator.get_enum_value_variable(color_graph, "RED") is not None
    finally:
        World.set_current(prev_world)


# ---------------------------------------------------------------------------
# 4. Precision P2: IS/IS_NOT and sound constant primitive ops omit UNKNOWN
# ---------------------------------------------------------------------------


def test_is_and_is_not_and_const_ops_emit_precise_kinds():
    source = """
class Custom:
    def __add__(self, other):
        return self

x = object()
b1 = x is None
b2 = x is not None
a = 1 + 2
c = 1 == 2
d = "x" + "y"
e = 1 in [1, 2]
def neg_local():
    n = 1
    return -n
f = neg_local()
u = Custom() + 1
"""
    result = PointerAnalysis(source).run()
    assert _kinds(result, "b1") == {AllocKind.BOOLEAN}
    assert _kinds(result, "b2") == {AllocKind.BOOLEAN}
    assert AllocKind.UNKNOWN not in _kinds(result, "a")
    assert AllocKind.INTEGER in _kinds(result, "a")
    assert AllocKind.UNKNOWN not in _kinds(result, "c")
    assert AllocKind.BOOLEAN in _kinds(result, "c")
    assert AllocKind.UNKNOWN not in _kinds(result, "d")
    assert AllocKind.STRING in _kinds(result, "d")
    assert AllocKind.UNKNOWN not in _kinds(result, "e")
    assert AllocKind.BOOLEAN in _kinds(result, "e")
    assert AllocKind.UNKNOWN not in _kinds(result, "f")
    assert AllocKind.INTEGER in _kinds(result, "f")
    assert "Custom" in _class_names(result, "u")


def test_binary_op_on_unknown_operand_stays_sound():
    source = """
class Ret:
    pass

class Box:
    def __add__(self, other):
        return Ret()

def add_one(x):
    return x + 1

out = add_one(Box())
"""
    result = PointerAnalysis(source).run()
    assert "Ret" in _class_names(result, "out")


# ---------------------------------------------------------------------------
# 5. Precision P3 part: `{**d1, "c": C()}` preserves precise dict keys
# ---------------------------------------------------------------------------


def test_dict_unpack_literal_preserves_precise_keys():
    source = """
class A:
    pass
class B:
    pass
class C:
    pass

d1 = {"a": A(), "b": B()}
d2 = {**d1, "c": C()}
out_a = d2["a"]
out_b = d2["b"]
out_c = d2["c"]
"""
    result = PointerAnalysis(source).run()
    assert _class_names(result, "out_a") == {"A"}
    assert _class_names(result, "out_b") == {"B"}
    assert _class_names(result, "out_c") == {"C"}


def test_dict_unpack_imprecise_and_none_key_stay_sound():
    source = """
class A:
    pass
class X:
    pass
class M:
    pass

def get_k():
    return input()

d1 = {"a": A()}
d1[get_k()] = X()
d2 = {**d1, "c": A()}
out_c = d2["c"]

dn = {None: M()}
dmn = {**dn}
out_none = dmn[None]
"""
    result = PointerAnalysis(source).run()
    assert "A" in _class_names(result, "out_c")
    assert "X" in _class_names(result, "out_c")
    assert "M" in _class_names(result, "out_none")


def test_dict_unpack_function_scope_and_global_reassign_soundness():
    source = """
class A:
    pass
class B:
    pass
class C:
    pass
class M:
    pass

def make():
    d1 = {"a": A(), "b": B()}
    d2 = {**d1, "c": C()}
    return d2["a"], d2["c"]

ra, rc = make()

g = {"a": A()}
def swap():
    global g
    g = {None: M()}
swap()
gm = {**g}
out_gm = gm[None]
"""
    result = PointerAnalysis(source).run()
    assert _class_names(result, "ra") == {"A"}
    assert _class_names(result, "rc") == {"C"}
    assert "M" in _class_names(result, "out_gm")


# ---------------------------------------------------------------------------
# 6. Precision P5 part: `(*p, c)` preserves positional keys for tuple literals
# ---------------------------------------------------------------------------


def test_sequence_unpack_known_tuple_preserves_positions():
    source = """
class A:
    pass
class B:
    pass
class C:
    pass

p = (A(), B())
t = (*p, C())
t0 = t[0]
t1 = t[1]
t2 = t[2]
tn1 = t[-1]
"""
    result = PointerAnalysis(source).run()
    assert _class_names(result, "t0") == {"A"}
    assert _class_names(result, "t1") == {"B"}
    assert _class_names(result, "t2") == {"C"}
    assert _class_names(result, "tn1") == {"C"}


def test_sequence_unpack_mutable_list_stays_sound():
    source = """
class A:
    pass
class B:
    pass
class C:
    pass

p = [A()]
p.append(B())
t = (*p, C())
t0 = t[0]
t2 = t[2]
"""
    result = PointerAnalysis(source).run()
    assert {"A", "B", "C"} <= _class_names(result, "t0")
    assert "C" in _class_names(result, "t2")


# ---------------------------------------------------------------------------
# 7. Speed S7: WorklistSolver unwraps CFG once & Liveness caches fields
# ---------------------------------------------------------------------------


def test_worklist_solver_unwraps_cfg_once():
    from pyflow.frontend.canonical.lower import lower_module_to_graph

    tree = ast.parse("x = 1\ny = x + 2\n")
    graph = lower_module_to_graph(tree, qualname="test_mod")
    analysis = LivenessAnalysis(graph, graph, config=None)
    calls = []
    orig_unwrap = df_solver._unwrap_cfg

    def counting_unwrap(cfg):
        calls.append(cfg)
        return orig_unwrap(cfg)

    with patch.object(df_solver, "_unwrap_cfg", side_effect=counting_unwrap):
        in_facts, out_facts = df_solver.WorklistSolver.solve(analysis)

    assert len(calls) == 1
    assert in_facts is not None and out_facts is not None
