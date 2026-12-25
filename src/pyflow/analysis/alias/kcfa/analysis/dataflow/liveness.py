from typing import Dict, Set, Tuple

from pyflow.ir.canonical import (
    BasicBlock,
    ConstOperand,
    IRScopeGraph,
    MakeClass,
    MakeFunc,
    Reg,
)
from . import DataflowAnalysis

_FIELD_NAMES_CACHE: Dict[type, Tuple[str, ...]] = {}
_NON_TARGET_FIELD_NAMES_CACHE: Dict[type, Tuple[str, ...]] = {}
_PRIMITIVE_TYPES = (ConstOperand, str, int, float, bool, bytes)


def _dataclass_field_names(cls: type) -> Tuple[str, ...]:
    names = _FIELD_NAMES_CACHE.get(cls)
    if names is None:
        dc_fields = getattr(cls, "__dataclass_fields__", None)
        names = tuple(dc_fields) if dc_fields is not None else ()
        _FIELD_NAMES_CACHE[cls] = names
    return names


def _non_target_field_names(cls: type) -> Tuple[str, ...]:
    names = _NON_TARGET_FIELD_NAMES_CACHE.get(cls)
    if names is None:
        names = tuple(name for name in _dataclass_field_names(cls) if name != "target")
        _NON_TARGET_FIELD_NAMES_CACHE[cls] = names
    return names


def _collect_regs(value, out: Set[str]) -> None:
    if isinstance(value, Reg):
        if value.name and not value.name.startswith("$"):
            out.add(value.name)
        return
    if value is None or isinstance(value, _PRIMITIVE_TYPES):
        return
    if isinstance(value, tuple):
        for item in value:
            _collect_regs(item, out)
        return
    for name in _dataclass_field_names(type(value)):
        _collect_regs(getattr(value, name), out)


class LivenessAnalysis(DataflowAnalysis[Set[str]]):
    def __init__(self, scope, cfg: IRScopeGraph, config):
        self.is_forward = False
        self.inter_procedure = False
        self._subscope_map = (
            {sub.qualname: sub for sub in cfg.subscopes} if isinstance(cfg, IRScopeGraph) else {}
        )
        super().__init__(scope, cfg, config)

    def new_boundary_fact(self) -> Set[str]:
        return self.new_init_fact()

    def new_init_fact(self) -> Set[str]:
        return {*()}

    def meet(self, fact_1: Set[str], fact_2: Set[str]) -> Set[str]:
        return fact_1.union(fact_2)

    def need_transfer_edge(self, edge):
        return False

    def _transfer_canonical_block(self, node: BasicBlock, fact: Set[str]) -> Set[str]:
        fact_out = fact.copy()
        _collect_regs(node.terminator, fact_out)
        for stmt in reversed(node.instrs):
            tgt = getattr(stmt, "target", None)
            if isinstance(tgt, Reg) and tgt.name and not tgt.name.startswith("$"):
                fact_out.discard(tgt.name)
            for name in _non_target_field_names(type(stmt)):
                _collect_regs(getattr(stmt, name), fact_out)
            if isinstance(stmt, (MakeFunc, MakeClass)):
                sub = self._subscope_map.get(stmt.scope_qualname)
                if sub is not None:
                    fact_out.update(sub.get_cell_vars())
                    fact_out.update(sub.get_nonlocal_vars())
                    fact_out.update(sub.get_free_vars())
        return fact_out

    def transfer_node(self, node: BasicBlock, fact: Set[str]) -> Set[str]:
        return self._transfer_canonical_block(node, fact)
