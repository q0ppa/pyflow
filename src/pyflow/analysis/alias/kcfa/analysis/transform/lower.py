"""k-CFA transform pass delegating canonical IR lowering to ``pyflow.frontend.canonical``."""

from __future__ import annotations

from typing import Any

from pyflow.analysis.alias.kcfa.analysis.analysis import AnalysisConfig
from pyflow.analysis.alias.kcfa.analysis.transform.transform import Transform
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.frontend.canonical.lower import prepare_module_lowering
from pyflow.ir.canonical import IRScopeGraph, ImportModule

__all__ = ["Lower"]


class Lower(Transform):
    """Transform driver lowering an ``IRModule`` directly into an ``IRScopeGraph``."""

    def __init__(self, config: AnalysisConfig):
        super().__init__(config)
        self.results = None

    def transform(self, module: Any):
        from pyflow.analysis.alias.kcfa.world import World

        tree = (
            module.get_ast()
            if callable(getattr(module, "get_ast", None))
            else getattr(module, "stmt", None)
        )
        if tree is None:
            tree = getattr(module, "ast", None)
        if tree is None:
            tree = IRModule.empty(module.get_qualname()).get_ast()
        world = World()
        world_cfg = getattr(world, "config", None)
        analyze_all = any(
            bool(cfg.options.get("analyze_all_scopes", False))
            for cfg in getattr(world_cfg, "analysis", {}).values()
        )
        use_lazy_functions = bool(
            getattr(world_cfg, "lazy_ir_construction", False) and not analyze_all
        )
        session = prepare_module_lowering(
            tree,
            qualname=module.get_qualname(),
            name=getattr(module, "name", module.get_qualname()),
            filename=getattr(module, "filename", "<module>"),
            lazy_functions=use_lazy_functions,
        )
        graph = session.module_graph
        scope_mgr = world.scope_manager

        obj_ir = scope_mgr._scope_obj_ir
        scope_ir = scope_mgr.scope_ir
        father_setdefault = scope_mgr.father.setdefault
        scopes_add = scope_mgr.scopes.add
        names2scope = scope_mgr.names2scope
        subscope_idx = scope_mgr.subscope_idx
        subscopes_map = scope_mgr.subscopes

        def _bind_canonical_subscopes(root_parent: Any, root_graph: IRScopeGraph) -> None:
            stack = [(root_parent, root_graph)]
            while stack:
                parent_scope, scope_graph = stack.pop()
                subs = scope_graph.subscopes
                if not subs:
                    continue
                children = subscopes_map.get(parent_scope)
                if children is None:
                    children = []
                    subscopes_map[parent_scope] = children
                    seen_children = None
                else:
                    seen_children = set(children)
                for sub in subs:
                    lex = sub.lexical
                    qn = lex.qualname
                    sub_id = id(sub)
                    obj_ir[(sub_id, "canonical_ir")] = sub
                    scope_ir[(qn, "canonical_ir")] = sub
                    obj_ir[(sub_id, "lexical_info")] = lex
                    scope_ir[(qn, "lexical_info")] = lex
                    obj_ir[(sub_id, "lowering_session")] = session
                    scope_ir[(qn, "lowering_session")] = session
                    father_setdefault(sub, parent_scope)
                    scopes_add(sub)
                    names2scope[qn] = sub
                    subscope_idx[(parent_scope, lex.name)] = sub
                    if seen_children is None:
                        children.append(sub)
                    elif sub not in seen_children:
                        seen_children.add(sub)
                        children.append(sub)
                    if sub.subscopes:
                        stack.append((sub, sub))

        imports = []
        top_level_imports = []
        import_cls = ImportModule
        scope_stack = [(graph, True)]
        while scope_stack:
            scope_graph, is_eager = scope_stack.pop()
            for blk in scope_graph.blocks:
                for ins in blk.instrs:
                    if type(ins) is import_cls:
                        imports.append(ins)
                        if is_eager:
                            top_level_imports.append(ins)
            subs = scope_graph.subscopes
            if subs:
                for sub in reversed(subs):
                    scope_stack.append((sub, is_eager and sub.lexical.kind != "function"))

        scope_mgr.set_ir(module, "canonical_ir", graph)
        scope_mgr.set_ir(module, "lexical_info", graph.lexical)
        scope_mgr.set_ir(module, "lowering_session", session)
        scope_mgr.set_ir(module, "imports", imports)
        scope_mgr.set_ir(module, "top_level_imports", top_level_imports)
        _bind_canonical_subscopes(module, graph)
        self.results = graph
