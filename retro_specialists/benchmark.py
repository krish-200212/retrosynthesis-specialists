"""SynClaw-inspired route benchmarking for literature/patent coverage and RDKit grounding."""
from __future__ import annotations

from .graphs import canonical_smiles, graph_key
from .reaction_templates import load_common_reagents, match_step_templates


def _route_leaves(route: dict) -> set[str]:
    reactions = route.get("reactions") or []
    products = {canonical_smiles(rxn["product"]) for rxn in reactions}
    reactants = {canonical_smiles(item) for rxn in reactions for item in rxn.get("reactants", ())}
    return reactants - products


def score_routes(
    routes: list[dict],
    *,
    baseline_routes: list[dict] | tuple[dict, ...] = (),
    stock_smiles: set[str] | frozenset[str] | list[str] | None = None,
    check_templates: bool = True,
) -> dict:
    """Score proposed routes on literature/patent backing, novelty over baseline, and RDKit grounding."""
    total = len(routes)
    if total == 0:
        return {
            "total_routes": 0,
            "literature_backed_routes": 0,
            "patent_backed_routes": 0,
            "unverified_routes": 0,
            "literature_or_patent_rate": 0.0,
            "unique_routes_added_over_baseline": 0,
            "avg_step_count": 0.0,
            "template_supported_step_rate": 0.0,
            "stock_grounded_leaf_rate": 0.0,
        }

    baseline_keys = {graph_key(r) for r in baseline_routes}
    stock: set[str] = set(load_common_reagents())
    if stock_smiles:
        for item in stock_smiles:
            try:
                stock.add(canonical_smiles(item))
            except ValueError:
                continue

    lit_backed = 0
    patent_backed = 0
    unverified = 0
    unique_added = 0
    total_steps = 0
    template_steps = 0
    total_leaves = 0
    grounded_leaves = 0

    for route in routes:
        ev_ids = [str(e) for e in (route.get("evidence_ids") or [])]
        has_patent = any(e.startswith("patent:") for e in ev_ids)
        has_lit = any(not e.startswith("patent:") for e in ev_ids)
        if has_patent:
            patent_backed += 1
        if has_lit:
            lit_backed += 1
        if not has_patent and not has_lit:
            unverified += 1
        if graph_key(route) not in baseline_keys:
            unique_added += 1

        reactions = route.get("reactions") or []
        total_steps += len(reactions)
        if check_templates:
            for rxn in reactions:
                try:
                    if match_step_templates(rxn["product"], rxn["reactants"], limit=1):
                        template_steps += 1
                except ValueError:
                    continue

        leaves = _route_leaves(route)
        total_leaves += len(leaves)
        grounded_leaves += sum(1 for leaf in leaves if leaf in stock)

    return {
        "total_routes": total,
        "literature_backed_routes": lit_backed,
        "patent_backed_routes": patent_backed,
        "unverified_routes": unverified,
        "literature_or_patent_rate": round((total - unverified) / total, 4),
        "unique_routes_added_over_baseline": unique_added,
        "avg_step_count": round(total_steps / total, 4),
        "template_supported_step_rate": round(template_steps / total_steps, 4) if (check_templates and total_steps) else 0.0,
        "stock_grounded_leaf_rate": round(grounded_leaves / total_leaves, 4) if total_leaves else 0.0,
    }
