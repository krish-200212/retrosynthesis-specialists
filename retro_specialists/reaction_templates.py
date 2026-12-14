"""Assistive RDKit reaction-template search, simulation, and similarity utilities.

Uses the 298 permissive templates (SynFormer Apache-2.0, PaRoutes CC BY 4.0,
NVIDIA Apache-2.0) and 37 commodity reagents bundled under ``retro_specialists/data/``.
Assistive only: never restricts novel literature- or patent-backed chemistry.
"""
from __future__ import annotations

from functools import lru_cache
import itertools
import json
from pathlib import Path
import re

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, rdFingerprintGenerator

from .graphs import canonical_smiles

_DATA_DIR = Path(__file__).resolve().parent / "data"
_TEMPLATE_LIBS = ("synformer", "paroutes", "nvidia")


@lru_cache(maxsize=1)
def load_common_reagents() -> frozenset[str]:
    path = _DATA_DIR / "common_reagent_building_blocks.txt"
    if not path.is_file():
        return frozenset()
    reagents: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.lower() in {"smiles", "isosmiles"} or text.startswith("#"):
            continue
        try:
            reagents.add(canonical_smiles(text.split()[0]))
        except ValueError:
            continue
    return frozenset(reagents)


@lru_cache(maxsize=1)
def _load_families() -> dict[str, dict]:
    path = _DATA_DIR / "reaction_templates" / "families.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_templates() -> tuple[dict, ...]:
    """Load all 298 permissive reaction templates with family metadata."""
    families = _load_families()
    items: list[dict] = []
    for lib in _TEMPLATE_LIBS:
        path = _DATA_DIR / "reaction_templates" / lib / "templates.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            fam = families.get(row.get("family", ""), {})
            merged_terms = list(dict.fromkeys([
                *(row.get("search_terms") or []),
                *(fam.get("search_terms") or []),
            ]))
            row["search_terms"] = merged_terms
            row.setdefault("search_exclusions", [])
            items.append(row)
    return tuple(items)


@lru_cache(maxsize=1)
def _templates_by_id() -> dict[str, dict]:
    return {row["reaction_id"]: row for row in load_templates() if "reaction_id" in row}


def _resolve_smarts(template_id_or_smarts: str) -> str:
    row = _templates_by_id().get(template_id_or_smarts)
    return row["smarts"] if row is not None else template_id_or_smarts


def search_templates(query: str, limit: int = 10) -> list[dict]:
    """Rank bundled reaction templates against a natural-language or reaction-family query."""
    if not isinstance(query, str) or not query.strip():
        return []
    q_lower = query.lower().strip()
    tokens = [tok for tok in re.findall(r"[a-z0-9]{2,}", q_lower)]
    scored: list[tuple[int, str, dict]] = []
    for row in load_templates():
        name = str(row.get("name") or "").lower()
        family = str(row.get("family") or "").lower()
        desc = str(row.get("description") or "").lower()
        terms = [str(t).lower() for t in (row.get("search_terms") or ())]
        exclusions = [str(e).lower() for e in (row.get("search_exclusions") or ())]
        score = 0
        if q_lower in name or q_lower in family:
            score += 10
        if any(q_lower in t for t in terms):
            score += 8
        for tok in tokens:
            if tok in name:
                score += 4
            if tok in family:
                score += 3
            if any(tok in t for t in terms):
                score += 3
            if tok in desc:
                score += 1
        if any(ex in q_lower or q_lower in ex for ex in exclusions if ex):
            score -= 8
        if score > 0:
            scored.append((score, row["reaction_id"], row))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:limit]]


def _to_mol(smiles: str) -> Chem.Mol:
    canon = canonical_smiles(smiles)
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        raise ValueError("Invalid or unsanitizable SMILES")
    return mol


def _safe_canon_mol(mol: Chem.Mol) -> str | None:
    try:
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                return None
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def simulate_forward(
    template_id_or_smarts: str,
    reactant_smiles: list[str],
    max_products: int = 10,
) -> list[str]:
    """Execute a forward reaction SMARTS in RDKit and return canonical product SMILES."""
    smarts = _resolve_smarts(template_id_or_smarts)
    with rdBase.BlockLogs():
        rxn = AllChem.ReactionFromSmarts(smarts)
    if rxn is None:
        raise ValueError("Invalid reaction SMARTS")
    mols = [_to_mol(s) for s in reactant_smiles]
    if len(mols) != rxn.GetNumReactantTemplates():
        return []
    seen: set[str] = set()
    products: list[str] = []
    for perm in itertools.permutations(mols):
        try:
            outcomes = rxn.RunReactants(perm)
        except Exception:
            continue
        for tuple_out in outcomes:
            for prod in tuple_out:
                canon = _safe_canon_mol(prod)
                if canon and canon not in seen:
                    seen.add(canon)
                    products.append(canon)
                    if len(products) >= max_products:
                        return sorted(products)
    return sorted(products)


def _reverse_smarts(smarts: str) -> str:
    parts = smarts.split(">>")
    if len(parts) != 2:
        raise ValueError("Reaction SMARTS must contain exactly one '>>'")
    return f"{parts[1]}>>{parts[0]}"


def simulate_reverse(
    template_id_or_smarts: str,
    product_smiles: str,
    max_precursors: int = 10,
) -> list[list[str]]:
    """Run a template in reverse on product_smiles to generate canonical precursor SMILES lists."""
    smarts = _reverse_smarts(_resolve_smarts(template_id_or_smarts))
    with rdBase.BlockLogs():
        rxn = AllChem.ReactionFromSmarts(smarts)
    if rxn is None:
        raise ValueError("Invalid reverse reaction SMARTS")
    prod_mol = _to_mol(product_smiles)
    if rxn.GetNumReactantTemplates() != 1:
        return []
    seen: set[tuple[str, ...]] = set()
    precursors: list[list[str]] = []
    try:
        outcomes = rxn.RunReactants((prod_mol,))
    except Exception:
        return []
    for tuple_out in outcomes:
        canons = []
        valid = True
        for mol in tuple_out:
            canon = _safe_canon_mol(mol)
            if not canon:
                valid = False
                break
            canons.append(canon)
        if not valid or not canons:
            continue
        key = tuple(sorted(canons))
        if key not in seen:
            seen.add(key)
            precursors.append(list(key))
            if len(precursors) >= max_precursors:
                break
    return precursors


@lru_cache(maxsize=1)
def _compiled_templates():
    compiled = []
    for row in load_templates():
        with rdBase.BlockLogs():
            rxn = AllChem.ReactionFromSmarts(row["smarts"])
        if rxn is None or rxn.GetNumProductTemplates() != 1:
            continue
        prod_tmpl = rxn.GetProductTemplate(0)
        compiled.append((row, rxn, prod_tmpl))
    return tuple(compiled)


def match_step_templates(
    product_smiles: str,
    reactant_smiles: list[str],
    limit: int = 3,
) -> list[dict]:
    """Return bundled templates that reproduce reactant_smiles -> product_smiles (assistive)."""
    target_canon = canonical_smiles(product_smiles)
    prod_mol = _to_mol(target_canon)
    reactant_mols = [_to_mol(s) for s in reactant_smiles]
    matches: list[dict] = []
    for row, rxn, prod_tmpl in _compiled_templates():
        if rxn.GetNumReactantTemplates() != len(reactant_mols):
            continue
        if not prod_mol.HasSubstructMatch(prod_tmpl):
            continue
        hit = False
        for perm in itertools.permutations(reactant_mols):
            try:
                outcomes = rxn.RunReactants(perm)
            except Exception:
                continue
            for tuple_out in outcomes:
                for prod in tuple_out:
                    if _safe_canon_mol(prod) == target_canon:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            matches.append({
                "template_id": row["reaction_id"],
                "name": row["name"],
                "family": row["family"],
            })
            if len(matches) >= limit:
                break
    return matches


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def tanimoto_similarity(smiles_a: str, smiles_b: str) -> float:
    """Compute Morgan-fingerprint (radius=2, 2048-bit) Tanimoto similarity."""
    mol_a = _to_mol(smiles_a)
    mol_b = _to_mol(smiles_b)
    fp_a = _MORGAN_GEN.GetFingerprint(mol_a)
    fp_b = _MORGAN_GEN.GetFingerprint(mol_b)
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def propose_open_source_routes(
    target_smiles: str,
    max_depth: int = 2,
    max_routes: int = 5,
    max_templates_per_node: int = 25,
) -> list[dict[str, Any]]:
    """Lightweight open-source retrosynthesis search using RDKit + SynClaw templates.

    Expands reverse reaction templates up to ``max_depth`` steps and returns
    deduplicated route hypotheses with ``source='open_source_synclaw_rdkit'``.
    """
    target_mol = _to_mol(target_smiles)
    target_canon = Chem.MolToSmiles(target_mol, isomericSmiles=True)
    reagents = load_common_reagents()
    depth_limit = max(1, min(int(max_depth), 3))
    route_limit = max(1, min(int(max_routes), 10))
    templates = load_templates()

    def _one_step_reverse(prod_smiles: str) -> list[dict[str, Any]]:
        mol = _to_mol(prod_smiles)
        hits: list[dict[str, Any]] = []
        seen_r: set[tuple[str, ...]] = set()
        for row in templates:
            rev = _reverse_smarts(row["smarts"])
            if not rev:
                continue
            rxn = AllChem.ReactionFromSmarts(rev)
            if rxn is None:
                continue
            try:
                outcomes = rxn.RunReactants((mol,))
            except Exception:
                continue
            for tuple_out in outcomes:
                reactants = []
                valid = True
                for r in tuple_out:
                    c = _safe_canon_mol(r)
                    if not c or c == prod_smiles:
                        valid = False
                        break
                    reactants.append(c)
                if not valid or not reactants:
                    continue
                key = tuple(sorted(reactants))
                if key in seen_r:
                    continue
                seen_r.add(key)
                hits.append({
                    "product": prod_smiles,
                    "reactants": list(key),
                    "template_id": row["reaction_id"],
                    "template_name": row["name"],
                    "family": row["family"],
                    "all_common_reagents": all(r in reagents for r in key),
                })
                if len(hits) >= max_templates_per_node:
                    return hits
        return hits

    routes: list[dict[str, Any]] = []
    seen_routes: set[str] = set()
    first_steps = _one_step_reverse(target_canon)
    for step1 in first_steps:
        route_key = f"{step1['template_id']}:{','.join(step1['reactants'])}"
        if route_key not in seen_routes:
            seen_routes.add(route_key)
            routes.append({
                "source": "open_source_synclaw_rdkit",
                "target": target_canon,
                "depth": 1,
                "steps": [step1],
            })
            if len(routes) >= route_limit:
                return routes
        if depth_limit >= 2:
            for r_smi in step1["reactants"]:
                if r_smi in reagents:
                    continue
                for step2 in _one_step_reverse(r_smi)[:3]:
                    r2_key = f"{route_key}->{step2['template_id']}:{','.join(step2['reactants'])}"
                    if r2_key in seen_routes:
                        continue
                    seen_routes.add(r2_key)
                    routes.append({
                        "source": "open_source_synclaw_rdkit",
                        "target": target_canon,
                        "depth": 2,
                        "steps": [step1, step2],
                    })
                    if len(routes) >= route_limit:
                        return routes
    return routes
