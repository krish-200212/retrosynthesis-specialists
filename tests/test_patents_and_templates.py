"""Tests for Layer 1 (PubChem identity + patents + fulltext) and Layer 2 (templates, pinpoint repair, benchmark)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from retro_specialists import benchmark, graphs, literature, patents, reaction_templates


class PatentDiscoveryTests(unittest.TestCase):
    def test_lookup_and_patent_evidence_records_pass_validation(self):
        def fake_pubchem(path, timeout_seconds=8.0):
            if "/property/" in path:
                return {"PropertyTable": {"Properties": [{
                    "CID": 1183,
                    "InChIKey": "MWOOGOJBHIARFG-UHFFFAOYSA-N",
                    "IUPACName": "4-hydroxy-3-methoxybenzaldehyde",
                    "Title": "Vanillin",
                }]}}
            if "/synonyms/" in path:
                return {"InformationList": {"Information": [{"CID": 1183, "Synonym": ["vanillin", "121-33-5"]}]}}
            if "/pug_view/" in path:
                return None
            if "/xrefs/PatentID/" in path:
                return {"InformationList": {"Information": [{"CID": 1183, "PatentID": [
                    "CN-113633016-A", "US-4726943-A", "WO-1996001612-A1",
                ]}]}}
            raise AssertionError("Unexpected PubChem path: " + path)

        with patch.object(patents, "_fetch_pubchem_json", side_effect=fake_pubchem):
            identity = patents.lookup_compound_identity("COc1cc(C=O)ccc1O")
        self.assertEqual(identity["cid"], 1183)
        self.assertEqual(identity["title"], "Vanillin")
        records = patents.patent_evidence_records(identity, limit=3)
        self.assertEqual(len(records), 3)
        # US and WO patents prioritized before CN
        self.assertEqual(records[0]["id"], "patent:US-4726943-A")
        self.assertEqual(records[1]["id"], "patent:WO-1996001612-A1")
        literature.validate_evidence(records)
        citation = literature.assess_citations(
            {"evidence_ids": [records[0]["id"]], "reactions": [{"product": "COc1cc(C=O)ccc1O", "reactants": ["C=CCc1ccc(O)c(OC)c1"]}]},
            records,
        )
        self.assertEqual(citation["status"], "retrieved_context")

    def test_search_route_literature_with_smiles_merges_patents_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_lit = {
                "records": [],
                "chemistry_status": "source_text_only",
                "retrieval": {"status": "network_empty"},
            }
            fake_identity = {
                "cid": 1183,
                "canonical_smiles": "COc1cc(C=O)ccc1O",
                "title": "Vanillin",
                "iupac_name": "4-hydroxy-3-methoxybenzaldehyde",
                "inchikey": "MWOOGOJBHIARFG-UHFFFAOYSA-N",
                "synonyms": ["vanillin"],
                "patent_ids": ["US-4726943-A"],
            }
            with (
                patch("retro_specialists.literature.cached_literature_search", return_value=fake_lit),
                patch("retro_specialists.patents.lookup_compound_identity", return_value=fake_identity),
                patch("retro_specialists.patents.search_epmc_patents", return_value=[]),
            ):
                from retro_specialists.backend_worker import _search
                out = _search({"query": "vanillin synthesis", "smiles": "COc1cc(C=O)ccc1O"}, {"state_dir": tmp})
            self.assertEqual(out["compound_identity"]["cid"], 1183)
            self.assertEqual(len(out["records"]), 1)
            self.assertEqual(out["records"][0]["id"], "patent:US-4726943-A")
            self.assertTrue((Path(tmp) / "evidence").is_dir())

    def test_search_epmc_patents_returns_validated_records(self):
        fake_epmc = {"resultList": {"result": [{
            "id": "CN1847216",
            "source": "PAT",
            "title": "Circular treating process of solid waste from vanillin synthesis",
            "abstractText": "<p>Process for preparing vanillin from guaiacol.</p>",
        }]}}
        with patch.object(patents, "_epmc_fetch_json", return_value=fake_epmc):
            recs = patents.search_epmc_patents("vanillin synthesis", limit=3)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["id"], "patent:CN1847216")
        self.assertEqual(recs[0]["url"], "https://patents.google.com/patent/CN1847216/en")
        self.assertIn("guaiacol", recs[0]["excerpt"])
        literature.validate_evidence(recs)


class ReactionTemplateAndBenchmarkTests(unittest.TestCase):
    def test_298_permissive_templates_and_reagents_loaded_without_ord(self):
        templates = reaction_templates.load_templates()
        self.assertEqual(len(templates), 298)
        self.assertTrue(all(t.get("library") in {"synformer", "paroutes", "nvidia"} for t in templates))
        reagents = reaction_templates.load_common_reagents()
        self.assertIn("O", reagents)
        self.assertGreaterEqual(len(reagents), 30)

    def test_search_forward_reverse_match_and_similarity(self):
        hits = reaction_templates.search_templates("amide coupling", limit=10)
        self.assertTrue(hits)
        self.assertTrue(any(h["reaction_id"] == "nvidia:R000" for h in hits))

        prods = reaction_templates.simulate_forward("nvidia:R000", ["CC(=O)Cl", "NCC"])
        self.assertIn("CCNC(C)=O", prods)

        precs = reaction_templates.simulate_reverse("[N:1].[C:2](=[O:3])[Cl:4]>>[N:1][C:2]=[O:3]", "CCNC(C)=O")
        self.assertEqual(precs, [["CC(=O)Cl", "CCN"]])

        matched = reaction_templates.match_step_templates("CCNC(C)=O", ["CC(=O)Cl", "NCC"])
        self.assertTrue(any(m["template_id"] == "nvidia:R000" for m in matched))

        self.assertAlmostEqual(reaction_templates.tanimoto_similarity("CCO", "CCO"), 1.0)
        self.assertLess(reaction_templates.tanimoto_similarity("CCO", "c1ccccc1"), 0.5)

    def test_pinpoint_smiles_repair_diagnostic(self):
        bad_route = {
            "route_id": "r1",
            "name": "bad",
            "reactions": [{"product": "COc1cc(C=O)ccc1O", "reactants": ["not_a_smiles"]}],
            "rationale": "test",
            "feasibility_risks": ["test"],
            "evidence_ids": [],
            "self_assessment": "proposed",
            "stereo_plan": {"strategy": "not_applicable", "controls": [], "limitations": []},
        }
        res = graphs.validate_response(json.dumps({"routes": [bad_route], "limitations": []}), "COc1cc(C=O)ccc1O")
        self.assertTrue(res["rejections"])
        reason = res["rejections"][0]["reason"]
        self.assertIn("Invalid or unsanitizable SMILES", reason)
        self.assertIn("reaction[0].reactants[0]", reason)
        self.assertIn("not_a_smiles", reason)

    def test_benchmark_score_routes(self):
        routes = [
            {
                "route_id": "r-lit",
                "reactions": [{"product": "CCNC(C)=O", "reactants": ["CC(=O)Cl", "NCC"]}],
                "evidence_ids": ["pmid:123"],
            },
            {
                "route_id": "r-pat",
                "reactions": [{"product": "COc1cc(C=O)ccc1O", "reactants": ["C=CCc1ccc(O)c(OC)c1"]}],
                "evidence_ids": ["patent:US-4726943-A"],
            },
        ]
        summary = benchmark.score_routes(
            routes,
            baseline_routes=[routes[0]],
            stock_smiles={"C=CCc1ccc(O)c(OC)c1", "CC(=O)Cl", "NCC"},
        )
        self.assertEqual(summary["total_routes"], 2)
        self.assertEqual(summary["literature_backed_routes"], 1)
        self.assertEqual(summary["patent_backed_routes"], 1)
        self.assertEqual(summary["unverified_routes"], 0)
        self.assertEqual(summary["literature_or_patent_rate"], 1.0)
        self.assertEqual(summary["unique_routes_added_over_baseline"], 1)
        self.assertEqual(summary["stock_grounded_leaf_rate"], 1.0)
        self.assertGreater(summary["template_supported_step_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
