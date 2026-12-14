"""PubChem PUG REST compound identity resolution and patent evidence records."""
from __future__ import annotations

import asyncio
from html import unescape
import http.client
import json
import re
import time
from urllib.parse import quote, urlencode, urlsplit

from .graphs import canonical_smiles
from .literature import _HOST as _EPMC_HOST, _PATH as _EPMC_PATH, _fetch_json as _epmc_fetch_json, _make_record, _timestamp, validate_evidence

_PUBCHEM_HOST = "pubchem.ncbi.nlm.nih.gov"
_PUBCHEM_PREFIX = "/rest/pug/compound/"
_PUBCHEM_VIEW_PREFIX = "/rest/pug_view/data/compound/"
_PATENT_RE = re.compile(r"\b(?:US|WO|EP|CN|JP|KR|DE|GB|FR)[-\s]?[0-9]{4,}[A-Z0-9-]{0,6}\b")
_MAX_BODY = 1_048_576


def _fetch_pubchem_json(path: str, timeout_seconds: float = 8.0) -> dict | None:
    """Fetch a pinned PubChem PUG REST / PUG-View JSON path over HTTPS without redirects."""
    parsed = urlsplit("https://" + _PUBCHEM_HOST + path)
    allowed = parsed.path.startswith(_PUBCHEM_PREFIX) or parsed.path.startswith(_PUBCHEM_VIEW_PREFIX)
    if parsed.scheme != "https" or parsed.netloc != _PUBCHEM_HOST or not allowed:
        raise ValueError("Unapproved PubChem endpoint")
    deadline = time.monotonic() + timeout_seconds
    connection = http.client.HTTPSConnection(_PUBCHEM_HOST, timeout=timeout_seconds)
    try:
        full_path = parsed.path + ("?" + parsed.query if parsed.query else "")
        connection.request(
            "GET",
            full_path,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "User-Agent": "retro-specialists/0.7 research",
            },
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("PubChem request deadline reached")
        if connection.sock is not None:
            connection.sock.settimeout(remaining)
        response = connection.getresponse()
        if response.status == 404:
            return None
        if response.status != 200:
            raise ValueError(f"PubChem service returned HTTP {response.status}")
        if response.getheader("Content-Encoding", "identity") != "identity":
            raise ValueError("Compressed PubChem responses are not accepted")
        declared = response.getheader("Content-Length")
        if declared is not None and int(declared) > _MAX_BODY:
            raise ValueError("PubChem response exceeds byte limit")
        chunks, size = [], 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PubChem request deadline reached")
            chunk = response.read1(min(8192, _MAX_BODY + 1 - size))
            if not chunk:
                break
            size += len(chunk)
            if size > _MAX_BODY:
                raise ValueError("PubChem response exceeds byte limit")
            chunks.append(chunk)
        return json.loads(b"".join(chunks).decode("utf-8"))
    finally:
        connection.close()


def _extract_pug_view_patents(node, out: list[str], limit: int = 20) -> None:
    if len(out) >= limit:
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if len(out) >= limit:
                return
            if k == "String" and isinstance(v, str):
                for m in _PATENT_RE.findall(v):
                    cleaned = m.replace(" ", "-")
                    if cleaned not in out:
                        out.append(cleaned)
                        if len(out) >= limit:
                            return
            else:
                _extract_pug_view_patents(v, out, limit)
    elif isinstance(node, list):
        for item in node:
            if len(out) >= limit:
                return
            _extract_pug_view_patents(item, out, limit)


def lookup_compound_identity(smiles: str, timeout_seconds: float = 15.0) -> dict:
    """Resolve canonical SMILES to PubChem CID, names, InChIKey, synonyms, and linked PatentIDs."""
    canon = canonical_smiles(smiles)
    deadline = time.monotonic() + timeout_seconds
    prop_path = f"{_PUBCHEM_PREFIX}smiles/{quote(canon, safe='')}/property/IUPACName,InChIKey,Title/JSON"
    prop_data = _fetch_pubchem_json(prop_path, min(timeout_seconds, 10.0))
    props = (prop_data or {}).get("PropertyTable", {}).get("Properties", [])
    if not isinstance(props, list) or not props or not isinstance(props[0], dict):
        return {}
    row = props[0]
    cid = row.get("CID")
    if type(cid) is not int or cid <= 0:
        return {}

    patent_ids: list[str] = []
    remaining = deadline - time.monotonic()
    if remaining > 0.3:
        try:
            view_data = _fetch_pubchem_json(f"{_PUBCHEM_VIEW_PREFIX}{cid}/JSON?heading=Patents", min(remaining, 8.0))
            if view_data:
                _extract_pug_view_patents(view_data, patent_ids, limit=20)
        except (OSError, TimeoutError, ValueError):
            pass
    if not patent_ids:
        remaining = deadline - time.monotonic()
        if remaining > 0.3:
            try:
                pat_data = _fetch_pubchem_json(f"{_PUBCHEM_PREFIX}cid/{cid}/xrefs/PatentID/JSON", min(remaining, 8.0))
                info = (pat_data or {}).get("InformationList", {}).get("Information", [])
                if isinstance(info, list) and info and isinstance(info[0], dict):
                    raw_pats = info[0].get("PatentID") or []
                    patent_ids = [str(p).strip() for p in raw_pats if isinstance(p, str) and p.strip()][:20]
            except (OSError, TimeoutError, ValueError):
                pass

    synonyms: list[str] = []
    remaining = deadline - time.monotonic()
    if remaining > 0.3:
        try:
            syn_data = _fetch_pubchem_json(f"{_PUBCHEM_PREFIX}cid/{cid}/synonyms/JSON", min(remaining, 8.0))
            info = (syn_data or {}).get("InformationList", {}).get("Information", [])
            if isinstance(info, list) and info and isinstance(info[0], dict):
                raw_syns = info[0].get("Synonym") or []
                synonyms = [str(s).strip() for s in raw_syns if isinstance(s, str) and s.strip()][:10]
        except (OSError, TimeoutError, ValueError):
            pass

    return {
        "cid": cid,
        "canonical_smiles": canon,
        "title": str(row.get("Title") or "").strip(),
        "iupac_name": str(row.get("IUPACName") or "").strip(),
        "inchikey": str(row.get("InChIKey") or "").strip(),
        "synonyms": synonyms,
        "patent_ids": patent_ids,
    }


def _patent_priority(patent_id: str) -> tuple[int, str]:
    upper = patent_id.upper()
    if upper.startswith("US"):
        return (0, upper)
    if upper.startswith("WO"):
        return (1, upper)
    if upper.startswith("EP"):
        return (2, upper)
    return (3, upper)


def patent_evidence_records(identity: dict, limit: int = 5) -> list[dict]:
    """Convert PubChem-linked patent IDs into validated hashed retrieved_context records."""
    if not isinstance(identity, dict) or not identity.get("patent_ids"):
        return []
    cid = identity.get("cid", "")
    title_label = identity.get("title") or identity.get("iupac_name") or identity.get("canonical_smiles") or "target compound"
    inchikey = identity.get("inchikey") or "unknown"
    ordered = sorted(identity["patent_ids"], key=_patent_priority)
    records, seen = [], set()
    for raw_id in ordered:
        if len(records) >= limit:
            break
        normalized = re.sub(r"[^A-Za-z0-9_-]", "", raw_id.strip())
        compact = re.sub(r"[^A-Za-z0-9]", "", raw_id.strip())
        if not compact or not normalized:
            continue
        rid = f"patent:{normalized}"
        if rid in seen:
            continue
        seen.add(rid)
        records.append(
            _make_record(
                id=rid,
                title=f"Patent {raw_id}: {title_label} synthesis/preparation reference"[:2000],
                url=f"https://patents.google.com/patent/{quote(compact, safe='')}/en",
                doi=None,
                excerpt=(
                    f"PubChem-linked patent record for CID {cid} ({title_label}, InChIKey {inchikey}); "
                    "inspect patent examples/claims for experimental synthesis steps."
                )[:12000],
                retrieved_at=_timestamp(),
                source_kind="publication_metadata",
                retrieval_scope="retrieved_context",
                matching_reactions=[],
                reviewer="",
                locator="",
            )
        )
    return list(validate_evidence(records))


async def search_patents_for_smiles(
    smiles: str,
    limit: int = 5,
    timeout_seconds: float = 15.0,
) -> tuple[dict, list[dict]]:
    """Resolve SMILES identity on PubChem and return (identity, patent_evidence_records)."""
    identity = await asyncio.to_thread(lookup_compound_identity, smiles, timeout_seconds)
    if not identity:
        return {}, []
    records = patent_evidence_records(identity, limit=limit)
    return identity, records


def search_epmc_patents(query: str, limit: int = 5, timeout_seconds: float = 10.0) -> list[dict]:
    """Search Europe PMC patent records (SRC:PAT) and return validated retrieved_context records."""
    if not isinstance(query, str) or not query.strip():
        return []
    url = f"https://{_EPMC_HOST}{_EPMC_PATH}?" + urlencode({
        "query": f"SRC:PAT AND ({query.strip()})",
        "format": "json",
        "resultType": "core",
        "pageSize": limit,
    })
    payload = _epmc_fetch_json(url, timeout_seconds)
    hits = (payload.get("resultList") or {}).get("result") if isinstance(payload, dict) else None
    if not isinstance(hits, list):
        return []
    records, seen = [], set()
    for hit in hits[:limit]:
        if not isinstance(hit, dict):
            continue
        raw_id = str(hit.get("id") or hit.get("pmid") or "").strip()
        normalized = re.sub(r"[^A-Za-z0-9_-]", "", raw_id)
        compact = re.sub(r"[^A-Za-z0-9]", "", raw_id)
        title = str(hit.get("title") or "").strip()
        if not normalized or not compact or not title:
            continue
        rid = f"patent:{normalized}"
        if rid in seen:
            continue
        seen.add(rid)
        abstract = str(hit.get("abstractText") or "").strip()
        if abstract:
            excerpt = " ".join(unescape(re.sub(r"<[^>]*>", " ", abstract)).split())[:12000]
        else:
            author = str(hit.get("authorString") or "").strip()
            excerpt = f"Patent {raw_id}: {title}" + (f" ({author})" if author else "")
        records.append(
            _make_record(
                id=rid,
                title=title[:2000],
                url=f"https://patents.google.com/patent/{quote(compact, safe='')}/en",
                doi=None,
                excerpt=excerpt[:12000],
                retrieved_at=_timestamp(),
                source_kind="publication_metadata",
                retrieval_scope="retrieved_context",
                matching_reactions=[],
                reviewer="",
                locator="",
            )
        )
    return list(validate_evidence(records))
