"""Native COD recovery for a failed OPTIMADE provider in the catalogue worker."""
from __future__ import annotations

import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

import httpx

from .models import CandidateRecord
from .search import COD_BASE_URL

ROOT = "https://www.crystallography.net/cod/"
HTTP = ROOT.replace("https:", "http:")


def _read(client, url, params=None, limit=1024**2):
    with client.stream("GET", url, params=params) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError("COD response exceeds size limit")
        return bytes(data)


def _rows(client, params):
    import json

    failures = []
    for base in (ROOT, HTTP):
        try:
            rows = json.loads(_read(client, base + "result.php", params, 16 * 1024**2))
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("expected a COD JSON list")
            return base, rows, failures
        except (ValueError, httpx.HTTPError) as exc:
            failures.append(f"{base}result.php: {type(exc).__name__}: {exc}")
    raise RuntimeError(" | ".join(failures))


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def _record(client, base, key, row, elements, target):
    from pymatgen.core import Structure

    url = base + key + ".cif"
    raw = _read(client, url)
    text = raw.decode("utf-8-sig")
    if not re.search(r"(?im)^data_\S+", text):
        raise ValueError("missing CIF data block")
    structure = Structure.from_str(text, fmt="cif", primitive=False)
    composition = structure.composition.element_composition
    if set(composition.get_el_amt_dict()) != elements:
        raise ValueError("CIF elements differ from query")
    if target is not None and not composition.fractional_composition.almost_equals(
        target.fractional_composition, rtol=1e-5, atol=1e-6
    ):
        raise ValueError("CIF stoichiometry differs from query")
    attrs = {"chemical_formula_reduced": composition.reduced_formula,
             "elements": sorted(elements), "nelements": len(elements), "nsites": len(structure)}
    for field in ("doi", "title", "authors", "journal", "year", "status", "flags",
                  "method", "radiation", "duplicateof", "optimal"):
        if row.get(field):
            attrs["_cod_" + field] = row[field]
    for field in ("robs", "rref", "wrobs", "wrref", "wavelength"):
        attrs["_cod_" + field] = _number(row.get(field))
    resource = {"format": "cod-native-cif", "id": key, "url": url,
                "sha256": hashlib.sha256(raw).hexdigest(), "row": row, "cif": text}
    return CandidateRecord("cod", base + "result.php", key, attrs, resource)


def recover(mode, value, limit, prior, save, *, transport=None):
    """Checkpoint in download batches so the outer deadline preserves usable CIFs."""
    if mode == "formula":
        from pymatgen.core import Composition
        target = Composition(value).element_composition
        elements = set(target.get_el_amt_dict())
        params = {"formula": target.reduced_composition.hill_formula}
    else:
        target = None
        elements = set(value)
        params = {f"el{i}": symbol for i, symbol in enumerate(sorted(elements), 1)}
        params.update(strictmin=len(elements), strictmax=len(elements))
    params["format"] = "json"
    # result.php answers in ~10 s from the workstation (measured); the old 5 s
    # read timeout killed every native COD recovery. The worker's COD cutoff
    # still bounds the overall time.
    with httpx.Client(timeout=httpx.Timeout(25, connect=5), transport=transport,
                      follow_redirects=False) as client:
        base, rows, failures = _rows(client, params)
        unique = {}
        invalid = 0
        for row in rows:
            key = str(row.get("file") or row.get("codid") or row.get("id") or "")
            if re.fullmatch(r"[0-9]{7}", key):
                unique.setdefault(key, row)
            else:
                invalid += 1
        if rows and not unique:
            raise ValueError("No valid COD IDs in result.php response")
        items = list(unique.items())[:limit]
        records, errors = {}, []
        notes = [f"COD native recovery via {base}result.php after {prior}", *failures]
        if base == HTTP:
            notes.append("COD native data received over unauthenticated HTTP.")
        if invalid:
            notes.append(f"Skipped {invalid} invalid COD identifiers.")

        def checkpoint():
            report = dict(endpoint=base + "result.php", filter=params, limit=limit,
                          retrieved=len(records), listed=len(rows), failed_cifs=len(errors),
                          possibly_truncated=bool(invalid or errors or len(records) < len(unique)),
                          previous_error=prior, error=None)
            save(dict(records=[asdict(records[k]) for k in sorted(records)], targets={},
                      reports={COD_BASE_URL: report}, errors={}, notes=notes + errors[:10]))

        checkpoint()
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(_record, client, base, key, row, elements, target): key
                    for key, row in items}
            for job in as_completed(jobs):
                key = jobs[job]
                try:
                    records[key] = job.result()
                except Exception as exc:
                    errors.append(f"COD {key}: {type(exc).__name__}: {str(exc)[:160]}")
                if len(records) == 1 or (len(records) + len(errors)) % 10 == 0:
                    checkpoint()
        checkpoint()
        if items and not records:
            raise ValueError("No usable native CIFs. " + errors[0])
