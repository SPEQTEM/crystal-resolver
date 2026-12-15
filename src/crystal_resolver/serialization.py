from __future__ import annotations

from typing import Any

from .cod import is_cod, parse_cod_metadata
from .models import CanonicalCandidate, ResolutionResult, StructureFamily


def candidate_summary(candidate: CanonicalCandidate) -> dict[str, Any]:
    record = candidate.record
    summary: dict[str, Any] = {
        "key": candidate.key,
        "provider": record.provider,
        "provider_url": record.provider_url,
        "structure_id": record.structure_id,
        "formula": record.formula,
        "optimization_type": record.optimization_type,
        "collapsed_records": [record.key for record in candidate.collapsed_records],
        "canonicalization_reasons": candidate.canonicalization_reasons,
    }
    if is_cod(record):
        metadata = parse_cod_metadata(record.attributes)
        summary["cod"] = {
            "status": metadata.status,
            "title": metadata.title,
            "doi": metadata.doi,
            "authors": metadata.authors,
            "journal": metadata.journal,
            "year": metadata.year,
            "method": metadata.method,
            "radiation": metadata.radiation,
            "wavelength_angstrom": metadata.wavelength_angstrom,
            "cell_temperature_K": metadata.cell_temperature_K,
            "cell_pressure_kPa": metadata.cell_pressure_kPa,
            "diffraction_temperature_K": metadata.diffraction_temperature_K,
            "diffraction_pressure_kPa": metadata.diffraction_pressure_kPa,
            "thermal_history": metadata.thermal_history,
            "pressure_history": metadata.pressure_history,
            "flags": metadata.flags,
            "refinement": {
                "robs": metadata.robs,
                "rall": metadata.rall,
                "rref": metadata.rref,
                "ri": metadata.ri,
                "wrobs": metadata.wrobs,
                "wrall": metadata.wrall,
                "wrref": metadata.wrref,
                "gofobs": metadata.gofobs,
                "gofall": metadata.gofall,
                "gofref": metadata.gofref,
            },
        }
    return summary


def family_summary(family: StructureFamily) -> dict[str, Any]:
    return {
        "representative": candidate_summary(family.representative),
        "member_count": len(family.members),
        "members": [candidate_summary(member) for member in family.members],
    }


def result_summary(result: ResolutionResult) -> dict[str, Any]:
    return {
        "query_formula": result.query_formula,
        "optimade_formula": result.optimade_formula,
        "raw_record_count": len(result.raw_records),
        "canonical_candidate_count": len(result.canonical_candidates),
        "family_count": len(result.families),
        "families": [family_summary(family) for family in result.families],
        "dropped": [
            {"key": record.key, "reason": reason} for record, reason in result.dropped_records
        ],
        "provider_errors": dict(result.provider_errors),
        "provider_notes": list(result.provider_notes),
    }
