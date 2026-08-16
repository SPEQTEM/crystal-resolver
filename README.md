# Crystal Resolver

A small, provenance-preserving resolver for discovering and consolidating crystal structures from open materials databases.

The project is intentionally independent from AgenTEM. It is designed as a reusable scientific utility that can later be integrated into agentic microscopy or other materials-science workflows.

## Design

The initial pipeline is:

```text
OPTIMADE federated search
        ↓
raw candidates
        ↓
provider-level validity filtering
        ↓
COD canonicalization
   - reject retracted/error records
   - follow _cod_optimal
   - follow _cod_duplicateof
   - fetch preferred COD targets when needed
   - collapse aliases while retaining provenance
        ↓
canonical candidate set
        ↓
pymatgen StructureMatcher
        ↓
distinct structural families
        ↓
compact family summaries
```

Two reductions are kept conceptually separate:

- **COD canonicalization** answers: which COD records should be treated as one canonical database record?
- **Structural-family matching** answers: which independent canonical records describe essentially the same physical crystal structure?

This prevents duplicate or superseded COD entries from artificially increasing the apparent support for a structural family.

## Why OPTIMADE

OPTIMADE is used as the common discovery layer. It provides a federated query language across multiple materials databases and keeps provider identity attached to every result.

The resolver uses portable OPTIMADE fields for discovery and then performs provider-specific enrichment only where the metadata is understood. COD is the first rich provider profile because its OPTIMADE extension exposes useful crystallographic provenance and quality metadata.

## COD handling

COD records are normalized before structural clustering.

The resolver currently understands:

- `_cod_status`
- `_cod_optimal`
- `_cod_duplicateof`
- selected publication, experimental-condition, and refinement metadata

Records marked as retracted or erroneous are excluded from normal use. Explicit COD preference/duplicate relationships are resolved recursively, and the preferred target can be fetched even when it was not part of the original OPTIMADE search result.

Collapsed records are retained as provenance but do not count as independent structural reports.

## Structural clustering

After database-level canonicalization, surviving structures are clustered with `pymatgen.analysis.structure_matcher.StructureMatcher`.

The matcher is configured explicitly rather than relying blindly on materials-informatics defaults. In particular, volume rescaling is disabled (`scale=False`) so physically meaningful lattice changes are not automatically erased. Matching tolerances should be calibrated against representative experimental crystallographic searches before they are treated as stable scientific defaults.

## Installation

```bash
python -m pip install -e .
```

Development dependencies:

```bash
python -m pip install -e '.[dev]'
```

## CLI

```bash
crystal-resolver "Na4Fe3(PO4)2(P2O7)"
```

The CLI emits a compact JSON representation of the resolved structural families.

## Status

Early prototype. The architecture and COD canonicalization logic are implemented; matching tolerances, provider enrichment coverage, ranking, native CIF preservation, and live-database integration still need validation on representative materials.
