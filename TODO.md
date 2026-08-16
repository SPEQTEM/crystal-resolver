# Crystal Resolver — TODO

This file is the shared continuity point between development discussions and local Codex/IDE work. Keep it updated as decisions are made and tasks are completed.

## Current design invariants

- Use **OPTIMADE** as the federated discovery/search layer.
- Treat **COD** results as high-value because of their richer crystallographic metadata.
- Apply **COD canonicalization before structural-family matching**.
- For COD records, follow `_cod_optimal` before `_cod_duplicateof`.
- Exclude retracted records and normally exclude records with COD `errors`; retain `warnings` with provenance.
- If COD points to a preferred record not returned by the original search, fetch that target explicitly.
- Collapsed COD aliases/superseded records remain in provenance but do **not** count as independent reports.
- Use `pymatgen.StructureMatcher` only after database-level canonicalization to group independent records into structural families.
- Do not use `StructureMatcher` defaults blindly; in particular keep `scale=False` unless validation shows otherwise.
- Preserve the original/native CIF when available. Any regenerated CIF must be marked as a derived artifact.
- Missing metadata stays missing; never infer ambient temperature/pressure or experimental origin from absence.

## Immediate validation

- [ ] Clone the repository into the local Codex development environment.
- [ ] Create/activate a virtual environment and install `.[dev]` dependencies.
- [ ] Run the complete test suite with real `pymatgen` and `optimade` installed.
- [ ] Fix any API/version mismatches exposed by the live environment.
- [ ] Run the first end-to-end OPTIMADE query against real providers.
- [ ] Use a formula with many independent refinements and inspect counts at each stage:
  - raw OPTIMADE hits;
  - usable hits after status filtering;
  - canonical COD records after `_cod_optimal` / `_cod_duplicateof` resolution;
  - final `StructureMatcher` families.
- [ ] Test `Na4Fe3(PO4)2(P2O7)` as one representative real-world query.

## OPTIMADE discovery

- [ ] Verify the exact formula-normalization/query strategy against live OPTIMADE providers.
- [ ] Confirm provider discovery and allow-list behavior in `optimade-python-tools`.
- [ ] Verify pagination and maximum-result handling on large result sets.
- [ ] Preserve provider identity and original OPTIMADE IDs throughout the pipeline.
- [ ] Inspect `/info/structures` when useful to discover provider-specific fields rather than assuming support.
- [ ] Define graceful handling for unavailable/slow/malformed providers so one provider cannot break the federated search.

## COD canonicalization and quality

- [ ] Validate the live COD OPTIMADE names/types for all parsed `_cod_*` fields.
- [ ] Test real `_cod_optimal` chains, `_cod_duplicateof` chains, cycles, and missing targets.
- [ ] Confirm the precedence rule: `_cod_optimal` → `_cod_duplicateof`.
- [ ] Verify filtering behavior for `retracted`, `errors`, and `warnings` on real records.
- [ ] Ensure several raw COD records resolving to one preferred target collapse to one canonical candidate.
- [ ] Ensure collapsed records remain available in provenance/audit output.
- [ ] Do not use refinement R factors as a universal hard filter.
- [ ] Later, investigate whether comparable refinement metrics can provide a within-method quality ranking.

## Structural-family matching

- [ ] Build a small validation set of searches with known same-phase repeated refinements and known polymorphs.
- [ ] Calibrate `StructureMatcher` tolerances against crystallographic intuition rather than generic materials-informatics defaults.
- [ ] Validate `primitive_cell=True` and `scale=False` on the test set.
- [ ] Check sensitivity to lattice-parameter variation, alternative settings, conventional/primitive cells, disorder, and partial occupancies.
- [ ] Ensure pressure/temperature-induced genuinely different structures are not accidentally merged.
- [ ] Record matcher configuration in every resolution result for reproducibility.

## Metadata normalization

- [ ] Finalize the normalized `CrystalStructureReference`/candidate schema.
- [ ] Preserve, when available:
  - experimental / hybrid / computed origin;
  - structure-determination or computation method;
  - publication title, DOI, authors, journal, year;
  - cell-measurement temperature and pressure;
  - diffraction temperature and pressure;
  - radiation/probe and wavelength;
  - thermal/pressure history;
  - COD validation status/flags;
  - refinement-quality metadata without overinterpreting it.
- [ ] Add an explicit metadata-completeness summary rather than filling absent fields.

## Native structure artifacts

- [ ] Retrieve the native/source CIF when the provider exposes one.
- [ ] Store source URL/provider ID/retrieval timestamp and content hash with the artifact.
- [ ] Distinguish `source_cif` from a `derived_structure_file` regenerated from normalized OPTIMADE coordinates.
- [ ] Validate CIF parsing before accepting it into the resolved result.

## Family summaries and ranking

- [ ] Define the compact `StructureFamily` summary shown to downstream callers.
- [ ] Report family size as the number of independent canonical records, not raw database hits.
- [ ] Choose one representative per family deterministically.
- [ ] Prefer COD/experimental/high-quality/richly contextualized representatives only after family formation; do not let representative ranking alter family membership.
- [ ] Summarize useful spread across family members, e.g. lattice parameters and available temperature/pressure ranges.
- [ ] Expose alternate publications/records without flooding the main result.

## Interface and packaging

- [ ] Stabilize a small Python API around `resolve_crystal_structure(...)` / `resolve_formula(...)`.
- [ ] Keep the core resolver independent from AgenTEM-specific classes.
- [ ] Improve CLI diagnostics for provider failures and candidate-reduction stages.
- [ ] Add examples for library and CLI use.
- [ ] Add CI once the live dependency/API behavior is stable.

## Later integration

- [ ] Define the compact semantic projection suitable for an LLM/Objective agent.
- [ ] Integrate with AgenTEM only after the standalone resolver is validated.
- [ ] In AgenTEM, treat retrieved structures as **external scientific context**, not experimental evidence.
- [ ] Keep unrestricted literature/web search out of this resolver unless a separate, explicit future requirement justifies it.
