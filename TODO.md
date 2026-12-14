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
- Keep crystallographic utilities as **independent composable tools**, not one monolithic analysis suite.

## Immediate validation

- [x] Clone/pull the repository into the local Codex development environment.
- [x] Create/activate a virtual environment and install `.[dev,notebook]` dependencies.
- [x] Run the complete test suite with real `pymatgen` and `optimade` installed. (89 tests pass; plus 11 local-only tests under `scripts/`)
- [ ] Open `notebooks/debug_pipeline.ipynb` and execute the synthetic end-to-end path top to bottom.
- [ ] Open `notebooks/debug_powder.ipynb` and execute the synthetic powder path top to bottom.
- [ ] Fix any API/version mismatches exposed by the live environment.
- [ ] Run the first end-to-end OPTIMADE query against real providers.
- [ ] Replace the synthetic images in the notebooks with representative real calibrated data.
- [ ] Use a formula with many independent refinements and inspect counts at each stage:
  - raw OPTIMADE hits;
  - usable hits after status filtering;
  - canonical COD records after `_cod_optimal` / `_cod_duplicateof` resolution;
  - final `StructureMatcher` families.
- [ ] Test `Na4Fe3(PO4)2(P2O7)` as one representative real-world query.

## Reciprocal-space peak tool

Implemented as the independent utility `crystal_resolver.tools.detect_reciprocal_peaks`.

Design invariants:

- Input is a 2D NumPy array plus `image_kind="TEM"` or `"DP"`.
- `TEM` input is treated as a real-space image and FFT-transformed internally after mean removal and Hann windowing.
- `DP` input is treated directly as a diffraction pattern.
- Peak detection uses deterministic NumPy/SciPy processing: smooth-background removal, local maxima and subpixel centroid refinement.
- Pixel-space coordinates are always retained.
- Optional `pixel_size` calibrates peaks directly to `qx`, `qy`, `q` in Å⁻¹:
  - TEM: real-space image sampling in Å/pixel;
  - DP: reciprocal-space sampling in Å⁻¹/pixel;
  - scalar or `(x, y)` sampling is accepted.
- Friedel validation is **tri-state**:
  - `matched`: opposite reflection detected;
  - `occluded`: opposite reflection falls outside the observable region / behind the beam stop;
  - `unpaired`: opposite location is observable but no reflection is detected.
- Keep `matched` and `occluded`; reject only `unpaired`.
- In DP mode, estimate the diffraction center from Friedel-pair midpoints when possible; use a visible direct beam or detector center only as fallbacks.
- Accept an explicit `beam_stop_mask`; if none is supplied, use only conservative automatic beam-stop inference.

Validation / refinement:

- [x] Run the synthetic reciprocal-peak tests in the local environment. (7 tests pass)
- [ ] Validate TEM FFT peak detection and reciprocal calibration on real HRTEM images with known lattice fringes.
- [ ] Validate DP peak detection and reciprocal calibration on real SAED/NBED patterns with both visible and saturated direct beams.
- [ ] Validate diffraction-center recovery when the direct beam is shifted from detector center.
- [x] Add `tools/masks`: `polygon_mask` (scanline rasterizer with `margin_px` dilation; ~40 ms for a 166-vertex polygon on 2048×2048 incl. 15 px margin), `mask_to_polygon` (marching-squares outer contour + Douglas–Peucker `tolerance_px`; concave outlines preserved, unlike a convex hull), and `estimate_beam_stop_mask` (threshold-based stop-shadow estimate: dark `< dark_threshold` (default 0.5×median), size-filtered connected component at/near `center_xy`, hole fill, optional dilation). Validated on `series1_thick/image_1444_455.0.tiff`: estimated beam-stop contour reaches IoU 0.90 (pad 15) / 0.85 (pad 10) against the hardcoded 13-vertex mask (+15 px margin); figure in `results/niobium_temperature_series1_thick/beam_stopper_mask/`. One-time cost ~0.5 s per 2048×2048 frame; reuse the stored mask across a series.
- [x] REMINDER (2026-11-25): verify `py_files/fit_phase_transition.py` + `tests/test_fit_phase_transition.py` are COMMITTED AND PUSHED on `building_capability_manifest` (`git ls-files` both; `git log origin/building_capability_manifest -- py_files/fit_phase_transition.py`). Verified 2026-11-26: both tracked and pushed at `f8a1dc4` on `origin/building_capability_manifest` (also `py_files/plot_phase_transition_summary.py`). The erf phase-transition fit was previously LOST because it lived only in /tmp — never keep pipeline code in /tmp again; everything goes in `py_files/` (force-add while gitignored) the moment it works.
- [ ] Validate explicit beam-stop masks on real geometries.
- [ ] Stress-test automatic beam-stop inference; prefer false negatives over falsely masking observable reciprocal space.
- [ ] Check the effect of strong diffuse scattering, Kikuchi features, detector hot pixels and saturated spots.
- [ ] Tune `background_sigma`, `peak_sigma`, local-SNR threshold and Friedel tolerance from real data rather than synthetic examples.
- [ ] Consider replacing centroid refinement with a small 2D Gaussian/paraboloid fit only if real calibration accuracy requires it.

## Zone-axis / phase indexing tool

Implemented as the independent utility `crystal_resolver.tools.index_zone_axes`.

Design invariants:

- Input is a calibrated `PeakDetectionResult` plus one or more candidate `StructureFamily` objects or raw `pymatgen.Structure` objects.
- Use only reciprocal-space geometry for the first implementation; do not interpret diffraction/FFT intensity as structure-factor evidence.
- Collapse detected Friedel pairs into independent reciprocal-vector groups before indexing so `+g/-g` do not count as two independent constraints.
- Use two non-collinear observed reciprocal vectors only to **generate hypotheses**.
- For each candidate phase, enumerate bounded `(hkl)` reflections using `pymatgen` crystallographic reciprocal-lattice geometry.
- Candidate `(hkl1, hkl2)` pairs are screened by reciprocal-vector magnitudes and included angle.
- Derive `[uvw]` from the common-zone constraint and use the seed pair to map the entire zero-order reciprocal lattice into detector coordinates.
- Validate every hypothesis against **all** observed reciprocal-vector groups, not only the two seed peaks.
- Retain a ranked hypothesis list rather than forcing a single answer.
- Select a small non-exclusive mixture of hypotheses by incremental peak coverage.
- Multiple selected solutions may represent:
  - different phases;
  - different orientations of the same phase;
  - both simultaneously.
- A hypothesis score is a geometric consensus score, not a probability.
- Keep unassigned peaks explicit; they may indicate another phase/orientation, artefacts, or insufficient candidate structures.

Validation / refinement:

- [x] Run the new synthetic zone-axis tests locally. (7 tests pass)
- [ ] Verify the single cubic `[001]` test.
- [ ] Verify simultaneous indexing of two phases in one peak set.
- [ ] Verify simultaneous indexing of two orientations of the same phase.
- [ ] Add tests for a minority orientation contributing only a few independent reflections.
- [ ] Test non-cubic structures (orthorhombic, hexagonal, monoclinic) where simple cubic symmetry cannot hide indexing errors.
- [ ] Test equivalent/symmetry-related zone axes and decide how much symmetry canonicalization the public result should perform.
- [ ] Validate assignment robustness when some valid reflections are missing because of thickness/dynamical effects, beam stop or detection threshold.
- [ ] Validate rejection/ambiguity behavior when two candidate phases have nearly identical reciprocal metrics.
- [ ] Test mixtures with accidental peak overlap between phases.
- [ ] Tune `q_abs_tolerance`, `q_rel_tolerance`, `angle_tolerance_deg`, `min_support_groups`, and `min_new_support_groups` from real data.
- [ ] Benchmark runtime as candidate-family count, detected-peak count and `max_miller_index` increase.
- [ ] If pair enumeration becomes expensive, add q-binning/indexing before considering a fundamentally different algorithm.
- [ ] Consider optional systematic-absence / electron-scattering plausibility filtering only after the geometry-only indexer is validated.

## Powder diffraction tools

Implemented as the independent utilities `crystal_resolver.tools.detect_powder_rings` and `crystal_resolver.tools.index_powder_pattern`.

Design invariants:

- Powder diffraction is conceptually separate from discrete-spot diffraction; do not route powder data through `detect_reciprocal_peaks`.
- Accept both `TEM` and `DP` images with the same calibration convention as the spot detector.
- In TEM mode the FFT origin is exact; in DP mode estimate the center from circular/radial symmetry.
- Optimize the DP center by maximizing radial-profile sharpness, using a bounded/downsampled search so cost remains predictable on large detector frames.
- Treat beam-stop/detector masks as missing angular sectors. Masked pixels do not contribute to radial integration and do not invalidate a ring.
- Detect rings from the 1-D radial profile with SciPy peak finding after smooth-background removal.
- Require a minimum angular coverage so a few isolated spots at one radius are not automatically classified as a powder ring.
- Preserve ring position, `q`, `d`, width, prominence, and angular coverage.
- Powder indexing accepts one or more `StructureFamily` or `pymatgen.Structure` candidates.
- Match primarily by ring position. Use pymatgen powder diffraction only to generate allowed `d`/`hkl` families; ignore X-ray intensities.
- Allow several selected phase hypotheses when they explain complementary observed rings.
- Keep unmatched rings explicit rather than forcing a phase assignment.

Validation / refinement:

- [x] Run `tests/test_powder.py` locally with the real dependency stack. (23 tests pass)
- [ ] Execute `notebooks/debug_powder.ipynb` on the synthetic path.
- [ ] Validate center recovery on real powder DPs with visible beam, saturated beam, and beam stop.
- [ ] Benchmark center-search runtime on 1k/2k/4k detector frames.
- [ ] Validate ring detection on fine powders with genuinely continuous rings.
- [ ] Validate fragmented/textured rings and decide the useful range for `min_angular_coverage`.
- [ ] Test mixtures of powder rings plus a few discrete single-crystal spots.
- [ ] Validate anisotropic `(x, y)` reciprocal calibration; add explicit ellipse/distortion correction only if real data requires it.
- [ ] Test two-phase and three-phase mixtures with overlapping ring positions.
- [ ] Check whether pymatgen's XRD-based allowed-reflection filtering ever removes electron-diffraction rings that should remain plausible; if so, make the absence filter configurable.
- [ ] Tune ring-position tolerances from real calibrated microscope data.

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
- [x] Keep the core resolver independent from AgenTEM-specific classes.
- [x] Keep `detect_reciprocal_peaks`, `index_zone_axes`, `detect_powder_rings`, and `index_powder_pattern` independently usable rather than hiding them behind the resolver API.
- [x] Add an end-to-end debug notebook covering database search, peak finding/calibration, and indexing. (`debug_pipeline.ipynb` exists)
- [x] Add a separate powder debug notebook rather than overloading the single-crystal workflow. (`debug_powder.ipynb` exists)
- [ ] Improve CLI diagnostics for provider failures and candidate-reduction stages.
- [ ] Add small focused examples only if they add value beyond the debug notebooks.
- [ ] Add CI once the live dependency/API behavior is stable.
- [x] Move `temperature_series.py` out of the package to `scripts/` (local-only); re-home the generic `fit_local_peak` in `tools/profile_fitting.py`.
- [x] Promote to the public `tools` API: `predict_reflections`/`PredictedReflection`, `radial_profile`/`RadialProfile`, and standalone `refine_center`/`CenterRefinementResult` (ring-agreement subpixel refinement won the synthetic benchmark over the Nelder-Mead sharpness polish; the latter stays private).
- [x] Add `tools/profile_fitting`: `fit_local_peak`, `fit_multi_voigt` (+`find_peak_seeds`, `aicc_without_peak`, `voigt_fwhm`).
- [x] Add element-based OPTIMADE search: `elements_filter`, `OptimadeSearch.search_elements`, `CrystalStructureResolver.resolve_elements`.
- [x] Export `powder_mixture` (`fit_powder_mixture`, `xrd_mass_profile`, `PowderMixtureFit`) in `tools/__init__.py`.
- [x] Decided: do NOT promote series-level window integration into the package. The pipeline's `integrate_window` operated on a normalized ROI heatmap across a temperature series — a compound, series-level operation. Package stays single-image/single-profile; agents are told (README) to loop frames themselves: `load_2d_image` → `refine_center`/`radial_profile` → per-frame normalize → windowed integration around centers fitted with `fit_local_peak`/`fit_multi_voigt`.
- [x] Export `load_2d_image` / `LoadedImage` from the top-level package API (`from crystal_resolver import load_2d_image`); image readers stay lazy in the `notebook` extra.
- [x] Ship a `py.typed` marker (PEP 561); verified present in the built wheel (`hatchling build -t wheel` → `crystal_resolver/py.typed`).
- [x] Add `uv.lock` (198 packages resolved, pinned with hashes) for reproducible agent installs; regenerate with `uv lock` after changing `pyproject.toml` ranges.

## Later integration

- [ ] Define the compact semantic projection suitable for an LLM/Objective agent.
- [ ] Add JSON projections (`to_dict()` / `to_json()`) on the tool result dataclasses (`PeakDetectionResult`, `PowderRingDetectionResult`, `ZoneAxisIndexingResult`, `PowderIndexingResult`), omitting raw arrays such as `beam_stop_mask`.
- [ ] Build the agent-facing capability manifest following `docs/agentem-capability-registry-compatibility.md`: internal contract-style manifest plus a minimal flat native-tool JSON Schema (no MCP transport; the doc defers it), built on top of the semantic projection. Register the analysis tools (`resolve_formula`/`resolve_elements`, `detect_reciprocal_peaks`, `index_zone_axes`, `detect_powder_rings`, `index_powder_pattern`) and the promoted helpers (`radial_profile`, `refine_center`, `predict_reflections`, `fit_local_peak`, `fit_multi_voigt`).
- [ ] Characterize per-capability side effects per the doc's policy (OPTIMADE search has network/cache effects; image tools are pure) instead of claiming every tool is side-effect-free.
- [ ] Decide explicitly whether a thin high-level `analyze_pattern()` orchestrator (load → detect → index → resolve) is wanted, given the no-monolithic-suite invariant; if yes, keep it a pure composition of the independent tools.
- [ ] Integrate with AgenTEM only after the standalone resolver and crystallography tools are validated.
- [ ] In AgenTEM, treat retrieved structures as **external scientific context**, not experimental evidence.
- [ ] Keep unrestricted literature/web search out of this resolver unless a separate, explicit future requirement justifies it.
