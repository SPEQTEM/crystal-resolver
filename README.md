# Crystal Resolver

A small collection of deterministic, composable crystallography tools for materials-science workflows.

The project started as a provenance-preserving crystal-structure resolver and now contains deliberately separate capabilities:

1. **Structure resolution** — discover candidate structures through OPTIMADE, canonicalize COD records, and group independent reports into structural families.
2. **Reciprocal-space peak detection** — find and calibrate discrete peaks from a TEM image FFT or diffraction pattern, with Friedel-pair filtering and beam-stop-aware handling.
3. **Phase / zone-axis indexing** — compare calibrated reciprocal vectors against one or more candidate structural families and return one or more geometric phase/orientation hypotheses.
4. **Powder-ring detection** — center and radially integrate fine-powder diffraction/FFT images where individual reciprocal-space spots are not resolved.
5. **Powder phase indexing** — match calibrated ring positions against one or more candidate structural families, including multi-phase mixtures.
6. **1-D profile fitting** — Gaussian/Voigt line fits with polynomial background on extracted radial profiles (`crystal_resolver.tools.profile_fitting`).

Shared helpers support these workflows: `refine_center` (subpixel diffraction-center refinement), `radial_profile` (radial integration of one image), `predict_reflections` (allowed reflections of a structure), `polygon_mask` / `mask_to_polygon` (rasterize a known stop geometry to a boolean mask, or estimate polygon vertices of a mask's outer contour via marching squares + Douglas–Peucker, preserving concave outlines), `estimate_beam_stop_mask` (threshold-based beam-stop shadow estimate from one frame), and element-based structure search (`elements_filter`, `OptimadeSearch.search_elements`, `CrystalStructureResolver.resolve_elements`).

The tools can be used independently. They are not intended to become a monolithic diffraction-analysis suite.

## Structure resolution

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
```

COD canonicalization and structural-family matching are intentionally separate. Database aliases or superseded entries are collapsed before `StructureMatcher`, so repeated database records do not masquerade as independent experimental confirmation.

```python
from crystal_resolver import CrystalStructureResolver

resolver = CrystalStructureResolver()
result = resolver.resolve_formula("Na4Fe3(PO4)2(P2O7)")

print(len(result.raw_records))
print(len(result.canonical_candidates))
print(len(result.families))
```

Element-based search (structures containing exactly the given elements, without assuming a formula):

```python
from crystal_resolver import CrystalStructureResolver, elements_filter

result = CrystalStructureResolver().resolve_elements(("Nb", "O"))
print(elements_filter(["Nb", "O"]))  # elements HAS ALL "Nb", "O" AND nelements = 2
```

## Reciprocal-space peak detection

```python
from crystal_resolver.tools import detect_reciprocal_peaks

peaks = detect_reciprocal_peaks(
    image,
    "DP",
    pixel_size=0.005,  # Å^-1 / pixel for DP
)
```

For `image_kind="TEM"`, the input is a real-space TEM image and `pixel_size` is its sampling in Å/pixel. A Hann-windowed FFT is calculated internally and calibrated automatically.

For `image_kind="DP"`, the input is the diffraction pattern directly and `pixel_size` is reciprocal sampling in Å⁻¹/pixel.

The detector retains pixel coordinates and, when calibrated, returns `qx`, `qy`, and `q` in Å⁻¹. Friedel validation is tri-state: `matched`, `occluded`, or `unpaired`. A peak whose opposite reflection falls behind an explicit or conservatively inferred beam stop is retained rather than rejected.

## Phase and zone-axis indexing

```python
from crystal_resolver.tools import index_zone_axes

indexing = index_zone_axes(
    peaks,
    result.families,
)

for solution in indexing.solutions:
    print(solution.phase_label, solution.zone_axis, solution.support_groups)
```

Non-collinear measured reciprocal-vector pairs are screened against candidate reflections in batches and vote for distinct `(hkl1, hkl2, [uvw])` orientations. Only a bounded shortlist receives full-pattern matching: by default, at most 256 orientations per phase are evaluated, with at most 100 hypotheses returned. These limits are controlled separately by `max_orientation_candidates_per_phase` and `max_hypotheses_per_phase`.

Friedel partners are aligned before averaging, and matching compares both vector signs with a one-to-one assignment that prioritizes coverage. Orientation fits preserve calibrated reciprocal lengths and angles; only rotation is refined against all assigned groups. The selector can retain several solutions, including different phases, different orientations of the same phase, or both. The shortlist is heuristic, so weak components in crowded patterns may require more seed groups or a larger orientation cap.

The first implementation is deliberately geometric. Diffraction/FFT intensities are not treated as kinematic or dynamical structure-factor evidence.

## Powder-ring detection

Fine powders may produce continuous rings rather than identifiable reciprocal-space spots. These are handled by a separate detector:

```python
from crystal_resolver.tools import detect_powder_rings

rings = detect_powder_rings(
    image,
    "DP",
    pixel_size=0.005,  # Å^-1 / pixel
    mask=beam_stop_mask,
)

for ring in rings.rings:
    print(ring.q, ring.d_angstrom, ring.angular_coverage)
```

If you need the center or the raw radial profile without full ring detection, use the standalone helpers:

```python
from crystal_resolver.tools import radial_profile, refine_center

center = refine_center(image, image_kind="DP", pixel_size=0.005, mask=beam_stop_mask)
profile = radial_profile(
    image, center.center_xy, image_kind="DP", pixel_size=0.005, mask=beam_stop_mask
)
# profile.coordinate_px / profile.coordinate_q (Å⁻¹ when calibrated), profile.profile, profile.counts
```

`refine_center` runs the bounded coarse search plus the native-pixel ring-agreement subpixel refinement (audit in `center.refinement`); `radial_profile` never searches for the center. `predict_reflections(structure, q_max)` lists the allowed powder reflections `(q, hkls, intensity)` of a pymatgen structure.

The powder detector does not call the spot detector. In DP mode it first searches a downsampled image for a sharp radial profile, then refines the center at native pixel resolution using up to three strong, separated rings. Ring selection excludes `min_radius_px`, requires angular support, and stays fixed during refinement. Each ring contributes sharpness relative to its value at the initial estimate, so one bright ring does not dominate. Independent ring centers must agree within `center_ring_agreement_px` (default 2 original pixels); a consistent pair can reject a third outlier. The final center must preserve each accepted ring’s sharpness within a 1% numerical tolerance. With fewer than two agreeing rings, the initial estimate is retained. A supplied mask marks inaccessible pixels such as the beam stop, and normalized convolution prevents masked values leaking into the downsampled image.

`result.center_refinement` reports the initial estimate, selected ring radii, independently fitted centers, agreement indices, per-ring sharpness ratios, and status (`accepted`, `accepted_subset`, `insufficient_rings`, `rings_disagree`, or `disabled`). The refinement is configured through `center_refine_rings` (default 3; 0 disables it) and `center_refine_radius_px` (optional local search extent). Manual `center_xy=(x, y)` bypasses automatic centering; TEM inputs retain the exact FFT origin. Synthetic validation does not establish accuracy on a particular experimental pattern.

Detected 1-D radial maxima are retained as powder rings only when the signal covers a configurable fraction of the observable circumference. This prevents a few isolated crystalline spots from being treated automatically as a continuous powder ring.

For `TEM` input, the FFT origin is exact and the same Å/pixel real-space calibration convention used by `detect_reciprocal_peaks` is applied.

## Powder phase indexing

```python
from crystal_resolver.tools import index_powder_pattern

powder_indexing = index_powder_pattern(
    rings,
    result.families,
)

for solution in powder_indexing.solutions:
    print(solution.phase_label, solution.support_rings)
```

Powder indexing compares ring positions and approximate integrated strengths (`prominence × FWHM`) with pymatgen XRD powder intensities. The score combines broadened-spectrum cosine similarity, intensity-weighted F1 (explained measured and predicted intensity), and positional agreement. Missing strong predicted lines lower the score, so dense patterns no longer win solely by matching more rings. Intensities are an approximate prior for TEM, and scores are similarities rather than probabilities.

Set `PowderIndexingConfig(q_range=(q_min, q_max))` to score all predicted lines across the full measured interval, including empty regions beyond the detected peaks. Otherwise the interval spans the observed peaks plus their positional tolerances. `use_xrd_intensities=False` uses equal predicted weights. `profile_sigma_q` controls the common Gaussian line width; its default is half `q_abs_tolerance`. Mixture selection is exploratory.

For a background scale tied to measured peak widths, `PowderRingDetectionConfig(background_max_peak_leakage=0.10)` estimates a typical half-prominence peak FWHM and sets the Gaussian background σ to about 4.23 times that width. For an isolated Gaussian peak, this retains 10% of peak height in the smoothed background; it is a scale-separation criterion, not a universal physical scattering model or a bound for crowded peaks. The median excludes widths greater than three times the initial median. The dimensionless rule is independent of reciprocal calibration. The result reports `background_peak_fwhm_bins` and `background_sigma_bins_used`; when no width is available, it reports `None` and falls back to `background_sigma_bins`. Alternatively, `background_sigma_fraction` sets σ as a fraction of the full profile length; the two adaptive modes are mutually exclusive. For peak-contaminated backgrounds, `background_method="snip"` applies second-order SNIP clipping with decreasing windows. Its maximum half-window is `background_snip_half_window_fwhm` (default 3) times the estimated typical peak FWHM, with a fixed-bin fallback when no width is found. The result reports `background_half_window_bins_used` instead of a Gaussian sigma. Missing masked annuli are interpolated before background processing rather than treated as zero-intensity observations. The niobium oxide notebook uses this method, displays Gaussian/SNIP comparisons and weak-peak zooms, and uses a 1.5-noise prominence threshold with angular-support filtering. Its width cutoff is three times the estimated typical FWHM. The SNIP window multiplier is tunable, not a universal physical constant.

Center estimation retains its existing smoothing and search settings. Noise estimation retains the local high-pass scale so the broad residual baseline does not suppress weak peaks.

## Profile fitting

For line-shape work on an extracted 1-D radial profile (q or d axis):

```python
from crystal_resolver.tools import find_peak_seeds, fit_multi_voigt, fit_local_peak

seeds = find_peak_seeds(profile.coordinate_q, profile.profile)
fit = fit_multi_voigt(profile.coordinate_q, profile.profile, seeds, background_order=2)
for peak in fit.peaks:
    print(peak.center_q, peak.height, peak.fwhm_q, peak.area)

single = fit_local_peak(profile.coordinate_q, profile.profile, target_q=0.31, half_window_q=0.012)
```

`fit_multi_voigt` fits multiple Voigt peaks plus a polynomial background with bounded
parameters and returns a `MultiVoigtFit` (per-peak `VoigtPeak`, background, residual,
RSS, AICc); `aicc_without_peak(q, y, fit, i)` refits without one peak for model
selection. `fit_local_peak` fits one Gaussian plus a local linear baseline around a
target and flags bound-limited results. Areas are normalized line measurements, not
phase fractions.

## Element-based phase and transition workflow

The folders `py_files/`, `scripts/`, `nbk_ignored/`, `results/` and `dist/` are local-only (gitignored): they hold the experiment-specific pipelines and notebooks and are not part of the installed package. In particular, the temperature-series helpers (`discover_temperature_series`, transition fitting) live in `scripts/temperature_series.py` locally and are not shipped; `fit_local_peak` is the package-side generic line fit in `crystal_resolver.tools.profile_fitting`.

**Pattern for analyzing a folder/series (e.g. a temperature ramp) with an agent or script:** the package intentionally works on one image at a time. Loop over the files yourself — `load_2d_image(path)` → `refine_center(img)` → `radial_profile(img, center)` → per-frame normalize the profile → integrate windows around centers fitted with `fit_local_peak`/`fit_multi_voigt` (a plain windowed `np.trapezoid` is enough) → collect per-frame values. Series-level decisions (ROI choice, normalization policy, transition fitting) stay with the caller; only the single-image steps are package functions. A complete worked example of this pattern is the temperature-series pipeline documented in `py_files/ANALYSIS_PIPELINE.md` (shared with the repository before publication).

**Static detector geometry (e.g. beam stop) in a series:** estimate it once and reuse it. From the first frame, `stop_mask = estimate_beam_stop_mask(img, center_xy, dilation_px=2)` (or build it from a known vertex list), then `vertices = mask_to_polygon(stop_mask)` and `beam_stop_mask = polygon_mask(vertices, image.shape, margin_px=...)` **once**; pass the same boolean array as `mask=` to `refine_center`/`radial_profile`/`detect_powder_rings` for every frame. On a 2048×2048 frame the one-time cost is ~0.5 s (`estimate_beam_stop_mask` + `mask_to_polygon` + `polygon_mask` with a 15 px margin, scanline fill), while reusing a stored mask is free — do not re-estimate the polygon per frame.

Two standalone scripts in [`py_files/`](py_files/) implement a reviewable, non-agent workflow:

1. Rank database structures containing exactly the supplied elements against a calibrated low-temperature profile, and fit an exploratory mixture.
2. Compare selected low- and high-temperature CIFs and export predicted transition reflections and merged d-spacing windows.

For example, use the radial-profile archive created by `radial_profiles_vs_temperature.py`:

```bash
.venv/bin/python py_files/identify_low_temperature_phases.py \
  results/radial_profiles_Serie1_450-850-450/radial_profiles.npz \
  --elements Nb O --output-dir results/low_temperature_phases

.venv/bin/python py_files/compare_transition_reflections.py \
  results/low_temperature_phases/candidate_structures/phase_0000.cif \
  path/to/selected_high_temperature_structure.cif \
  --q-min 0.16 --q-max 0.68 --output-dir results/transition_reflections
```

The first script selects the lowest-temperature NPZ frame by default. It writes candidate rankings, CIFs, an exploratory mixture fit, and formula-level fraction proxies. Review the candidate phases before choosing a pair for the second script. Predicted powder intensities are only qualitative priors for electron diffraction; the mixture fractions are not calibrated phase abundances, and diffraction does not directly measure oxidation state.

To reuse a matching local database cache without network requests, pass `--database-cache-dir .cache/niobium_oxide_emd --offline` to the first script. In the transition report, multiple low-temperature reflections matched to one high-temperature reflection are labeled as merging, rather than as independent one-to-one disappearances.

For temperature-dependent fitting inside selected d-spacing ROIs, run:

```bash
.venv/bin/python py_files/profile_analysis.py \
  results/radial_profiles_Serie1_450-850-450/radial_profiles.npz \
  --output-dir results/profile_analysis_Serie1
```

By default, the script analyzes 2.3–2.6 Å and 3.1–3.7 Å, discovers component seeds from cold/hot averages, fits multiple Voigt peaks plus a quadratic baseline in each frame, and saves `peak_tracks.csv`, heating/cooling ROI plots, and cold/hot fit overlays. It also plots fitted height and area versus temperature, setting values to zero when a component fails detection, and plots fitted d-spacing positions for detected components only. The detection flag requires both area significance and improved refitted-model AICc when a component is removed; height significance is reported separately. Component fractions are relative to the fitted peak area within each ROI, not phase fractions. Check the fit overlays and residual quality before interpreting a component as a transition reflection, especially where phases overlap.

For tracking against SNIP-background-subtracted profiles normalized independently within each frame and ROI, run:

```bash
.venv/bin/python py_files/track_normalized_roi_peaks.py \
  results/radial_profiles_serie4_450-850-450_post_annealing/radial_profiles.npz \
  --output-dir results/radial_profiles_serie4_450-850-450_post_annealing/normalized_snip_analysis
```

This workflow fits a linear baseline to each normalized ROI and tracks peaks near 2.445, 2.482, and 2.54 Å in 2.3–2.62 Å, and 3.227, 3.434, 3.545, and 3.634 Å in 3.1–3.7 Å. The first ROI seeds include the weak third feature observed in the June 2026 thick-series cold average. Second-ROI centers are grounded in the June/Serie4 profiles and the notebook's approximate 3.21, 3.42, 3.545–3.56, and 3.615 Å positions; center bounds are tighter than ±0.1 Å. It writes normalized heating/cooling maps, height/area tracks (with separately zeroed columns for undetected peaks), fitted peak positions, fit overlays, and `peak_tracks.csv`. Per-ROI normalization preserves peak-shape/position comparisons but removes absolute intensity changes between frames.

## Installation

Core package:

```bash
python -m pip install -e .
```

Development tests:

```bash
python -m pip install -e '.[dev]'
pytest
```

Notebook/debug environment:

```bash
python -m pip install -e '.[dev,notebook]'
jupyter lab notebooks/debug_pipeline.ipynb
jupyter lab notebooks/debug_powder.ipynb
```

Reproducible environment for autonomous agents: `uv.lock` pins the exact resolved versions (with hashes) of every dependency and extra — use `uv sync` (or `uv pip install -r` from the lock) instead of resolving the version ranges in `pyproject.toml` on each fresh install. Regenerate it with `uv lock` whenever `pyproject.toml` changes.

The package ships a PEP 561 `py.typed` marker, so type checkers and agent tooling consume the inline annotations. `load_2d_image`/`LoadedImage` are re-exported from the top level (`from crystal_resolver import load_2d_image`); the image readers themselves stay in the optional `notebook` extra and are imported lazily.

## Debug notebooks

`notebooks/debug_pipeline.ipynb` exposes the discrete-spot/single-crystal chain:

```text
formula → structural families → TEM/DP → reciprocal peaks → phase / zone-axis hypotheses
```

`notebooks/debug_powder.ipynb` keeps the conceptually distinct powder path separate:

```text
formula → structural families → powder TEM/DP → radial profile/rings → powder phase hypotheses
```

Both notebooks can generate synthetic input from a resolved structural family before real microscope data are introduced. They also load EMD images through RosettaSciIO, included in the `notebook` extra, and can use the stored image calibration. Multiple signals or frames require an explicit selection.

`load_2d_image` (top-level export) also reads enriched Thermo Fisher TIFFs using the open XML header and `tifffile` (included in the `notebook` extra). It preserves the acquisition time and exposure and converts reciprocal-metre pixel sizes to Å⁻¹/pixel. Plain TIFFs are not assigned a guessed microscopy calibration.

`notebooks/index_niobium_oxide_emd.ipynb` loads the Ceta niobium oxide diffraction image, displays its calibration and beam-stop mask, detects powder rings, and searches COD and Materials Project for binary Nb–O structures without assuming a formula. It compares intensity-aware phase matches, exposes competing candidates and predicted-line density, and saves reports under `results/niobium_oxide_emd/`. Database responses are cached under `.cache/niobium_oxide_emd/`; set `REFRESH_DATABASE=True` to fetch them again. Ring-position matches are tentative and do not establish a unique phase.

`notebooks/index_barium_oxide_emd.ipynb` analyzes the discrete spots in `Ceta 740 mm 1457.emd`. It searches binary Ba–O structures, constrains Friedel-center ambiguity beneath the beam stop, compares phase/zone-axis hypotheses, and includes a separate calibration-sensitivity diagnostic. It saves reports under `results/barium_oxide_emd_1457/`. The initial run does not provide a reliable phase identification.

`notebooks/index_coferrite_batio3_emd.ipynb` tests CoFe₂O₄ and BaTiO₃ in the powder pattern `Ceta 590 mm 1418.emd`. It compares independently refined one-phase and two-phase profiles, tests exclusive reflections, and reports diffraction-signal fractions separately from XRD-prior mass/volume proxies. Background, width, weighting, q-range, and reference-structure sensitivity are explicit. The abundance proxies are not calibrated TEM phase fractions. The reusable profile fitter is in `crystal_resolver.tools.powder_mixture`; its per-mass normalization is tested for supercell invariance.

`notebooks/track_niobium_oxide_temperature_series.ipynb` analyzes the heating/cooling TIFF series in `20260623/Support_PC/series1_thick`. It orders frames by full header timestamps, tracks locally fitted superlattice areas relative to a persistent NbO₂ fundamental, and measures the abrupt transition separately from slower intensity changes. It monitors center drift, widths, spot statistics, NbO markers, and competing Nb₂O₅ structures, and checks geometry, background, width, and reference sensitivity. The full-profile XRD model's failed LT/HT allocation is reported explicitly; ordering-intensity and coherence-length proxies are not measured phase fractions or grain diameters. It reuses the previous niobium notebook's database cache, caches calibrated profiles, and saves reports under `results/niobium_temperature_series1_thick/`.

The [temperature-series notebook index](notebooks/niobium_temperature_series.md) links to separate configured copies for the other four thick-sample regions and three thin-sample regions. All eight notebooks contain executed outputs and use their own cache and results directories. The [comparison report](results/niobium_temperature_comparison/summary.md) summarizes the findings across 1,204 images. The incomplete cooling ramps in `series4_thick` and `series5_thick` are flagged explicitly.

The temperature-series graphs separate heating and cooling and use temperature axes; header timestamps are retained for ordering and center interpolation. To execute all eight region notebooks sequentially with the project environment, run `.venv/bin/python scripts/run_niobium_temperature_notebooks.py`. After all runs finish, `.venv/bin/python scripts/summarize_niobium_temperature_series.py` produces the comparison CSV, figures, and report under `results/niobium_temperature_comparison/`.

## CLI

The current CLI covers structure resolution:

```bash
crystal-resolver "Na4Fe3(PO4)2(P2O7)"
```

It emits a compact JSON representation of the resolved structural families.

## Status

Prototype implementation. Structure resolution, reciprocal-peak detection, geometric zone-axis indexing, powder-ring detection, and multi-phase powder indexing are implemented with synthetic tests. Numerical tolerances, provider behavior, center-search performance, and detector behavior still require validation against real database queries and microscope data before they should be treated as stable scientific defaults.
