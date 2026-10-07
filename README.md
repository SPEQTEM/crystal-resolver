# Crystal Resolver

A small collection of deterministic, composable crystallography tools for materials-science workflows.

The project started as a provenance-preserving crystal-structure resolver and now contains deliberately separate capabilities:

1. **Structure resolution** — discover candidate structures through OPTIMADE, canonicalize COD records, and group independent reports into structural families.
2. **Reciprocal-space peak detection** — find and calibrate discrete peaks from a TEM image FFT or diffraction pattern, with Friedel-pair filtering and beam-stop-aware handling.
3. **Phase / zone-axis indexing** — compare calibrated reciprocal vectors against one or more candidate structural families and return one or more geometric phase/orientation hypotheses.
4. **Powder-ring detection** — center and radially integrate fine-powder diffraction/FFT images where individual reciprocal-space spots are not resolved.
5. **Powder phase indexing** — match calibrated ring positions against one or more candidate structural families, including multi-phase mixtures.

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

The powder detector does not call the spot detector. In DP mode it estimates the diffraction center by searching for the center that makes the azimuthally integrated radial profile maximally sharp. A supplied mask marks inaccessible pixels such as the beam stop; masked sectors simply do not contribute to radial integration.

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

Powder indexing uses ring positions as the primary evidence and may select several phases when they explain complementary rings. Pymatgen's powder diffraction machinery is used only to generate allowed `d`/`hkl` families; X-ray intensities are deliberately ignored.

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

`notebooks/index_niobium_oxide_emd.ipynb` loads the Ceta niobium oxide diffraction image, displays its calibration and beam-stop mask, detects powder rings, and searches COD and Materials Project for binary Nb–O structures without assuming a formula. It compares geometric phase matches, exposes competing candidates and predicted-line density, and saves reports under `results/niobium_oxide_emd/`. Database responses are cached under `.cache/niobium_oxide_emd/`; set `REFRESH_DATABASE=True` to fetch them again. Ring-position matches are tentative and do not establish a unique phase.

## CLI

The current CLI covers structure resolution:

```bash
crystal-resolver "Na4Fe3(PO4)2(P2O7)"
```

It emits a compact JSON representation of the resolved structural families.

## Status

Prototype implementation. Structure resolution, reciprocal-peak detection, geometric zone-axis indexing, powder-ring detection, and multi-phase powder indexing are implemented with synthetic tests. Numerical tolerances, provider behavior, center-search performance, and detector behavior still require validation against real database queries and microscope data before they should be treated as stable scientific defaults.
