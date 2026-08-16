# Crystal Resolver

A small collection of deterministic, composable crystallography tools for materials-science workflows.

The project started as a provenance-preserving crystal-structure resolver and now contains three deliberately separate capabilities:

1. **Structure resolution** — discover candidate structures through OPTIMADE, canonicalize COD records, and group independent reports into structural families.
2. **Reciprocal-space peak detection** — find and calibrate peaks from a TEM image FFT or diffraction pattern, with Friedel-pair filtering and beam-stop-aware handling.
3. **Phase / zone-axis indexing** — compare calibrated reciprocal vectors against one or more candidate structural families and return one or more geometric phase/orientation hypotheses.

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

Example:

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
    result.families,  # one or many StructureFamily objects
)

for solution in indexing.solutions:
    print(solution.phase_label, solution.zone_axis, solution.support_groups)
```

Two non-collinear measured reciprocal vectors are used only to generate `(hkl1, hkl2, [uvw])` hypotheses. Each hypothesis is then tested against all measured reciprocal-vector groups. The selector can retain several solutions, including different phases, different orientations of the same phase, or both.

The first implementation is deliberately geometric. Diffraction/FFT intensities are not treated as kinematic or dynamical structure-factor evidence.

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
```

## Debug notebook

`notebooks/debug_pipeline.ipynb` exposes the complete chain and all important intermediate objects:

```text
formula
  ↓
OPTIMADE / COD resolution
  ↓
structural families
  ↓
TEM image or diffraction pattern
  ↓
peak detection + calibration
  ↓
phase / zone-axis hypotheses
  ↓
selected multi-phase / multi-orientation interpretation
```

Set `IMAGE_PATH=None` to generate a simple synthetic diffraction pattern from the first resolved structural family. This allows the software chain to be exercised before introducing microscope data. The notebook also plots accepted/rejected peaks and prints the wider hypothesis list for ambiguity debugging.

## CLI

The current CLI covers structure resolution:

```bash
crystal-resolver "Na4Fe3(PO4)2(P2O7)"
```

It emits a compact JSON representation of the resolved structural families.

## Status

Prototype implementation. The architecture, COD canonicalization, reciprocal-peak detector, calibration, and geometric multi-phase zone-axis indexer are implemented with synthetic tests. The numerical tolerances and provider behavior still require validation against real database queries and microscope data before they should be treated as stable scientific defaults.
