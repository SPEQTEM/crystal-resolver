"""Detector mask utilities: build masks from polygons, estimate vertices from masks.

Single-image in, array out. ``polygon_mask`` turns a known stop geometry (vertex
list) into a boolean mask; ``mask_to_polygon`` does the reverse by tracing the
mask's outer boundary and simplifying it, so concave outlines (e.g. a beam-stop
shadow with a bulb) are preserved.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

# Marching-squares segment table: case index (TL*8 + TR*4 + BR*2 + BL) -> cell edges
# to connect. Edge names refer to the cell with corners at integer pixel centers.
_CELL_SEGMENTS = {
    1: (("left", "bottom"),),
    2: (("bottom", "right"),),
    3: (("left", "right"),),
    4: (("top", "right"),),
    5: (("top", "right"), ("left", "bottom")),
    6: (("top", "bottom"),),
    7: (("top", "left"),),
    8: (("top", "left"),),
    9: (("top", "bottom"),),
    10: (("bottom", "right"), ("top", "left")),
    11: (("top", "right"),),
    12: (("left", "right"),),
    13: (("bottom", "right"),),
    14: (("left", "bottom"),),
}


def _cell_edge_point(edge: str, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint of a cell edge, in ``(y, x)`` padded pixel-center coordinates."""
    if edge == "top":
        return i.astype(float), j + 0.5
    if edge == "right":
        return i + 0.5, j + 1.0
    if edge == "bottom":
        return i + 1.0, j + 0.5
    return i + 0.5, j.astype(float)  # left


def _contour_loops(mask: np.ndarray) -> list[np.ndarray]:
    """Marching-squares contours of a boolean mask, as closed ``(y, x)`` rings.

    Contours run along pixel cracks (half-integer coordinates) and are returned
    without a repeated closing point.
    """
    padded = np.pad(mask.astype(np.uint8), 1)
    field = padded.astype(float)
    tl, tr = field[:-1, :-1], field[:-1, 1:]
    br, bl = field[1:, 1:], field[1:, :-1]
    case = (tl * 8 + tr * 4 + br * 2 + bl).astype(int)
    seg_y1, seg_x1, seg_y2, seg_x2 = [], [], [], []
    for value, segments in _CELL_SEGMENTS.items():
        ys, xs = np.nonzero(case == value)
        for edge_a, edge_b in segments:
            y1, x1 = _cell_edge_point(edge_a, ys, xs)
            y2, x2 = _cell_edge_point(edge_b, ys, xs)
            seg_y1.append(y1)
            seg_x1.append(x1)
            seg_y2.append(y2)
            seg_x2.append(x2)
    if not seg_y1:
        return []
    seg_y1 = np.concatenate(seg_y1)
    seg_x1 = np.concatenate(seg_x1)
    seg_y2 = np.concatenate(seg_y2)
    seg_x2 = np.concatenate(seg_x2)
    adjacency: dict[tuple[float, float], list[tuple[tuple[float, float], int]]] = {}
    for k in range(len(seg_y1)):
        p = (seg_y1[k], seg_x1[k])
        q = (seg_y2[k], seg_x2[k])
        adjacency.setdefault(p, []).append((q, k))
        adjacency.setdefault(q, []).append((p, k))
    used = np.zeros(len(seg_y1), dtype=bool)
    loops = []
    for start, neighbors in adjacency.items():
        if all(used[k] for _, k in neighbors):
            continue
        loop = [start]
        current = start
        while True:
            candidates = [(q, k) for q, k in adjacency[current] if not used[k]]
            if not candidates:
                break
            nxt, edge = candidates[0]
            used[edge] = True
            if nxt == start:
                break
            loop.append(nxt)
            current = nxt
        if len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=float) - 1.0)  # undo padding
    return loops


def polygon_mask(
    vertices: Sequence[Sequence[float]],
    shape: tuple[int, int],
    *,
    margin_px: float = 0.0,
) -> np.ndarray:
    """Rasterize a polygon (vertices as ``(x, y)``) into a boolean mask of ``shape``.

    Pure-NumPy ray casting (no matplotlib dependency). ``margin_px > 0`` dilates the
    mask by that many pixels, e.g. to cover the beam-stop holder edge.
    """
    vertices_array = np.asarray(vertices, dtype=float)
    if (
        vertices_array.ndim != 2
        or vertices_array.shape[1] != 2
        or len(vertices_array) < 3
        or not np.isfinite(vertices_array).all()
    ):
        raise ValueError("vertices must be at least three finite (x, y) pairs")
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("shape must be a positive (height, width) pair")
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError("margin_px must be finite and nonnegative")
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    # Scanline fill: per edge, find the pixel rows it crosses and the x intersection,
    # then fill between intersection pairs per row (even-odd rule). O(edges * h).
    rows_all, xint_all = [], []
    ys = np.arange(h)
    x0, y0 = vertices_array[:, 0], vertices_array[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for i in range(len(vertices_array)):
        if y0[i] == y1[i]:
            continue
        crosses = (y0[i] > ys) != (y1[i] > ys)
        if not crosses.any():
            continue
        x_int = (x1[i] - x0[i]) * (ys - y0[i]) / (y1[i] - y0[i]) + x0[i]
        rows_all.append(ys[crosses])
        xint_all.append(x_int[crosses])
    if rows_all:
        rows = np.concatenate(rows_all)
        xints = np.concatenate(xint_all)
        order = np.lexsort((xints, rows))
        rows, xints = rows[order], xints[order]
        starts = np.flatnonzero(np.concatenate(([True], rows[1:] != rows[:-1])))
        ends = np.concatenate((starts[1:], [len(rows)]))
        for s, e in zip(starts, ends):
            xs = xints[s:e]  # sorted within the row
            r = int(rows[s])
            for k in range(0, len(xs) - 1, 2):
                c0 = max(int(np.floor(xs[k])) + 1, 0)
                c1 = min(int(np.ceil(xs[k + 1])), w)
                if c1 > c0:
                    mask[r, c0:c1] = True
    if margin_px > 0:
        mask = ndimage.binary_dilation(mask, iterations=int(np.ceil(margin_px)))
    return mask


def _ring_area(ring: np.ndarray) -> float:
    """Signed area of a closed ring (shoelace formula)."""
    y, x = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(y, np.roll(x, -1)) - np.dot(x, np.roll(y, -1)))


def _simplify_ring(ring: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker simplification of a closed ring (first point repeated at the end)."""
    closed = np.vstack([ring, ring[:1]])
    n = len(closed)
    if n <= 3:
        return ring
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = closed[j] - closed[i]
        length = float(np.hypot(seg[0], seg[1]))
        rel = closed[i + 1 : j] - closed[i]
        if length == 0.0:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    simplified = closed[keep]
    if len(simplified) > 1 and np.allclose(simplified[0], simplified[-1]):
        simplified = simplified[:-1]
    return simplified


def estimate_beam_stop_mask(
    image: np.ndarray,
    center_xy: tuple[float, float] | None = None,
    *,
    dark_threshold: float | None = None,
    min_component_fraction: float = 1e-4,
    fill_holes: bool = True,
    dilation_px: int = 0,
) -> np.ndarray:
    """Estimate a beam-stop shadow mask from a diffraction image.

    Pixels darker than ``dark_threshold`` (default: half the image median intensity)
    are labeled; among connected components covering at least
    ``min_component_fraction`` of the image, the one containing ``center_xy``
    (default: the image center) is kept — or, if the center pixel is not dark, the
    one whose centroid is closest to it. Holes are filled when ``fill_holes`` and
    the result is dilated by ``dilation_px`` pixels. Returns a boolean mask; pass it
    to :func:`mask_to_polygon` to obtain reusable polygon vertices.

    This is the explicit, threshold-based estimator for deriving the stop geometry
    from a frame. The automatic inference inside ``detect_reciprocal_peaks`` is
    deliberately more conservative (ring-median based); prefer an explicit mask
    like this one when the stop geometry is stable across a series.
    """
    array = np.asarray(image, dtype=float)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("image must be a finite 2D array")
    h, w = array.shape
    if center_xy is None:
        center_xy = (w / 2.0, h / 2.0)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError("center_xy must be finite")
    if dark_threshold is None:
        dark_threshold = 0.5 * float(np.median(array))
    if not np.isfinite(dark_threshold):
        raise ValueError("dark_threshold must be finite")
    if not (0.0 < min_component_fraction < 1.0):
        raise ValueError("min_component_fraction must be in (0, 1)")
    if not isinstance(dilation_px, (int, np.integer)) or dilation_px < 0:
        raise ValueError("dilation_px must be a nonnegative integer")
    dark = array < dark_threshold
    labels, nlabels = ndimage.label(dark)
    if nlabels == 0:
        return np.zeros_like(dark)
    sizes = np.bincount(labels.ravel(), minlength=nlabels + 1)
    candidates = np.nonzero(sizes[1:] >= min_component_fraction * array.size)[0] + 1
    if len(candidates) == 0:
        return np.zeros_like(dark)
    center_label = labels[min(int(cy), h - 1), min(int(cx), w - 1)]
    if center_label in candidates:
        component = int(center_label)
    else:
        centroids = np.asarray(ndimage.center_of_mass(dark, labels, candidates))
        distances = (centroids[:, 1] - cx) ** 2 + (centroids[:, 0] - cy) ** 2
        component = int(candidates[int(np.argmin(distances))])
    mask = labels == component
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    if dilation_px > 0:
        mask = ndimage.binary_dilation(mask, iterations=int(dilation_px))
    return mask


def mask_to_polygon(mask: np.ndarray, *, tolerance_px: float = 2.0) -> np.ndarray:
    """Estimate polygon vertices of a boolean mask from its outer boundary.

    The outer contour is extracted with marching squares (it runs along pixel
    cracks, so concave outlines are preserved, unlike with a convex hull) and
    simplified with Douglas-Peucker. ``tolerance_px`` is the maximum allowed
    deviation of the polygon from the traced contour, in pixels; larger values
    give fewer vertices. Returns an ``(N, 2)`` array of ``(x, y)`` vertices of the
    largest connected component, suitable for :func:`polygon_mask`.
    """
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.ndim != 2 or not mask_array.any():
        raise ValueError("mask must be a nonempty 2D boolean array")
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("tolerance_px must be finite and nonnegative")
    loops = _contour_loops(mask_array)
    if not loops:
        raise ValueError("mask produced no closed contour")
    ring = max(loops, key=lambda loop: abs(_ring_area(loop)))
    simplified = _simplify_ring(ring, float(tolerance_px))
    return simplified[:, ::-1]  # (y, x) -> (x, y)
