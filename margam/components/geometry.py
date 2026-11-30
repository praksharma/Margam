"""Shared obstacle predicates, fluid-domain sampling, and exact fluid measures.

Keeps initial sampling, adaptive candidate generation, evaluation grids,
supplied-point validation, integral-loss volume measures, and visualization
obstacle overlays on one consistent geometry contract.
"""
from __future__ import annotations

import math
import numpy as np
from .sampling import sample_box


def obstacle_spec(config) -> dict | None:
    """Return the built-in solid obstacle descriptor for ``config``, or ``None``."""
    if config is None:
        return None
    shape = getattr(config, 'shape', '')
    if shape == 'SphereObstacle3D':
        return {
            'kind': 'sphere',
            'center': (
                float(getattr(config, 'sphere_x', 0.5)),
                float(getattr(config, 'sphere_y', 0.5)),
                float(getattr(config, 'sphere_z', 0.5)),
            ),
            'radius': float(getattr(config, 'sphere_radius', 0.2)),
        }
    if getattr(config, 'has_obstacle', False):
        return {
            'kind': 'cylinder',
            'center': (
                float(getattr(config, 'cylinder_x', 0.2)),
                float(getattr(config, 'cylinder_y', 0.2)),
            ),
            'radius': float(getattr(config, 'cylinder_radius', 0.05)),
        }
    return None


def fluid_mask(points, obstacle: dict | None, *, strict_interior: bool = False, tolerance: float = 0.0) -> np.ndarray:
    """Return a boolean mask selecting rows outside the solid obstacle.

    When ``strict_interior=True``, points strictly outside the obstacle surface
    (``r > radius``) are accepted; otherwise points on or outside the surface
    (``r >= radius - tolerance``) are accepted.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if not obstacle or len(pts) == 0:
        return np.ones(len(pts), dtype=bool)
    kind = obstacle.get('kind')
    radius = float(obstacle['radius'])
    center = obstacle['center']
    if kind == 'sphere':
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        dist2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2 + (pts[:, 2] - cz) ** 2
    elif kind == 'cylinder':
        cx, cy = float(center[0]), float(center[1])
        dist2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    else:
        return np.ones(len(pts), dtype=bool)
    if strict_interior:
        return dist2 > radius * radius
    thresh = max(0.0, radius - max(0.0, float(tolerance)))
    return dist2 >= thresh * thresh


def is_in_fluid(row, obstacle: dict | None, *, strict_interior: bool = True, tolerance: float = 0.0) -> bool:
    """Scalar convenience check for a single coordinate row."""
    if not obstacle:
        return True
    return bool(fluid_mask(np.asarray(row, dtype=np.float64)[None, :], obstacle, strict_interior=strict_interior, tolerance=tolerance)[0])


def fluid_spatial_measure(config) -> float:
    """Return the exact spatial area/volume of the fluid domain (excluding solid obstacles)."""
    lower, upper = getattr(config, 'spatial_time_bounds', config.bounds)
    if getattr(config, 'is_3d', False):
        dx, dy, dz = upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2]
        vol = dx * dy * dz
        if getattr(config, 'shape', '') == 'SphereObstacle3D':
            vol -= (4.0 / 3.0) * math.pi * (float(config.sphere_radius) ** 3)
        if vol <= 0.0:
            raise ValueError('Fluid domain volume must remain strictly positive after excluding the sphere obstacle.')
        return vol
    if getattr(config, 'shape', '') in ('Interval', 'SpaceTime1D'):
        return float(upper[0] - lower[0])
    dx, dy = upper[0] - lower[0], upper[1] - lower[1]
    area = dx * dy
    if getattr(config, 'has_obstacle', False):
        area -= math.pi * (float(config.cylinder_radius) ** 2)
    if area <= 0.0:
        raise ValueError('Fluid domain area must remain strictly positive after excluding the cylinder obstacle.')
    return area


def _thin_evenly(rows: list[list[float]], count: int) -> list[list[float]]:
    """Deterministically thin an ordered sequence to ``count`` evenly spaced rows."""
    total = len(rows)
    if total <= count:
        return rows
    # Exact integer midpoint indexing guarantees strictly increasing indices in [0, total - 1].
    return [rows[((2 * i + 1) * total) // (2 * count)] for i in range(count)]


def sample_fluid_box(lower, upper, count: int, method: str, seed: int, obstacle: dict | None = None) -> list[list[float]]:
    """Sample up to ``count`` points strictly in the fluid region of a bounding box.

    Structured lattices (``grid``) return complete symmetric layers covering the
    entire bounding box rather than truncating lexicographically ordered rows.
    ``hammersley`` and ``stratified`` keep full-domain coverage by uniformly
    subsampling across the entire sequence if oversampling exceeds ``count``.
    ``random`` uses deterministic i.i.d. rejection sampling up to ``count``.
    """
    if not obstacle:
        return sample_box(lower, upper, count, method, seed)
    if count <= 0:
        return []
    dim = len(lower)
    # Estimate obstacle fraction so rejection sampling targets count accurately.
    box_vol = 1.0
    obs_vol = 0.0
    if obstacle.get('kind') == 'sphere' and dim >= 3:
        box_vol = max(1e-12, (upper[0] - lower[0]) * (upper[1] - lower[1]) * (upper[2] - lower[2]))
        obs_vol = (4.0 / 3.0) * math.pi * (float(obstacle['radius']) ** 3)
    elif obstacle.get('kind') == 'cylinder' and dim >= 2:
        box_vol = max(1e-12, (upper[0] - lower[0]) * (upper[1] - lower[1]))
        obs_vol = math.pi * (float(obstacle['radius']) ** 2)
    fluid_frac = max(0.05, min(1.0, 1.0 - obs_vol / box_vol))

    if method == 'grid':
        # Choose the largest complete symmetric per-axis grid side whose fluid count <= count.
        max_side = 1
        while (max_side + 1) ** dim <= 100000:
            max_side += 1
        est_total = min(100000, max(count, int(math.ceil(count / fluid_frac))))
        est_side = max(1, min(max_side, int(round(est_total ** (1.0 / dim)))))

        def _grid_fluid(side: int) -> list[list[float]]:
            raw = sample_box(lower, upper, side ** dim, 'grid', seed)
            mask = fluid_mask(raw, obstacle, strict_interior=True)
            return [row for row, keep in zip(raw, mask) if keep]

        best_rows: list[list[float]] = []
        side = est_side
        rows = _grid_fluid(side)
        if len(rows) <= count:
            best_rows = rows
            while side < max_side:
                cand = _grid_fluid(side + 1)
                if len(cand) > count:
                    break
                best_rows = cand
                side += 1
        else:
            while side > 1:
                side -= 1
                cand = _grid_fluid(side)
                if len(cand) <= count:
                    best_rows = cand
                    break
        if not best_rows:
            # Tiny count where even the smallest non-empty grid exceeds count: thin evenly across the full grid.
            for probe_side in range(2, max_side + 1):
                cand = _grid_fluid(probe_side)
                if cand:
                    best_rows = cand if len(cand) <= count else _thin_evenly(cand, count)
                    break
        if not best_rows:
            raise ValueError('No interior points remained outside the solid obstacle; increase point budget or shrink the obstacle.')
        return best_rows

    if method in ('hammersley', 'stratified'):
        # Both Hammersley (ordered along axis 0) and stratified DFS leaves are
        # spatially ordered; oversample and thin evenly across the full sequence
        # instead of truncating the tail.
        batch_n = min(100000, max(count, int(math.ceil(count / fluid_frac * 1.25))))
        valid: list[list[float]] = []
        for attempt in range(3):
            attempt_seed = (int(seed) + attempt * 104729) % (2 ** 31)
            raw = sample_box(lower, upper, batch_n, method, attempt_seed)
            valid = [row for row, keep in zip(raw, fluid_mask(raw, obstacle, strict_interior=True)) if keep]
            if len(valid) >= count or batch_n >= 100000:
                break
            ratio = (batch_n / max(1, len(valid))) if valid else 2.0
            batch_n = min(100000, max(batch_n * 2, int(math.ceil(count * ratio * 1.25))))
        if len(valid) >= count:
            return _thin_evenly(valid, count)
        if valid:
            return valid
        raise ValueError('No interior points remained outside the solid obstacle; increase point budget or shrink the obstacle.')

    # Uniform random: i.i.d. rejection sampling fills exact count with uniform fluid coverage.
    oversample = min(100000, max(count, int(math.ceil(count / fluid_frac * 1.25))))
    collected: list[list[float]] = []
    for attempt in range(8):
        need = count - len(collected)
        if need <= 0:
            break
        batch_n = oversample if attempt == 0 else min(100000, max(need, int(math.ceil(need / fluid_frac * 1.5))))
        attempt_seed = (int(seed) + attempt * 104729) % (2 ** 31)
        raw = sample_box(lower, upper, batch_n, 'random', attempt_seed)
        if not raw:
            continue
        mask = fluid_mask(raw, obstacle, strict_interior=True)
        for row, keep in zip(raw, mask):
            if keep:
                collected.append(row)
                if len(collected) >= count:
                    break
    if not collected:
        raise ValueError('No interior points remained outside the solid obstacle; increase point budget or shrink the obstacle.')
    return collected[:count]
