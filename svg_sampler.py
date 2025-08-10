from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from svgpathtools import svg2paths


def _sample_path_equal_arclength(paths, num_samples: int) -> np.ndarray:
    lengths = [p.length(error=1e-5) for p in paths]
    total_length = float(sum(lengths))
    if total_length == 0.0:
        return np.zeros((num_samples, 2), dtype=float)

    targets = np.linspace(0.0, total_length, num_samples, endpoint=False)
    result: List[Tuple[float, float]] = []

    cum = 0.0
    for s in targets:
        # find which path contains arclength s
        remaining = s
        for path, L in zip(paths, lengths):
            if remaining <= L or math.isclose(remaining, L):
                t = path.ilength(remaining, error=1e-5)
                z = path.point(t)
                result.append((float(z.real), float(z.imag)))
                break
            remaining -= L
        else:
            # Numerical edge case: wrap to last point
            last = paths[-1].point(1.0)
            result.append((float(last.real), float(last.imag)))

    return np.asarray(result, dtype=float)


def sample_points_from_svg(svg_file: str, num_samples: int = 512) -> np.ndarray:
    """Sample approximately equal-arc-length points from all paths in an SVG.

    Returns array of shape (num_samples, 2) in the SVG coordinate frame.
    """
    paths, _ = svg2paths(svg_file)
    if not paths:
        return np.zeros((0, 2), dtype=float)
    return _sample_path_equal_arclength(paths, num_samples=num_samples)


