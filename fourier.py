"""Fourier utilities for drawing arbitrary shapes via complex Fourier series.

This module provides helpers to:
- Resample 2D paths to equal arc-length points
- Convert 2D points to complex signal
- Compute Fourier terms (DFT) using numpy FFT
- Reconstruct the signal at continuous time t in [0, 1)
- Generate epicycle chain states for animation

The Fourier series here uses the convention:
    c_k = (1/N) * sum_{n=0}^{N-1} x[n] * exp(-2πi * k * n / N)
and the (discrete) reconstruction:
    x[n] = sum_{k} c_k * exp(2πi * k * n / N)

For continuous reconstruction over t ∈ [0, 1), we use:
    x(t) ≈ sum_{k} c_k * exp(2πi * k * t)

where x[n] are complex samples of the 2D path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class FourierTerm:
    """A single Fourier term c_k * exp(2πi k t).

    - frequency: integer k
    - coefficient: complex c_k
    - amplitude: |c_k|
    - phase: arg(c_k)
    """

    frequency: int
    coefficient: complex
    amplitude: float
    phase: float


def compute_cumulative_arc_length(points_xy: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Compute cumulative arc length along the polyline defined by points.

    Returns an array s with s[0] = 0 and s[-1] = total_length.
    """
    if len(points_xy) < 2:
        return np.array([0.0])

    diffs = np.diff(np.asarray(points_xy, dtype=float), axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    return cumulative


def resample_equal_arc_length(
    points_xy: Sequence[Tuple[float, float]],
    num_samples: int,
    closed: bool = True,
) -> np.ndarray:
    """Resample points at equal arc-length positions.

    If closed=True, the path is treated as a loop by appending the first point.
    Returns an array of shape (num_samples, 2).
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points_xy must be of shape (N, 2)")

    if closed and len(pts) > 1:
        if not np.allclose(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[0]])

    s = compute_cumulative_arc_length(pts)
    total = s[-1]
    if total == 0.0:
        return np.repeat(pts[:1], repeats=num_samples, axis=0)

    target_s = np.linspace(0.0, total, num_samples, endpoint=False)
    # For closed shapes, avoid duplicating the last point on sampling grid

    x = np.interp(target_s, s, pts[:, 0])
    y = np.interp(target_s, s, pts[:, 1])
    return np.stack([x, y], axis=1)


def convert_points_to_complex(points_xy: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Convert 2D points to a complex-valued signal x + i y."""
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points_xy must be of shape (N, 2)")
    return pts[:, 0] + 1j * pts[:, 1]


def center_and_normalize(signal: np.ndarray) -> np.ndarray:
    """Center signal and scale so that max radius is 1.

    Useful for consistent visualizations independent of input scale.
    """
    z = np.asarray(signal, dtype=complex)
    centered = z - np.mean(z)
    max_radius = np.abs(centered).max()
    if max_radius == 0:
        return centered
    return centered / max_radius


def compute_fourier_terms(
    signal: np.ndarray,
    num_terms: int | None = None,
    sort: str = "magnitude",
) -> List[FourierTerm]:
    """Compute Fourier terms from a complex signal using FFT.

    - signal: complex numpy array of length N
    - num_terms: if provided, keep only the largest-amplitude terms
    - sort: one of {"magnitude", "frequency"}

    Returns a list of FourierTerm. Coefficients are scaled by 1/N.
    """
    x = np.asarray(signal, dtype=complex)
    if x.ndim != 1:
        raise ValueError("signal must be a 1D complex array")
    N = x.shape[0]
    if N == 0:
        return []

    coeffs = np.fft.fft(x) / N
    freqs = np.fft.fftfreq(N, d=1.0 / N).astype(int)

    terms = [
        FourierTerm(
            frequency=int(freqs[k]),
            coefficient=complex(coeffs[k]),
            amplitude=float(np.abs(coeffs[k])),
            phase=float(np.angle(coeffs[k])),
        )
        for k in range(N)
    ]

    if sort == "magnitude":
        terms.sort(key=lambda t: t.amplitude, reverse=True)
    elif sort == "frequency":
        # Place in FFT natural order: [0, 1, 2, ..., -2, -1] for visualization
        terms.sort(key=lambda t: t.frequency)
    else:
        raise ValueError("sort must be 'magnitude' or 'frequency'")

    if num_terms is not None and num_terms > 0:
        terms = terms[:num_terms]

    return terms


def order_terms_alternating_frequency(terms: Sequence[FourierTerm]) -> List[FourierTerm]:
    """Return terms ordered as 0, 1, -1, 2, -2, ... by frequency.

    If zero frequency is not present, the order alternates starting at the
    smallest |k| available.
    """
    by_freq = {}
    for t in terms:
        by_freq[int(t.frequency)] = t

    # Determine available frequencies
    freqs = sorted(by_freq.keys(), key=lambda k: (abs(k), k))
    # Build alternating order
    ordered: List[FourierTerm] = []
    used = set()
    if 0 in by_freq:
        ordered.append(by_freq[0])
        used.add(0)

    k = 1
    while len(used) < len(by_freq):
        for candidate in (k, -k):
            if candidate in by_freq and candidate not in used:
                ordered.append(by_freq[candidate])
                used.add(candidate)
        k += 1
        if k > 10_000:  # safety guard
            break

    # Fallback in case something went wrong
    if len(ordered) < len(by_freq):
        remaining = [by_freq[f] for f in freqs if f not in used]
        ordered.extend(remaining)

    return ordered


def reconstruct_point(terms: Sequence[FourierTerm], t: float) -> complex:
    """Reconstruct a single complex point x(t) from Fourier terms.

    t should be in [0, 1). Values outside are wrapped modulo 1.
    """
    if not terms:
        return 0.0 + 0.0j
    tt = float(t) % 1.0
    two_pi_i = 2.0j * np.pi
    total = 0.0 + 0.0j
    for term in terms:
        total += term.coefficient * np.exp(two_pi_i * term.frequency * tt)
    return total


def reconstruct_path(terms: Sequence[FourierTerm], num_samples: int) -> np.ndarray:
    """Reconstruct a path of complex points for visualization or comparison."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    ts = np.linspace(0.0, 1.0, num_samples, endpoint=False)
    return np.array([reconstruct_point(terms, t) for t in ts], dtype=complex)


def iter_epicycles(
    terms: Sequence[FourierTerm],
    t: float,
    order: str = "magnitude",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the chain of epicycle centers and radii at time t.

    - order: one of {"magnitude", "frequency", "alternating"}
    Returns (centers, radii) where:
      centers: shape (M+1,), starting at origin, then center of each circle
      radii: shape (M,), one radius per term in the chosen order
    """
    if not terms:
        return np.array([0.0 + 0.0j]), np.array([])

    if order == "magnitude":
        ordered = sorted(terms, key=lambda t: t.amplitude, reverse=True)
    elif order == "frequency":
        ordered = sorted(terms, key=lambda t: t.frequency)
    elif order == "alternating":
        ordered = order_terms_alternating_frequency(terms)
    else:
        raise ValueError("order must be 'magnitude', 'frequency', or 'alternating'")

    centers = [0.0 + 0.0j]
    radii = []
    two_pi_i = 2.0j * np.pi
    tt = float(t) % 1.0

    for term in ordered:
        center = centers[-1]
        vector = term.coefficient * np.exp(two_pi_i * term.frequency * tt)
        tip = center + vector
        centers.append(tip)
        radii.append(term.amplitude)

    return np.asarray(centers, dtype=complex), np.asarray(radii, dtype=float)


def prepare_terms_from_points(
    points_xy: Sequence[Tuple[float, float]],
    resample_to: int = 512,
    closed: bool = True,
    normalize: bool = True,
    num_terms: int | None = None,
    sort: str = "magnitude",
) -> List[FourierTerm]:
    """Convenience: from raw 2D points to Fourier terms.

    - Resamples to equal arc-length grid (resample_to)
    - Converts to complex signal
    - Optionally centers and normalizes
    - Computes Fourier terms
    """
    if resample_to <= 1:
        raise ValueError("resample_to must be > 1")

    resampled = resample_equal_arc_length(points_xy, num_samples=resample_to, closed=closed)
    signal = convert_points_to_complex(resampled)
    if normalize:
        signal = center_and_normalize(signal)
    return compute_fourier_terms(signal, num_terms=num_terms, sort=sort)


