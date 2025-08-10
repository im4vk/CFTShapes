from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def _largest_contour(contours: List[np.ndarray]) -> np.ndarray | None:
    if not contours:
        return None
    areas = [cv2.contourArea(c) for c in contours]
    idx = int(np.argmax(areas))
    return contours[idx]


def _contour_to_points(contour: np.ndarray) -> np.ndarray:
    # contour is shape (N, 1, 2)
    pts = contour.reshape(-1, 2).astype(float)
    return pts


def _resample_polyline(points_xy: np.ndarray, num_samples: int, closed: bool = True) -> np.ndarray:
    if points_xy.shape[0] < 2:
        return np.zeros((0, 2), dtype=float)
    # Compute cumulative arc length
    diffs = np.diff(points_xy, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    if closed:
        # close the loop
        loop = np.vstack([points_xy, points_xy[0]])
        diffs2 = np.diff(loop, axis=0)
        seg = np.linalg.norm(diffs2, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        loop_s = s
        target = np.linspace(0.0, loop_s[-1], num_samples, endpoint=False)
        x = np.interp(target, loop_s, loop[:, 0])
        y = np.interp(target, loop_s, loop[:, 1])
        return np.stack([x, y], axis=1)
    else:
        s = np.concatenate([[0.0], np.cumsum(seg)])
        target = np.linspace(0.0, s[-1], num_samples, endpoint=False)
        x = np.interp(target, s, points_xy[:, 0])
        y = np.interp(target, s, points_xy[:, 1])
        return np.stack([x, y], axis=1)


def sample_points_from_image(
    image_path: str,
    num_samples: int = 800,
    canny_threshold1: int = 100,
    canny_threshold2: int = 200,
    blur_size: int = 5,
    approx_epsilon_ratio: float = 0.002,
) -> np.ndarray:
    """Extract a primary contour from an image and resample to equal arc-length points.

    Intended for silhouettes or line art. Steps:
      - Read image → grayscale → blur
      - Canny edge detection
      - Find contours; pick the largest area
      - Optionally approximate polyline to reduce points
      - Resample to equal arc-length points (closed loop)
    """
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros((0, 2), dtype=float)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_size > 0:
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    edges = cv2.Canny(gray, threshold1=canny_threshold1, threshold2=canny_threshold2)

    # Find contours on edges
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    main = _largest_contour(contours)
    if main is None or len(main) < 5:
        return np.zeros((0, 2), dtype=float)

    # Approximate to simplify
    peri = cv2.arcLength(main, True)
    epsilon = approx_epsilon_ratio * peri
    approx = cv2.approxPolyDP(main, epsilon, True)
    pts = _contour_to_points(approx)

    # Resample to equal arc length
    resampled = _resample_polyline(pts, num_samples=num_samples, closed=True)
    # Flip y to match typical SVG coord system if desired; here we keep as is
    return resampled


