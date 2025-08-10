from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .fourier import (
    prepare_terms_from_points,
    reconstruct_path,
    iter_epicycles,
)
from .svg_sampler import sample_points_from_svg


def load_points_from_json(path: str) -> np.ndarray:
    with open(path, 'r') as f:
        data = json.load(f)
    pts = np.asarray(data.get('points', []), dtype=float)
    return pts


def determine_bounds(points_complex: np.ndarray, padding: float = 0.1) -> Tuple[float, float, float, float]:
    if points_complex.size == 0:
        return (-1, 1, -1, 1)
    xs = points_complex.real
    ys = points_complex.imag
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    width = xmax - xmin
    height = ymax - ymin
    if width == 0:
        width = 1.0
    if height == 0:
        height = 1.0
    xmin -= padding * width
    xmax += padding * width
    ymin -= padding * height
    ymax += padding * height
    return xmin, xmax, ymin, ymax


def build_animation(
    points_xy: np.ndarray,
    num_samples: int,
    num_coeffs: int,
    order: str,
    fps: int,
    duration: float,
    save_path: str | None,
):
    terms = prepare_terms_from_points(
        points_xy.tolist(),
        resample_to=num_samples,
        closed=True,
        normalize=True,
        num_terms=num_coeffs,
        sort='magnitude',
    )

    reconstruction = reconstruct_path(terms, num_samples=num_samples)
    xmin, xmax, ymin, ymax = determine_bounds(reconstruction, padding=0.2)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, linestyle='--', alpha=0.3)

    trace_line, = ax.plot([], [], color='#1f77b4', linewidth=2)
    tip_marker, = ax.plot([], [], 'o', color='#d62728', markersize=4)

    circles: List[mpatches.Circle] = []
    vectors: List[plt.Line2D] = []

    def init_artists():
        centers, radii = iter_epicycles(terms, t=0.0, order=order)
        for c, r in zip(centers[:-1], radii):
            circ = mpatches.Circle((c.real, c.imag), r, fill=False, color='gray', linewidth=1, alpha=0.7)
            circles.append(circ)
            ax.add_patch(circ)
        for idx in range(len(centers) - 1):
            vec, = ax.plot([], [], color='black', linewidth=1)
            vectors.append(vec)
        return circles + vectors + [trace_line, tip_marker]

    frames = int(max(1, round(fps * duration)))
    all_ts = np.linspace(0.0, 1.0, frames, endpoint=False)
    traced_x: List[float] = []
    traced_y: List[float] = []

    def update(frame_idx: int):
        t = float(all_ts[frame_idx])
        centers, radii = iter_epicycles(terms, t=t, order=order)
        for circ, center, r in zip(circles, centers[:-1], radii):
            circ.center = (center.real, center.imag)
            circ.set_radius(float(r))
        for vec, a, b in zip(vectors, centers[:-1], centers[1:]):
            vec.set_data([a.real, b.real], [a.imag, b.imag])

        tip = centers[-1]
        tip_marker.set_data([tip.real], [tip.imag])

        traced_x.append(tip.real)
        traced_y.append(tip.imag)
        trace_line.set_data(traced_x, traced_y)

        return circles + vectors + [trace_line, tip_marker]

    ani = animation.FuncAnimation(
        fig,
        update,
        init_func=init_artists,
        frames=frames,
        interval=1000.0 / fps,
        blit=True,
        repeat=True,
    )

    if save_path:
        out = Path(save_path)
        if out.suffix.lower() == '.gif':
            try:
                writer = animation.PillowWriter(fps=fps)
                ani.save(str(out), writer=writer)
                print(f"Saved animation to {out}")
            except Exception as e:
                print(f"Failed to save GIF: {e}")
        elif out.suffix.lower() in {'.mp4', '.m4v'}:
            if animation.writers.is_available('ffmpeg'):
                try:
                    writer = animation.FFMpegWriter(fps=fps, bitrate=2000)
                    ani.save(str(out), writer=writer)
                    print(f"Saved animation to {out}")
                except Exception as e:
                    print(f"Failed to save MP4: {e}")
            else:
                print("ffmpeg not available; saving GIF instead")
                fallback = out.with_suffix('.gif')
                try:
                    writer = animation.PillowWriter(fps=fps)
                    ani.save(str(fallback), writer=writer)
                    print(f"Saved animation to {fallback}")
                except Exception as e:
                    print(f"Failed to save GIF fallback: {e}")
        else:
            print("Unknown extension. Use .gif or .mp4")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Complex Fourier drawing demo with epicycles")
    parser.add_argument('--mode', choices=['draw', 'svg', 'file'], default='draw', help='Input mode')
    parser.add_argument('--input', type=str, default='', help='Path to SVG or JSON depending on mode')
    parser.add_argument('--num-samples', type=int, default=512, help='Number of resampled points for analysis')
    parser.add_argument('--num-coeffs', type=int, default=100, help='Number of Fourier terms to keep')
    parser.add_argument('--order', choices=['alternating', 'magnitude', 'frequency'], default='alternating', help='Epicycle ordering')
    parser.add_argument('--fps', type=int, default=60, help='Frames per second')
    parser.add_argument('--duration', type=float, default=8.0, help='Animation duration in seconds')
    parser.add_argument('--save', type=str, default='', help='Optional output .gif or .mp4 path')

    args = parser.parse_args()

    if args.mode == 'draw':
        from .draw_points import interactive_draw
        points = interactive_draw(resample_to=args.num_samples, closed=True)
        if points.shape[0] == 0:
            print('No points drawn.')
            return
    elif args.mode == 'svg':
        if not args.input:
            raise SystemExit('--input is required for mode=svg')
        points = sample_points_from_svg(args.input, num_samples=args.num_samples)
    else:
        if not args.input:
            raise SystemExit('--input is required for mode=file')
        points = load_points_from_json(args.input)

    save_path = args.save or None
    build_animation(
        points_xy=points,
        num_samples=args.num_samples,
        num_coeffs=args.num_coeffs,
        order=args.order,
        fps=args.fps,
        duration=args.duration,
        save_path=save_path,
    )


if __name__ == '__main__':
    main()


