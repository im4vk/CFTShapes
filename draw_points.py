from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .fourier import resample_equal_arc_length


@dataclass
class DrawState:
    is_drawing: bool = False
    points: List[Tuple[float, float]] = None
    line = None


def interactive_draw(resample_to: int, closed: bool) -> np.ndarray:
    state = DrawState(is_drawing=False, points=[])

    fig, ax = plt.subplots()
    ax.set_title("Draw with left mouse. Release to finish. Press 's' to save, 'c' to clear, 'q' to quit.")
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, linestyle='--', alpha=0.3)

    state.line, = ax.plot([], [], '-k', linewidth=2)

    def on_press(event):
        if event.inaxes != ax:
            return
        if event.button == 1:
            state.is_drawing = True
            state.points = []
            state.line.set_data([], [])

    def on_release(event):
        if event.button == 1 and state.is_drawing:
            state.is_drawing = False
            fig.canvas.draw_idle()

    def on_motion(event):
        if not state.is_drawing or event.inaxes != ax:
            return
        state.points.append((event.xdata, event.ydata))
        if len(state.points) >= 2:
            xs, ys = zip(*state.points)
            state.line.set_data(xs, ys)
            ax.relim()
            ax.autoscale_view()
            fig.canvas.draw_idle()

    def on_key(event):
        if event.key == 'c':
            state.points = []
            state.line.set_data([], [])
            fig.canvas.draw_idle()
        elif event.key == 'q' or event.key == 'escape':
            plt.close(fig)
        elif event.key == 's':
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    fig.canvas.mpl_connect('key_press_event', on_key)

    plt.show()

    if len(state.points) < 2:
        return np.zeros((0, 2), dtype=float)

    resampled = resample_equal_arc_length(state.points, num_samples=resample_to, closed=closed)
    return resampled


def main():
    parser = argparse.ArgumentParser(description="Draw a path and save resampled points")
    parser.add_argument('--out', type=str, default='drawn_points.json', help='Output JSON path')
    parser.add_argument('--resample-to', type=int, default=512, help='Number of equal-arc-length samples')
    parser.add_argument('--open', dest='closed', action='store_false', help='Treat path as open (default: closed)')
    parser.add_argument('--closed', dest='closed', action='store_true')
    parser.set_defaults(closed=True)

    args = parser.parse_args()

    points = interactive_draw(resample_to=args.resample_to, closed=args.closed)
    if points.shape[0] == 0:
        print('No points were drawn; nothing saved.')
        return

    data = points.tolist()
    with open(args.out, 'w') as f:
        json.dump({"points": data, "closed": args.closed}, f)
    print(f"Saved {len(points)} points to {args.out}")


if __name__ == '__main__':
    main()


