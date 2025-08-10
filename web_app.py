from __future__ import annotations

import io
from pathlib import Path
import os
import tempfile
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib import animation
from matplotlib import patches as mpatches
from streamlit_drawable_canvas import st_canvas
from PIL import Image
try:
    from .image_sampler import sample_points_from_image
except Exception:
    import os as _os
    import sys as _sys
    _pkg_dir = _os.path.dirname(__file__)
    _parent_dir = _os.path.dirname(_pkg_dir)
    if _parent_dir not in _sys.path:
        _sys.path.insert(0, _parent_dir)
    from shapesFFT.image_sampler import sample_points_from_image

try:
    # When run as a package (e.g., python -m shapesFFT.web_app)
    from .fourier import (
        prepare_terms_from_points,
        iter_epicycles,
        reconstruct_path,
    )
    from .svg_sampler import sample_points_from_svg
except Exception:
    # When run as a script via Streamlit (no package context)
    import os
    import sys

    _pkg_dir = os.path.dirname(__file__)
    _parent_dir = os.path.dirname(_pkg_dir)
    if _parent_dir not in sys.path:
        sys.path.insert(0, _parent_dir)
    from shapesFFT.fourier import (
        prepare_terms_from_points,
        iter_epicycles,
        reconstruct_path,
    )
    from shapesFFT.svg_sampler import sample_points_from_svg


st.set_page_config(page_title="Fourier Drawing Demo", page_icon="🌀", layout="wide")


def _quadratic_bezier(p0, p1, p2, ts):
    ts = ts[..., None]
    return (1 - ts) ** 2 * p0 + 2 * (1 - ts) * ts * p1 + ts ** 2 * p2


def _cubic_bezier(p0, p1, p2, p3, ts):
    ts = ts[..., None]
    return (
        (1 - ts) ** 3 * p0
        + 3 * (1 - ts) ** 2 * ts * p1
        + 3 * (1 - ts) * ts ** 2 * p2
        + ts ** 3 * p3
    )


def extract_points_from_canvas_json(json_data) -> np.ndarray:
    """Extract polyline points from st_canvas JSON (Fabric.js paths).

    Approximates curves with small segments. Returns Nx2 float array.
    """
    if json_data is None or "objects" not in json_data:
        return np.zeros((0, 2), dtype=float)

    points: List[Tuple[float, float]] = []
    for obj in json_data["objects"]:
        if obj.get("type") != "path" or "path" not in obj:
            continue
        path_cmds = obj["path"]
        current = None
        for cmd in path_cmds:
            op = cmd[0]
            if op == 'M':
                x, y = float(cmd[1]), float(cmd[2])
                current = np.array([x, y], dtype=float)
                points.append((current[0], current[1]))
            elif op == 'L' and current is not None:
                x, y = float(cmd[1]), float(cmd[2])
                current = np.array([x, y], dtype=float)
                points.append((current[0], current[1]))
            elif op == 'Q' and current is not None:
                cx, cy, x, y = map(float, cmd[1:5])
                p0 = current
                p1 = np.array([cx, cy], dtype=float)
                p2 = np.array([x, y], dtype=float)
                ts = np.linspace(0.0, 1.0, 21)
                curve = _quadratic_bezier(p0, p1, p2, ts)
                for pt in curve[1:]:
                    points.append((float(pt[0]), float(pt[1])))
                current = p2
            elif op == 'C' and current is not None:
                c1x, c1y, c2x, c2y, x, y = map(float, cmd[1:7])
                p0 = current
                p1 = np.array([c1x, c1y], dtype=float)
                p2 = np.array([c2x, c2y], dtype=float)
                p3 = np.array([x, y], dtype=float)
                ts = np.linspace(0.0, 1.0, 21)
                curve = _cubic_bezier(p0, p1, p2, p3, ts)
                for pt in curve[1:]:
                    points.append((float(pt[0]), float(pt[1])))
                current = p3
            # Ignore closepath Z; fabric draws separate strokes

    if len(points) < 2:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(points, dtype=float)


def render_epicycles_gif(points_xy: np.ndarray, num_samples: int, num_coeffs: int, order: str, fps: int, duration: float) -> bytes:
    terms = prepare_terms_from_points(
        points_xy.tolist(),
        resample_to=num_samples,
        closed=True,
        normalize=True,
        num_terms=num_coeffs,
        sort='magnitude',
    )

    # Determine bounds from reconstruction
    rec = reconstruct_path(terms, num_samples=num_samples)
    xs, ys = rec.real, rec.imag
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    w = xmax - xmin or 1.0
    h = ymax - ymin or 1.0
    pad = 0.2
    xmin -= pad * w
    xmax += pad * w
    ymin -= pad * h
    ymax += pad * h

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis('off')

    trace_line, = ax.plot([], [], color='#1f77b4', linewidth=2)
    tip_marker, = ax.plot([], [], 'o', color='#d62728', markersize=3)

    circles: List[mpatches.Circle] = []
    vectors: List[plt.Line2D] = []

    def init_artists():
        centers, radii = iter_epicycles(terms, t=0.0, order=order)
        for c, r in zip(centers[:-1], radii):
            circ = mpatches.Circle((c.real, c.imag), float(r), fill=False, color='gray', linewidth=1, alpha=0.7)
            circles.append(circ)
            ax.add_patch(circ)
        for _ in range(len(centers) - 1):
            vec, = ax.plot([], [], color='black', linewidth=1, alpha=0.8)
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
            circ.center = (float(center.real), float(center.imag))
            circ.set_radius(float(r))
        for vec, a, b in zip(vectors, centers[:-1], centers[1:]):
            vec.set_data([a.real, b.real], [a.imag, b.imag])

        tip = centers[-1]
        tip_marker.set_data([tip.real], [tip.imag])
        traced_x.append(float(tip.real))
        traced_y.append(float(tip.imag))
        trace_line.set_data(traced_x, traced_y)

        return circles + vectors + [trace_line, tip_marker]

    ani = animation.FuncAnimation(
        fig,
        update,
        init_func=init_artists,
        frames=frames,
        interval=1000.0 / fps,
        blit=True,
        repeat=False,
    )

    # Matplotlib's animation save expects a filesystem path. Use a temp file.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".gif") as tmp:
            tmp_path = tmp.name
        writer = animation.PillowWriter(fps=fps)
        ani.save(tmp_path, writer=writer, dpi=100)
        plt.close(fig)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _safe_temp_dir() -> Path:
    """Return a writable temp directory without requiring Streamlit secrets.

    Prefers env var STREAMLIT_TEMP_DIR; falls back to CWD.
    """
    env_dir = os.environ.get("STREAMLIT_TEMP_DIR")
    if env_dir:
        try:
            p = Path(env_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            pass
    # default to current directory
    return Path(".")


def main():
    st.title("🌀 Complex Fourier Drawing Demo")
    st.write("Draw or load a shape and visualize its complex Fourier series with epicycles.")

    with st.sidebar:
        st.header("Controls")
        mode = st.selectbox("Input mode", ["Draw", "SVG Upload", "Sample SVG", "JSON Upload", "Image Auto"])
        num_samples = st.slider("Resampled points", 128, 2048, 512, step=64)
        num_coeffs = st.slider("Fourier terms", 10, 600, 120, step=10)
        order = st.selectbox("Epicycle order", ["alternating", "magnitude", "frequency"], index=0)
        fps = st.slider("FPS", 10, 60, 30, step=5)
        duration = st.slider("Duration (s)", 2.0, 15.0, 8.0, step=0.5)
        render = st.button("Render animation")

        st.markdown("---")
        st.subheader("Background (Draw mode)")
        bg_file = st.file_uploader("Background image (optional)", type=["png", "jpg", "jpeg", "webp"], key="bg")
        bg_opacity = st.slider("Background opacity", 0.0, 1.0, 0.35, step=0.05)

    points_xy = np.zeros((0, 2), dtype=float)

    if mode == "Draw":
        st.subheader("Draw on the canvas")
        bg_img = None
        if 'bg_file' in locals() and bg_file is not None:
            try:
                img = Image.open(bg_file).convert("RGBA")
                # Fit to canvas size
                canvas_size = (512, 512)
                img = img.resize(canvas_size)
                # Apply opacity
                alpha = int(max(0.0, min(1.0, bg_opacity)) * 255)
                r, g, b, _ = img.split()
                img = Image.merge("RGBA", (r, g, b, Image.new("L", img.size, alpha)))
                bg_img = img
            except Exception:
                bg_img = None
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.0)",
            stroke_width=3,
            stroke_color="#000000",
            background_color="#FFFFFF",
            background_image=bg_img,
            height=512,
            width=512,
            drawing_mode="freedraw",
            key="canvas",
        )
        if canvas_result.json_data is not None:
            raw_pts = extract_points_from_canvas_json(canvas_result.json_data)
            points_xy = raw_pts
    elif mode == "SVG Upload":
        st.subheader("Upload an SVG")
        svg_file = st.file_uploader("Choose SVG file", type=["svg"])
        if svg_file is not None:
            tmp = _safe_temp_dir() / "_upload.svg"
            tmp.write_bytes(svg_file.getvalue())
            points_xy = sample_points_from_svg(str(tmp), num_samples=num_samples)
    elif mode == "Sample SVG":
        st.subheader("Sample shapes")
        sample = st.selectbox("Pick a sample", ["heart", "star", "A", "luffy"])
        base = Path(__file__).resolve().parent / "examples"
        svg_path = base / f"{sample}.svg"
        points_xy = sample_points_from_svg(str(svg_path), num_samples=num_samples)
    else:
        if mode == "JSON Upload":
            st.subheader("Upload JSON points (from draw_points.py)")
            json_file = st.file_uploader("Choose JSON file", type=["json"])
            if json_file is not None:
                import json

                data = json.loads(json_file.getvalue().decode("utf-8"))
                arr = np.asarray(data.get("points", []), dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 2:
                    points_xy = arr
        else:
            st.subheader("Upload an image (silhouette/line art recommended)")
            img_file = st.file_uploader("Choose image", type=["png", "jpg", "jpeg", "webp"])
            t1 = st.slider("Canny threshold 1", 0, 500, 100, step=5)
            t2 = st.slider("Canny threshold 2", 0, 500, 200, step=5)
            blur = st.slider("Blur size (odd)", 1, 21, 5, step=2)
            eps = st.slider("Approx epsilon (ratio)", 0.0005, 0.01, 0.002, step=0.0005)
            if img_file is not None:
                tmp = _safe_temp_dir() / "_upload_image"
                tmp.write_bytes(img_file.getvalue())
                pts = sample_points_from_image(str(tmp), num_samples=num_samples,
                                               canny_threshold1=t1, canny_threshold2=t2,
                                               blur_size=blur, approx_epsilon_ratio=eps)
                points_xy = pts

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Points preview")
        if points_xy.shape[0] >= 2:
            st.write(f"Captured {points_xy.shape[0]} points")
            st.line_chart({"x": points_xy[:, 0], "y": points_xy[:, 1]})
        else:
            st.info("Draw or load a shape to begin.")

    with col2:
        st.subheader("Animation")
        if render and points_xy.shape[0] >= 2:
            with st.spinner("Rendering animation..."):
                try:
                    gif_bytes = render_epicycles_gif(
                        points_xy=points_xy,
                        num_samples=num_samples,
                        num_coeffs=num_coeffs,
                        order=order,
                        fps=fps,
                        duration=duration,
                    )
                    st.image(gif_bytes, caption="Epicycles animation", use_container_width=True)
                    st.download_button("Download GIF", data=gif_bytes, file_name="fourier_epicycles.gif", mime="image/gif")
                except Exception as e:
                    st.error(f"Failed to render animation: {e}")
        else:
            st.write("Adjust parameters and click 'Render animation'.")


if __name__ == "__main__":
    main()


