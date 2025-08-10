### Complex Fourier Drawing Demo

This module lets you draw or import shapes and visualize their complex Fourier series via epicycles.
![Fourier drawing demo](./output_star_web.gif)

#### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r shapesFFT/requirements.txt
```

#### Quickstart

- Draw interactively, then animate:
```bash
python -m shapesFFT.demo --mode draw --num-samples 512 --num-coeffs 120 --order alternating --fps 60 --duration 8
```

- Use an example SVG:
```bash
python -m shapesFFT.demo --mode svg --input shapesFFT/examples/heart.svg --num-samples 600 --num-coeffs 150 --order alternating
```

- Save a GIF:
```bash
python -m shapesFFT.demo --mode svg --input shapesFFT/examples/star.svg --save output.gif
```

#### Notes

- For MP4 export, install `ffmpeg` on your system. Otherwise, use GIF output.
- The series uses FFT-derived coefficients. The animation order can be `alternating` (0, 1, −1, 2, −2, ...), `magnitude`, or `frequency`.


