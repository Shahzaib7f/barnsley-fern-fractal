# Python Fractal Visualization: The Barnsley Fern

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shahzaib7f/barnsley-fern-fractal/blob/main/barnsley_fern.ipynb)

A clean, readable Python implementation of the **Barnsley Fern fractal** using four 2D **affine transformations** and discrete **probability distributions** with **NumPy**, **Matplotlib**, and **Google Colab**.

---

## How It Works

Starting from $(x, y) = (0, 0)$, each iteration picks one of four affine transformations randomly according to its probability and plots the resulting 100,000 points:

| Map | $x_{n+1}$ | $y_{n+1}$ | Probability | Part of Fern |
| :---: | :--- | :--- | :---: | :--- |
| $f_1$ | $0$ | $0.16\,y_n$ | 1% (`0.01`) | Stem |
| $f_2$ | $0.85\,x_n + 0.04\,y_n$ | $-0.04\,x_n + 0.85\,y_n + 1.60$ | 85% (`0.85`) | Main body (smaller leaflets) |
| $f_3$ | $0.20\,x_n - 0.26\,y_n$ | $0.23\,x_n + 0.22\,y_n + 1.60$ | 7% (`0.07`) | Largest left leaflet |
| $f_4$ | $-0.15\,x_n + 0.28\,y_n$ | $0.26\,x_n + 0.24\,y_n + 0.44$ | 7% (`0.07`) | Largest right leaflet |

---

## Output (100,000 Points, 300 DPI)

![Barnsley Fern Fractal](outputs/barnsley_fern.png)

---

## Files

- `barnsley_fern.ipynb` — Google Colab notebook
- `barnsley_fern.py` — Standalone Python script (NumPy + Matplotlib)
- `outputs/barnsley_fern.png` — High-resolution 300-DPI fractal render

## How to Run

Click **Open in Colab** above, or run locally:

```bash
pip install -r requirements.txt
python barnsley_fern.py
```

---

## License

MIT License
