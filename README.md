# Python Fractal Visualization: The Barnsley Fern

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shahzaib7f/barnsley-fern-fractal/blob/main/barnsley_fern.ipynb)

High-resolution fractal visualization of **Michael Barnsley's Fern** implemented from scratch in **Python (NumPy & Matplotlib)** using probabilistic 2D **affine transformations (Iterated Function Systems)** and runnable directly in **Google Colab**.

---

## Mathematical Formulation

The Barnsley Fern is the unique compact attractor of a 4-map 2D **Iterated Function System (IFS)** guaranteed by the **Banach Fixed-Point Theorem** (since every linear map $A_i$ is a contraction with spectral radius $\rho(A_i) < 1$):

$$f_i(x, y) = \begin{bmatrix} a_i & b_i \\ c_i & d_i \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} e_i \\ f_i \end{bmatrix}$$

At each step of the **Chaos Game**, one affine transformation is randomly chosen according to its discrete probability distribution $p = [0.01,\, 0.85,\, 0.07,\, 0.07]$:

| Map | $a$ | $b$ | $c$ | $d$ | $e$ | $f$ | Probability $p_i$ | Empirical ($N = 400{,}000$) | Botanical Component |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| $f_1$ | `0.00` | `0.00` | `0.00` | `0.16` | `0.00` | `0.00` | `0.0100` | `0.0101` | Stem |
| $f_2$ | `0.85` | `0.04` | `-0.04` | `0.85` | `0.00` | `1.60` | `0.8500` | `0.8503` | Successively smaller leaflets |
| $f_3$ | `0.20` | `-0.26` | `0.23` | `0.22` | `0.00` | `1.60` | `0.0700` | `0.0698` | Largest left-hand leaflet |
| $f_4$ | `-0.15` | `0.28` | `0.26` | `0.24` | `0.00` | `0.44` | `0.0700` | `0.0699` | Largest right-hand leaflet |

---

## Visual Outputs

### High-Resolution Classic Barnsley Fern (400,000 Points, 300 DPI)

![High-Resolution Barnsley Fern](outputs/barnsley_fern_highres.png)

### Affine Map Decomposition & Botanical IFS Variant

Color-coding each point by which affine transformation ($f_1, f_2, f_3, f_4$) generated it illustrates the self-similar recursive structure, alongside a **Cyclosorus** botanical parameter variant:

![Affine Transformation Decomposition and Cyclosorus Variant](outputs/barnsley_fern_decomposition.png)

---

## Repository Structure

```text
barnsley-fern-fractal/
├── barnsley_fern.ipynb          # Interactive Google Colab notebook
├── barnsley_fern.py             # Reusable CLI & NumPy/Matplotlib IFS generator
├── test_barnsley_fern.py        # Pytest suite (contraction check, bounds, probabilities, seed)
├── requirements.txt
├── outputs/
│   ├── barnsley_fern_highres.png
│   └── barnsley_fern_decomposition.png
├── LICENSE
└── README.md
```

---

## Quick Start

### Option 1 — Run in Google Colab
Click the **Open in Colab** badge at the top of this README to run [barnsley_fern.ipynb](barnsley_fern.ipynb) directly in your browser.

### Option 2 — Run Locally

```bash
pip install -r requirements.txt

# Render 400,000-point 300-DPI Barnsley Fern and decomposition gallery
python barnsley_fern.py --points 400000 --preset classic --seed 42 --dpi 300

# Run automated mathematical & statistical tests
pytest test_barnsley_fern.py -v
```

---

## License

Released under the [MIT License](LICENSE).
