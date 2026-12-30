"""
Barnsley Fern Fractal Visualization (Python, NumPy, Matplotlib)

Generates a high-resolution Barnsley Fern fractal using Michael Barnsley's
four 2D affine transformations and discrete probability distribution.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_barnsley_fern(num_points=100000, seed=42):
    """Generate (x, y) coordinates of the Barnsley Fern using affine maps."""
    np.random.seed(seed)

    xs = np.zeros(num_points)
    ys = np.zeros(num_points)

    x, y = 0.0, 0.0

    for i in range(num_points):
        r = np.random.random()

        if r < 0.01:
            # f1 (p = 0.01): Stem
            x_new = 0.0
            y_new = 0.16 * y
        elif r < 0.86:
            # f2 (p = 0.85): Successively smaller leaflets
            x_new = 0.85 * x + 0.04 * y
            y_new = -0.04 * x + 0.85 * y + 1.60
        elif r < 0.93:
            # f3 (p = 0.07): Largest left-hand leaflet
            x_new = 0.20 * x - 0.26 * y
            y_new = 0.23 * x + 0.22 * y + 1.60
        else:
            # f4 (p = 0.07): Largest right-hand leaflet
            x_new = -0.15 * x + 0.28 * y
            y_new = 0.26 * x + 0.24 * y + 0.44

        x, y = x_new, y_new
        xs[i] = x
        ys[i] = y

    return xs, ys


def plot_fern(xs, ys, output_path):
    """Render and save a high-resolution Barnsley Fern fractal."""
    fig, ax = plt.subplots(figsize=(6.5, 9), dpi=300)
    fig.patch.set_facecolor("#0B1215")
    ax.set_facecolor("#0B1215")

    ax.scatter(xs, ys, s=0.2, color="#22C55E", alpha=0.8, linewidths=0)
    ax.set_title(f"Barnsley Fern Fractal (N = {len(xs):,} Points)", color="white", fontsize=12, fontweight="bold", pad=12)
    ax.set_aspect("equal")
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    xs, ys = generate_barnsley_fern(num_points=100000, seed=42)
    print(f"Generated {len(xs):,} points | X: [{xs.min():.2f}, {xs.max():.2f}] | Y: [{ys.min():.2f}, {ys.max():.2f}]")

    out_file = Path(__file__).parent / "outputs" / "barnsley_fern.png"
    plot_fern(xs, ys, out_file)
    print(f"Saved fractal image to: {out_file}")
