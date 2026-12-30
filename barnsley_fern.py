"""
Barnsley Fern Fractal Visualization via Iterated Function Systems (IFS).

Implements Michael Barnsley's affine transformations and probability
distributions using NumPy and renders high-resolution botanical fern fractals
with Matplotlib.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class FernIFS:
    """Parameters defining a 4-map 2D Iterated Function System (IFS)."""

    name: str
    # Each row of matrices has shape (2, 2): [[a, b], [c, d]]
    matrices: np.ndarray
    # Each row of offsets has shape (2,): [e, f]
    offsets: np.ndarray
    # Selection probabilities summing to 1.0
    probabilities: np.ndarray
    labels: Tuple[str, ...] = (
        "f₁: Stem (p = 0.01)",
        "f₂: Successive leaflets (p = 0.85)",
        "f₃: Left leaflet (p = 0.07)",
        "f₄: Right leaflet (p = 0.07)",
    )


def get_fern_preset(preset: str = "classic") -> FernIFS:
    """Return classic Barnsley Fern or botanical mutant IFS parameter sets."""
    key = preset.lower().strip()

    if key == "classic":
        return FernIFS(
            name="Classic Barnsley Fern (Black Spleenwort)",
            matrices=np.array([
                [[0.00, 0.00], [0.00, 0.16]],
                [[0.85, 0.04], [-0.04, 0.85]],
                [[0.20, -0.26], [0.23, 0.22]],
                [[-0.15, 0.28], [0.26, 0.24]],
            ], dtype=np.float64),
            offsets=np.array([
                [0.00, 0.00],
                [0.00, 1.60],
                [0.00, 1.60],
                [0.00, 0.44],
            ], dtype=np.float64),
            probabilities=np.array([0.01, 0.85, 0.07, 0.07], dtype=np.float64),
        )

    if key == "cyclosorus":
        return FernIFS(
            name="Cyclosorus Fern Variant",
            matrices=np.array([
                [[0.00, 0.00], [0.00, 0.25]],
                [[0.95, 0.005], [-0.005, 0.93]],
                [[0.035, -0.20], [0.16, 0.04]],
                [[-0.04, 0.20], [0.16, 0.04]],
            ], dtype=np.float64),
            offsets=np.array([
                [0.00, -0.40],
                [-0.002, 0.50],
                [-0.09, 0.02],
                [0.083, 0.12],
            ], dtype=np.float64),
            probabilities=np.array([0.02, 0.84, 0.07, 0.07], dtype=np.float64),
            labels=(
                "f₁: Stem (p = 0.02)",
                "f₂: Successive leaflets (p = 0.84)",
                "f₃: Left leaflet (p = 0.07)",
                "f₄: Right leaflet (p = 0.07)",
            ),
        )

    if key == "thelypteridaceae":
        return FernIFS(
            name="Thelypteridaceae Fern Variant",
            matrices=np.array([
                [[0.00, 0.00], [0.00, 0.25]],
                [[0.95, 0.005], [-0.005, 0.93]],
                [[0.035, -0.20], [0.16, 0.04]],
                [[-0.04, 0.20], [0.16, 0.04]],
            ], dtype=np.float64),
            offsets=np.array([
                [0.00, -0.40],
                [-0.002, 0.50],
                [-0.09, 0.02],
                [0.083, 0.12],
            ], dtype=np.float64),
            probabilities=np.array([0.02, 0.84, 0.07, 0.07], dtype=np.float64),
        )

    if key == "fishbone":
        return FernIFS(
            name="Fishbone Fern Variant",
            matrices=np.array([
                [[0.00, 0.00], [0.00, 0.25]],
                [[0.95, 0.002], [-0.002, 0.93]],
                [[0.035, -0.11], [0.27, 0.01]],
                [[-0.04, 0.11], [0.27, 0.01]],
            ], dtype=np.float64),
            offsets=np.array([
                [0.00, -0.40],
                [-0.002, 0.50],
                [-0.05, 0.005],
                [0.047, 0.06],
            ], dtype=np.float64),
            probabilities=np.array([0.02, 0.84, 0.07, 0.07], dtype=np.float64),
            labels=(
                "f₁: Stem (p = 0.02)",
                "f₂: Successive leaflets (p = 0.84)",
                "f₃: Left leaflet (p = 0.07)",
                "f₄: Right leaflet (p = 0.07)",
            ),
        )

    raise ValueError(f"Unknown fern preset '{preset}'. Choose 'classic', 'cyclosorus', or 'fishbone'.")


def generate_barnsley_fern(
    num_points: int = 300_000,
    preset: str = "classic",
    seed: int = 42,
    burn_in: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Barnsley Fern coordinates via the Chaos Game algorithm.

    Parameters
    ----------
    num_points : int, default=300_000
        Number of fractal points to generate after burn-in.
    preset : str, default="classic"
        IFS parameter preset ("classic", "cyclosorus", "fishbone").
    seed : int, default=42
        Random seed for deterministic reproducibility.
    burn_in : int, default=20
        Initial transient iterations discarded so all saved points lie on the attractor.

    Returns
    -------
    xs, ys, transform_ids : tuple of np.ndarray
        Arrays of shape (num_points,) containing x-coordinates, y-coordinates,
        and the index (0..3) of the affine map that produced each point.
    """
    if num_points < 100:
        raise ValueError("num_points must be at least 100.")

    ifs = get_fern_preset(preset)
    if not np.isclose(np.sum(ifs.probabilities), 1.0, atol=1e-9):
        raise ValueError("IFS probabilities must sum to 1.0.")

    rng = np.random.default_rng(seed)
    total_steps = num_points + burn_in

    # Pre-sample all transformation indices in one vectorized NumPy call
    u = rng.random(total_steps)
    cdf = np.cumsum(ifs.probabilities)
    choices = np.searchsorted(cdf, u)

    a = ifs.matrices[:, 0, 0]
    b = ifs.matrices[:, 0, 1]
    c = ifs.matrices[:, 1, 0]
    d = ifs.matrices[:, 1, 1]
    e = ifs.offsets[:, 0]
    f = ifs.offsets[:, 1]

    xs = np.empty(num_points, dtype=np.float64)
    ys = np.empty(num_points, dtype=np.float64)

    x, y = 0.0, 0.0
    for step in range(total_steps):
        k = choices[step]
        x_next = a[k] * x + b[k] * y + e[k]
        y_next = c[k] * x + d[k] * y + f[k]
        x, y = x_next, y_next
        if step >= burn_in:
            idx = step - burn_in
            xs[idx] = x
            ys[idx] = y

    return xs, ys, choices[burn_in:]


def render_highres_fern(
    xs: np.ndarray,
    ys: np.ndarray,
    output_path: Path,
    title: str = "Barnsley Fern Fractal",
    dpi: int = 300,
) -> None:
    """Render a high-resolution botanical Barnsley Fern on a clean dark canvas."""
    fig, ax = plt.subplots(figsize=(6.8, 9.6), dpi=dpi)
    fig.patch.set_facecolor("#0B1215")
    ax.set_facecolor("#0B1215")

    # Color gradient by vertical coordinate for organic botanical depth
    y_norm = (ys - ys.min()) / max(ys.max() - ys.min(), 1e-9)
    ax.scatter(
        xs,
        ys,
        c=y_norm,
        cmap="YlGn",
        s=0.18,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )

    ax.set_title(
        f"{title}\n(N = {xs.size:,} Points • Affine Iterated Function System)",
        color="#ECFDF5",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def render_transform_decomposition(
    xs: np.ndarray,
    ys: np.ndarray,
    transform_ids: np.ndarray,
    output_path: Path,
    dpi: int = 240,
) -> None:
    """
    Render a 2-panel mathematical figure:
      Left:  Classic Barnsley Fern color-coded by affine map (f1, f2, f3, f4).
      Right: Cyclosorus botanical variant showing parameter sensitivity of IFS.
    """
    ifs_classic = get_fern_preset("classic")
    cx, cy, _ = generate_barnsley_fern(num_points=200_000, preset="cyclosorus", seed=42)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.8), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Color-coded affine transformation decomposition
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    palette = ["#92400E", "#16A34A", "#2563EB", "#DC2626"]
    for k in range(4):
        mask = transform_ids == k
        ax.scatter(
            xs[mask],
            ys[mask],
            s=0.25 if k > 0 else 1.2,
            color=palette[k],
            alpha=0.85,
            linewidths=0,
            label=ifs_classic.labels[k],
            rasterized=True,
        )
    ax.set_title("Affine Transformation Decomposition (Classic Fern)", fontweight="bold", fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    leg = ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5, markerscale=12)
    for handle in leg.legend_handles:
        handle.set_alpha(1.0)

    # Panel 2: Cyclosorus variant
    ax2 = axes[1]
    ax2.set_facecolor("#F8FAFC")
    cy_norm = (cy - cy.min()) / max(cy.max() - cy.min(), 1e-9)
    ax2.scatter(cx, cy, c=cy_norm, cmap="viridis", s=0.22, alpha=0.85, linewidths=0, rasterized=True)
    ax2.set_title("Botanical IFS Variant — Cyclosorus Fern (N = 200,000)", fontweight="bold", fontsize=11)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")

    fig.suptitle(
        "Barnsley Fern — Iterated Function System (IFS) Structure & Botanical Variant",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def summary_report(xs: np.ndarray, ys: np.ndarray, transform_ids: np.ndarray, preset: str) -> Dict[str, object]:
    """Compute empirical transformation frequencies and bounding box statistics."""
    ifs = get_fern_preset(preset)
    counts = np.bincount(transform_ids, minlength=4)
    empirical_probs = counts / xs.size
    return {
        "preset": ifs.name,
        "points": int(xs.size),
        "x_range": (float(xs.min()), float(xs.max())),
        "y_range": (float(ys.min()), float(ys.max())),
        "empirical_probabilities": empirical_probs.tolist(),
        "theoretical_probabilities": ifs.probabilities.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-resolution Barnsley Fern fractal visualizations.")
    parser.add_argument("--points", type=int, default=400_000, help="Number of fractal points to generate.")
    parser.add_argument("--preset", type=str, default="classic", choices=["classic", "cyclosorus", "fishbone"])
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--dpi", type=int, default=300, help="Output image resolution in DPI.")
    args = parser.parse_args()

    out_dir = Path(__file__).parent / "outputs"
    xs, ys, tids = generate_barnsley_fern(num_points=args.points, preset=args.preset, seed=args.seed)
    stats = summary_report(xs, ys, tids, args.preset)

    print("=" * 66)
    print(f"BARNSLEY FERN FRACTAL — {stats['preset']}")
    print("=" * 66)
    print(f"Points Generated : {stats['points']:,}")
    print(f"X Bounding Box   : [{stats['x_range'][0]:.3f}, {stats['x_range'][1]:.3f}]")
    print(f"Y Bounding Box   : [{stats['y_range'][0]:.3f}, {stats['y_range'][1]:.3f}]")
    print("\nAffine Map Probabilities (Theoretical vs. Empirical):")
    for idx, (tp, ep) in enumerate(zip(stats["theoretical_probabilities"], stats["empirical_probabilities"]), 1):
        print(f"  f{idx}: theoretical = {tp:.4f} | empirical = {ep:.4f}")

    highres_path = out_dir / "barnsley_fern_highres.png"
    decomp_path = out_dir / "barnsley_fern_decomposition.png"
    render_highres_fern(xs, ys, highres_path, title=stats["preset"], dpi=args.dpi)
    render_transform_decomposition(xs, ys, tids, decomp_path)
    print(f"\nSaved high-res fractal      : {highres_path}")
    print(f"Saved decomposition gallery : {decomp_path}")


if __name__ == "__main__":
    main()
