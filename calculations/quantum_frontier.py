#!/usr/bin/env python3
"""Quantum/classical boundary: an explicitly conditional discrimination example.

All curves are calculations in dimensionless units, not experimental data.
The CSL-shaped channel and a Gaussian compound-Poisson kick channel coincide.
The three-point contrast rejects a quadratic background, not all environmental noise.

Run: python3 quantum_frontier.py
Dependencies: numpy, scipy, matplotlib.
"""

from pathlib import Path
import csv
import json

import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def spatial_kernel(d_over_rc):
    """1-exp(-d²/4r_C²); compact object and narrow branch approximations."""
    d = np.asarray(d_over_rc, dtype=float)
    return -np.expm1(-d * d / 4.0)


def apparent_rate(d_over_rc, amplitude=1.0, offset=0.08, quadratic=0.03):
    """Apparent measured rate; offset is a measurement nuisance, not Γ(0)."""
    d = np.asarray(d_over_rc, dtype=float)
    return offset + quadratic * d * d + amplitude * spatial_kernel(d)


def curvature_contrast(d0_over_rc, amplitude=1.0):
    """Closed form for rates at d0, sqrt(2)*d0, sqrt(3)*d0."""
    u = np.asarray(d0_over_rc, dtype=float) ** 2 / 4.0
    return -amplitude * np.exp(-u) * (-np.expm1(-u)) ** 2


def kick_characteristic_by_quadrature(d_over_rc):
    """Independent integral: r_C=ħ=1, P(q)=exp(-q²)/sqrt(pi)."""
    f = lambda q: np.exp(-q * q) * np.cos(q * d_over_rc) / np.sqrt(np.pi)
    return quad(f, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11)[0]


def verify():
    d0 = 2.0 * np.sqrt(np.log(3.0))
    weights = np.array([1.0, -2.0, 1.0])
    ds = d0 * np.sqrt(np.arange(1.0, 4.0))
    rates = apparent_rate(ds)
    contrast_direct = float(weights @ rates)
    contrast_closed = float(curvature_contrast(d0))
    assert np.isclose(contrast_direct, -4.0 / 27.0, rtol=0, atol=1e-13)
    assert np.isclose(contrast_direct, contrast_closed, rtol=0, atol=1e-13)
    # Regression control: a 1e-7 error must fail the advertised absolute tolerance.
    assert not np.isclose(contrast_direct + 1e-7, contrast_closed, rtol=0, atol=1e-13)
    assert np.isclose(weights @ (0.08 + 0.03 * ds ** 2), 0.0, rtol=0, atol=1e-13)
    errors = []
    for separation in (0.0, 0.7, 1.6, 2.5, 3.7, 5.0):
        characteristic = kick_characteristic_by_quadrature(separation)
        expected = np.exp(-separation ** 2 / 4.0)
        errors.append(abs(characteristic - expected))
    assert max(errors) < 1e-10
    # Equal CSL and kick amplitudes have exactly the same design-matrix column.
    grid = np.linspace(0.5, 5.0, 40)
    f = spatial_kernel(grid)
    design = np.column_stack([np.ones_like(grid), grid ** 2, f, f])
    rank = int(np.linalg.matrix_rank(design))
    assert rank == 3  # 4 parameters; only A_CSL + A_kick can be identified.
    # A neglected quartic background produces a nonzero contrast too.
    quartic = 0.001
    q_quartic = float(weights @ (quartic * ds ** 4))
    assert np.isclose(q_quartic, 2.0 * quartic * d0 ** 4, rtol=0, atol=1e-12)
    return {
        "data_status": "Analytical and numerical toy calculation; no experimental data",
        "d0_over_rC_at_maximum_absolute_contrast": float(d0),
        "three_separations_over_rC": ds.tolist(),
        "apparent_rates_arbitrary_units": rates.tolist(),
        "contrast_over_amplitude": contrast_direct,
        "maximum_absolute_contrast_over_amplitude": 4.0 / 27.0,
        "equal_independent_rate_error_multiplier": float(np.sqrt(6.0)),
        "maximum_quadrature_error": float(max(errors)),
        "design_matrix_columns": 4,
        "design_matrix_rank": rank,
        "quartic_nuisance_contrast": q_quartic,
        "interpretation": "Curvature rejects a specified quadratic nuisance model. It does not identify objective collapse."
    }


def make_figure(output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#334155", "xtick.color": "#475569",
        "ytick.color": "#475569", "axes.edgecolor": "#a5b4c2",
        "figure.facecolor": "white", "axes.facecolor": "#fbfcfe"
    })
    fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.65))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.22, top=0.77, wspace=0.27)
    fig.text(0.065, 0.94, "Граница квантового и классического", fontsize=21, weight="bold", color="#14283f")
    fig.text(0.065, 0.885, "Первый расчёт: полезный контраст и предел его интерпретации", fontsize=12.5, color="#53657a")
    d = np.linspace(0.0, 5.2, 500)
    base = 0.08 + 0.03 * d ** 2
    rate = apparent_rate(d)
    ax[0].plot(d, base, color="#8492a6", lw=2.0, label="Общий сдвиг + квадратичный фон")
    ax[0].plot(d, rate, color="#e77932", lw=4.0, alpha=0.9, label="Фон + добавка типа CSL")
    ax[0].plot(d, rate, color="#195b8d", lw=1.9, ls=(0, (5, 4)), label="Фон + обычные случайные толчки")
    d0 = 2.0 * np.sqrt(np.log(3.0))
    sample_d = d0 * np.sqrt(np.arange(1.0, 4.0))
    sample_y = apparent_rate(sample_d)
    ax[0].scatter(sample_d, sample_y, color="#18374f", s=40, zorder=6)
    for i, (x, y) in enumerate(zip(sample_d, sample_y), 1):
        ax[0].annotate(str(i), (x, y), xytext=(0, 10), textcoords="offset points", ha="center", weight="bold", color="#18374f")
    ax[0].set(xlabel=r"Разделение ветвей $d/r_C$", ylabel="Оценка скорости потери контраста, усл. ед.", xlim=(0, 5.2), ylim=(0, 1.95))
    ax[0].set_title("А. Разные механизмы дают одну кривую", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax[0].legend(loc="upper left", frameon=False, fontsize=9)
    scan = np.linspace(0.0, 5.5, 500)
    q = curvature_contrast(scan)
    ax[1].axhline(0, color="#8492a6", lw=1.4, label="Только квадратичный фон")
    ax[1].plot(scan, q, color="#195b8d", lw=2.7, label="Оба насыщаемых механизма")
    ax[1].fill_between(scan, q, 0, color="#195b8d", alpha=0.07)
    ax[1].scatter([d0], [-4.0 / 27.0], s=55, color="#e77932", zorder=4)
    ax[1].annotate("Максимум |Q|/A = 4/27 ≈ 0,148\nпри d₀/rC ≈ 2,096", (d0, -4 / 27), xytext=(3.0, -0.140), arrowprops={"arrowstyle": "-", "color": "#64748b"}, fontsize=10, color="#334155")
    ax[1].set(xlabel=r"Базовое разделение $d_0/r_C$", ylabel=r"Контраст $Q/A$", xlim=(0, 5.5), ylim=(-0.175, 0.035))
    ax[1].set_title("Б. Три измерения сокращают выбранный фон", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax[1].legend(loc="upper right", frameon=False, fontsize=9)
    for a in ax:
        a.grid(alpha=0.17)
    fig.text(0.065, 0.105, "Q = Γ(d₀) − 2Γ(√2 d₀) + Γ(√3 d₀). Ненулевой Q показывает кривизну зависимости от d².", fontsize=11, color="#253a50")
    fig.text(0.065, 0.055, "Модельные кривые, не данные эксперимента. Максимум контраста не обязательно даёт лучшую статистическую точность.", fontsize=9.7, color="#657589")
    fig.savefig(output / "quantum_boundary.png", dpi=180)
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    results = verify()
    (output / "calculation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figure(output)
    ds = np.linspace(0.0, 5.5, 221)
    with (output / "model_curves.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["d_over_rC", "quadratic_background", "background_plus_CSL", "background_plus_Gaussian_kicks", "three_point_contrast_over_A"])
        for d in ds:
            value = float(apparent_rate(d))
            writer.writerow([float(d), float(0.08 + 0.03 * d * d), value, value, float(curvature_contrast(d))])
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
