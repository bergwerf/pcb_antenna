"""
RF & Microwave analytical design formulas for multi-GHz PCB trace antennas.

References:
- Hammerstad & Jensen (1980), "Accurate Models for Microstrip Computer-Aided Design"
- Kirschning & Jansen (1982), "Accurate Model for Effective Dielectric Constant of Microstrip"
- Wadell (1991), "Transmission Line Design Handbook" (CPWG conformal mapping)
- Balanis (2016), "Antenna Theory: Analysis and Design", 4th Ed.
- Douville & James (1978), "Experimental Study of Symmetric Microstrip Bends"
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk

C0 = 299792458.0
MU0 = 4.0 * np.pi * 1e-7
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0  # 376.730313668 Ohm


def microstrip_hj(w_mm: float, h_mm: float, er: float, f_ghz: float = 0.0) -> tuple[float, float]:
    """Hammerstad-Jensen quasi-static microstrip Z0 and eps_eff, with optional
    Kirschning-Jansen frequency dispersion (f_ghz > 0).
    Returns (Z0_ohm, eps_eff).
    """
    u = w_mm / h_mm
    a = 1.0 + (1.0 / 49.0) * np.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) + (1.0 / 18.7) * np.log(1.0 + (u / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    ee0 = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u) ** (-a * b)

    f_u = 6.0 + (2.0 * np.pi - 6.0) * np.exp(-((30.666 / u) ** 0.7528))
    z0_air = (ETA0 / (2.0 * np.pi)) * np.log(f_u / u + np.sqrt(1.0 + (2.0 / u) ** 2))
    z0 = z0_air / np.sqrt(ee0)

    ee = ee0
    if f_ghz > 0.0:
        # Kirschning-Jansen dispersion for eps_eff(f)
        fh = f_ghz * h_mm * 0.1  # GHz * cm
        p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.157 * fh) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
        p2 = 0.33622 * (1.0 - np.exp(-0.03442 * er))
        p3 = 0.0363 * np.exp(-4.6 * u) * (1.0 - np.exp(-((fh / 3.87) ** 4.97)))
        p4 = 1.0 + 2.751 * (1.0 - np.exp(-((er / 15.916) ** 8)))
        pf = p1 * p2 * ((0.1844 + p3 * p4) * 10.0 * fh) ** 1.5763
        ee = er - (er - ee0) / (1.0 + pf)
        z0 = z0_air / np.sqrt(ee)
    return float(z0), float(ee)


def microstrip_width_for_z0(z0_target: float, h_mm: float, er: float, f_ghz: float = 0.0) -> float:
    """Solve for microstrip trace width (mm) giving target Z0 (Ohm)."""
    return float(brentq(lambda w: microstrip_hj(w, h_mm, er, f_ghz)[0] - z0_target, 0.05 * h_mm, 20.0 * h_mm))


def cpwg_impedance(w_mm: float, g_mm: float, h_mm: float, er: float) -> tuple[float, float]:
    """Grounded Coplanar Waveguide (CPWG) Z0 and eps_eff via exact conformal mapping
    (Wadell / Simons).
    w_mm: center trace width, g_mm: slot gap to top coplanar GND, h_mm: substrate thickness.
    """
    a = w_mm
    b = w_mm + 2.0 * g_mm
    k0 = a / b
    k0p = np.sqrt(1.0 - k0 * k0)

    k1 = np.tanh(np.pi * a / (4.0 * h_mm)) / np.tanh(np.pi * b / (4.0 * h_mm))
    k1p = np.sqrt(1.0 - k1 * k1)

    r0 = ellipk(k0 * k0) / ellipk(k0p * k0p)
    r1 = ellipk(k1 * k1) / ellipk(k1p * k1p)

    eps_eff = (1.0 + er * (r1 / r0)) / (1.0 + r1 / r0)
    z0 = (60.0 * np.pi / np.sqrt(eps_eff)) / (r0 + r1)
    return float(z0), float(eps_eff)


def cpwg_width_for_z0(z0_target: float, g_mm: float, h_mm: float, er: float) -> float:
    """Solve for CPWG trace width (mm) given gap g_mm, height h_mm, and target Z0."""
    return float(brentq(lambda w: cpwg_impedance(w, g_mm, h_mm, er)[0] - z0_target, 0.05, 15.0 * h_mm))


def douville_james_miter_pct(w_mm: float, h_mm: float) -> float:
    """Optimal 90-degree microstrip miter percentage M = 52 + 65 * exp(-1.35 * W/h)."""
    return float(52.0 + 65.0 * np.exp(-1.35 * (w_mm / h_mm)))


def patch_initial_dimensions(f0_ghz: float, h_mm: float, er: float, z0_feed: float = 50.0) -> dict:
    """Balanis transmission-line model initial synthesis for a rectangular microstrip patch."""
    f0 = f0_ghz * 1e9
    h = h_mm * 1e-3
    w = (C0 / (2.0 * f0)) * np.sqrt(2.0 / (er + 1.0))
    ee = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / np.sqrt(1.0 + 12.0 * h / w)
    dl = h * 0.412 * ((ee + 0.3) * (w / h + 0.264)) / ((ee - 0.258) * (w / h + 0.8))
    l_eff = C0 / (2.0 * f0 * np.sqrt(ee))
    length = l_eff - 2.0 * dl

    # Edge input resistance estimate (Balanis eq. 14-12 / 14-17)
    lam0 = C0 / f0
    g1 = (w / (120.0 * lam0)) * (1.0 - (1.0 / 24.0) * (2.0 * np.pi * h / lam0) ** 2)
    r_edge = 1.0 / (2.0 * g1)
    cos2_val = np.clip(z0_feed / r_edge, 0.0, 1.0)
    y0_inset = (length / np.pi) * np.arccos(np.sqrt(cos2_val))

    return {
        "W_mm": w * 1e3,
        "L_mm": length * 1e3,
        "dL_mm": dl * 1e3,
        "eps_eff": ee,
        "R_edge_ohm": r_edge,
        "y0_inset_mm": y0_inset * 1e3,
        "lambda_g_mm": (C0 / (f0 * np.sqrt(ee))) * 1e3,
    }


def dielectric_sigma(f0_ghz: float, er: float, tan_d: float) -> float:
    """Effective bulk conductivity sigma_d (S/m) for loss tangent tan_d at f0_ghz."""
    return float(2.0 * np.pi * (f0_ghz * 1e9) * EPS0 * er * tan_d)


def write_touchstone_s1p(filepath: str, freqs_ghz: np.ndarray, s11: np.ndarray, z0: float = 50.0, comment: str = "") -> None:
    """Write standard IEEE/EIA Touchstone v1.0 .s1p file (GHz, S, RI)."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("! Touchstone 1-port S-parameter file generated by 3D FDTD EM Solver\n")
        if comment:
            for line in comment.strip().splitlines():
                f.write(f"! {line}\n")
        f.write(f"# GHz S RI R {z0:.1f}\n")
        f.write("! Freq(GHz)      Re(S11)         Im(S11)\n")
        for fg, s in zip(freqs_ghz, s11):
            f.write(f"{fg:12.6f}  {s.real:14.8f}  {s.imag:14.8f}\n")


def plot_smith_grid(ax, z0: float = 50.0, show_vswr2: bool = True) -> None:
    """Draw a crisp publication-quality Smith chart grid on a Matplotlib Axes."""
    t = np.linspace(0, 2 * np.pi, 400)
    # Unit circle
    ax.plot(np.cos(t), np.sin(t), color="#222222", lw=1.3, zorder=1)
    # Real axis
    ax.plot([-1, 1], [0, 0], color="#888888", lw=0.7, zorder=1)

    # Constant resistance circles r
    for r in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cx = r / (r + 1.0)
        rad = 1.0 / (r + 1.0)
        lw = 0.9 if r == 1.0 else 0.55
        col = "#666666" if r == 1.0 else "#bbbbbb"
        ax.plot(cx + rad * np.cos(t), rad * np.sin(t), color=col, lw=lw, zorder=1)
        ax.text(cx - rad + 0.02, 0.025, f"{int(r*z0) if r*z0 >= 1 else r*z0:.0f}Ω",
                fontsize=6.5, color="#555555", ha="left", va="bottom")

    # Constant reactance arcs x
    for x in [0.2, 0.5, 1.0, 2.0, 5.0]:
        for sgn in (+1.0, -1.0):
            xv = sgn * x
            # Parametric gamma = (r + jx - 1)/(r + jx + 1) for r in [0, inf)
            rr = np.geomspace(1e-4, 200.0, 300)
            z = rr + 1j * xv
            g = (z - 1.0) / (z + 1.0)
            col = "#bbbbbb"
            ax.plot(g.real, g.imag, color=col, lw=0.55, zorder=1)
            # Label near boundary (r=0)
            g0 = (1j * xv - 1.0) / (1j * xv + 1.0)
            lbl = f"{'+' if sgn > 0 else '-'}j{x*z0:.0f}"
            ax.text(g0.real * 1.07, g0.imag * 1.07, lbl, fontsize=6.5,
                    color="#555555", ha="center", va="center")

    if show_vswr2:
        # VSWR = 2.0 => |Gamma| = 1/3 (-9.54 dB)
        r2 = 1.0 / 3.0
        ax.plot(r2 * np.cos(t), r2 * np.sin(t), color="#d97706", lw=0.9, ls="--",
                label="VSWR = 2:1", zorder=2)

    ax.set_aspect("equal", "box")
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.axis("off")
