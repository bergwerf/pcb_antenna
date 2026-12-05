"""
Design, 3D FDTD EM Optimization, Tolerance Analysis, and Visualization for:
  Ontwerp 1: 2,45 GHz Planar Inverted-F PCB Trace Antenne (IFA)
  Substraat: Standaard 2-laags 1,6 mm FR-4 (er = 4,4, tan_d = 0,020, 1 oz Cu)
  Doelband : 2,400 - 2,485 GHz (ISM / Wi-Fi / BLE / Zigbee)
"""

from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rf_analytics import (
    C0, cpwg_width_for_z0, cpwg_impedance, dielectric_sigma,
    write_touchstone_s1p, plot_smith_grid,
)
from fdtd_wrapper import FDTDScene, build_graded_axis

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
IMG_DIR = os.path.join(ROOT, "docs", "images")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

# Fixed PCB geometry constants (mm)
BOARD_W = 50.0
BOARD_H = 32.0
GND_Y_TOP = 21.0       # Ground plane occupies y in [0, 21.0] mm; keepout y in [21.0, 32.0] mm
H_SUB = 1.6            # Standard 1.6 mm 2-layer FR-4
ER_NOM = 4.40
TAND_NOM = 0.020
CPWG_GAP = 0.35        # Practical 0.35 mm gap (JLCPCB/Eurocircuits friendly)
W_CPWG = round(cpwg_width_for_z0(50.0, CPWG_GAP, H_SUB, ER_NOM), 2)  # ~1.84 mm
W_TRACE = 1.60         # IFA trace width (mm)
X_SHORT = 11.0         # Shorting stub left edge (mm)


def simulate_ifa(
    L_arm: float,
    D_tap: float,
    H_arm: float,
    er: float = ER_NOM,
    tan_d: float = TAND_NOM,
    fine: bool = False,
    with_ntff: bool = False,
) -> dict:
    """Build and simulate the complete 50x32 mm 2.45 GHz IFA PCB in 3D FDTD."""
    x_s0 = X_SHORT
    x_s1 = x_s0 + W_TRACE
    x_f0 = x_s0 + D_tap
    x_f1 = x_f0 + W_TRACE
    x_fc = 0.5 * (x_f0 + x_f1)
    x_tip = x_s0 + L_arm

    # 50-ohm CPWG trace aligned with feed arm center x_fc
    x_cp0 = x_fc - 0.5 * W_CPWG
    x_cp1 = x_fc + 0.5 * W_CPWG
    x_g0 = x_cp0 - CPWG_GAP
    x_g1 = x_cp1 + CPWG_GAP

    y_arm0 = GND_Y_TOP + H_arm - W_TRACE
    y_arm1 = GND_Y_TOP + H_arm
    y_port = 4.0  # Lumped port location inside board (SMA launch plane)

    d_xy = 0.65 if fine else 0.90
    d_coarse = 4.0 if fine else 5.0
    pad_xy = 26.0 if fine else 22.0
    pad_z = 26.0 if fine else 22.0
    nz_sub = 4 if fine else 3

    x_anchors = [0.0, x_s0, x_s1, x_g0, x_cp0, x_f0, x_f1, x_cp1, x_g1, x_tip, BOARD_W]
    y_anchors = [0.0, y_port, GND_Y_TOP, y_arm0, y_arm1, BOARD_H]
    z_anchors = [0.0, H_SUB]

    x_nodes = build_graded_axis(x_anchors, d_fine_mm=d_xy, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_xy, pad_hi_mm=pad_xy, n_pml=8, min_gap_mm=0.12)
    y_nodes = build_graded_axis(y_anchors, d_fine_mm=d_xy, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_xy, pad_hi_mm=pad_xy, n_pml=8, min_gap_mm=0.12)
    z_nodes = build_graded_axis(z_anchors, d_fine_mm=H_SUB / nz_sub, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_z, pad_hi_mm=pad_z, n_pml=8, min_gap_mm=0.05)

    scene = FDTDScene(x_nodes, y_nodes, z_nodes, n_pml=8)

    # 1. Lossy FR-4 substrate across full 50x32 mm PCB
    sig_d = dielectric_sigma(2.45, er, tan_d)
    scene.add_dielectric_box(0.0, BOARD_W, 0.0, BOARD_H, 0.0, H_SUB, er=er, sigma=sig_d)

    # 2. Bottom ground plane (B.Cu, z=0) in y in [0, GND_Y_TOP]
    scene.add_pec_sheet_z(0.0, BOARD_W, 0.0, GND_Y_TOP, 0.0)

    # 3. Top coplanar ground plane (F.Cu, z=H_SUB) split left and right of CPWG channel
    scene.add_pec_sheet_z(0.0, x_g0, 0.0, GND_Y_TOP, H_SUB)
    scene.add_pec_sheet_z(x_g1, BOARD_W, 0.0, GND_Y_TOP, H_SUB)

    # 4. Via stitching connecting top & bottom ground along GND edge and CPWG fence
    for xv in np.arange(2.0, BOARD_W - 1.5, 3.0):
        if xv < x_g0 - 0.6 or xv > x_g1 + 0.6:
            scene.add_pec_via_z(xv, GND_Y_TOP - 0.8, 0.0, H_SUB)
    for yv in np.arange(3.0, GND_Y_TOP - 1.0, 2.5):
        scene.add_pec_via_z(x_g0 - 0.9, yv, 0.0, H_SUB)
        scene.add_pec_via_z(x_g1 + 0.9, yv, 0.0, H_SUB)

    # 5. 50-ohm CPWG feedline from port (y_port) to ground edge (GND_Y_TOP)
    scene.add_pec_sheet_z(x_cp0, x_cp1, y_port, GND_Y_TOP, H_SUB)

    # 6. IFA radiator traces on top copper (F.Cu, z=H_SUB)
    # Shorting stub from GND_Y_TOP to y_arm1
    scene.add_pec_sheet_z(x_s0, x_s1, GND_Y_TOP, y_arm1, H_SUB)
    # Shorting via directly at base of shorting stub to bottom GND
    scene.add_pec_via_z(0.5 * (x_s0 + x_s1), GND_Y_TOP - 0.5, 0.0, H_SUB)
    # Feed stub from GND_Y_TOP to y_arm1
    scene.add_pec_sheet_z(x_f0, x_f1, GND_Y_TOP, y_arm1, H_SUB)
    # Horizontal radiating arm from x_s0 to x_tip
    scene.add_pec_sheet_z(x_s0, x_tip, y_arm0, y_arm1, H_SUB)

    # 7. 50-ohm vertical lumped port at y = y_port across CPWG trace width
    scene.set_lumped_port_z(x_cp0, x_cp1, y_port, y_port, 0.0, H_SUB, rs=50.0, f0_ghz=0.0, f_max_ghz=5.0)

    freqs_ghz = np.linspace(1.5, 3.5, 401)
    if with_ntff:
        n_th, n_ph = 37, 72
        th_1d = np.linspace(0.0, np.pi, n_th)
        ph_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
        TH, PH = np.meshgrid(th_1d, ph_1d, indexing="ij")
        res = scene.run(
            n_steps=9000,
            energy_stop_db=-45.0,
            f_eval_ghz=freqs_ghz,
            ntff_freqs_ghz=[2.445],
            ff_theta=TH.ravel(),
            ff_phi=PH.ravel(),
            hbox_margin=3,
            slice_z_cu_mm=H_SUB,
        )
        res["th_1d"] = th_1d
        res["ph_1d"] = ph_1d
    else:
        res = scene.run(
            n_steps=6500,
            energy_stop_db=-40.0,
            f_eval_ghz=freqs_ghz,
        )

    res["params"] = {
        "L_arm_mm": float(L_arm),
        "D_tap_mm": float(D_tap),
        "H_arm_mm": float(H_arm),
        "W_trace_mm": float(W_TRACE),
        "W_cpwg_mm": float(W_CPWG),
        "CPWG_gap_mm": float(CPWG_GAP),
        "X_short_mm": float(X_SHORT),
        "GND_y_top_mm": float(GND_Y_TOP),
        "board_w_mm": float(BOARD_W),
        "board_h_mm": float(BOARD_H),
        "h_sub_mm": float(H_SUB),
        "er": float(er),
        "tan_d": float(tan_d),
    }
    return res


def extract_metrics(res: dict, f_lo: float = 2.40, f_hi: float = 2.485) -> dict:
    f = res["freqs_ghz"]
    s11_db = res["S11_db"]
    # Resonance minimum between 1.8 and 3.2 GHz
    mask_search = (f >= 1.8) & (f <= 3.2)
    idx_min = np.where(mask_search)[0][np.argmin(s11_db[mask_search])]
    f_res = float(f[idx_min])
    s11_min = float(s11_db[idx_min])
    # ISM band metrics
    mask_band = (f >= f_lo) & (f <= f_hi)
    worst_band_s11 = float(np.max(s11_db[mask_band]))
    # -10 dB bandwidth around resonance
    below10 = np.where(s11_db <= -10.0)[0]
    bw_mhz = 0.0
    f1_10, f2_10 = np.nan, np.nan
    if len(below10) > 1 and idx_min in below10:
        # contiguous segment containing idx_min
        i_l = idx_min
        while i_l > 0 and s11_db[i_l - 1] <= -10.0:
            i_l -= 1
        i_r = idx_min
        while i_r < len(f) - 1 and s11_db[i_r + 1] <= -10.0:
            i_r += 1
        f1_10, f2_10 = float(f[i_l]), float(f[i_r])
        bw_mhz = (f2_10 - f1_10) * 1e3
    idx_c = int(np.argmin(np.abs(f - 2.445)))
    return {
        "f_res_ghz": f_res,
        "s11_min_db": s11_min,
        "s11_center_db": float(s11_db[idx_c]),
        "worst_ism_s11_db": worst_band_s11,
        "vswr_center": float(res["VSWR"][idx_c]),
        "zin_center_re": float(res["Zin"][idx_c].real),
        "zin_center_im": float(res["Zin"][idx_c].imag),
        "bw_10db_mhz": float(bw_mhz),
        "f_low_10db_ghz": float(f1_10) if not np.isnan(f1_10) else None,
        "f_high_10db_ghz": float(f2_10) if not np.isnan(f2_10) else None,
    }


def make_ifa_plots(res_init: dict, res_opt: dict, res_er_lo: dict, res_er_hi: dict, m_init: dict, m_opt: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })
    p = res_opt["params"]

    # -------------------------------------------------------------------------
    # Figure 1: Dimensioned PCB Layout & Stackup Drawing
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(12.5, 5.4), dpi=180)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.22, left=0.06, right=0.97, top=0.87, bottom=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.grid(False)

    # FR-4 board background
    ax.add_patch(Rectangle((0, 0), BOARD_W, BOARD_H, fc="#166534", ec="#052e16", lw=1.8, alpha=0.88, label="FR-4 substraat (1,6 mm)"))
    # Bottom GND outline (hatched)
    ax.add_patch(Rectangle((0, 0), BOARD_W, GND_Y_TOP, fc="#065f46", ec="#10b981", lw=1.0, hatch="///", alpha=0.35))
    # Top coplanar GND + IFA traces (copper gold)
    x_s0, x_s1 = p["X_short_mm"], p["X_short_mm"] + p["W_trace_mm"]
    x_f0, x_f1 = x_s0 + p["D_tap_mm"], x_s0 + p["D_tap_mm"] + p["W_trace_mm"]
    x_fc = 0.5 * (x_f0 + x_f1)
    x_cp0, x_cp1 = x_fc - 0.5 * p["W_cpwg_mm"], x_fc + 0.5 * p["W_cpwg_mm"]
    x_g0, x_g1 = x_cp0 - p["CPWG_gap_mm"], x_cp1 + p["CPWG_gap_mm"]
    y_arm0 = GND_Y_TOP + p["H_arm_mm"] - p["W_trace_mm"]
    y_arm1 = GND_Y_TOP + p["H_arm_mm"]
    x_tip = x_s0 + p["L_arm_mm"]

    cu_col = "#d97706"
    cu_ec = "#78350f"
    ax.add_patch(Rectangle((0.3, 0.3), x_g0 - 0.3, GND_Y_TOP - 0.3, fc=cu_col, ec=cu_ec, lw=0.8, alpha=0.85, label="Bovenlaag koper (F.Cu, 35 µm)"))
    ax.add_patch(Rectangle((x_g1, 0.3), BOARD_W - 0.3 - x_g1, GND_Y_TOP - 0.3, fc=cu_col, ec=cu_ec, lw=0.8, alpha=0.85))
    # CPWG feedline
    ax.add_patch(Rectangle((x_cp0, 0.0), p["W_cpwg_mm"], GND_Y_TOP, fc="#f59e0b", ec=cu_ec, lw=0.9))
    # IFA traces
    ax.add_patch(Rectangle((x_s0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="#f59e0b", ec=cu_ec, lw=0.9))
    ax.add_patch(Rectangle((x_f0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="#f59e0b", ec=cu_ec, lw=0.9))
    ax.add_patch(Rectangle((x_s0, y_arm0), p["L_arm_mm"], p["W_trace_mm"], fc="#f59e0b", ec=cu_ec, lw=0.9))

    # Stitching vias
    vx, vy = [], []
    for xv in np.arange(2.0, BOARD_W - 1.5, 2.5):
        if xv < x_g0 - 0.6 or xv > x_g1 + 0.6:
            vx.append(xv); vy.append(GND_Y_TOP - 0.9)
    for yv in np.arange(2.5, GND_Y_TOP - 1.0, 2.2):
        vx.extend([x_g0 - 0.9, x_g1 + 0.9]); vy.extend([yv, yv])
    ax.scatter(vx, vy, s=14, fc="#fef3c7", ec="#78350f", lw=0.7, zorder=6, label="GND stitching vias (Ø0,3 mm)")

    # SMA edge connector footprint + 0402 pi-network indicator
    ax.add_patch(Rectangle((x_fc - 3.5, -3.5), 7.0, 3.5, fc="#9ca3af", ec="#1f2937", lw=1.1, clip_on=False))
    ax.text(x_fc, -1.8, "SMA 50 Ω", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111827")
    ax.add_patch(Rectangle((x_fc - 1.6, 13.5), 3.2, 4.5, fc="none", ec="#fef08a", lw=1.2, ls="--", zorder=7))
    ax.text(x_fc + 2.3, 15.8, "0402 π-netwerk\n(VNA-afregeling)", fontsize=7.5, color="#fef9c3", fontweight="bold")

    # Dimension arrows
    dim_kw = dict(arrowstyle="<->", color="#ffffff", lw=1.1)
    ax.annotate("", xy=(x_s0, y_arm1 + 1.5), xytext=(x_tip, y_arm1 + 1.5), arrowprops=dim_kw)
    ax.text(0.5 * (x_s0 + x_tip), y_arm1 + 2.0, f"L_arm = {p['L_arm_mm']:.2f} mm", color="white", ha="center", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(x_s0, GND_Y_TOP + 2.0), xytext=(x_f0, GND_Y_TOP + 2.0), arrowprops=dim_kw)
    ax.text(x_f1 + 0.8, GND_Y_TOP + 2.0, f"D_tap = {p['D_tap_mm']:.2f} mm", color="white", ha="left", va="center", fontsize=7.8, fontweight="bold")
    ax.annotate("", xy=(x_s0 - 1.8, GND_Y_TOP), xytext=(x_s0 - 1.8, y_arm1), arrowprops=dim_kw)
    ax.text(x_s0 - 2.4, GND_Y_TOP + 0.5 * p["H_arm_mm"], f"H = {p['H_arm_mm']:.2f} mm", color="white", ha="right", va="center", fontsize=8.0, fontweight="bold")
    ax.text(48.5, 25.5, "GND Keepout\n(geen koper op\nF.Cu en B.Cu)", color="#dcfce7", ha="right", va="center", fontsize=8.0, style="italic")
    ax.text(3.0, 9.0, "50 Ω CPWG\nW = {:.2f} mm\ng = {:.2f} mm".format(p["W_cpwg_mm"], p["CPWG_gap_mm"]),
            color="#fef9c3", fontsize=8.0, fontweight="bold", bbox=dict(fc="#052e16", ec="#f59e0b", alpha=0.8, boxstyle="round,pad=0.3"))

    ax.set_xlim(-2.0, BOARD_W + 2.0)
    ax.set_ylim(-5.0, BOARD_H + 3.0)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Bovenaanzicht PCB & kritische RF-maatvoering (50 × 32 mm)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # Panel 2: Stackup & Parameter Summary Table
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    z0_c, ee_c = cpwg_impedance(p["W_cpwg_mm"], p["CPWG_gap_mm"], H_SUB, ER_NOM)
    # Draw cross-section stackup diagram at top of panel 2
    ax2.text(0.5, 0.97, "2-laags FR-4 Stackup & Kernparameters", ha="center", va="top", fontsize=10.5, fontweight="bold")
    layers = [
        (0.84, 0.04, "#15803d", "Soldeermasker (~25 µm, keepout boven antenne)"),
        (0.79, 0.045, "#d97706", "F.Cu: 1 oz koper (35 µm) — Antenne + CPWG + GND"),
        (0.65, 0.135, "#84cc16", f"FR-4 Kern: h = 1,60 mm | εr = {ER_NOM:.2f} | tan δ = {TAND_NOM:.3f}"),
        (0.60, 0.045, "#d97706", "B.Cu: 1 oz koper (35 µm) — Massavlak (y ≤ 21 mm)"),
        (0.555, 0.04, "#15803d", "Soldeermasker (~25 µm)"),
    ]
    for yb, dh, col, lbl in layers:
        ax2.add_patch(Rectangle((0.03, yb), 0.94, dh, fc=col, ec="#1f2937", lw=0.8, alpha=0.88))
        ax2.text(0.50, yb + 0.5 * dh, lbl, ha="center", va="center", fontsize=7.8,
                 color="white" if col in ("#15803d", "#d97706") else "#111827", fontweight="bold")

    nt = res_opt["ntff"][0]
    rows = [
        ("Resonantiefrequentie f0", f"{m_opt['f_res_ghz']:.3f} GHz"),
        ("Reflectiedemping |S11| @ f0", f"{m_opt['s11_min_db']:.1f} dB"),
        ("Slechtste |S11| (2,40–2,485 GHz)", f"{m_opt['worst_ism_s11_db']:.1f} dB"),
        ("-10 dB Bandbreedte", f"{m_opt['bw_10db_mhz']:.0f} MHz ({m_opt['bw_10db_mhz']/24.45:.1f}%)"),
        ("Ingangsimpedantie @ 2,445 GHz", f"{m_opt['zin_center_re']:.1f} {m_opt['zin_center_im']:+.1f}j Ω"),
        ("CPWG 50 Ω lijn", f"W={p['W_cpwg_mm']:.2f} mm, g={p['CPWG_gap_mm']:.2f} mm ({z0_c:.1f} Ω)"),
        ("Stralingsefficiëntie η_rad", f"{nt['eta_rad']*100:.1f}% (FR-4 verlies incl.)"),
        ("Directiviteit / Gerealiseerde Gain", f"{nt['D_max_dbi']:.2f} dBi / {nt['G_real_max_dbi']:.2f} dBi"),
    ]
    y_t = 0.49
    for k, v in rows:
        ax2.text(0.03, y_t, k, fontsize=8.3, color="#374151", va="top")
        ax2.text(0.97, y_t, v, fontsize=8.3, color="#111827", fontweight="bold", ha="right", va="top")
        ax2.plot([0.03, 0.97], [y_t - 0.043, y_t - 0.043], color="#e5e7eb", lw=0.7)
        y_t -= 0.060

    fig.suptitle("Ontwerp 1 — 2,45 GHz Planar Inverted-F PCB Trace Antenne (IFA) op 1,6 mm FR-4",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "ifa_2g45_layout.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: S11 (Before/After + Tolerance Band), VSWR & Smith Chart
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(13.8, 4.9), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.05], wspace=0.28, left=0.06, right=0.97, top=0.83, bottom=0.14)

    f = res_opt["freqs_ghz"]
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(2.40, 2.485, color="#10b981", alpha=0.16, label="2,4 GHz ISM-band")
    ax1.plot(f, res_init["S11_db"], color="#9ca3af", lw=1.4, ls="--",
             label=f"Analytisch voorontwerp (f0={m_init['f_res_ghz']:.2f} GHz)")
    ax1.fill_between(f, np.minimum(res_er_lo["S11_db"], res_er_hi["S11_db"]),
                     np.maximum(res_er_lo["S11_db"], res_er_hi["S11_db"]),
                     color="#f59e0b", alpha=0.22, label="FR-4 εr ±5% tolerantieband")
    ax1.plot(f, res_er_lo["S11_db"], color="#d97706", lw=0.9, ls=":")
    ax1.plot(f, res_er_hi["S11_db"], color="#d97706", lw=0.9, ls=":")
    ax1.plot(f, res_opt["S11_db"], color="#1d4ed8", lw=2.1,
             label=f"EM-geoptimaliseerd (f0={m_opt['f_res_ghz']:.3f} GHz, {m_opt['s11_min_db']:.1f} dB)")
    ax1.axhline(-10.0, color="#dc2626", lw=1.0, ls="--", label="-10 dB limiet (VSWR 2:1)")
    ax1.set_xlim(1.8, 3.1)
    ax1.set_ylim(-35, 0)
    ax1.set_xlabel("Frequentie (GHz)")
    ax1.set_ylabel("|S11| (dB)")
    ax1.set_title("Reflectiecoëfficiënt |S11| (voor/na + εr ±5%)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.4, framealpha=0.93)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(2.40, 2.485, color="#10b981", alpha=0.16, label="ISM-band")
    ax2.plot(f, np.clip(res_opt["VSWR"], 1.0, 10.0), color="#1d4ed8", lw=2.0, label="VSWR (nominaal)")
    ax2.plot(f, np.clip(res_er_lo["VSWR"], 1.0, 10.0), color="#d97706", lw=1.0, ls=":", label="εr = 4,18 / 4,62")
    ax2.plot(f, np.clip(res_er_hi["VSWR"], 1.0, 10.0), color="#d97706", lw=1.0, ls=":")
    ax2.axhline(2.0, color="#dc2626", lw=1.0, ls="--", label="VSWR = 2,0")
    ax2.set_xlim(2.1, 2.8)
    ax2.set_ylim(1.0, 5.5)
    ax2.set_xlabel("Frequentie (GHz)")
    ax2.set_ylabel("VSWR")
    ax2.set_title(f"VSWR rond 2,45 GHz (BW = {m_opt['bw_10db_mhz']:.0f} MHz)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    ax3 = fig.add_subplot(gs[0, 2])
    plot_smith_grid(ax3, z0=50.0, show_vswr2=True)
    m_sw = (f >= 2.0) & (f <= 2.9)
    s_sw = res_opt["S11"][m_sw]
    m_ism = (f >= 2.40) & (f <= 2.485)
    s_ism = res_opt["S11"][m_ism]
    ax3.plot(s_sw.real, s_sw.imag, color="#64748b", lw=1.2, alpha=0.7, label="2,0–2,9 GHz", zorder=3)
    ax3.plot(s_ism.real, s_ism.imag, color="#1d4ed8", lw=2.6, label="2,40–2,485 GHz", zorder=4)
    idx_c = int(np.argmin(np.abs(f - 2.445)))
    sc = res_opt["S11"][idx_c]
    ax3.plot([sc.real], [sc.imag], "o", color="#dc2626", ms=6.5, zorder=5,
             label=f"2,445 GHz ({m_opt['zin_center_re']:.0f}{m_opt['zin_center_im']:+.0f}j Ω)")
    ax3.set_title("Smith-kaart (Z0 = 50 Ω)", fontweight="bold", pad=4)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), fontsize=7.4, ncol=2, framealpha=0.93)

    fig.suptitle("2,45 GHz IFA — S-parameters, Bandbreedte, FR-4 Tolerantie & Smith-kaart (3D FDTD)",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "ifa_2g45_s11_smith.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Copper Surface Fields (|Ez|, |Js|) & Far-Field Radiation Patterns
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 5.7), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.34, left=0.05, right=0.97, top=0.73, bottom=0.18)

    sl = res_opt["slice"]
    # Restrict to PCB footprint + 2 mm margin
    ix = (sl["x_mm"] >= -2.0) & (sl["x_mm"] <= BOARD_W + 2.0)
    iy = (sl["y_mm"] >= -2.0) & (sl["y_mm"] <= BOARD_H + 2.0)
    Ez_mag = np.abs(sl["Ez"])[np.ix_(ix, iy)].T
    Ez_db = 20.0 * np.log10(np.maximum(Ez_mag / np.max(Ez_mag), 1e-3))

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.grid(False)
    im1 = ax1.pcolormesh(sl["x_mm"][ix], sl["y_mm"][iy], Ez_db, cmap="inferno", vmin=-30, vmax=0, shading="auto")
    # Outline PCB & IFA traces
    ax1.add_patch(Rectangle((0, 0), BOARD_W, BOARD_H, fc="none", ec="white", lw=1.0, ls="--"))
    ax1.add_patch(Rectangle((x_s0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="none", ec="#38bdf8", lw=1.1))
    ax1.add_patch(Rectangle((x_f0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="none", ec="#38bdf8", lw=1.1))
    ax1.add_patch(Rectangle((x_s0, y_arm0), p["L_arm_mm"], p["W_trace_mm"], fc="none", ec="#38bdf8", lw=1.1))
    ax1.set_aspect("equal", "box")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("|Ez| in FR-4 op 2,445 GHz (dB norm.)\n(E-veldmaximum aan open uiteinde)", fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.042, pad=0.03, label="dB")

    ixc = (sl["xc_mm"] >= -2.0) & (sl["xc_mm"] <= BOARD_W + 2.0)
    iyc = (sl["yc_mm"] >= -2.0) & (sl["yc_mm"] <= BOARD_H + 2.0)
    J_mag = np.hypot(np.abs(sl["Jx"]), np.abs(sl["Jy"]))[np.ix_(ixc, iyc)].T
    J_db = 20.0 * np.log10(np.maximum(J_mag / np.max(J_mag), 1e-3))

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.grid(False)
    im2 = ax2.pcolormesh(sl["xc_mm"][ixc], sl["yc_mm"][iyc], J_db, cmap="viridis", vmin=-30, vmax=0, shading="auto")
    ax2.add_patch(Rectangle((0, 0), BOARD_W, BOARD_H, fc="none", ec="white", lw=1.0, ls="--"))
    ax2.add_patch(Rectangle((x_s0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="none", ec="#facc15", lw=1.1))
    ax2.add_patch(Rectangle((x_f0, GND_Y_TOP), p["W_trace_mm"], p["H_arm_mm"], fc="none", ec="#facc15", lw=1.1))
    ax2.add_patch(Rectangle((x_s0, y_arm0), p["L_arm_mm"], p["W_trace_mm"], fc="none", ec="#facc15", lw=1.1))
    ax2.set_aspect("equal", "box")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Oppervlaktestroom |Js| op F.Cu (dB)\n(Maximum bij kortsluit-stub & GND-rand)", fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.042, pad=0.03, label="dB")

    # Polar Radiation Pattern Cuts (XZ and YZ planes, plus XY azimuth)
    nt = res_opt["ntff"][0]
    th_1d, ph_1d = res_opt["th_1d"], res_opt["ph_1d"]
    G_grid = nt["G_real_dbi"].reshape(len(th_1d), len(ph_1d))
    # Build full 0..2pi cuts for XZ (phi=0 and phi=pi) and YZ (phi=pi/2 and phi=3pi/2)
    i_ph0 = 0
    i_ph90 = len(ph_1d) // 4
    i_ph180 = len(ph_1d) // 2
    i_ph270 = 3 * len(ph_1d) // 4
    ang_full = np.concatenate([th_1d, np.pi + th_1d[1:]])
    cut_xz = np.concatenate([G_grid[:, i_ph0], G_grid[-2::-1, i_ph180]])
    cut_yz = np.concatenate([G_grid[:, i_ph90], G_grid[-2::-1, i_ph270]])
    cut_xy = np.append(G_grid[len(th_1d) // 2, :], G_grid[len(th_1d) // 2, 0])
    ph_full = np.append(ph_1d, 2.0 * np.pi)

    ax3 = fig.add_subplot(gs[0, 2], projection="polar")
    ax3.set_theta_zero_location("N")
    ax3.set_theta_direction(-1)
    ax3.plot(ang_full, np.clip(cut_xz, -20, 6), color="#1d4ed8", lw=1.9, label="XZ-vlak (φ=0°)")
    ax3.plot(ang_full, np.clip(cut_yz, -20, 6), color="#dc2626", lw=1.7, ls="--", label="YZ-vlak (φ=90°)")
    ax3.plot(ph_full, np.clip(cut_xy, -20, 6), color="#059669", lw=1.5, ls=":", label="XY-vlak (θ=90°)")
    ax3.set_ylim(-20, 6)
    ax3.set_yticks([-15, -10, -5, 0, 5])
    ax3.set_yticklabels(["-15", "-10", "-5", "0", "+5 dBi"], fontsize=7.2)
    ax3.set_title(f"Gerealiseerde Gain @ 2,445 GHz\n(Piek: {nt['G_real_max_dbi']:.2f} dBi, η = {nt['eta_rad']*100:.1f}%)",
                  fontweight="bold", pad=14)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), fontsize=7.6, framealpha=0.93)

    fig.suptitle("2,45 GHz IFA — Nabijveld (|Ez|, |Js|) & Verre-veld Stralingsdiagrammen (3D FDTD NTFF)",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "ifa_2g45_velden_straling.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    print(f"50 Ohm CPWG op 1,6 mm FR-4 (g={CPWG_GAP} mm): W = {W_CPWG:.2f} mm")
    t_start = time.time()

    # 1. Analytical initial guess (classic unoptimized quarter-wave estimate)
    # lambda0/4 = 30.6 mm, divided by sqrt(eps_eff ~ 2.4) => ~19.8 mm, plus H_arm ~ 7.5 mm
    init_params = (22.5, 4.5, 7.2)
    print("\n--- Stap 1: Analytisch voorontwerp ---")
    res_init_coarse = simulate_ifa(*init_params, fine=False)
    m_init_c = extract_metrics(res_init_coarse)
    print(f"  Voorontwerp (L={init_params[0]:.2f}, D={init_params[1]:.2f}, H={init_params[2]:.2f}): "
          f"f_res = {m_init_c['f_res_ghz']:.3f} GHz, |S11|_min = {m_init_c['s11_min_db']:.1f} dB")

    # 2. Closed-loop 3D FDTD EM Optimization (or reuse cached optimal parameters with --skip-opt)
    if "--skip-opt" in sys.argv and os.path.exists(os.path.join(DATA_DIR, "ifa_2g45_results.json")):
        with open(os.path.join(DATA_DIR, "ifa_2g45_results.json"), encoding="utf-8") as fp:
            cached = json.load(fp)["params"]
        L_opt, D_opt, H_opt = cached["L_arm_mm"], cached["D_tap_mm"], cached["H_arm_mm"]
        print(f"\n--- Stap 2: Overgeslagen (--skip-opt), gebruik L={L_opt:.2f}, D={D_opt:.2f}, H={H_opt:.2f} mm ---")
    else:
        print("\n--- Stap 2: Geautomatiseerde 3D FDTD EM-optimalisatie ---")
        eval_count = [0]
        best_record = {"cost": 1e9, "x": init_params}

        def objective(x):
            L_arm, D_tap, H_arm = x
            if not (14.0 <= L_arm <= 30.0 and 2.2 <= D_tap <= 9.5 and 5.5 <= H_arm <= 9.5):
                return 1e5
            if D_tap + 3.0 >= L_arm:
                return 1e5
            eval_count[0] += 1
            r = simulate_ifa(L_arm, D_tap, H_arm, fine=False)
            m = extract_metrics(r)
            f_err = abs(m["f_res_ghz"] - 2.445)
            cost = 400.0 * (f_err ** 2) + 0.6 * m["worst_ism_s11_db"] + 0.4 * m["s11_center_db"]
            if cost < best_record["cost"]:
                best_record["cost"] = cost
                best_record["x"] = (float(L_arm), float(D_tap), float(H_arm))
            print(f"  [eval {eval_count[0]:2d}] L={L_arm:5.2f} D={D_tap:4.2f} H={H_arm:4.2f} -> "
                  f"f_res={m['f_res_ghz']:.3f} GHz, S11@2.445={m['s11_center_db']:5.1f} dB, "
                  f"worst_ISM={m['worst_ism_s11_db']:5.1f} dB (cost={cost:.2f})")
            return cost

        L_scaled = init_params[0] * (m_init_c["f_res_ghz"] / 2.445)
        x0 = np.array([np.clip(L_scaled, 15.0, 28.0), 4.8, 7.6])
        minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.array([
                    x0,
                    x0 + [1.2, 0.0, 0.0],
                    x0 + [0.0, 1.0, 0.0],
                    x0 + [0.0, 0.0, 0.8],
                ]),
                "maxiter": 26,
                "xatol": 0.08,
                "fatol": 0.25,
            },
        )
        L_opt, D_opt, H_opt = [round(v, 2) for v in best_record["x"]]
        print(f"\n  Optimale afmetingen (afgerond op 0,01 mm): L_arm={L_opt:.2f} mm, D_tap={D_opt:.2f} mm, H_arm={H_opt:.2f} mm")

    # 3. High-resolution verification + fine-mesh trim if needed
    print("\n--- Stap 3: Fijn-grid 3D FDTD-verificatie met NTFF & 2D veldkaarten ---")
    res_init_fine = simulate_ifa(*init_params, fine=True, with_ntff=False)
    res_opt = simulate_ifa(L_opt, D_opt, H_opt, fine=True, with_ntff=True)
    m_opt = extract_metrics(res_opt)
    print(f"  Fijn-grid resultaat: f_res={m_opt['f_res_ghz']:.3f} GHz, S11_min={m_opt['s11_min_db']:.1f} dB, "
          f"worst_ISM={m_opt['worst_ism_s11_db']:.1f} dB, BW={m_opt['bw_10db_mhz']:.0f} MHz")

    # If fine mesh shifted f_res by > 25 MHz, do one crisp linear trim on L_arm
    if abs(m_opt["f_res_ghz"] - 2.445) > 0.025:
        L_trim = round(L_opt * (m_opt["f_res_ghz"] / 2.445), 2)
        print(f"  Fijn-grid trim op L_arm: {L_opt:.2f} -> {L_trim:.2f} mm")
        L_opt = L_trim
        res_opt = simulate_ifa(L_opt, D_opt, H_opt, fine=True, with_ntff=True)
        m_opt = extract_metrics(res_opt)
        print(f"  Na fijn-grid trim: f_res={m_opt['f_res_ghz']:.3f} GHz, S11_min={m_opt['s11_min_db']:.1f} dB, "
              f"worst_ISM={m_opt['worst_ism_s11_db']:.1f} dB, BW={m_opt['bw_10db_mhz']:.0f} MHz")

    m_init = extract_metrics(res_init_fine)
    nt = res_opt["ntff"][0]
    print(f"  NTFF @ 2,445 GHz: eta_rad = {nt['eta_rad']*100:.1f}%, D_max = {nt['D_max_dbi']:.2f} dBi, "
          f"G_real_max = {nt['G_real_max_dbi']:.2f} dBi")

    # 4. FR-4 permittivity tolerance sweep (±5%)
    print("\n--- Stap 4: FR-4 εr ±5% fabricagetolerantie-analyse ---")
    res_er_lo = simulate_ifa(L_opt, D_opt, H_opt, er=ER_NOM * 0.95, tan_d=TAND_NOM, fine=True, with_ntff=False)
    res_er_hi = simulate_ifa(L_opt, D_opt, H_opt, er=ER_NOM * 1.05, tan_d=TAND_NOM, fine=True, with_ntff=False)
    m_lo = extract_metrics(res_er_lo)
    m_hi = extract_metrics(res_er_hi)
    print(f"  εr = {ER_NOM*0.95:.2f} (-5%): f_res = {m_lo['f_res_ghz']:.3f} GHz, worst_ISM = {m_lo['worst_ism_s11_db']:.1f} dB")
    print(f"  εr = {ER_NOM*1.05:.2f} (+5%): f_res = {m_hi['f_res_ghz']:.3f} GHz, worst_ISM = {m_hi['worst_ism_s11_db']:.1f} dB")

    # 5. Export Touchstone .s1p and JSON summary
    s1p_path = os.path.join(DATA_DIR, "ifa_2g45_fr4.s1p")
    write_touchstone_s1p(
        s1p_path, res_opt["freqs_ghz"], res_opt["S11"], z0=50.0,
        comment=f"2.45 GHz Planar Inverted-F PCB Trace Antenna (IFA) on 1.6mm FR-4 (er={ER_NOM}, tanD={TAND_NOM})\n"
                f"L_arm={L_opt:.2f}mm, D_tap={D_opt:.2f}mm, H_arm={H_opt:.2f}mm, W_trace={W_TRACE:.2f}mm",
    )

    summary = {
        "design": "2.45 GHz Planar Inverted-F PCB Trace Antenna (IFA)",
        "params": res_opt["params"],
        "init_params": {"L_arm_mm": init_params[0], "D_tap_mm": init_params[1], "H_arm_mm": init_params[2]},
        "metrics_init": m_init,
        "metrics_opt": m_opt,
        "metrics_er_minus5": m_lo,
        "metrics_er_plus5": m_hi,
        "radiation_2g445": {
            "eta_rad_pct": round(nt["eta_rad"] * 100.0, 2),
            "D_max_dbi": round(nt["D_max_dbi"], 2),
            "G_max_dbi": round(nt["G_max_dbi"], 2),
            "G_real_max_dbi": round(nt["G_real_max_dbi"], 2),
        },
        "grid_shape_fine": list(res_opt["grid_shape"]),
        "total_runtime_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(DATA_DIR, "ifa_2g45_results.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    # 6. Generate publication-quality plots
    make_ifa_plots(res_init_fine, res_opt, res_er_lo, res_er_hi, m_init, m_opt)
    print(f"\nKlaar in {time.time() - t_start:.1f}s! Touchstone: {s1p_path}")


if __name__ == "__main__":
    main()
