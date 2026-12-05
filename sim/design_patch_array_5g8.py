"""
Design, 3D FDTD EM Optimization, FR-4 vs. Rogers RO4350B Comparison,
Tolerance Analysis, and Visualization for:
  Ontwerp 2: 5,80 GHz 2x1 Corporate-Fed Inset Microstrip Patch Array
  Primair substraat  : 2-laags 0,80 mm FR-4 (er = 4,35, tan_d = 0,020, 1 oz Cu)
  Referentie RF-lam. : 2-laags 0,508 mm Rogers RO4350B (er = 3,48, tan_d = 0,0037, 1 oz Cu)
  Doelband           : 5,725 - 5,875 GHz (5,8 GHz ISM / C-band)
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
from matplotlib.patches import Rectangle, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rf_analytics import (
    C0, microstrip_width_for_z0, microstrip_hj, patch_initial_dimensions,
    douville_james_miter_pct, dielectric_sigma, write_touchstone_s1p, plot_smith_grid,
)
from fdtd_wrapper import FDTDScene, build_graded_axis

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
IMG_DIR = os.path.join(ROOT, "docs", "images")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

# Board geometry (symmetric in x around 0)
BOARD_W = 66.0         # x in [-33, +33] mm
BOARD_H = 42.0         # y in [0, 42] mm
ELEM_SPACING = 31.0    # ~0.60 lambda0 at 5.80 GHz -> centers at x = ±15.5 mm
Y_PORT = 2.5           # Launch port plane (mm)
Y_TJUNCT = 10.5        # Horizontal 100-ohm branch centerline y (mm)
Y_PATCH0 = 17.5        # Patch bottom radiating edge y (mm)
INSET_GAP = 0.60       # Notch clearance on each side of 100-ohm feed trace (mm)


def simulate_patch_array(
    L_patch: float,
    y_inset: float,
    W_patch: float,
    h_sub: float,
    er: float,
    tan_d: float,
    w_50: float,
    w_100: float,
    fine: bool = False,
    with_ntff: bool = False,
) -> dict:
    """Build and simulate the full 66x42 mm 5.8 GHz 2x1 Patch Array in 3D FDTD."""
    xc_l = -0.5 * ELEM_SPACING
    xc_r = +0.5 * ELEM_SPACING

    # Key x coordinates (symmetric around 0)
    x_anchors = [-BOARD_W / 2, BOARD_W / 2, -w_50 / 2, w_50 / 2]
    for xc in (xc_l, xc_r):
        x_anchors.extend([
            xc - W_patch / 2,
            xc - w_100 / 2 - INSET_GAP,
            xc - w_100 / 2,
            xc + w_100 / 2,
            xc + w_100 / 2 + INSET_GAP,
            xc + W_patch / 2,
        ])

    y_p0 = Y_PATCH0
    y_ins = y_p0 + y_inset
    y_p1 = y_p0 + L_patch
    y_anchors = [
        0.0, Y_PORT,
        Y_TJUNCT - w_100 / 2, Y_TJUNCT + w_100 / 2,
        y_p0, y_ins, y_p1, BOARD_H,
    ]
    z_anchors = [0.0, h_sub]

    d_xy = 0.55 if fine else 0.78
    d_coarse = 2.2 if fine else 2.8
    pad_xy = 14.0 if fine else 11.5
    pad_z = 14.0 if fine else 11.5
    nz_sub = 4 if fine else 3

    x_nodes = build_graded_axis(x_anchors, d_fine_mm=d_xy, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_xy, pad_hi_mm=pad_xy, n_pml=8, min_gap_mm=0.06)
    y_nodes = build_graded_axis(y_anchors, d_fine_mm=d_xy, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_xy, pad_hi_mm=pad_xy, n_pml=8, min_gap_mm=0.06)
    z_nodes = build_graded_axis(z_anchors, d_fine_mm=h_sub / nz_sub, d_coarse_mm=d_coarse,
                                pad_lo_mm=pad_z, pad_hi_mm=pad_z, n_pml=8, min_gap_mm=0.04)

    scene = FDTDScene(x_nodes, y_nodes, z_nodes, n_pml=8)

    # 1. Lossy dielectric substrate (full board)
    sig_d = dielectric_sigma(5.80, er, tan_d)
    scene.add_dielectric_box(-BOARD_W / 2, BOARD_W / 2, 0.0, BOARD_H, 0.0, h_sub, er=er, sigma=sig_d)

    # 2. Solid bottom ground plane (B.Cu, z=0)
    scene.add_pec_sheet_z(-BOARD_W / 2, BOARD_W / 2, 0.0, BOARD_H, 0.0)

    # 3. Top copper: 50-ohm vertical stem from Y_PORT to T-junction top edge
    scene.add_pec_sheet_z(-w_50 / 2, w_50 / 2, Y_PORT, Y_TJUNCT + w_100 / 2, h_sub)

    # 4. Symmetrical 100-ohm horizontal corporate divider arms
    scene.add_pec_sheet_z(xc_l - w_100 / 2, xc_r + w_100 / 2, Y_TJUNCT - w_100 / 2, Y_TJUNCT + w_100 / 2, h_sub)

    # 5. Two inset-fed rectangular patches + vertical 100-ohm branch stubs
    for xc in (xc_l, xc_r):
        # Build patch from three non-overlapping rectangles so inset slots are exact air gaps
        # Left lobe beside inset
        scene.add_pec_sheet_z(xc - W_patch / 2, xc - w_100 / 2 - INSET_GAP, y_p0, y_ins, h_sub)
        # Right lobe beside inset
        scene.add_pec_sheet_z(xc + w_100 / 2 + INSET_GAP, xc + W_patch / 2, y_p0, y_ins, h_sub)
        # Main upper patch body
        scene.add_pec_sheet_z(xc - W_patch / 2, xc + W_patch / 2, y_ins, y_p1, h_sub)
        # Vertical 100-ohm feed trace entering inset
        scene.add_pec_sheet_z(xc - w_100 / 2, xc + w_100 / 2, Y_TJUNCT - w_100 / 2, y_ins, h_sub)

    # 6. 50-ohm vertical lumped port at Y_PORT across full 50-ohm stem
    scene.set_lumped_port_z(-w_50 / 2, w_50 / 2, Y_PORT, Y_PORT, 0.0, h_sub, rs=50.0, f0_ghz=0.0, f_max_ghz=9.0)

    freqs_ghz = np.linspace(4.5, 7.0, 501)
    if with_ntff:
        n_th, n_ph = 37, 72
        th_1d = np.linspace(0.0, np.pi, n_th)
        ph_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
        TH, PH = np.meshgrid(th_1d, ph_1d, indexing="ij")
        res = scene.run(
            n_steps=8000,
            energy_stop_db=-45.0,
            f_eval_ghz=freqs_ghz,
            ntff_freqs_ghz=[5.80],
            ff_theta=TH.ravel(),
            ff_phi=PH.ravel(),
            hbox_margin=3,
            slice_z_cu_mm=h_sub,
        )
        res["th_1d"] = th_1d
        res["ph_1d"] = ph_1d
    else:
        res = scene.run(
            n_steps=5500,
            energy_stop_db=-40.0,
            f_eval_ghz=freqs_ghz,
        )

    res["params"] = {
        "L_patch_mm": float(L_patch),
        "W_patch_mm": float(W_patch),
        "y_inset_mm": float(y_inset),
        "inset_gap_mm": float(INSET_GAP),
        "elem_spacing_mm": float(ELEM_SPACING),
        "w_50_mm": float(w_50),
        "w_100_mm": float(w_100),
        "miter_pct_100": round(douville_james_miter_pct(w_100, h_sub), 1),
        "y_tjunct_mm": float(Y_TJUNCT),
        "y_patch0_mm": float(Y_PATCH0),
        "board_w_mm": float(BOARD_W),
        "board_h_mm": float(BOARD_H),
        "h_sub_mm": float(h_sub),
        "er": float(er),
        "tan_d": float(tan_d),
    }
    return res


def extract_metrics(res: dict, f_target: float = 5.80, f_lo: float = 5.725, f_hi: float = 5.875) -> dict:
    f = res["freqs_ghz"]
    s11_db = res["S11_db"]
    mask_search = (f >= 4.9) & (f <= 6.6)
    idx_min = np.where(mask_search)[0][np.argmin(s11_db[mask_search])]
    f_res = float(f[idx_min])
    s11_min = float(s11_db[idx_min])

    mask_band = (f >= f_lo) & (f <= f_hi)
    worst_ism = float(np.max(s11_db[mask_band]))
    idx_c = int(np.argmin(np.abs(f - f_target)))

    bw_mhz = 0.0
    f1_10, f2_10 = None, None
    if s11_db[idx_min] <= -10.0:
        i_l = idx_min
        while i_l > 0 and s11_db[i_l - 1] <= -10.0:
            i_l -= 1
        i_r = idx_min
        while i_r < len(f) - 1 and s11_db[i_r + 1] <= -10.0:
            i_r += 1
        f1_10, f2_10 = float(f[i_l]), float(f[i_r])
        bw_mhz = (f2_10 - f1_10) * 1e3

    return {
        "f_res_ghz": f_res,
        "s11_min_db": s11_min,
        "s11_center_db": float(s11_db[idx_c]),
        "worst_ism_s11_db": worst_ism,
        "vswr_center": float(res["VSWR"][idx_c]),
        "zin_center_re": float(res["Zin"][idx_c].real),
        "zin_center_im": float(res["Zin"][idx_c].imag),
        "bw_10db_mhz": float(bw_mhz),
        "f_low_10db_ghz": f1_10,
        "f_high_10db_ghz": f2_10,
    }


def compute_hpbw_deg(angles_deg: np.ndarray, gain_db: np.ndarray) -> float:
    """Compute -3 dB beamwidth around broadside (theta = 0 deg) on signed [-180, 180] cut."""
    idx0 = int(np.argmin(np.abs(angles_deg)))
    peak = np.max(gain_db[max(0, idx0 - 3):min(len(gain_db), idx0 + 4)])
    thresh = peak - 3.0
    # Walk right and left from peak near 0 deg
    i_r = idx0
    while i_r < len(gain_db) - 1 and gain_db[i_r] > thresh:
        i_r += 1
    i_l = idx0
    while i_l > 0 and gain_db[i_l] > thresh:
        i_l -= 1
    return float(angles_deg[i_r] - angles_deg[i_l])


def optimize_substrate(name: str, h_sub: float, er: float, tan_d: float) -> tuple[dict, dict, dict]:
    print(f"\n============================================================")
    print(f"Optimalisatie 5,80 GHz 2x1 Patch Array op {name} (h={h_sub} mm, er={er}, tan_d={tan_d})")
    print(f"============================================================")
    w_50 = round(microstrip_width_for_z0(50.0, h_sub, er, f_ghz=5.80), 2)
    w_100 = round(microstrip_width_for_z0(100.0, h_sub, er, f_ghz=5.80), 2)
    init = patch_initial_dimensions(5.80, h_sub, er, z0_feed=100.0)
    W_patch = round(init["W_mm"], 2)
    L_init = round(init["L_mm"], 2)
    y_ins_init = round(min(init["y0_inset_mm"], 0.35 * L_init), 2)
    print(f"  Analytisch (Balanis + HJ): W_50={w_50:.2f} mm, W_100={w_100:.2f} mm, "
          f"W_p={W_patch:.2f} mm, L_p={L_init:.2f} mm, y_ins={y_ins_init:.2f} mm")

    r_init_c = simulate_patch_array(L_init, y_ins_init, W_patch, h_sub, er, tan_d, w_50, w_100, fine=False)
    m_init_c = extract_metrics(r_init_c)
    print(f"  Voorontwerp FDTD: f_res={m_init_c['f_res_ghz']:.3f} GHz, S11_min={m_init_c['s11_min_db']:.1f} dB")

    # Physics-guided EM optimization over (L_patch, y_inset):
    #   1. Scale L_patch directly by f_res / 5.800 to lock resonance within ~10 MHz
    #   2. Sweep/bracket y_inset to match Re(Zin) -> 50 Ohm (deepest |S11| < -25 dB)
    #   3. Final L_patch frequency lock after inset adjustment
    best = {"cost": 1e9, "x": (L_init, y_ins_init)}
    ev = [0]

    def eval_pt(Lp: float, yi: float) -> dict:
        ev[0] += 1
        r = simulate_patch_array(Lp, yi, W_patch, h_sub, er, tan_d, w_50, w_100, fine=False)
        m = extract_metrics(r)
        f_err = abs(m["f_res_ghz"] - 5.800)
        cost = 500.0 * (f_err ** 2) + 0.55 * m["s11_center_db"] + 0.45 * m["worst_ism_s11_db"]
        if cost < best["cost"]:
            best["cost"] = cost
            best["x"] = (float(Lp), float(yi))
        print(f"  [eval {ev[0]:2d}] Lp={Lp:5.2f} y_ins={yi:4.2f} -> f_res={m['f_res_ghz']:.3f} GHz, "
              f"S11@5.80={m['s11_center_db']:5.1f} dB, S11_min={m['s11_min_db']:5.1f} dB, "
              f"Zin={m['zin_center_re']:.1f}{m['zin_center_im']:+.1f}j")
        return m

    # Step 1: Frequency lock on L_patch
    Lp_cur = L_init * (m_init_c["f_res_ghz"] / 5.800)
    yi_cur = y_ins_init * 0.85
    m1 = eval_pt(Lp_cur, yi_cur)
    if abs(m1["f_res_ghz"] - 5.800) > 0.015:
        Lp_cur = Lp_cur * (m1["f_res_ghz"] / 5.800)
        m1 = eval_pt(Lp_cur, yi_cur)

    # Step 2: Impedance match on y_inset (deeper inset lowers R_in; shallower raises R_in)
    # Test 3 physically spaced inset values around current point to find optimum
    yi_candidates = [round(yi_cur * f, 2) for f in (0.72, 0.86, 1.16)]
    yi_hist = [(yi_cur, m1["s11_min_db"], m1["f_res_ghz"])]
    for yc in yi_candidates:
        yc = float(np.clip(yc, 1.0, 0.40 * Lp_cur))
        mc = eval_pt(Lp_cur, yc)
        yi_hist.append((yc, mc["s11_min_db"], mc["f_res_ghz"]))
    # Pick best inset and also try quadratic interpolation if interior minimum exists
    yi_hist.sort(key=lambda t: t[0])
    best_yi_tuple = min(yi_hist, key=lambda t: t[1])
    yi_opt = best_yi_tuple[0]
    f_at_best = best_yi_tuple[2]
    # Parabolic refinement around best 3 points if possible
    ys = np.array([t[0] for t in yi_hist])
    ss = np.array([t[1] for t in yi_hist])
    idx_b = int(np.argmin(ss))
    if 0 < idx_b < len(ys) - 1:
        coef = np.polyfit(ys[idx_b - 1:idx_b + 2], ss[idx_b - 1:idx_b + 2], 2)
        if coef[0] > 0:
            yi_quad = float(np.clip(-coef[1] / (2.0 * coef[0]), ys[0], ys[-1]))
            if abs(yi_quad - yi_opt) > 0.08:
                mq = eval_pt(Lp_cur * (f_at_best / 5.800), yi_quad)
                if mq["s11_min_db"] < best_yi_tuple[1]:
                    yi_opt = yi_quad
                    f_at_best = mq["f_res_ghz"]

    # Step 3: Final frequency lock at optimal inset
    Lp_opt = round(Lp_cur * (f_at_best / 5.800), 2)
    yi_opt = round(yi_opt, 2)
    m_final_c = eval_pt(Lp_opt, yi_opt)
    if abs(m_final_c["f_res_ghz"] - 5.800) > 0.015:
        Lp_opt = round(Lp_opt * (m_final_c["f_res_ghz"] / 5.800), 2)
        eval_pt(Lp_opt, yi_opt)
    print(f"  Optimale geometrie (grof): Lp={Lp_opt:.2f} mm, y_ins={yi_opt:.2f} mm")

    # Fine-mesh verification + 1-step linear frequency trim if needed
    r_init_fine = simulate_patch_array(L_init, y_ins_init, W_patch, h_sub, er, tan_d, w_50, w_100, fine=True, with_ntff=False)
    r_opt = simulate_patch_array(Lp_opt, yi_opt, W_patch, h_sub, er, tan_d, w_50, w_100, fine=True, with_ntff=True)
    m_opt = extract_metrics(r_opt)
    print(f"  Fijn-grid resultaat: f_res={m_opt['f_res_ghz']:.3f} GHz, S11@5.80={m_opt['s11_center_db']:.1f} dB, "
          f"S11_min={m_opt['s11_min_db']:.1f} dB, BW={m_opt['bw_10db_mhz']:.0f} MHz")

    if abs(m_opt["f_res_ghz"] - 5.800) > 0.025:
        Lp_trim = round(Lp_opt * (m_opt["f_res_ghz"] / 5.800), 2)
        print(f"  Fijn-grid trim op Lp: {Lp_opt:.2f} -> {Lp_trim:.2f} mm")
        Lp_opt = Lp_trim
        r_opt = simulate_patch_array(Lp_opt, yi_opt, W_patch, h_sub, er, tan_d, w_50, w_100, fine=True, with_ntff=True)
        m_opt = extract_metrics(r_opt)
        print(f"  Na fijn-grid trim: f_res={m_opt['f_res_ghz']:.3f} GHz, S11@5.80={m_opt['s11_center_db']:.1f} dB, "
              f"S11_min={m_opt['s11_min_db']:.1f} dB, BW={m_opt['bw_10db_mhz']:.0f} MHz")

    nt = r_opt["ntff"][0]
    print(f"  NTFF @ 5,80 GHz: eta_rad={nt['eta_rad']*100:.1f}%, D_max={nt['D_max_dbi']:.2f} dBi, "
          f"G_max={nt['G_max_dbi']:.2f} dBi, G_real_max={nt['G_real_max_dbi']:.2f} dBi")
    return r_init_fine, r_opt, m_opt


def make_array_plots(
    r_init_fr4: dict, r_fr4: dict, m_fr4: dict, r_er_lo: dict, r_er_hi: dict,
    r_ro: dict, m_ro: dict,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })
    p = r_fr4["params"]
    nt_fr4 = r_fr4["ntff"][0]
    nt_ro = r_ro["ntff"][0]

    # Compute H-plane (XZ, array axis!) and E-plane (YZ, patch length axis!) HPBW
    th_1d, ph_1d = r_fr4["th_1d"], r_fr4["ph_1d"]
    i_ph0, i_ph90, i_ph180, i_ph270 = 0, len(ph_1d) // 4, len(ph_1d) // 2, 3 * len(ph_1d) // 4
    # Signed angle -180..+180 deg centered on broadside (theta = 0, +z)
    ang_signed = np.concatenate([-th_1d[:0:-1], th_1d]) * (180.0 / np.pi)

    def get_cuts(r):
        G = r["ntff"][0]["G_real_dbi"].reshape(len(th_1d), len(ph_1d))
        cut_h = np.concatenate([G[:0:-1, i_ph180], G[:, i_ph0]])   # XZ = H-plane (array plane!)
        cut_e = np.concatenate([G[:0:-1, i_ph270], G[:, i_ph90]])  # YZ = E-plane
        return cut_h, cut_e

    h_fr4, e_fr4 = get_cuts(r_fr4)
    h_ro, e_ro = get_cuts(r_ro)
    hpbw_h_fr4 = compute_hpbw_deg(ang_signed, h_fr4)
    hpbw_e_fr4 = compute_hpbw_deg(ang_signed, e_fr4)
    hpbw_h_ro = compute_hpbw_deg(ang_signed, h_ro)

    # -------------------------------------------------------------------------
    # Figure 1: Dimensioned PCB Layout + FR-4 vs RO4350B Engineering Table
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(13.0, 5.4), dpi=180)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.20, left=0.05, right=0.97, top=0.87, bottom=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.grid(False)

    ax.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc="#166534", ec="#052e16", lw=1.8, alpha=0.90,
                           label="FR-4 0,80 mm (volledig GND op B.Cu)"))

    cu_fc, cu_ec = "#f59e0b", "#78350f"
    w50, w100 = p["w_50_mm"], p["w_100_mm"]
    Wp, Lp, yi = p["W_patch_mm"], p["L_patch_mm"], p["y_inset_mm"]
    yp0, yT = p["y_patch0_mm"], p["y_tjunct_mm"]
    xc_l, xc_r = -ELEM_SPACING / 2, ELEM_SPACING / 2

    # 50-ohm stem + 100-ohm arms
    ax.add_patch(Rectangle((-w50 / 2, 0.0), w50, yT + w100 / 2, fc=cu_fc, ec=cu_ec, lw=0.8, label="Bovenlaag koper (F.Cu, 35 µm)"))
    ax.add_patch(Rectangle((xc_l - w100 / 2, yT - w100 / 2), ELEM_SPACING + w100, w100, fc=cu_fc, ec=cu_ec, lw=0.8))

    for xc in (xc_l, xc_r):
        ax.add_patch(Rectangle((xc - Wp / 2, yp0), Wp / 2 - w100 / 2 - INSET_GAP, yi, fc=cu_fc, ec=cu_ec, lw=0.8))
        ax.add_patch(Rectangle((xc + w100 / 2 + INSET_GAP, yp0), Wp / 2 - w100 / 2 - INSET_GAP, yi, fc=cu_fc, ec=cu_ec, lw=0.8))
        ax.add_patch(Rectangle((xc - Wp / 2, yp0 + yi), Wp, Lp - yi, fc=cu_fc, ec=cu_ec, lw=0.8))
        ax.add_patch(Rectangle((xc - w100 / 2, yT - w100 / 2), w100, (yp0 + yi) - (yT - w100 / 2), fc=cu_fc, ec=cu_ec, lw=0.8))

    # SMA edge-launch connector + launch GND pads + stitching vias
    ax.add_patch(Rectangle((-3.5, -3.5), 7.0, 3.5, fc="#9ca3af", ec="#1f2937", lw=1.1, clip_on=False))
    ax.text(0.0, -1.8, "SMA 50 Ω", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111827")
    for sx in (-1, 1):
        ax.add_patch(Rectangle((sx * 2.1 - (0.0 if sx > 0 else 2.2), 0.2), 2.2, 4.2, fc="#d97706", ec=cu_ec, lw=0.7))
        ax.scatter([sx * 2.8, sx * 3.6, sx * 2.8, sx * 3.6], [1.2, 1.2, 3.2, 3.2], s=14, fc="#fef3c7", ec=cu_ec, lw=0.7, zorder=6)

    # Dimensions
    dkw = dict(arrowstyle="<->", color="white", lw=1.1)
    ax.annotate("", xy=(xc_l, yp0 + Lp + 3.0), xytext=(xc_r, yp0 + Lp + 3.0), arrowprops=dkw)
    ax.text(0.0, yp0 + Lp + 3.8, f"S = {ELEM_SPACING:.1f} mm (0,60 λ0)", color="white", ha="center", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(xc_r - Wp / 2, yp0 + Lp + 1.1), xytext=(xc_r + Wp / 2, yp0 + Lp + 1.1), arrowprops=dkw)
    ax.text(xc_r, yp0 + Lp + 1.7, f"W = {Wp:.2f} mm", color="#fef08a", ha="center", fontsize=7.8, fontweight="bold")
    ax.annotate("", xy=(xc_r + Wp / 2 + 1.8, yp0), xytext=(xc_r + Wp / 2 + 1.8, yp0 + Lp), arrowprops=dkw)
    ax.text(xc_r + Wp / 2 + 2.4, yp0 + Lp / 2, f"L = {Lp:.2f} mm", color="#fef08a", ha="left", va="center", fontsize=7.8, fontweight="bold")
    ax.text(xc_l, yp0 + Lp * 0.62, f"Inset\ny0 = {yi:.2f} mm\ng = {INSET_GAP:.2f} mm", color="#451a03", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.text(-29.5, 5.2, f"50 Ω stam: W={w50:.2f} mm\n100 Ω takken: W={w100:.2f} mm\nDouville-James miter: {p['miter_pct_100']:.0f}%",
            color="#fef9c3", fontsize=7.6, fontweight="bold", bbox=dict(fc="#052e16", ec="#f59e0b", alpha=0.82, boxstyle="round,pad=0.3"))

    ax.set_xlim(-BOARD_W / 2 - 2.0, BOARD_W / 2 + 4.5)
    ax.set_ylim(-5.0, BOARD_H + 2.5)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Bovenaanzicht 5,80 GHz 2×1 Patch Array PCB (66 × 42 mm)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # Panel 2: Side-by-side FR-4 vs Rogers RO4350B table
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.text(0.50, 0.96, "Vergelijking: FR-4 (0,8 mm) vs. Rogers RO4350B", ha="center", va="top", fontsize=10.2, fontweight="bold")
    headers = ["Parameter", "FR-4 (0,80 mm)", "RO4350B (0,51 mm)"]
    xs = [0.02, 0.55, 0.98]
    ax2.add_patch(Rectangle((0.0, 0.84), 1.0, 0.065, fc="#1e3a8a", ec="none", alpha=0.92))
    ax2.text(xs[0], 0.872, headers[0], color="white", fontsize=7.6, fontweight="bold", va="center")
    ax2.text(xs[1], 0.872, headers[1], color="white", fontsize=7.6, fontweight="bold", va="center", ha="center")
    ax2.text(xs[2], 0.872, headers[2], color="white", fontsize=7.6, fontweight="bold", va="center", ha="right")

    p_ro = r_ro["params"]
    table_rows = [
        ("εr / tan δ", f"{p['er']:.2f} / {p['tan_d']:.4f}", f"{p_ro['er']:.2f} / {p_ro['tan_d']:.4f}"),
        ("Patch W × L (mm)", f"{p['W_patch_mm']:.2f} × {p['L_patch_mm']:.2f}", f"{p_ro['W_patch_mm']:.2f} × {p_ro['L_patch_mm']:.2f}"),
        ("Inset y0 (mm)", f"{p['y_inset_mm']:.2f}", f"{p_ro['y_inset_mm']:.2f}"),
        ("50 Ω / 100 Ω lijn (mm)", f"{p['w_50_mm']:.2f} / {p['w_100_mm']:.2f}", f"{p_ro['w_50_mm']:.2f} / {p_ro['w_100_mm']:.2f}"),
        ("Resonantie f0 (GHz)", f"{m_fr4['f_res_ghz']:.3f}", f"{m_ro['f_res_ghz']:.3f}"),
        ("|S11| @ 5,80 GHz (dB)", f"{m_fr4['s11_center_db']:.1f}", f"{m_ro['s11_center_db']:.1f}"),
        ("-10 dB Bandbreedte", f"{m_fr4['bw_10db_mhz']:.0f} MHz", f"{m_ro['bw_10db_mhz']:.0f} MHz"),
        ("Directiviteit D_max", f"{nt_fr4['D_max_dbi']:.2f} dBi", f"{nt_ro['D_max_dbi']:.2f} dBi"),
        ("Stralingsefficiëntie η", f"{nt_fr4['eta_rad']*100:.1f}%", f"{nt_ro['eta_rad']*100:.1f}%"),
        ("Gerealiseerde Gain", f"{nt_fr4['G_real_max_dbi']:.2f} dBi", f"{nt_ro['G_real_max_dbi']:.2f} dBi"),
        ("HPBW (H-vlak / E-vlak)", f"{hpbw_h_fr4:.0f}° / {hpbw_e_fr4:.0f}°", f"{hpbw_h_ro:.0f}° (H-vlak)"),
    ]
    y_r = 0.79
    for idx_r, (k, v1, v2) in enumerate(table_rows):
        if idx_r % 2 == 1:
            ax2.add_patch(Rectangle((0.0, y_r - 0.025), 1.0, 0.062, fc="#f3f4f6", ec="none"))
        ax2.text(xs[0], y_r, k, fontsize=8.0, color="#1f2937", va="center")
        ax2.text(xs[1], y_r, v1, fontsize=8.0, color="#111827", fontweight="bold", va="center", ha="center")
        ax2.text(xs[2], y_r, v2, fontsize=8.0, color="#1d4ed8", fontweight="bold", va="center", ha="right")
        y_r -= 0.068

    fig.suptitle("Ontwerp 2 — 5,80 GHz 2×1 Microstrip Patch Array (Corporate Feed & Substraatvergelijking)",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "array_5g8_layout.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: S11 (Before/After + FR-4 vs RO4350B + Tolerance), VSWR & Smith Chart
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(13.8, 4.9), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 0.92, 1.05], wspace=0.28, left=0.06, right=0.97, top=0.83, bottom=0.14)
    f = r_fr4["freqs_ghz"]
    m_init_fr4 = extract_metrics(r_init_fr4)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(5.725, 5.875, color="#10b981", alpha=0.16, label="5,8 GHz ISM-band")
    ax1.plot(f, r_init_fr4["S11_db"], color="#9ca3af", lw=1.4, ls="--",
             label=f"FR-4 analytisch voorontwerp ({m_init_fr4['f_res_ghz']:.2f} GHz)")
    ax1.fill_between(f, np.minimum(r_er_lo["S11_db"], r_er_hi["S11_db"]),
                     np.maximum(r_er_lo["S11_db"], r_er_hi["S11_db"]),
                     color="#f59e0b", alpha=0.22, label="FR-4 εr ±5% tolerantie")
    ax1.plot(f, r_fr4["S11_db"], color="#1d4ed8", lw=2.1,
             label=f"FR-4 geoptimaliseerd ({m_fr4['f_res_ghz']:.3f} GHz, {m_fr4['s11_min_db']:.1f} dB)")
    ax1.plot(f, r_ro["S11_db"], color="#7c3aed", lw=1.8, ls="-.",
             label=f"Rogers RO4350B ({m_ro['f_res_ghz']:.3f} GHz, {m_ro['s11_min_db']:.1f} dB)")
    ax1.axhline(-10.0, color="#dc2626", lw=1.0, ls="--", label="-10 dB limiet")
    ax1.set_xlim(5.0, 6.5)
    ax1.set_ylim(-38, 0)
    ax1.set_xlabel("Frequentie (GHz)")
    ax1.set_ylabel("|S11| (dB)")
    ax1.set_title("Reflectiecoëfficiënt |S11| (FR-4 vs. RO4350B)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.2, framealpha=0.93)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(5.725, 5.875, color="#10b981", alpha=0.16, label="ISM-band")
    ax2.plot(f, np.clip(r_fr4["VSWR"], 1.0, 10.0), color="#1d4ed8", lw=2.0, label="FR-4 (0,80 mm)")
    ax2.plot(f, np.clip(r_ro["VSWR"], 1.0, 10.0), color="#7c3aed", lw=1.8, ls="-.", label="RO4350B (0,51 mm)")
    ax2.axhline(2.0, color="#dc2626", lw=1.0, ls="--", label="VSWR = 2,0")
    ax2.set_xlim(5.45, 6.15)
    ax2.set_ylim(1.0, 5.5)
    ax2.set_xlabel("Frequentie (GHz)")
    ax2.set_ylabel("VSWR")
    ax2.set_title(f"VSWR (BW FR-4: {m_fr4['bw_10db_mhz']:.0f} MHz)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    ax3 = fig.add_subplot(gs[0, 2])
    plot_smith_grid(ax3, z0=50.0, show_vswr2=True)
    m_sw = (f >= 5.3) & (f <= 6.3)
    m_ism = (f >= 5.725) & (f <= 5.875)
    ax3.plot(r_fr4["S11"][m_sw].real, r_fr4["S11"][m_sw].imag, color="#64748b", lw=1.1, alpha=0.7, label="5,3–6,3 GHz", zorder=3)
    ax3.plot(r_fr4["S11"][m_ism].real, r_fr4["S11"][m_ism].imag, color="#1d4ed8", lw=2.6, label="FR-4 ISM-band", zorder=4)
    ax3.plot(r_ro["S11"][m_ism].real, r_ro["S11"][m_ism].imag, color="#7c3aed", lw=2.0, ls="-.", label="RO4350B ISM", zorder=4)
    idx_c = int(np.argmin(np.abs(f - 5.80)))
    sc = r_fr4["S11"][idx_c]
    ax3.plot([sc.real], [sc.imag], "o", color="#dc2626", ms=6.2, zorder=5,
             label=f"5,80 GHz ({m_fr4['zin_center_re']:.0f}{m_fr4['zin_center_im']:+.0f}j Ω)")
    ax3.set_title("Smith-kaart (Z0 = 50 Ω)", fontweight="bold", pad=4)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), fontsize=7.2, ncol=2, framealpha=0.93)

    fig.suptitle("5,80 GHz 2×1 Patch Array — S11, VSWR, FR-4 vs. Rogers RO4350B & Smith-kaart (3D FDTD)",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "array_5g8_s11_smith.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: TM010 Standing-Wave |Ez| Field Map, Surface Current & H/E-plane Beams
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 5.7), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.18, 1.05], wspace=0.34, left=0.05, right=0.97, top=0.73, bottom=0.18)

    sl = r_fr4["slice"]
    ix = (sl["x_mm"] >= -BOARD_W / 2 - 1.5) & (sl["x_mm"] <= BOARD_W / 2 + 1.5)
    iy = (sl["y_mm"] >= -1.5) & (sl["y_mm"] <= BOARD_H + 1.5)
    Ez_mag = np.abs(sl["Ez"])[np.ix_(ix, iy)].T
    Ez_db = 20.0 * np.log10(np.maximum(Ez_mag / np.max(Ez_mag), 1e-3))

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.grid(False)
    im1 = ax1.pcolormesh(sl["x_mm"][ix], sl["y_mm"][iy], Ez_db, cmap="inferno", vmin=-30, vmax=0, shading="auto")
    ax1.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc="none", ec="white", lw=0.9, ls="--"))
    for xc in (xc_l, xc_r):
        ax1.add_patch(Rectangle((xc - Wp / 2, yp0), Wp, Lp, fc="none", ec="#38bdf8", lw=1.0))
    ax1.set_aspect("equal", "box")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("|Ez| onder de patches @ 5,80 GHz (dB)\n(Symmetrische TM010 λ/2 staande golf)", fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.036, pad=0.03, label="dB")

    ixc = (sl["xc_mm"] >= -BOARD_W / 2 - 1.5) & (sl["xc_mm"] <= BOARD_W / 2 + 1.5)
    iyc = (sl["yc_mm"] >= -1.5) & (sl["yc_mm"] <= BOARD_H + 1.5)
    J_mag = np.hypot(np.abs(sl["Jx"]), np.abs(sl["Jy"]))[np.ix_(ixc, iyc)].T
    J_db = 20.0 * np.log10(np.maximum(J_mag / np.max(J_mag), 1e-3))

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.grid(False)
    im2 = ax2.pcolormesh(sl["xc_mm"][ixc], sl["yc_mm"][iyc], J_db, cmap="viridis", vmin=-30, vmax=0, shading="auto")
    ax2.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc="none", ec="white", lw=0.9, ls="--"))
    for xc in (xc_l, xc_r):
        ax2.add_patch(Rectangle((xc - Wp / 2, yp0), Wp, Lp, fc="none", ec="#facc15", lw=1.0))
    ax2.set_aspect("equal", "box")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Oppervlaktestroom |Js| op F.Cu (dB)\n(Gelijke fase via 100 Ω T-splitsing)", fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.036, pad=0.03, label="dB")

    # Polar Radiation Pattern: H-plane (array narrowing!) & E-plane, FR-4 vs RO4350B
    ax3 = fig.add_subplot(gs[0, 2], projection="polar")
    ax3.set_theta_zero_location("N")
    ax3.set_theta_direction(-1)
    ang_rad = ang_signed * (np.pi / 180.0)
    ax3.plot(ang_rad, np.clip(h_ro, -20, 11), color="#7c3aed", lw=2.0,
             label=f"RO4350B H-vlak ({nt_ro['G_real_max_dbi']:.1f} dBi)")
    ax3.plot(ang_rad, np.clip(h_fr4, -20, 11), color="#1d4ed8", lw=2.0,
             label=f"FR-4 H-vlak ({nt_fr4['G_real_max_dbi']:.1f} dBi, {hpbw_h_fr4:.0f}°)")
    ax3.plot(ang_rad, np.clip(e_fr4, -20, 11), color="#dc2626", lw=1.6, ls="--",
             label=f"FR-4 E-vlak (HPBW {hpbw_e_fr4:.0f}°)")
    ax3.set_ylim(-20, 11)
    ax3.set_yticks([-15, -5, 5, 10])
    ax3.set_yticklabels(["-15", "-5", "+5", "+10 dBi"], fontsize=7.2)
    ax3.set_title(f"Gerealiseerde Gain @ 5,80 GHz\n(D_max = {nt_fr4['D_max_dbi']:.2f} dBi, bundel in XZ)",
                  fontweight="bold", pad=14)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), fontsize=7.3, framealpha=0.93)

    fig.suptitle("5,80 GHz 2×1 Patch Array — TM010 Nabijvelden & Bundeldiagrammen (3D FDTD NTFF)",
                 fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(IMG_DIR, "array_5g8_velden_straling.png"), dpi=180)
    plt.close(fig)

    return {
        "hpbw_h_fr4_deg": round(hpbw_h_fr4, 1),
        "hpbw_e_fr4_deg": round(hpbw_e_fr4, 1),
        "hpbw_h_ro_deg": round(hpbw_h_ro, 1),
    }


def main() -> None:
    t0 = time.time()

    # 1. Primary manufacturable design: 0.80 mm FR-4
    r_init_fr4, r_fr4, m_fr4 = optimize_substrate("FR-4 (0,80 mm)", h_sub=0.80, er=4.35, tan_d=0.020)
    p_fr4 = r_fr4["params"]

    # FR-4 ±5% permittivity tolerance sweep
    print("\n--- FR-4 εr ±5% fabricagetolerantie-analyse ---")
    r_er_lo = simulate_patch_array(
        p_fr4["L_patch_mm"], p_fr4["y_inset_mm"], p_fr4["W_patch_mm"],
        0.80, 4.35 * 0.95, 0.020, p_fr4["w_50_mm"], p_fr4["w_100_mm"], fine=True, with_ntff=False,
    )
    r_er_hi = simulate_patch_array(
        p_fr4["L_patch_mm"], p_fr4["y_inset_mm"], p_fr4["W_patch_mm"],
        0.80, 4.35 * 1.05, 0.020, p_fr4["w_50_mm"], p_fr4["w_100_mm"], fine=True, with_ntff=False,
    )
    m_lo = extract_metrics(r_er_lo)
    m_hi = extract_metrics(r_er_hi)
    print(f"  εr = {4.35*0.95:.2f} (-5%): f_res={m_lo['f_res_ghz']:.3f} GHz, S11@5.80={m_lo['s11_center_db']:.1f} dB")
    print(f"  εr = {4.35*1.05:.2f} (+5%): f_res={m_hi['f_res_ghz']:.3f} GHz, S11@5.80={m_hi['s11_center_db']:.1f} dB")

    # 2. High-performance RF laminate comparison: Rogers RO4350B (0.508 mm = 20 mil)
    _, r_ro, m_ro = optimize_substrate("Rogers RO4350B (0,508 mm)", h_sub=0.508, er=3.48, tan_d=0.0037)
    p_ro = r_ro["params"]

    # 3. Export Touchstone .s1p files
    write_touchstone_s1p(
        os.path.join(DATA_DIR, "patch_array_5g8_fr4.s1p"),
        r_fr4["freqs_ghz"], r_fr4["S11"], z0=50.0,
        comment=f"5.80 GHz 2x1 Corporate-Fed Patch Array on 0.80mm FR-4 (er=4.35, tanD=0.020)\n"
                f"Wp={p_fr4['W_patch_mm']:.2f}mm, Lp={p_fr4['L_patch_mm']:.2f}mm, y_ins={p_fr4['y_inset_mm']:.2f}mm",
    )
    write_touchstone_s1p(
        os.path.join(DATA_DIR, "patch_array_5g8_ro4350b.s1p"),
        r_ro["freqs_ghz"], r_ro["S11"], z0=50.0,
        comment=f"5.80 GHz 2x1 Corporate-Fed Patch Array on 0.508mm Rogers RO4350B (er=3.48, tanD=0.0037)\n"
                f"Wp={p_ro['W_patch_mm']:.2f}mm, Lp={p_ro['L_patch_mm']:.2f}mm, y_ins={p_ro['y_inset_mm']:.2f}mm",
    )

    # 4. Generate plots & extract beamwidths
    beam_info = make_array_plots(r_init_fr4, r_fr4, m_fr4, r_er_lo, r_er_hi, r_ro, m_ro)

    nt_fr4 = r_fr4["ntff"][0]
    nt_ro = r_ro["ntff"][0]
    summary = {
        "design": "5.80 GHz 2x1 Corporate-Fed Inset Microstrip Patch Array",
        "fr4": {
            "params": p_fr4,
            "metrics_init": extract_metrics(r_init_fr4),
            "metrics_opt": m_fr4,
            "metrics_er_minus5": m_lo,
            "metrics_er_plus5": m_hi,
            "radiation_5g80": {
                "eta_rad_pct": round(nt_fr4["eta_rad"] * 100.0, 2),
                "D_max_dbi": round(nt_fr4["D_max_dbi"], 2),
                "G_max_dbi": round(nt_fr4["G_max_dbi"], 2),
                "G_real_max_dbi": round(nt_fr4["G_real_max_dbi"], 2),
                "hpbw_h_deg": beam_info["hpbw_h_fr4_deg"],
                "hpbw_e_deg": beam_info["hpbw_e_fr4_deg"],
            },
            "grid_shape_fine": list(r_fr4["grid_shape"]),
        },
        "ro4350b": {
            "params": p_ro,
            "metrics_opt": m_ro,
            "radiation_5g80": {
                "eta_rad_pct": round(nt_ro["eta_rad"] * 100.0, 2),
                "D_max_dbi": round(nt_ro["D_max_dbi"], 2),
                "G_max_dbi": round(nt_ro["G_max_dbi"], 2),
                "G_real_max_dbi": round(nt_ro["G_real_max_dbi"], 2),
                "hpbw_h_deg": beam_info["hpbw_h_ro_deg"],
            },
            "grid_shape_fine": list(r_ro["grid_shape"]),
        },
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(DATA_DIR, "patch_array_5g8_results.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nKlaar in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
