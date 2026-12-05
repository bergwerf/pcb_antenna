"""
Physics validation benchmark for the 3D Graded-Mesh FDTD solver:
  1. Center-fed half-wave dipole in free space (~3.0 GHz):
     - Checks input impedance (Z_in ~ 73 + j0 Ohm at resonance)
     - Checks energy conservation (P_rad / P_acc ~ 1.00 and P_far / P_near ~ 1.00)
     - Checks directivity (D_max ~ 2.15 dBi) and E-plane pattern vs Balanis analytical formula
  2. Infinite 50-ohm microstrip transmission line on 0.8 mm FR-4 (er = 4.35):
     - Extends microstrip into X+ CPML and compares FDTD Z0(f) against Hammerstad-Jensen
       with Kirschning-Jansen dispersion across 1.5 - 7.0 GHz.
"""

from __future__ import annotations
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rf_analytics import C0, microstrip_hj, microstrip_width_for_z0
from fdtd_wrapper import FDTDScene, build_graded_axis


def validate_halfwave_dipole() -> dict:
    print("=== Validatie 1: Halvegolf-dipool in vrije ruimte (f0 ~ 3,0 GHz) ===")
    t0 = time.time()
    # Physical length ~0.475 * lambda0 at 3.0 GHz (lambda0 = 100 mm)
    L_mm = 47.0
    gap_mm = 1.0
    x = build_graded_axis([-L_mm / 2, -gap_mm / 2, gap_mm / 2, L_mm / 2],
                          d_fine_mm=1.0, d_coarse_mm=3.0, pad_lo_mm=30.0, pad_hi_mm=30.0, n_pml=8)
    y = build_graded_axis([-0.5, 0.0, 0.5],
                          d_fine_mm=1.0, d_coarse_mm=3.0, pad_lo_mm=30.0, pad_hi_mm=30.0, n_pml=8)
    z = build_graded_axis([-0.5, 0.0, 0.5],
                          d_fine_mm=1.0, d_coarse_mm=3.0, pad_lo_mm=30.0, pad_hi_mm=30.0, n_pml=8)

    scene = FDTDScene(x, y, z, n_pml=8)
    # Thin wire along x at y=0, z=0 with central 1 mm feed gap
    scene.add_pec_wire_x(-L_mm / 2, -gap_mm / 2, 0.0, 0.0)
    scene.add_pec_wire_x(gap_mm / 2, L_mm / 2, 0.0, 0.0)
    scene.set_lumped_port_x(-gap_mm / 2, gap_mm / 2, 0.0, 0.0, 0.0, 0.0, rs=50.0, f0_ghz=0.0, f_max_ghz=6.0)

    # Full spherical grid for far-field power check + E-plane cut (xy plane, theta=pi/2)
    n_th, n_ph = 37, 72
    th_1d = np.linspace(0.0, np.pi, n_th)
    ph_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    TH, PH = np.meshgrid(th_1d, ph_1d, indexing="ij")
    ff_th = TH.ravel()
    ff_ph = PH.ravel()

    freqs_ghz = np.linspace(1.5, 4.5, 301)
    res = scene.run(
        n_steps=4000,
        energy_stop_db=-50.0,
        f_eval_ghz=freqs_ghz,
        ntff_freqs_ghz=[3.0],
        ff_theta=ff_th,
        ff_phi=ff_ph,
        hbox_margin=3,
    )
    elapsed = time.time() - t0

    # Find exact zero-reactance resonance near 3 GHz
    idx_band = np.where((freqs_ghz >= 2.3) & (freqs_ghz <= 3.5))[0]
    X = res["Zin"].imag[idx_band]
    R = res["Zin"].real[idx_band]
    cross = np.where(np.diff(np.sign(X)) > 0)[0]
    if len(cross) > 0:
        c = cross[0]
        f1, f2 = freqs_ghz[idx_band[c]], freqs_ghz[idx_band[c + 1]]
        x1, x2 = X[c], X[c + 1]
        frac = -x1 / (x2 - x1)
        f_res = f1 + frac * (f2 - f1)
        r_res = R[c] + frac * (R[c + 1] - R[c])
    else:
        i_min = idx_band[np.argmin(np.abs(X))]
        f_res = freqs_ghz[i_min]
        r_res = res["Zin"].real[i_min]

    nt = res["ntff"][0]
    U_grid = nt["U"].reshape(n_th, n_ph)
    # Integrate U(th, ph) sin(th) dth dph
    dph = 2.0 * np.pi / n_ph
    p_rad_far = float(np.sum(np.trapezoid(U_grid * np.sin(th_1d)[:, None], th_1d, axis=0)) * dph)
    ratio_far_near = p_rad_far / nt["P_rad_near"]

    # E-plane of x-directed dipole is the xy-plane (theta = pi/2), angle alpha from x-axis is phi
    idx_eq = n_th // 2  # theta = pi/2
    D_eplane_dbi = nt["D_dbi"].reshape(n_th, n_ph)[idx_eq, :]
    # Analytical half-wave dipole pattern wrt dipole axis (alpha = phi)
    alpha = ph_1d
    sin_a = np.sin(alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_anal = np.where(np.abs(sin_a) > 1e-6, np.cos(0.5 * np.pi * np.cos(alpha)) / sin_a, 0.0)
    D_anal_lin = 1.6409 * (f_anal ** 2)
    D_anal_dbi = 10.0 * np.log10(np.maximum(D_anal_lin, 1e-6))

    print(f"  Grid: {res['grid_shape']}, steps: {res['steps_run']}, time: {elapsed:.2f}s")
    print(f"  Resonantie: f_res = {f_res:.3f} GHz, R_in(f_res) = {r_res:.2f} Ohm (theorie: ~73.1 Ohm)")
    print(f"  Energiebehoud: eta_rad = {nt['eta_rad']*100:.2f}%, P_far/P_near = {ratio_far_near:.4f}")
    print(f"  Piekdirectiviteit: D_max = {nt['D_max_dbi']:.2f} dBi (theorie: 2.15 dBi)")

    return {
        "freqs_ghz": freqs_ghz,
        "Zin": res["Zin"],
        "f_res_ghz": float(f_res),
        "r_res_ohm": float(r_res),
        "eta_rad": float(nt["eta_rad"]),
        "p_far_over_near": float(ratio_far_near),
        "D_max_dbi": float(nt["D_max_dbi"]),
        "phi_eplane": ph_1d,
        "D_eplane_dbi": D_eplane_dbi,
        "D_anal_dbi": D_anal_dbi,
    }


def validate_microstrip_50ohm() -> dict:
    print("\n=== Validatie 2: 50 Ohm microstriplijn op 0,8 mm FR-4 (er = 4,35) ===")
    t0 = time.time()
    h_mm = 0.8
    er = 4.35
    w_50 = microstrip_width_for_z0(50.0, h_mm, er, f_ghz=5.8)
    print(f"  Hammerstad-Jensen breedte voor 50,0 Ohm @ 5,8 GHz: W = {w_50:.3f} mm")

    # Extend microstrip straight into X+ CPML to simulate an infinite matched line
    x = build_graded_axis([0.0, 2.0, 20.0],
                          d_fine_mm=0.4, d_coarse_mm=1.0, pad_lo_mm=6.0, pad_hi_mm=0.4, n_pml=8)
    y = build_graded_axis([-w_50 / 2, w_50 / 2],
                          d_fine_mm=w_50 / 16.0, d_coarse_mm=1.5, pad_lo_mm=10.0, pad_hi_mm=10.0, n_pml=8)
    z = build_graded_axis([0.0, h_mm],
                          d_fine_mm=h_mm / 6.0, d_coarse_mm=1.5, pad_lo_mm=2.0, pad_hi_mm=10.0, n_pml=8)

    scene = FDTDScene(x, y, z, n_pml=8)
    x_max_mm = scene.x[-1] * 1e3
    y_min_mm, y_max_mm = scene.y[0] * 1e3, scene.y[-1] * 1e3
    # Full dielectric slab extending into X+ PML
    scene.add_dielectric_box(0.0, x_max_mm, y_min_mm, y_max_mm, 0.0, h_mm, er=er, sigma=0.0)
    # Full ground plane on z = 0 extending into X+ PML
    scene.add_pec_sheet_z(0.0, x_max_mm, y_min_mm, y_max_mm, 0.0)
    # Microstrip trace on z = h_mm starting at x = 2.0 mm extending straight into X+ PML
    scene.add_pec_sheet_z(2.0, x_max_mm, -w_50 / 2, w_50 / 2, h_mm)
    # Vertical lumped 50-ohm port at x = 2.0 mm across full trace width
    scene.set_lumped_port_z(2.0, 2.0, -w_50 / 2, w_50 / 2, 0.0, h_mm, rs=50.0, f0_ghz=0.0, f_max_ghz=9.0)

    freqs_ghz = np.linspace(1.5, 7.0, 221)
    res = scene.run(n_steps=4000, energy_stop_db=-50.0, f_eval_ghz=freqs_ghz)
    elapsed = time.time() - t0

    z0_hj = np.array([microstrip_hj(w_50, h_mm, er, f)[0] for f in freqs_ghz])
    z0_fdtd = np.real(res["Zin"])
    err_ohm = z0_fdtd - z0_hj
    max_s11_db = float(np.max(res["S11_db"]))
    mean_z0 = float(np.mean(z0_fdtd))

    print(f"  Grid: {res['grid_shape']}, steps: {res['steps_run']}, time: {elapsed:.2f}s")
    print(f"  FDTD Re(Z_in) gemiddeld (1,5-7,0 GHz): {mean_z0:.2f} Ohm (theorie: {np.mean(z0_hj):.2f} Ohm)")
    print(f"  Max afwijking t.o.v. Hammerstad-Jensen: {np.max(np.abs(err_ohm)):.2f} Ohm, max |S11| = {max_s11_db:.1f} dB")

    return {
        "freqs_ghz": freqs_ghz,
        "w_50_mm": float(w_50),
        "Zin": res["Zin"],
        "S11_db": res["S11_db"],
        "z0_hj": z0_hj,
        "mean_z0_ohm": mean_z0,
        "max_err_ohm": float(np.max(np.abs(err_ohm))),
        "max_s11_db": max_s11_db,
    }


def make_validation_plot(dip: dict, mstrip: dict, out_path: str) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })
    fig = plt.figure(figsize=(14.0, 5.2), dpi=180)
    gs = fig.add_gridspec(1, 3, wspace=0.30, left=0.06, right=0.97, top=0.77, bottom=0.17)

    # Panel 1: Half-wave dipole input impedance
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(dip["freqs_ghz"], dip["Zin"].real, color="#1d4ed8", lw=1.8, label="Re(Zin) FDTD")
    ax1.plot(dip["freqs_ghz"], dip["Zin"].imag, color="#dc2626", lw=1.6, ls="--", label="Im(Zin) FDTD")
    ax1.axhline(73.1, color="#1d4ed8", lw=0.9, ls=":", alpha=0.8, label="Theorie R = 73,1 Ω")
    ax1.axhline(0.0, color="#444444", lw=0.8)
    ax1.plot([dip["f_res_ghz"]], [dip["r_res_ohm"]], "o", color="#059669", ms=6, zorder=5)
    ax1.annotate(
        f"f_res = {dip['f_res_ghz']:.2f} GHz\nR = {dip['r_res_ohm']:.1f} Ω",
        xy=(dip["f_res_ghz"], dip["r_res_ohm"]),
        xytext=(dip["f_res_ghz"] - 0.95, 130),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", lw=0.8),
    )
    ax1.set_xlim(1.5, 4.5)
    ax1.set_ylim(-200, 250)
    ax1.set_xlabel("Frequentie (GHz)")
    ax1.set_ylabel("Ingangsimpedantie (Ω)")
    ax1.set_title("1a. Halvegolf-dipool: Zin(f)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel 2: Dipole E-plane pattern (polar)
    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    ph = np.append(dip["phi_eplane"], dip["phi_eplane"][0])
    d_fdtd = np.append(dip["D_eplane_dbi"], dip["D_eplane_dbi"][0])
    d_anal = np.append(dip["D_anal_dbi"], dip["D_anal_dbi"][0])
    ax2.plot(ph, np.clip(d_anal, -25, 5), color="#111827", lw=2.2, ls="--", label="Balanis analytisch (2,15 dBi)")
    ax2.plot(ph, np.clip(d_fdtd, -25, 5), color="#2563eb", lw=1.8, label=f"3D FDTD NTFF ({dip['D_max_dbi']:.2f} dBi)")
    ax2.set_ylim(-25, 5)
    ax2.set_yticks([-20, -10, 0])
    ax2.set_yticklabels(["-20", "-10", "0 dBi"], fontsize=7.5)
    ax2.set_title(f"1b. E-vlak stralingspatroon\n(η_rad = {dip['eta_rad']*100:.1f}%, P_ver/P_nabij = {dip['p_far_over_near']:.3f})",
                  fontweight="bold", pad=16)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), fontsize=7.8, framealpha=0.92)

    # Panel 3: 50 Ohm microstrip line vs Hammerstad-Jensen
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(mstrip["freqs_ghz"], mstrip["Zin"].real, color="#1d4ed8", lw=1.9, label="3D FDTD Re(Zin)")
    ax3.plot(mstrip["freqs_ghz"], mstrip["z0_hj"], color="#dc2626", lw=1.7, ls="--", label="Hammerstad-Jensen Z0(f)")
    ax3.fill_between(mstrip["freqs_ghz"], mstrip["z0_hj"] - 2.0, mstrip["z0_hj"] + 2.0,
                     color="#dc2626", alpha=0.10, label="±2 Ω band")
    ax3.set_xlim(1.5, 7.0)
    ax3.set_ylim(42, 58)
    ax3.set_xlabel("Frequentie (GHz)")
    ax3.set_ylabel("Karakteristieke impedantie Z0 (Ω)")
    ax3.set_title(f"2. 50 Ω Microstriplijn (W = {mstrip['w_50_mm']:.2f} mm)\nMax afwijking: {mstrip['max_err_ohm']:.2f} Ω | S11 < {mstrip['max_s11_db']:.1f} dB",
                  fontweight="bold")
    ax3.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.suptitle("Fysische validatie van de 3D FDTD Maxwell-solver tegen analytische referentiemodellen",
                 fontsize=12, fontweight="bold", y=0.97)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nValidatieplot opgeslagen: {out_path}")


if __name__ == "__main__":
    dip = validate_halfwave_dipole()
    mstrip = validate_microstrip_50ohm()
    out_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images", "solver_validatie.png")
    make_validation_plot(dip, mstrip, out_img)
