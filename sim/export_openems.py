"""
Generates standalone openEMS (CSXCAD + openEMS) Python verification scripts
directly from the EM-optimized parameters in data/*.json so any RF engineer
can independently cross-verify both PCB antennas in openEMS.
"""

from __future__ import annotations
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
SIM_DIR = os.path.join(ROOT, "sim")


def export_ifa_openems() -> str:
    with open(os.path.join(DATA_DIR, "ifa_2g45_results.json"), encoding="utf-8") as fp:
        p = json.load(fp)["params"]

    xs0 = p["X_short_mm"]
    wt = p["W_trace_mm"]
    xf0 = xs0 + p["D_tap_mm"]
    xfc = xf0 + 0.5 * wt
    wcp = p["W_cpwg_mm"]
    gap = p["CPWG_gap_mm"]
    xcp0, xcp1 = xfc - 0.5 * wcp, xfc + 0.5 * wcp
    xg0, xg1 = xcp0 - gap, xcp1 + gap
    gnd_y = p["GND_y_top_mm"]
    y_arm0 = gnd_y + p["H_arm_mm"] - wt
    y_arm1 = gnd_y + p["H_arm_mm"]
    x_tip = xs0 + p["L_arm_mm"]

    code = f'''"""
Onafhankelijk openEMS kruisvalidatie-script voor Ontwerp 1:
  2,45 GHz Planar Inverted-F PCB Trace Antenne (IFA) op 1,6 mm FR-4
Vereist: CSXCAD, openEMS (https://openems.de)
"""
import os
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import EPS0, C0

f0 = 2.445e9
fc = 1.2e9
unit = 1e-3  # mm

FDTD = openEMS(NrTS=20000, EndCriteria=1e-4)
FDTD.SetGaussExcite(f0, fc)
FDTD.SetBoundaryCond(["PML_8"] * 6)

CSX = ContinuousStructure()
FDTD.SetCSX(CSX)
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(unit)

# Substraat: 1,6 mm FR-4 (er = {p["er"]:.2f}, tan_d = {p["tan_d"]:.4f})
er = {p["er"]:.2f}
kappa = 2 * np.pi * f0 * EPS0 * er * {p["tan_d"]:.4f}
sub = CSX.AddMaterial("FR4", epsilon=er, kappa=kappa)
sub.AddBox([0, 0, 0], [{p["board_w_mm"]:.2f}, {p["board_h_mm"]:.2f}, {p["h_sub_mm"]:.2f}], priority=1)

# Koper (PEC benadering of Conductingsheet)
cu = CSX.AddMetal("Copper")
# Onderlaag GND (B.Cu, z=0)
cu.AddBox([0, 0, 0], [{p["board_w_mm"]:.2f}, {gnd_y:.2f}, 0], priority=10)
# Bovenlaag coplanaire GND (F.Cu, z=h)
cu.AddBox([0, 0, {p["h_sub_mm"]:.2f}], [{xg0:.3f}, {gnd_y:.2f}, {p["h_sub_mm"]:.2f}], priority=10)
cu.AddBox([{xg1:.3f}, 0, {p["h_sub_mm"]:.2f}], [{p["board_w_mm"]:.2f}, {gnd_y:.2f}, {p["h_sub_mm"]:.2f}], priority=10)
# 50 Ohm CPWG toevoerleiding
cu.AddBox([{xcp0:.3f}, 4.0, {p["h_sub_mm"]:.2f}], [{xcp1:.3f}, {gnd_y:.2f}, {p["h_sub_mm"]:.2f}], priority=10)
# IFA straler (geoptimaliseerde afmetingen)
cu.AddBox([{xs0:.3f}, {gnd_y:.2f}, {p["h_sub_mm"]:.2f}], [{xs0+wt:.3f}, {y_arm1:.3f}, {p["h_sub_mm"]:.2f}], priority=10)
cu.AddBox([{xf0:.3f}, {gnd_y:.2f}, {p["h_sub_mm"]:.2f}], [{xf0+wt:.3f}, {y_arm1:.3f}, {p["h_sub_mm"]:.2f}], priority=10)
cu.AddBox([{xs0:.3f}, {y_arm0:.3f}, {p["h_sub_mm"]:.2f}], [{x_tip:.3f}, {y_arm1:.3f}, {p["h_sub_mm"]:.2f}], priority=10)
# Kortsluit-via aan voet van shorting-stub
cu.AddBox([{xs0+0.5*wt:.3f}, {gnd_y-0.5:.3f}, 0], [{xs0+0.5*wt:.3f}, {gnd_y-0.5:.3f}, {p["h_sub_mm"]:.2f}], priority=10)

# 50 Ohm Lumped Port
port = FDTD.AddLumpedPort(1, 50.0, [{xcp0:.3f}, 4.0, 0], [{xcp1:.3f}, 4.0, {p["h_sub_mm"]:.2f}], "z", 1.0, priority=20)

# Mesh generatie & NF2FF
mesh.AddLine("x", [-30, 0, {xs0:.3f}, {xs0+wt:.3f}, {xg0:.3f}, {xcp0:.3f}, {xcp1:.3f}, {xg1:.3f}, {x_tip:.3f}, {p["board_w_mm"]:.2f}, {p["board_w_mm"]+30:.2f}])
mesh.AddLine("y", [-30, 0, 4.0, {gnd_y:.2f}, {y_arm0:.3f}, {y_arm1:.3f}, {p["board_h_mm"]:.2f}, {p["board_h_mm"]+30:.2f}])
mesh.AddLine("z", [-30, 0, {p["h_sub_mm"]:.2f}, 30])
mesh.SmoothMeshLines("all", 2.0, 1.3)

nf2ff = FDTD.CreateNF2FFBox()
sim_path = "openems_ifa_2g45_sim"
os.makedirs(sim_path, exist_ok=True)
FDTD.Run(sim_path)

freqs = np.linspace(1.5e9, 3.5e9, 401)
port.CalcPort(sim_path, freqs)
s11 = port.uf_ref / port.uf_inc
s11_db = 20 * np.log10(np.abs(s11))
idx = np.argmin(s11_db)
print(f"openEMS IFA resonantie: f_res = {{freqs[idx]/1e9:.3f}} GHz, |S11| = {{s11_db[idx]:.1f}} dB")
'''
    out = os.path.join(SIM_DIR, "openems_ifa_2g45.py")
    with open(out, "w", encoding="utf-8") as fp:
        fp.write(code)
    return out


def export_patch_array_openems() -> str:
    with open(os.path.join(DATA_DIR, "patch_array_5g8_results.json"), encoding="utf-8") as fp:
        p = json.load(fp)["fr4"]["params"]

    bw, bh, h = p["board_w_mm"], p["board_h_mm"], p["h_sub_mm"]
    w50, w100 = p["w_50_mm"], p["w_100_mm"]
    Wp, Lp, yi = p["W_patch_mm"], p["L_patch_mm"], p["y_inset_mm"]
    g = p["inset_gap_mm"]
    yp0, yT = p["y_patch0_mm"], p["y_tjunct_mm"]
    xc_l, xc_r = -p["elem_spacing_mm"] / 2.0, p["elem_spacing_mm"] / 2.0

    code = f'''"""
Onafhankelijk openEMS kruisvalidatie-script voor Ontwerp 2:
  5,80 GHz 2x1 Corporate-Fed Inset Microstrip Patch Array op 0,80 mm FR-4
Vereist: CSXCAD, openEMS (https://openems.de)
"""
import os
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import EPS0

f0 = 5.80e9
fc = 2.0e9
unit = 1e-3  # mm

FDTD = openEMS(NrTS=20000, EndCriteria=1e-4)
FDTD.SetGaussExcite(f0, fc)
FDTD.SetBoundaryCond(["PML_8"] * 6)

CSX = ContinuousStructure()
FDTD.SetCSX(CSX)
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(unit)

er = {p["er"]:.2f}
kappa = 2 * np.pi * f0 * EPS0 * er * {p["tan_d"]:.4f}
sub = CSX.AddMaterial("FR4", epsilon=er, kappa=kappa)
sub.AddBox([{-bw/2:.2f}, 0, 0], [{bw/2:.2f}, {bh:.2f}, {h:.2f}], priority=1)

cu = CSX.AddMetal("Copper")
# Volledig massavlak op B.Cu (z=0)
cu.AddBox([{-bw/2:.2f}, 0, 0], [{bw/2:.2f}, {bh:.2f}, 0], priority=10)
# 50 Ohm stam en 100 Ohm symmetrische T-splitsing op F.Cu (z=h)
cu.AddBox([{-w50/2:.3f}, 2.5, {h:.2f}], [{w50/2:.3f}, {yT+w100/2:.3f}, {h:.2f}], priority=10)
cu.AddBox([{xc_l-w100/2:.3f}, {yT-w100/2:.3f}, {h:.2f}], [{xc_r+w100/2:.3f}, {yT+w100/2:.3f}, {h:.2f}], priority=10)

# Twee inset-fed microstrip patches
for xc in ({xc_l:.3f}, {xc_r:.3f}):
    cu.AddBox([xc - {Wp/2:.3f}, {yp0:.3f}, {h:.2f}], [xc - {w100/2+g:.3f}, {yp0+yi:.3f}, {h:.2f}], priority=10)
    cu.AddBox([xc + {w100/2+g:.3f}, {yp0:.3f}, {h:.2f}], [xc + {Wp/2:.3f}, {yp0+yi:.3f}, {h:.2f}], priority=10)
    cu.AddBox([xc - {Wp/2:.3f}, {yp0+yi:.3f}, {h:.2f}], [xc + {Wp/2:.3f}, {yp0+Lp:.3f}, {h:.2f}], priority=10)
    cu.AddBox([xc - {w100/2:.3f}, {yT-w100/2:.3f}, {h:.2f}], [xc + {w100/2:.3f}, {yp0+yi:.3f}, {h:.2f}], priority=10)

port = FDTD.AddLumpedPort(1, 50.0, [{-w50/2:.3f}, 2.5, 0], [{w50/2:.3f}, 2.5, {h:.2f}], "z", 1.0, priority=20)

mesh.AddLine("x", [{-bw/2-15:.1f}, {-bw/2:.1f}, {xc_l-Wp/2:.3f}, {xc_l+Wp/2:.3f}, {-w50/2:.3f}, {w50/2:.3f}, {xc_r-Wp/2:.3f}, {xc_r+Wp/2:.3f}, {bw/2:.1f}, {bw/2+15:.1f}])
mesh.AddLine("y", [-15, 0, 2.5, {yT-w100/2:.3f}, {yT+w100/2:.3f}, {yp0:.3f}, {yp0+yi:.3f}, {yp0+Lp:.3f}, {bh:.1f}, {bh+15:.1f}])
mesh.AddLine("z", [-15, 0, {h:.2f}, 15])
mesh.SmoothMeshLines("all", 1.2, 1.3)

nf2ff = FDTD.CreateNF2FFBox()
sim_path = "openems_patch_5g8_sim"
os.makedirs(sim_path, exist_ok=True)
FDTD.Run(sim_path)

freqs = np.linspace(4.5e9, 7.0e9, 501)
port.CalcPort(sim_path, freqs)
s11 = port.uf_ref / port.uf_inc
s11_db = 20 * np.log10(np.abs(s11))
idx = np.argmin(s11_db)
print(f"openEMS 5,8 GHz Array resonantie: f_res = {{freqs[idx]/1e9:.3f}} GHz, |S11| = {{s11_db[idx]:.1f}} dB")
'''
    out = os.path.join(SIM_DIR, "openems_patch_array_5g8.py")
    with open(out, "w", encoding="utf-8") as fp:
        fp.write(code)
    return out


if __name__ == "__main__":
    p1 = export_ifa_openems()
    p2 = export_patch_array_openems()
    print(f"openEMS scripts geëxporteerd:\n  - {p1}\n  - {p2}")
