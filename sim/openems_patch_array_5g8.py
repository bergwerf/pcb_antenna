"""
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

er = 4.35
kappa = 2 * np.pi * f0 * EPS0 * er * 0.0200
sub = CSX.AddMaterial("FR4", epsilon=er, kappa=kappa)
sub.AddBox([-33.00, 0, 0], [33.00, 42.00, 0.80], priority=1)

cu = CSX.AddMetal("Copper")
# Volledig massavlak op B.Cu (z=0)
cu.AddBox([-33.00, 0, 0], [33.00, 42.00, 0], priority=10)
# 50 Ohm stam en 100 Ohm symmetrische T-splitsing op F.Cu (z=h)
cu.AddBox([-0.760, 2.5, 0.80], [0.760, 10.675, 0.80], priority=10)
cu.AddBox([-15.675, 10.325, 0.80], [15.675, 10.675, 0.80], priority=10)

# Twee inset-fed microstrip patches
for xc in (-15.500, 15.500):
    cu.AddBox([xc - 7.900, 17.500, 0.80], [xc - 0.775, 19.340, 0.80], priority=10)
    cu.AddBox([xc + 0.775, 17.500, 0.80], [xc + 7.900, 19.340, 0.80], priority=10)
    cu.AddBox([xc - 7.900, 19.340, 0.80], [xc + 7.900, 29.160, 0.80], priority=10)
    cu.AddBox([xc - 0.175, 10.325, 0.80], [xc + 0.175, 19.340, 0.80], priority=10)

port = FDTD.AddLumpedPort(1, 50.0, [-0.760, 2.5, 0], [0.760, 2.5, 0.80], "z", 1.0, priority=20)

mesh.AddLine("x", [-48.0, -33.0, -23.400, -7.600, -0.760, 0.760, 7.600, 23.400, 33.0, 48.0])
mesh.AddLine("y", [-15, 0, 2.5, 10.325, 10.675, 17.500, 19.340, 29.160, 42.0, 57.0])
mesh.AddLine("z", [-15, 0, 0.80, 15])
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
print(f"openEMS 5,8 GHz Array resonantie: f_res = {freqs[idx]/1e9:.3f} GHz, |S11| = {s11_db[idx]:.1f} dB")
