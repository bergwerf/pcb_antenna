"""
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

# Substraat: 1,6 mm FR-4 (er = 4.40, tan_d = 0.0200)
er = 4.40
kappa = 2 * np.pi * f0 * EPS0 * er * 0.0200
sub = CSX.AddMaterial("FR4", epsilon=er, kappa=kappa)
sub.AddBox([0, 0, 0], [50.00, 32.00, 1.60], priority=1)

# Koper (PEC benadering of Conductingsheet)
cu = CSX.AddMetal("Copper")
# Onderlaag GND (B.Cu, z=0)
cu.AddBox([0, 0, 0], [50.00, 21.00, 0], priority=10)
# Bovenlaag coplanaire GND (F.Cu, z=h)
cu.AddBox([0, 0, 1.60], [15.655, 21.00, 1.60], priority=10)
cu.AddBox([18.145, 0, 1.60], [50.00, 21.00, 1.60], priority=10)
# 50 Ohm CPWG toevoerleiding
cu.AddBox([16.005, 4.0, 1.60], [17.795, 21.00, 1.60], priority=10)
# IFA straler (geoptimaliseerde afmetingen)
cu.AddBox([11.000, 21.00, 1.60], [12.600, 26.560, 1.60], priority=10)
cu.AddBox([16.100, 21.00, 1.60], [17.700, 26.560, 1.60], priority=10)
cu.AddBox([11.000, 24.960, 1.60], [33.300, 26.560, 1.60], priority=10)
# Kortsluit-via aan voet van shorting-stub
cu.AddBox([11.800, 20.500, 0], [11.800, 20.500, 1.60], priority=10)

# 50 Ohm Lumped Port
port = FDTD.AddLumpedPort(1, 50.0, [16.005, 4.0, 0], [17.795, 4.0, 1.60], "z", 1.0, priority=20)

# Mesh generatie & NF2FF
mesh.AddLine("x", [-30, 0, 11.000, 12.600, 15.655, 16.005, 17.795, 18.145, 33.300, 50.00, 80.00])
mesh.AddLine("y", [-30, 0, 4.0, 21.00, 24.960, 26.560, 32.00, 62.00])
mesh.AddLine("z", [-30, 0, 1.60, 30])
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
print(f"openEMS IFA resonantie: f_res = {freqs[idx]/1e9:.3f} GHz, |S11| = {s11_db[idx]:.1f} dB")
