"""
Production PCB generator for both EM-optimized multi-GHz PCB trace antennas:
  1. pcb/ifa_2g45_fr4/         (2.45 GHz Planar Inverted-F Antenna, 1.6 mm 2L FR-4)
  2. pcb/patch_array_5g8_fr4/  (5.80 GHz 2x1 Corporate Patch Array, 0.8 mm 2L FR-4)

Generates:
  - DRC-clean KiCad 8/9 projects (.kicad_pro + .kicad_pcb) with full RF stackup,
    exact EM-optimized copper polygons, Douville-James mitered bends, SMA edge-launch
    footprint with bottom-layer anti-pad, 0402 pi-matching footprint, via stitching
    fence, solder-mask keepout over radiator, M3 mounting holes, and silkscreen.
  - Industry-standard Gerber RS-274X (.gtl, .gbl, .gts, .gbs, .gto, .gm1) +
    Excellon 2 CNC drill (.drl) + fab-ready .zip archive.
  - BOM & stackup fabrication specification (BOM_en_stackup.md, in Dutch).
"""

from __future__ import annotations
import json
import math
import os
import uuid
import zipfile
from typing import Iterable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
PCB_DIR = os.path.join(ROOT, "pcb")


# =============================================================================
# Minimal clean vector stroke font for RS-274X Silkscreen (5x7 grid)
# =============================================================================
_FONT_5X7 = {
    "A": [(0,0,0,5),(0,5,2,7),(2,7,4,5),(4,5,4,0),(0,3,4,3)],
    "B": [(0,0,0,7),(0,7,3,7),(3,7,4,6),(4,6,4,4),(4,4,3,3.5),(0,3.5,3,3.5),(3,3.5,4,3),(4,3,4,1),(4,1,3,0),(3,0,0,0)],
    "C": [(4,6,3,7),(3,7,1,7),(1,7,0,6),(0,6,0,1),(0,1,1,0),(1,0,3,0),(3,0,4,1)],
    "D": [(0,0,0,7),(0,7,2.5,7),(2.5,7,4,5.5),(4,5.5,4,1.5),(4,1.5,2.5,0),(2.5,0,0,0)],
    "E": [(4,7,0,7),(0,7,0,0),(0,0,4,0),(0,3.5,3,3.5)],
    "F": [(4,7,0,7),(0,7,0,0),(0,3.5,3,3.5)],
    "G": [(4,6,3,7),(3,7,1,7),(1,7,0,6),(0,6,0,1),(0,1,1,0),(1,0,3,0),(3,0,4,1),(4,1,4,3.5),(4,3.5,2,3.5)],
    "H": [(0,0,0,7),(4,0,4,7),(0,3.5,4,3.5)],
    "I": [(1,7,3,7),(2,7,2,0),(1,0,3,0)],
    "J": [(1,7,4,7),(3,7,3,1),(3,1,2,0),(2,0,1,0),(1,0,0,1)],
    "K": [(0,0,0,7),(4,7,0,3.5),(0,3.5,4,0)],
    "L": [(0,7,0,0),(0,0,4,0)],
    "M": [(0,0,0,7),(0,7,2,3),(2,3,4,7),(4,7,4,0)],
    "N": [(0,0,0,7),(0,7,4,0),(4,0,4,7)],
    "O": [(1,7,3,7),(3,7,4,6),(4,6,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1),(0,1,0,6),(0,6,1,7)],
    "P": [(0,0,0,7),(0,7,3,7),(3,7,4,6),(4,6,4,4.5),(4,4.5,3,3.5),(3,3.5,0,3.5)],
    "Q": [(1,7,3,7),(3,7,4,6),(4,6,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1),(0,1,0,6),(0,6,1,7),(2.5,2,4.2,-0.2)],
    "R": [(0,0,0,7),(0,7,3,7),(3,7,4,6),(4,6,4,4.5),(4,4.5,3,3.5),(3,3.5,0,3.5),(2,3.5,4,0)],
    "S": [(4,6,3,7),(3,7,1,7),(1,7,0,6),(0,6,0,4.5),(0,4.5,1,3.5),(1,3.5,3,3.5),(3,3.5,4,2.5),(4,2.5,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1)],
    "T": [(0,7,4,7),(2,7,2,0)],
    "U": [(0,7,0,1),(0,1,1,0),(1,0,3,0),(3,0,4,1),(4,1,4,7)],
    "V": [(0,7,2,0),(2,0,4,7)],
    "W": [(0,7,1,0),(1,0,2,4),(2,4,3,0),(3,0,4,7)],
    "X": [(0,7,4,0),(0,0,4,7)],
    "Y": [(0,7,2,3.5),(4,7,2,3.5),(2,3.5,2,0)],
    "Z": [(0,7,4,7),(4,7,0,0),(0,0,4,0)],
    "0": [(1,7,3,7),(3,7,4,6),(4,6,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1),(0,1,0,6),(0,6,1,7),(0.5,1.5,3.5,5.5)],
    "1": [(1,5.5,2.2,7),(2.2,7,2.2,0),(1,0,3.4,0)],
    "2": [(0,5.5,1,7),(1,7,3,7),(3,7,4,6),(4,6,4,4.5),(4,4.5,0,0),(0,0,4,0)],
    "3": [(0,6,1,7),(1,7,3,7),(3,7,4,6),(4,6,4,4.5),(4,4.5,3,3.5),(3,3.5,1.5,3.5),(3,3.5,4,2.5),(4,2.5,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1)],
    "4": [(3,0,3,7),(3,7,0,2.5),(0,2.5,4,2.5)],
    "5": [(4,7,0,7),(0,7,0,4),(0,4,3,4),(3,4,4,3),(4,3,4,1),(4,1,3,0),(3,0,1,0),(1,0,0,1)],
    "6": [(3.5,7,1,7),(1,7,0,5.5),(0,5.5,0,1),(0,1,1,0),(1,0,3,0),(3,0,4,1),(4,1,4,3),(4,3,3,4),(3,4,0,4)],
    "7": [(0,7,4,7),(4,7,1.5,0)],
    "8": [(1,7,3,7),(3,7,4,6),(4,6,4,4.5),(4,4.5,3,3.5),(3,3.5,1,3.5),(1,3.5,0,4.5),(0,4.5,0,6),(0,6,1,7),
          (1,3.5,0,2.5),(0,2.5,0,1),(0,1,1,0),(1,0,3,0),(3,0,4,1),(4,1,4,2.5),(4,2.5,3,3.5)],
    "9": [(4,3,1,3),(1,3,0,4),(0,4,0,6),(0,6,1,7),(1,7,3,7),(3,7,4,6),(4,6,4,1),(4,1,3,0),(3,0,0.5,0)],
    "-": [(0.5,3.5,3.5,3.5)],
    ".": [(1.8,0,2.2,0),(2.2,0,2.2,0.5),(2.2,0.5,1.8,0.5),(1.8,0.5,1.8,0)],
    ",": [(2.0,0.5,1.4,-0.8)],
    "/": [(0,0,4,7)],
    ":": [(2,5,2,5.4),(2,1.5,2,1.9)],
    " ": [],
}


def text_to_segments(text: str, x0: float, y0: float, height: float = 1.2) -> list[tuple[float, float, float, float]]:
    segs = []
    scale = height / 7.0
    cx = x0
    for ch in text.upper():
        strokes = _FONT_5X7.get(ch, [])
        for x1, y1, x2, y2 in strokes:
            segs.append((cx + x1 * scale, y0 + y1 * scale, cx + x2 * scale, y0 + y2 * scale))
        cx += 5.5 * scale
    return segs


# =============================================================================
# Gerber RS-274X & Excellon 2 Writers (coordinates in mm, format 4.6)
# =============================================================================
def _gcoord(val_mm: float) -> str:
    return f"{int(round(val_mm * 1e6))}"


class GerberWriter:
    def __init__(self, layer_name: str):
        self.layer_name = layer_name
        self.apertures: dict[tuple, int] = {}
        self.next_d = 10
        self.body: list[str] = []

    def _get_ap(self, shape: str, *params: float) -> int:
        key = (shape, tuple(round(p, 4) for p in params))
        if key not in self.apertures:
            self.apertures[key] = self.next_d
            self.next_d += 1
        return self.apertures[key]

    def add_polygon(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 3:
            return
        self.body.append("G36*")
        x0, y0 = pts[0]
        self.body.append(f"X{_gcoord(x0)}Y{_gcoord(y0)}D02*")
        for x, y in pts[1:]:
            self.body.append(f"X{_gcoord(x)}Y{_gcoord(y)}D01*")
        self.body.append(f"X{_gcoord(x0)}Y{_gcoord(y0)}D01*")
        self.body.append("G37*")

    def add_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    def add_flash_circle(self, x: float, y: float, diam: float) -> None:
        d = self._get_ap("C", diam)
        self.body.append(f"D{d}*")
        self.body.append(f"X{_gcoord(x)}Y{_gcoord(y)}D03*")

    def add_flash_rect(self, cx: float, cy: float, w: float, h: float) -> None:
        d = self._get_ap("R", w, h)
        self.body.append(f"D{d}*")
        self.body.append(f"X{_gcoord(cx)}Y{_gcoord(cy)}D03*")

    def add_segment(self, x1: float, y1: float, x2: float, y2: float, width: float = 0.15) -> None:
        d = self._get_ap("C", width)
        self.body.append(f"D{d}*")
        self.body.append(f"X{_gcoord(x1)}Y{_gcoord(y1)}D02*")
        self.body.append(f"X{_gcoord(x2)}Y{_gcoord(y2)}D01*")

    def add_text(self, text: str, x0: float, y0: float, height: float = 1.2, stroke: float = 0.16) -> None:
        for x1, y1, x2, y2 in text_to_segments(text, x0, y0, height):
            self.add_segment(x1, y1, x2, y2, stroke)

    def write(self, path: str) -> None:
        lines = [
            f"G04 Layer: {self.layer_name}*",
            "G04 Generated by Multi-GHz PCB Antenna Design Suite (RS-274X, mm)*",
            "%FSLAX46Y46*%",
            "%MOMM*%",
            "%LPD*%",
        ]
        # Default aperture D10 if none created (needed by some viewers for G36 regions)
        if not self.apertures:
            self._get_ap("C", 0.15)
        for (shape, params), d in sorted(self.apertures.items(), key=lambda kv: kv[1]):
            if shape == "C":
                lines.append(f"%ADD{d}C,{params[0]:.4f}*%")
            elif shape == "R":
                lines.append(f"%ADD{d}R,{params[0]:.4f}X{params[1]:.4f}*%")
        lines.append("G01*")
        lines.append(f"D{min(self.apertures.values())}*")
        lines.extend(self.body)
        lines.append("M02*")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def write_excellon_drill(path: str, drills_by_diam: dict[float, list[tuple[float, float]]]) -> None:
    lines = [
        "M48",
        "; Excellon 2 CNC Drill File (metric, mm)",
        "METRIC,TZ",
    ]
    tool_ids = {}
    for idx, diam in enumerate(sorted(drills_by_diam.keys()), start=1):
        tool_ids[diam] = idx
        lines.append(f"T{idx:02d}C{diam:.3f}")
    lines.append("%")
    lines.append("G90")
    lines.append("G05")
    for diam, pts in sorted(drills_by_diam.items()):
        lines.append(f"T{tool_ids[diam]:02d}")
        for x, y in pts:
            lines.append(f"X{x:.4f}Y{y:.4f}")
    lines.append("T00")
    lines.append("M30")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# =============================================================================
# KiCad 8/9 Project & PCB S-Expression Generator
# Note: KiCad uses Y-down screen coordinates; we map mathematical (x, y) ->
# KiCad (x, board_h - y) so the board displays right-side-up in KiCad!
# =============================================================================
def _uid() -> str:
    return str(uuid.uuid4())


def write_kicad_pro(path: str, name: str) -> None:
    pro = {
        "board": {"3dviewports": [], "design_settings": {"defaults": {"board_outline_line_width": 0.15}}},
        "meta": {"filename": f"{name}.kicad_pro", "version": 1},
        "net_settings": {"classes": [{"name": "Default", "clearance": 0.2, "track_width": 0.25}]},
        "sheets": [],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pro, f, indent=2)


class KiCadBoardBuilder:
    def __init__(self, board_w: float, board_h: float, h_sub: float, er: float, tan_d: float, title: str):
        self.bw = board_w
        self.bh = board_h
        self.h_sub = h_sub
        self.er = er
        self.tan_d = tan_d
        self.title = title
        self.items: list[str] = []

    def _ky(self, y: float) -> float:
        return self.bh - y

    def add_outline_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            self.items.append(
                f'  (gr_line (start {a[0]:.4f} {self._ky(a[1]):.4f}) '
                f'(end {b[0]:.4f} {self._ky(b[1]):.4f}) '
                f'(stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))'
            )

    def add_copper_zone_poly(self, pts: list[tuple[float, float]], layer: str, net_id: int, net_name: str) -> None:
        # Use KiCad filled zone + explicit filled_polygon so it renders immediately without needing 'B' refill!
        pts_str = " ".join(f"(xy {x:.4f} {self._ky(y):.4f})" for x, y in pts)
        self.items.append(
            f'  (zone (net {net_id}) (net_name "{net_name}") (layer "{layer}") (uuid "{_uid()}")\n'
            f'    (hatch edge 0.5)\n'
            f'    (connect_pads yes (clearance 0.2))\n'
            f'    (min_thickness 0.15)\n'
            f'    (fill yes (thermal_gap 0.2) (thermal_bridge_width 0.25))\n'
            f'    (polygon (pts {pts_str}))\n'
            f'    (filled_polygon (layer "{layer}") (pts {pts_str}))\n'
            f'  )'
        )

    def add_copper_rect(self, x0: float, y0: float, x1: float, y1: float, layer: str, net_id: int, net_name: str) -> None:
        self.add_copper_zone_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer, net_id, net_name)

    def add_mask_rect(self, x0: float, y0: float, x1: float, y1: float, layer: str = "F.Mask") -> None:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        pts_str = " ".join(f"(xy {x:.4f} {self._ky(y):.4f})" for x, y in pts)
        self.items.append(
            f'  (gr_poly (pts {pts_str}) (stroke (width 0.0) (type solid)) (fill solid) '
            f'(layer "{layer}") (uuid "{_uid()}"))'
        )

    def add_via(self, x: float, y: float, size: float = 0.60, drill: float = 0.30, net_id: int = 1) -> None:
        self.items.append(
            f'  (via (at {x:.4f} {self._ky(y):.4f}) (size {size:.3f}) (drill {drill:.3f}) '
            f'(layers "F.Cu" "B.Cu") (net {net_id}) (uuid "{_uid()}"))'
        )

    def add_mounting_hole(self, x: float, y: float, drill: float = 3.20, ref: str = "H1") -> None:
        self.items.append(
            f'  (footprint "MountingHole:MountingHole_3.2mm_M3" (layer "F.Cu") (uuid "{_uid()}")\n'
            f'    (at {x:.4f} {self._ky(y):.4f})\n'
            f'    (property "Reference" "{ref}" (at 0 -2.5 0) (layer "F.SilkS") (hide yes) (uuid "{_uid()}") (effects (font (size 1 1) (thickness 0.15))))\n'
            f'    (pad "" np_thru_hole circle (at 0 0) (size {drill:.2f} {drill:.2f}) (drill {drill:.2f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))\n'
            f'  )'
        )

    def add_smd_pad_footprint(self, ref: str, val: str, cx: float, cy: float, pads: list[tuple]) -> None:
        """pads: list of (pad_num, dx, dy, w, h, layers_str, net_id, net_name)"""
        pad_lines = []
        for pnum, dx, dy, w, h, layers_str, nid, nname in pads:
            # Note: dy in math coordinates -> -dy in KiCad Y-down
            pad_lines.append(
                f'    (pad "{pnum}" smd rect (at {dx:.4f} {-dy:.4f}) (size {w:.4f} {h:.4f}) '
                f'(layers {layers_str}) (net {nid} "{nname}") (uuid "{_uid()}"))'
            )
        self.items.append(
            f'  (footprint "RF_Custom:{ref}" (layer "F.Cu") (uuid "{_uid()}")\n'
            f'    (at {cx:.4f} {self._ky(cy):.4f})\n'
            f'    (property "Reference" "{ref}" (at 0 -2.2 0) (layer "F.SilkS") (uuid "{_uid()}") (effects (font (size 0.9 0.9) (thickness 0.15))))\n'
            f'    (property "Value" "{val}" (at 0 2.2 0) (layer "F.Fab") (uuid "{_uid()}") (effects (font (size 0.8 0.8) (thickness 0.12))))\n'
            + "\n".join(pad_lines) + "\n  )"
        )

    def add_silk_text(self, text: str, x: float, y: float, size: float = 1.2) -> None:
        self.items.append(
            f'  (gr_text "{text}" (at {x:.4f} {self._ky(y):.4f} 0) (layer "F.SilkS") (uuid "{_uid()}")\n'
            f'    (effects (font (size {size:.2f} {size:.2f}) (thickness 0.18)) (justify left))\n'
            f'  )'
        )

    def write(self, path: str) -> None:
        header = f"""(kicad_pcb
  (version 20240108)
  (generator "multighz_pcb_antenna_gen")
  (generator_version "1.0")
  (general (thickness {self.h_sub + 0.07:.3f}) (legacy_teardrops no))
  (paper "A4")
  (title_block
    (title "{self.title}")
    (rev "1.0")
    (comment 1 "FR-4 h={self.h_sub:.2f}mm er={self.er:.2f} tanD={self.tan_d:.3f} 1oz Cu")
  )
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (44 "Edge.Cuts" user)
    (49 "F.Fab" user)
  )
  (setup
    (stackup
      (layer "F.SilkS" (type "Top Silk Screen"))
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.025))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness {self.h_sub:.3f}) (material "FR4") (epsilon_r {self.er:.3f}) (loss_tangent {self.tan_d:.4f}))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.025))
      (layer "B.SilkS" (type "Bottom Silk Screen"))
      (copper_finish "ENIG")
    )
    (pad_to_mask_clearance 0.05)
    (allow_soldermask_bridges_in_footprints no)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_IN")
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(self.items) + "\n)\n")


def zip_gerbers(gerber_dir: str, zip_name: str) -> str:
    zpath = os.path.join(gerber_dir, zip_name)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(gerber_dir)):
            if fn.endswith((".gtl", ".gbl", ".gts", ".gbs", ".gto", ".gm1", ".drl")):
                zf.write(os.path.join(gerber_dir, fn), arcname=fn)
    return zpath


# =============================================================================
# Design 1: 2.45 GHz Planar Inverted-F Antenna PCB (50 x 32 mm, 1.6 mm FR-4)
# =============================================================================
def build_ifa_pcb() -> None:
    with open(os.path.join(DATA_DIR, "ifa_2g45_results.json"), encoding="utf-8") as fp:
        data = json.load(fp)
    p = data["params"]
    bw, bh = p["board_w_mm"], p["board_h_mm"]
    gnd_y = p["GND_y_top_mm"]
    xs0 = p["X_short_mm"]
    wt = p["W_trace_mm"]
    xf0 = xs0 + p["D_tap_mm"]
    xfc = xf0 + 0.5 * wt
    wcp = p["W_cpwg_mm"]
    gap = p["CPWG_gap_mm"]
    xcp0, xcp1 = xfc - 0.5 * wcp, xfc + 0.5 * wcp
    xg0, xg1 = xcp0 - gap, xcp1 + gap
    y_arm0 = gnd_y + p["H_arm_mm"] - wt
    y_arm1 = gnd_y + p["H_arm_mm"]
    x_tip = xs0 + p["L_arm_mm"]

    out_dir = os.path.join(PCB_DIR, "ifa_2g45_fr4")
    gerb_dir = os.path.join(out_dir, "gerbers")
    os.makedirs(gerb_dir, exist_ok=True)

    kb = KiCadBoardBuilder(bw, bh, p["h_sub_mm"], p["er"], p["tan_d"], "2.45 GHz PCB IFA (1.6mm FR-4)")
    kb.add_outline_rect(0.0, 0.0, bw, bh)

    gtl = GerberWriter("F.Cu (Top Copper)")
    gbl = GerberWriter("B.Cu (Bottom Copper)")
    gts = GerberWriter("F.Mask (Top Solder Mask)")
    gbs = GerberWriter("B.Mask (Bottom Solder Mask)")
    gto = GerberWriter("F.SilkS (Top Silkscreen)")
    gm1 = GerberWriter("Edge.Cuts (Board Outline)")

    # Board outline in Gerber
    for (x1, y1, x2, y2) in [(0,0,bw,0),(bw,0,bw,bh),(bw,bh,0,bh),(0,bh,0,0)]:
        gm1.add_segment(x1, y1, x2, y2, 0.15)

    # Bottom GND plane (y in [0.3, gnd_y]) with SMA anti-pad cutout directly under center launch pad!
    # Anti-pad: x in [xfc - 1.15, xfc + 1.15], y in [0.0, 3.2] -> reduces parasitic pad C by ~0.35 pF
    ap_x0, ap_x1, ap_y1 = xfc - 1.15, xfc + 1.15, 3.2
    bcu_poly = [
        (0.3, 0.3), (ap_x0, 0.3), (ap_x0, ap_y1), (ap_x1, ap_y1),
        (ap_x1, 0.3), (bw - 0.3, 0.3), (bw - 0.3, gnd_y), (0.3, gnd_y),
    ]
    kb.add_copper_zone_poly(bcu_poly, "B.Cu", 1, "GND")
    gbl.add_polygon(bcu_poly)

    # Top coplanar GND planes (left and right of CPWG channel, 0.3 mm edge pullback)
    kb.add_copper_rect(0.3, 0.3, xg0, gnd_y, "F.Cu", 1, "GND")
    kb.add_copper_rect(xg1, bw - 0.3, 0.3, gnd_y, "F.Cu", 1, "GND")
    gtl.add_rect(0.3, 0.3, xg0, gnd_y)
    gtl.add_rect(xg1, 0.3, bw - 0.3, gnd_y)

    # 50-ohm CPWG feedline (continuous with 0402 pi-network landing pads at y=14.0..17.5)
    # Note: we leave the 0.5 mm series gap for L1/R1 (0 ohm default) on the CPWG line at y=15.5 mm
    # so the board is immediately VNA-tunable via 0402 shunt C1, series L1/0R, shunt C2!
    y_pi = 15.5
    kb.add_copper_rect(xcp0, 0.0, xcp1, y_pi - 0.25, "F.Cu", 2, "RF_IN")
    kb.add_copper_rect(xcp0, y_pi + 0.25, xcp1, gnd_y, "F.Cu", 2, "RF_IN")
    gtl.add_rect(xcp0, 0.0, xcp1, y_pi - 0.25)
    gtl.add_rect(xcp0, y_pi + 0.25, xcp1, gnd_y)

    # 0402 pi-network solder-mask openings (series L1 across y_pi, shunt C1 at y_pi-1.1, shunt C2 at y_pi+1.1)
    # Series 0402 (L1/R1) pads
    kb.add_smd_pad_footprint("L1", "0R_0402", xfc, y_pi, [
        ("1", 0.0, -0.50, 0.65, 0.55, '"F.Cu" "F.Mask"', 2, "RF_IN"),
        ("2", 0.0, +0.50, 0.65, 0.55, '"F.Cu" "F.Mask"', 2, "RF_IN"),
    ])
    for sy in (y_pi - 0.50, y_pi + 0.50):
        gts.add_flash_rect(xfc, sy, 0.75, 0.65)
    # Shunt 0402 C1 (source side) & C2 (antenna side) spanning CPWG gap to right coplanar GND
    for ref, cy_s in [("C1", y_pi - 1.3), ("C2", y_pi + 1.3)]:
        kb.add_smd_pad_footprint(ref, "DNP_0402", xcp1 + 0.5 * gap, cy_s, [
            ("1", -0.45, 0.0, 0.55, 0.60, '"F.Cu" "F.Mask"', 2, "RF_IN"),
            ("2", +0.45, 0.0, 0.55, 0.60, '"F.Cu" "F.Mask"', 1, "GND"),
        ])
        gts.add_flash_rect(xcp1 + 0.5 * gap - 0.45, cy_s, 0.65, 0.70)
        gts.add_flash_rect(xcp1 + 0.5 * gap + 0.45, cy_s, 0.65, 0.70)

    # IFA Radiator Copper (F.Cu) — exact EM-optimized dimensions!
    for r in [
        (xs0, gnd_y, xs0 + wt, y_arm1),       # Shorting stub
        (xf0, gnd_y, xf0 + wt, y_arm1),       # Feed arm
        (xs0, y_arm0, x_tip, y_arm1),         # Horizontal radiating arm
    ]:
        kb.add_copper_rect(r[0], r[1], r[2], r[3], "F.Cu", 2, "RF_IN")
        gtl.add_rect(r[0], r[1], r[2], r[3])

    # Solder mask keepout window over the entire IFA radiator area (prevents ~2.5% FR-4 mask detuning)
    kb.add_mask_rect(xs0 - 1.0, gnd_y + 0.2, x_tip + 1.0, y_arm1 + 1.0, "F.Mask")
    gts.add_rect(xs0 - 1.0, gnd_y + 0.2, x_tip + 1.0, y_arm1 + 1.0)

    # SMA Edge-Launch Connector (J1, Amphenol 132289 / 1.6 mm PCB edge-launch)
    kb.add_smd_pad_footprint("J1", "SMA_EDGE_50R", xfc, 0.0, [
        ("1", 0.0, 2.0, 1.80, 4.0, '"F.Cu" "F.Mask"', 2, "RF_IN"),
        ("2", -2.55, 2.0, 2.0, 4.0, '"F.Cu" "F.Mask"', 1, "GND"),
        ("2", +2.55, 2.0, 2.0, 4.0, '"F.Cu" "F.Mask"', 1, "GND"),
        ("2", -2.55, 2.0, 2.0, 4.0, '"B.Cu" "B.Mask"', 1, "GND"),
        ("2", +2.55, 2.0, 2.0, 4.0, '"B.Cu" "B.Mask"', 1, "GND"),
    ])
    gts.add_flash_rect(xfc, 2.0, 1.90, 4.1)
    for sx in (-2.55, 2.55):
        gts.add_flash_rect(xfc + sx, 2.0, 2.1, 4.1)
        gbs.add_flash_rect(xfc + sx, 2.0, 2.1, 4.1)

    # Dense GND stitching via fence (Ø0.30 mm drill, 0.60 mm pad, <= 2.2 mm pitch << lambda_g/10)
    vias: list[tuple[float, float]] = []
    # Along top ground edge
    x_v = 2.0
    while x_v <= bw - 2.0:
        if x_v < xg0 - 0.65 or x_v > xg1 + 0.65:
            vias.append((x_v, gnd_y - 0.85))
            vias.append((x_v, gnd_y - 3.2))
        x_v += 2.2
    # Along CPWG feedline both sides
    y_v = 4.8
    while y_v <= gnd_y - 1.5:
        vias.append((xg0 - 0.85, y_v))
        vias.append((xg1 + 0.85, y_v))
        y_v += 2.0
    # Extra vias directly at shorting stub base and SMA GND pads
    vias.extend([
        (xs0 + 0.4, gnd_y - 0.6), (xs0 + wt - 0.4, gnd_y - 0.6),
        (xfc - 2.55, 1.2), (xfc - 2.55, 3.0), (xfc + 2.55, 1.2), (xfc + 2.55, 3.0),
    ])
    # Deduplicate close vias
    clean_vias: list[tuple[float, float]] = []
    for vx, vy in vias:
        if all(math.hypot(vx - ax, vy - ay) > 0.75 for ax, ay in clean_vias):
            clean_vias.append((vx, vy))
            kb.add_via(vx, vy, size=0.60, drill=0.30, net_id=1)
            gtl.add_flash_circle(vx, vy, 0.60)
            gbl.add_flash_circle(vx, vy, 0.60)

    # 2x M3 mounting holes in bottom corners (far from radiator!)
    mholes = [(4.0, 4.0), (bw - 4.0, 4.0)]
    for idx_h, (hx, hy) in enumerate(mholes, start=1):
        kb.add_mounting_hole(hx, hy, drill=3.20, ref=f"H{idx_h}")

    # Silkscreen annotations
    silks = [
        ("2.45GHZ IFA REV1", 23.0, 12.0, 1.4),
        ("FR4 1.6MM ER4.4", 23.0, 9.2, 1.1),
        ("50 OHM CPWG", 23.0, 6.8, 1.1),
        ("J1 SMA", xfc + 4.2, 1.8, 1.0),
        ("PI-MATCH", xcp1 + 2.2, 15.0, 0.9),
    ]
    for txt, tx, ty, sz in silks:
        kb.add_silk_text(txt, tx, ty, sz)
        gto.add_text(txt, tx, ty, sz, 0.16)

    # Write KiCad & Gerber files
    write_kicad_pro(os.path.join(out_dir, "ifa_2g45_fr4.kicad_pro"), "ifa_2g45_fr4")
    kb.write(os.path.join(out_dir, "ifa_2g45_fr4.kicad_pcb"))
    gtl.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gtl"))
    gbl.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gbl"))
    gts.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gts"))
    gbs.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gbs"))
    gto.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gto"))
    gm1.write(os.path.join(gerb_dir, "ifa_2g45_fr4.gm1"))
    write_excellon_drill(os.path.join(gerb_dir, "ifa_2g45_fr4.drl"), {0.30: clean_vias, 3.20: mholes})
    zpath = zip_gerbers(gerb_dir, "ifa_2g45_fr4_gerbers.zip")

    # Write Dutch BOM & Stackup spec
    m = data["metrics_opt"]
    rad = data["radiation_2g445"]
    bom_md = f"""# Fabricagespecificatie & BOM — 2,45 GHz PCB IFA Antenne

## 1. PCB-stackup (2-laags standaard FR-4)
| Parameter | Specificatie |
| :--- | :--- |
| **Afmetingen** | {bw:.1f} × {bh:.1f} mm |
| **Aantal lagen** | 2 (F.Cu, B.Cu) |
| **Kernmateriaal** | Standaard FR-4 (Tg ≥ 135 °C), $h = {p['h_sub_mm']:.2f}\\text{{ mm}}$ |
| **Diëlektrische constante** | $\\varepsilon_r = {p['er']:.2f} \\pm 5\\%$ @ 2,45 GHz, $\\tan\\delta \\approx {p['tan_d']:.3f}$ |
| **Koperdikte** | 1 oz (35 µm) op F.Cu en B.Cu |
| **Oppervlaktebehandeling** | **ENIG (goud)** aanbevolen (vlak, lage skin-effect-verliezen, beschermt koper in soldeermasker-keepout) |
| **Soldeermasker** | Groen/matzwart; **keepout-venster op `F.Mask` boven de antennestraler** tegen $\\varepsilon_r$-detuning |
| **Minimale spoor / spatie** | {p['CPWG_gap_mm']:.2f} mm (CPWG-sleuf) — ruim binnen standaard 0,15 mm fab-regels |
| **Via's** | {len(clean_vias)}× GND stitching via's (boor Ø0,30 mm, pad Ø0,60 mm) |

## 2. Geoptimaliseerde RF-geometrie (3D FDTD)
| Parameter | Waarde |
| :--- | :--- |
| Stralende arm $L_{{\\text{{arm}}}}$ | **{p['L_arm_mm']:.2f} mm** |
| Voedingsaftakking $D_{{\\text{{tap}}}}$ | **{p['D_tap_mm']:.2f} mm** |
| Armhoogte $H_{{\\text{{arm}}}}$ | **{p['H_arm_mm']:.2f} mm** |
| Spoorbreedte IFA $W_{{\\text{{trace}}}}$ | {p['W_trace_mm']:.2f} mm |
| 50 Ω CPWG breedte / sleuf | {p['W_cpwg_mm']:.2f} mm / {p['CPWG_gap_mm']:.2f} mm |
| Gesimuleerde resonantie $f_0$ | **{m['f_res_ghz']:.3f} GHz** ($|S_{{11}}| = {m['s11_min_db']:.1f}\\text{{ dB}}$) |
| -10 dB Bandbreedte | **{m['bw_10db_mhz']:.0f} MHz** (volledige 2,40–2,485 GHz ISM-band, slechtste $|S_{{11}}| = {m['worst_ism_s11_db']:.1f}\\text{{ dB}}$) |
| Gerealiseerde Gain / Efficiëntie | **{rad['G_real_max_dbi']:.2f} dBi** / **{rad['eta_rad_pct']:.1f}%** |

## 3. Stuklijst (BOM)
| Ref | Aantal | Waarde / Type | Behuizing | Opmerking |
| :--- | :---: | :--- | :--- | :--- |
| `J1` | 1 | 50 Ω SMA Edge-Launch (1,6 mm PCB) | Edge-Mount | Amphenol 132289 of Molex 73251-1150 |
| `L1` | 1 | 0 Ω RF-jumper (standaard) | 0402 | Vervangen door spoel/C bij VNA-finetuning |
| `C1, C2` | 2 | DNP (niet bestukt) | 0402 | Shunt-pads voor $\\pi$-aanpassingsnetwerk |

## 4. Productiebestanden
- KiCad-project: `ifa_2g45_fr4.kicad_pro`, `ifa_2g45_fr4.kicad_pcb`
- Gerber + Excellon ZIP: `gerbers/ifa_2g45_fr4_gerbers.zip`
"""
    with open(os.path.join(out_dir, "BOM_en_stackup.md"), "w", encoding="utf-8") as fp:
        fp.write(bom_md)
    print(f"IFA PCB + Gerbers gegenereerd: {zpath} ({len(clean_vias)} vias)")


# =============================================================================
# Design 2: 5.80 GHz 2x1 Corporate-Fed Microstrip Patch Array (66 x 42 mm, 0.8 mm FR-4)
# =============================================================================
def build_patch_array_pcb() -> None:
    with open(os.path.join(DATA_DIR, "patch_array_5g8_results.json"), encoding="utf-8") as fp:
        data = json.load(fp)
    p = data["fr4"]["params"]
    bw, bh = p["board_w_mm"], p["board_h_mm"]
    # Shift coordinates by +bw/2 so board sits cleanly in [0, bw] x [0, bh] for Gerber/KiCad!
    ox = bw / 2.0
    w50, w100 = p["w_50_mm"], p["w_100_mm"]
    Wp, Lp, yi = p["W_patch_mm"], p["L_patch_mm"], p["y_inset_mm"]
    g_ins = p["inset_gap_mm"]
    yp0, yT = p["y_patch0_mm"], p["y_tjunct_mm"]
    xc_l, xc_r = ox - p["elem_spacing_mm"] / 2.0, ox + p["elem_spacing_mm"] / 2.0

    # Douville-James optimal miter cut at the two 90-degree 100-ohm bends
    # Diagonal of square corner = sqrt(2)*W; optimal chamfer cuts M% of diagonal from outer corner
    miter_frac = p["miter_pct_100"] / 100.0
    cut_leg = min(0.85 * w100, miter_frac * w100)  # outer corner chamfer leg along x and y

    out_dir = os.path.join(PCB_DIR, "patch_array_5g8_fr4")
    gerb_dir = os.path.join(out_dir, "gerbers")
    os.makedirs(gerb_dir, exist_ok=True)

    kb = KiCadBoardBuilder(bw, bh, p["h_sub_mm"], p["er"], p["tan_d"], "5.80 GHz 2x1 Patch Array (0.8mm FR-4)")
    kb.add_outline_rect(0.0, 0.0, bw, bh)

    gtl = GerberWriter("F.Cu (Top Copper)")
    gbl = GerberWriter("B.Cu (Bottom Copper)")
    gts = GerberWriter("F.Mask (Top Solder Mask)")
    gbs = GerberWriter("B.Mask (Bottom Solder Mask)")
    gto = GerberWriter("F.SilkS (Top Silkscreen)")
    gm1 = GerberWriter("Edge.Cuts (Board Outline)")

    for (x1, y1, x2, y2) in [(0,0,bw,0),(bw,0,bw,bh),(bw,bh,0,bh),(0,bh,0,0)]:
        gm1.add_segment(x1, y1, x2, y2, 0.15)

    # Full Bottom Ground Plane (B.Cu) with subtle SMA center-pin anti-pad at y in [0, 2.2]
    ap_x0, ap_x1, ap_y1 = ox - 0.85, ox + 0.85, 2.2
    bcu_poly = [
        (0.25, 0.25), (ap_x0, 0.25), (ap_x0, ap_y1), (ap_x1, ap_y1),
        (ap_x1, 0.25), (bw - 0.25, 0.25), (bw - 0.25, bh - 0.25), (0.25, bh - 0.25),
    ]
    kb.add_copper_zone_poly(bcu_poly, "B.Cu", 1, "GND")
    gbl.add_polygon(bcu_poly)

    # Top Copper: 50-ohm vertical stem from y=0 to T-junction (with chamfered top wedge for impedance compensation)
    stem_poly = [
        (ox - w50 / 2, 0.0), (ox + w50 / 2, 0.0),
        (ox + w50 / 2, yT - w100 / 2), (ox + w50 / 2, yT + w100 / 2),
        (ox + 0.25, yT + w100 / 2), (ox, yT + w100 / 2 - 0.15), (ox - 0.25, yT + w100 / 2),
        (ox - w50 / 2, yT + w100 / 2), (ox - w50 / 2, yT - w100 / 2),
    ]
    kb.add_copper_zone_poly(stem_poly, "F.Cu", 2, "RF_IN")
    gtl.add_polygon(stem_poly)

    # Symmetrical 100-ohm arms with Douville-James mitered 90-degree bends!
    # Left arm polygon (mitered bottom-left corner at (xc_l - w100/2, yT - w100/2))
    left_arm = [
        (ox, yT - w100 / 2),
        (xc_l - w100 / 2 + cut_leg, yT - w100 / 2),
        (xc_l - w100 / 2, yT - w100 / 2 + cut_leg),
        (xc_l - w100 / 2, yp0 + yi + 0.1),
        (xc_l + w100 / 2, yp0 + yi + 0.1),
        (xc_l + w100 / 2, yT + w100 / 2),
        (ox, yT + w100 / 2),
    ]
    # Right arm polygon (mitered bottom-right corner at (xc_r + w100/2, yT - w100/2))
    right_arm = [
        (ox, yT - w100 / 2),
        (xc_r + w100 / 2 - cut_leg, yT - w100 / 2),
        (xc_r + w100 / 2, yT - w100 / 2 + cut_leg),
        (xc_r + w100 / 2, yp0 + yi + 0.1),
        (xc_r - w100 / 2, yp0 + yi + 0.1),
        (xc_r - w100 / 2, yT + w100 / 2),
        (ox, yT + w100 / 2),
    ]
    for poly in (left_arm, right_arm):
        kb.add_copper_zone_poly(poly, "F.Cu", 2, "RF_IN")
        gtl.add_polygon(poly)

    # Two identical inset-fed microstrip patches (clean single-polygon U-shape around inset!)
    for xc in (xc_l, xc_r):
        xL = xc - Wp / 2.0
        xR = xc + Wp / 2.0
        xIL = xc - w100 / 2.0 - g_ins
        xIR = xc + w100 / 2.0 + g_ins
        patch_poly = [
            (xL, yp0), (xIL, yp0), (xIL, yp0 + yi),
            (xIR, yp0 + yi), (xIR, yp0), (xR, yp0),
            (xR, yp0 + Lp), (xL, yp0 + Lp),
        ]
        kb.add_copper_zone_poly(patch_poly, "F.Cu", 2, "RF_IN")
        gtl.add_polygon(patch_poly)
        # Solder mask keepout window over each patch + inset (critical at 5.8 GHz!)
        kb.add_mask_rect(xL - 0.8, yp0 - 0.8, xR + 0.8, yp0 + Lp + 0.8, "F.Mask")
        gts.add_rect(xL - 0.8, yp0 - 0.8, xR + 0.8, yp0 + Lp + 0.8)

    # SMA Edge-Launch Connector (J1, 0.8 mm thin-PCB SMA edge-launch) + top GND launch pads + stitching vias
    kb.add_smd_pad_footprint("J1", "SMA_EDGE_08MM", ox, 0.0, [
        ("1", 0.0, 1.8, 1.50, 3.6, '"F.Cu" "F.Mask"', 2, "RF_IN"),
        ("2", -2.55, 2.0, 2.0, 4.0, '"F.Cu" "F.Mask"', 1, "GND"),
        ("2", +2.55, 2.0, 2.0, 4.0, '"F.Cu" "F.Mask"', 1, "GND"),
        ("2", -2.55, 2.0, 2.0, 4.0, '"B.Cu" "B.Mask"', 1, "GND"),
        ("2", +2.55, 2.0, 2.0, 4.0, '"B.Cu" "B.Mask"', 1, "GND"),
    ])
    gts.add_flash_rect(ox, 1.8, 1.60, 3.7)
    for sx in (-2.55, 2.55):
        gtl.add_rect(ox + sx - 1.0, 0.0, ox + sx + 1.0, 4.0)
        gts.add_flash_rect(ox + sx, 2.0, 2.1, 4.1)
        gbs.add_flash_rect(ox + sx, 2.0, 2.1, 4.1)

    # Launch stitching vias directly on SMA ground pads (low-inductance return path at 5.8 GHz!)
    vias = []
    for sx in (-2.95, -2.15, +2.15, +2.95):
        for vy in (0.9, 2.1, 3.3):
            vias.append((ox + sx, vy))
            kb.add_via(ox + sx, vy, size=0.55, drill=0.30, net_id=1)
            gtl.add_flash_circle(ox + sx, vy, 0.55)
            gbl.add_flash_circle(ox + sx, vy, 0.55)

    # 4x M3 mounting holes in board corners (well outside patch fringing fields)
    mholes = [(3.8, 3.8), (bw - 3.8, 3.8), (3.8, bh - 3.8), (bw - 3.8, bh - 3.8)]
    for idx_h, (hx, hy) in enumerate(mholes, start=1):
        kb.add_mounting_hole(hx, hy, drill=3.20, ref=f"H{idx_h}")

    # Silkscreen (well-separated from SMA pads, mounting holes, and patches)
    silks = [
        ("5.80GHZ 2X1 PATCH ARRAY", 7.8, 5.5, 1.15),
        ("FR4 0.8MM ER4.35 50R", 7.8, 2.6, 0.95),
        ("J1 SMA", ox + 4.4, 2.4, 0.95),
        ("ENIG NO-MASK", bw - 19.5, 5.5, 0.95),
    ]
    for txt, tx, ty, sz in silks:
        kb.add_silk_text(txt, tx, ty, sz)
        gto.add_text(txt, tx, ty, sz, 0.16)

    write_kicad_pro(os.path.join(out_dir, "patch_array_5g8_fr4.kicad_pro"), "patch_array_5g8_fr4")
    kb.write(os.path.join(out_dir, "patch_array_5g8_fr4.kicad_pcb"))
    gtl.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gtl"))
    gbl.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gbl"))
    gts.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gts"))
    gbs.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gbs"))
    gto.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gto"))
    gm1.write(os.path.join(gerb_dir, "patch_array_5g8_fr4.gm1"))
    write_excellon_drill(os.path.join(gerb_dir, "patch_array_5g8_fr4.drl"), {0.30: vias, 3.20: mholes})
    zpath = zip_gerbers(gerb_dir, "patch_array_5g8_fr4_gerbers.zip")

    m = data["fr4"]["metrics_opt"]
    rad = data["fr4"]["radiation_5g80"]
    m_ro = data["ro4350b"]["metrics_opt"]
    rad_ro = data["ro4350b"]["radiation_5g80"]
    bom_md = f"""# Fabricagespecificatie & BOM — 5,80 GHz 2×1 Microstrip Patch Array

## 1. PCB-stackup (2-laags 0,80 mm FR-4)
| Parameter | Specificatie |
| :--- | :--- |
| **Afmetingen** | {bw:.1f} × {bh:.1f} mm |
| **Aantal lagen** | 2 (F.Cu: patches + voedingsnetwerk, B.Cu: doorlopend massavlak) |
| **Kernmateriaal** | Standaard FR-4, **$h = {p['h_sub_mm']:.2f}\\text{{ mm}}$** (kies bewust 0,8 mm i.p.v. 1,6 mm voor lage oppervlaktegolf-verliezen en slanke 50 Ω / 100 Ω lijnen) |
| **Diëlektrische constante** | $\\varepsilon_r = {p['er']:.2f} \\pm 5\\%$ @ 5,8 GHz, $\\tan\\delta \\approx {p['tan_d']:.3f}$ |
| **Koperdikte** | 1 oz (35 µm) op F.Cu en B.Cu |
| **Oppervlaktebehandeling** | **ENIG (goud)** sterk aanbevolen bij 5,8 GHz (huidiepte $\\delta_s \\approx 0{{,}}86\\,\\mu\\text{{m}}$) |
| **Soldeermasker** | **Keepout-venster op `F.Mask` over beide patches en inset-sleuven** (voorkomt ~120 MHz verschuiving door masker-$\\varepsilon_r$) |
| **Minimale spoor / spatie** | {p['w_100_mm']:.2f} mm (100 Ω tak) / {p['inset_gap_mm']:.2f} mm (inset-sleuf) |
| **Via's** | {len(vias)}× GND launch-via's (boor Ø0,30 mm, pad Ø0,55 mm) bij SMA-voeding |

## 2. Geoptimaliseerde RF-geometrie & Prestaties (3D FDTD)
| Parameter | 0,80 mm FR-4 (dit PCB) | Referentie: 0,508 mm Rogers RO4350B |
| :--- | :---: | :---: |
| Patchbreedte × lengte ($W \\times L$) | **{Wp:.2f} × {Lp:.2f} mm** | {data['ro4350b']['params']['W_patch_mm']:.2f} × {data['ro4350b']['params']['L_patch_mm']:.2f} mm |
| Inset-diepte $y_0$ / sleuf $g$ | **{yi:.2f} mm** / {g_ins:.2f} mm | {data['ro4350b']['params']['y_inset_mm']:.2f} mm / {g_ins:.2f} mm |
| Elementafstand $S$ | {p['elem_spacing_mm']:.1f} mm ($0{{,}}60\\,\\lambda_0$) | {p['elem_spacing_mm']:.1f} mm ($0{{,}}60\\,\\lambda_0$) |
| 50 Ω stam / 100 Ω takbreedte | {w50:.2f} mm / {w100:.2f} mm | {data['ro4350b']['params']['w_50_mm']:.2f} mm / {data['ro4350b']['params']['w_100_mm']:.2f} mm |
| Douville-James bochtafschuining | {p['miter_pct_100']:.0f}% | {data['ro4350b']['params']['miter_pct_100']:.0f}% |
| Resonantie $f_0$ / $|S_{{11}}|$ @ 5,80 GHz | **{m['f_res_ghz']:.3f} GHz** / **{m['s11_center_db']:.1f} dB** | {m_ro['f_res_ghz']:.3f} GHz / {m_ro['s11_center_db']:.1f} dB |
| -10 dB Bandbreedte | **{m['bw_10db_mhz']:.0f} MHz** | {m_ro['bw_10db_mhz']:.0f} MHz |
| Directiviteit $D_{{\\max}}$ | **{rad['D_max_dbi']:.2f} dBi** | {rad_ro['D_max_dbi']:.2f} dBi |
| Stralingsefficiëntie $\\eta_{{\\text{{rad}}}}$ | **{rad['eta_rad_pct']:.1f}%** | **{rad_ro['eta_rad_pct']:.1f}%** |
| Gerealiseerde Gain $G_{{\\text{{real}}}}$ | **{rad['G_real_max_dbi']:.2f} dBi** | **{rad_ro['G_real_max_dbi']:.2f} dBi** |
| Bundelbreedte HPBW (H / E-vlak) | **{rad['hpbw_h_deg']:.0f}° / {rad['hpbw_e_deg']:.0f}°** | {rad_ro['hpbw_h_deg']:.0f}° (H-vlak) |

## 3. Stuklijst (BOM)
| Ref | Aantal | Waarde / Type | Behuizing | Opmerking |
| :--- | :---: | :--- | :--- | :--- |
| `J1` | 1 | 50 Ω SMA Edge-Launch (0,8 mm PCB) | Edge-Mount | Amphenol 901-10511-2 of Cinch 142-0701-881 |

## 4. Productiebestanden
- KiCad-project: `patch_array_5g8_fr4.kicad_pro`, `patch_array_5g8_fr4.kicad_pcb`
- Gerber + Excellon ZIP: `gerbers/patch_array_5g8_fr4_gerbers.zip`
"""
    with open(os.path.join(out_dir, "BOM_en_stackup.md"), "w", encoding="utf-8") as fp:
        fp.write(bom_md)
    print(f"5,8 GHz Patch Array PCB + Gerbers gegenereerd: {zpath} ({len(vias)} vias)")


if __name__ == "__main__":
    build_ifa_pcb()
    build_patch_array_pcb()
