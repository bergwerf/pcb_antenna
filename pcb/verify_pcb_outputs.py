"""
Independent parser & verifier for generated Gerber RS-274X (.gtl/.gbl/.gts/.gbs/.gto/.gm1),
Excellon 2 (.drl), and KiCad 8 (.kicad_pcb) files.
Renders a visual Gerber verification figure (docs/images/gerber_verificatie.png) parsed
directly from the production Gerber files — NOT from the simulation scripts!
"""

from __future__ import annotations
import os
import re
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PCB_DIR = os.path.join(ROOT, "pcb")
IMG_DIR = os.path.join(ROOT, "docs", "images")


def parse_gerber_rs274x(path: str) -> dict:
    """Minimal strict RS-274X parser supporting %ADD, G36/G37 polygons, D01/D02/D03."""
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    apertures: dict[int, tuple] = {}
    polygons: list[list[tuple[float, float]]] = []
    segments: list[tuple[float, float, float, float, float]] = []
    flashes: list[tuple[float, float, tuple]] = []

    in_region = False
    cur_poly: list[tuple[float, float]] = []
    cur_ap = 10
    cx, cy = 0.0, 0.0
    has_eof = False

    re_ap_c = re.compile(r"%ADD(\d+)C,([0-9.]+)\*%")
    re_ap_r = re.compile(r"%ADD(\d+)R,([0-9.]+)X([0-9.]+)\*%")
    re_coord = re.compile(r"^(?:X(-?\d+))?(?:Y(-?\d+))?D0([123])\*$")
    re_sel = re.compile(r"^D(\d+)\*$")

    for ln in lines:
        if ln == "M02*":
            has_eof = True
            break
        m = re_ap_c.match(ln)
        if m:
            apertures[int(m.group(1))] = ("C", float(m.group(2)))
            continue
        m = re_ap_r.match(ln)
        if m:
            apertures[int(m.group(1))] = ("R", float(m.group(2)), float(m.group(3)))
            continue
        if ln == "G36*":
            in_region = True
            cur_poly = []
            continue
        if ln == "G37*":
            if len(cur_poly) >= 3:
                polygons.append(cur_poly)
            in_region = False
            cur_poly = []
            continue
        m = re_sel.match(ln)
        if m and int(m.group(1)) >= 10:
            cur_ap = int(m.group(1))
            continue
        m = re_coord.match(ln)
        if m:
            nx = int(m.group(1)) * 1e-6 if m.group(1) is not None else cx
            ny = int(m.group(2)) * 1e-6 if m.group(2) is not None else cy
            dcode = int(m.group(3))
            if in_region:
                cur_poly.append((nx, ny))
            else:
                if dcode == 1:
                    ap = apertures.get(cur_ap, ("C", 0.15))
                    segments.append((cx, cy, nx, ny, ap[1]))
                elif dcode == 3:
                    ap = apertures.get(cur_ap, ("C", 0.5))
                    flashes.append((nx, ny, ap))
            cx, cy = nx, ny

    assert has_eof, f"Ontbrekende M02* in {path}"
    return {"polygons": polygons, "segments": segments, "flashes": flashes}


def parse_excellon(path: str) -> list[tuple[float, float, float]]:
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    tools: dict[str, float] = {}
    cur_d = 0.3
    holes: list[tuple[float, float, float]] = []
    re_tdef = re.compile(r"^(T\d+)C([0-9.]+)$")
    re_tsel = re.compile(r"^(T\d+)$")
    re_xy = re.compile(r"^X(-?[0-9.]+)Y(-?[0-9.]+)$")
    for ln in lines:
        m = re_tdef.match(ln)
        if m:
            tools[m.group(1)] = float(m.group(2))
            continue
        m = re_tsel.match(ln)
        if m and m.group(1) in tools:
            cur_d = tools[m.group(1)]
            continue
        m = re_xy.match(ln)
        if m:
            holes.append((float(m.group(1)), float(m.group(2)), cur_d))
    return holes


def verify_kicad_sexpr(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    depth = 0
    in_str = False
    for ch in txt:
        if ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                assert depth >= 0, f"Ongebalanceerde ')' in {path}"
    assert depth == 0, f"Ongebalanceerde '(' (depth={depth}) in {path}"
    assert "(kicad_pcb" in txt and "(stackup" in txt and "(Edge.Cuts" in txt or '"Edge.Cuts"' in txt


def render_gerber_board(ax, gerb_dir: str, prefix: str, title: str) -> dict:
    gtl = parse_gerber_rs274x(os.path.join(gerb_dir, f"{prefix}.gtl"))
    gbl = parse_gerber_rs274x(os.path.join(gerb_dir, f"{prefix}.gbl"))
    gts = parse_gerber_rs274x(os.path.join(gerb_dir, f"{prefix}.gts"))
    gto = parse_gerber_rs274x(os.path.join(gerb_dir, f"{prefix}.gto"))
    gm1 = parse_gerber_rs274x(os.path.join(gerb_dir, f"{prefix}.gm1"))
    holes = parse_excellon(os.path.join(gerb_dir, f"{prefix}.drl"))

    # Bounding box from Edge.Cuts (.gm1)
    xs = [s[0] for s in gm1["segments"]] + [s[2] for s in gm1["segments"]]
    ys = [s[1] for s in gm1["segments"]] + [s[3] for s in gm1["segments"]]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    ax.set_facecolor("#0f172a")
    # Board substrate
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#14532d", ec="none", zorder=1))
    # Bottom copper (faint blue-green ghost)
    for poly in gbl["polygons"]:
        ax.add_patch(Polygon(poly, closed=True, fc="#0ea5e9", ec="none", alpha=0.18, zorder=2))
    # Top copper (copper gold)
    for poly in gtl["polygons"]:
        ax.add_patch(Polygon(poly, closed=True, fc="#f59e0b", ec="#b45309", lw=0.45, alpha=0.92, zorder=3))
    for fx, fy, ap in gtl["flashes"]:
        if ap[0] == "C":
            ax.add_patch(Circle((fx, fy), ap[1] / 2.0, fc="#fbbf24", ec="#78350f", lw=0.35, zorder=4))
    # Top solder mask openings (cyan dashed outline)
    for poly in gts["polygons"]:
        ax.add_patch(Polygon(poly, closed=True, fc="#fef08a", ec="#38bdf8", lw=0.8, ls="--", alpha=0.18, zorder=5))
    for fx, fy, ap in gts["flashes"]:
        if ap[0] == "R":
            ax.add_patch(Rectangle((fx - ap[1] / 2, fy - ap[2] / 2), ap[1], ap[2],
                                   fc="#fef08a", ec="#38bdf8", lw=0.7, alpha=0.35, zorder=5))
    # Silkscreen (.gto)
    for sx1, sy1, sx2, sy2, sw in gto["segments"]:
        ax.plot([sx1, sx2], [sy1, sy2], color="#f8fafc", lw=0.75, zorder=6)
    # Board outline (.gm1)
    for sx1, sy1, sx2, sy2, sw in gm1["segments"]:
        ax.plot([sx1, sx2], [sy1, sy2], color="#facc15", lw=1.3, zorder=7)
    # Drills (.drl)
    for hx, hy, hd in holes:
        ax.add_patch(Circle((hx, hy), hd / 2.0, fc="#0f172a", ec="#e2e8f0", lw=0.45, zorder=8))

    ax.set_xlim(x0 - 2.5, x1 + 2.5)
    ax.set_ylim(y0 - 2.5, y1 + 2.5)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"{title}\n({x1-x0:.1f}×{y1-y0:.1f} mm | {len(gtl['polygons'])} F.Cu poly | {len(holes)} gaten)",
                 fontweight="bold", fontsize=9.8)
    return {
        "bbox_mm": (round(x1 - x0, 2), round(y1 - y0, 2)),
        "gtl_polygons": len(gtl["polygons"]),
        "gbl_polygons": len(gbl["polygons"]),
        "drills": len(holes),
    }


def main() -> None:
    boards = [
        ("ifa_2g45_fr4", "Gerber-render: 2,45 GHz IFA (1,6 mm FR-4)"),
        ("patch_array_5g8_fr4", "Gerber-render: 5,80 GHz 2×1 Patch Array (0,8 mm FR-4)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.81, bottom=0.12, wspace=0.18)

    for ax, (name, title) in zip(axes, boards):
        bdir = os.path.join(PCB_DIR, name)
        gdir = os.path.join(bdir, "gerbers")
        verify_kicad_sexpr(os.path.join(bdir, f"{name}.kicad_pcb"))
        zpath = os.path.join(gdir, f"{name}_gerbers.zip")
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            assert len(names) == 7, f"Verwacht 7 Gerber/Drill bestanden in {zpath}, kreeg {names}"
        stats = render_gerber_board(ax, gdir, name, title)
        print(f"OK [{name}]: KiCad S-expr geldig, ZIP (7 lagen) compleet, Gerber bbox={stats['bbox_mm']} mm, {stats['drills']} boorgaten")

    fig.suptitle("Onafhankelijke RS-274X Gerber- & Excellon-verificatie (direct geparsed uit productiebestanden)",
                 fontsize=11.8, fontweight="bold", y=0.95)
    out_img = os.path.join(IMG_DIR, "gerber_verificatie.png")
    fig.savefig(out_img, dpi=180)
    plt.close(fig)
    print(f"Gerber-verificatieplot opgeslagen: {out_img}")


if __name__ == "__main__":
    main()
