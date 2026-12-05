"""
Python wrapper, graded Yee-mesh generator, and post-processor for the
C++17/OpenMP 3D FDTD electromagnetic solver (sim/fdtd_solver.cpp).
"""

from __future__ import annotations
import ctypes
import os
import shutil
import subprocess
import numpy as np

from rf_analytics import C0, ETA0

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_THIS_DIR, "libfdtd.so")
_SRC_PATH = os.path.join(_THIS_DIR, "fdtd_solver.cpp")


class PortSpec(ctypes.Structure):
    _fields_ = [
        ("dir", ctypes.c_int),
        ("i0", ctypes.c_int), ("i1", ctypes.c_int),
        ("j0", ctypes.c_int), ("j1", ctypes.c_int),
        ("k0", ctypes.c_int), ("k1", ctypes.c_int),
        ("rs", ctypes.c_double),
        ("f0", ctypes.c_double),
        ("bw", ctypes.c_double),
        ("t0", ctypes.c_double),
        ("tau", ctypes.c_double),
    ]


class HuygensBox(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int),
        ("i0", ctypes.c_int), ("i1", ctypes.c_int),
        ("j0", ctypes.c_int), ("j1", ctypes.c_int),
        ("k0", ctypes.c_int), ("k1", ctypes.c_int),
    ]


def _load_lib() -> ctypes.CDLL:
    if not os.path.exists(_LIB_PATH) or os.path.getmtime(_SRC_PATH) > os.path.getmtime(_LIB_PATH):
        cxx = shutil.which("x86_64-conda-linux-gnu-g++") or os.path.expanduser("~/cxx/bin/x86_64-conda-linux-gnu-g++")
        if not os.path.exists(cxx):
            cxx = shutil.which("g++")
        if not cxx:
            raise RuntimeError("No C++ compiler found to build libfdtd.so")
        cmd = [cxx, "-O3", "-std=c++17", "-fPIC", "-shared", "-fopenmp", "-march=native",
               "-o", _LIB_PATH, _SRC_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(_LIB_PATH)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_ip = ctypes.POINTER(ctypes.c_int)
    lib.run_fdtd_3d.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp,
        ctypes.c_int,
        c_dp, c_dp,
        c_u8p, c_u8p, c_u8p,
        ctypes.POINTER(PortSpec),
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        c_ip, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.POINTER(HuygensBox),
        ctypes.c_int, c_dp,
        ctypes.c_int, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.run_fdtd_3d.restype = ctypes.c_int
    return lib


_LIB = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def build_graded_axis(
    anchors_mm: list[float],
    d_fine_mm: float,
    d_coarse_mm: float,
    pad_lo_mm: float,
    pad_hi_mm: float,
    n_pml: int = 8,
    ratio: float = 1.28,
    min_gap_mm: float = 1e-4,
) -> np.ndarray:
    """Build 1D node coordinates (in meters) that pass exactly through all anchors,
    with fine spacing inside the anchor span and smoothly graded expansion into
    air padding + uniform PML layers on both ends.
    """
    pts = sorted(set(round(a, 5) for a in anchors_mm))
    # Deduplicate points closer than min_gap_mm
    clean = [pts[0]]
    for p in pts[1:]:
        if p - clean[-1] >= min_gap_mm:
            clean.append(p)

    # Subdivide each interior interval so cell size <= d_fine_mm
    nodes = [clean[0]]
    for a, b in zip(clean[:-1], clean[1:]):
        span = b - a
        n_sub = max(1, int(np.ceil(span / d_fine_mm - 1e-9)))
        step = span / n_sub
        for k in range(1, n_sub + 1):
            nodes.append(a + k * step)

    # Expand low side (air padding + n_pml uniform PML cells)
    lo_nodes = []
    cur = nodes[0]
    d = min(d_fine_mm, nodes[1] - nodes[0]) if len(nodes) > 1 else d_fine_mm
    target_lo = nodes[0] - pad_lo_mm
    while cur > target_lo + 1e-9:
        d = min(d * ratio, d_coarse_mm)
        cur -= d
        lo_nodes.append(cur)
    d_pml_lo = d
    for _ in range(n_pml):
        cur -= d_pml_lo
        lo_nodes.append(cur)
    lo_nodes.reverse()

    # Expand high side
    hi_nodes = []
    cur = nodes[-1]
    d = min(d_fine_mm, nodes[-1] - nodes[-2]) if len(nodes) > 1 else d_fine_mm
    target_hi = nodes[-1] + pad_hi_mm
    while cur < target_hi - 1e-9:
        d = min(d * ratio, d_coarse_mm)
        cur += d
        hi_nodes.append(cur)
    d_pml_hi = d
    for _ in range(n_pml):
        cur += d_pml_hi
        hi_nodes.append(cur)

    all_nodes_mm = np.array(lo_nodes + nodes + hi_nodes, dtype=np.float64)
    return all_nodes_mm * 1e-3  # meters


class FDTDScene:
    """High-level 3D FDTD scene builder with exact node snapping."""

    def __init__(self, x_nodes: np.ndarray, y_nodes: np.ndarray, z_nodes: np.ndarray, n_pml: int = 8):
        self.x = np.ascontiguousarray(x_nodes, dtype=np.float64)
        self.y = np.ascontiguousarray(y_nodes, dtype=np.float64)
        self.z = np.ascontiguousarray(z_nodes, dtype=np.float64)
        self.dx = np.ascontiguousarray(np.diff(self.x), dtype=np.float64)
        self.dy = np.ascontiguousarray(np.diff(self.y), dtype=np.float64)
        self.dz = np.ascontiguousarray(np.diff(self.z), dtype=np.float64)
        self.nx, self.ny, self.nz = len(self.dx), len(self.dy), len(self.dz)
        self.n_pml = n_pml

        self.eps_r = np.ones((self.nx, self.ny, self.nz), dtype=np.float64)
        self.sigma = np.zeros((self.nx, self.ny, self.nz), dtype=np.float64)
        self.pec_ex = np.zeros((self.nx, self.ny + 1, self.nz + 1), dtype=np.uint8)
        self.pec_ey = np.zeros((self.nx + 1, self.ny, self.nz + 1), dtype=np.uint8)
        self.pec_ez = np.zeros((self.nx + 1, self.ny + 1, self.nz), dtype=np.uint8)
        self.port: PortSpec | None = None

    def idx_x(self, x_mm: float) -> int:
        return int(np.argmin(np.abs(self.x - x_mm * 1e-3)))

    def idx_y(self, y_mm: float) -> int:
        return int(np.argmin(np.abs(self.y - y_mm * 1e-3)))

    def idx_z(self, z_mm: float) -> int:
        return int(np.argmin(np.abs(self.z - z_mm * 1e-3)))

    def add_dielectric_box(
        self, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z0_mm: float, z1_mm: float,
        er: float, sigma: float = 0.0,
    ) -> None:
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j0, j1 = self.idx_y(y0_mm), self.idx_y(y1_mm)
        k0, k1 = self.idx_z(z0_mm), self.idx_z(z1_mm)
        self.eps_r[i0:i1, j0:j1, k0:k1] = er
        self.sigma[i0:i1, j0:j1, k0:k1] = sigma

    def add_pec_sheet_z(self, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z_mm: float) -> None:
        """Add zero-thickness PEC copper patch/trace on plane z = z_mm."""
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j0, j1 = self.idx_y(y0_mm), self.idx_y(y1_mm)
        k = self.idx_z(z_mm)
        if i1 > i0 and j1 >= j0:
            self.pec_ex[i0:i1, j0:j1 + 1, k] = 1
        if j1 > j0 and i1 >= i0:
            self.pec_ey[i0:i1 + 1, j0:j1, k] = 1

    def clear_pec_sheet_z(self, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z_mm: float) -> None:
        """Cut a rectangular slot/notch strictly inside a PEC sheet on plane z = z_mm."""
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j0, j1 = self.idx_y(y0_mm), self.idx_y(y1_mm)
        k = self.idx_z(z_mm)
        # Clear strictly interior edges (keep boundary edges intact unless completely cleared)
        if i1 > i0 and j1 > j0:
            self.pec_ex[i0:i1, j0 + 1:j1, k] = 0
            self.pec_ey[i0 + 1:i1, j0:j1, k] = 0

    def add_pec_via_z(self, x_mm: float, y_mm: float, z0_mm: float, z1_mm: float) -> None:
        """Add vertical PEC via along z at node (x_mm, y_mm)."""
        i = self.idx_x(x_mm)
        j = self.idx_y(y_mm)
        k0, k1 = self.idx_z(z0_mm), self.idx_z(z1_mm)
        self.pec_ez[i, j, k0:k1] = 1

    def add_pec_wire_x(self, x0_mm: float, x1_mm: float, y_mm: float, z_mm: float) -> None:
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j, k = self.idx_y(y_mm), self.idx_z(z_mm)
        self.pec_ex[i0:i1, j, k] = 1

    def set_lumped_port_z(
        self, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z0_mm: float, z1_mm: float,
        rs: float = 50.0, f0_ghz: float = 0.0, f_max_ghz: float = 8.0,
    ) -> None:
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j0, j1 = self.idx_y(y0_mm), self.idx_y(y1_mm)
        k0, k1 = self.idx_z(z0_mm), self.idx_z(z1_mm)
        # Ensure no PEC blocks the port Ez edges
        self.pec_ez[i0:i1 + 1, j0:j1 + 1, k0:k1] = 0
        tau = 0.5 / (f_max_ghz * 1e9) if f0_ghz == 0.0 else 1.0 / (np.pi * f_max_ghz * 1e9)
        t0 = 4.0 * tau
        self.port = PortSpec(2, i0, i1, j0, j1, k0, k1, rs, f0_ghz * 1e9, f_max_ghz * 1e9, t0, tau)

    def set_lumped_port_x(
        self, x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z0_mm: float, z1_mm: float,
        rs: float = 50.0, f0_ghz: float = 0.0, f_max_ghz: float = 8.0,
    ) -> None:
        i0, i1 = self.idx_x(x0_mm), self.idx_x(x1_mm)
        j0, j1 = self.idx_y(y0_mm), self.idx_y(y1_mm)
        k0, k1 = self.idx_z(z0_mm), self.idx_z(z1_mm)
        self.pec_ex[i0:i1, j0:j1 + 1, k0:k1 + 1] = 0
        tau = 0.5 / (f_max_ghz * 1e9) if f0_ghz == 0.0 else 1.0 / (np.pi * f_max_ghz * 1e9)
        t0 = 4.0 * tau
        self.port = PortSpec(0, i0, i1, j0, j1, k0, k1, rs, f0_ghz * 1e9, f_max_ghz * 1e9, t0, tau)

    def run(
        self,
        n_steps: int = 8000,
        cfl: float = 0.96,
        energy_stop_db: float = -45.0,
        f_eval_ghz: np.ndarray | None = None,
        ntff_freqs_ghz: list[float] | None = None,
        ff_theta: np.ndarray | None = None,
        ff_phi: np.ndarray | None = None,
        hbox_margin: int = 3,
        slice_z_cu_mm: float | None = None,
        z0_ref: float = 50.0,
    ) -> dict:
        if self.port is None:
            raise ValueError("No lumped port configured.")
        lib = get_lib()

        v_port = np.zeros(n_steps, dtype=np.float64)
        i_port = np.zeros(n_steps, dtype=np.float64)
        i_src = np.zeros(n_steps, dtype=np.float64)
        v_src = np.zeros(n_steps, dtype=np.float64)
        energy = np.zeros(n_steps, dtype=np.float64)
        steps_run = ctypes.c_int(0)
        dt_val = ctypes.c_double(0.0)

        # NTFF setup
        do_ntff = bool(ntff_freqs_ghz) and ff_theta is not None and ff_phi is not None
        if do_ntff:
            dft_f = np.ascontiguousarray(np.array(ntff_freqs_ghz, dtype=np.float64) * 1e9)
            th = np.ascontiguousarray(ff_theta, dtype=np.float64)
            ph = np.ascontiguousarray(ff_phi, dtype=np.float64)
            nf, nd = len(dft_f), len(th)
            hb = HuygensBox(
                1,
                self.n_pml + hbox_margin, self.nx - self.n_pml - hbox_margin,
                self.n_pml + hbox_margin, self.ny - self.n_pml - hbox_margin,
                self.n_pml + hbox_margin, self.nz - self.n_pml - hbox_margin,
            )
            pr_near = np.zeros(nf, dtype=np.float64)
            eth_re = np.zeros(nf * nd, dtype=np.float64)
            eth_im = np.zeros(nf * nd, dtype=np.float64)
            eph_re = np.zeros(nf * nd, dtype=np.float64)
            eph_im = np.zeros(nf * nd, dtype=np.float64)
        else:
            dft_f = np.zeros(1, dtype=np.float64)
            th = np.zeros(1, dtype=np.float64)
            ph = np.zeros(1, dtype=np.float64)
            nf, nd = 0, 0
            hb = HuygensBox(0, 0, 0, 0, 0, 0, 0)
            pr_near = np.zeros(1, dtype=np.float64)
            eth_re = np.zeros(1, dtype=np.float64)
            eth_im = np.zeros(1, dtype=np.float64)
            eph_re = np.zeros(1, dtype=np.float64)
            eph_im = np.zeros(1, dtype=np.float64)

        # 2D copper-plane slice setup
        do_slice = (slice_z_cu_mm is not None) and bool(ntff_freqs_ghz)
        if do_slice:
            k_cu = self.idx_z(slice_z_cu_mm)
            k_ez = max(0, k_cu - 1)
            sl_ez_re = np.zeros((self.nx + 1, self.ny + 1), dtype=np.float64)
            sl_ez_im = np.zeros((self.nx + 1, self.ny + 1), dtype=np.float64)
            sl_jx_re = np.zeros((self.nx, self.ny), dtype=np.float64)
            sl_jx_im = np.zeros((self.nx, self.ny), dtype=np.float64)
            sl_jy_re = np.zeros((self.nx, self.ny), dtype=np.float64)
            sl_jy_im = np.zeros((self.nx, self.ny), dtype=np.float64)
        else:
            k_cu, k_ez = 1, 0
            sl_ez_re = np.zeros(1, dtype=np.float64)
            sl_ez_im = np.zeros(1, dtype=np.float64)
            sl_jx_re = np.zeros(1, dtype=np.float64)
            sl_jx_im = np.zeros(1, dtype=np.float64)
            sl_jy_re = np.zeros(1, dtype=np.float64)
            sl_jy_im = np.zeros(1, dtype=np.float64)

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        rc = lib.run_fdtd_3d(
            self.nx, self.ny, self.nz,
            self.dx.ctypes.data_as(c_dp),
            self.dy.ctypes.data_as(c_dp),
            self.dz.ctypes.data_as(c_dp),
            self.n_pml,
            self.eps_r.ctypes.data_as(c_dp),
            self.sigma.ctypes.data_as(c_dp),
            self.pec_ex.ctypes.data_as(c_u8p),
            self.pec_ey.ctypes.data_as(c_u8p),
            self.pec_ez.ctypes.data_as(c_u8p),
            ctypes.byref(self.port),
            n_steps, cfl, energy_stop_db,
            ctypes.byref(steps_run), ctypes.byref(dt_val),
            v_port.ctypes.data_as(c_dp),
            i_port.ctypes.data_as(c_dp),
            i_src.ctypes.data_as(c_dp),
            v_src.ctypes.data_as(c_dp),
            energy.ctypes.data_as(c_dp),
            ctypes.byref(hb),
            nf, dft_f.ctypes.data_as(c_dp),
            nd, th.ctypes.data_as(c_dp), ph.ctypes.data_as(c_dp),
            pr_near.ctypes.data_as(c_dp),
            eth_re.ctypes.data_as(c_dp), eth_im.ctypes.data_as(c_dp),
            eph_re.ctypes.data_as(c_dp), eph_im.ctypes.data_as(c_dp),
            1 if do_slice else 0, k_ez, k_cu,
            sl_ez_re.ctypes.data_as(c_dp), sl_ez_im.ctypes.data_as(c_dp),
            sl_jx_re.ctypes.data_as(c_dp), sl_jx_im.ctypes.data_as(c_dp),
            sl_jy_re.ctypes.data_as(c_dp), sl_jy_im.ctypes.data_as(c_dp),
        )
        if rc != 0:
            raise RuntimeError(f"FDTD solver failed with code {rc}")

        ns = steps_run.value
        dt = dt_val.value
        v_p = v_port[:ns]
        i_p = i_port[:ns]
        i_s = i_src[:ns]
        v_s = v_src[:ns]
        en = energy[:ns]

        # Exact continuous-time DFT at requested evaluation frequencies
        if f_eval_ghz is None:
            f_eval_ghz = np.linspace(0.5, 8.0, 301)
        f_eval_hz = np.asarray(f_eval_ghz, dtype=np.float64) * 1e9

        # Fast zero-padded FFT + complex interpolation (or direct DFT for small arrays)
        n_fft = 1 << int(np.ceil(np.log2(max(ns * 4, 65536))))
        freqs_fft = np.fft.rfftfreq(n_fft, d=dt)
        omega_fft = 2.0 * np.pi * freqs_fft
        # Exact time alignment: V at (n+1)dt, I and Vs at (n+0.5)dt
        Vf_all = np.fft.rfft(v_p, n=n_fft) * dt * np.exp(-1j * omega_fft * dt)
        If_all = np.fft.rfft(i_p, n=n_fft) * dt * np.exp(-1j * omega_fft * 0.5 * dt)
        Isf_all = np.fft.rfft(i_s, n=n_fft) * dt * np.exp(-1j * omega_fft * 0.5 * dt)
        Vsf_all = np.fft.rfft(v_s, n=n_fft) * dt * np.exp(-1j * omega_fft * 0.5 * dt)

        def interp_complex(arr_fft, f_hz):
            return np.interp(f_hz, freqs_fft, arr_fft.real) + 1j * np.interp(f_hz, freqs_fft, arr_fft.imag)

        Vf = interp_complex(Vf_all, f_eval_hz)
        If = interp_complex(If_all, f_eval_hz)
        Isf = interp_complex(Isf_all, f_eval_hz)
        Vsf = interp_complex(Vsf_all, f_eval_hz)

        # Port input impedance using Ampere-loop current (circuit current entering structure)
        Zin = Vf / np.where(np.abs(If) > 1e-30, If, 1e-30)
        Zin_src = Vf / np.where(np.abs(Isf) > 1e-30, Isf, 1e-30)
        S11 = (Zin - z0_ref) / (Zin + z0_ref)
        S11_db = 20.0 * np.log10(np.maximum(np.abs(S11), 1e-12))
        mag_s = np.minimum(np.abs(S11), 0.9999)
        vswr = (1.0 + mag_s) / (1.0 - mag_s)

        res = {
            "steps_run": ns,
            "dt": dt,
            "grid_shape": (self.nx, self.ny, self.nz),
            "freqs_ghz": np.asarray(f_eval_ghz, dtype=np.float64),
            "Zin": Zin,
            "Zin_src": Zin_src,
            "S11": S11,
            "S11_db": S11_db,
            "VSWR": vswr,
            "v_port": v_p,
            "i_port": i_p,
            "v_src": v_s,
            "energy": en,
        }

        if do_ntff:
            ntff_list = []
            for fi, f_ghz in enumerate(ntff_freqs_ghz):
                f_hz = f_ghz * 1e9
                v_f = interp_complex(Vf_all, f_hz)
                i_f = interp_complex(If_all, f_hz)
                vs_f = interp_complex(Vsf_all, f_hz)
                zin_f = v_f / i_f
                s11_f = (zin_f - z0_ref) / (zin_f + z0_ref)
                p_acc = 0.5 * float(np.real(v_f * np.conj(i_f)))
                p_avail = float(np.abs(vs_f) ** 2 / (8.0 * self.port.rs))
                p_rad = float(pr_near[fi])

                s0, s1 = fi * nd, (fi + 1) * nd
                eth = eth_re[s0:s1] + 1j * eth_im[s0:s1]
                eph = eph_re[s0:s1] + 1j * eph_im[s0:s1]
                # Radiation intensity U(theta, phi) = (|E_th|^2 + |E_ph|^2) / (2 * eta0)
                U = (np.abs(eth) ** 2 + np.abs(eph) ** 2) / (2.0 * ETA0)
                eta_rad = p_rad / p_acc if p_acc > 0 else 0.0
                D_lin = (4.0 * np.pi * U / p_rad) if p_rad > 0 else np.zeros_like(U)
                G_lin = (4.0 * np.pi * U / p_acc) if p_acc > 0 else np.zeros_like(U)
                G_real_lin = (1.0 - np.abs(s11_f) ** 2) * G_lin

                ntff_list.append({
                    "freq_ghz": f_ghz,
                    "Zin": complex(zin_f),
                    "S11": complex(s11_f),
                    "S11_db": float(20.0 * np.log10(max(abs(s11_f), 1e-12))),
                    "P_acc": p_acc,
                    "P_avail": p_avail,
                    "P_rad_near": p_rad,
                    "eta_rad": float(eta_rad),
                    "U": U,
                    "D_lin": D_lin,
                    "D_dbi": 10.0 * np.log10(np.maximum(D_lin, 1e-12)),
                    "G_dbi": 10.0 * np.log10(np.maximum(G_lin, 1e-12)),
                    "G_real_dbi": 10.0 * np.log10(np.maximum(G_real_lin, 1e-12)),
                    "D_max_dbi": float(10.0 * np.log10(max(np.max(D_lin), 1e-12))),
                    "G_max_dbi": float(10.0 * np.log10(max(np.max(G_lin), 1e-12))),
                    "G_real_max_dbi": float(10.0 * np.log10(max(np.max(G_real_lin), 1e-12))),
                })
            res["ntff"] = ntff_list

        if do_slice:
            res["slice"] = {
                "x_mm": self.x * 1e3,
                "y_mm": self.y * 1e3,
                "xc_mm": 0.5 * (self.x[:-1] + self.x[1:]) * 1e3,
                "yc_mm": 0.5 * (self.y[:-1] + self.y[1:]) * 1e3,
                "Ez": sl_ez_re + 1j * sl_ez_im,
                "Jx": sl_jx_re + 1j * sl_jx_im,
                "Jy": sl_jy_re + 1j * sl_jy_im,
            }

        return res
