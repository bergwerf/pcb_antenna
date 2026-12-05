// =============================================================================
// 3D Graded-Mesh FDTD Electromagnetic Solver for Multi-GHz PCB Antennas
// =============================================================================
// Features:
//   - Non-uniform (graded) Yee grid for sub-mm PCB substrates and traces
//   - Convolutional Perfectly Matched Layer (CPML, Roden & Gedney 2000) on all
//     six boundaries
//   - Lossy dielectric substrates (eps_r, sigma_d = omega * eps0 * eps_r * tan_d)
//   - Thin-sheet PEC / finite-conductivity copper traces, ground planes, and vias
//   - Exact 50-ohm semi-implicit resistive lumped voltage source port (x, y, or z)
//   - On-the-fly Huygens-box DFT for exact 3D Near-to-Far-Field (NTFF) radiation
//     patterns, directivity, radiation efficiency, and realized gain
//   - On-the-fly 2D copper-plane E-field & surface-current DFT snapshots
//   - OpenMP multi-threaded inner loops
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdio>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double C0   = 299792458.0;
constexpr double MU0  = 4.0 * M_PI * 1e-7;
constexpr double EPS0 = 1.0 / (MU0 * C0 * C0);
constexpr double ETA0 = MU0 * C0; // ~376.730313668 Ohm

inline size_t idx3(int i, int j, int k, int ny, int nz) {
    return (static_cast<size_t>(i) * ny + j) * nz + k;
}

struct Cpml1D {
    int n_pml = 8;
    int n_cells = 0; // number of primary cells along this axis
    // Arrays indexed by node (for E updates, 0..n_cells) and cell (for H updates, 0..n_cells-1)
    std::vector<double> ke, be, ce;
    std::vector<double> kh, bh, ch;

    void init(int n_cells_in, int npml_in, const double* d_cell, double dt) {
        n_cells = n_cells_in;
        n_pml = npml_in;
        ke.assign(n_cells + 1, 1.0);
        be.assign(n_cells + 1, 0.0);
        ce.assign(n_cells + 1, 0.0);
        kh.assign(n_cells, 1.0);
        bh.assign(n_cells, 0.0);
        ch.assign(n_cells, 0.0);

        const double m = 3.5;
        const double ma = 1.0;
        const double kappa_max = 7.0;
        const double alpha_max = 0.05;

        // Low side (index 0 .. n_pml-1)
        double d_lo = d_cell[0];
        double sig_max_lo = 0.8 * (m + 1.0) / (ETA0 * d_lo);
        // High side (index n_cells-n_pml .. n_cells-1)
        double d_hi = d_cell[n_cells - 1];
        double sig_max_hi = 0.8 * (m + 1.0) / (ETA0 * d_hi);

        // E-nodes (0 .. n_cells): depth measured from inner PML interface
        for (int i = 0; i <= n_cells; ++i) {
            double depth = 0.0;
            double sig_max = 0.0;
            if (i < n_pml) {
                depth = static_cast<double>(n_pml - i) / n_pml;
                sig_max = sig_max_lo;
            } else if (i > n_cells - n_pml) {
                depth = static_cast<double>(i - (n_cells - n_pml)) / n_pml;
                sig_max = sig_max_hi;
            }
            if (depth > 0.0) {
                if (depth > 1.0) depth = 1.0;
                double sig = sig_max * std::pow(depth, m);
                double kap = 1.0 + (kappa_max - 1.0) * std::pow(depth, m);
                double alp = alpha_max * std::pow(1.0 - depth, ma);
                double b = std::exp(-((sig / kap) + alp) * (dt / EPS0));
                double denom = sig * kap + kap * kap * alp;
                double c = (denom > 1e-30) ? (sig * (b - 1.0) / denom) : 0.0;
                ke[i] = kap;
                be[i] = b;
                ce[i] = c;
            }
        }

        // H-cells (0 .. n_cells-1): located at i + 0.5
        for (int i = 0; i < n_cells; ++i) {
            double depth = 0.0;
            double sig_max = 0.0;
            if (i < n_pml) {
                depth = (static_cast<double>(n_pml) - (i + 0.5)) / n_pml;
                sig_max = sig_max_lo;
            } else if (i >= n_cells - n_pml) {
                depth = ((i + 0.5) - static_cast<double>(n_cells - n_pml)) / n_pml;
                sig_max = sig_max_hi;
            }
            if (depth > 0.0) {
                if (depth > 1.0) depth = 1.0;
                double sig = sig_max * std::pow(depth, m);
                double kap = 1.0 + (kappa_max - 1.0) * std::pow(depth, m);
                double alp = alpha_max * std::pow(1.0 - depth, ma);
                double b = std::exp(-((sig / kap) + alp) * (dt / EPS0));
                double denom = sig * kap + kap * kap * alp;
                double c = (denom > 1e-30) ? (sig * (b - 1.0) / denom) : 0.0;
                kh[i] = kap;
                bh[i] = b;
                ch[i] = c;
            }
        }
    }
};

} // namespace

extern "C" {

// Port configuration struct (matches ctypes.Structure in Python)
struct PortSpec {
    int dir;       // 0 = x, 1 = y, 2 = z
    int i0, i1;    // inclusive for transverse, [0,1) for longitudinal
    int j0, j1;
    int k0, k1;
    double rs;     // internal resistance (e.g. 50.0 Ohm)
    double f0;     // Gaussian center frequency (Hz), 0 for baseband Gaussian
    double bw;     // Gaussian bandwidth (Hz)
    double t0;     // pulse delay (s)
    double tau;    // pulse width (s)
};

// Huygens box bounds (cell indices inside airbox)
struct HuygensBox {
    int enabled;
    int i0, i1; // faces at x_i0 and x_i1
    int j0, j1; // faces at y_j0 and y_j1
    int k0, k1; // faces at z_k0 and z_k1
};

// Main 3D FDTD runner
// Returns 0 on success.
// Cell-centered material arrays: eps_r[nx*ny*nz], sigma[nx*ny*nz]
// PEC masks (uint8):
//   pec_ex[nx * (ny+1) * (nz+1)]
//   pec_ey[(nx+1) * ny * (nz+1)]
//   pec_ez[(nx+1) * (ny+1) * nz]
// Optional sheet surface resistance (Ohm/sq) for copper loss (0.0 = PEC)
// Outputs:
//   v_port_out[n_steps], i_port_out[n_steps], v_src_out[n_steps], energy_out[n_steps]
//   dt_out[1]
// If hbox->enabled != 0 and n_freqs > 0:
//   ntff_out: flattened complex (real, imag) radiation surface currents or
//   directly computes U(theta,phi), P_rad, E_theta, E_phi?
//   Even cleaner: we accumulate DFT of tangential E and H on all 6 Huygens faces
//   and compute BOTH near-field P_rad and far-field (E_theta, E_phi) on a
//   requested list of (theta, phi) directions!
//   Also outputs 2D DFT slice of Ez (at k_slice_ez) and Hx, Hy (above/below k_slice_cu)
//   for the first target frequency f_dft[0]!
int run_fdtd_3d(
    int nx, int ny, int nz,
    const double* dx, const double* dy, const double* dz,
    int n_pml,
    const double* eps_r_cell,
    const double* sigma_cell,
    const uint8_t* pec_ex,
    const uint8_t* pec_ey,
    const uint8_t* pec_ez,
    const PortSpec* port,
    int n_steps,
    double cfl_factor,
    double energy_stop_db,
    int* steps_run_out,
    double* dt_out,
    double* v_port_out,
    double* i_port_out,
    double* i_src_out,
    double* v_src_out,
    double* energy_out,
    // Huygens NTFF parameters
    const HuygensBox* hbox,
    int n_dft_freqs,
    const double* dft_freqs,
    int n_ff_dirs,
    const double* ff_theta,
    const double* ff_phi,
    double* pr_near_out,       // [n_dft_freqs] Poynting flux radiated power
    double* ff_eth_re_out,     // [n_dft_freqs * n_ff_dirs]
    double* ff_eth_im_out,     // [n_dft_freqs * n_ff_dirs]
    double* ff_eph_re_out,     // [n_dft_freqs * n_ff_dirs]
    double* ff_eph_im_out,     // [n_dft_freqs * n_ff_dirs]
    // Optional 2D copper-plane field slice at dft_freqs[0]
    int slice_enabled,
    int k_slice_ez,            // cell k for Ez(i, j, k_slice_ez) (size (nx+1)*(ny+1))
    int k_slice_cu,            // node k for copper plane: Js = z_hat x (H(k_cu) - H(k_cu-1))
    double* slice_ez_re,       // [(nx+1)*(ny+1)]
    double* slice_ez_im,       // [(nx+1)*(ny+1)]
    double* slice_jx_re,       // [nx*ny]
    double* slice_jx_im,       // [nx*ny]
    double* slice_jy_re,       // [nx*ny]
    double* slice_jy_im        // [nx*ny]
) {
    // 1. Dual spacings and node coordinates
    std::vector<double> x_node(nx + 1, 0.0), y_node(ny + 1, 0.0), z_node(nz + 1, 0.0);
    for (int i = 0; i < nx; ++i) x_node[i + 1] = x_node[i] + dx[i];
    for (int j = 0; j < ny; ++j) y_node[j + 1] = y_node[j] + dy[j];
    for (int k = 0; k < nz; ++k) z_node[k + 1] = z_node[k] + dz[k];

    std::vector<double> dxh(nx + 1, 0.0), dyh(ny + 1, 0.0), dzh(nz + 1, 0.0);
    dxh[0] = dx[0]; dxh[nx] = dx[nx - 1];
    for (int i = 1; i < nx; ++i) dxh[i] = 0.5 * (dx[i - 1] + dx[i]);
    dyh[0] = dy[0]; dyh[ny] = dy[ny - 1];
    for (int j = 1; j < ny; ++j) dyh[j] = 0.5 * (dy[j - 1] + dy[j]);
    dzh[0] = dz[0]; dzh[nz] = dz[nz - 1];
    for (int k = 1; k < nz; ++k) dzh[k] = 0.5 * (dz[k - 1] + dz[k]);

    // 2. CFL time step
    double min_inv_dt = 0.0;
    for (int i = 0; i < nx; ++i) {
        double ix2 = 1.0 / (dx[i] * dx[i]);
        for (int j = 0; j < ny; ++j) {
            double ixy2 = ix2 + 1.0 / (dy[j] * dy[j]);
            for (int k = 0; k < nz; ++k) {
                double val = std::sqrt(ixy2 + 1.0 / (dz[k] * dz[k]));
                if (val > min_inv_dt) min_inv_dt = val;
            }
        }
    }
    double dt = cfl_factor / (C0 * min_inv_dt);
    *dt_out = dt;

    // 3. CPML setup
    Cpml1D pml_x, pml_y, pml_z;
    pml_x.init(nx, n_pml, dx, dt);
    pml_y.init(ny, n_pml, dy, dt);
    pml_z.init(nz, n_pml, dz, dt);

    // 4. Allocate fields
    const int nxp = nx + 1, nyp = ny + 1, nzp = nz + 1;
    std::vector<double> Ex(static_cast<size_t>(nx)  * nyp * nzp, 0.0);
    std::vector<double> Ey(static_cast<size_t>(nxp) * ny  * nzp, 0.0);
    std::vector<double> Ez(static_cast<size_t>(nxp) * nyp * nz,  0.0);
    std::vector<double> Hx(static_cast<size_t>(nxp) * ny  * nz,  0.0);
    std::vector<double> Hy(static_cast<size_t>(nx)  * nyp * nz,  0.0);
    std::vector<double> Hz(static_cast<size_t>(nx)  * ny  * nzp, 0.0);

    // Update coefficients Ca, Cb for Ex, Ey, Ez
    std::vector<double> Cax(Ex.size(), 1.0), Cbx(Ex.size(), 0.0);
    std::vector<double> Cay(Ey.size(), 1.0), Cby(Ey.size(), 0.0);
    std::vector<double> Caz(Ez.size(), 1.0), Cbz(Ez.size(), 0.0);

    auto get_eps = [&](int i, int j, int k) -> double {
        i = std::clamp(i, 0, nx - 1);
        j = std::clamp(j, 0, ny - 1);
        k = std::clamp(k, 0, nz - 1);
        return eps_r_cell[idx3(i, j, k, ny, nz)] * EPS0;
    };
    auto get_sig = [&](int i, int j, int k) -> double {
        i = std::clamp(i, 0, nx - 1);
        j = std::clamp(j, 0, ny - 1);
        k = std::clamp(k, 0, nz - 1);
        return sigma_cell[idx3(i, j, k, ny, nz)];
    };

    // Dual-cell area-weighted material averaging on E-edges
    for (int i = 0; i < nx; ++i) {
        for (int j = 1; j < ny; ++j) {
            double wy0 = 0.5 * dy[j - 1], wy1 = 0.5 * dy[j];
            for (int k = 1; k < nz; ++k) {
                size_t id = idx3(i, j, k, nyp, nzp);
                if (pec_ex[id]) { Cax[id] = 0.0; Cbx[id] = 0.0; continue; }
                double wz0 = 0.5 * dz[k - 1], wz1 = 0.5 * dz[k];
                double area = (wy0 + wy1) * (wz0 + wz1);
                double eps = (wy0*wz0*get_eps(i,j-1,k-1) + wy1*wz0*get_eps(i,j,k-1) +
                              wy0*wz1*get_eps(i,j-1,k)   + wy1*wz1*get_eps(i,j,k)) / area;
                double sig = (wy0*wz0*get_sig(i,j-1,k-1) + wy1*wz0*get_sig(i,j,k-1) +
                              wy0*wz1*get_sig(i,j-1,k)   + wy1*wz1*get_sig(i,j,k)) / area;
                double a = eps / dt + 0.5 * sig;
                double b = eps / dt - 0.5 * sig;
                Cax[id] = b / a;
                Cbx[id] = 1.0 / a;
            }
        }
    }
    for (int i = 1; i < nx; ++i) {
        double wx0 = 0.5 * dx[i - 1], wx1 = 0.5 * dx[i];
        for (int j = 0; j < ny; ++j) {
            for (int k = 1; k < nz; ++k) {
                size_t id = idx3(i, j, k, ny, nzp);
                if (pec_ey[id]) { Cay[id] = 0.0; Cby[id] = 0.0; continue; }
                double wz0 = 0.5 * dz[k - 1], wz1 = 0.5 * dz[k];
                double area = (wx0 + wx1) * (wz0 + wz1);
                double eps = (wx0*wz0*get_eps(i-1,j,k-1) + wx1*wz0*get_eps(i,j,k-1) +
                              wx0*wz1*get_eps(i-1,j,k)   + wx1*wz1*get_eps(i,j,k)) / area;
                double sig = (wx0*wz0*get_sig(i-1,j,k-1) + wx1*wz0*get_sig(i,j,k-1) +
                              wx0*wz1*get_sig(i-1,j,k)   + wx1*wz1*get_sig(i,j,k)) / area;
                double a = eps / dt + 0.5 * sig;
                double b = eps / dt - 0.5 * sig;
                Cay[id] = b / a;
                Cby[id] = 1.0 / a;
            }
        }
    }
    for (int i = 1; i < nx; ++i) {
        double wx0 = 0.5 * dx[i - 1], wx1 = 0.5 * dx[i];
        for (int j = 1; j < ny; ++j) {
            double wy0 = 0.5 * dy[j - 1], wy1 = 0.5 * dy[j];
            double area = (wx0 + wx1) * (wy0 + wy1);
            for (int k = 0; k < nz; ++k) {
                size_t id = idx3(i, j, k, nyp, nz);
                if (pec_ez[id]) { Caz[id] = 0.0; Cbz[id] = 0.0; continue; }
                double eps = (wx0*wy0*get_eps(i-1,j-1,k) + wx1*wy0*get_eps(i,j-1,k) +
                              wx0*wy1*get_eps(i-1,j,k)   + wx1*wy1*get_eps(i,j,k)) / area;
                double sig = (wx0*wy0*get_sig(i-1,j-1,k) + wx1*wy0*get_sig(i,j-1,k) +
                              wx0*wy1*get_sig(i-1,j,k)   + wx1*wy1*get_sig(i,j,k)) / area;
                double a = eps / dt + 0.5 * sig;
                double b = eps / dt - 0.5 * sig;
                Caz[id] = b / a;
                Cbz[id] = 1.0 / a;
            }
        }
    }

    // 5. Lumped port setup (semi-implicit resistive source)
    double port_L = 0.0, port_Atot = 0.0, port_sigma = 0.0;
    if (port->dir == 2) {
        // z-directed port: i in [i0, i1], j in [j0, j1], k in [k0, k1-1]
        for (int k = port->k0; k < port->k1; ++k) port_L += dz[k];
        for (int i = port->i0; i <= port->i1; ++i)
            for (int j = port->j0; j <= port->j1; ++j)
                port_Atot += dxh[i] * dyh[j];
        port_sigma = port_L / (port->rs * port_Atot);
        for (int i = port->i0; i <= port->i1; ++i) {
            double wx0 = 0.5 * dx[i - 1], wx1 = 0.5 * dx[i];
            for (int j = port->j0; j <= port->j1; ++j) {
                double wy0 = 0.5 * dy[j - 1], wy1 = 0.5 * dy[j];
                double area = (wx0 + wx1) * (wy0 + wy1);
                for (int k = port->k0; k < port->k1; ++k) {
                    size_t id = idx3(i, j, k, nyp, nz);
                    double eps = (wx0*wy0*get_eps(i-1,j-1,k) + wx1*wy0*get_eps(i,j-1,k) +
                                  wx0*wy1*get_eps(i-1,j,k)   + wx1*wy1*get_eps(i,j,k)) / area;
                    double sig = (wx0*wy0*get_sig(i-1,j-1,k) + wx1*wy0*get_sig(i,j-1,k) +
                                  wx0*wy1*get_sig(i-1,j,k)   + wx1*wy1*get_sig(i,j,k)) / area + port_sigma;
                    double a = eps / dt + 0.5 * sig;
                    double b = eps / dt - 0.5 * sig;
                    Caz[id] = b / a;
                    Cbz[id] = 1.0 / a;
                }
            }
        }
    } else if (port->dir == 0) {
        // x-directed port: i in [i0, i1-1], j in [j0, j1], k in [k0, k1]
        for (int i = port->i0; i < port->i1; ++i) port_L += dx[i];
        for (int j = port->j0; j <= port->j1; ++j)
            for (int k = port->k0; k <= port->k1; ++k)
                port_Atot += dyh[j] * dzh[k];
        port_sigma = port_L / (port->rs * port_Atot);
        for (int i = port->i0; i < port->i1; ++i) {
            for (int j = port->j0; j <= port->j1; ++j) {
                double wy0 = 0.5 * dy[j - 1], wy1 = 0.5 * dy[j];
                for (int k = port->k0; k <= port->k1; ++k) {
                    size_t id = idx3(i, j, k, nyp, nzp);
                    double wz0 = 0.5 * dz[k - 1], wz1 = 0.5 * dz[k];
                    double area = (wy0 + wy1) * (wz0 + wz1);
                    double eps = (wy0*wz0*get_eps(i,j-1,k-1) + wy1*wz0*get_eps(i,j,k-1) +
                                  wy0*wz1*get_eps(i,j-1,k)   + wy1*wz1*get_eps(i,j,k)) / area;
                    double sig = (wy0*wz0*get_sig(i,j-1,k-1) + wy1*wz0*get_sig(i,j,k-1) +
                                  wy0*wz1*get_sig(i,j-1,k)   + wy1*wz1*get_sig(i,j,k)) / area + port_sigma;
                    double a = eps / dt + 0.5 * sig;
                    double b = eps / dt - 0.5 * sig;
                    Cax[id] = b / a;
                    Cbx[id] = 1.0 / a;
                }
            }
        }
    } else if (port->dir == 1) {
        // y-directed port: i in [i0, i1], j in [j0, j1-1], k in [k0, k1]
        for (int j = port->j0; j < port->j1; ++j) port_L += dy[j];
        for (int i = port->i0; i <= port->i1; ++i)
            for (int k = port->k0; k <= port->k1; ++k)
                port_Atot += dxh[i] * dzh[k];
        port_sigma = port_L / (port->rs * port_Atot);
        for (int i = port->i0; i <= port->i1; ++i) {
            double wx0 = 0.5 * dx[i - 1], wx1 = 0.5 * dx[i];
            for (int j = port->j0; j < port->j1; ++j) {
                for (int k = port->k0; k <= port->k1; ++k) {
                    size_t id = idx3(i, j, k, ny, nzp);
                    double wz0 = 0.5 * dz[k - 1], wz1 = 0.5 * dz[k];
                    double area = (wx0 + wx1) * (wz0 + wz1);
                    double eps = (wx0*wz0*get_eps(i-1,j,k-1) + wx1*wz0*get_eps(i,j,k-1) +
                                  wx0*wz1*get_eps(i-1,j,k)   + wx1*wz1*get_eps(i,j,k)) / area;
                    double sig = (wx0*wz0*get_sig(i-1,j,k-1) + wx1*wz0*get_sig(i,j,k-1) +
                                  wx0*wz1*get_sig(i-1,j,k)   + wx1*wz1*get_sig(i,j,k)) / area + port_sigma;
                    double a = eps / dt + 0.5 * sig;
                    double b = eps / dt - 0.5 * sig;
                    Cay[id] = b / a;
                    Cby[id] = 1.0 / a;
                }
            }
        }
    }

    // 6. CPML auxiliary psi arrays (allocated only in PML slabs for cache efficiency)
    const int p2 = 2 * n_pml;
    // X-slabs: i in [0..n_pml-1] and [nx-n_pml..nx-1] (H), or [1..n_pml-1] and [nx-n_pml+1..nx-1] (E)
    // Simpler & branch-free: full slab indexing [0..2*n_pml] along PML axis
    auto psi_x_slot = [&](int i) -> int { return (i < n_pml) ? i : (i - (nx - n_pml) + n_pml); };
    auto psi_y_slot = [&](int j) -> int { return (j < n_pml) ? j : (j - (ny - n_pml) + n_pml); };
    auto psi_z_slot = [&](int k) -> int { return (k < n_pml) ? k : (k - (nz - n_pml) + n_pml); };

    const int px_sz = p2 + 1, py_sz = p2 + 1, pz_sz = p2 + 1;
    std::vector<double> psi_eyx(static_cast<size_t>(px_sz) * ny  * nzp, 0.0);
    std::vector<double> psi_ezx(static_cast<size_t>(px_sz) * nyp * nz,  0.0);
    std::vector<double> psi_exy(static_cast<size_t>(nx)  * py_sz * nzp, 0.0);
    std::vector<double> psi_ezy(static_cast<size_t>(nxp) * py_sz * nz,  0.0);
    std::vector<double> psi_exz(static_cast<size_t>(nx)  * nyp * pz_sz, 0.0);
    std::vector<double> psi_eyz(static_cast<size_t>(nxp) * ny  * pz_sz, 0.0);

    std::vector<double> psi_hyx(static_cast<size_t>(p2) * nyp * nz,  0.0);
    std::vector<double> psi_hzx(static_cast<size_t>(p2) * ny  * nzp, 0.0);
    std::vector<double> psi_hxy(static_cast<size_t>(nxp) * p2 * nz,  0.0);
    std::vector<double> psi_hzy(static_cast<size_t>(nx)  * p2 * nzp, 0.0);
    std::vector<double> psi_hxz(static_cast<size_t>(nxp) * ny  * p2, 0.0);
    std::vector<double> psi_hyz(static_cast<size_t>(nx)  * nyp * p2, 0.0);

    // 7. Huygens box DFT buffers (6 faces, each face stores tangential E1, E2, H1, H2 as Re/Im for each freq)
    struct FaceDFT {
        int n1 = 0, n2 = 0;
        // [f * n1 * n2 + idx]
        std::vector<double> e1_re, e1_im, e2_re, e2_im;
        std::vector<double> h1_re, h1_im, h2_re, h2_im;
        void alloc(int nf, int a, int b) {
            n1 = a; n2 = b;
            size_t sz = static_cast<size_t>(nf) * a * b;
            e1_re.assign(sz, 0.0); e1_im.assign(sz, 0.0);
            e2_re.assign(sz, 0.0); e2_im.assign(sz, 0.0);
            h1_re.assign(sz, 0.0); h1_im.assign(sz, 0.0);
            h2_re.assign(sz, 0.0); h2_im.assign(sz, 0.0);
        }
    };
    FaceDFT f_xm, f_xp, f_ym, f_yp, f_zm, f_zp;
    int hi0 = 0, hi1 = 0, hj0 = 0, hj1 = 0, hk0 = 0, hk1 = 0;
    const bool do_ntff = (hbox && hbox->enabled && n_dft_freqs > 0);
    if (do_ntff) {
        hi0 = hbox->i0; hi1 = hbox->i1;
        hj0 = hbox->j0; hj1 = hbox->j1;
        hk0 = hbox->k0; hk1 = hbox->k1;
        f_xm.alloc(n_dft_freqs, hj1 - hj0, hk1 - hk0);
        f_xp.alloc(n_dft_freqs, hj1 - hj0, hk1 - hk0);
        f_ym.alloc(n_dft_freqs, hi1 - hi0, hk1 - hk0);
        f_yp.alloc(n_dft_freqs, hi1 - hi0, hk1 - hk0);
        f_zm.alloc(n_dft_freqs, hi1 - hi0, hj1 - hj0);
        f_zp.alloc(n_dft_freqs, hi1 - hi0, hj1 - hj0);
    }

    if (slice_enabled && n_dft_freqs > 0) {
        std::memset(slice_ez_re, 0, sizeof(double) * nxp * nyp);
        std::memset(slice_ez_im, 0, sizeof(double) * nxp * nyp);
        std::memset(slice_jx_re, 0, sizeof(double) * nx * ny);
        std::memset(slice_jx_im, 0, sizeof(double) * nx * ny);
        std::memset(slice_jy_re, 0, sizeof(double) * nx * ny);
        std::memset(slice_jy_im, 0, sizeof(double) * nx * ny);
    }

    const double dt_over_mu0 = dt / MU0;
    double peak_energy = 0.0;
    int steps_run = 0;
    const double stop_ratio = std::pow(10.0, energy_stop_db / 10.0);

    // Precompute omega for DFT frequencies
    std::vector<double> omega_dft(n_dft_freqs, 0.0);
    for (int f = 0; f < n_dft_freqs; ++f) omega_dft[f] = 2.0 * M_PI * dft_freqs[f];

    // =========================================================================
    // Main FDTD Time Loop
    // =========================================================================
    for (int n = 0; n < n_steps; ++n) {
        // ---------------------------------------------------------------------
        // Step A: Update H^{n+1/2} from E^n
        // ---------------------------------------------------------------------
        // Hx(i, j, k): i in [0..nx], j in [0..ny-1], k in [0..nz-1]
        #pragma omp parallel for schedule(static)
        for (int i = 0; i <= nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                const bool py = (j < n_pml || j >= ny - n_pml);
                const int sy = py ? psi_y_slot(j) : 0;
                const double inv_dy = 1.0 / dy[j];
                const double inv_khy = 1.0 / pml_y.kh[j];
                for (int k = 0; k < nz; ++k) {
                    double dEz_dy = (Ez[idx3(i, j + 1, k, nyp, nz)] - Ez[idx3(i, j, k, nyp, nz)]) * inv_dy;
                    double dEy_dz = (Ey[idx3(i, j, k + 1, ny, nzp)] - Ey[idx3(i, j, k, ny, nzp)]) / dz[k];
                    double curl_x = dEz_dy * inv_khy - dEy_dz / pml_z.kh[k];
                    if (py) {
                        size_t pid = idx3(i, sy, k, p2, nz);
                        psi_hxy[pid] = pml_y.bh[j] * psi_hxy[pid] + pml_y.ch[j] * dEz_dy;
                        curl_x += psi_hxy[pid];
                    }
                    if (k < n_pml || k >= nz - n_pml) {
                        int sz = psi_z_slot(k);
                        size_t pid = idx3(i, j, sz, ny, p2);
                        psi_hxz[pid] = pml_z.bh[k] * psi_hxz[pid] + pml_z.ch[k] * dEy_dz;
                        curl_x -= psi_hxz[pid];
                    }
                    Hx[idx3(i, j, k, ny, nz)] -= dt_over_mu0 * curl_x;
                }
            }
        }

        // Hy(i, j, k): i in [0..nx-1], j in [0..ny], k in [0..nz-1]
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            const bool px = (i < n_pml || i >= nx - n_pml);
            const int sx = px ? psi_x_slot(i) : 0;
            const double inv_dx = 1.0 / dx[i];
            const double inv_khx = 1.0 / pml_x.kh[i];
            for (int j = 0; j <= ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    double dEx_dz = (Ex[idx3(i, j, k + 1, nyp, nzp)] - Ex[idx3(i, j, k, nyp, nzp)]) / dz[k];
                    double dEz_dx = (Ez[idx3(i + 1, j, k, nyp, nz)] - Ez[idx3(i, j, k, nyp, nz)]) * inv_dx;
                    double curl_y = dEx_dz / pml_z.kh[k] - dEz_dx * inv_khx;
                    if (k < n_pml || k >= nz - n_pml) {
                        int sz = psi_z_slot(k);
                        size_t pid = idx3(i, j, sz, nyp, p2);
                        psi_hyz[pid] = pml_z.bh[k] * psi_hyz[pid] + pml_z.ch[k] * dEx_dz;
                        curl_y += psi_hyz[pid];
                    }
                    if (px) {
                        size_t pid = idx3(sx, j, k, nyp, nz);
                        psi_hyx[pid] = pml_x.bh[i] * psi_hyx[pid] + pml_x.ch[i] * dEz_dx;
                        curl_y -= psi_hyx[pid];
                    }
                    Hy[idx3(i, j, k, nyp, nz)] -= dt_over_mu0 * curl_y;
                }
            }
        }

        // Hz(i, j, k): i in [0..nx-1], j in [0..ny-1], k in [0..nz]
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            const bool px = (i < n_pml || i >= nx - n_pml);
            const int sx = px ? psi_x_slot(i) : 0;
            const double inv_dx = 1.0 / dx[i];
            const double inv_khx = 1.0 / pml_x.kh[i];
            for (int j = 0; j < ny; ++j) {
                const bool py = (j < n_pml || j >= ny - n_pml);
                const int sy = py ? psi_y_slot(j) : 0;
                const double inv_dy = 1.0 / dy[j];
                const double inv_khy = 1.0 / pml_y.kh[j];
                for (int k = 0; k <= nz; ++k) {
                    double dEy_dx = (Ey[idx3(i + 1, j, k, ny, nzp)] - Ey[idx3(i, j, k, ny, nzp)]) * inv_dx;
                    double dEx_dy = (Ex[idx3(i, j + 1, k, nyp, nzp)] - Ex[idx3(i, j, k, nyp, nzp)]) * inv_dy;
                    double curl_z = dEy_dx * inv_khx - dEx_dy * inv_khy;
                    if (px) {
                        size_t pid = idx3(sx, j, k, ny, nzp);
                        psi_hzx[pid] = pml_x.bh[i] * psi_hzx[pid] + pml_x.ch[i] * dEy_dx;
                        curl_z += psi_hzx[pid];
                    }
                    if (py) {
                        size_t pid = idx3(i, sy, k, p2, nzp);
                        psi_hzy[pid] = pml_y.bh[j] * psi_hzy[pid] + pml_y.ch[j] * dEx_dy;
                        curl_z -= psi_hzy[pid];
                    }
                    Hz[idx3(i, j, k, ny, nzp)] -= dt_over_mu0 * curl_z;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Step B: Sample Port Current I^{n+1/2} via Ampere loop around port
        // ---------------------------------------------------------------------
        double I_loop = 0.0;
        if (port->dir == 2) {
            // Average over k in [k0, k1-1] weighted by dz[k] / port_L
            for (int k = port->k0; k < port->k1; ++k) {
                double loop_k = 0.0;
                // Bottom edge (y = j0 - 0.5): +Hx * dx
                for (int i = port->i0; i <= port->i1; ++i)
                    loop_k += Hx[idx3(i, port->j0 - 1, k, ny, nz)] * dxh[i];
                // Right edge (x = i1 + 0.5): +Hy * dy
                for (int j = port->j0; j <= port->j1; ++j)
                    loop_k += Hy[idx3(port->i1, j, k, nyp, nz)] * dyh[j];
                // Top edge (y = j1 + 0.5): -Hx * dx
                for (int i = port->i0; i <= port->i1; ++i)
                    loop_k -= Hx[idx3(i, port->j1, k, ny, nz)] * dxh[i];
                // Left edge (x = i0 - 0.5): -Hy * dy
                for (int j = port->j0; j <= port->j1; ++j)
                    loop_k -= Hy[idx3(port->i0 - 1, j, k, nyp, nz)] * dyh[j];
                I_loop += loop_k * (dz[k] / port_L);
            }
        } else if (port->dir == 0) {
            // x-directed port: loop in y-z plane around [j0..j1] x [k0..k1]
            for (int i = port->i0; i < port->i1; ++i) {
                double loop_i = 0.0;
                for (int j = port->j0; j <= port->j1; ++j)
                    loop_i += Hy[idx3(i, j, port->k0 - 1, nyp, nz)] * dyh[j];
                for (int k = port->k0; k <= port->k1; ++k)
                    loop_i += Hz[idx3(i, port->j1, k, ny, nzp)] * dzh[k];
                for (int j = port->j0; j <= port->j1; ++j)
                    loop_i -= Hy[idx3(i, j, port->k1, nyp, nz)] * dyh[j];
                for (int k = port->k0; k <= port->k1; ++k)
                    loop_i -= Hz[idx3(i, port->j0 - 1, k, ny, nzp)] * dzh[k];
                I_loop += loop_i * (dx[i] / port_L);
            }
        } else if (port->dir == 1) {
            // y-directed port: loop in z-x plane around [k0..k1] x [i0..i1]
            for (int j = port->j0; j < port->j1; ++j) {
                double loop_j = 0.0;
                for (int k = port->k0; k <= port->k1; ++k)
                    loop_j += Hz[idx3(port->i0 - 1, j, k, ny, nzp)] * dzh[k];
                for (int i = port->i0; i <= port->i1; ++i)
                    loop_j += Hx[idx3(i, j, port->k1, ny, nz)] * dxh[i];
                for (int k = port->k0; k <= port->k1; ++k)
                    loop_j -= Hz[idx3(port->i1, j, k, ny, nzp)] * dzh[k];
                for (int i = port->i0; i <= port->i1; ++i)
                    loop_j -= Hx[idx3(i, j, port->k0 - 1, ny, nz)] * dxh[i];
                I_loop += loop_j * (dy[j] / port_L);
            }
        }
        i_port_out[n] = I_loop;

        // ---------------------------------------------------------------------
        // Step C: Update E^{n+1} from H^{n+1/2}
        // ---------------------------------------------------------------------
        // Ex(i, j, k): i in [0..nx-1], j in [1..ny-1], k in [1..nz-1]
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            for (int j = 1; j < ny; ++j) {
                const bool py = (j < n_pml || j > ny - n_pml);
                const int sy = py ? psi_y_slot(j) : 0;
                const double inv_dyh = 1.0 / dyh[j];
                const double inv_key = 1.0 / pml_y.ke[j];
                for (int k = 1; k < nz; ++k) {
                    size_t id = idx3(i, j, k, nyp, nzp);
                    if (Cbx[id] == 0.0) continue;
                    double dHz_dy = (Hz[idx3(i, j, k, ny, nzp)] - Hz[idx3(i, j - 1, k, ny, nzp)]) * inv_dyh;
                    double dHy_dz = (Hy[idx3(i, j, k, nyp, nz)] - Hy[idx3(i, j, k - 1, nyp, nz)]) / dzh[k];
                    double curl_x = dHz_dy * inv_key - dHy_dz / pml_z.ke[k];
                    if (py) {
                        size_t pid = idx3(i, sy, k, py_sz, nzp);
                        psi_exy[pid] = pml_y.be[j] * psi_exy[pid] + pml_y.ce[j] * dHz_dy;
                        curl_x += psi_exy[pid];
                    }
                    if (k < n_pml || k > nz - n_pml) {
                        int sz = psi_z_slot(k);
                        size_t pid = idx3(i, j, sz, nyp, pz_sz);
                        psi_exz[pid] = pml_z.be[k] * psi_exz[pid] + pml_z.ce[k] * dHy_dz;
                        curl_x -= psi_exz[pid];
                    }
                    Ex[id] = Cax[id] * Ex[id] + Cbx[id] * curl_x;
                }
            }
        }

        // Ey(i, j, k): i in [1..nx-1], j in [0..ny-1], k in [1..nz-1]
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < nx; ++i) {
            const bool px = (i < n_pml || i > nx - n_pml);
            const int sx = px ? psi_x_slot(i) : 0;
            const double inv_dxh = 1.0 / dxh[i];
            const double inv_kex = 1.0 / pml_x.ke[i];
            for (int j = 0; j < ny; ++j) {
                for (int k = 1; k < nz; ++k) {
                    size_t id = idx3(i, j, k, ny, nzp);
                    if (Cby[id] == 0.0) continue;
                    double dHx_dz = (Hx[idx3(i, j, k, ny, nz)] - Hx[idx3(i, j, k - 1, ny, nz)]) / dzh[k];
                    double dHz_dx = (Hz[idx3(i, j, k, ny, nzp)] - Hz[idx3(i - 1, j, k, ny, nzp)]) * inv_dxh;
                    double curl_y = dHx_dz / pml_z.ke[k] - dHz_dx * inv_kex;
                    if (k < n_pml || k > nz - n_pml) {
                        int sz = psi_z_slot(k);
                        size_t pid = idx3(i, j, sz, ny, pz_sz);
                        psi_eyz[pid] = pml_z.be[k] * psi_eyz[pid] + pml_z.ce[k] * dHx_dz;
                        curl_y += psi_eyz[pid];
                    }
                    if (px) {
                        size_t pid = idx3(sx, j, k, ny, nzp);
                        psi_eyx[pid] = pml_x.be[i] * psi_eyx[pid] + pml_x.ce[i] * dHz_dx;
                        curl_y -= psi_eyx[pid];
                    }
                    Ey[id] = Cay[id] * Ey[id] + Cby[id] * curl_y;
                }
            }
        }

        // Ez(i, j, k): i in [1..nx-1], j in [1..ny-1], k in [0..nz-1]
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < nx; ++i) {
            const bool px = (i < n_pml || i > nx - n_pml);
            const int sx = px ? psi_x_slot(i) : 0;
            const double inv_dxh = 1.0 / dxh[i];
            const double inv_kex = 1.0 / pml_x.ke[i];
            for (int j = 1; j < ny; ++j) {
                const bool py = (j < n_pml || j > ny - n_pml);
                const int sy = py ? psi_y_slot(j) : 0;
                const double inv_dyh = 1.0 / dyh[j];
                const double inv_key = 1.0 / pml_y.ke[j];
                for (int k = 0; k < nz; ++k) {
                    size_t id = idx3(i, j, k, nyp, nz);
                    if (Cbz[id] == 0.0) continue;
                    double dHy_dx = (Hy[idx3(i, j, k, nyp, nz)] - Hy[idx3(i - 1, j, k, nyp, nz)]) * inv_dxh;
                    double dHx_dy = (Hx[idx3(i, j, k, ny, nz)] - Hx[idx3(i, j - 1, k, ny, nz)]) * inv_dyh;
                    double curl_z = dHy_dx * inv_kex - dHx_dy * inv_key;
                    if (px) {
                        size_t pid = idx3(sx, j, k, nyp, nz);
                        psi_ezx[pid] = pml_x.be[i] * psi_ezx[pid] + pml_x.ce[i] * dHy_dx;
                        curl_z += psi_ezx[pid];
                    }
                    if (py) {
                        size_t pid = idx3(i, sy, k, py_sz, nz);
                        psi_ezy[pid] = pml_y.be[j] * psi_ezy[pid] + pml_y.ce[j] * dHx_dy;
                        curl_z -= psi_ezy[pid];
                    }
                    Ez[id] = Caz[id] * Ez[id] + Cbz[id] * curl_z;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Step D: Inject Lumped Voltage Source V_s^{n+1/2} and Measure V_port^{n+1}
        // ---------------------------------------------------------------------
        double t_half = (n + 0.5) * dt;
        double arg = (t_half - port->t0) / port->tau;
        double vs = std::exp(-arg * arg);
        if (port->f0 > 0.0) {
            vs *= std::cos(2.0 * M_PI * port->f0 * (t_half - port->t0));
        }
        v_src_out[n] = vs;
        const double js_term = vs / (port->rs * port_Atot);

        double v_port = 0.0;
        if (port->dir == 2) {
            for (int i = port->i0; i <= port->i1; ++i) {
                for (int j = port->j0; j <= port->j1; ++j) {
                    double w = (dxh[i] * dyh[j]) / port_Atot;
                    for (int k = port->k0; k < port->k1; ++k) {
                        size_t id = idx3(i, j, k, nyp, nz);
                        Ez[id] -= Cbz[id] * js_term;
                        v_port += -Ez[id] * dz[k] * w;
                    }
                }
            }
        } else if (port->dir == 0) {
            for (int i = port->i0; i < port->i1; ++i) {
                for (int j = port->j0; j <= port->j1; ++j) {
                    for (int k = port->k0; k <= port->k1; ++k) {
                        double w = (dyh[j] * dzh[k]) / port_Atot;
                        size_t id = idx3(i, j, k, nyp, nzp);
                        Ex[id] -= Cbx[id] * js_term;
                        v_port += -Ex[id] * dx[i] * w;
                    }
                }
            }
        } else if (port->dir == 1) {
            for (int i = port->i0; i <= port->i1; ++i) {
                for (int j = port->j0; j < port->j1; ++j) {
                    for (int k = port->k0; k <= port->k1; ++k) {
                        double w = (dxh[i] * dzh[k]) / port_Atot;
                        size_t id = idx3(i, j, k, ny, nzp);
                        Ey[id] -= Cby[id] * js_term;
                        v_port += -Ey[id] * dy[j] * w;
                    }
                }
            }
        }
        v_port_out[n] = v_port;
        double v_mid = (n == 0) ? 0.5 * v_port : 0.5 * (v_port_out[n - 1] + v_port);
        i_src_out[n] = (vs - v_mid) / port->rs;

        // ---------------------------------------------------------------------
        // Step E: Accumulate Huygens Surface DFTs (E^{n+1} at t=(n+1)dt, H^{n+1/2} at t=(n+0.5)dt)
        // ---------------------------------------------------------------------
        if (do_ntff) {
            double t_e = (n + 1) * dt;
            double t_h = (n + 0.5) * dt;
            for (int f = 0; f < n_dft_freqs; ++f) {
                double ce_re = std::cos(omega_dft[f] * t_e) * dt;
                double ce_im = -std::sin(omega_dft[f] * t_e) * dt;
                double ch_re = std::cos(omega_dft[f] * t_h) * dt;
                double ch_im = -std::sin(omega_dft[f] * t_h) * dt;

                // X- and X+ faces (x = x_hi0, x = x_hi1): tangential (Ey, Ez) and (Hy, Hz)
                // Collocated at cell face center (y_{j+1/2}, z_{k+1/2})
                const int nj = hj1 - hj0, nk = hk1 - hk0;
                const size_t x_off = static_cast<size_t>(f) * nj * nk;
                #pragma omp parallel for schedule(static)
                for (int jj = 0; jj < nj; ++jj) {
                    int j = hj0 + jj;
                    for (int kk = 0; kk < nk; ++kk) {
                        int k = hk0 + kk;
                        size_t id = x_off + jj * nk + kk;
                        // X- face at i = hi0
                        double ey_m = 0.5 * (Ey[idx3(hi0, j, k, ny, nzp)] + Ey[idx3(hi0, j, k + 1, ny, nzp)]);
                        double ez_m = 0.5 * (Ez[idx3(hi0, j, k, nyp, nz)] + Ez[idx3(hi0, j + 1, k, nyp, nz)]);
                        double hy_m = 0.25 * (Hy[idx3(hi0 - 1, j, k, nyp, nz)] + Hy[idx3(hi0, j, k, nyp, nz)] +
                                              Hy[idx3(hi0 - 1, j + 1, k, nyp, nz)] + Hy[idx3(hi0, j + 1, k, nyp, nz)]);
                        double hz_m = 0.25 * (Hz[idx3(hi0 - 1, j, k, ny, nzp)] + Hz[idx3(hi0, j, k, ny, nzp)] +
                                              Hz[idx3(hi0 - 1, j, k + 1, ny, nzp)] + Hz[idx3(hi0, j, k + 1, ny, nzp)]);
                        f_xm.e1_re[id] += ey_m * ce_re; f_xm.e1_im[id] += ey_m * ce_im;
                        f_xm.e2_re[id] += ez_m * ce_re; f_xm.e2_im[id] += ez_m * ce_im;
                        f_xm.h1_re[id] += hy_m * ch_re; f_xm.h1_im[id] += hy_m * ch_im;
                        f_xm.h2_re[id] += hz_m * ch_re; f_xm.h2_im[id] += hz_m * ch_im;

                        // X+ face at i = hi1
                        double ey_p = 0.5 * (Ey[idx3(hi1, j, k, ny, nzp)] + Ey[idx3(hi1, j, k + 1, ny, nzp)]);
                        double ez_p = 0.5 * (Ez[idx3(hi1, j, k, nyp, nz)] + Ez[idx3(hi1, j + 1, k, nyp, nz)]);
                        double hy_p = 0.25 * (Hy[idx3(hi1 - 1, j, k, nyp, nz)] + Hy[idx3(hi1, j, k, nyp, nz)] +
                                              Hy[idx3(hi1 - 1, j + 1, k, nyp, nz)] + Hy[idx3(hi1, j + 1, k, nyp, nz)]);
                        double hz_p = 0.25 * (Hz[idx3(hi1 - 1, j, k, ny, nzp)] + Hz[idx3(hi1, j, k, ny, nzp)] +
                                              Hz[idx3(hi1 - 1, j, k + 1, ny, nzp)] + Hz[idx3(hi1, j, k + 1, ny, nzp)]);
                        f_xp.e1_re[id] += ey_p * ce_re; f_xp.e1_im[id] += ey_p * ce_im;
                        f_xp.e2_re[id] += ez_p * ce_re; f_xp.e2_im[id] += ez_p * ce_im;
                        f_xp.h1_re[id] += hy_p * ch_re; f_xp.h1_im[id] += hy_p * ch_im;
                        f_xp.h2_re[id] += hz_p * ch_re; f_xp.h2_im[id] += hz_p * ch_im;
                    }
                }

                // Y- and Y+ faces (y = y_hj0, y = y_hj1): tangential (Ex, Ez) and (Hx, Hz)
                const int ni = hi1 - hi0;
                const size_t y_off = static_cast<size_t>(f) * ni * nk;
                #pragma omp parallel for schedule(static)
                for (int ii = 0; ii < ni; ++ii) {
                    int i = hi0 + ii;
                    for (int kk = 0; kk < nk; ++kk) {
                        int k = hk0 + kk;
                        size_t id = y_off + ii * nk + kk;
                        double ex_m = 0.5 * (Ex[idx3(i, hj0, k, nyp, nzp)] + Ex[idx3(i, hj0, k + 1, nyp, nzp)]);
                        double ez_m = 0.5 * (Ez[idx3(i, hj0, k, nyp, nz)] + Ez[idx3(i + 1, hj0, k, nyp, nz)]);
                        double hx_m = 0.25 * (Hx[idx3(i, hj0 - 1, k, ny, nz)] + Hx[idx3(i, hj0, k, ny, nz)] +
                                              Hx[idx3(i + 1, hj0 - 1, k, ny, nz)] + Hx[idx3(i + 1, hj0, k, ny, nz)]);
                        double hz_m = 0.25 * (Hz[idx3(i, hj0 - 1, k, ny, nzp)] + Hz[idx3(i, hj0, k, ny, nzp)] +
                                              Hz[idx3(i, hj0 - 1, k + 1, ny, nzp)] + Hz[idx3(i, hj0, k + 1, ny, nzp)]);
                        f_ym.e1_re[id] += ex_m * ce_re; f_ym.e1_im[id] += ex_m * ce_im;
                        f_ym.e2_re[id] += ez_m * ce_re; f_ym.e2_im[id] += ez_m * ce_im;
                        f_ym.h1_re[id] += hx_m * ch_re; f_ym.h1_im[id] += hx_m * ch_im;
                        f_ym.h2_re[id] += hz_m * ch_re; f_ym.h2_im[id] += hz_m * ch_im;

                        double ex_p = 0.5 * (Ex[idx3(i, hj1, k, nyp, nzp)] + Ex[idx3(i, hj1, k + 1, nyp, nzp)]);
                        double ez_p = 0.5 * (Ez[idx3(i, hj1, k, nyp, nz)] + Ez[idx3(i + 1, hj1, k, nyp, nz)]);
                        double hx_p = 0.25 * (Hx[idx3(i, hj1 - 1, k, ny, nz)] + Hx[idx3(i, hj1, k, ny, nz)] +
                                              Hx[idx3(i + 1, hj1 - 1, k, ny, nz)] + Hx[idx3(i + 1, hj1, k, ny, nz)]);
                        double hz_p = 0.25 * (Hz[idx3(i, hj1 - 1, k, ny, nzp)] + Hz[idx3(i, hj1, k, ny, nzp)] +
                                              Hz[idx3(i, hj1 - 1, k + 1, ny, nzp)] + Hz[idx3(i, hj1, k + 1, ny, nzp)]);
                        f_yp.e1_re[id] += ex_p * ce_re; f_yp.e1_im[id] += ex_p * ce_im;
                        f_yp.e2_re[id] += ez_p * ce_re; f_yp.e2_im[id] += ez_p * ce_im;
                        f_yp.h1_re[id] += hx_p * ch_re; f_yp.h1_im[id] += hx_p * ch_im;
                        f_yp.h2_re[id] += hz_p * ch_re; f_yp.h2_im[id] += hz_p * ch_im;
                    }
                }

                // Z- and Z+ faces (z = z_hk0, z = z_hk1): tangential (Ex, Ey) and (Hx, Hy)
                const size_t z_off = static_cast<size_t>(f) * ni * nj;
                #pragma omp parallel for schedule(static)
                for (int ii = 0; ii < ni; ++ii) {
                    int i = hi0 + ii;
                    for (int jj = 0; jj < nj; ++jj) {
                        int j = hj0 + jj;
                        size_t id = z_off + ii * nj + jj;
                        double ex_m = 0.5 * (Ex[idx3(i, j, hk0, nyp, nzp)] + Ex[idx3(i, j + 1, hk0, nyp, nzp)]);
                        double ey_m = 0.5 * (Ey[idx3(i, j, hk0, ny, nzp)] + Ey[idx3(i + 1, j, hk0, ny, nzp)]);
                        double hx_m = 0.25 * (Hx[idx3(i, j, hk0 - 1, ny, nz)] + Hx[idx3(i, j, hk0, ny, nz)] +
                                              Hx[idx3(i + 1, j, hk0 - 1, ny, nz)] + Hx[idx3(i + 1, j, hk0, ny, nz)]);
                        double hy_m = 0.25 * (Hy[idx3(i, j, hk0 - 1, nyp, nz)] + Hy[idx3(i, j, hk0, nyp, nz)] +
                                              Hy[idx3(i, j + 1, hk0 - 1, nyp, nz)] + Hy[idx3(i, j + 1, hk0, nyp, nz)]);
                        f_zm.e1_re[id] += ex_m * ce_re; f_zm.e1_im[id] += ex_m * ce_im;
                        f_zm.e2_re[id] += ey_m * ce_re; f_zm.e2_im[id] += ey_m * ce_im;
                        f_zm.h1_re[id] += hx_m * ch_re; f_zm.h1_im[id] += hx_m * ch_im;
                        f_zm.h2_re[id] += hy_m * ch_re; f_zm.h2_im[id] += hy_m * ch_im;

                        double ex_p = 0.5 * (Ex[idx3(i, j, hk1, nyp, nzp)] + Ex[idx3(i, j + 1, hk1, nyp, nzp)]);
                        double ey_p = 0.5 * (Ey[idx3(i, j, hk1, ny, nzp)] + Ey[idx3(i + 1, j, hk1, ny, nzp)]);
                        double hx_p = 0.25 * (Hx[idx3(i, j, hk1 - 1, ny, nz)] + Hx[idx3(i, j, hk1, ny, nz)] +
                                              Hx[idx3(i + 1, j, hk1 - 1, ny, nz)] + Hx[idx3(i + 1, j, hk1, ny, nz)]);
                        double hy_p = 0.25 * (Hy[idx3(i, j, hk1 - 1, nyp, nz)] + Hy[idx3(i, j, hk1, nyp, nz)] +
                                              Hy[idx3(i, j + 1, hk1 - 1, nyp, nz)] + Hy[idx3(i, j + 1, hk1, nyp, nz)]);
                        f_zp.e1_re[id] += ex_p * ce_re; f_zp.e1_im[id] += ex_p * ce_im;
                        f_zp.e2_re[id] += ey_p * ce_re; f_zp.e2_im[id] += ey_p * ce_im;
                        f_zp.h1_re[id] += hx_p * ch_re; f_zp.h1_im[id] += hx_p * ch_im;
                        f_zp.h2_re[id] += hy_p * ch_re; f_zp.h2_im[id] += hy_p * ch_im;
                    }
                }
            }
        }

        // 2D copper-plane field & surface-current slice at dft_freqs[0]
        if (slice_enabled && n_dft_freqs > 0) {
            double t_e = (n + 1) * dt;
            double t_h = (n + 0.5) * dt;
            double ce_re = std::cos(omega_dft[0] * t_e) * dt;
            double ce_im = -std::sin(omega_dft[0] * t_e) * dt;
            double ch_re = std::cos(omega_dft[0] * t_h) * dt;
            double ch_im = -std::sin(omega_dft[0] * t_h) * dt;
            for (int i = 0; i <= nx; ++i) {
                for (int j = 0; j <= ny; ++j) {
                    double ez = Ez[idx3(i, j, k_slice_ez, nyp, nz)];
                    size_t sid = static_cast<size_t>(i) * nyp + j;
                    slice_ez_re[sid] += ez * ce_re;
                    slice_ez_im[sid] += ez * ce_im;
                }
            }
            // Surface current Js = z_hat x (H_above - H_below) => Jx = -(Hy_above - Hy_below), Jy = +(Hx_above - Hx_below)
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < ny; ++j) {
                    double hy_diff = 0.5 * (Hy[idx3(i, j, k_slice_cu, nyp, nz)] + Hy[idx3(i, j + 1, k_slice_cu, nyp, nz)]
                                          - Hy[idx3(i, j, k_slice_cu - 1, nyp, nz)] - Hy[idx3(i, j + 1, k_slice_cu - 1, nyp, nz)]);
                    double hx_diff = 0.5 * (Hx[idx3(i, j, k_slice_cu, ny, nz)] + Hx[idx3(i + 1, j, k_slice_cu, ny, nz)]
                                          - Hx[idx3(i, j, k_slice_cu - 1, ny, nz)] - Hx[idx3(i + 1, j, k_slice_cu - 1, ny, nz)]);
                    double jx = -hy_diff;
                    double jy = hx_diff;
                    size_t sid = static_cast<size_t>(i) * ny + j;
                    slice_jx_re[sid] += jx * ch_re; slice_jx_im[sid] += jx * ch_im;
                    slice_jy_re[sid] += jy * ch_re; slice_jy_im[sid] += jy * ch_im;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Step F: Energy Decay Check (every 64 steps after pulse peak)
        // ---------------------------------------------------------------------
        steps_run = n + 1;
        if ((n & 63) == 63) {
            double en = 0.0;
            #pragma omp parallel for reduction(+:en) schedule(static)
            for (int i = n_pml; i < nx - n_pml; ++i) {
                for (int j = n_pml; j < ny - n_pml; ++j) {
                    for (int k = n_pml; k < nz - n_pml; ++k) {
                        double ex = Ex[idx3(i, j, k, nyp, nzp)];
                        double ey = Ey[idx3(i, j, k, ny, nzp)];
                        double ez = Ez[idx3(i, j, k, nyp, nz)];
                        en += ex * ex + ey * ey + ez * ez;
                    }
                }
            }
            energy_out[n] = en;
            if (en > peak_energy) peak_energy = en;
            if (t_half > port->t0 + 4.0 * port->tau && peak_energy > 0.0 && en < peak_energy * stop_ratio) {
                break;
            }
        } else {
            energy_out[n] = (n > 0) ? energy_out[n - 1] : 0.0;
        }
    }
    *steps_run_out = steps_run;

    // =========================================================================
    // Post-processing: Exact Near-to-Far-Field (NTFF) Integration
    // =========================================================================
    if (do_ntff) {
        const int ni = hi1 - hi0, nj = hj1 - hj0, nk = hk1 - hk0;
        // Origin for far-field phase (center of Huygens box)
        const double x0 = 0.5 * (x_node[hi0] + x_node[hi1]);
        const double y0 = 0.5 * (y_node[hj0] + y_node[hj1]);
        const double z0 = 0.5 * (z_node[hk0] + z_node[hk1]);

        for (int f = 0; f < n_dft_freqs; ++f) {
            const double k0 = 2.0 * M_PI * dft_freqs[f] / C0;

            // 1. Compute exact Poynting flux radiated power P_rad through all 6 faces
            //    P_rad = 0.5 * Re( int (E x H*) . n_hat dS )
            double p_rad = 0.0;
            const size_t x_off = static_cast<size_t>(f) * nj * nk;
            const size_t y_off = static_cast<size_t>(f) * ni * nk;
            const size_t z_off = static_cast<size_t>(f) * ni * nj;

            // X faces: (E x H*)_x = Ey Hz* - Ez Hy*
            for (int jj = 0; jj < nj; ++jj) {
                for (int kk = 0; kk < nk; ++kk) {
                    double dS = dy[hj0 + jj] * dz[hk0 + kk];
                    size_t id = x_off + jj * nk + kk;
                    // X+ (n = +x)
                    double sx_p = (f_xp.e1_re[id]*f_xp.h2_re[id] + f_xp.e1_im[id]*f_xp.h2_im[id])
                                - (f_xp.e2_re[id]*f_xp.h1_re[id] + f_xp.e2_im[id]*f_xp.h1_im[id]);
                    // X- (n = -x)
                    double sx_m = (f_xm.e1_re[id]*f_xm.h2_re[id] + f_xm.e1_im[id]*f_xm.h2_im[id])
                                - (f_xm.e2_re[id]*f_xm.h1_re[id] + f_xm.e2_im[id]*f_xm.h1_im[id]);
                    p_rad += 0.5 * (sx_p - sx_m) * dS;
                }
            }
            // Y faces: (E x H*)_y = Ez Hx* - Ex Hz*
            for (int ii = 0; ii < ni; ++ii) {
                for (int kk = 0; kk < nk; ++kk) {
                    double dS = dx[hi0 + ii] * dz[hk0 + kk];
                    size_t id = y_off + ii * nk + kk;
                    double sy_p = (f_yp.e2_re[id]*f_yp.h1_re[id] + f_yp.e2_im[id]*f_yp.h1_im[id])
                                - (f_yp.e1_re[id]*f_yp.h2_re[id] + f_yp.e1_im[id]*f_yp.h2_im[id]);
                    double sy_m = (f_ym.e2_re[id]*f_ym.h1_re[id] + f_ym.e2_im[id]*f_ym.h1_im[id])
                                - (f_ym.e1_re[id]*f_ym.h2_re[id] + f_ym.e1_im[id]*f_ym.h2_im[id]);
                    p_rad += 0.5 * (sy_p - sy_m) * dS;
                }
            }
            // Z faces: (E x H*)_z = Ex Hy* - Ey Hx*
            for (int ii = 0; ii < ni; ++ii) {
                for (int jj = 0; jj < nj; ++jj) {
                    double dS = dx[hi0 + ii] * dy[hj0 + jj];
                    size_t id = z_off + ii * nj + jj;
                    double sz_p = (f_zp.e1_re[id]*f_zp.h2_re[id] + f_zp.e1_im[id]*f_zp.h2_im[id])
                                - (f_zp.e2_re[id]*f_zp.h1_re[id] + f_zp.e2_im[id]*f_zp.h1_im[id]);
                    double sz_m = (f_zm.e1_re[id]*f_zm.h2_re[id] + f_zm.e1_im[id]*f_zm.h2_im[id])
                                - (f_zm.e2_re[id]*f_zm.h1_re[id] + f_zm.e2_im[id]*f_zm.h1_im[id]);
                    p_rad += 0.5 * (sz_p - sz_m) * dS;
                }
            }
            pr_near_out[f] = p_rad;

            // 2. Far-field integration over all requested (theta, phi) directions
            //    Js = n x H, Ms = -n x E
            //    N = int Js exp(+j k0 r_hat . r') dS', L = int Ms exp(+j k0 r_hat . r') dS'
            #pragma omp parallel for schedule(static)
            for (int d = 0; d < n_ff_dirs; ++d) {
                double th = ff_theta[d], ph = ff_phi[d];
                double st = std::sin(th), ct = std::cos(th);
                double sp = std::sin(ph), cp = std::cos(ph);
                double rx = st * cp, ry = st * sp, rz = ct;

                double Nx_r = 0, Nx_i = 0, Ny_r = 0, Ny_i = 0, Nz_r = 0, Nz_i = 0;
                double Lx_r = 0, Lx_i = 0, Ly_r = 0, Ly_i = 0, Lz_r = 0, Lz_i = 0;

                auto accum = [&](double px, double py, double pz, double dS,
                                 double jx_r, double jx_i, double jy_r, double jy_i, double jz_r, double jz_i,
                                 double mx_r, double mx_i, double my_r, double my_i, double mz_r, double mz_i) {
                    double phase = k0 * (rx * px + ry * py + rz * pz);
                    double c = std::cos(phase) * dS;
                    double s = std::sin(phase) * dS;
                    Nx_r += jx_r * c - jx_i * s; Nx_i += jx_r * s + jx_i * c;
                    Ny_r += jy_r * c - jy_i * s; Ny_i += jy_r * s + jy_i * c;
                    Nz_r += jz_r * c - jz_i * s; Nz_i += jz_r * s + jz_i * c;
                    Lx_r += mx_r * c - mx_i * s; Lx_i += mx_r * s + mx_i * c;
                    Ly_r += my_r * c - my_i * s; Ly_i += my_r * s + my_i * c;
                    Lz_r += mz_r * c - mz_i * s; Lz_i += mz_r * s + mz_i * c;
                };

                // X+ (n=+x): n x H = (0, -Hz, +Hy), -n x E = (0, +Ez, -Ey)
                // X- (n=-x): opposite sign
                double px_m = x_node[hi0] - x0, px_p = x_node[hi1] - x0;
                for (int jj = 0; jj < nj; ++jj) {
                    double py = 0.5 * (y_node[hj0 + jj] + y_node[hj0 + jj + 1]) - y0;
                    for (int kk = 0; kk < nk; ++kk) {
                        double pz = 0.5 * (z_node[hk0 + kk] + z_node[hk0 + kk + 1]) - z0;
                        double dS = dy[hj0 + jj] * dz[hk0 + kk];
                        size_t id = x_off + jj * nk + kk;
                        accum(px_p, py, pz, dS,
                              0, 0, -f_xp.h2_re[id], -f_xp.h2_im[id],  f_xp.h1_re[id],  f_xp.h1_im[id],
                              0, 0,  f_xp.e2_re[id],  f_xp.e2_im[id], -f_xp.e1_re[id], -f_xp.e1_im[id]);
                        accum(px_m, py, pz, dS,
                              0, 0,  f_xm.h2_re[id],  f_xm.h2_im[id], -f_xm.h1_re[id], -f_xm.h1_im[id],
                              0, 0, -f_xm.e2_re[id], -f_xm.e2_im[id],  f_xm.e1_re[id],  f_xm.e1_im[id]);
                    }
                }

                // Y+ (n=+y): n x H = (+Hz, 0, -Hx), -n x E = (-Ez, 0, +Ex)
                double py_m = y_node[hj0] - y0, py_p = y_node[hj1] - y0;
                for (int ii = 0; ii < ni; ++ii) {
                    double px = 0.5 * (x_node[hi0 + ii] + x_node[hi0 + ii + 1]) - x0;
                    for (int kk = 0; kk < nk; ++kk) {
                        double pz = 0.5 * (z_node[hk0 + kk] + z_node[hk0 + kk + 1]) - z0;
                        double dS = dx[hi0 + ii] * dz[hk0 + kk];
                        size_t id = y_off + ii * nk + kk;
                        accum(px, py_p, pz, dS,
                               f_yp.h2_re[id],  f_yp.h2_im[id], 0, 0, -f_yp.h1_re[id], -f_yp.h1_im[id],
                              -f_yp.e2_re[id], -f_yp.e2_im[id], 0, 0,  f_yp.e1_re[id],  f_yp.e1_im[id]);
                        accum(px, py_m, pz, dS,
                              -f_ym.h2_re[id], -f_ym.h2_im[id], 0, 0,  f_ym.h1_re[id],  f_ym.h1_im[id],
                               f_ym.e2_re[id],  f_ym.e2_im[id], 0, 0, -f_ym.e1_re[id], -f_ym.e1_im[id]);
                    }
                }

                // Z+ (n=+z): n x H = (-Hy, +Hx, 0), -n x E = (+Ey, -Ex, 0)
                double pz_m = z_node[hk0] - z0, pz_p = z_node[hk1] - z0;
                for (int ii = 0; ii < ni; ++ii) {
                    double px = 0.5 * (x_node[hi0 + ii] + x_node[hi0 + ii + 1]) - x0;
                    for (int jj = 0; jj < nj; ++jj) {
                        double py = 0.5 * (y_node[hj0 + jj] + y_node[hj0 + jj + 1]) - y0;
                        double dS = dx[hi0 + ii] * dy[hj0 + jj];
                        size_t id = z_off + ii * nj + jj;
                        accum(px, py, pz_p, dS,
                              -f_zp.h2_re[id], -f_zp.h2_im[id],  f_zp.h1_re[id],  f_zp.h1_im[id], 0, 0,
                               f_zp.e2_re[id],  f_zp.e2_im[id], -f_zp.e1_re[id], -f_zp.e1_im[id], 0, 0);
                        accum(px, py, pz_m, dS,
                               f_zm.h2_re[id],  f_zm.h2_im[id], -f_zm.h1_re[id], -f_zm.h1_im[id], 0, 0,
                              -f_zm.e2_re[id], -f_zm.e2_im[id],  f_zm.e1_re[id],  f_zm.e1_im[id], 0, 0);
                    }
                }

                // Project onto spherical basis:
                // theta_hat = (ct*cp, ct*sp, -st), phi_hat = (-sp, cp, 0)
                double Nth_r = Nx_r * ct * cp + Ny_r * ct * sp - Nz_r * st;
                double Nth_i = Nx_i * ct * cp + Ny_i * ct * sp - Nz_i * st;
                double Nph_r = -Nx_r * sp + Ny_r * cp;
                double Nph_i = -Nx_i * sp + Ny_i * cp;

                double Lth_r = Lx_r * ct * cp + Ly_r * ct * sp - Lz_r * st;
                double Lth_i = Lx_i * ct * cp + Ly_i * ct * sp - Lz_i * st;
                double Lph_r = -Lx_r * sp + Ly_r * cp;
                double Lph_i = -Lx_i * sp + Ly_i * cp;

                // Far-field amplitude:
                // E_theta_amp = -(L_phi + eta0 * N_theta) * k0 / (4*pi)  (up to j e^{-jkR}/R)
                // E_phi_amp   = +(L_theta - eta0 * N_phi) * k0 / (4*pi)
                // So U(theta,phi) = (|E_theta_amp|^2 + |E_phi_amp|^2) / (2 * eta0)
                double scale = k0 / (4.0 * M_PI);
                size_t od = static_cast<size_t>(f) * n_ff_dirs + d;
                ff_eth_re_out[od] = -(Lph_r + ETA0 * Nth_r) * scale;
                ff_eth_im_out[od] = -(Lph_i + ETA0 * Nth_i) * scale;
                ff_eph_re_out[od] =  (Lth_r - ETA0 * Nph_r) * scale;
                ff_eph_im_out[od] =  (Lth_i - ETA0 * Nph_i) * scale;
            }
        }
    }

    return 0;
}

} // extern "C"
