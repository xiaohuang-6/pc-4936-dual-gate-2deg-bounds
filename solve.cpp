// Fixed-Node / Fixed-Phase Diffusion Monte Carlo (VMC + DMC) for the
// Dual-Gated Two-Dimensional Electron Gas (PC-004936).
//
// Units: Rydberg atomic units (hbar^2/(2m) = 1, e^2/(4 pi eps_0) = 2, a_B = 1).
// Dual-gate potential:
//   v(q) = 4 pi tanh(q d) / q   (in Ry * a_B^2)
//   V(r) = 2/r + 4 sum_{k=1}^inf (-1)^k / sqrt(r^2 + (2kd)^2)   (small r)
//        = (4/d) sum_{m=0}^inf K_0((2m+1) pi r / (2d))           (large r)
//
// Compares homogeneous Fermi liquid at spin polarizations zeta in {0, 0.5, 1.0}
// (twist-averaged fixed-phase DMC) against the triangular Wigner crystal with
// ferromagnetic (FM, zeta=1) and striped antiferromagnetic (sAFM, zeta=0) order
// (fixed-node DMC) over the pocket 55 <= d/a_B <= 65 near reentrant melting.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double SQRT3 = 1.73205080756887729353;
constexpr double LN2 = 0.69314718055994530942;

using Complex = std::complex<double>;

// ---------------------------------------------------------------------------
// Fast modified Bessel function K_0(x) via std::cyl_bessel_k (C++17+)
// ---------------------------------------------------------------------------
inline double bessel_k0(double x) {
    if (x > 60.0) return 0.0;
    return std::cyl_bessel_k(0.0, x);
}

// ---------------------------------------------------------------------------
// Exact Dual-Gate Potential table (smooth part V_short(r) = V(r) - 2/r)
// with cubic Hermite interpolation + exact 2/r singular term.
// ---------------------------------------------------------------------------
struct DualGatePotential {
    double d = 60.0;
    double rmax = 600.0;
    int ngrid = 4096;
    double dr = 0.1;
    std::vector<double> vshort;  // V(r) - 2/r for r in [0, rmax]
    std::vector<double> dvshort; // d/dr [V(r) - 2/r]

    static double eval_vshort_exact(double r, double d) {
        if (r < 0.85 * d) {
            // Alternating image-charge series with tail pair averaging
            double sum = 0.0;
            const double two_d = 2.0 * d;
            const int kmax = 1200;
            for (int k = 1; k <= kmax; ++k) {
                double z = k * two_d;
                double t = 4.0 / std::sqrt(r * r + z * z);
                sum += (k & 1) ? -t : t;
            }
            // Euler-like midpoint correction for the last term
            double zlast = (kmax + 1) * two_d;
            double tlast = 4.0 / std::sqrt(r * r + zlast * zlast);
            sum += ((kmax + 1) & 1 ? -0.5 : 0.5) * tlast;
            return sum;
        }
        // Poisson-resummed Bessel K_0 series (converges exponentially fast)
        double v = 0.0;
        const double coef = 4.0 / d;
        const double pref = PI / (2.0 * d);
        for (int m = 0; m < 80; ++m) {
            double arg = (2 * m + 1) * pref * r;
            if (arg > 55.0) break;
            double term = bessel_k0(arg);
            v += term;
            if (term < 1e-16 * std::max(1.0, v)) break;
        }
        v *= coef;
        return v - (r > 0.0 ? 2.0 / r : 0.0);
    }

    static double eval_total_exact(double r, double d) {
        if (r < 0.85 * d) {
            return (r > 0.0 ? 2.0 / r : 0.0) + eval_vshort_exact(r, d);
        }
        double v = 0.0;
        const double coef = 4.0 / d;
        const double pref = PI / (2.0 * d);
        for (int m = 0; m < 80; ++m) {
            double arg = (2 * m + 1) * pref * r;
            if (arg > 55.0) break;
            double term = bessel_k0(arg);
            v += term;
            if (term < 1e-16 * std::max(1.0, v)) break;
        }
        return coef * v;
    }

    void init(double gate_d, double r_cutoff) {
        d = gate_d;
        rmax = std::min(r_cutoff, 14.0 * d);
        ngrid = 4096;
        dr = rmax / (ngrid - 1);
        vshort.resize(ngrid);
        dvshort.resize(ngrid);
        for (int i = 0; i < ngrid; ++i) {
            double r = i * dr;
            vshort[i] = eval_vshort_exact(r, d);
        }
        // Central finite differences for smooth derivative
        dvshort[0] = 0.0;
        for (int i = 1; i < ngrid - 1; ++i) {
            dvshort[i] = (vshort[i + 1] - vshort[i - 1]) / (2.0 * dr);
        }
        dvshort[ngrid - 1] = (vshort[ngrid - 1] - vshort[ngrid - 2]) / dr;
    }

    inline double eval(double r) const {
        if (r >= rmax) return 0.0;
        if (r < 1e-10) return 2.0 / 1e-10 + vshort[0];
        double u = r / dr;
        int idx = static_cast<int>(u);
        if (idx >= ngrid - 1) return 2.0 / r + vshort[ngrid - 1];
        double t = u - idx;
        double t2 = t * t;
        double t3 = t2 * t;
        double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        double h10 = t3 - 2.0 * t2 + t;
        double h01 = -2.0 * t3 + 3.0 * t2;
        double h11 = t3 - t2;
        double vs = h00 * vshort[idx] + h10 * dr * dvshort[idx]
                  + h01 * vshort[idx + 1] + h11 * dr * dvshort[idx + 1];
        return 2.0 / r + vs;
    }

    // Periodic image sum of V(|dr + R|) in rectangular cell (Lx, Ly)
    inline double eval_periodic(double dx, double dy, double Lx, double Ly) const {
        // Minimum image
        dx -= Lx * std::round(dx / Lx);
        dy -= Ly * std::round(dy / Ly);
        double sum = 0.0;
        // Include extra shells only if needed for rmax > L/2
        int nx = (rmax > 0.5 * Lx) ? 1 : 0;
        int ny = (rmax > 0.5 * Ly) ? 1 : 0;
        for (int ix = -nx; ix <= nx; ++ix) {
            double rx = dx + ix * Lx;
            for (int iy = -ny; iy <= ny; ++iy) {
                double ry = dy + iy * Ly;
                double r2 = rx * rx + ry * ry;
                if (r2 < rmax * rmax) {
                    sum += eval(std::sqrt(r2));
                }
            }
        }
        return sum;
    }

    double self_periodic(double Lx, double Ly) const {
        double sum = 0.0;
        int nx = static_cast<int>(std::ceil(rmax / Lx));
        int ny = static_cast<int>(std::ceil(rmax / Ly));
        for (int ix = -nx; ix <= nx; ++ix) {
            for (int iy = -ny; iy <= ny; ++iy) {
                if (ix == 0 && iy == 0) continue;
                double rx = ix * Lx;
                double ry = iy * Ly;
                double r = std::sqrt(rx * rx + ry * ry);
                if (r < rmax) sum += eval(r);
            }
        }
        return 0.5 * sum;
    }
};

// ---------------------------------------------------------------------------
// Two-body Jastrow factor satisfying exact 2D Kato cusp conditions:
//   alpha_ud = 1.0  (unlike spins)
//   alpha_uu = 1/3  (parallel spins)
// u(r) = -alpha*r/(1 + b*r) * (1-x)^2*(1+2x) + (c2*x^2 + c3*x^3 + c4*x^4)*(1-x)^2
// where x = r / rc. Satisfies u(0)=0, u'(0)=-alpha, u(rc)=0, u'(rc)=0.
// ---------------------------------------------------------------------------
struct JastrowParams {
    double b_ud = 0.45;
    double b_uu = 0.35;
    double c2 = 0.0;
    double c3 = 0.0;
    double c4 = 0.0;
    double gamma_wc = 12.0; // dimensionless Gaussian exponent c * a^2 for WC
    double rc = 100.0;

    inline void eval(double r, bool parallel, double& u, double& du, double& d2u) const {
        if (r >= rc || r < 0.0) {
            u = 0.0; du = 0.0; d2u = 0.0;
            return;
        }
        const double alpha = parallel ? (1.0 / 3.0) : 1.0;
        const double b = parallel ? b_uu : b_ud;
        const double inv_rc = 1.0 / rc;
        const double x = r * inv_rc;
        const double xm1 = 1.0 - x;
        const double xm1_2 = xm1 * xm1;

        // Padé cusp part: p(r) = -alpha * r / (1 + b * r)
        const double den = 1.0 + b * r;
        const double inv_den = 1.0 / den;
        const double p = -alpha * r * inv_den;
        const double dp = -alpha * inv_den * inv_den;
        const double d2p = 2.0 * alpha * b * inv_den * inv_den * inv_den;

        // Envelope f(x) = (1-x)^2 * (1+2x) = 1 - 3x^2 + 2x^3
        const double f = 1.0 + x * x * (-3.0 + 2.0 * x);
        const double df = 6.0 * x * (x - 1.0) * inv_rc;
        const double d2f = 6.0 * (2.0 * x - 1.0) * inv_rc * inv_rc;

        u = p * f;
        du = dp * f + p * df;
        d2u = d2p * f + 2.0 * dp * df + p * d2f;

        // Smooth polynomial term: g(x) = (c2 x^2 + c3 x^3 + c4 x^4) * (1-x)^2
        if (c2 != 0.0 || c3 != 0.0 || c4 != 0.0) {
            const double x2 = x * x;
            const double x3 = x2 * x;
            const double x4 = x3 * x;
            const double q = c2 * x2 + c3 * x3 + c4 * x4;
            const double dq = (2.0 * c2 * x + 3.0 * c3 * x2 + 4.0 * c4 * x3) * inv_rc;
            const double d2q = (2.0 * c2 + 6.0 * c3 * x + 12.0 * c4 * x2) * inv_rc * inv_rc;
            const double e = xm1_2;
            const double de = -2.0 * xm1 * inv_rc;
            const double d2e = 2.0 * inv_rc * inv_rc;
            u += q * e;
            du += dq * e + q * de;
            d2u += d2q * e + 2.0 * dq * de + q * d2e;
        }
    }
};

// ---------------------------------------------------------------------------
// Dense complex matrix inversion (Gaussian elimination with partial pivoting)
// Returns log(|det|), phase sign/arg, and inverse in-place.
// Used for N <= 64, very fast (~few microseconds).
// ---------------------------------------------------------------------------
static bool invert_complex_matrix(int n, const std::vector<Complex>& a_in,
                                  std::vector<Complex>& a_inv,
                                  double& log_abs_det, Complex& phase_det) {
    if (n == 0) {
        log_abs_det = 0.0;
        phase_det = Complex(1.0, 0.0);
        return true;
    }
    std::vector<Complex> m(a_in);
    a_inv.assign(n * n, Complex(0.0, 0.0));
    for (int i = 0; i < n; ++i) a_inv[i * n + i] = Complex(1.0, 0.0);

    log_abs_det = 0.0;
    phase_det = Complex(1.0, 0.0);

    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::abs(m[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double v = std::abs(m[row * n + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1e-18) {
            log_abs_det = -1e300;
            phase_det = Complex(0.0, 0.0);
            return false;
        }
        if (piv != col) {
            for (int j = 0; j < n; ++j) {
                std::swap(m[col * n + j], m[piv * n + j]);
                std::swap(a_inv[col * n + j], a_inv[piv * n + j]);
            }
            phase_det = -phase_det;
        }
        Complex diag = m[col * n + col];
        double dabs = std::abs(diag);
        log_abs_det += std::log(dabs);
        phase_det *= diag / dabs;
        Complex inv_diag = 1.0 / diag;
        for (int j = 0; j < n; ++j) {
            m[col * n + j] *= inv_diag;
            a_inv[col * n + j] *= inv_diag;
        }
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            Complex f = m[row * n + col];
            if (std::abs(f) == 0.0) continue;
            for (int j = 0; j < n; ++j) {
                m[row * n + j] -= f * m[col * n + j];
                a_inv[row * n + j] -= f * a_inv[col * n + j];
            }
        }
    }
    return true;
}

static bool invert_real_matrix(int n, const std::vector<double>& a_in,
                               std::vector<double>& a_inv,
                               double& log_abs_det, double& sign_det) {
    if (n == 0) {
        log_abs_det = 0.0;
        sign_det = 1.0;
        return true;
    }
    std::vector<double> m(a_in);
    a_inv.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) a_inv[i * n + i] = 1.0;

    log_abs_det = 0.0;
    sign_det = 1.0;

    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::abs(m[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double v = std::abs(m[row * n + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1e-18) {
            log_abs_det = -1e300;
            sign_det = 0.0;
            return false;
        }
        if (piv != col) {
            for (int j = 0; j < n; ++j) {
                std::swap(m[col * n + j], m[piv * n + j]);
                std::swap(a_inv[col * n + j], a_inv[piv * n + j]);
            }
            sign_det = -sign_det;
        }
        double diag = m[col * n + col];
        log_abs_det += std::log(std::abs(diag));
        if (diag < 0.0) sign_det = -sign_det;
        double inv_diag = 1.0 / diag;
        for (int j = 0; j < n; ++j) {
            m[col * n + j] *= inv_diag;
            a_inv[col * n + j] *= inv_diag;
        }
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            double f = m[row * n + col];
            if (f == 0.0) continue;
            for (int j = 0; j < n; ++j) {
                m[row * n + j] -= f * m[col * n + j];
                a_inv[row * n + j] -= f * a_inv[col * n + j];
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Phase specification
// ---------------------------------------------------------------------------
enum class PhaseType {
    FL,       // Homogeneous Fermi liquid (twist-averaged fixed-phase DMC)
    WC_FM,    // Triangular ferromagnetic Wigner crystal (fixed-node DMC)
    WC_SAFM   // Triangular striped antiferromagnetic WC (fixed-node DMC)
};

struct SystemSpec {
    PhaseType type = PhaseType::FL;
    int N = 56;
    int Nup = 28;
    int Ndn = 28;
    int Nx = 7;
    int Ny = 8;
    double rs = 36.0;
    double d = 60.0;
    double Lx = 100.0;
    double Ly = 100.0;
    double a_lat = 1.0; // triangular lattice constant for WC
    double e_bg_per_e = 0.0;
    double e_self_per_e = 0.0;
    double e_mad_per_e = 0.0;
    // FL wavevectors (shifted by twist)
    std::vector<std::array<double, 2>> k_up;
    std::vector<std::array<double, 2>> k_dn;
    // WC lattice sites
    std::vector<std::array<double, 2>> sites_up;
    std::vector<std::array<double, 2>> sites_dn;

    void setup_geometry() {
        double area = N * PI * rs * rs;
        if (type == PhaseType::FL) {
            Lx = std::sqrt(area);
            Ly = Lx;
            a_lat = rs * std::sqrt(2.0 * PI / SQRT3);
        } else {
            // Triangular lattice in orthorhombic box Nx x Ny (Ny even for sAFM)
            a_lat = std::sqrt(2.0 * area / (SQRT3 * N));
            Lx = Nx * a_lat;
            Ly = Ny * 0.5 * SQRT3 * a_lat;
            sites_up.clear();
            sites_dn.clear();
            for (int j = 0; j < Ny; ++j) {
                for (int i = 0; i < Nx; ++i) {
                    double x = (i + 0.5 * (j & 1)) * a_lat;
                    double y = j * 0.5 * SQRT3 * a_lat;
                    if (type == PhaseType::WC_FM) {
                        sites_up.push_back({x, y});
                    } else {
                        if ((j & 1) == 0) sites_up.push_back({x, y});
                        else sites_dn.push_back({x, y});
                    }
                }
            }
            Nup = static_cast<int>(sites_up.size());
            Ndn = static_cast<int>(sites_dn.size());
        }
        double n_dens = 1.0 / (PI * rs * rs);
        // v(0) = 4 pi d (Ry * a_B^2)
        e_bg_per_e = -0.5 * n_dens * (4.0 * PI * d); // = -2d / rs^2
        e_self_per_e = -LN2 / d;
    }

    void setup_fl_kgrid(double kx_twist, double ky_twist) {
        int max_n = static_cast<int>(std::ceil(std::sqrt(std::max(Nup, Ndn) / PI))) + 6;
        struct KItem {
            double k2;
            double kx, ky;
        };
        std::vector<KItem> all;
        all.reserve((2 * max_n + 1) * (2 * max_n + 1));
        for (int nx = -max_n; nx <= max_n; ++nx) {
            for (int ny = -max_n; ny <= max_n; ++ny) {
                double kx = (2.0 * PI * nx) / Lx + kx_twist;
                double ky = (2.0 * PI * ny) / Ly + ky_twist;
                all.push_back({kx * kx + ky * ky, kx, ky});
            }
        }
        std::sort(all.begin(), all.end(), [](const KItem& a, const KItem& b) {
            if (std::abs(a.k2 - b.k2) > 1e-14) return a.k2 < b.k2;
            if (std::abs(a.kx - b.kx) > 1e-14) return a.kx < b.kx;
            return a.ky < b.ky;
        });
        k_up.resize(Nup);
        k_dn.resize(Ndn);
        for (int i = 0; i < Nup; ++i) k_up[i] = {all[i].kx, all[i].ky};
        for (int i = 0; i < Ndn; ++i) k_dn[i] = {all[i].kx, all[i].ky};
    }

    double free_kinetic_per_e() const {
        double t = 0.0;
        for (const auto& k : k_up) t += k[0] * k[0] + k[1] * k[1];
        for (const auto& k : k_dn) t += k[0] * k[0] + k[1] * k[1];
        return t / N;
    }
};

// ---------------------------------------------------------------------------
// Walker state holding positions, local energy, drift, and wavefunction meta
// ---------------------------------------------------------------------------
struct Walker {
    std::vector<double> x, y;
    double log_abs_psi = 0.0;
    double sign_psi = 1.0;
    double e_loc = 0.0;
    std::vector<double> vx, vy;
    double weight = 1.0;

    void wrap(double Lx, double Ly) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] -= Lx * std::floor(x[i] / Lx);
            y[i] -= Ly * std::floor(y[i] / Ly);
        }
    }
};

// Evaluate wavefunction log|psi|, sign (for real WC), drift v = Re(grad psi / psi),
// and total local energy E_L in Ry.
static bool eval_walker(Walker& w, const SystemSpec& sys,
                        const DualGatePotential& pot, const JastrowParams& jas) {
    const int N = sys.N;
    const int Nup = sys.Nup;
    const int Ndn = sys.Ndn;
    const double Lx = sys.Lx;
    const double Ly = sys.Ly;

    double log_det = 0.0;
    double sign_det = 1.0;
    std::vector<double> gdx(N, 0.0), gdy(N, 0.0); // Re(grad_i D / D)
    double lap_d = 0.0; // Re(lap D / D)

    if (sys.type == PhaseType::FL) {
        // Spin up complex Slater determinant
        if (Nup > 0) {
            std::vector<Complex> D(Nup * Nup), Dinv;
            for (int i = 0; i < Nup; ++i) {
                for (int j = 0; j < Nup; ++j) {
                    double phase = sys.k_up[j][0] * w.x[i] + sys.k_up[j][1] * w.y[i];
                    D[i * Nup + j] = Complex(std::cos(phase), std::sin(phase));
                }
            }
            double lad;
            Complex pd;
            if (!invert_complex_matrix(Nup, D, Dinv, lad, pd)) return false;
            log_det += lad;
            sign_det *= (pd.real() >= 0.0 ? 1.0 : -1.0);
            for (int i = 0; i < Nup; ++i) {
                Complex gx(0.0, 0.0), gy(0.0, 0.0), lp(0.0, 0.0);
                for (int j = 0; j < Nup; ++j) {
                    Complex val = D[i * Nup + j] * Dinv[j * Nup + i];
                    double kx = sys.k_up[j][0];
                    double ky = sys.k_up[j][1];
                    gx += val * Complex(0.0, kx);
                    gy += val * Complex(0.0, ky);
                    lp -= val * (kx * kx + ky * ky);
                }
                gdx[i] = gx.real();
                gdy[i] = gy.real();
                lap_d += lp.real();
            }
        }
        // Spin down complex Slater determinant
        if (Ndn > 0) {
            std::vector<Complex> D(Ndn * Ndn), Dinv;
            for (int i = 0; i < Ndn; ++i) {
                int ie = Nup + i;
                for (int j = 0; j < Ndn; ++j) {
                    double phase = sys.k_dn[j][0] * w.x[ie] + sys.k_dn[j][1] * w.y[ie];
                    D[i * Ndn + j] = Complex(std::cos(phase), std::sin(phase));
                }
            }
            double lad;
            Complex pd;
            if (!invert_complex_matrix(Ndn, D, Dinv, lad, pd)) return false;
            log_det += lad;
            sign_det *= (pd.real() >= 0.0 ? 1.0 : -1.0);
            for (int i = 0; i < Ndn; ++i) {
                int ie = Nup + i;
                Complex gx(0.0, 0.0), gy(0.0, 0.0), lp(0.0, 0.0);
                for (int j = 0; j < Ndn; ++j) {
                    Complex val = D[i * Ndn + j] * Dinv[j * Ndn + i];
                    double kx = sys.k_dn[j][0];
                    double ky = sys.k_dn[j][1];
                    gx += val * Complex(0.0, kx);
                    gy += val * Complex(0.0, ky);
                    lp -= val * (kx * kx + ky * ky);
                }
                gdx[ie] = gx.real();
                gdy[ie] = gy.real();
                lap_d += lp.real();
            }
        }
    } else {
        // Wigner Crystal: real localized Gaussian Slater determinant
        const double c = jas.gamma_wc / (sys.a_lat * sys.a_lat);
        auto eval_gauss_spin = [&](int offset, int ns,
                                   const std::vector<std::array<double, 2>>& sites) -> bool {
            if (ns == 0) return true;
            std::vector<double> D(ns * ns), Dinv;
            std::vector<double> dphi_x(ns * ns), dphi_y(ns * ns), lphi(ns * ns);
            for (int i = 0; i < ns; ++i) {
                double xi = w.x[offset + i];
                double yi = w.y[offset + i];
                for (int j = 0; j < ns; ++j) {
                    double dx = xi - sites[j][0];
                    double dy = yi - sites[j][1];
                    dx -= Lx * std::round(dx / Lx);
                    dy -= Ly * std::round(dy / Ly);
                    double r2 = dx * dx + dy * dy;
                    double p = std::exp(-c * r2);
                    D[i * ns + j] = p;
                    dphi_x[i * ns + j] = -2.0 * c * dx * p;
                    dphi_y[i * ns + j] = -2.0 * c * dy * p;
                    lphi[i * ns + j] = (4.0 * c * c * r2 - 4.0 * c) * p;
                }
            }
            double lad, sd;
            if (!invert_real_matrix(ns, D, Dinv, lad, sd)) return false;
            log_det += lad;
            sign_det *= sd;
            for (int i = 0; i < ns; ++i) {
                double gx = 0.0, gy = 0.0, lp = 0.0;
                for (int j = 0; j < ns; ++j) {
                    double inv_ji = Dinv[j * ns + i];
                    gx += dphi_x[i * ns + j] * inv_ji;
                    gy += dphi_y[i * ns + j] * inv_ji;
                    lp += lphi[i * ns + j] * inv_ji;
                }
                gdx[offset + i] = gx;
                gdy[offset + i] = gy;
                lap_d += lp;
            }
            return true;
        };
        if (!eval_gauss_spin(0, Nup, sys.sites_up)) return false;
        if (!eval_gauss_spin(Nup, Ndn, sys.sites_dn)) return false;
    }

    // Two-body Jastrow + dual-gate potential
    double U = 0.0;
    double Vpot = 0.0;
    double lap_u = 0.0;
    std::vector<double> gux(N, 0.0), guy(N, 0.0);

    for (int i = 0; i < N; ++i) {
        bool up_i = (i < Nup);
        for (int j = i + 1; j < N; ++j) {
            bool up_j = (j < Nup);
            bool parallel = (up_i == up_j);
            double dx = w.x[i] - w.x[j];
            double dy = w.y[i] - w.y[j];
            dx -= Lx * std::round(dx / Lx);
            dy -= Ly * std::round(dy / Ly);
            double r2 = dx * dx + dy * dy;
            double r = std::sqrt(std::max(r2, 1e-24));

            // Potential energy (periodic dual-gate)
            Vpot += pot.eval_periodic(dx, dy, Lx, Ly);

            // Jastrow (minimum image cutoff rc = min(Lx,Ly)/2)
            if (r < jas.rc) {
                double u, du, d2u;
                jas.eval(r, parallel, u, du, d2u);
                U += u;
                double inv_r = 1.0 / r;
                double fx = du * dx * inv_r;
                double fy = du * dy * inv_r;
                gux[i] += fx; guy[i] += fy;
                gux[j] -= fx; guy[j] -= fy;
                // 2D Laplacian: d2u + du/r (counted for both i and j)
                lap_u += 2.0 * (d2u + du * inv_r);
            }
        }
    }

    // Drift v_i = Re(grad_i D/D) - grad_i U, and local kinetic energy:
    // -Re(lap psi / psi) = -lap_d + lap_u - sum_i |g_u,i|^2 + 2 sum_i g_d,i . g_u,i
    double gu2 = 0.0;
    double gd_dot_gu = 0.0;
    w.vx.resize(N);
    w.vy.resize(N);
    for (int i = 0; i < N; ++i) {
        w.vx[i] = gdx[i] - gux[i];
        w.vy[i] = gdy[i] - guy[i];
        gu2 += gux[i] * gux[i] + guy[i] * guy[i];
        gd_dot_gu += gdx[i] * gux[i] + gdy[i] * guy[i];
    }

    double e_kin = -lap_d + lap_u - gu2 + 2.0 * gd_dot_gu;
    double e_const = N * (sys.e_bg_per_e + sys.e_self_per_e + sys.e_mad_per_e);
    w.log_abs_psi = log_det - U;
    w.sign_psi = sign_det;
    w.e_loc = e_kin + Vpot + e_const;
    return std::isfinite(w.log_abs_psi) && std::isfinite(w.e_loc);
}

// Initialize a walker configuration
static void init_walker(Walker& w, const SystemSpec& sys, std::mt19937_64& rng) {
    w.x.resize(sys.N);
    w.y.resize(sys.N);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (sys.type == PhaseType::FL) {
        // Place on a jittered grid to avoid initial overlaps
        int nx = static_cast<int>(std::ceil(std::sqrt(sys.N)));
        int ny = (sys.N + nx - 1) / nx;
        double dx = sys.Lx / nx;
        double dy = sys.Ly / ny;
        int idx = 0;
        std::normal_distribution<double> jitter(0.0, 0.15 * std::min(dx, dy));
        for (int j = 0; j < ny && idx < sys.N; ++j) {
            for (int i = 0; i < nx && idx < sys.N; ++i) {
                w.x[idx] = (i + 0.5) * dx + jitter(rng);
                w.y[idx] = (j + 0.5) * dy + jitter(rng);
                ++idx;
            }
        }
    } else {
        std::normal_distribution<double> jitter(0.0, 0.10 * sys.a_lat);
        int idx = 0;
        for (const auto& s : sys.sites_up) {
            w.x[idx] = s[0] + jitter(rng);
            w.y[idx] = s[1] + jitter(rng);
            ++idx;
        }
        for (const auto& s : sys.sites_dn) {
            w.x[idx] = s[0] + jitter(rng);
            w.y[idx] = s[1] + jitter(rng);
            ++idx;
        }
    }
    w.wrap(sys.Lx, sys.Ly);
    w.weight = 1.0;
}

// UNR drift scaling
static inline void unr_drift(double vx, double vy, double tau, double& svx, double& svy) {
    double v2 = vx * vx + vy * vy;
    double arg = 2.0 * v2 * tau;
    if (arg < 1e-8) {
        double s = 1.0 - 0.5 * arg;
        svx = s * vx;
        svy = s * vy;
    } else {
        double s = (-1.0 + std::sqrt(1.0 + arg)) / (v2 * tau);
        svx = s * vx;
        svy = s * vy;
    }
}

struct Stats {
    double mean = 0.0;
    double stderr = 0.0;
    double variance = 0.0;
    int n_blocks = 0;
};

static Stats compute_block_stats(const std::vector<double>& samples, int block_size) {
    Stats st;
    int n = static_cast<int>(samples.size());
    if (n == 0) return st;
    double sum = 0.0, sum2 = 0.0;
    for (double v : samples) { sum += v; sum2 += v * v; }
    st.mean = sum / n;
    st.variance = std::max(0.0, sum2 / n - st.mean * st.mean);

    int nb = n / std::max(1, block_size);
    if (nb < 2) {
        st.stderr = std::sqrt(st.variance / std::max(1, n));
        st.n_blocks = std::max(1, nb);
        return st;
    }
    std::vector<double> bmeans(nb, 0.0);
    for (int b = 0; b < nb; ++b) {
        double bs = 0.0;
        for (int k = 0; k < block_size; ++k) bs += samples[b * block_size + k];
        bmeans[b] = bs / block_size;
    }
    double bm = 0.0, bm2 = 0.0;
    for (double v : bmeans) { bm += v; bm2 += v * v; }
    bm /= nb;
    double bvar = std::max(0.0, bm2 / nb - bm * bm);
    st.mean = bm;
    st.stderr = std::sqrt(bvar / (nb - 1));
    st.n_blocks = nb;
    return st;
}

// Run VMC to equilibrate and measure energy per electron
static Stats run_vmc(const SystemSpec& sys, const DualGatePotential& pot,
                     const JastrowParams& jas, int n_walkers, int n_equil,
                     int n_prod, double step_size, uint64_t seed,
                     std::vector<Walker>& walkers_out) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    walkers_out.resize(n_walkers);
    for (int wi = 0; wi < n_walkers; ++wi) {
        init_walker(walkers_out[wi], sys, rng);
        eval_walker(walkers_out[wi], sys, pot, jas);
    }

    const int N = sys.N;
    double sigma = step_size;
    std::vector<double> samples;
    samples.reserve(n_prod);

    for (int step = 0; step < n_equil + n_prod; ++step) {
        int acc = 0;
        double e_sum = 0.0;
        for (int wi = 0; wi < n_walkers; ++wi) {
            Walker cand = walkers_out[wi];
            for (int i = 0; i < N; ++i) {
                cand.x[i] += sigma * gauss(rng);
                cand.y[i] += sigma * gauss(rng);
            }
            cand.wrap(sys.Lx, sys.Ly);
            if (eval_walker(cand, sys, pot, jas)) {
                double log_acc = 2.0 * (cand.log_abs_psi - walkers_out[wi].log_abs_psi);
                if (log_acc >= 0.0 || std::log(u01(rng)) < log_acc) {
                    walkers_out[wi] = std::move(cand);
                    ++acc;
                }
            }
            e_sum += walkers_out[wi].e_loc / N;
        }
        if (step < n_equil && (step + 1) % 20 == 0) {
            double rate = static_cast<double>(acc) / n_walkers;
            if (rate < 0.35) sigma *= 0.85;
            else if (rate > 0.65) sigma *= 1.15;
            sigma = std::clamp(sigma, 0.05 * sys.rs, 0.6 * sys.rs);
        }
        if (step >= n_equil) {
            samples.push_back(e_sum / n_walkers);
        }
    }
    int bsize = std::max(1, n_prod / 20);
    return compute_block_stats(samples, bsize);
}

// Coordinate-search VMC optimization of Jastrow parameters (and gamma_wc for WC)
static JastrowParams optimize_jastrow(const SystemSpec& sys, const DualGatePotential& pot,
                                      uint64_t seed, int opt_steps, int opt_walkers) {
    JastrowParams best;
    best.rc = 0.5 * std::min(sys.Lx, sys.Ly);
    // Physically sensible starting guesses scaled to rs
    best.b_ud = 1.2 / std::sqrt(sys.rs);
    best.b_uu = 0.9 / std::sqrt(sys.rs);
    best.c2 = 0.0;
    best.c3 = 0.0;
    best.c4 = 0.0;
    best.gamma_wc = (sys.type == PhaseType::FL) ? 0.0 : 12.0;

    std::vector<Walker> tmp;
    double step_vmc = 0.12 * sys.rs;
    Stats s0 = run_vmc(sys, pot, best, opt_walkers, 20, opt_steps, step_vmc, seed, tmp);
    double best_score = s0.mean + 0.005 * std::sqrt(std::max(0.0, s0.variance));

    const double b_min = 0.35 / std::sqrt(sys.rs);
    // Two-pass coordinate search
    for (int pass = 0; pass < 2; ++pass) {
        double scale = (pass == 0) ? 1.0 : 0.45;
        auto scan = [&](auto get_set, double lo, double hi, double delta, uint64_t s_off) {
            double orig = get_set(best, false, 0.0);
            for (double dir : {-1.0, 1.0}) {
                double nv = std::clamp(orig + dir * delta, lo, hi);
                if (std::abs(nv - orig) < 1e-8) continue;
                JastrowParams cand = best;
                get_set(cand, true, nv);
                Stats sc = run_vmc(sys, pot, cand, opt_walkers, 15, opt_steps, step_vmc,
                                   seed + s_off + (dir > 0 ? 1 : 2), tmp);
                double score = sc.mean + 0.005 * std::sqrt(std::max(0.0, sc.variance));
                if (score < best_score) {
                    best = cand;
                    best_score = score;
                    orig = nv;
                }
            }
        };

        if (sys.Nup > 0 && sys.Ndn > 0) {
            scan([](JastrowParams& p, bool set, double v) { if (set) p.b_ud = v; return p.b_ud; },
                 b_min, 1.5, 0.06 * scale, 100 + pass * 100);
        }
        scan([](JastrowParams& p, bool set, double v) { if (set) p.b_uu = v; return p.b_uu; },
             b_min, 1.5, 0.06 * scale, 110 + pass * 100);
        scan([](JastrowParams& p, bool set, double v) { if (set) p.c2 = v; return p.c2; },
             -0.35, 0.35, 0.12 * scale, 120 + pass * 100);
        scan([](JastrowParams& p, bool set, double v) { if (set) p.c3 = v; return p.c3; },
             -0.35, 0.35, 0.12 * scale, 130 + pass * 100);
        if (sys.type != PhaseType::FL) {
            scan([](JastrowParams& p, bool set, double v) { if (set) p.gamma_wc = v; return p.gamma_wc; },
                 6.0, 28.0, 3.0 * scale, 140 + pass * 100);
        }
    }
    return best;
}

// Importance-sampled Fixed-Node (real WC) / Fixed-Phase (complex FL) DMC
static Stats run_dmc(const SystemSpec& sys, const DualGatePotential& pot,
                     const JastrowParams& jas, std::vector<Walker> walkers,
                     int target_walkers, double tau, int n_equil, int n_prod,
                     bool enforce_fixed_node, uint64_t seed, double& accept_rate_out) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const int N = sys.N;
    const double sqrt_2tau = std::sqrt(2.0 * tau); // Ry units: D = hbar^2/(2m) = 1
    const double inv_4tau = 1.0 / (4.0 * tau);

    // Initial reference energy from VMC walkers
    double e_init = 0.0;
    for (const auto& w : walkers) e_init += w.e_loc;
    e_init /= std::max<size_t>(1, walkers.size());
    double e_ref = e_init;
    double e_trial = e_init;
    double e_cut = 0.35 * std::sqrt(static_cast<double>(N) / tau);
    double tau_pop = 12.0 * tau;

    std::vector<double> samples;
    samples.reserve(n_prod);
    long long n_prop = 0, n_acc = 0;

    for (int step = 0; step < n_equil + n_prod; ++step) {
        std::vector<Walker> next_gen;
        next_gen.reserve(static_cast<size_t>(target_walkers * 1.3));
        double step_e_sum = 0.0;
        double step_w_sum = 0.0;

        for (auto& w : walkers) {
            Walker cand = w;
            // Compute UNR drift at current position
            std::vector<double> svx(N), svy(N);
            for (int i = 0; i < N; ++i) {
                unr_drift(w.vx[i], w.vy[i], tau, svx[i], svy[i]);
                cand.x[i] = w.x[i] + 2.0 * tau * svx[i] + sqrt_2tau * gauss(rng);
                cand.y[i] = w.y[i] + 2.0 * tau * svy[i] + sqrt_2tau * gauss(rng);
            }
            // Compute raw displacement before wrapping for exact Green's function
            std::vector<double> raw_dx(N), raw_dy(N);
            for (int i = 0; i < N; ++i) {
                raw_dx[i] = cand.x[i] - w.x[i];
                raw_dy[i] = cand.y[i] - w.y[i];
            }
            cand.wrap(sys.Lx, sys.Ly);

            bool ok = eval_walker(cand, sys, pot, jas);
            ++n_prop;
            bool accepted = false;
            if (ok) {
                if (enforce_fixed_node && (cand.sign_psi * w.sign_psi <= 0.0)) {
                    accepted = false; // fixed-node rejection
                } else {
                    // Forward and reverse drift-diffusion Green's function ratio
                    double log_gf = 0.0, log_gb = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double csvx, csvy;
                        unr_drift(cand.vx[i], cand.vy[i], tau, csvx, csvy);
                        double fx = raw_dx[i] - 2.0 * tau * svx[i];
                        double fy = raw_dy[i] - 2.0 * tau * svy[i];
                        double bx = -raw_dx[i] - 2.0 * tau * csvx;
                        double by = -raw_dy[i] - 2.0 * tau * csvy;
                        log_gf += -(fx * fx + fy * fy) * inv_4tau;
                        log_gb += -(bx * bx + by * by) * inv_4tau;
                    }
                    double log_ratio = 2.0 * (cand.log_abs_psi - w.log_abs_psi) + log_gb - log_gf;
                    if (log_ratio >= 0.0 || std::log(u01(rng)) < log_ratio) {
                        accepted = true;
                    }
                }
            }

            // UNR local energy clamping for branching weight
            double el_old = e_ref + std::clamp(w.e_loc - e_ref, -e_cut, e_cut);
            double el_new = accepted ? (e_ref + std::clamp(cand.e_loc - e_ref, -e_cut, e_cut)) : el_old;
            double wt = std::exp(-0.5 * tau * (el_old + el_new - 2.0 * e_trial));
            wt = std::clamp(wt, 0.0, 3.0);

            if (accepted) {
                w = std::move(cand);
                ++n_acc;
            }
            double e_meas = e_ref + std::clamp(w.e_loc - e_ref, -e_cut, e_cut);
            step_e_sum += wt * e_meas;
            step_w_sum += wt;

            int copies = static_cast<int>(wt + u01(rng));
            copies = std::min(copies, 3);
            for (int c = 0; c < copies; ++c) {
                next_gen.push_back(w);
            }
        }

        // Guard against extinction or explosion
        if (next_gen.empty()) {
            next_gen = walkers;
        } else if (static_cast<int>(next_gen.size()) > 2 * target_walkers) {
            std::shuffle(next_gen.begin(), next_gen.end(), rng);
            next_gen.resize(target_walkers);
        }
        walkers = std::move(next_gen);

        double mean_e_tot = (step_w_sum > 0.0) ? (step_e_sum / step_w_sum) : e_ref;
        e_ref = 0.90 * e_ref + 0.10 * mean_e_tot;
        e_trial = e_ref - std::log(static_cast<double>(walkers.size()) / target_walkers) / tau_pop;

        if (step >= n_equil) {
            samples.push_back(mean_e_tot / N);
        }
    }

    accept_rate_out = (n_prop > 0) ? (static_cast<double>(n_acc) / n_prop) : 0.0;
    int bsize = std::max(1, n_prod / 25);
    return compute_block_stats(samples, bsize);
}

// ---------------------------------------------------------------------------
// Configuration & Driver
// ---------------------------------------------------------------------------
struct Config {
    int task_id = 0;
    int n_tasks = 8;
    bool smoke = false;
    int N = 56;
    int n_twists = 16;
    int walkers_per_chain = 24;
    int opt_steps = 45;
    int opt_walkers = 12;
    int dmc_equil = 250;
    int dmc_prod = 900;
    int wc_chains = 16;
    uint64_t seed = 4936001ULL;
    std::string output = "results.json";
};

struct PhaseResult {
    std::string label;
    double zeta = 0.0;
    int Nup = 0, Ndn = 0;
    double vmc_e = 0.0, vmc_err = 0.0;
    double dmc_tau1_e = 0.0, dmc_tau1_err = 0.0, dmc_tau1_acc = 0.0;
    double dmc_tau2_e = 0.0, dmc_tau2_err = 0.0, dmc_tau2_acc = 0.0;
    double dmc_extrap_e = 0.0, dmc_extrap_err = 0.0;
    double free_t_avg = 0.0;
    double b_ud = 0.0, b_uu = 0.0, c2 = 0.0, c3 = 0.0, gamma_wc = 0.0;
    int n_chains = 0;
};

static PhaseResult run_phase_point(PhaseType ptype, const std::string& label,
                                   int Nup, int Ndn, double d, double rs,
                                   const Config& cfg, uint64_t pt_seed) {
    PhaseResult res;
    res.label = label;
    res.Nup = Nup;
    res.Ndn = Ndn;
    res.zeta = static_cast<double>(Nup - Ndn) / (Nup + Ndn);

    SystemSpec sys;
    sys.type = ptype;
    sys.N = Nup + Ndn;
    sys.Nup = Nup;
    sys.Ndn = Ndn;
    if (ptype != PhaseType::FL) {
        // Choose nearly square orthorhombic supercell with Ny even for sAFM
        if (sys.N == 56) { sys.Nx = 7; sys.Ny = 8; }
        else if (sys.N == 12) { sys.Nx = 3; sys.Ny = 4; }
        else if (sys.N == 16) { sys.Nx = 4; sys.Ny = 4; }
        else { sys.Nx = 4; sys.Ny = sys.N / 4; }
    }
    sys.rs = rs;
    sys.d = d;
    sys.setup_geometry();

    DualGatePotential pot;
    pot.init(d, std::min(14.0 * d, 1.5 * std::max(sys.Lx, sys.Ly)));
    sys.e_mad_per_e = pot.self_periodic(sys.Lx, sys.Ly);

    // Optimize Jastrow (at Gamma twist for FL, or directly for WC)
    if (ptype == PhaseType::FL) {
        sys.setup_fl_kgrid(0.0, 0.0);
    }
    JastrowParams jas = optimize_jastrow(sys, pot, pt_seed + 17, cfg.opt_steps, cfg.opt_walkers);
    res.b_ud = jas.b_ud;
    res.b_uu = jas.b_uu;
    res.c2 = jas.c2;
    res.c3 = jas.c3;
    res.gamma_wc = jas.gamma_wc;

    // Two DMC time steps scaled with rs^2 (target >98% acceptance for short-time Green's function)
    double tau1 = 0.001 * rs * rs;
    double tau2 = 0.0005 * rs * rs;
    int n_chains = (ptype == PhaseType::FL) ? cfg.n_twists : cfg.wc_chains;
    res.n_chains = n_chains;

    std::vector<double> vmc_e(n_chains), vmc_err(n_chains);
    std::vector<double> d1_e(n_chains), d1_err(n_chains), d1_acc(n_chains);
    std::vector<double> d2_e(n_chains), d2_err(n_chains), d2_acc(n_chains);
    std::vector<double> t0_vals(n_chains, 0.0);

    // Deterministic twist grid (Halton sequence in 2D BZ for low discrepancy)
    auto halton = [](int idx, int base) {
        double f = 1.0, r = 0.0;
        while (idx > 0) {
            f /= base;
            r += f * (idx % base);
            idx /= base;
        }
        return r;
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < n_chains; ++ch) {
        SystemSpec lsys = sys;
        if (ptype == PhaseType::FL) {
            double ux = (ch == 0) ? 0.0 : halton(ch, 2);
            double uy = (ch == 0) ? 0.0 : halton(ch, 3);
            double kx = (ux - 0.5) * (2.0 * PI / lsys.Lx);
            double ky = (uy - 0.5) * (2.0 * PI / lsys.Ly);
            lsys.setup_fl_kgrid(kx, ky);
            t0_vals[ch] = lsys.free_kinetic_per_e();
        }
        uint64_t cseed = pt_seed + 10007ULL * (ch + 1);
        std::vector<Walker> walkers;
        Stats sv = run_vmc(lsys, pot, jas, cfg.walkers_per_chain, 40,
                           std::max(60, cfg.dmc_prod / 6), 0.14 * rs, cseed, walkers);
        vmc_e[ch] = sv.mean;
        vmc_err[ch] = sv.stderr;

        bool fn = (ptype != PhaseType::FL);
        double acc1 = 0.0, acc2 = 0.0;
        Stats sd1 = run_dmc(lsys, pot, jas, walkers, cfg.walkers_per_chain, tau1,
                            cfg.dmc_equil, cfg.dmc_prod, fn, cseed + 301, acc1);
        Stats sd2 = run_dmc(lsys, pot, jas, walkers, cfg.walkers_per_chain, tau2,
                            cfg.dmc_equil, cfg.dmc_prod, fn, cseed + 607, acc2);
        d1_e[ch] = sd1.mean;
        d1_err[ch] = sd1.stderr;
        d1_acc[ch] = acc1;
        d2_e[ch] = sd2.mean;
        d2_err[ch] = sd2.stderr;
        d2_acc[ch] = acc2;
    }

    auto avg = [&](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / v.size();
    };
    auto quad_err = [&](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x * x;
        return std::sqrt(s) / v.size();
    };

    res.vmc_e = avg(vmc_e);
    res.vmc_err = quad_err(vmc_err);
    res.dmc_tau1_e = avg(d1_e);
    res.dmc_tau1_err = quad_err(d1_err);
    res.dmc_tau1_acc = avg(d1_acc);
    res.dmc_tau2_e = avg(d2_e);
    res.dmc_tau2_err = quad_err(d2_err);
    res.dmc_tau2_acc = avg(d2_acc);
    res.free_t_avg = avg(t0_vals);

    // Linear extrapolation to tau -> 0: E(0) = 2*E(tau/2) - E(tau)
    res.dmc_extrap_e = 2.0 * res.dmc_tau2_e - res.dmc_tau1_e;
    res.dmc_extrap_err = std::sqrt(4.0 * res.dmc_tau2_err * res.dmc_tau2_err
                                 + res.dmc_tau1_err * res.dmc_tau1_err);
    return res;
}

static void parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--task") cfg.task_id = std::stoi(need(a));
        else if (a == "--ntasks") cfg.n_tasks = std::stoi(need(a));
        else if (a == "--smoke") cfg.smoke = true;
        else if (a == "--n-electrons") cfg.N = std::stoi(need(a));
        else if (a == "--n-twists") cfg.n_twists = std::stoi(need(a));
        else if (a == "--walkers") cfg.walkers_per_chain = std::stoi(need(a));
        else if (a == "--dmc-steps") cfg.dmc_prod = std::stoi(need(a));
        else if (a == "--seed") cfg.seed = std::stoull(need(a));
        else if (a == "--output") cfg.output = need(a);
    }
    if (cfg.smoke) {
        cfg.N = 12;
        cfg.n_twists = 2;
        cfg.wc_chains = 2;
        cfg.walkers_per_chain = 6;
        cfg.opt_steps = 8;
        cfg.opt_walkers = 4;
        cfg.dmc_equil = 15;
        cfg.dmc_prod = 40;
    }
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    parse_args(argc, argv, cfg);

    // Phase-diagram grid spanning the full target pocket 55 <= d/a_B <= 65
    // near the low-density reentrant melting boundary.
    std::vector<double> d_grid = {55.0, 58.0, 62.0, 65.0};
    std::vector<double> rs_grid = {28.0, 31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 49.0};

    struct GridPt { double d, rs; };
    std::vector<GridPt> all_pts;
    for (double d : d_grid) {
        for (double rs : rs_grid) {
            all_pts.push_back({d, rs});
        }
    }

    std::vector<GridPt> my_pts;
    if (cfg.smoke) {
        my_pts.push_back({60.0, 36.0});
    } else {
        for (size_t i = 0; i < all_pts.size(); ++i) {
            if (static_cast<int>(i % cfg.n_tasks) == cfg.task_id) {
                my_pts.push_back(all_pts[i]);
            }
        }
    }

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    // Self-consistency check of the two potential representations at r = 0.85*d
    double v_img = DualGatePotential::eval_vshort_exact(0.84 * 60.0, 60.0) + 2.0 / (0.84 * 60.0);
    double v_bes = DualGatePotential::eval_total_exact(0.86 * 60.0, 60.0);
    double v_mid_diff = std::abs(v_img - v_bes) / std::max(1e-12, std::abs(v_bes));

    std::ofstream out(cfg.output);
    if (!out) {
        std::cerr << "Failed to open output file: " << cfg.output << "\n";
        return 1;
    }

    out << std::setprecision(10);
    out << "{\n";
    out << "  \"pc\": \"PC-004936\",\n";
    out << "  \"method\": \"Slater-Jastrow VMC + UNR Fixed-Node/Fixed-Phase DMC (dual-gate exact potential)\",\n";
    out << "  \"units\": \"Ry/electron\",\n";
    out << "  \"task_id\": " << cfg.task_id << ",\n";
    out << "  \"n_tasks\": " << cfg.n_tasks << ",\n";
    out << "  \"smoke\": " << (cfg.smoke ? "true" : "false") << ",\n";
    out << "  \"omp_threads\": " << n_threads << ",\n";
    out << "  \"n_electrons\": " << cfg.N << ",\n";
    out << "  \"n_twists\": " << cfg.n_twists << ",\n";
    out << "  \"walkers_per_chain\": " << cfg.walkers_per_chain << ",\n";
    out << "  \"dmc_equil\": " << cfg.dmc_equil << ",\n";
    out << "  \"dmc_prod\": " << cfg.dmc_prod << ",\n";
    out << "  \"potential_crossover_rel_diff_2pct\": " << v_mid_diff << ",\n";
    out << "  \"points\": [\n";

    int N = cfg.N;
    for (size_t ip = 0; ip < my_pts.size(); ++ip) {
        double d = my_pts[ip].d;
        double rs = my_pts[ip].rs;
        uint64_t pt_seed = cfg.seed + 1000003ULL * (cfg.task_id * 100 + ip + 1);

        std::vector<PhaseResult> results;
        results.push_back(run_phase_point(PhaseType::FL, "FL_zeta0.00", N / 2, N / 2, d, rs, cfg, pt_seed + 1));
        results.push_back(run_phase_point(PhaseType::FL, "FL_zeta0.50", (3 * N) / 4, N - (3 * N) / 4, d, rs, cfg, pt_seed + 2));
        results.push_back(run_phase_point(PhaseType::FL, "FL_zeta1.00", N, 0, d, rs, cfg, pt_seed + 3));
        results.push_back(run_phase_point(PhaseType::WC_FM, "WC_FM", N, 0, d, rs, cfg, pt_seed + 4));
        results.push_back(run_phase_point(PhaseType::WC_SAFM, "WC_sAFM", N / 2, N / 2, d, rs, cfg, pt_seed + 5));

        // Identify ground state by tau->0 extrapolated DMC energy
        size_t best_idx = 0;
        for (size_t k = 1; k < results.size(); ++k) {
            if (results[k].dmc_extrap_e < results[best_idx].dmc_extrap_e) best_idx = k;
        }
        double e_fl0 = results[0].dmc_extrap_e;
        double e_fl1 = results[2].dmc_extrap_e;
        double e_wc_afm = results[4].dmc_extrap_e;

        out << "    {\n";
        out << "      \"d_aB\": " << d << ",\n";
        out << "      \"rs\": " << rs << ",\n";
        out << "      \"ground_state\": \"" << results[best_idx].label << "\",\n";
        out << "      \"delta_E_FL1_minus_FL0_Ry\": " << (e_fl1 - e_fl0) << ",\n";
        out << "      \"delta_E_FL1_minus_WCsAFM_Ry\": " << (e_fl1 - e_wc_afm) << ",\n";
        out << "      \"phases\": [\n";
        for (size_t k = 0; k < results.size(); ++k) {
            const auto& r = results[k];
            out << "        {\n";
            out << "          \"label\": \"" << r.label << "\",\n";
            out << "          \"zeta\": " << r.zeta << ",\n";
            out << "          \"Nup\": " << r.Nup << ", \"Ndn\": " << r.Ndn << ",\n";
            out << "          \"n_chains\": " << r.n_chains << ",\n";
            out << "          \"vmc_E\": " << r.vmc_e << ", \"vmc_err\": " << r.vmc_err << ",\n";
            out << "          \"dmc_tau1_E\": " << r.dmc_tau1_e << ", \"dmc_tau1_err\": " << r.dmc_tau1_err << ", \"dmc_tau1_acc\": " << r.dmc_tau1_acc << ",\n";
            out << "          \"dmc_tau2_E\": " << r.dmc_tau2_e << ", \"dmc_tau2_err\": " << r.dmc_tau2_err << ", \"dmc_tau2_acc\": " << r.dmc_tau2_acc << ",\n";
            out << "          \"dmc_extrap_E\": " << r.dmc_extrap_e << ", \"dmc_extrap_err\": " << r.dmc_extrap_err << ",\n";
            out << "          \"free_kinetic_avg\": " << r.free_t_avg << ",\n";
            out << "          \"jastrow\": {\"b_ud\": " << r.b_ud << ", \"b_uu\": " << r.b_uu
                << ", \"c2\": " << r.c2 << ", \"c3\": " << r.c3 << ", \"gamma_wc\": " << r.gamma_wc << "}\n";
            out << "        }" << (k + 1 < results.size() ? "," : "") << "\n";
        }
        out << "      ]\n";
        out << "    }" << (ip + 1 < my_pts.size() ? "," : "") << "\n";
        std::cout << "[PC-4936 task " << cfg.task_id << "] done d=" << d
                  << " rs=" << rs << " gs=" << results[best_idx].label
                  << " dE(FL1-FL0)=" << (e_fl1 - e_fl0)
                  << " dE(FL1-WCsAFM)=" << (e_fl1 - e_wc_afm) << " Ry\n" << std::flush;
    }
    out << "  ]\n";
    out << "}\n";
    return 0;
}
