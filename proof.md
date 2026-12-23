# PC-004936: Rigorous Energy Bounds, Exact Hartree–Fock Benchmarks, and Complete Audit of an 8-Shard Dual-Gated 2DEG QMC Sweep

**Status:** **Partial result.** `PC-004936` (*Ground-state stability of a ferromagnetic Fermi liquid in the dual-gated two-dimensional electron gas*) remains **open**.

This document establishes **four self-contained, rigorously verified theorems** for the exact symmetric dual-gated 2DEG Hamiltonian (Theorems 1–3) and the trial-wavefunction Jastrow cutoff used in the bundled C++ QMC sweep (Theorem 4), together with a **complete, transparent audit** of `solve.cpp` and all 8 deterministically archived simulation shards (`data/results_0.json.gz`–`data/results_7.json.gz`, `108,416` B raw / `20,028` B compressed, `32` grid points × `5` phases = `160` phase rows). Every symbolic identity is checked with `sympy`, every certified numerical interval is outward-rounded with 80-digit `python-flint` `arb` ball arithmetic ($\mathrm{lo} \le x \le \mathrm{hi}$), and every citation was checked directly against primary arXiv/Crossref records.

---

## 1. Problem Formulation and Units

We work in 2D Rydberg atomic units:
$$\frac{\hbar^2}{2m} = 1, \qquad \frac{e^2}{4\pi\varepsilon_0} = 2, \qquad a_B = \frac{4\pi\varepsilon_0\hbar^2}{me^2} = 1, \qquad \mathrm{Ry} = \frac{me^4}{32\pi^2\varepsilon_0^2\hbar^2} = \frac{1}{2}\,\mathrm{Ha}.$$
A clean, charge-neutralized 2DEG of $N$ spin-$1/2$ electrons at areal density $n = (\pi r_s^2)^{-1}$ lies in the midplane $z = 0$ between two ideal grounded metallic plates at $z = \pm d$ ($d > 0$). The Hamiltonian is
$$H = -\sum_{i=1}^N \nabla_i^2 + \frac{1}{2}\sum_{i \neq j} V_d(|\mathbf{r}_i - \mathbf{r}_j|) + \frac{N}{2} V_{\mathrm{self}}^{\mathrm{img}} + V_{\mathrm{bg}},$$
where the in-plane interaction has Fourier transform
$$v_d(q) = \frac{4\pi \tanh(qd)}{q} \qquad (\mathrm{Ry}\,a_B^2), \qquad v_d(0) = 4\pi d.$$
The target pocket of `PC-004936` is $55 \le d/a_B \le 65$ near the low-density reentrant melting boundary (sampled on $d/a_B \in \{55, 58, 62, 65\}$ and $r_s \in \{28, 31, 34, 37, 40, 43, 46, 49\}$ in the bundled sweep), comparing homogeneous Fermi liquids (FL, spin polarization $\zeta = (N_\uparrow - N_\downarrow)/N \in [0, 1]$) against the triangular Wigner crystal (WC: ferromagnetic `WC_FM` and striped antiferromagnetic `WC_sAFM`) and any partially polarized or intermediate phases.

---

## 2. Theorem 1 — Dual-Gate Green's Function, Image/Bessel Duality, and Certified Tail Bounds

**Theorem 1.** Let $G_d(\mathbf{r}, z; \mathbf{r}', z')$ be the electrostatic Green's function in the slab $\mathbb{R}^2 \times (-d, d)$ with grounded Dirichlet boundaries at $z = \pm d$, satisfying $-\nabla_{3\mathrm{D}}^2 G_d = 8\pi \delta^{(3)}(\mathbf{x} - \mathbf{x}')$. Then:

1. **(Exact mixed-space Fourier kernel)** For every in-plane wavevector $\mathbf{q}$ ($q = |\mathbf{q}| > 0$) and $z, z' \in (-d, d)$, setting $z_> = \max(z, z')$ and $z_< = \min(z, z')$,
   $$\widehat{G}_d(q; z, z') = \frac{8\pi}{q \sinh(2qd)} \sinh\!\bigl(q(d - z_>)\bigr)\sinh\!\bigl(q(d + z_<)\bigr) > 0.$$
   In particular, $\widehat{G}_d(q; 0, 0) = \frac{4\pi \tanh(qd)}{q} = v_d(q)$ and
   $$\widehat{G}_d(0; z, z') = \lim_{q \to 0^+} \widehat{G}_d(q; z, z') = \frac{4\pi (d - z_>)(d + z_<)}{d} = 4\pi\!\left(d - |z - z'| - \frac{z z'}{d}\right).$$

2. **(Exact real-space duality)** For every $r > 0$,
   $$V_d(r) \equiv G_d(\mathbf{r}, 0; \mathbf{0}, 0) = \frac{2}{r} + 4\sum_{k=1}^{\infty} \frac{(-1)^k}{\sqrt{r^2 + (2kd)^2}} = \frac{4}{d}\sum_{m=0}^{\infty} K_0\!\left(\frac{(2m+1)\pi r}{2d}\right).$$

3. **(Self-image, neutralizing background, positivity, and complete monotonicity)**
   - The finite self-image interaction is $V_{\mathrm{self}}^{\mathrm{img}} = \lim_{r \to 0^+}\bigl(V_d(r) - \frac{2}{r}\bigr) = -\frac{2\ln 2}{d}$, contributing $e_{\mathrm{self}} = \frac{1}{2} V_{\mathrm{self}}^{\mathrm{img}} = -\frac{\ln 2}{d}$ Ry/electron.
   - The uniform neutralizing midplane background contributes $e_{\mathrm{bg}} = -\frac{1}{2} n v_d(0) = -\frac{2d}{r_s^2}$ Ry/electron.
   - $V_d(r) > 0$ is strictly completely monotone on $(0, \infty)$ (hence strictly decreasing, strictly convex, and strictly subharmonic since $(\Delta_{2\mathrm{D}} - \mu^2) K_0(\mu r) = 0$ for $r > 0$). (Equivalently, Valenti et al. [1] give the positive Gaussian-Laplace representation via Jacobi $\theta_4 / \theta_2$, which via Montgomery [13] proves the triangular lattice minimizes the classical energy.)

4. **(Rigorous truncation error bounds)**
   - For the alternating image-charge series with terms $t_k(r) = 4/\sqrt{r^2 + (2kd)^2}$ (strictly decreasing, and convex for $k > r/(2\sqrt{2}\,d)$ — hence for the tail $k \ge K+1$ whenever $r < 2\sqrt{2}(K+1)d$), appending the midpoint term $\frac{1}{2}(-1)^{K+1} t_{K+1}(r)$ leaves a remainder bounded by
     $$|R_K^{\mathrm{mid}}(r)| \le \frac{1}{2}\bigl(t_{K+1}(r) - t_{K+2}(r)\bigr).$$
   - For the Poisson-resummed Bessel series truncated after $M$ terms ($m = 0, \dots, M-1$), using the standard bound $K_0(x) \le \sqrt{\pi/(2x)}\,e^{-x}$ ($x > 0$) and setting $\alpha_m = (2m+1)\pi r/(2d)$ and $\Delta = \pi r / d$,
     $$0 < \frac{4}{d}\sum_{m=M}^{\infty} K_0(\alpha_m) \le \frac{4}{d}\sqrt{\frac{\pi}{2\alpha_M}}\,\frac{e^{-\alpha_M}}{1 - e^{-\Delta}}.$$

*Proof.* (1) For $z \neq z'$, $(-\partial_z^2 + q^2)\widehat{G}_d = 0$, the Dirichlet conditions vanish at $z = \pm d$, continuity holds at $z = z'$, and the derivative jump is
$$-\bigl[\partial_z \widehat{G}_d\bigr]_{z'-}^{z'+} = \frac{8\pi}{\sinh(2qd)}\bigl[\cosh(q(d-z'))\sinh(q(d+z')) + \sinh(q(d-z'))\cosh(q(d+z'))\bigr] = \frac{8\pi \sinh(2qd)}{\sinh(2qd)} = 8\pi$$
(verified symbolically by `sympy`). Evaluating at $z = z' = 0$ yields $4\pi \tanh(qd)/q$, and taking $q \to 0^+$ yields $4\pi(d - z_>)(d + z_<)/d$. Using $z_> - z_< = |z - z'|$ and $z_> z_< = z z'$ gives the expanded form.

(2) The method of images places alternating charges $(-1)^k$ at $z_k = 2kd$ ($k \in \mathbb{Z}$), giving the first sum (exact $2/r$ plus $2 \cdot (-1)^k \cdot 2/\sqrt{r^2 + (2kd)^2}$ since $k$ and $-k$ pair symmetrically). Expanding $\frac{1}{2\pi}\int_0^\infty q J_0(qr)\frac{4\pi\tanh(qd)}{q}\,dq$ via the residue theorem at the simple poles $q_m = i(2m+1)\pi/(2d)$ (or equivalently Poisson resummation of the image sum using $\int_{-\infty}^\infty e^{i\omega z}(r^2+z^2)^{-1/2}\,dz = 2K_0(|\omega|r)$) gives the $K_0$ series.

(3) Setting $r = 0$ in the image sum gives $4\sum_{k=1}^\infty (-1)^k/(2kd) = -(2/d)\sum_{k=1}^\infty (-1)^{k-1}/k = -(2\ln 2)/d$. The background contribution is $-\frac{1}{2} n v_d(0) = -\frac{1}{2}(\pi r_s^2)^{-1}(4\pi d) = -2d/r_s^2$. Since $K_0(\mu r)$ is strictly completely monotone in $r > 0$ (integral representation $K_0(x) = \int_0^\infty e^{-x\cosh t}\,dt$), every positive sum of $K_0(\alpha_m r)$ is strictly completely monotone.

(4) Because $t_k$ is strictly decreasing and convex for $k > r/(2\sqrt{2}\,d)$ (hence for the entire tail $k \ge K+1$ whenever $r < 2\sqrt{2}(K+1)d$), $\frac{1}{2}(t_k + t_{k+1})$ alternates monotonically in magnitude, yielding the midpoint error bound. For the Bessel tail, $\alpha_m = \alpha_M + (m-M)\Delta$ and $\alpha_m^{-1/2} \le \alpha_M^{-1/2}$ give a convergent geometric majorant. $\square$

**Certified 80-dps `arb` checks (`verify.py`):**
- At $r = 0.85d, d = 60$, the certified midpoint-truncated image bracket ($K = 1200$) overlaps the certified Bessel bracket ($M = 45$), and the exact relative error of `solve.cpp`'s $K = 1200$ truncation is $[0.0000003126,\, 0.0000003127]$ ($\approx 3.13 \times 10^{-7}$).
- Using 24-term Euler tail acceleration, the image and Bessel representations agree across $r/d \in \{0.5, 0.85, 1.5\}$ to relative error $< 1.04 \times 10^{-19}$.
- `solve.cpp`'s reported `potential_crossover_rel_diff_2pct = 0.04566619324` matches $|V_d(0.84d) - V_d(0.86d)|/V_d(0.86d) \in [0.0456658735, 0.0456658736]$ (two different radii rather than a crossover check at $r = 0.85d$).
- Across all 32 production grid points, the maximum single-image tail magnitude at `solve.cpp`'s cutoff $r_{\max} = \min(14d, 1.5L)$ is $< 2.97 \times 10^{-8}$ Ry/electron.

---

## 3. Theorem 2 — Dual-Gate 3D-Ball Lieb–Narnhofer Lower Bound and Certified Wigner-Crystal Benchmarks

Adapting the charge-smearing method of Lieb and Narnhofer [10] from 3D jellium to the 3D grounded slab $\mathbb{R}^2 \times (-d, d)$ produces an extraordinarily sharp, completely rigorous, phase- and $N$-independent lower bound on the ground-state energy per electron of the dual-gated 2DEG.

**Theorem 2 (3D-ball electrostatic lower bound).** For every $d > 0$, $r_s > 0$, particle number $N \ge 1$, periodic supercell $\Omega$ of area $|\Omega| = N\pi r_s^2$, and every fermion (or boson) state $\Psi$, the energy per electron $e_0(d, r_s) = \langle \Psi | H | \Psi \rangle / N$ satisfies
$$e_0(d, r_s) \ge e_{\mathrm{LN}}(d, r_s) \equiv \max\!\left(-\frac{2d}{r_s^2} - \frac{\ln 2}{d},\;\; -\frac{6}{5R_*} - \frac{36 R_*}{35 r_s^2}\right),$$
where $R_* = \min\!\bigl(d,\,\sqrt{7/6}\,r_s\bigr)$. In particular, whenever $d/r_s \ge \sqrt{7/6} \approx 1.0801234498$ (which holds at **all 32/32** grid points of the `PC-004936` sweep),
$$e_0(d, r_s) \ge -\frac{12\sqrt{42}}{35\,r_s}, \qquad \frac{12\sqrt{42}}{35} \in [2.2219682394,\, 2.2219682395].$$

*Proof.* First, dropping the non-negative kinetic operator $-\sum_i \nabla_i^2 \ge 0$ and the strictly positive pair potential $V_d(r) > 0$ immediately gives $e_0(d, r_s) \ge e_{\mathrm{bg}} + e_{\mathrm{self}} = -2d/r_s^2 - (\ln 2)/d$.

Second, fix any $0 < R < d$, let $\sigma_R(\mathbf{x}) = \frac{3}{4\pi R^3}\mathbf{1}_{|\mathbf{x}| \le R}$ be the uniform unit-charge 3D ball supported in $[-R, R] \subset (-d, d)$, and let
$$\mu_R(z) = \int_{\mathbb{R}^2} \sigma_R(\mathbf{r}, z)\,d^2r = \frac{3}{4R^3}(R^2 - z^2)\,\mathbf{1}_{|z| \le R}$$
be its symmetric $z$-marginal ($\int \mu_R = 1$, $\mathbb{E}[Z] = 0$). For any 2D electron configuration $\{\mathbf{r}_i\}_{i=1}^N \subset \Omega$, define the periodic 3D charge density
$$\rho(\mathbf{r}, z) = \sum_{i=1}^N \sigma_R(\mathbf{r} - \mathbf{r}_i, z) - n\,\mu_R(z).$$
Because $\widehat{\rho}_{\mathbf{G}=\mathbf{0}}(z) = (N - n|\Omega|)\mu_R(z) \equiv 0$ identically for all $z \in (-d, d)$ and the Dirichlet Laplacian $-\nabla_{3\mathrm{D}}^2$ on $\Omega \times (-d, d)$ is strictly positive, the electrostatic energy of $\rho$ is non-negative:
$$0 \le \frac{1}{2|\Omega|}\sum_{\mathbf{G} \neq \mathbf{0}} \widehat{W}_d(|\mathbf{G}|)\left|\sum_{i=1}^N e^{-i\mathbf{G}\cdot\mathbf{r}_i}\right|^2 = \frac{1}{2}\sum_{i \neq j} W_d^{\mathrm{per}}(\mathbf{r}_{ij}) + \frac{N}{2}\bigl(W_d(0) + W_{\mathrm{per},0}\bigr) - \frac{N^2}{2|\Omega|}\widehat{W}_d(0),$$
where $W_d(\mathbf{r}) = \iint \sigma_R(\mathbf{x})\,G_d(\mathbf{r}+\mathbf{x}_\|, x_z; \mathbf{y}_\|, y_z)\,\sigma_R(\mathbf{y})\,d^3x\,d^3y$ and $\widehat{W}_d(0) = \iint \mu_R(z)\widehat{G}_d(0; z, z')\mu_R(z')\,dz\,dz'$.

Split $G_d = \frac{2}{|\mathbf{x}-\mathbf{y}|} + G_d^{\mathrm{img}}$. Since $R < d$, every image charge of a ball at $(\mathbf{r}_j, 0)$ lies at $|z_k| \ge 2d > 2R$, so $G_d^{\mathrm{img}}$ is strictly harmonic on $B_R(\mathbf{r}_i, 0) \times B_R(\mathbf{r}_j, 0)$ for **all** pairs $(i, j)$, including $i = j$. By the 3D harmonic mean-value property, the image interaction between balls equals the point-charge image interaction **exactly**:
$$W_d(\mathbf{r}) = W_{\mathrm{dir}}(|\mathbf{r}|) + V_d^{\mathrm{img}}(|\mathbf{r}|), \qquad W_d(0) = W_{\mathrm{dir}}(0) + V_{\mathrm{self}}^{\mathrm{img}}.$$
For the direct Coulomb term $W_{\mathrm{dir}}(r)$:
- For $r \ge 2R$, Newton's shell theorem gives $W_{\mathrm{dir}}(r) = 2/r$ exactly.
- For $0 < r < 2R$, setting $s = r/R \in (0, 2)$, direct integration (verified in `sympy`) gives
  $$W_{\mathrm{dir}}(sR) = \frac{2}{R}\!\left(\frac{6}{5} - \frac{s^2}{2} + \frac{3s^3}{16} - \frac{s^5}{160}\right), \qquad W_{\mathrm{dir}}(sR) - \frac{2}{sR} = -\frac{(2 - s)^4(s^2 + 8s + 10)}{80\,s\,R} < 0.$$
  Thus $W_d(\mathbf{r}) \le V_d(\mathbf{r})$ for every $\mathbf{r} \neq \mathbf{0}$ (including all periodic images $\mathbf{R} \neq \mathbf{0}$).
- At $r = 0$, the ball self-energy is $\frac{1}{2}W_{\mathrm{dir}}(0) = \frac{6}{5R}$.
- By Theorem 1(1), $\mathbb{E}[Z] = 0$, and exact integration (`sympy`),
  $$\frac{\widehat{W}_d(0)}{4\pi} = d - \mathbb{E}\bigl[|Z - Z'|\bigr] = d - \frac{18}{35}R.$$

Subtracting the non-negative smeared energy from $H_{\mathrm{pot}}$ and dropping $-\sum_i \nabla_i^2 \ge 0$ yields
$$\frac{\langle \Psi | H | \Psi \rangle}{N} \ge -\frac{6}{5R} - \frac{2}{r_s^2}\cdot\frac{18}{35}R = -\frac{6}{5R} - \frac{36R}{35r_s^2}.$$
By continuity the bound extends to $R = d$. Maximizing over $R \in (0, d]$ gives $R_* = \min(d, \sqrt{7/6}\,r_s)$; when $d/r_s \ge \sqrt{7/6}$, substituting $R_* = \sqrt{7/6}\,r_s$ gives $-2\sqrt{(6/5)(36/35)}/r_s = -12\sqrt{42}/(35\,r_s)$. $\square$

*Remark (optimality within polynomial radial profiles).* Testing $\sigma(r) \propto (1 - r^2/R^2)^p$ ($p = 0,1,2,3,4$) and $\sigma(r) \propto r^q$ ($q = -1,0,1,2,4$) in `sympy` showed the uniform 3D ball ($p = q = 0$, $c_{\mathrm{LN}} = 2.221968\ldots$) beats every tested alternative (e.g. $p = 1$: $2.224283$; $q = 1$: $2.228562$; $q = -1$: $2.231093$; 3D Gaussian: $4/\sqrt{\pi} \approx 2.25676$). It lies within **0.44%** of the pure-2D Coulomb triangular Wigner-crystal Madelung constant ($\approx 2.212205/r_s$, Bonsall and Maradudin [12]), and within **0.174–0.349 mRy/e** (**0.39%–0.44%**) of the exact dual-gate Madelung energy across all 32 grid points! Note that Theorem 2 omits kinetic/exchange-correlation energy, so it serves as a rigorous static energy floor rather than a phase boundary between FL and WC.

*Direct periodic-cell check (`verify.py`):* $E_{\mathrm{smear}}/N = +0.000140$ (triangular lattice at $(55, 49)$, $R = R_*$), $+0.017696$ (tightly clustered overlapping 4-electron configuration at $(55, 49)$), and $+0.017431$ (small-$d$ constrained boundary $d = 20, r_s = 49, R = 20$), all strictly $\ge 0$.

### Certified 80-dps `arb` Table: Madelung, Theorem 2 Lower Bound, Harmonic WC, Clean `WC_FM`/`WC_sAFM`, and Exact HF (Ry/electron)

All $E_{\mathrm{Mad}}$ intervals group triangular lattice vectors by exact integer norm-squared $s = i^2 + ij + j^2$ up to $R_{\mathrm{cut}} = 16d$, adding both the per-pair Bessel tail bound and a Voronoi-circumradius continuum real-space tail bound ($R_{\mathrm{WS}} = a_{\mathrm{lat}}/\sqrt{3}$, $r_{\mathrm{eff}} = R_{\mathrm{cut}} - 2R_{\mathrm{WS}}$). The harmonic phonon zero-point energy $E_{\mathrm{ZPE}}$ is evaluated via the exact 2D dynamical matrix ($K_0, K_1$ analytic derivatives) on a $16 \times 16$ midpoint Brillouin-zone mesh (double precision, reported as a benchmark rather than a strict variational bound).

| $d/a_B$ | $r_s$ | Certified $E_{\mathrm{Mad}}$ | Certified $e_{\mathrm{LN}}$ | Gap (mRy) | $E_{\mathrm{ZPE}}$ | $E_{\mathrm{harm}}$ | `WC_FM` DMC | `WC_sAFM` DMC | $e_{\mathrm{HF}}(0)$ | $e_{\mathrm{HF}}(0.5)$ | $e_{\mathrm{HF}}(1)$ |
|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 55 | 28 | `[-0.0790074, -0.0790073]` | `[-0.0793561, -0.0793560]` | 0.349 | 0.010757 | -0.068250 | -0.067731 | -0.067597 | -0.030691 | -0.034399 | -0.046683 |
| 55 | 34 | `[-0.0650657, -0.0650656]` | `[-0.0653521, -0.0653520]` | 0.286 | 0.007920 | -0.057145 | -0.056793 | -0.056669 | -0.023890 | -0.026964 | -0.037059 |
| 55 | 40 | `[-0.0553096, -0.0553095]` | `[-0.0555493, -0.0555492]` | 0.240 | 0.006077 | -0.049232 | -0.049018 | **-0.104168\*** | -0.019181 | -0.021795 | -0.030303 |
| 55 | 49 | `[-0.0451720, -0.0451719]` | `[-0.0453463, -0.0453462]` | 0.174 | 0.004283 | -0.040889 | -0.040677 | -0.040706 | -0.014383 | -0.016499 | -0.023299 |
| 65 | 28 | `[-0.0790074, -0.0790073]` | `[-0.0793561, -0.0793560]` | 0.349 | 0.010839 | -0.068168 | -0.067644 | -0.067505 | -0.032151 | -0.035877 | -0.048280 |
| 65 | 34 | `[-0.0650650, -0.0650649]` | `[-0.0653521, -0.0653520]` | 0.287 | 0.008026 | -0.057039 | -0.056676 | -0.056628 | -0.025252 | -0.028349 | -0.038585 |
| 65 | 40 | `[-0.0553058, -0.0553057]` | `[-0.0555493, -0.0555492]` | 0.243 | 0.006210 | -0.049096 | -0.048835 | -0.048826 | -0.020449 | -0.023091 | -0.031758 |
| 65 | 49 | `[-0.0451523, -0.0451522]` | `[-0.0453463, -0.0453462]` | 0.194 | 0.004454 | -0.040698 | -0.040494 | -0.040471 | -0.015518 | -0.017669 | -0.024651 |

*\*`WC_sAFM` at $(55, 40)$ is one of 5 DMC blowup points (`tau1_acc = 0.547`), violating Theorem 2 by `-48.62 mRy/e` (see §6).*

Across all 32 grid points, the clean `WC_FM` DMC energy tracks $E_{\mathrm{harm}} = E_{\mathrm{Mad}} + E_{\mathrm{ZPE}}$ closely, lying above it by $+0.178$ to $+0.603$ mRy/e (mean $+0.312$ mRy/e, reflecting anharmonicity, finite-size effects at $N = 56$, and trial-wavefunction residual Jastrow/Gaussian error).

---

## 4. Theorem 3 — Exact Dual-Gate Hartree–Fock Theory, $d_c^{\mathrm{HF}} = 1\,a_B$, and Relation to `arXiv:2607.13675`

**Theorem 3.** For a homogeneous spin-polarized plane-wave Slater determinant of spin polarization $\zeta \in [-1, 1]$ with Fermi wavevectors $k_{F,\pm} = \sqrt{2(1 \pm \zeta)}/r_s$, the exact Hartree–Fock energy per electron of the dual-gated 2DEG (a **strict variational upper bound** $e_0(d, r_s, \zeta) \le e_{\mathrm{HF}}(d, r_s, \zeta)$) is
$$e_{\mathrm{HF}}(d, r_s, \zeta) = \frac{1 + \zeta^2}{r_s^2} + \frac{1+\zeta}{2} e_x^{\mathrm{s}}(k_{F,+}, d) + \frac{1-\zeta}{2} e_x^{\mathrm{s}}(k_{F,-}, d),$$
where substituting $u = q/(2k_F) = \cos\theta$ yields the entire-analytic integral
$$e_x^{\mathrm{s}}(k_F, d) = -\frac{4k_F}{\pi}\int_0^{\pi/2} \tanh(2dk_F\cos\theta)\,(\theta - \cos\theta\sin\theta)\sin\theta\,d\theta.$$
Moreover:
1. **(Exact small-$d$ no-go theorem, $d_c^{\mathrm{HF}} = 1\,a_B$)** Since $\tanh(x) < x$ strictly for all $x > 0$ and $\int_0^{\pi/2}\cos\theta(\theta - \cos\theta\sin\theta)\sin\theta\,d\theta = \pi/16$,
   $$e_{\mathrm{HF}}(d, r_s, \zeta) \xrightarrow{k_F d \to 0} \left(1 - \frac{d}{a_B}\right)\frac{1 + \zeta^2}{r_s^2}.$$
   In fact, for **every** $0 < d/a_B \le 1$ and every $r_s > 0$, no Hartree–Fock ferromagnetic transition (neither first-order nor continuous Stoner) occurs, because at $k_F d \to 0$ the dimensionless Stoner coupling is $\lambda = v_d(0) N_F = (4\pi d)(1/4\pi) = d/a_B \le 1$ and screening strictly suppresses exchange at every $q > 0$.
2. **(Exact large-$d$ limits)** Since $\int_0^{\pi/2}(\theta - \cos\theta\sin\theta)\sin\theta\,d\theta = 2/3$, as $d \to \infty$ the first-order FM–PM crossing ($e_{\mathrm{HF}}(1) = e_{\mathrm{HF}}(0)$) precedes the continuous Stoner instability ($\left.\partial_\zeta^2 e_{\mathrm{HF}}\right|_{\zeta=0} = 0$):
   $$r_s^{\mathrm{FM,HF}}(\infty) = \frac{3\pi}{8(2-\sqrt{2})} \in [2.01113779,\, 2.01113780], \qquad r_s^{\mathrm{St,HF}}(\infty) = \frac{\pi}{\sqrt{2}} \in [2.22144146,\, 2.22144147].$$

*Proof.* The 2D Lindhard overlap area of two disks of radius $k_F$ separated by $q = 2k_F u$ is $2k_F^2(\arccos u - u\sqrt{1 - u^2})$. Integrating $-\frac{1}{2n_\sigma}\int \frac{d^2q}{(2\pi)^2} v_d(q) \cdot \frac{\text{overlap}}{(2\pi)^2}$ with $v_d(q) = 4\pi\tanh(qd)/q$ and $n_\sigma = k_F^2/(4\pi)$ gives $e_x^{\mathrm{s}}(k_F, d)$ after substituting $u = \cos\theta$. The two limiting integrals evaluate exactly in `sympy` to $\pi/16$ and $2/3$. For the $\zeta = 0$ second derivative, writing $F(s) = (-4k_F/\pi)\,s^{3/2}\phi(y s^{1/2})$ with $y = 2dk_F$ and $\phi(y) = \int_0^{\pi/2}\tanh(y\cos\theta)(\theta - \cos\theta\sin\theta)\sin\theta\,d\theta$ yields
$$\left.\frac{\partial^2 e_{\mathrm{HF}}}{\partial\zeta^2}\right|_{\zeta=0} = \frac{2}{r_s^2} - \frac{4k_F}{\pi}\left(\frac{3}{4}\phi(y) + \frac{5}{4}y\phi'(y) + \frac{1}{4}y^2\phi''(y)\right).$$
More generally, for every $\zeta \in (-1, 1)$, setting $s_\pm = 1 \pm \zeta > 0$ and $g_a(s) = s^{3/2}\tanh(a s^{1/2})$ with $a = y\cos\theta > 0$ and $t = a s^{1/2} > 0$, direct differentiation yields
$$g_a''(s) = a\left(\frac{3}{4}\frac{\tanh t}{t} + \frac{5}{4}\operatorname{sech}^2 t - \frac{1}{2} t\tanh t\,\operatorname{sech}^2 t\right) < a\left(\frac{3}{4} + \frac{5}{4} + 0\right) = 2a,$$
uniformly in $s > 0$ (since $0 < \tanh t < t$ and $0 < \operatorname{sech}^2 t < 1$ for all $t > 0$). Hence $F''(s) > -\frac{4k_F}{\pi}\int_0^{\pi/2}(2y\cos\theta)(\theta - \cos\theta\sin\theta)\sin\theta\,d\theta = -\frac{16dk_F^2}{\pi}\cdot\frac{\pi}{16} = -\frac{2d}{r_s^2}$ for all $s > 0$, giving
$$\frac{\partial^2 e_{\mathrm{HF}}}{\partial\zeta^2} = \frac{2}{r_s^2} + \frac{1}{2}\bigl[F''(1+\zeta) + F''(1-\zeta)\bigr] > \frac{2}{r_s^2}\left(1 - \frac{d}{a_B}\right) \ge 0$$
for **every** $\zeta \in (-1, 1)$, **every** $r_s > 0$, and **every** $0 < d/a_B \le 1$. Thus $e_{\mathrm{HF}}(d, r_s, \zeta)$ is **strictly convex in $\zeta$** on $[-1, 1]$, ruling out both first-order and continuous HF Stoner instabilities for all $d/a_B \le 1$. $\square$

### Certified 80-dps `arb` Hartree–Fock Transition Curves

| $d/a_B$ | Certified $r_s^{\mathrm{FM,HF}}$ (1st-order) | Certified $r_s^{\mathrm{St,HF}}$ (2nd-order) |
|---:|:---:|:---:|
| `<= 1.0` | none (strictly convex in $\zeta$) | none (strictly convex in $\zeta$) |
| `1.5` | `[2.6709552, 2.6709553]` | `[2.7758773, 2.7758774]` |
| `2` | `[2.3020462, 2.3020463]` | `[2.4421480, 2.4421481]` |
| `5` | `[2.0480998, 2.0480999]` | `[2.2452908, 2.2452909]` |
| `10` | `[2.0200977, 2.0200978]` | `[2.2271513, 2.2271514]` |
| `29` | `[2.0121937, 2.0121938]` | `[2.2221125, 2.2221126]` |
| `55` | `[2.0114311, 2.0114312]` | `[2.2216278, 2.2216279]` |
| `60` | `[2.0113842, 2.0113843]` | `[2.2215980, 2.2215981]` |
| `65` | `[2.0113477, 2.0113478]` | `[2.2215748, 2.2215749]` |
| `∞` | `[2.01113779, 2.01113780]` | `[2.22144146, 2.22144147]` |

**Connection to Lee, Prokof'ev, and Chubukov [2] (`arXiv:2607.13675`, *Phys. Rev. B* 114, 295123 (2026)):**
In the step-cutoff model $U(q) = U_0 \Theta(q^* - q)$, beyond-mean-field diagrammatic Monte Carlo suppresses the mean-field Stoner instability ($\lambda = U_0 N_F = 1$) for $q^* \ge 1.5 k_F$, preserving a ferromagnetic fluid (predominantly first-order, with a narrow second-order window near $q^* \approx 1.3 k_F$) for $q^* \le 1.3 k_F$ (with $\lambda_{c1} \approx 3$ for $q^* \le k_F$). Across `PC-004936`'s grid ($55 \le d/a_B \le 65$, $28 \le r_s \le 49$, $k_F = \sqrt{2}/r_s$), the dual-gate momentum crossover scales sit **directly inside** that window:
$$\frac{1}{d k_F} = \frac{r_s}{\sqrt{2}\,d} \in [0.3045,\, 0.6300], \qquad \frac{\pi/(2d)}{k_F} = \frac{\pi r_s}{2\sqrt{2}\,d} \in [0.4784,\, 0.9896],$$
while the bare coupling $\lambda = d/a_B \in [55, 65] \gg \lambda_{c1}$. **Caveat:** `arXiv:2607.13675` uses a step-cutoff interaction (omitting the $4\pi/q$ algebraic tail between $1/d$ and $k_F$), works at weak-to-moderate coupling without Wigner-crystal competition, and therefore provides qualitative support rather than a proof for `PC-004936`.

---

## 5. Theorem 4 — Jastrow Cutoff Sign-Reversal Proof and Monotone $C^2$ Replacement

In `solve.cpp`, the trial wavefunction is $\Psi = D\,e^{-U}$ with $U = \sum_{i<j} u_\sigma(r_{ij})$ and
$$u_\sigma(r) = -\frac{\alpha_\sigma r}{1 + b_\sigma r}\,(1 - x)^2(1 + 2x) + (c_2 x^2 + c_3 x^3)(1 - x)^2, \qquad x = \frac{r}{r_c},$$
with 2D Kato cusps $\alpha_{\uparrow\downarrow} = 1$, $\alpha_{\uparrow\uparrow} = 1/3$, and cutoff $r_c = \frac{1}{2}\min(L_x, L_y)$.

**Theorem 4.**
1. **(Universal sign-reversal / attractive-well theorem)** Setting $c_2 = c_3 = 0$ and $\beta = b_\sigma r_c \ge 0$, write $-u_\sigma(r) = \alpha_\sigma r_c\,h_\beta(x)$ with $h_\beta(x) = \frac{x(1-x)^2(1+2x)}{1 + \beta x}$. Then
   $$h_\beta'(x) = -\frac{(1 - x)\,P_\beta(x)}{(1 + \beta x)^2}, \qquad P_\beta(x) = 6\beta x^3 + 8x^2 - x - 1.$$
   For **every** $\beta \ge 0$, $P_\beta$ has a **unique** root $x_*(\beta) \in (0, 1)$, which is strictly decreasing in $\beta$ and bounded above by
   $$x_*(\beta) \le x_*(0) = \frac{1 + \sqrt{33}}{16} \in [0.4215351654,\, 0.4215351655].$$
   Consequently, $-u_\sigma'(r) < 0$ (strictly **attractive** pair force pushing electrons inward toward $r = x_*(\beta)r_c$) on the entire outer region $(x_*(\beta)r_c,\, r_c)$ — at least **57.8%** of $[0, r_c]$ for every $\beta \ge 0$ (and **78.6%–87.2%** across all 160 bundled runs including $c_2, c_3$, which are nonzero in `128/160` rows, or **78.7%–87.2%** for pure $c_2 = c_3 = 0$, since $\beta = b r_c \in [14.7, 80.1]$: FL `[14.68, 27.44]`, WC `[27.22, 80.10]`).

2. **(Elementary monotone $C^2$ replacement)** For every $\alpha > 0$, $b > 0$, and $r_c > 0$, the closed-form Jastrow
   $$u_{\mathrm{mono}}(r) = \int_r^{r_c} \frac{\alpha(1 - t/r_c)^2}{(1 + bt)^2}\,dt$$
   satisfies $u_{\mathrm{mono}}(r_c) = u_{\mathrm{mono}}'(r_c) = u_{\mathrm{mono}}''(r_c) = 0$ ($C^2$-smooth cutoff), exact 2D Kato cusp $u_{\mathrm{mono}}'(0) = -\alpha$, and $u_{\mathrm{mono}}'(r) < 0$ **strictly** on $[0, r_c)$ — making any long-range attractive well mathematically impossible.

*Proof.* (1) Direct differentiation (`sympy`) gives the exact factorization above. Since $P_\beta(0) = -1 < 0$, $P_\beta(1) = 6\beta + 6 > 0$, and $P_\beta'(x) = 18\beta x^2 + 16x - 1$ increases strictly from $-1$ to $18\beta + 15 > 0$, $P_\beta$ decreases to a negative minimum and then strictly increases to $6\beta + 6$, proving uniqueness of $x_*(\beta) \in (0, 1)$. Because $\partial_\beta P_\beta(x) = 6x^3 > 0$, $x_*(\beta)$ is strictly decreasing in $\beta$, bounded by the positive root $(1 + \sqrt{33})/16$ of $P_0(x) = 8x^2 - x - 1$. (2) Immediate from the fundamental theorem of calculus (closed form verified in `sympy` and tested numerically on `PC-004936` parameters in `verify.py`). $\square$

---

## 6. Complete Audit of Bundled `solve.cpp` and All 8 Shards

All 8 shards (`data/results_0.json.gz`–`data/results_7.json.gz`, `solve.cpp` SHA-256 `aa14f498e372c43036e118bde6e0b60bd5b361b2c64b3b5675ae55f81a483e27`) were archived losslessly with deterministic `gzip -9 -n` (`mtime=0`):

| Shard | Raw (B) | Gzip (B) | Raw SHA-256 prefix | Gzip SHA-256 prefix |
|:---|---:|---:|:---|:---|
| `data/results_0.json.gz` | `13500` | `2489` | `5002f8be71940473…` | `07794821a2e2d552…` |
| `data/results_1.json.gz` | `13559` | `2484` | `84755d6235b69c91…` | `e1328918c1ab9413…` |
| `data/results_2.json.gz` | `13558` | `2503` | `ccff2af3d1b6a85a…` | `0fd142857de7d76a…` |
| `data/results_3.json.gz` | `13549` | `2497` | `83ae38ce948adb7e…` | `207704aa14d8ca9a…` |
| `data/results_4.json.gz` | `13547` | `2492` | `612deb28557f6478…` | `393ddc83dc2e830c…` |
| `data/results_5.json.gz` | `13562` | `2505` | `683f76037cc70ccd…` | `6eb37eeec761a216…` |
| `data/results_6.json.gz` | `13608` | `2538` | `2f5421268ed03147…` | `278b2184f0a2e9c3…` |
| `data/results_7.json.gz` | `13533` | `2520` | `6fb1b7791714b2d1…` | `131106c049bc4f2b…` |

All `32` grid points (`160` phase rows) satisfy `solve.cpp`'s internal arithmetic exactly (`max_ex_err = 1.00e-09`, `max_se_err = 4.60e-12`, `max_d10_err = 5.00e-10`, `max_d1w_err = 7.00e-11`, `0` `ground_state` mismatches). However, **six concrete bugs/limitations** invalidate the sweep as evidence for or against the ferromagnetic Fermi liquid pocket:

1. **Bug 1 — Catastrophic Jastrow attractive well (Theorem 4):** Across all 160 phase runs (using each phase's exact cutoff $r_c = \frac{1}{2}\min(L_x, L_y)$), `r_peak/rc` lies in `[0.128, 0.214]`, generating huge attractive pair wells that collapse homogeneous `FL` electrons into a high-density droplet (in direct reproduction diagnostics at $(d, r_s) = (55, 49)$, mean pair distance $\langle r_{ij}\rangle$ shrinks from `252.5` to `70.2 a_B` under VMC while $\langle e_{\mathrm{kin}}\rangle$ turns unphysically negative `-0.051` to `-0.291 Ry/e` during the non-equilibrated transient and `V/N` climbs from `0.016` to `0.654 Ry/e`):

| Phase | $r_{\mathrm{peak}}/r_c$ | $\max(-u)$ | $\max e^{2\max(-u)}$ | `vmc_E` range (Ry/e) | `dmc_tau1_E` range (Ry/e) | `tau1_acc` range | `tau2_acc` range |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FL_zeta0.00` | `[0.178, 0.181]` | `[5.39, 9.01]` | `6.70e+07` | `[-0.0737, -0.0628]` | `[+0.6374, +1.2576]` | `[0.382, 0.578]` | `[0.651, 0.820]` |
| `FL_zeta0.50` | `[0.178, 0.181]` | `[5.39, 9.01]` | `6.72e+07` | `[-0.0746, -0.0621]` | `[+0.4864, +1.0134]` | `[0.487, 0.645]` | `[0.705, 0.857]` |
| `FL_zeta1.00` | `[0.193, 0.214]` | `[2.18, 4.57]` | `9.39e+03` | `[-0.0606, -0.0436]` | `[+0.3594, +0.8680]` | `[0.637, 0.777]` | `[0.821, 0.948]` |
| `WC_FM` | `[0.135, 0.178]` | `[1.17, 2.57]` | `1.70e+02` | `[-0.0675, -0.0408]` | `[-0.0678, -0.0405]` | `[0.994, 0.995]` | `[0.998, 0.998]` |
| `WC_sAFM` | `[0.128, 0.166]` | `[2.69, 6.07]` | `1.88e+05` | `[-0.0674, -0.0407]` | `[-0.0677, +0.0199]` | `[0.496, 0.995]` | `[0.964, 0.998]` |

2. **Bug 2 — Rigorous lower-bound violations and 5 `WC_sAFM` DMC blowups falsely tagged `ground_state`:**
   - Under VMC, **`48/96` FL rows** (`25/32` `FL_zeta0.00`, `23/32` `FL_zeta0.50`, `0/32` `FL_zeta1.00`) strictly **violate Theorem 2's static lower bound** $e_{\mathrm{LN}}(d, r_s)$ (owing to un-equilibrated transient sampling of the negative Jastrow Laplacian region).
   - Under DMC, all **`96/96` FL rows** explode to `+0.3594..+1.2576 Ry/e` (`tau1`) with acceptance rates `0.382–0.777` (far below the intended `>98%` short-time regime).
   - On `WC_sAFM`, the weaker Gaussian confinement fails to hold opposite-spin stripes against the $\max(-u) \le 6.07$ unlike-spin Jastrow well at **5/32 high-$r_s$ points**, producing `tau1` spikes, crashed acceptance, and bogus linear $\tau \to 0$ extrapolated energies $2E(\tau/2) - E(\tau)$ that all **violate Theorem 2** and are falsely assigned `ground_state = WC_sAFM`:

| $(d/a_B, r_s)$ | `vmc_E` | `dmc_tau1_E` (`acc`) | `dmc_tau2_E` (`acc`) | `dmc_extrap_E` ($\pm$ SE) | $e_{\mathrm{LN}}$ | Violation (mRy/e) |
|:---:|---:|---:|---:|---:|---:|---:|
| `(55, 40)` | `-0.048997` | `+0.019890` (`0.547`) | `-0.042139` (`0.971`) | `-0.104168 ± 0.00341` | `-0.055549` | **`-48.62`** |
| `(58, 43)` | `-0.045918` | `-0.024554` (`0.892`) | `-0.045207` (`0.997`) | `-0.065860 ± 0.00201` | `-0.051674` | **`-14.19`** |
| `(65, 46)` | `-0.043123` | `-0.020460` (`0.888`) | `-0.042263` (`0.997`) | `-0.064065 ± 0.00217` | `-0.048304` | **`-15.76`** |
| `(58, 49)` | `-0.040777` | `+0.006761` (`0.496`) | `-0.032344` (`0.964`) | `-0.071448 ± 0.00274` | `-0.045346` | **`-26.10`** |
| `(62, 49)` | `-0.040745` | `+0.004252` (`0.597`) | `-0.039494` (`0.997`) | `-0.083240 ± 0.00224` | `-0.045346` | **`-37.89`** |

   - Across the remaining **27/32 clean WC points** (`tau1_acc > 0.99`), `WC_FM < WC_sAFM` at `23/27` points with mean difference `-0.0878 mRy/e` (range `[-0.2611, +0.0832] mRy/e`). Because `gamma_wc` is unconverged, $N = 56$ is a single finite cell, and residual Jastrow wells differ between `WC_FM` and `WC_sAFM`, this 0.09 mRy/e splitting is **not** a thermodynamic determination of WC magnetic order.

3. **Bug 3 — Un-converged `gamma_wc`:** `gamma_wc == 7.65` on **all `64/64` WC runs** (starting from `12.0`, stepping `-3.0` on pass 0 and `-1.35` on pass 1, hitting the 2-pass cap without convergence). (`b_ud` is properly skipped during optimization when $N_\downarrow = 0$ via `if (sys.Nup > 0 && sys.Ndn > 0)` at `solve.cpp:854-857`, and is merely serialized at its default `1.2 / sqrt(rs)`.)
4. **Bug 4 — Bogus potential crossover self-check:** `solve.cpp` prints `potential_crossover_rel_diff_2pct = 0.04566619324` by comparing `eval_vshort_exact(0.84*60, 60)` against `eval_total_exact(0.86*60, 60)` (two different radii!). The genuine $r = 0.85d$ series mismatch is $3.13 \times 10^{-7}$ (Theorem 1).
5. **Bug 5 — Missing between-twist / between-chain variance:** `quad_err` computes $\sqrt{\sum_c \sigma_c^2} / n_{\mathrm{chains}}$, omitting twist-to-twist dispersion (for FL) and chain-to-chain runaway variance (for WC — which is why the 5 blown-up `WC_sAFM` points still report misleadingly small error bars of `0.0020–0.0034 Ry/e`).
6. **Bug 6 — Methodological omissions relative to `PC-004936`:** Single supercell $N = 56$ (no thermodynamic extrapolation; Valenti et al. [1] used $N = 120$ at $d = 60$ specifically to reduce finite-size effects); no backflow correlations (known from Kwon, Ceperley, and Martin [8] and Drummond and Needs [3] to be essential at sub-mRy accuracy); only $\zeta \in \{0, 0.5, 1\}$ and two crystal orders (`WC_FM`, `WC_sAFM`), omitting 120°/chiral spin orders and Spivak–Kivelson [9] microemulsion/stripe phases; non-portable `std::shuffle` in DMC population control.

*(Note: Direct finite-difference checks of `solve.cpp`'s `eval_walker` confirmed that the analytical gradient of $\log|\Psi|$ matches to $9.6 \times 10^{-10}$, the Jastrow Laplacian `lap_u` and `gu2` match finite differences, and the complex fixed-phase local kinetic energy $-\mathrm{Re}(\nabla^2 D/D)$ properly contains the fixed-phase potential $+|\nabla\phi|^2$. The collapse is caused specifically by the multiplicative Jastrow cutoff of Theorem 4 combined with short VMC equilibration and large `tau1`.)*

---

## 7. Verified Literature Benchmarks and What Remains Open

| Study | Method & Interaction | Key Verified Result |
|:---|:---|:---|
| Valenti et al. (2025) [1] | Fixed-node/phase DMC (`QMCPACK`, SJB, $N=56$ and $120$ at $d=60$, 25 Halton twists), exact dual-gate | Critical gate distance $d_c \approx 29\,a_B$; reentrant WC→FL at low density for $d \ge 30$; preliminary evidence for FM FL in $55 \lesssim d \lesssim 65$ competing closely with sAFM WC. |
| Lee, Prokof'ev, Chubukov (2026) [2] | Diagrammatic MC, step-cutoff $U(q) = U_0\Theta(q^* - q)$, no WC | Beyond-MF Stoner FM instability survives for $q^* \le 1.3 k_F$ (first-order, narrow second-order window near $1.3 k_F$; $\lambda_{c1} \approx 3$ for $q^* \le k_F$) and vanishes for $q^* \ge 1.5 k_F$. |
| Drummond & Needs (2009) [3] | Fixed-node/phase DMC (SJB), unscreened $2/r$ | PM fluid → AFM triangular WC at $r_s = 31(1)$, → FM crystal at $r_s = 38(5)$; fully spin-polarized fluid never stable. |
| Smith et al. (2024) [4] | Unified variational approach (neural quantum states), unscreened $2/r$ | Cited in [1] as finding a larger melting $r_s$ than SJB DMC (outside scope of [1]). |
| **This work** | Exact 3D-slab analysis, 80-dps `arb`, 8-shard audit | Exact potential duality & tails (Thm 1); 0.39%–0.44%-gap global lower bound $e_{\mathrm{LN}}$ (Thm 2); $d_c^{\mathrm{HF}} = 1\,a_B$ & $q^*/k_F \in [0.30, 0.99]$ (Thm 3); exact Jastrow collapse proof & $C^2$ monotone fix (Thm 4); full audit of 160 rows. |

**Still open (`PC-004936`):** Whether a homogeneous, fully polarized ($\zeta = 1$) Fermi liquid is the true thermodynamic ground state over any finite region of $55 \le d/a_B \le 65$ remains **open**. Resolving it requires a corrected monotone-$C^2$ (or Drummond–Towler–Needs [14]) Jastrow factor, optimized Slater–Jastrow–Backflow (or neural/variational) wavefunctions, rigorous time-step control with acceptance $>98\%$ and full between-twist variance, thermodynamic extrapolation beyond $N = 56$–$120$, and direct competition against partially polarized liquids ($0 < \zeta < 1$), non-collinear WC magnetic orders, and microemulsion/intermediate phases [9].

---

## 8. Verified References

1. A. Valenti, V. Calvera, Y. Yang, M. A. Morales, S. A. Kivelson, I. Esterlis, and S. Zhang, *Critical Gate Distance for Wigner Crystallization in the Two-Dimensional Electron Gas*, *Phys. Rev. Lett.* **135**, 166501 (2025), [`doi:10.1103/2qgp-v27h`](https://doi.org/10.1103/2qgp-v27h), [`arXiv:2501.16430`](https://arxiv.org/abs/2501.16430).
2. Y.-C. Lee, N. V. Prokof'ev, and A. V. Chubukov, *Stoner transitions beyond mean field in two-dimensional electronic systems: A diagrammatic Monte Carlo study*, *Phys. Rev. B* **114**, 295123 (2026), [`doi:10.1103/ttcb-7bh3`](https://doi.org/10.1103/ttcb-7bh3), [`arXiv:2607.13675`](https://arxiv.org/abs/2607.13675).
3. N. D. Drummond and R. J. Needs, *Phase Diagram of the Low-Density Two-Dimensional Homogeneous Electron Gas*, *Phys. Rev. Lett.* **102**, 126402 (2009), [`doi:10.1103/physrevlett.102.126402`](https://doi.org/10.1103/physrevlett.102.126402), [`arXiv:1002.2101`](https://arxiv.org/abs/1002.2101).
4. C. Smith, Y. Chen, R. Levy, Y. Yang, M. A. Morales, and S. Zhang, *Unified Variational Approach Description of Ground-State Phases of the Two-Dimensional Electron Gas*, *Phys. Rev. Lett.* **133**, 266504 (2024), [`doi:10.1103/physrevlett.133.266504`](https://doi.org/10.1103/physrevlett.133.266504).
5. B. Tanatar and D. M. Ceperley, *Ground state of the two-dimensional electron gas*, *Phys. Rev. B* **39**, 5005–5016 (1989), [`doi:10.1103/physrevb.39.5005`](https://doi.org/10.1103/physrevb.39.5005).
6. C. Attaccalite, S. Moroni, P. Gori-Giorgi, and G. B. Bachelet, *Correlation Energy and Spin Polarization in the 2D Electron Gas*, *Phys. Rev. Lett.* **88**, 256601 (2002), [`doi:10.1103/physrevlett.88.256601`](https://doi.org/10.1103/physrevlett.88.256601).
7. F. Rapisarda and G. Senatore, *Diffusion Monte Carlo Study of Electrons in Two-dimensional Layers*, *Aust. J. Phys.* **49**, 161–182 (1996), [`doi:10.1071/ph960161`](https://doi.org/10.1071/ph960161).
8. Y. Kwon, D. M. Ceperley, and R. M. Martin, *Effects of three-body and backflow correlations in the two-dimensional electron gas*, *Phys. Rev. B* **48**, 12037–12046 (1993), [`doi:10.1103/physrevb.48.12037`](https://doi.org/10.1103/physrevb.48.12037).
9. B. Spivak and S. A. Kivelson, *Phases intermediate between a two-dimensional electron liquid and Wigner crystal*, *Phys. Rev. B* **70**, 155114 (2004), [`doi:10.1103/physrevb.70.155114`](https://doi.org/10.1103/physrevb.70.155114).
10. E. H. Lieb and H. Narnhofer, *The thermodynamic limit for jellium*, *J. Stat. Phys.* **12**, 291–310 (1975), [`doi:10.1007/bf01012066`](https://doi.org/10.1007/bf01012066) (erratum *J. Stat. Phys.* **14**, 465 (1976), [`doi:10.1007/bf01040705`](https://doi.org/10.1007/bf01040705)).
11. Z. M. Raines and A. V. Chubukov, *Two-dimensional Stoner transitions beyond mean field*, *Phys. Rev. B* **110**, 235433 (2024), [`doi:10.1103/physrevb.110.235433`](https://doi.org/10.1103/physrevb.110.235433).
12. L. Bonsall and A. A. Maradudin, *Some static and dynamical properties of a two-dimensional Wigner crystal*, *Phys. Rev. B* **15**, 1959–1973 (1977), [`doi:10.1103/physrevb.15.1959`](https://doi.org/10.1103/physrevb.15.1959).
13. H. L. Montgomery, *Minimal theta functions*, *Glasgow Math. J.* **30**, 75–85 (1988), [`doi:10.1017/s0017089500007047`](https://doi.org/10.1017/s0017089500007047).
14. N. D. Drummond, M. D. Towler, and R. J. Needs, *Jastrow correlation factor for atoms, molecules, and solids*, *Phys. Rev. B* **70**, 235119 (2004), [`doi:10.1103/physrevb.70.235119`](https://doi.org/10.1103/physrevb.70.235119).
15. C. J. Umrigar, M. P. Nightingale, and K. J. Runge, *A diffusion Monte Carlo algorithm with very small time-step error*, *J. Chem. Phys.* **99**, 2865–2890 (1993), [`doi:10.1063/1.465195`](https://doi.org/10.1063/1.465195).
