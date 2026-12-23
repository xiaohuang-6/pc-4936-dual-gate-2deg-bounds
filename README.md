# PC-004936: Ground-State Stability of a Ferromagnetic Fermi Liquid in the Dual-Gated 2DEG

This repository presents a **partial result** toward [`PC-004936`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-004936) (*Ground-state stability of a ferromagnetic Fermi liquid in the dual-gated two-dimensional electron gas*). The open problem itself remains **open**.

## Contents

- [`proof.md`](proof.md) — Self-contained proofs of **Theorems 1–4**, complete transparent audit of the 8 bundled `solve.cpp` simulation shards (documenting 6 concrete bugs/limitations, notably a catastrophic multiplicative Jastrow cutoff sign-reversal that invalidates all 96 FL DMC rows and 5 `WC_sAFM` rows), certified 80-digit `arb` tables of Madelung energies, Lieb–Narnhofer lower bounds, harmonic WC zero-point energies, exact dual-gate Hartree–Fock curves, and verified references.
- [`solve.cpp`](solve.cpp) — Verbatim C++17+OpenMP source from the original 8-shard numerical sweep (bundled for full audit transparency; see `proof.md` §6 for the Jastrow cutoff and statistical bugs).
- [`data/`](data/) — Lossless deterministic `gzip -9 -n` (`mtime=0`) archive of all 8 raw simulation shards (`results_0.json.gz`–`results_7.json.gz`, `108,416` B raw → `20,028` B compressed) plus [`data/manifest.json`](data/manifest.json) with SHA-256 digests.
- [`candidate.json`](candidate.json) — Structured machine-readable summary of claims, theorems, exact intervals, audit findings, and verified literature.
- [`verify.py`](verify.py) / [`verify.sh`](verify.sh) — Standalone deterministic verifier (`numpy`, `sympy`, 80-dps `python-flint` `arb`, zero network calls, zero C++ build required): verifies all SHA-256s, audits all 160 rows, verifies Theorems 1–4, runs 12 fail-closed tamper tests, and enforces hygiene/privacy checks (skipping `.git/` and `trace/`).
- [`check_output.txt`](check_output.txt) — Exact byte-identical stdout of `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`.
- [`log.md`](log.md) — Concise work log.

## Headline Results

1. **Theorem 1 (Dual-Gate Potential Duality & Tail Bounds):** Exact 3D slab Green's function ODE verification recovering `v_d(q) = 4 pi tanh(qd)/q`, image/Bessel series duality (`< 1.04e-19` agreement under Euler tail acceleration), self-image `-ln(2)/d`, background `-2d/rs^2`, complete monotonicity, and certified truncation bounds (pinpointing `solve.cpp`'s `r = 0.85d` mismatch at `3.13e-7` vs its bogus `0.84d` vs `0.86d` printout `0.0457`).
2. **Theorem 2 (3D-Ball Lieb–Narnhofer Lower Bound):** Exact slab-adapted uniform 3D-ball charge-smearing lower bound with symmetric $z$-marginal background giving $e_0(d, r_s) \ge -12\sqrt{42}/(35\,r_s)$ (`[2.2219682394, 2.2219682395]`) whenever $d/r_s \ge \sqrt{7/6}$ (all 32/32 grid points) — within `0.174–0.349 mRy/e` (`0.39%–0.44%`) of the certified 80-dps dual-gate triangular Wigner-crystal Madelung energy.
3. **Theorem 3 (Exact Dual-Gate Hartree–Fock & `arXiv:2607.13675` Mapping):** Rigorous global strict convexity in $\zeta$ for all $d/a_B \le 1$ ($d_c^{\mathrm{HF}} = 1\,a_B$), certified 80-dps 1st-order FM and 2nd-order Stoner transition curves converging to $3\pi/(8(2-\sqrt{2}))$ and $\pi/\sqrt{2}$, and pocket mapping $1/(dk_F) \in [0.3045, 0.6300]$, $\pi/(2dk_F) \in [0.4784, 0.9896]$ inside `arXiv:2607.13675`'s $q^* \le 1.3 k_F$ window.
4. **Theorem 4 (Jastrow Sign-Reversal Collapse Proof & Monotone $C^2$ Fix):** Exact cubic factorization proving `solve.cpp`'s multiplicative Padé–Hermite Jastrow is strictly attractive on $(x_*(\beta)r_c, r_c)$ with $x_*(\beta) \le (1+\sqrt{33})/16$ (`78.6%–87.2%` of $[0, r_c]$ across all 160 runs including $c_2, c_3$, $\max(-u) = 9.01$, $e^{2\max(-u)}$ up to `6.72e+07`), explaining why `48/96` FL VMC rows and `5/32` `WC_sAFM` extrapolated DMC rows violate Theorem 2 — plus an elementary closed-form $C^2$ monotone replacement with zero attractive region.

## Reproduction

Requires Python 3 with `numpy`, `sympy`, and `python-flint`. Run:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh | diff -u check_output.txt -
```

Expected: exit code `0`, empty diff, runtime ~`36 s`.

## License

Text and data: CC BY 4.0. Code (`verify.py`, `verify.sh`, `solve.cpp`): Apache-2.0.
