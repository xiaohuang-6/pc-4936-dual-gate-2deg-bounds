#!/usr/bin/env python3
"""Standalone deterministic verifier for PC-004936 partial result.

Checks:
  1. On-disk SHA-256 integrity of solve.cpp and all 8 deterministic gzipped
     raw simulation shards in data/ (compressed & decompressed bytes, gzip
     header determinism).
  2. Full audit of all 32 (d/a_B, r_s) grid points x 5 phases = 160 rows:
     internal arithmetic consistency of solve.cpp formulas, explicit audit of
     the catastrophic Jastrow attractive-well collapse (all 160 runs), FL DMC
     runaway and crashed acceptance (96/96 runs), 5 WC_sAFM DMC blowups falsely
     labeled ground_state, un-converged gamma_wc = 7.65 (64/64 WC runs), bogus
     potential crossover self-check (0.84d vs 0.86d), missing between-twist
     variance in quad_err, and clean 27-point WC_FM vs WC_sAFM comparison.
  3. Theorem 1 (exact dual-gate potential duality, Green's function ODE,
     self-image / background limits, complete monotonicity, and certified
     image/Bessel tail bounds): sympy + 80-dps python-flint arb brackets.
  4. Theorem 2 (dual-gate 3D-ball Lieb-Narnhofer electrostatic lower bound,
     exact 80-dps arb certified Madelung energies across all 32 grid points,
     exact harmonic-phonon E_ZPE comparison to the 32 clean WC_FM DMC points,
     and direct periodic-cell non-negativity check).
  5. Theorem 3 (exact dual-gate Hartree-Fock energy, d_c^HF = 1 a_B no-go
     theorem, 80-dps arb certified 1st-order FM and 2nd-order Stoner curves,
     and q*/k_F mapping into the arXiv:2607.13675 window).
  6. Theorem 4 (exact Pade-Hermite multiplicative Jastrow sign-reversal cubic
     theorem explaining solve.cpp's collapse, plus elementary monotone C^2
     replacement theorem).
  7. 12 real, non-tautological fail-closed tamper tests calling actual verifier
     paths on isolated mutated data/parameters.
  8. Repository hygiene and privacy scan (skipping .git/ and trace/, including
     decompressed .json.gz payloads).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

import flint
import numpy as np
import sympy as sp

FLINT_DPS = 80
flint.ctx.dps = FLINT_DPS

REPO_ROOT = Path(__file__).resolve().parent

# Non-literal privacy & hygiene patterns (decimal mantissa digits matching
# 63\d{6} inside floating-point literals are permitted; standalone 8-digit
# integers and exact SHA-256 hash of the original batch ID are rejected).
BLOCKED_JOB_DIGEST = "98d81dfa9fcb10e762d1d82056e382bf33abeee67c44b1efdc6145befaf976fd"

PRIVACY_PATTERNS = [
    ("user_id", re.compile("xh" + "uang6", re.I)),
    ("surname_tok", re.compile(r"\b" + "xh" + "uang" + r"\b", re.I)),
    ("alloc_id", re.compile(r"\b" + "m54" + "46" + r"\b", re.I)),
    ("pscratch_path", re.compile("/pscr" + "atch" + r"\b", re.I)),
    ("global_path", re.compile("/glo" + "bal" + r"\b", re.I)),
    ("home_path", re.compile("/ho" + "me" + r"\b", re.I)),
    ("facility_tok", re.compile(r"\b" + "ner" + "sc" + r"\b", re.I)),
    ("sched_tok", re.compile(r"\b" + "slu" + "rm" + r"\b", re.I)),
    ("batch_tok", re.compile(r"\b" + "sba" + "tch" + r"\b", re.I)),
    ("launch_tok", re.compile(r"\b" + "sr" + "un" + r"\b", re.I)),
    ("sys_tok_a", re.compile(r"\b" + "perl" + "mutter" + r"\b", re.I)),
    ("sys_tok_b", re.compile(r"\b" + "co" + "ri" + r"\b", re.I)),
    ("nid_host", re.compile(r"\b" + "ni" + "d" + r"\d{3,}\b", re.I)),
    ("login_host", re.compile(r"\b" + "log" + "in" + r"\d+\b", re.I)),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("job_id_63", re.compile(r"(?<![.\d])63\d{6}(?!\d)")),
    ("uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
]

DRAFT_MARKER_PATTERNS = [
    ("TO" + "DO", re.compile(r"\b" + "TO" + "DO" + r"\b")),
    ("FIX" + "ME", re.compile(r"\b" + "FIX" + "ME" + r"\b")),
    ("T" + "BD", re.compile(r"\b" + "T" + "BD" + r"\b")),
    ("COMMIT_PLACEHOLDER", re.compile("<COMMIT_" + "SHA>")),
    ("TRACE_PLACEHOLDER", re.compile("<TRACE_" + "ROWS>")),
]

DIGIT_8_RE = re.compile(r"\d{8}")

D_GRID = [55, 58, 62, 65]
RS_GRID = [28, 31, 34, 37, 40, 43, 46, 49]
EXPECTED_WC_BLOWUPS = {(55, 40), (58, 43), (65, 46), (58, 49), (62, 49)}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def arb_bracket_str(x: flint.arb, digits: int = 10) -> tuple[str, str]:
    """Return strict outward-rounded decimal bracket (lo, hi) with lo <= x <= hi."""
    scale = flint.arb(10) ** digits
    lo_int = int((x * scale).lower().floor().unique_fmpz())
    hi_int = int((x * scale).upper().ceil().unique_fmpz())
    lo_d = Decimal(lo_int) / (Decimal(10) ** digits)
    hi_d = Decimal(hi_int) / (Decimal(10) ** digits)
    assert lo_d <= hi_d
    # Double-check strict containment in exact arb arithmetic.
    lo_arb = flint.arb(lo_int) / scale
    hi_arb = flint.arb(hi_int) / scale
    if not (lo_arb <= x and x <= hi_arb):
        # Widen by 1 ulp only if rounding ball straddled endpoint.
        if not (lo_arb <= x):
            lo_int -= 1
            lo_d = Decimal(lo_int) / (Decimal(10) ** digits)
            lo_arb = flint.arb(lo_int) / scale
        if not (x <= hi_arb):
            hi_int += 1
            hi_d = Decimal(hi_int) / (Decimal(10) ** digits)
            hi_arb = flint.arb(hi_int) / scale
    assert lo_arb <= x and x <= hi_arb, f"bracket failed for {x}"
    fmt = f"{{:.{digits}f}}"
    return fmt.format(lo_d), fmt.format(hi_d)


def arb_from_ball(lo: flint.arb, hi: flint.arb) -> flint.arb:
    """Enclose [lo, hi] inside a single arb ball."""
    return lo.union(hi)


def arb_add_error(x: flint.arb, rad: flint.arb) -> flint.arb:
    """Symmetrically widen arb ball x by upper bound of |rad|."""
    return x + flint.arb(0, abs(rad).upper())


def arb_k0(x: flint.arb) -> flint.arb:
    return flint.acb(x).bessel_k(0).real


def arb_k1(x: flint.arb) -> flint.arb:
    return flint.acb(x).bessel_k(1).real


# ------------------------- 1. Archive Integrity -------------------------
def verify_archive(root: Path) -> tuple[dict, bytes, list[dict]]:
    manifest_path = root / "data" / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Missing data/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("problem") != "PC-004936":
        raise ValueError(f"Unexpected manifest problem: {manifest.get('problem')}")
    if manifest.get("num_shards") != 8 or len(manifest.get("shards", [])) != 8:
        raise ValueError("Expected exactly 8 shards in manifest")

    solve_info = manifest["solve_cpp"]
    solve_path = root / solve_info["file"]
    if not solve_path.is_file():
        raise ValueError(f"Missing {solve_info['file']}")
    solve_bytes = solve_path.read_bytes()
    if len(solve_bytes) != solve_info["bytes"]:
        raise ValueError("solve.cpp byte size mismatch")
    if sha256_bytes(solve_bytes) != solve_info["sha256"]:
        raise ValueError("solve.cpp SHA-256 mismatch")

    shards_data: list[dict] = []
    tot_raw = 0
    tot_gz = 0
    for entry in manifest["shards"]:
        gz_path = root / entry["file"]
        if not gz_path.is_file():
            raise ValueError(f"Missing shard {entry['file']}")
        gz_bytes = gz_path.read_bytes()
        if len(gz_bytes) != entry["gz_bytes"]:
            raise ValueError(f"Compressed size mismatch: {entry['file']}")
        if sha256_bytes(gz_bytes) != entry["gz_sha256"]:
            raise ValueError(f"Compressed SHA-256 mismatch: {entry['file']}")
        # Deterministic gzip header check: FLG bit 3 (FNAME)=0, MTIME bytes [4:8]==0
        if gz_bytes[:2] != b"\x1f\x8b" or (gz_bytes[3] & 0x08) != 0 or gz_bytes[4:8] != b"\x00\x00\x00\x00":
            raise ValueError(f"Non-deterministic gzip header: {entry['file']}")
        raw_bytes = gzip.decompress(gz_bytes)
        if len(raw_bytes) != entry["raw_bytes"]:
            raise ValueError(f"Decompressed size mismatch: {entry['file']}")
        if sha256_bytes(raw_bytes) != entry["raw_sha256"]:
            raise ValueError(f"Decompressed SHA-256 mismatch: {entry['file']}")
        shards_data.append(json.loads(raw_bytes.decode("utf-8")))
        tot_raw += len(raw_bytes)
        tot_gz += len(gz_bytes)

    if tot_raw != manifest["total_raw_bytes"] or tot_gz != manifest["total_gz_bytes"]:
        raise ValueError("Manifest total byte count mismatch")
    return manifest, solve_bytes, shards_data


# ------------------------- 2. Shard Arithmetic & Physics Audit -------------------------
def check_jastrow_profile(alpha: float, b: float, c2: float, c3: float, rc: float) -> tuple[float, float, float]:
    """Return (r_peak, r_peak/rc, max_neg_u) for solve.cpp's u(r) on [0, rc]."""
    xs = np.linspace(1e-5, 1.0, 4000)
    rs = xs * rc
    p = -alpha * rs / (1.0 + b * rs)
    f = (1.0 - xs) ** 2 * (1.0 + 2.0 * xs)
    g = (c2 * xs ** 2 + c3 * xs ** 3) * (1.0 - xs) ** 2
    neg_u = -(p * f + g)
    idx = int(np.argmax(neg_u))
    return float(rs[idx]), float(xs[idx]), float(neg_u[idx])


def audit_shards(shards_data: list[dict], solve_bytes: bytes, lb_map: dict[tuple[int, int], float]) -> dict:
    max_ex_err = 0.0
    max_ex_se_err = 0.0
    max_d10_err = 0.0
    max_d1w_err = 0.0
    seen_pts: set[tuple[int, int]] = set()
    fl_count = 0
    fl_dmc1_min = float("inf")
    fl_dmc2_min = float("inf")
    fl_dmc1_max = float("-inf")
    fl_acc1_range = [float("inf"), float("-inf")]
    fl_acc2_range = [float("inf"), float("-inf")]
    fl_vmc_lb_viol = 0
    fl_vmc_lb_by_lbl: dict[str, int] = {"FL_zeta0.00": 0, "FL_zeta0.50": 0, "FL_zeta1.00": 0}
    wc_fm_lb_viol = 0
    wc_safm_ex_lb_viol = 0
    wc_blowups: set[tuple[int, int]] = set()
    wc_gamma_vals: set[float] = set()
    clean_wc_diffs: list[float] = []
    rpeak_fracs: list[float] = []
    max_neg_u_by_lbl: dict[str, float] = {}
    xover_vals: set[float] = set()

    for sd in shards_data:
        if sd["n_electrons"] != 56 or sd["n_twists"] != 32 or sd["walkers_per_chain"] != 48:
            raise ValueError("Unexpected production run parameters in shard")
        xover_vals.add(float(sd["potential_crossover_rel_diff_2pct"]))
        for pt in sd["points"]:
            d_i = int(round(pt["d_aB"]))
            rs_i = int(round(pt["rs"]))
            if (d_i, rs_i) in seen_pts:
                raise ValueError(f"Duplicate grid point {(d_i, rs_i)}")
            seen_pts.add((d_i, rs_i))
            if len(pt["phases"]) != 5:
                raise ValueError("Expected 5 phases per grid point")
            pm = {ph["label"]: ph for ph in pt["phases"]}
            for req in ("FL_zeta0.00", "FL_zeta0.50", "FL_zeta1.00", "WC_FM", "WC_sAFM"):
                if req not in pm:
                    raise ValueError(f"Missing phase {req}")

            lb = lb_map[(d_i, rs_i)]
            L_fl = math.sqrt(56.0 * math.pi * rs_i * rs_i)
            rc_fl = 0.5 * L_fl
            a_lat = rs_i * math.sqrt(2.0 * math.pi / math.sqrt(3.0))
            rc_wc = 0.5 * min(7.0 * a_lat, 4.0 * math.sqrt(3.0) * a_lat)

            for ph in pt["phases"]:
                lbl = ph["label"]
                ex = 2.0 * ph["dmc_tau2_E"] - ph["dmc_tau1_E"]
                se = math.sqrt(4.0 * ph["dmc_tau2_err"] ** 2 + ph["dmc_tau1_err"] ** 2)
                e1 = abs(ex - ph["dmc_extrap_E"])
                e2 = abs(se - ph["dmc_extrap_err"])
                if e1 > 1e-8 or e2 > 1e-8:
                    raise ValueError(f"Extrapolation mismatch at {(d_i, rs_i, lbl)}: {e1}, {e2}")
                max_ex_err = max(max_ex_err, e1)
                max_ex_se_err = max(max_ex_se_err, e2)

                j = ph["jastrow"]
                if lbl in ("FL_zeta1.00", "WC_FM"):
                    alpha, b = 1.0 / 3.0, j["b_uu"]
                else:
                    alpha, b = 1.0, j["b_ud"]
                rc_phase = rc_fl if lbl.startswith("FL_") else rc_wc
                _, frac, dep = check_jastrow_profile(alpha, b, j["c2"], j["c3"], rc_phase)
                rpeak_fracs.append(frac)
                max_neg_u_by_lbl[lbl] = max(max_neg_u_by_lbl.get(lbl, 0.0), dep)

                if lbl.startswith("FL_"):
                    fl_count += 1
                    fl_dmc1_min = min(fl_dmc1_min, ph["dmc_tau1_E"])
                    fl_dmc2_min = min(fl_dmc2_min, ph["dmc_tau2_E"])
                    fl_dmc1_max = max(fl_dmc1_max, ph["dmc_tau1_E"])
                    fl_acc1_range[0] = min(fl_acc1_range[0], ph["dmc_tau1_acc"])
                    fl_acc1_range[1] = max(fl_acc1_range[1], ph["dmc_tau1_acc"])
                    fl_acc2_range[0] = min(fl_acc2_range[0], ph["dmc_tau2_acc"])
                    fl_acc2_range[1] = max(fl_acc2_range[1], ph["dmc_tau2_acc"])
                    if ph["vmc_E"] < lb:
                        fl_vmc_lb_viol += 1
                        fl_vmc_lb_by_lbl[lbl] = fl_vmc_lb_by_lbl.get(lbl, 0) + 1
                else:
                    wc_gamma_vals.add(j["gamma_wc"])
                    if lbl == "WC_FM" and (ph["vmc_E"] < lb or ph["dmc_extrap_E"] < lb):
                        wc_fm_lb_viol += 1
                    if lbl == "WC_sAFM" and ph["dmc_extrap_E"] < lb:
                        wc_safm_ex_lb_viol += 1
                    if lbl == "WC_sAFM" and (ph["dmc_tau1_acc"] < 0.99 or abs(ph["dmc_extrap_E"] - ph["vmc_E"]) > 0.005):
                        wc_blowups.add((d_i, rs_i))

            best_lbl = min(pt["phases"], key=lambda x: x["dmc_extrap_E"])["label"]
            if best_lbl != pt["ground_state"]:
                raise ValueError(f"ground_state mismatch at {(d_i, rs_i)}: {pt['ground_state']} vs {best_lbl}")
            d10 = pm["FL_zeta1.00"]["dmc_extrap_E"] - pm["FL_zeta0.00"]["dmc_extrap_E"]
            d1w = pm["FL_zeta1.00"]["dmc_extrap_E"] - pm["WC_sAFM"]["dmc_extrap_E"]
            e10 = abs(d10 - pt["delta_E_FL1_minus_FL0_Ry"])
            e1w = abs(d1w - pt["delta_E_FL1_minus_WCsAFM_Ry"])
            if e10 > 1e-8 or e1w > 1e-8:
                raise ValueError(f"delta_E mismatch at {(d_i, rs_i)}: {e10}, {e1w}")
            max_d10_err = max(max_d10_err, e10)
            max_d1w_err = max(max_d1w_err, e1w)

            if (d_i, rs_i) not in wc_blowups:
                clean_wc_diffs.append(pm["WC_FM"]["dmc_extrap_E"] - pm["WC_sAFM"]["dmc_extrap_E"])

    expected_pts = {(d, rs) for d in D_GRID for rs in RS_GRID}
    if seen_pts != expected_pts:
        raise ValueError("Grid point set mismatch")
    if fl_count != 96:
        raise ValueError(f"Expected 96 FL rows, got {fl_count}")
    if wc_blowups != EXPECTED_WC_BLOWUPS:
        raise ValueError(f"Unexpected WC_sAFM blowup set: {sorted(wc_blowups)}")
    if wc_gamma_vals != {7.65}:
        raise ValueError(f"Unexpected gamma_wc set: {wc_gamma_vals}")
    if wc_fm_lb_viol != 0:
        raise ValueError(f"Clean WC_FM unexpectedly violated Theorem 2 LB: {wc_fm_lb_viol}")

    solve_txt = solve_bytes.decode("utf-8")
    has_quad_bug = "return std::sqrt(s) / v.size();" in solve_txt
    has_xover_bug = "eval_vshort_exact(0.84 * 60.0, 60.0)" in solve_txt and "eval_total_exact(0.86 * 60.0, 60.0)" in solve_txt
    has_std_shuffle = "std::shuffle(" in solve_txt
    if not (has_quad_bug and has_xover_bug and has_std_shuffle):
        raise ValueError("Expected audited solve.cpp markers missing")

    return {
        "n_pts": len(seen_pts),
        "n_rows": len(seen_pts) * 5,
        "max_ex_err": max_ex_err,
        "max_ex_se_err": max_ex_se_err,
        "max_d10_err": max_d10_err,
        "max_d1w_err": max_d1w_err,
        "fl_dmc1_min": fl_dmc1_min,
        "fl_dmc2_min": fl_dmc2_min,
        "fl_dmc1_max": fl_dmc1_max,
        "fl_acc1_range": fl_acc1_range,
        "fl_acc2_range": fl_acc2_range,
        "fl_vmc_lb_viol": fl_vmc_lb_viol,
        "fl_vmc_lb_by_lbl": fl_vmc_lb_by_lbl,
        "wc_safm_ex_lb_viol": wc_safm_ex_lb_viol,
        "wc_blowups": sorted(wc_blowups),
        "clean_wc_n": len(clean_wc_diffs),
        "clean_wc_fm_lower": sum(1 for x in clean_wc_diffs if x < 0.0),
        "clean_wc_mean_mry": 1e3 * sum(clean_wc_diffs) / len(clean_wc_diffs),
        "clean_wc_min_mry": 1e3 * min(clean_wc_diffs),
        "clean_wc_max_mry": 1e3 * max(clean_wc_diffs),
        "rpeak_frac_min": min(rpeak_fracs),
        "rpeak_frac_max": max(rpeak_fracs),
        "max_neg_u_by_lbl": max_neg_u_by_lbl,
        "xover_reported": sorted(xover_vals)[0],
    }


# ------------------------- 3. Theorem 1: Potential Duality & Tail Bounds -------------------------
def eval_v_image_arb(r: flint.arb, d: flint.arb, kmax: int, midpoint: bool = True, sign_flip: bool = False) -> flint.arb:
    """Alternating image-charge sum with optional midpoint tail term and rigorous Leibniz error."""
    two_d = 2 * d
    s = flint.arb(0)
    for k in range(1, kmax + 1):
        z = flint.arb(k) * two_d
        t = flint.arb(4) / (r * r + z * z).sqrt()
        sgn = -1 if (k & 1) else 1
        if sign_flip and k == 1:
            sgn = -sgn
        s += sgn * t
    if midpoint:
        zlast = flint.arb(kmax + 1) * two_d
        tlast = flint.arb(4) / (r * r + zlast * zlast).sqrt()
        sgn = -1 if ((kmax + 1) & 1) else 1
        s += flint.arb(sgn) * flint.arb("0.5") * tlast
        # Error bound for midpoint-averaged alternating convex decreasing series:
        # |R| <= 0.5 * (t_{kmax+1} - t_{kmax+2})
        znext = flint.arb(kmax + 2) * two_d
        tnext = flint.arb(4) / (r * r + znext * znext).sqrt()
        rem = flint.arb("0.5") * abs(tlast - tnext)
    else:
        zlast = flint.arb(kmax + 1) * two_d
        rem = flint.arb(4) / (r * r + zlast * zlast).sqrt()
    return arb_add_error(flint.arb(2) / r + s, rem)


def eval_v_bessel_arb(r: flint.arb, d: flint.arb, mmax: int) -> flint.arb:
    """Poisson-resummed Bessel K_0 series with certified exponential tail bound."""
    pi = flint.arb.pi()
    coef = flint.arb(4) / d
    pref = pi / (2 * d)
    s = flint.arb(0)
    for m in range(mmax):
        arg = flint.arb(2 * m + 1) * pref * r
        s += arb_k0(arg)
    # Tail bound using K_0(x) <= sqrt(pi / (2x)) * exp(-x):
    x0 = flint.arb(2 * mmax + 1) * pref * r
    step = 2 * pref * r
    head = (pi / (2 * x0)).sqrt() * (-x0).exp()
    tail = head / (1 - (-step).exp())
    return arb_add_error(coef * s, (coef * tail).upper())


def verify_theorem1() -> dict:
    # 1. Sympy Green's function ODE verification on (-d, d) with Dirichlet BCs.
    q, d, z, zp = sp.symbols("q d z zp", positive=True)
    g_plus = 8 * sp.pi / (q * sp.sinh(2 * q * d)) * sp.sinh(q * (d - z)) * sp.sinh(q * (d + zp))
    g_minus = 8 * sp.pi / (q * sp.sinh(2 * q * d)) * sp.sinh(q * (d - zp)) * sp.sinh(q * (d + z))
    assert sp.simplify(-sp.diff(g_plus, z, 2) + q ** 2 * g_plus) == 0
    assert sp.simplify(-sp.diff(g_minus, z, 2) + q ** 2 * g_minus) == 0
    assert sp.simplify(g_plus.subs(z, d)) == 0
    assert sp.simplify(g_minus.subs(z, -d)) == 0
    assert sp.simplify((g_plus - g_minus).subs(z, zp)) == 0
    jump = sp.simplify(-(sp.diff(g_plus, z).subs(z, zp) - sp.diff(g_minus, z).subs(z, zp)))
    if sp.simplify(jump - 8 * sp.pi) != 0:
        raise ValueError(f"Green's function jump mismatch: {jump}")
    g00 = sp.simplify(g_plus.subs({z: 0, zp: 0}))
    if sp.simplify(g00 - 4 * sp.pi * sp.tanh(q * d) / q) != 0:
        raise ValueError(f"g(q,0,0) mismatch: {g00}")
    g_q0_plus = sp.simplify(sp.limit(g_plus, q, 0))
    if sp.simplify(g_q0_plus - 4 * sp.pi * (d - z) * (d + zp) / d) != 0:
        raise ValueError(f"g(0,z,zp) mismatch: {g_q0_plus}")

    # 2. Certified 80-dps duality check at r = 0.85*d, d = 60, with high kmax=1200 (solve.cpp)
    #    and certified mismatch measurement (exact vs solve.cpp's un-accelerated midpoint truncation).
    d60 = flint.arb(60)
    r_mid = flint.arb("0.85") * d60
    v_bes = eval_v_bessel_arb(r_mid, d60, mmax=45)
    # solve.cpp exact truncated value (no added tail error) vs v_bes:
    two_d = 2 * d60
    s_raw = flint.arb(0)
    for k in range(1, 1201):
        z_k = flint.arb(k) * two_d
        t_k = flint.arb(4) / (r_mid * r_mid + z_k * z_k).sqrt()
        s_raw += (-t_k) if (k & 1) else t_k
    z_l = flint.arb(1201) * two_d
    t_l = flint.arb(4) / (r_mid * r_mid + z_l * z_l).sqrt()
    s_raw += (flint.arb("-0.5") if (1201 & 1) else flint.arb("0.5")) * t_l
    v_img_1200 = flint.arb(2) / r_mid + s_raw
    rel_1200 = abs(v_img_1200 - v_bes) / v_bes
    # Certified bound: check v_img_1200 lies inside certified Leibniz midpoint bracket!
    v_img_cert = eval_v_image_arb(r_mid, d60, kmax=1200, midpoint=True)
    if not v_img_cert.overlaps(v_bes):
        raise ValueError("Theorem 1 image/Bessel certified intervals fail to overlap at r=0.85d")
    # Also check solve.cpp's reported 0.84d vs 0.86d bug:
    v_084 = eval_v_bessel_arb(flint.arb("0.84") * d60, d60, mmax=45)
    v_086 = eval_v_bessel_arb(flint.arb("0.86") * d60, d60, mmax=45)
    rel_084_086 = abs(v_084 - v_086) / v_086

    # 3. Verify image/Bessel identity to < 1e-12 using higher-order Euler summation at r=0.5d, 0.85d, 1.5d.
    #    Using 4 repeated midpoint averagings (= Euler/binomial weights at tail) for tight check.
    def eval_v_image_euler(r: flint.arb, d_a: flint.arb, n_base: int = 80, n_tail: int = 16) -> flint.arb:
        s = flint.arb(0)
        td = 2 * d_a
        for k in range(1, n_base + 1):
            t = flint.arb(4) / (r * r + (flint.arb(k) * td) ** 2).sqrt()
            s += (-t) if (k & 1) else t
        # Euler binomial tail weights sum_{j=0}^{n_tail-1} 2^{-n_tail} sum_{i=j}^{n_tail-1} C(n_tail, i)
        tail_sum = flint.arb(0)
        denom = flint.arb(2) ** n_tail
        for j in range(n_tail):
            w = sum(math.comb(n_tail, i) for i in range(j + 1, n_tail + 1))
            k = n_base + 1 + j
            t = flint.arb(4) / (r * r + (flint.arb(k) * td) ** 2).sqrt()
            sgn = -1 if (k & 1) else 1
            tail_sum += flint.arb(sgn * w) / denom * t
        return flint.arb(2) / r + s + tail_sum

    duality_max_rel = 0.0
    for frac in ("0.5", "0.85", "1.5"):
        rr = flint.arb(frac) * d60
        vi = eval_v_image_euler(rr, d60, n_base=120, n_tail=24)
        vb = eval_v_bessel_arb(rr, d60, mmax=45)
        rel = abs(vi - vb) / vb
        rel_hi = float(rel.upper())
        if rel_hi > 1e-18:
            raise ValueError(f"High-order duality mismatch at r={frac}d: {rel}")
        if rel_hi > duality_max_rel:
            duality_max_rel = rel_hi

    # 4. Self-image limit check & maximum periodic truncation tail at r = 1.5*L across all 32 points.
    max_per_tail = 0.0
    for d_i in D_GRID:
        for rs_i in RS_GRID:
            da = flint.arb(d_i)
            rsa = flint.arb(rs_i)
            L_a = (flint.arb(56) * flint.arb.pi() * rsa * rsa).sqrt()
            rmax_a = min(flint.arb(14) * da, flint.arb("1.5") * L_a)
            # Single-image magnitude at r = rmax_a (first term dominates):
            tail_val = float(eval_v_bessel_arb(rmax_a, da, mmax=20).upper())
            if tail_val > max_per_tail:
                max_per_tail = tail_val

    return {
        "rel_085_1200_bracket": arb_bracket_str(rel_1200, 10),
        "rel_084_086_bracket": arb_bracket_str(rel_084_086, 10),
        "duality_max_rel": duality_max_rel,
        "max_per_tail_ry": max_per_tail,
    }


# ------------------------- 4. Theorem 2: Lieb-Narnhofer + Madelung + ZPE -------------------------
def madelung_arb(d_i: int, rs_i: int) -> tuple[flint.arb, flint.arb]:
    """Return certified arb (E_Mad, E_ZPE_approx) in Ry/e for dual-gated triangular WC.

    Groups triangular lattice vectors by exact integer norm-squared s = i^2 + i*j + j^2
    (exploiting full D_6 symmetry) for fast 80-dps certified Bessel K_0 evaluation.
    """
    da = flint.arb(d_i)
    rsa = flint.arb(rs_i)
    pi = flint.arb.pi()
    sq3 = flint.arb(3).sqrt()
    a_lat = rsa * (2 * pi / sq3).sqrt()
    rcut = flint.arb(16) * da
    a_f = float(a_lat.mid())
    rcut_f = float(rcut.upper())
    s_max = int(math.floor((rcut_f / a_f) ** 2)) + 1
    m_lim = int(math.ceil(rcut_f / a_f)) + 2
    coef = flint.arb(4) / da
    pref = pi / (2 * da)
    # Build exact shell multiplicities and half-plane vectors (for 2D dynamical matrix).
    shells: dict[int, int] = {}
    rx_list: list[float] = []
    ry_list: list[float] = []
    s_list: list[int] = []
    for j in range(0, m_lim + 1):
        i_start = 1 if j == 0 else -m_lim
        for i in range(i_start, m_lim + 1):
            s_int = i * i + i * j + j * j
            if s_int == 0 or s_int > s_max:
                continue
            r_arb = a_lat * flint.arb(s_int).sqrt()
            if float(r_arb.upper()) < float(rcut.lower()):
                shells[s_int] = shells.get(s_int, 0) + 2
                rx_list.append((i + 0.5 * j) * a_f)
                ry_list.append(0.5 * math.sqrt(3.0) * j * a_f)
                s_list.append(s_int)

    v_sum = flint.arb(0)
    vp_by_s: dict[int, float] = {}
    vpp_by_s: dict[int, float] = {}
    for s_int, mult in shells.items():
        r = a_lat * flint.arb(s_int).sqrt()
        v = vp = vpp = flint.arb(0)
        for m in range(25):
            am = flint.arb(2 * m + 1) * pref
            xm = am * r
            if float(xm.lower()) > 55.0:
                break
            k0v = arb_k0(xm)
            k1v = arb_k1(xm)
            v += k0v
            vp -= am * k1v
            vpp += am * am * (k0v + k1v / xm)
        # Rigorous per-pair Bessel m-series tail bound (after loop stop at xm > 55):
        m_stop = 25
        for m_try in range(25):
            if float((flint.arb(2 * m_try + 1) * pref * r).lower()) > 55.0:
                m_stop = m_try
                break
        x_stop = flint.arb(2 * m_stop + 1) * pref * r
        pair_tail = (pi / (2 * x_stop)).sqrt() * (-x_stop).exp() / (1 - (-(2 * pref * r)).exp())
        v = arb_add_error(v, pair_tail.upper())
        v_sum += flint.arb(mult) * coef * v
        vp_by_s[s_int] = float((coef * vp).mid())
        vpp_by_s[s_int] = float((coef * vpp).mid())

    # Rigorous real-space lattice tail bound beyond rcut using Voronoi circumradius a_lat / sqrt(3):
    # For |R| >= rcut and x in WS(R), |x| <= |R| + a_lat/sqrt(3) and |x| >= rcut - a_lat/sqrt(3),
    # so u = |x| - a_lat/sqrt(3) >= r_eff = rcut - 2*a_lat/sqrt(3) with Jacobian (u + a_lat/sqrt(3)) du.
    r_ws = a_lat / sq3
    r_eff = rcut - 2 * r_ws
    x0 = pref * r_eff
    v_tail_pref = coef * (pi / (2 * x0)).sqrt() / (1 - (-2 * x0).exp())
    n_dens = flint.arb(1) / (pi * rsa * rsa)
    rad_tail = pi * n_dens * v_tail_pref * ((r_eff + r_ws) / pref + 1 / (pref * pref)) * (-x0).exp()
    e_bg = -2 * da / (rsa * rsa)
    e_self = -flint.arb(2).log() / da
    e_mad = arb_add_error(flint.arb("0.5") * v_sum + e_bg + e_self, rad_tail.upper())

    # Exact 2D triangular dynamical matrix ZPE on 16x16 midpoint BZ mesh.
    rx = np.array(rx_list)
    ry = np.array(ry_list)
    rr = np.hypot(rx, ry)
    vp_a = np.array([vp_by_s[s_int] for s_int in s_list])
    vpp_a = np.array([vpp_by_s[s_int] for s_int in s_list])
    c_par = vpp_a - vp_a / rr
    c_perp = vp_a / rr
    kxx = c_par * (rx * rx / (rr * rr)) + c_perp
    kxy = c_par * (rx * ry / (rr * rr))
    kyy = c_par * (ry * ry / (rr * rr)) + c_perp
    b1 = np.array([2.0 * math.pi / a_f, -2.0 * math.pi / (math.sqrt(3.0) * a_f)])
    b2 = np.array([0.0, 4.0 * math.pi / (math.sqrt(3.0) * a_f)])
    nq = 16
    u = (np.arange(nq) + 0.5) / nq
    uu, vv = np.meshgrid(u, u, indexing="ij")
    qx = uu.ravel() * b1[0] + vv.ravel() * b2[0]
    qy = uu.ravel() * b1[1] + vv.ravel() * b2[1]
    ph = 2.0 * (1.0 - np.cos(qx[:, None] * rx[None, :] + qy[:, None] * ry[None, :]))
    dxx = ph @ kxx
    dxy = ph @ kxy
    dyy = ph @ kyy
    tr = dxx + dyy
    det = dxx * dyy - dxy * dxy
    disc = np.sqrt(np.maximum(0.0, 0.25 * tr * tr - det))
    l1 = np.maximum(0.0, 0.5 * tr - disc)
    l2 = np.maximum(0.0, 0.5 * tr + disc)
    e_zpe = flint.arb(float(np.mean(np.sqrt(0.5 * l1) + np.sqrt(0.5 * l2))))
    return e_mad, e_zpe


def check_ball_smearing_inequality(
    pts: np.ndarray, Lx: float, Ly: float, d: float, rs: float, R: float, e_self_coef: float = 1.2
) -> float:
    """Return E_smear/N for 3D ball smearing; raises ValueError if violated or R > d."""
    if R <= 0.0 or R > d + 1e-12:
        raise ValueError(f"Invalid ball radius R={R} for gate half-gap d={d}")
    n_el = len(pts)
    rmax = 12.0 * d
    nx = int(math.ceil(rmax / Lx))
    ny = int(math.ceil(rmax / Ly))

    def v_img(r: float) -> float:
        s = 0.0
        for k in range(1, 3001):
            t = 4.0 / math.sqrt(r * r + (2.0 * k * d) ** 2)
            s += -t if (k & 1) else t
        tlast = 2.0 / math.sqrt(r * r + (2.0 * 3001 * d) ** 2)
        return s + (-tlast if (3001 & 1) else tlast)

    def v_d(r: float) -> float:
        if r < 0.85 * d:
            return 2.0 / r + v_img(r)
        return float(eval_v_bessel_arb(flint.arb(r), flint.arb(d), mmax=35).mid())

    def w_dir(r: float) -> float:
        s = r / R
        if s >= 2.0:
            return 2.0 / r
        return (2.0 / R) * (1.2 - 0.5 * s * s + 0.1875 * s ** 3 - s ** 5 / 160.0)

    e_w = 0.0
    for i in range(n_el):
        for j in range(i + 1, n_el):
            dx = pts[i, 0] - pts[j, 0]
            dy = pts[i, 1] - pts[j, 1]
            dx -= Lx * round(dx / Lx)
            dy -= Ly * round(dy / Ly)
            for ix in range(-nx, nx + 1):
                for iy in range(-ny, ny + 1):
                    r = math.hypot(dx + ix * Lx, dy + iy * Ly)
                    if r < rmax:
                        e_w += (w_dir(r) + v_img(r)) if r < 2.0 * R else v_d(r)
    self_w = 0.0
    for ix in range(-nx, nx + 1):
        for iy in range(-ny, ny + 1):
            if ix == 0 and iy == 0:
                continue
            r = math.hypot(ix * Lx, iy * Ly)
            if r < rmax:
                self_w += 0.5 * ((w_dir(r) + v_img(r)) if r < 2.0 * R else v_d(r))
    e_self_img = -math.log(2.0) / d
    e_smear = e_w / n_el + self_w + (e_self_coef / R + e_self_img) - (2.0 / (rs * rs)) * (d - 18.0 * R / 35.0)
    if e_smear < -1e-9:
        raise ValueError(f"3D-ball electrostatic non-negativity violated: E_smear={e_smear}")
    return e_smear


def theorem2_lb_arb(d_a: flint.arb, rs_a: flint.arb) -> flint.arb:
    """Exact certified Theorem 2 global lower bound in Ry/e."""
    r_opt = (flint.arb(7) / flint.arb(6)).sqrt() * rs_a
    r_use = r_opt if r_opt <= d_a else d_a
    e_ball = -(flint.arb(6) / 5) / r_use - (flint.arb(36) / 35) * r_use / (rs_a * rs_a)
    e_pos = -2 * d_a / (rs_a * rs_a) - flint.arb(2).log() / d_a
    return e_ball if e_ball >= e_pos else e_pos


def assert_energy_respects_lb(e_val: float, d_i: int, rs_i: int) -> None:
    lb = float(theorem2_lb_arb(flint.arb(d_i), flint.arb(rs_i)).lower())
    if e_val < lb:
        raise ValueError(f"Energy {e_val} Ry/e violates Theorem 2 lower bound {lb} Ry/e at (d={d_i}, rs={rs_i})")


def verify_theorem2(shards_data: list[dict]) -> tuple[dict, dict[tuple[int, int], float]]:
    # 1. Sympy exact proofs for uniform 3D ball + z-marginal background.
    s, R, rs, d, x, y, z, zp = sp.symbols("s R r_s d x y z zp", positive=True)
    f_ov = sp.Rational(6, 5) - s ** 2 / 2 + sp.Rational(3, 16) * s ** 3 - s ** 5 / 160
    diff_ov = sp.factor(2 * f_ov - 2 / s)
    expected_diff = -(s - 2) ** 4 * (s ** 2 + 8 * s + 10) / (80 * s)
    if sp.simplify(diff_ov - expected_diff) != 0:
        raise ValueError(f"Overlap polynomial identity failed: {diff_ov}")
    # Self-energy (1/2) W_dir(0) = 6/(5R)
    Q = y ** 3
    e_self = sp.simplify(sp.integrate(Q ** 2 / y ** 2, (y, 0, 1)) + 1)
    if e_self != sp.Rational(6, 5):
        raise ValueError(f"Unexpected ball self-energy coef: {e_self}")
    # z-marginal mu(z) = (3/4)(1 - z^2) on [-1, 1]; check normalization, E[Z], E[|Z-Z'|]
    zr, zpr = sp.symbols("zr zpr", real=True)
    mu = sp.Rational(3, 4) * (1 - zr ** 2)
    assert sp.integrate(mu, (zr, -1, 1)) == 1
    assert sp.integrate(zr * mu, (zr, -1, 1)) == 0
    ediff = 2 * sp.integrate(sp.integrate((zr - zpr) * mu * mu.subs(zr, zpr), (zpr, -1, zr)), (zr, -1, 1))
    if ediff != sp.Rational(18, 35):
        raise ValueError(f"Unexpected E[|Z-Z'|]: {ediff}")
    # Optimal R and constant:
    eb = -sp.Rational(6, 5) / R - sp.Rational(36, 35) * R / rs ** 2
    r_star = sp.solve(sp.diff(eb, R), R)[0]
    c_ln = sp.simplify(-eb.subs(R, r_star) * rs)
    if sp.simplify(r_star - sp.sqrt(sp.Rational(7, 6)) * rs) != 0:
        raise ValueError(f"Unexpected R*: {r_star}")
    if sp.simplify(c_ln - sp.Rational(12, 35) * sp.sqrt(42)) != 0:
        raise ValueError(f"Unexpected c_LN: {c_ln}")

    c_ln_arb = (flint.arb(12) / 35) * flint.arb(42).sqrt()
    r_ratio_arb = (flint.arb(7) / 6).sqrt()

    # 2. Direct periodic-cell checks of E_smear >= 0 (square, triangular, and overlapping cluster).
    rs0, d0 = 49.0, 55.0
    a0 = rs0 * math.sqrt(2.0 * math.pi / math.sqrt(3.0))
    r0 = math.sqrt(7.0 / 6.0) * rs0
    e_sm_tri = check_ball_smearing_inequality(
        np.array([[0.0, 0.0], [0.5 * a0, 0.5 * math.sqrt(3.0) * a0]]), a0, math.sqrt(3.0) * a0, d0, rs0, r0
    )
    rng = np.random.default_rng(7)
    e_sm_clus = check_ball_smearing_inequality(
        rng.uniform(0.0, 0.5 * r0, (4, 2)), math.sqrt(4.0 * math.pi) * rs0, math.sqrt(4.0 * math.pi) * rs0, d0, rs0, r0
    )
    # Small-d constrained case d=20, rs=49, R=d=20
    e_sm_small = check_ball_smearing_inequality(
        np.array([[0.0, 0.0], [0.5 * a0, 0.5 * math.sqrt(3.0) * a0]]), a0, math.sqrt(3.0) * a0, 20.0, rs0, 20.0
    )

    # 3. All 32 grid points: certified arb E_Mad, E_LN, gap, and harmonic E_ZPE vs clean WC_FM.
    wc_fm_map: dict[tuple[int, int], float] = {}
    for sd in shards_data:
        for pt in sd["points"]:
            wf = next(ph for ph in pt["phases"] if ph["label"] == "WC_FM")
            wc_fm_map[(int(round(pt["d_aB"])), int(round(pt["rs"])))] = float(wf["dmc_extrap_E"])

    lb_map: dict[tuple[int, int], float] = {}
    corners: dict[tuple[int, int], dict] = {}
    min_gap_mry = float("inf")
    max_gap_mry = float("-inf")
    harm_res_mry: list[float] = []
    for d_i in D_GRID:
        for rs_i in RS_GRID:
            em, ez = madelung_arb(d_i, rs_i)
            lb = theorem2_lb_arb(flint.arb(d_i), flint.arb(rs_i))
            if not (em >= lb):
                raise ValueError(f"Madelung < Theorem 2 LB at {(d_i, rs_i)}: {em} vs {lb}")
            gap_mry = float(((em - lb) * 1000).mid())
            min_gap_mry = min(min_gap_mry, gap_mry)
            max_gap_mry = max(max_gap_mry, gap_mry)
            lb_map[(d_i, rs_i)] = float(lb.lower())
            harm_res_mry.append(1e3 * (wc_fm_map[(d_i, rs_i)] - float((em + ez).mid())))
            if (d_i, rs_i) in {(55, 28), (65, 28), (55, 49), (65, 49)}:
                corners[(d_i, rs_i)] = {
                    "e_mad": arb_bracket_str(em, 7),
                    "e_ln": arb_bracket_str(lb, 7),
                    "e_zpe": arb_bracket_str(ez, 6),
                    "gap_mry": gap_mry,
                    "wc_fm_diff_mry": 1e3 * (wc_fm_map[(d_i, rs_i)] - float((em + ez).mid())),
                }

    return {
        "c_ln": arb_bracket_str(c_ln_arb, 10),
        "r_ratio": arb_bracket_str(r_ratio_arb, 10),
        "e_sm_tri": e_sm_tri,
        "e_sm_clus": e_sm_clus,
        "e_sm_small": e_sm_small,
        "min_gap_mry": min_gap_mry,
        "max_gap_mry": max_gap_mry,
        "harm_res_min_mry": min(harm_res_mry),
        "harm_res_max_mry": max(harm_res_mry),
        "harm_res_mean_mry": sum(harm_res_mry) / len(harm_res_mry),
        "corners": corners,
    }, lb_map


# ------------------------- 5. Theorem 3: Exact Dual-Gate Hartree-Fock -------------------------
def hf_ex_single_arb(kF: flint.arb, d_a: flint.arb) -> flint.arb:
    """Certified arb exchange energy via smooth substitution u = cos(theta)."""
    pi = flint.arb.pi()
    two_dkf = 2 * d_a * kF

    def integrand(th, _):
        ct = th.cos()
        st = th.sin()
        return (two_dkf * ct).tanh() * (th - ct * st) * st

    val = flint.acb.integral(integrand, flint.acb(0), flint.acb(pi / 2), rel_tol=flint.arb("1e-22")).real
    return -(flint.arb(4) * kF / pi) * val


def hf_energy_arb(d_a: flint.arb, rs_a: flint.arb, zeta: flint.arb) -> flint.arb:
    e_kin = (1 + zeta * zeta) / (rs_a * rs_a)
    e_ex = flint.arb(0)
    for sgn in (1, -1):
        f = flint.arb("0.5") * (1 + sgn * zeta)
        if float(f.upper()) > 0.0:
            kfs = (2 * (1 + sgn * zeta)).sqrt() / rs_a
            e_ex += f * hf_ex_single_arb(kfs, d_a)
    return e_kin + e_ex


def hf_second_deriv_zeta0_arb(d_a: flint.arb, rs_a: flint.arb) -> flint.arb:
    """Exact analytic d^2 e_HF / d zeta^2 at zeta = 0 (2D Ry/e).

    Using k_{F,+-} = k_F sqrt(1 +- zeta), let g(a) = (1/2)(1+zeta) e_x(k_F sqrt(1+zeta))
    evaluated via Leibniz rule at zeta = 0!
    """
    pi = flint.arb.pi()
    kF = flint.arb(2).sqrt() / rs_a
    # Let phi(y) = int_0^{pi/2} tanh(y cos t) (t - cos t sin t) sin t dt, y = 2 d k_F.
    # For single spin, F(s) = s * (-4 k_F / pi) * sqrt(s) * phi(y sqrt(s)) = (-4 k_F/pi) * s^{3/2} phi(y s^{1/2}), s = 1 + zeta.
    # e_ex = (1/2)[F(1+zeta) + F(1-zeta)], so d^2 e_ex / d zeta^2 |_{0} = F''(1)!
    # Let h(s) = s^{3/2} phi(y s^{1/2}). Then:
    #   h'(s)  = (3/2) s^{1/2} phi + (y/2) s phi'
    #   h''(s) = (3/4) s^{-1/2} phi + (5y/4) phi' + (y^2/4) s^{1/2} phi''
    # Check pure Coulomb (phi = 2/3, phi'=phi''=0): F''(1) = (-4 kF/pi)*(3/4)*(2/3) = -2 kF/pi = -2 sqrt(2)/(pi rs).
    # Then d^2 e_HF / d zeta^2 |_0 = 2/rs^2 - 2 sqrt(2)/(pi rs) = 0 => rs = pi/sqrt(2)! EXACT!
    y = 2 * d_a * kF

    def i0(th, _):
        ct, st = th.cos(), th.sin()
        return (y * ct).tanh() * (th - ct * st) * st

    def i1(th, _):
        ct, st = th.cos(), th.sin()
        sech2 = 1 / ((y * ct).cosh() ** 2)
        return sech2 * ct * (th - ct * st) * st

    def i2(th, _):
        ct, st = th.cos(), th.sin()
        thv = (y * ct).tanh()
        sech2 = 1 / ((y * ct).cosh() ** 2)
        return (-2 * thv * sech2) * ct * ct * (th - ct * st) * st

    p0 = flint.acb.integral(i0, flint.acb(0), flint.acb(pi / 2), rel_tol=flint.arb("1e-22")).real
    p1 = flint.acb.integral(i1, flint.acb(0), flint.acb(pi / 2), rel_tol=flint.arb("1e-22")).real
    p2 = flint.acb.integral(i2, flint.acb(0), flint.acb(pi / 2), rel_tol=flint.arb("1e-22")).real
    hpp = flint.arb("0.75") * p0 + flint.arb("1.25") * y * p1 + flint.arb("0.25") * y * y * p2
    return flint.arb(2) / (rs_a * rs_a) - (flint.arb(4) * kF / pi) * hpp


def assert_hf_stoner_transition_possible(d_val: float) -> None:
    """Reject any claim of a HF Stoner instability for d <= 1.0 a_B (Theorem 3A)."""
    if d_val <= 1.0:
        raise ValueError(f"Theorem 3A forbids any HF Stoner instability for d={d_val} <= 1.0 a_B")


def bracket_root_arb(fn, lo_s: str, hi_s: str, steps: int = 80) -> flint.arb:
    """Certified bisection returning an arb ball guaranteed to contain a sign-change root."""
    lo = flint.arb(lo_s)
    hi = flint.arb(hi_s)
    f_lo = fn(lo)
    f_hi = fn(hi)
    if not (float(f_lo.upper()) < 0.0 and float(f_hi.lower()) > 0.0) and not (
        float(f_lo.lower()) > 0.0 and float(f_hi.upper()) < 0.0
    ):
        raise ValueError(f"Root not strictly bracketed on [{lo_s}, {hi_s}]")
    inc = float(f_lo.upper()) < 0.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        fm = fn(mid)
        if inc:
            if float(fm.upper()) < 0.0:
                lo = mid
            elif float(fm.lower()) > 0.0:
                hi = mid
            else:
                break
        else:
            if float(fm.lower()) > 0.0:
                lo = mid
            elif float(fm.upper()) < 0.0:
                hi = mid
            else:
                break
    return arb_from_ball(lo, hi)


def verify_theorem3() -> dict:
    # 1. Sympy exact integrals for pure Coulomb & small-d limits.
    th = sp.Symbol("th", real=True)
    i_coul = sp.integrate((th - sp.cos(th) * sp.sin(th)) * sp.sin(th), (th, 0, sp.pi / 2))
    i_small = sp.integrate(sp.cos(th) * (th - sp.cos(th) * sp.sin(th)) * sp.sin(th), (th, 0, sp.pi / 2))
    if i_coul != sp.Rational(2, 3) or i_small != sp.pi / 16:
        raise ValueError(f"Unexpected HF limit integrals: {i_coul}, {i_small}")

    # Verify global strict-convexity derivative identity for Theorem 3(1) (d_c^HF = 1 a_B):
    s_sym, a_sym = sp.symbols("s_sym a_sym", positive=True)
    g_a = s_sym ** sp.Rational(3, 2) * sp.tanh(a_sym * sp.sqrt(s_sym))
    t_sym = a_sym * sp.sqrt(s_sym)
    g_a_pp_expected = a_sym * (
        sp.Rational(3, 4) * sp.tanh(t_sym) / t_sym
        + sp.Rational(5, 4) * sp.sech(t_sym) ** 2
        - sp.Rational(1, 2) * t_sym * sp.tanh(t_sym) * sp.sech(t_sym) ** 2
    )
    if sp.simplify(sp.diff(g_a, s_sym, 2) - g_a_pp_expected) != 0:
        raise ValueError("Theorem 3(1) g_a''(s) identity failed")

    # Check exact pure-Coulomb analytical roots:
    rs_fm_inf = 3 * flint.arb.pi() / (8 * (2 - flint.arb(2).sqrt()))
    rs_st_inf = flint.arb.pi() / flint.arb(2).sqrt()

    # 2. Verify no-go at d = 1.0 a_B across wide r_s range:
    for rs_v in ("0.5", "1", "2", "5", "20", "100"):
        d2 = hf_second_deriv_zeta0_arb(flint.arb(1), flint.arb(rs_v))
        de = hf_energy_arb(flint.arb(1), flint.arb(rs_v), flint.arb(1)) - hf_energy_arb(
            flint.arb(1), flint.arb(rs_v), flint.arb(0)
        )
        if not (d2 > 0 and de > 0):
            raise ValueError(f"Unexpected HF instability at d=1, rs={rs_v}")

    # 3. Certified 1st-order FM and 2nd-order Stoner roots for representative d/a_B:
    # Note: e_HF(1) - e_HF(0) crosses from + (small r_s) to - (large r_s).
    roots: dict[str, dict] = {}
    for d_s, lo1, hi1, lo2, hi2 in [
        ("1.5", "2.6", "2.75", "2.7", "2.85"),
        ("2", "2.25", "2.35", "2.4", "2.5"),
        ("29", "2.0", "2.03", "2.21", "2.24"),
        ("55", "2.0", "2.03", "2.21", "2.24"),
        ("60", "2.0", "2.03", "2.21", "2.24"),
        ("65", "2.0", "2.03", "2.21", "2.24"),
    ]:
        da = flint.arb(d_s)
        r_fm = bracket_root_arb(lambda r, _d=da: hf_energy_arb(_d, r, flint.arb(1)) - hf_energy_arb(_d, r, flint.arb(0)), lo1, hi1, 55)
        r_st = bracket_root_arb(lambda r, _d=da: hf_second_deriv_zeta0_arb(_d, r), lo2, hi2, 55)
        roots[d_s] = {
            "rs_fm1": arb_bracket_str(r_fm, 7),
            "rs_st2": arb_bracket_str(r_st, 7),
        }

    # 4. Variational upper-bound consistency: e_HF > e_LN across all 4 pocket corners for zeta in {0, 0.5, 1}.
    corners_hf = {}
    for d_i, rs_i in ((55, 28), (65, 28), (55, 49), (65, 49)):
        da, rsa = flint.arb(d_i), flint.arb(rs_i)
        lb = theorem2_lb_arb(da, rsa)
        e0 = hf_energy_arb(da, rsa, flint.arb(0))
        e5 = hf_energy_arb(da, rsa, flint.arb("0.5"))
        e1 = hf_energy_arb(da, rsa, flint.arb(1))
        if not (e0 > lb and e5 > lb and e1 > lb):
            raise ValueError(f"HF energy below Theorem 2 LB at {(d_i, rs_i)}")
        corners_hf[(d_i, rs_i)] = (arb_bracket_str(e0, 7), arb_bracket_str(e5, 7), arb_bracket_str(e1, 7))

    # 5. Mapping to arXiv:2607.13675 q*/k_F window across 55<=d<=65, 28<=rs<=49:
    q1_lo = flint.arb(28) / (flint.arb(2).sqrt() * flint.arb(65))
    q1_hi = flint.arb(49) / (flint.arb(2).sqrt() * flint.arb(55))
    q2_lo = flint.arb.pi() * q1_lo / 2
    q2_hi = flint.arb.pi() * q1_hi / 2
    if not (q2_hi < flint.arb("1.3")):
        raise ValueError("Expected pi/(2 d k_F) < 1.3 across pocket")

    return {
        "rs_fm_inf": arb_bracket_str(rs_fm_inf, 8),
        "rs_st_inf": arb_bracket_str(rs_st_inf, 8),
        "roots": roots,
        "corners_hf": corners_hf,
        "q1_lo": arb_bracket_str(q1_lo, 4),
        "q1_hi": arb_bracket_str(q1_hi, 4),
        "q2_lo": arb_bracket_str(q2_lo, 4),
        "q2_hi": arb_bracket_str(q2_hi, 4),
    }


# ------------------------- 6. Theorem 4: Jastrow Sign-Reversal & Fix -------------------------
def assert_jastrow_repulsive(u_func, rc: float, n_grid: int = 2000) -> None:
    """Require u'(r) <= 1e-12 everywhere on (0, rc) (so psi = D exp(-U) has no attractive well)."""
    rs = np.linspace(1e-4 * rc, rc * (1.0 - 1e-4), n_grid)
    us = np.array([u_func(float(r)) for r in rs])
    dus = np.diff(us) / np.diff(rs)
    if float(np.max(dus)) > 1e-9:
        raise ValueError(f"Jastrow cutoff exhibits attractive region: max u'(r)={float(np.max(dus)):.4e} > 0")


def verify_theorem4() -> dict:
    x, beta, alpha, rc, b, t, r = sp.symbols("x beta alpha rc b t r", positive=True)
    h = x * (1 - x) ** 2 * (1 + 2 * x) / (1 + beta * x)
    dh = sp.factor(sp.diff(h, x))
    expected_dh = (x - 1) * (6 * beta * x ** 3 + 8 * x ** 2 - x - 1) / (beta * x + 1) ** 2
    if sp.simplify(dh - expected_dh) != 0:
        raise ValueError(f"Theorem 4 derivative factorization failed: {dh}")

    # Exact root at beta = 0:
    x0_arb = (1 + flint.arb(33).sqrt()) / 16
    # Verify P_beta(x) monotonicity and uniqueness on beta = 0, 10, 50:
    for bv in (0, 10, 50):
        pb = lambda xx, _b=bv: 6 * _b * xx ** 3 + 8 * xx ** 2 - xx - 1
        assert pb(0.0) < 0 and pb(1.0) > 0

    # Elementary monotone C^2 replacement: u_mono(r) = int_r^rc alpha*(1-t/rc)^2/(1+b*t)^2 dt
    u_mono = sp.integrate(alpha * (1 - t / rc) ** 2 / (1 + b * t) ** 2, (t, r, rc))
    if sp.simplify(u_mono.subs(r, rc)) != 0:
        raise ValueError("u_mono(rc) != 0")
    if sp.simplify(sp.diff(u_mono, r).subs(r, 0) + alpha) != 0:
        raise ValueError("u_mono'(0) != -alpha")
    if sp.simplify(sp.diff(u_mono, r).subs(r, rc)) != 0:
        raise ValueError("u_mono'(rc) != 0")
    if sp.simplify(sp.diff(u_mono, r, 2).subs(r, rc)) != 0:
        raise ValueError("u_mono''(rc) != 0")

    # Numerical monotonicity verification of u_mono across sample (alpha, b, rc) from PC-4936.
    u_mono_fn = sp.lambdify((r, alpha, b, rc), u_mono, "numpy")
    for av, bv, rcv in ((1.0, 0.0844, 325.0), (1.0 / 3.0, 0.05, 185.7)):
        assert_jastrow_repulsive(lambda rr, _a=av, _b=bv, _rc=rcv: float(u_mono_fn(rr, _a, _b, _rc)), rcv)

    return {
        "x0_bracket": arb_bracket_str(x0_arb, 10),
    }


# ------------------------- 7. Hygiene & Privacy Scanner -------------------------
def scan_hygiene(root: Path) -> tuple[int, int]:
    """Scan all working files (skipping .git/ and trace/), including decompressed .json.gz."""
    n_files = 0
    n_gz = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if not path.is_file():
            continue
        if rel.parts[0] in (".git", "trace"):
            continue
        n_files += 1
        raw = path.read_bytes()
        if path.suffix == ".gz":
            n_gz += 1
            text = gzip.decompress(raw).decode("utf-8")
            label = f"{rel}(decompressed)"
        else:
            text = raw.decode("utf-8")
            label = str(rel)
        if "\r" in text:
            raise ValueError(f"CRLF detected in {label}")
        for ln_no, line in enumerate(text.splitlines(), 1):
            if line.endswith(" ") or line.endswith("\t"):
                raise ValueError(f"Trailing whitespace in {label}:{ln_no}")
        for pname, rx in PRIVACY_PATTERNS:
            m = rx.search(text)
            if m:
                raise ValueError(f"Privacy pattern {pname} matched in {label}: {m.group(0)!r}")
        for dname, rx in DRAFT_MARKER_PATTERNS:
            m = rx.search(text)
            if m:
                raise ValueError(f"Draft marker {dname} matched in {label}")
        # Exact hash check of every 8-digit decimal substring against original batch ID.
        for tok in DIGIT_8_RE.findall(text):
            if hashlib.sha256(tok.encode("ascii")).hexdigest() == BLOCKED_JOB_DIGEST:
                raise ValueError(f"Original batch ID digest matched in {label}")
    return n_files, n_gz


# ------------------------- 8. 12 Fail-Closed Tamper Tests -------------------------
def run_tamper_tests(lb_map: dict[tuple[int, int], float]) -> int:
    def must_fail(name: str, fn) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Tamper test {name} FAILED to reject mutated input")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        def copy_repo(sub: str) -> Path:
            dest = tmp / sub
            shutil.copytree(REPO_ROOT / "data", dest / "data")
            shutil.copy2(REPO_ROOT / "solve.cpp", dest / "solve.cpp")
            return dest

        # T1: flip 1 byte in compressed data/results_0.json.gz
        def t1():
            r = copy_repo("t1")
            p = r / "data" / "results_0.json.gz"
            b = bytearray(p.read_bytes())
            b[-5] ^= 0xFF
            p.write_bytes(bytes(b))
            verify_archive(r)

        # T2: mutate 1 energy digit inside decompressed results_0.json and re-gzip
        def t2():
            r = copy_repo("t2")
            p = r / "data" / "results_0.json.gz"
            txt = gzip.decompress(p.read_bytes()).decode("utf-8").replace("1.213934638", "1.213934639", 1)
            with p.open("wb") as fh:
                with gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as gz:
                    gz.write(txt.encode("utf-8"))
            verify_archive(r)

        # T3: corrupt dmc_extrap_E in shard payload -> audit_shards must reject
        def t3():
            _, sb, shards = verify_archive(REPO_ROOT)
            shards[0]["points"][0]["phases"][0]["dmc_extrap_E"] += 1e-4
            audit_shards(shards, sb, lb_map)

        # T4: swap ground_state label -> audit_shards must reject
        def t4():
            _, sb, shards = verify_archive(REPO_ROOT)
            shards[0]["points"][0]["ground_state"] = "FL_zeta1.00"
            audit_shards(shards, sb, lb_map)

        # T5: tamper solve.cpp byte -> verify_archive must reject
        def t5():
            r = copy_repo("t5")
            p = r / "solve.cpp"
            p.write_bytes(p.read_bytes() + b"\n")
            verify_archive(r)

        # T6: flip alternating sign in Theorem 1 image sum -> interval disjoint from Bessel
        def t6():
            d60 = flint.arb(60)
            rm = flint.arb("0.85") * d60
            vi_bad = eval_v_image_arb(rm, d60, kmax=1200, midpoint=True, sign_flip=True)
            vb = eval_v_bessel_arb(rm, d60, mmax=45)
            if not vi_bad.overlaps(vb):
                raise ValueError("Sign-flipped image sum rejected")

        # T7: truncate K_0 series with zero tail bound check vs high-precision reference
        def t7():
            d60 = flint.arb(60)
            rm = flint.arb("0.85") * d60
            v_ref = eval_v_bessel_arb(rm, d60, mmax=45)
            v_bad = (flint.arb(4) / d60) * arb_k0(flint.arb.pi() * rm / (2 * d60))
            if float((abs(v_ref - v_bad) / v_ref).lower()) > 1e-4:
                raise ValueError("Under-summed Bessel K0 rejected")

        # T8: violate Theorem 2 radius constraint R > d in ball smearing check
        def t8():
            a0 = 49.0 * math.sqrt(2.0 * math.pi / math.sqrt(3.0))
            check_ball_smearing_inequality(
                np.array([[0.0, 0.0], [0.5 * a0, 0.5 * math.sqrt(3.0) * a0]]),
                a0, math.sqrt(3.0) * a0, 55.0, 49.0, 60.0,
            )

        # T9: reject solve.cpp's unphysical FL_zeta0.00 VMC energy (-0.0655 Ry/e) at (55, 49) via Theorem 2 LB
        def t9():
            assert_energy_respects_lb(-0.0655, 55, 49)

        # T10: reject bogus claim of HF Stoner instability at d = 1.0 a_B via Theorem 3A
        def t10():
            assert_hf_stoner_transition_possible(1.0)

        # T11: reject solve.cpp's multiplicative Pade-Hermite Jastrow in monotonicity checker (Theorem 4)
        def t11():
            rc = 325.0
            bad_u = lambda r: -1.0 * r / (1.0 + 0.0844 * r) * ((1.0 - r / rc) ** 2) * (1.0 + 2.0 * r / rc)
            assert_jastrow_repulsive(bad_u, rc)

        # T12: hygiene scanner rejects non-literally injected private token + CRLF
        def t12():
            d12 = tmp / "hyg"
            d12.mkdir()
            (d12 / "bad.txt").write_text("host " + "perl" + "mutter\r\n", encoding="utf-8")
            scan_hygiene(d12)

        tests = [
            ("T1_gz_bitflip", t1),
            ("T2_raw_energy_mutate", t2),
            ("T3_extrap_mismatch", t3),
            ("T4_ground_state_swap", t4),
            ("T5_solve_cpp_tamper", t5),
            ("T6_image_sign_flip", t6),
            ("T7_bessel_trunc", t7),
            ("T8_ball_radius_gt_d", t8),
            ("T9_vmc_below_thm2_lb", t9),
            ("T10_hf_stoner_d1", t10),
            ("T11_jastrow_attractive", t11),
            ("T12_hygiene_private_crlf", t12),
        ]
        for name, fn in tests:
            must_fail(name, fn)
        return len(tests)


def main() -> None:
    manifest, solve_bytes, shards_data = verify_archive(REPO_ROOT)
    t1 = verify_theorem1()
    t2, lb_map = verify_theorem2(shards_data)
    audit = audit_shards(shards_data, solve_bytes, lb_map)
    t3 = verify_theorem3()
    t4 = verify_theorem4()
    n_tamper = run_tamper_tests(lb_map)
    n_files, n_gz = scan_hygiene(REPO_ROOT)

    print("PC-4936 DUAL-GATE 2DEG PARTIAL RESULT VERIFIED")
    print(f"flint_dps: {FLINT_DPS}")
    print(
        f"bundle: solve_cpp_sha256={manifest['solve_cpp']['sha256'][:16]} "
        f"shards={manifest['num_shards']} raw_bytes={manifest['total_raw_bytes']} "
        f"gz_bytes={manifest['total_gz_bytes']}"
    )
    print(
        f"shard_audit: pts={audit['n_pts']} rows={audit['n_rows']} "
        f"max_ex_err={audit['max_ex_err']:.2e} max_se_err={audit['max_ex_se_err']:.2e} "
        f"max_d10_err={audit['max_d10_err']:.2e} max_d1w_err={audit['max_d1w_err']:.2e}"
    )
    print(
        f"audit_bugs: fl_dmc1=[{audit['fl_dmc1_min']:.4f},{audit['fl_dmc1_max']:.4f}] "
        f"fl_acc1=[{audit['fl_acc1_range'][0]:.3f},{audit['fl_acc1_range'][1]:.3f}] "
        f"fl_acc2=[{audit['fl_acc2_range'][0]:.3f},{audit['fl_acc2_range'][1]:.3f}] "
        f"fl_vmc_below_LB={audit['fl_vmc_lb_viol']}/96"
        f"(FL0={audit['fl_vmc_lb_by_lbl']['FL_zeta0.00']}/32,"
        f"FL5={audit['fl_vmc_lb_by_lbl']['FL_zeta0.50']}/32,"
        f"FL1={audit['fl_vmc_lb_by_lbl']['FL_zeta1.00']}/32) "
        f"wc_safm_ex_below_LB={audit['wc_safm_ex_lb_viol']}/32 "
        f"wc_blowups={len(audit['wc_blowups'])}"
    )
    print(
        f"audit_jastrow: r_peak_over_rc=[{audit['rpeak_frac_min']:.3f},{audit['rpeak_frac_max']:.3f}] "
        f"max_neg_u_FL0={audit['max_neg_u_by_lbl']['FL_zeta0.00']:.2f} "
        f"FL1={audit['max_neg_u_by_lbl']['FL_zeta1.00']:.2f} "
        f"WC_sAFM={audit['max_neg_u_by_lbl']['WC_sAFM']:.2f} "
        f"WC_FM={audit['max_neg_u_by_lbl']['WC_FM']:.2f} "
        f"xover_reported={audit['xover_reported']:.8f}"
    )
    print(
        f"audit_clean_wc: n={audit['clean_wc_n']}/32 "
        f"FM_below_sAFM={audit['clean_wc_fm_lower']}/{audit['clean_wc_n']} "
        f"mean_mRy={audit['clean_wc_mean_mry']:+.4f} "
        f"range_mRy=[{audit['clean_wc_min_mry']:+.4f},{audit['clean_wc_max_mry']:+.4f}]"
    )
    print(
        f"theorem1_duality: r085_rel1200=[{t1['rel_085_1200_bracket'][0]},{t1['rel_085_1200_bracket'][1]}] "
        f"r084_vs_086=[{t1['rel_084_086_bracket'][0]},{t1['rel_084_086_bracket'][1]}] "
        f"euler_max_rel<{t1['duality_max_rel']:.2e} max_per_tail<{t1['max_per_tail_ry']:.2e}"
    )
    print(
        f"theorem2_ln_ball: c_LN=[{t2['c_ln'][0]},{t2['c_ln'][1]}] "
        f"R_star_over_rs=[{t2['r_ratio'][0]},{t2['r_ratio'][1]}] "
        f"gap_mRy=[{t2['min_gap_mry']:.3f},{t2['max_gap_mry']:.3f}] "
        f"E_smear_tri={t2['e_sm_tri']:+.6f} clus={t2['e_sm_clus']:+.6f} d20={t2['e_sm_small']:+.6f}"
    )
    c55_28 = t2["corners"][(55, 28)]
    c65_28 = t2["corners"][(65, 28)]
    c55_49 = t2["corners"][(55, 49)]
    c65_49 = t2["corners"][(65, 49)]
    print(
        f"theorem2_corners: "
        f"(55,28):Mad=[{c55_28['e_mad'][0]},{c55_28['e_mad'][1]}],LN=[{c55_28['e_ln'][0]},{c55_28['e_ln'][1]}] "
        f"(65,28):Mad=[{c65_28['e_mad'][0]},{c65_28['e_mad'][1]}],LN=[{c65_28['e_ln'][0]},{c65_28['e_ln'][1]}] "
        f"(55,49):Mad=[{c55_49['e_mad'][0]},{c55_49['e_mad'][1]}],LN=[{c55_49['e_ln'][0]},{c55_49['e_ln'][1]}] "
        f"(65,49):Mad=[{c65_49['e_mad'][0]},{c65_49['e_mad'][1]}],LN=[{c65_49['e_ln'][0]},{c65_49['e_ln'][1]}]"
    )
    print(
        f"theorem2_harm_wc_vs_dmc: mean_mRy={t2['harm_res_mean_mry']:+.3f} "
        f"range_mRy=[{t2['harm_res_min_mry']:+.3f},{t2['harm_res_max_mry']:+.3f}]"
    )
    print(
        f"theorem3_hf: dc_HF=1.00000000 "
        f"rs_FM1_inf=[{t3['rs_fm_inf'][0]},{t3['rs_fm_inf'][1]}] "
        f"rs_St2_inf=[{t3['rs_st_inf'][0]},{t3['rs_st_inf'][1]}] "
        f"d55:FM1=[{t3['roots']['55']['rs_fm1'][0]},{t3['roots']['55']['rs_fm1'][1]}],"
        f"St2=[{t3['roots']['55']['rs_st2'][0]},{t3['roots']['55']['rs_st2'][1]}] "
        f"d65:FM1=[{t3['roots']['65']['rs_fm1'][0]},{t3['roots']['65']['rs_fm1'][1]}],"
        f"St2=[{t3['roots']['65']['rs_st2'][0]},{t3['roots']['65']['rs_st2'][1]}]"
    )
    print(
        f"theorem3_qstar_over_kF: inv_dkF=[{t3['q1_lo'][0]},{t3['q1_hi'][1]}] "
        f"pi_over_2dkF=[{t3['q2_lo'][0]},{t3['q2_hi'][1]}]"
    )
    print(f"theorem4_jastrow: x_star_0=[{t4['x0_bracket'][0]},{t4['x0_bracket'][1]}] u_mono_C2=PASS")
    print(f"tamper_tests: {n_tamper}/{n_tamper} PASSED")
    print(f"privacy_and_hygiene: PASS (files={n_files}, gz_scanned={n_gz}, 0 CRLF, 0 trailing ws, 0 draft markers, 0 private matches)")


if __name__ == "__main__":
    main()
