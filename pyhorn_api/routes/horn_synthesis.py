"""POST /horn-synthesis/compute — Hornresp page 067 System Design wizard.

Synthesises a complete horn system (driver, horn geometry, chambers, baffle)
from T-S parameters and a target frequency range using analytical formulas
from the Hornresp page 067 "System Design" tool.

Two modes:
  - "with_drive"    : use the provided T-S parameters directly
  - "from_specs"   : synthesise from desired cutoff; fill in missing T-S
                     from an assumed FE166NV2 driver
"""

import math
from typing import Optional

from fastapi import APIRouter, HTTPException

from pyhorn_api.schemas import (
    HornSynthesisRequest,
    HornSynthesisResponse,
    HornSynthesisDriverSpec,
    HornSynthesisGeometry,
    HornSynthesisChambers,
)

# ── Speed of sound (m/s, 20 °C air) ──────────────────────────────────────────
_C = 343.0

# ── FE166NV2 reference T-S (used in "from_specs" mode) ──────────────────────
_FE166NV2 = dict(
    fs=43.0,
    qts=0.269,
    vas=2.22e-3,
    sd=1.327e-3,
    re=7.8,
    bl=7.79,
    qms=2.81,
    qes=0.297,
)


router = APIRouter(prefix="/horn-synthesis", tags=["synthesis"])


def _solve_path_length(
    s1_m2: float, s2_m2: float, f12_hz: float, t: float
) -> float:
    """Solve horn path length (m) from areas, cutoff, and hyperbolic T.

    Rearranged from: S2/S1 = (cosh(u) + T·sinh(u))²
    where u = 2π·F12·L / c  →  L = u·c / (2π·F12)
    """
    expansion = s2_m2 / s1_m2
    if expansion <= 1.0:
        raise ValueError("S2 must be greater than S1 (expansion ratio > 1).")
    sqrt_ratio = math.sqrt(expansion)
    # Solve u from: cosh(u) + T*sinh(u) = sqrt_ratio
    # Using the identity: cosh(u) + T·sinh(u) = (1+T)/2·e^u + (1-T)/2·e^(−u)
    # Newton iteration on f(u) = cosh(u) + T*sinh(u) - sqrt_ratio
    u = math.log(sqrt_ratio)  # initial guess (T=0 exponential)
    for _ in range(50):
        ch = math.cosh(u)
        sh = math.sinh(u)
        f = ch + t * sh - sqrt_ratio
        df = sh + t * ch
        if abs(df) < 1e-12:
            break
        u_new = u - f / df
        if abs(u_new - u) < 1e-12:
            u = u_new
            break
        u = u_new
    return u * _C / (2.0 * math.pi * f12_hz)


_VALID_PROFILE_TYPES = {"hyperbolic", "exponential", "catenoidal", "conical"}


def _t_from_profile(profile_type: str) -> float:
    """Map profile name to Hornresp T parameter. Raises ValueError for unknown types."""
    key = profile_type.lower()
    if key not in _VALID_PROFILE_TYPES:
        raise ValueError(
            f"profile_type must be one of {sorted(_VALID_PROFILE_TYPES)}. "
            f"Got: '{profile_type}'."
        )
    return {
        "catenoidal": 1.0,
        "hyperbolic": 0.7,
        "exponential": 0.0,
        "conical": 0.0,  # conical uses same T=0 formula as exponential in this model
    }[key]


def _synthesise(
    fs: float,
    qts: float,
    vas: float,
    sd: float,
    f_lower: float,
    f_upper: float,
    target_qts: float,
    throat_fraction: float,
    expansion_ratio: Optional[float],
    profile_type: str,
    mode: str,
) -> HornSynthesisResponse:
    """Core synthesis logic shared by both modes."""

    # ── Cutoff frequency (Hornresp page 067 formula) ──────────────────────
    f12_hz = f_lower * 0.79

    # ── Throat area ───────────────────────────────────────────────────────
    s1_m2 = sd * throat_fraction
    s1_cm2 = s1_m2 * 1e4
    s1_diam_m = 2.0 * math.sqrt(s1_m2 / math.pi)

    # ── Expansion ratio ────────────────────────────────────────────────────
    if expansion_ratio is None:
        # Heuristic: 8 for f12≈40 Hz, scaling with sqrt(f_lower/40)
        expansion_ratio = max(6.0, 8.0 * math.sqrt(40.0 / f_lower))

    # ── Mouth area ─────────────────────────────────────────────────────────
    s2_m2 = s1_m2 * expansion_ratio
    s2_cm2 = s2_m2 * 1e4
    # Approximate mouth width for a ~1.5:1 height:width rectangular horn
    mouth_height_m = math.sqrt(s2_m2 / 1.5)
    mouth_width_m = mouth_height_m * 1.5

    # ── Path length ────────────────────────────────────────────────────────
    t = _t_from_profile(profile_type)
    try:
        path_m = _solve_path_length(s1_m2, s2_m2, f12_hz, t)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    path_cm = path_m * 100.0

    # ── Rear chamber ───────────────────────────────────────────────────────
    if vas > 0 and qts > 0:
        ratio = (qts**2) / (target_qts**2)
        vrc_m3 = vas * (ratio - 1.0) if ratio > 1.0 else 0.0
    else:
        vrc_m3 = 0.0
    vrc_L = vrc_m3 * 1000.0

    # Lrc from Vrc and a reference throat-chamber area of 1.5×Sd
    atc_ref_m2 = sd * 1.5
    lrc_m = (vrc_m3 / atc_ref_m2) if vrc_m3 > 0 else 0.0
    lrc_cm = lrc_m * 100.0

    # ── Throat chamber ─────────────────────────────────────────────────────
    vtc_m3 = 0.002 * vas  # 0.2 % of Vas
    vtc_cm3 = vtc_m3 * 1e6
    atc_m2 = sd  # Atc ≈ Sd for good coupling
    atc_cm2 = atc_m2 * 1e4

    # ── Validation warnings ─────────────────────────────────────────────────
    warnings: dict[str, Optional[str]] = {
        "f12": None,
        "expansion_ratio": None,
        "path_length": None,
        "vrc": None,
    }

    if f12_hz < 20.0:
        warnings["f12"] = "very low cutoff — requires very long horn path"
    elif f12_hz > 150.0:
        warnings["f12"] = "high cutoff — verify this is intentional"

    if expansion_ratio < 4.0:
        warnings["expansion_ratio"] = "low expansion ratio — cutoff may not be well-defined"
    elif expansion_ratio > 60.0:
        warnings["expansion_ratio"] = "very high expansion ratio — may be impractical"

    if path_cm > 300.0:
        warnings["path_length"] = "very long horn — verify cabinet height fits MDF panel"
    elif path_cm < 20.0:
        warnings["path_length"] = "very short horn — may not behave as a horn at low frequencies"

    if vrc_L > 0:
        if vrc_L < 0.5:
            warnings["vrc"] = "very small rear chamber — system Q may be too high"
        elif vrc_L > 80.0:
            warnings["vrc"] = "very large rear chamber — may be unnecessary for BLH"

    # ── Explanations ───────────────────────────────────────────────────────
    explanations: dict[str, str] = {
        "f12": (
            f"Cutoff frequency F12 = f_lower × 0.79 ≈ {f12_hz:.1f} Hz. "
            "Below this frequency the horn acts as an inefficient piston; "
            "above it the horn loads the driver effectively."
        ),
        "throat_area": (
            f"Throat area = {throat_fraction:.0%} × Sd = {s1_cm2:.1f} cm² "
            f"(∅ {s1_diam_m*1000:.1f} mm). "
            "Setting throat slightly below Sd reduces high-frequency cone breakup risk."
        ),
        "expansion_ratio": (
            f"Expansion ratio S2/S1 = {expansion_ratio:.1f}. "
            "Higher ratios give deeper cutoff but require longer horns. "
            "Typical BLH range: 6–30."
        ),
        "mouth_area": (
            f"Mouth area = {s2_cm2:.1f} cm² (≈ {mouth_width_m*1000:.0f} × {mouth_height_m*1000:.0f} mm). "
            "Larger mouth → lower effective cutoff, better radiation."
        ),
        "path_length": (
            f"Path length = {path_cm:.1f} cm. "
            "Determined by the cutoff frequency and expansion ratio via the "
            "hyperbolic horn equation."
        ),
        "profile_type": (
            f"Profile: {profile_type} (T={t:.2f}). "
            "T=0.7 (hyperbolic) is a good general-purpose starting point. "
            "T=1.0 (catenoidal) gives the smoothest expansion; "
            "T→0 (exponential) gives the fastest initial expansion."
        ),
        "vrc": (
            f"Rear chamber volume = {vrc_L:.1f} L. "
            "Computed from Vrc = Vas × (Qts²/Qts_target² − 1). "
            "Positive when Qts > Qts_target; zero otherwise (system Q driven by Qts alone)."
        ),
        "lrc": (
            f"Rear chamber path length = {lrc_cm:.1f} cm. "
            "Derived from Vrc and a reference throat-chamber area of 1.5×Sd. "
            "Adjust in your project YAML based on actual cabinet dimensions."
        ),
        "vtc": (
            f"Throat chamber volume = {vtc_cm3:.1f} cm³ (0.2% of Vas). "
            "Small sealed volume between dust cap and horn throat; "
            "acts as an acoustic coupling element."
        ),
        "atc": (
            f"Throat chamber area = {atc_cm2:.1f} cm² ≈ Sd. "
            "Atc ≈ Sd for clean acoustic coupling between driver and horn throat."
        ),
    }

    # ── YAML snippet ────────────────────────────────────────────────────────
    yaml_snippet = f"""# Horn System Synthesis Wizard output — {mode} mode
# Target: {f_lower:.0f}–{f_upper:.0f} Hz | Cutoff F12 ≈ {f12_hz:.1f} Hz
# Profile: {profile_type} | T = {t:.2f}
name: synthesised_horn
enclosure_type: BLH

driver:
  fs: {fs}
  qts: {qts}
  vas: {vas}
  sd: {sd}
  re: {7.8 if mode == "from_specs" else "RE_PLACEHOLDER"}
  bl: {7.79 if mode == "from_specs" else "BL_PLACEHOLDER"}

horn:
  throat_area: {s1_m2:.6f}  # {s1_cm2:.1f} cm² (∅ {s1_diam_m*1000:.1f} mm)
  mouth_area: {s2_m2:.6f}  # {s2_cm2:.1f} cm²
  path_length: {path_m:.4f}  # {path_cm:.1f} cm
  profile_type: {profile_type}
  hyperbolic_t: {t:.2f}
  vrc: {vrc_m3:.6f}  # {vrc_L:.1f} L rear chamber
  lrc: {lrc_m:.4f}  # {lrc_cm:.1f} cm
  vtc: {vtc_m3:.6f}  # {vtc_cm3:.1f} cm³ throat chamber
  atc: {atc_m2:.6f}  # {atc_cm2:.1f} cm² throat chamber area
  n_segments: 120
"""

    geometry = HornSynthesisGeometry(
        throat_area_m2=s1_m2,
        throat_area_cm2=s1_cm2,
        throat_diameter_m=s1_diam_m,
        throat_diameter_mm=s1_diam_m * 1000.0,
        mouth_area_m2=s2_m2,
        mouth_area_cm2=s2_cm2,
        mouth_width_m=mouth_width_m,
        path_length_m=path_m,
        path_length_cm=path_cm,
        cutoff_frequency_hz=f12_hz,
        hyperbolic_t=t,
        profile_type=profile_type,
        enclosure_type="BLH",
        expansion_ratio_achieved=expansion_ratio,
    )

    chambers = HornSynthesisChambers(
        vrc_m3=vrc_m3,
        vrc_L=vrc_L,
        lrc_m=lrc_m,
        lrc_cm=lrc_cm,
        vtc_m3=vtc_m3,
        vtc_cm3=vtc_cm3,
        atc_m2=atc_m2,
        atc_cm2=atc_cm2,
    )

    driver_out = HornSynthesisDriverSpec(
        fs=fs, qts=qts, vas=vas, sd=sd, re=7.8, bl=7.79,
    )

    return HornSynthesisResponse(
        driver=driver_out,
        mode=mode,
        f_lower_hz=f_lower,
        f_upper_hz=f_upper,
        target_qts=target_qts,
        geometry=geometry,
        chambers=chambers,
        yaml_snippet=yaml_snippet,
        warnings=warnings,
        explanations=explanations,
    )


@router.post("/compute", response_model=HornSynthesisResponse)
def horn_synthesis_compute(req: HornSynthesisRequest):
    """Synthesise a complete horn system from T-S parameters.

    Implements the Hornresp page 067 "System Design" analytical synthesis:
      F12 = f_lower × 0.79    (cutoff for BLH loading)
      L12 = c/(2π·F12) × arccosh(√(S2/S1))   [hyperbolic]
      Vrc = Vas × (Qts²/Qts_target² − 1)

    Two modes:
      - ``with_drive``  : use the provided T-S parameters directly
      - ``from_specs`` : synthesise from desired cutoff; missing T-S filled
                          from FE166NV2 reference driver

    Returns the complete system: throat/mouth areas, path length, profile T,
    rear chamber, throat chamber, and a ready-to-paste YAML snippet.
    """
    if req.mode not in ("with_drive", "from_specs"):
        raise HTTPException(
            status_code=422,
            detail=f"mode must be 'with_drive' or 'from_specs'. Got: '{req.mode}'.",
        )
    if req.mode == "with_drive":
        if req.driver is None:
            raise HTTPException(
                status_code=422,
                detail="driver field is required in 'with_drive' mode.",
            )
        d = req.driver
        return _synthesise(
            fs=d.fs,
            qts=d.qts,
            vas=d.vas,
            sd=d.sd,
            f_lower=req.f_lower,
            f_upper=req.f_upper,
            target_qts=req.target_qts,
            throat_fraction=req.throat_fraction,
            expansion_ratio=req.expansion_ratio,
            profile_type=req.profile_type,
            mode="with_drive",
        )

    else:  # from_specs
        # Fill in from FE166NV2 reference; allow overrides from driver field
        base = dict(_FE166NV2)
        if req.driver is not None:
            d = req.driver
            if d.fs is not None:
                base["fs"] = d.fs
            if d.qts is not None:
                base["qts"] = d.qts
            if d.vas is not None:
                base["vas"] = d.vas
            if d.sd is not None:
                base["sd"] = d.sd

        return _synthesise(
            fs=base["fs"],
            qts=base["qts"],
            vas=base["vas"],
            sd=base["sd"],
            f_lower=req.f_lower,
            f_upper=req.f_upper,
            target_qts=req.target_qts,
            throat_fraction=req.throat_fraction,
            expansion_ratio=req.expansion_ratio,
            profile_type=req.profile_type,
            mode="from_specs",
        )
