"""POST /chamber-wizard/compute — compute rear/throat chamber geometry from T/S params."""

import math
from typing import Optional

from fastapi import APIRouter
from pyhorn_api.schemas import ChamberWizardComputeRequest, ChamberWizardComputeResponse

router = APIRouter(prefix="/chamber-wizard", tags=["chamber"])


@router.post("/compute", response_model=ChamberWizardComputeResponse)
def chamber_wizard_compute(req: ChamberWizardComputeRequest):
    """Compute recommended rear-chamber and throat-chamber geometry from driver T-S parameters.

    Uses the target-Qts alignment method:
      Vrc = Vas × (Qts² / Qts_target² − 1)   [m³]
      Lrc = Vrc / Atc                          [m]
      Atc = Sd  (throat chamber area ≈ driver piston area)
      Vtc = 0.002 × Vas                        [m³]

    Returns all computed values in SI and cm/L units, per-parameter validation
    warnings, and plain-English explanations of each parameter.
    """
    QTS_TARGET = 0.6
    AP1_DIAM_M = 0.050
    LPT_M = 0.012
    VTC_FRACTION_OF_VAS = 0.002

    # Atc
    if req.atc_override_m2 is not None:
        atc_m2 = req.atc_override_m2
    elif req.sd_m2 is not None:
        atc_m2 = req.sd_m2
    else:
        atc_m2 = (math.pi / 4.0) * (0.058**2)
    atc_cm2 = atc_m2 * 1e4

    # Vrc
    if req.vas_m3 > 0 and req.qts > 0:
        ratio = (req.qts**2) / (req.qts_target**2)
        vrc_m3 = req.vas_m3 * (ratio - 1.0) if ratio > 1.0 else 0.0
    else:
        vrc_m3 = 0.0

    # Lrc
    lrc_m = (vrc_m3 / atc_m2) if (vrc_m3 > 0 and atc_m2 > 0) else 0.0

    # Vtc
    vtc_m3 = VTC_FRACTION_OF_VAS * req.vas_m3
    vtc_cm3 = vtc_m3 * 1e6

    # Ap1
    ap1_m2 = (math.pi / 4.0) * (AP1_DIAM_M**2)
    ap1_cm2 = ap1_m2 * 1e4

    # Lpt
    lpt_m = LPT_M
    lpt_cm = lpt_m * 100.0

    # ── Validation warnings ─────────────────────────────────────────────────
    warnings: dict[str, Optional[str]] = {
        "vrc": None,
        "lrc": None,
        "vtc": None,
        "atc": None,
        "ap1": None,
        "lpt": None,
    }

    sd_cm2 = (req.sd_m2 * 1e4) if req.sd_m2 is not None else None

    if vrc_m3 * 1000.0 < 0.5:
        if not (req.qts <= req.qts_target):
            warnings["vrc"] = "too small — system Q too high, peaky response"
    elif vrc_m3 * 1000.0 > 30:
        warnings["vrc"] = "very large — may be unnecessary"

    lrc_cm_val = lrc_m * 100.0
    if lrc_cm_val < 3.0 or lrc_cm_val > 80.0:
        if not (req.qts <= req.qts_target and vrc_m3 == 0.0):
            warnings["lrc"] = "unrealistic for a box dimension"

    if vtc_cm3 < 5.0:
        warnings["vtc"] = "tiny — dust cap clearance only"
    elif vtc_cm3 > 500.0:
        warnings["vtc"] = "unusually large for a throat chamber"

    if sd_cm2 is not None:
        if atc_cm2 > 2.0 * sd_cm2:
            warnings["atc"] = "Atc > 2× Sd — weak coupling, reflections"
        elif atc_cm2 < 0.5 * sd_cm2:
            warnings["atc"] = "Atc < 0.5× Sd — restricted airflow"

    if sd_cm2 is not None and ap1_cm2 < 0.5 * sd_cm2:
        warnings["ap1"] = "Ap1 < 0.5× Sd — restricted airflow"

    if lpt_cm < 3.0 or lpt_cm > 50.0:
        warnings["lpt"] = "unusual baffle thickness"

    # ── Explanations ────────────────────────────────────────────────────────
    explanations: dict[str, str] = {
        "vrc": (
            "Rear chamber volume (litres). The sealed air volume behind the driver cone. "
            "Together with Lrc it determines the system's Q and low-frequency loading. "
            "Vrc too small → system Q too high (peaky response). "
            "Vrc too large → approaches infinite-baffle behaviour."
        ),
        "lrc": (
            "Rear chamber path length (cm). The average effective path length of the "
            "rear chamber, determining the rear-chamber resonance frequency."
        ),
        "vtc": (
            "Throat chamber volume (cm³). The small sealed volume between the dust cap "
            "and the horn throat proper.  Typically 0.2 % of Vas."
        ),
        "atc": (
            "Throat chamber cross-sectional area (cm²). Should be ≈ Sd for clean coupling. "
            "Too large → weak coupling and reflections.  Too small → restricted airflow."
        ),
        "ap1": (
            "Baffle aperture area (cm²). Fixed at 50 mm diameter (≈ 19.6 cm²); "
            "override by setting ap1 directly in your project YAML."
        ),
        "lpt": (
            "Baffle / neck thickness (cm). Fixed at 12 mm; override in your project YAML."
        ),
    }

    return ChamberWizardComputeResponse(
        vrc_m3=vrc_m3,
        vrc_L=vrc_m3 * 1000.0,
        lrc_m=lrc_m,
        lrc_cm=lrc_cm_val,
        vtc_m3=vtc_m3,
        vtc_cm3=vtc_cm3,
        atc_m2=atc_m2,
        atc_cm2=atc_cm2,
        ap1_m2=ap1_m2,
        ap1_cm2=ap1_cm2,
        lpt_m=lpt_m,
        lpt_cm=lpt_cm,
        warnings=warnings,
        explanations=explanations,
    )
