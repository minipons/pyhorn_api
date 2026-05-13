"""Horn Segment Wizard — POST /horn-segment/compute."""

import math
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator
from typing import Optional

_C = 343.0  # m/s speed of sound
_THROAT_CHAMBER_VOLUME_L = 0.1  # default estimated throat chamber volume (litres)


class HornSegmentRequest(BaseModel):
    """Request body for POST /horn-segment/compute.

    Exactly 3 of the 4 parameters must be provided (not None).
    Areas are in cm², length in cm, frequency in Hz.
    """
    s1_cm2: Optional[float] = None
    s2_cm2: Optional[float] = None
    l12_cm: Optional[float] = None
    f12_hz: Optional[float] = None

    @field_validator("s1_cm2", "s2_cm2", "l12_cm", "f12_hz")
    @classmethod
    def must_be_positive(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v <= 0:
            raise ValueError("must be positive")
        return v


class HornSegmentResponse(BaseModel):
    """Response from POST /horn-segment/compute."""
    computed_param: str  # "s1_cm2" | "s2_cm2" | "l12_cm" | "f12_hz"
    computed_value: float
    area_profile: list[tuple[float, float]]  # (position_fraction_0_to_1, area_cm2)
    system_volume_l: float


def _catenoidal_area_at(s1_m2: float, s2_m2: float, l_m: float, x_m: float) -> float:
    """Catenoidal (T=1) horn area at distance x from throat.

    A(x) = S1 * cosh²(m·x)  where  m·L = arccosh(√(S2/S1))
    """
    if abs(s1_m2 - s2_m2) < 1e-12:
        return s1_m2
    if x_m <= 0.0:
        return s1_m2
    if x_m >= l_m:
        return s2_m2
    area_ratio_sqrt = math.sqrt(s2_m2 / s1_m2)
    if area_ratio_sqrt <= 1.0 + 1e-12:
        return s1_m2
    u_total = math.acosh(area_ratio_sqrt)
    m = u_total / l_m
    cosh_val = math.cosh(m * x_m)
    return s1_m2 * cosh_val * cosh_val


def _catenoidal_horn_volume_l(s1_m2: float, s2_m2: float, l_m: float) -> float:
    """Catenoidal horn internal volume in litres."""
    if s2_m2 <= s1_m2:
        return max(s1_m2 * l_m * 1000.0, 0.0)
    area_ratio_sqrt = math.sqrt(s2_m2 / s1_m2)
    if area_ratio_sqrt <= 1.0 + 1e-12:
        return max(s1_m2 * l_m * 1000.0, 0.0)
    u_total = math.acosh(area_ratio_sqrt)
    m = u_total / l_m
    v_m3 = (s1_m2 / (2.0 * m)) * (math.sinh(u_total) * math.cosh(u_total) - u_total)
    return max(v_m3, 0.0) * 1000.0


router = APIRouter(tags=["horn-segment"])


@router.post("/horn-segment/compute", response_model=HornSegmentResponse)
async def compute_horn_segment(req: HornSegmentRequest):
    """
    Horn Segment Wizard — geometry calculator for a single catenoidal horn segment.

    Given any 3 of (S1 throat area, S2 mouth area, L12 horn length, F12 cutoff freq),
    computes the 4th using the catenoidal horn formulas.
    """
    s1 = req.s1_cm2
    s2 = req.s2_cm2
    l12 = req.l12_cm
    f12 = req.f12_hz

    provided = sum(1 for v in (s1, s2, l12, f12) if v is not None)
    if provided != 3:
        raise HTTPException(
            status_code=422,
            detail=f"Exactly 3 of (s1_cm2, s2_cm2, l12_cm, f12_hz) must be provided; got {provided}",
        )

    if s1 is not None and s2 is not None and l12 is not None:
        if s1 >= s2:
            raise HTTPException(status_code=422, detail="s1 must be < s2 for an expanding horn")
        s1_m2, s2_m2, l_m = s1 * 1e-4, s2 * 1e-4, l12 * 0.01
        ratio = s2_m2 / s1_m2
        computed_value = _C / (2.0 * math.pi * l_m) * math.sqrt(ratio - 1.0)
        computed_param = "f12_hz"

    elif s1 is not None and s2 is not None and f12 is not None:
        if s1 >= s2:
            raise HTTPException(status_code=422, detail="s1 must be < s2 for an expanding horn")
        s1_m2, s2_m2, l_m = s1 * 1e-4, s2 * 1e-4, _C / (2.0 * math.pi * f12) * math.sqrt(s2_m2 / s1_m2 - 1.0)
        computed_value = round(l_m * 100.0, 4)
        computed_param = "l12_cm"

    elif s1 is not None and l12 is not None and f12 is not None:
        s1_m2, l_m = s1 * 1e-4, l12 * 0.01
        term = (2.0 * math.pi * f12 * l_m / _C) ** 2
        s2_m2 = s1_m2 / (1.0 + term)
        computed_value = round(s2_m2 * 1e4, 4)
        computed_param = "s2_cm2"

    elif s2 is not None and l12 is not None and f12 is not None:
        s2_m2, l_m = s2 * 1e-4, l12 * 0.01
        term = (2.0 * math.pi * f12 * l_m / _C) ** 2
        s1_m2 = s2_m2 / (1.0 + term)
        computed_value = round(s1_m2 * 1e4, 4)
        computed_param = "s1_cm2"

    else:
        raise HTTPException(status_code=422, detail="Invalid parameter combination")

    # Area profile (20 points)
    N = 20
    area_profile: list[tuple[float, float]] = []
    for i in range(N + 1):
        frac = i / N
        x_m = frac * l_m
        area_m2 = _catenoidal_area_at(s1_m2, s2_m2, l_m, x_m)
        area_profile.append((round(frac, 4), round(area_m2 * 1e4, 4)))

    # System volume estimate
    horn_vol_l = _catenoidal_horn_volume_l(s1_m2, s2_m2, l_m)
    system_volume_l = round(horn_vol_l + _THROAT_CHAMBER_VOLUME_L, 4)

    return HornSegmentResponse(
        computed_param=computed_param,
        computed_value=computed_value,
        area_profile=area_profile,
        system_volume_l=system_volume_l,
    )
