"""POST /hornresp — solve Hornresp parameters for any profile type."""

from fastapi import APIRouter, HTTPException
from pyhorn_api.schemas import HornrespRequest, HornrespResponse


router = APIRouter(tags=["utilities"])


@router.post("/hornresp", response_model=HornrespResponse)
def hornresp(req: HornrespRequest):
    """Solve Hornresp parameters for any profile type (Con/Exp/Par/Cat/Hyp).

    Profile-specific parameter requirements:
      hyp:  Provide any 4 of S1, S2, F12, T, Hyp. The 5th is solved.
      exp:  Provide any 2 of S1, S2, F12, L12. The other two are solved.
      con:  Provide S1, S2, L12. F12 is N/A for conical.
      par:  Provide S1, S2, L12. F12 is N/A for parabolic.
      cat:  Provide S1, S2, L12. F12 is derived from catenoidal geometry.
    """
    from pyhorn_core.solver.hornresp import solve_hornresp_profile

    try:
        solved = solve_hornresp_profile(
            profile_type=req.profile_type,
            s1_cm2=req.s1,
            s2_cm2=req.s2,
            f12_hz=req.f12,
            t=req.t,
            hyp_cm=req.hyp,
            l12_cm=req.l12,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return HornrespResponse(
        enclosure_type=req.enclosure_type,
        s1_cm2=solved["s1_cm2"],
        s2_cm2=solved["s2_cm2"],
        l12_cm=solved["l12_cm"],
        f12_hz=solved["f12_hz"],
        t=solved["t"],
        hyp_cm=solved.get("hyp_cm"),
        path_length_m=solved["path_length_m"],
        throat_area_m2=solved["throat_area_m2"],
        mouth_area_m2=solved["mouth_area_m2"],
        u=solved["u"],
        flare_constant_m=solved["flare_constant_m"],
        profile_type=solved["profile_type"],
    )
