"""POST /throat-adapter/compute — compute throat adapter geometry."""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from pyhorn_core.solver.adapter import compute_throat_adapter, throat_adapter_profile
from pyhorn_api.schemas import ThroatAdapterComputeRequest, ThroatAdapterComputeResponse, ThroatAdapterProfileResponse

router = APIRouter(prefix="/throat-adapter", tags=["throat-adapter"])


class ThroatAdapterExportResponse(BaseModel):
    """Response from GET /throat-adapter/export — a ready-to-paste YAML snippet."""
    yaml: str


@router.post("/compute", response_model=ThroatAdapterComputeResponse)
def throat_adapter_compute(req: ThroatAdapterComputeRequest):
    """Compute a throat adapter geometry and return its profile.

    Accepts diameters in mm, converts to metres internally.
    If length_mm is not provided the geometric minimum is used.
    """
    try:
        length_m = req.length_mm / 1000.0 if req.length_mm is not None else None
        adapter = compute_throat_adapter(
            D1=req.D1_mm / 1000.0,
            D2=req.D2_mm / 1000.0,
            A1_deg=req.A1_deg,
            A2_deg=req.A2_deg,
            profile_type=req.profile_type,
            length=length_m,
        )

        # Minimum length (without explicit length override)
        min_adapter = compute_throat_adapter(
            D1=req.D1_mm / 1000.0,
            D2=req.D2_mm / 1000.0,
            A1_deg=req.A1_deg,
            A2_deg=req.A2_deg,
            profile_type=req.profile_type,
            length=None,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    profile = throat_adapter_profile(adapter, n_points=101)

    return ThroatAdapterComputeResponse(
        ap1_m2=adapter.ap1,
        lpt_m=adapter.lpt,
        minimum_length_m=min_adapter.lpt,
        profile_type=adapter.type,
        profile={
            "x": profile["x"].tolist(),
            "area": profile["area"].tolist(),
            "diam": profile["diam"].tolist(),
            "A0": profile["A0"],
            "Ap1": profile["Ap1"],
        },
    )


@router.get("/export", response_model=ThroatAdapterExportResponse)
def throat_adapter_export(
    D1_mm: float = Query(..., description="Input diameter (throat chamber side) in mm"),
    D2_mm: float = Query(..., description="Output diameter (horn throat side) in mm"),
    A1_deg: float = Query(..., description="Input side flare half-angle in degrees"),
    A2_deg: float = Query(..., description="Output side flare half-angle in degrees"),
    profile_type: str = Query(..., description="Profile type: cylindrical, conical, exponential, parabolic"),
    length_mm: float = Query(None, description="Explicit adapter length in mm (None = geometric minimum)"),
):
    """Compute a throat adapter and return a ready-to-paste YAML snippet.

    Same parameters as /throat-adapter/compute but returns a YAML-formatted string
    with throat_adapter section ready to paste into a project YAML file.
    """
    try:
        length_m = length_mm / 1000.0 if length_mm is not None else None
        adapter = compute_throat_adapter(
            D1=D1_mm / 1000.0,
            D2=D2_mm / 1000.0,
            A1_deg=A1_deg,
            A2_deg=A2_deg,
            profile_type=profile_type,
            length=length_m,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    yaml_str = (
        f"throat_adapter:\n"
        f"  type: {adapter.type}\n"
        f"  ap1: {adapter.ap1:.5f}  # m²\n"
        f"  lpt: {adapter.lpt:.4f}  # m\n"
    )
    return ThroatAdapterExportResponse(yaml=yaml_str)


@router.get("/profile", response_model=ThroatAdapterProfileResponse)
def throat_adapter_profile_endpoint(
    d1: float = Query(..., description="Input diameter (throat chamber side) in mm"),
    d2: float = Query(..., description="Output diameter (horn throat side) in mm"),
    a1: float = Query(..., description="Input side flare half-angle in degrees"),
    a2: float = Query(..., description="Output side flare half-angle in degrees"),
    type: str = Query(..., description="Profile type: cylindrical, conical, exponential, parabolic"),
    n_points: int = Query(101, description="Number of cross-section samples in the profile"),
):
    """Quick throat adapter profile preview.

    Computes the adapter geometry and returns the raw profile arrays
    (x positions, areas, diameters) without the full compute response overhead.
    """
    try:
        adapter = compute_throat_adapter(
            D1=d1 / 1000.0,
            D2=d2 / 1000.0,
            A1_deg=a1,
            A2_deg=a2,
            profile_type=type,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    profile = throat_adapter_profile(adapter, n_points=n_points)
    return ThroatAdapterProfileResponse(
        x=profile["x"].tolist(),
        area=profile["area"].tolist(),
        diam=profile["diam"].tolist(),
        A0=profile["A0"],
        Ap1=profile["Ap1"],
    )
