"""POST /wavefront/compute — 2-D Helmholtz wave simulator."""

import warnings

import numpy as np
from fastapi import APIRouter, HTTPException
from pyhorn_core.solver.wavefront import (
    boundary_condition_mask,
    solve_2d_wave_pml,
    ka_warning,
)
from pyhorn_api.schemas import WavefrontComputeRequest, WavefrontComputeResponse

router = APIRouter(prefix="/wavefront", tags=["wavefront"])


@router.post("/compute", response_model=WavefrontComputeResponse)
def wavefront_compute(req: WavefrontComputeRequest):
    """Solve the 2-D Helmholtz equation for a horn geometry at a given frequency.

    This endpoint runs the pyhorn wavefront simulator: a sparse finite-difference
    solution of the 2-D Helmholtz equation (∇²p + k²p = 0) with PML absorbing
    boundary conditions.  It returns the complex pressure field as JSON arrays,
    which the caller can render as a colormap.

    Use this to:
      - Verify where the 1-D TMM assumption breaks down (k·a ≥ 0.5)
      - Visualise wavefronts, diffraction around bends, mouth radiation patterns
      - Identify standing-wave resonance nodes inside the horn

    The k·a validity message tells you whether the 1-D horn model is
    trustworthy at the requested frequency.
    """
    # Build coordinate array
    coords = np.asarray(req.coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise HTTPException(
            status_code=422,
            detail="coordinates must be a list of [x, y] pairs in metres",
        )

    # Grid bounds (tight bounding box + 25 mm margin)
    margin = 0.025
    x_min = float(coords[:, 0].min() - margin)
    x_max = float(coords[:, 0].max() + margin)
    y_min = float(coords[:, 1].min() - margin)
    y_max = float(coords[:, 1].max() + margin)

    mesh_x_arr = np.linspace(x_min, x_max, req.nx)
    mesh_y_arr = np.linspace(y_min, y_max, req.ny)
    mesh_xx, mesh_yy = np.meshgrid(mesh_x_arr, mesh_y_arr)

    # Boundary mask
    walls = boundary_condition_mask(
        coords, mesh_xx, mesh_yy, wall_thickness=req.wall_thickness
    )

    # Source position
    if req.source_x is not None and req.source_y is not None:
        source_x = float(req.source_x)
        source_y = float(req.source_y)
    else:
        source_x = float(np.mean(coords[:, 0]))
        source_y = float(np.mean(coords[:, 1]))

    # Solve
    grid = solve_2d_wave_pml(
        mesh_x=mesh_xx,
        mesh_y=mesh_yy,
        source_x=source_x,
        source_y=source_y,
        frequency=req.frequency,
        boundary_mask=walls,
        pml_width=req.pml_width,
    )

    # k·a validity check
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ka_msg = ka_warning(grid.pressure_field, mesh_xx, mesh_yy, req.frequency)
    ka_validity = (
        ka_msg.strip()
        if ka_msg
        else f"k·a < 0.5 — 1-D horn assumption valid at {req.frequency:.1f} Hz."
    )

    # Serialise 2-D arrays to JSON (row-major lists)
    p_mag = np.abs(grid.pressure_field)
    p_real = grid.pressure_field.real

    return WavefrontComputeResponse(
        frequency_hz=req.frequency,
        k_radm=float(grid.k),
        nx=grid.nx,
        ny=grid.ny,
        dx_m=float(grid.dx),
        dy_m=float(grid.dy),
        mesh_x=mesh_xx.tolist(),
        mesh_y=mesh_yy.tolist(),
        p_magnitude=p_mag.tolist(),
        p_real=p_real.tolist(),
        horn_polygon_m=coords.tolist(),
        source_x_m=source_x,
        source_y_m=source_y,
        ka_validity=ka_validity,
    )
