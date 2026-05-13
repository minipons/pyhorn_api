"""POST /resize/compute — proportional horn + driver scaling (Hornresp page 68)."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import yaml

from pyhorn_core.config.models import DriverSpecs, HornGeometry
from pyhorn_core.solver.resize import apply_resize

router = APIRouter(prefix="/resize", tags=["resize"])


class ResizeComputeRequest(BaseModel):
    """Request body for POST /resize/compute."""
    geometry_yaml: str = Field(..., description="Raw YAML string for the horn geometry")
    driver_yaml: str = Field(..., description="Raw YAML string for the driver specs")
    resize_factor: float = Field(..., description="Linear scale factor (>0; >1 larger, <1 smaller)")
    adjust_sd: bool = Field(True, description="Scale driver Sd by factor² (default True)")
    adjust_re: bool = Field(False, description="Scale driver Re by factor² (default False)")


class ResizeComputeResponse(BaseModel):
    """Response from POST /resize/compute."""
    geometry_yaml: str = Field(..., description="Resized horn geometry as YAML string")
    driver_yaml: str = Field(..., description="Resized driver specs as YAML string")
    factor: float = Field(..., description="The resize factor applied")


def _serialize_horn_geometry(horn: HornGeometry) -> str:
    """Serialize a HornGeometry to a YAML string."""
    def _round_list(lst, decimals=4):
        return [round(v, decimals) for v in lst] if lst else []

    data = {"enclosure_type": horn.enclosure_type}
    if horn.throat_area > 0:
        data["throat_area"] = round(horn.throat_area, 8)
    if horn.mouth_area > 0:
        data["mouth_area"] = round(horn.mouth_area, 8)
    if horn.path_length > 0:
        data["path_length"] = round(horn.path_length, 6)
    if horn.width is not None:
        data["width"] = round(horn.width, 6)
    if horn.lrc > 0:
        data["lrc"] = round(horn.lrc, 6)
    if horn.vrc > 0:
        data["vrc"] = round(horn.vrc, 8)
    if horn.vtc > 0:
        data["vtc"] = round(horn.vtc, 8)
    if horn.atc > 0:
        data["atc"] = round(horn.atc, 8)
    if horn.lpt > 0:
        data["lpt"] = round(horn.lpt, 6)
    if horn.ap1 > 0:
        data["ap1"] = round(horn.ap1, 8)
    if horn.enclosure_dims:
        data["enclosure_dims"] = _round_list(horn.enclosure_dims)
    if horn.driver_coord:
        data["driver_coord"] = _round_list(horn.driver_coord)
    if horn.coordinates:
        data["coordinates"] = [[round(x, 5), round(y, 5)] for x, y in horn.coordinates]
    if horn.conical_segments:
        data["conical_segments"] = [
            [round(v, 6) if i < 3 else v for i, v in enumerate(seg)]
            for seg in horn.conical_segments
        ]
    if horn.rectangular_segments:
        data["rectangular_segments"] = [
            [round(v, 6) if i < 5 else v for i, v in enumerate(seg)]
            for seg in horn.rectangular_segments
        ]
    if horn.segments:
        data["segments"] = [
            [round(v, 6) if i < 2 else v for i, v in enumerate(seg)]
            for seg in horn.segments
        ]
    if horn.bends:
        data["bends"] = [[round(a, 8), round(b, 8)] for a, b in horn.bends]
    if horn.discretisation:
        data["discretisation"] = horn.discretisation
    if horn.bend_angles:
        data["bend_angles"] = [round(a, 4) for a in horn.bend_angles]
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


def _serialize_driver_specs(driver: DriverSpecs) -> str:
    """Serialize a DriverSpecs to a YAML string."""
    fields = [
        "fs", "qts", "qes", "qms", "vas", "re", "bl", "mms", "cms",
        "rms", "sd", "voltage", "le", "xmax", "alpha_re",
    ]
    data = {}
    for f in fields:
        val = getattr(driver, f, None)
        if val is not None and val != 0.0:
            data[f] = round(val, 8) if f != "alpha_re" else val
    if driver.le_freq_dependency:
        data["le_freq_dependency"] = True
        data["le_f_ref"] = round(driver.le_f_ref, 2)
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


@router.post("/compute", response_model=ResizeComputeResponse)
def resize_compute(req: ResizeComputeRequest):
    """Resize Wizard — scale a horn geometry and driver proportionally.

    Accepts raw YAML strings for geometry and driver, applies the resize factor,
    and returns the resized YAML strings.

    Scaling rules (Hornresp page 68):
      - Throat/mouth area (S1, S2)  → × resize_factor²
      - Path length (L12)            → × resize_factor
      - Driver Sd                   → × resize_factor²  (--adjust-sd/--no-adjust-sd)
      - Driver Re                   → × resize_factor²  (default: False)
      - Driver Mms, BL, CMS, RMS, VAS → UNCHANGED
    """
    if req.resize_factor <= 0:
        raise HTTPException(status_code=400, detail="resize_factor must be positive")

    try:
        geometry_data = yaml.safe_load(req.geometry_yaml)
        driver_data = yaml.safe_load(req.driver_yaml)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"Invalid YAML: {e}")

    horn = HornGeometry(**{
        k: v for k, v in geometry_data.items()
        if k in HornGeometry.__dataclass_fields__
    })
    driver = DriverSpecs(**{
        k: v for k, v in driver_data.items()
        if k in DriverSpecs.__dataclass_fields__
    })

    resized_geo, resized_driver = apply_resize(
        horn, driver, req.resize_factor,
        adjust_sd=req.adjust_sd, adjust_re=req.adjust_re
    )

    return ResizeComputeResponse(
        geometry_yaml=_serialize_horn_geometry(resized_geo),
        driver_yaml=_serialize_driver_specs(resized_driver),
        factor=req.resize_factor,
    )
