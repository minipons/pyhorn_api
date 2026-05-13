"""File-system read/write endpoints: /fs/read, /fs/wavefront."""

from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException
from pyhorn_api.schemas import FsReadResponse, WavefrontListResponse

from ._shared import (
    _PYHORN_ROOT,
    _inject_segments_scalars,
    _validate_geometry_yaml,
)

router = APIRouter(prefix="/fs", tags=["files"])


@router.get("/read", response_model=FsReadResponse)
def fs_read(path: str):
    """Return raw file contents, auto-resolving project YAMLs to their geometry YAML.

    When the requested file is a **project YAML** (contains a ``geometry_path`` key),
    the referenced geometry YAML is fetched and returned instead — with the
    ``is_project_yaml`` flag set to ``True`` and ``geometry_path`` populated.

    Security: paths are resolved relative to the pyhorn repository root
    and must not escape that directory.
    """
    p = Path(path).expanduser().resolve()
    try:
        p.relative_to(_PYHORN_ROOT)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path outside allowed directory")
    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")
    if not p.is_file():
        raise HTTPException(status_code=400, detail="Not a regular file")

    raw = p.read_text(encoding="utf-8")

    # Auto-resolve project YAML → return the referenced geometry YAML instead
    try:
        data = yaml.safe_load(raw)
        if isinstance(data, dict) and data.get("geometry_path"):
            geo_raw = str(data["geometry_path"]).strip().strip("'\"").strip()
            geo_path = (p.parent / geo_raw).resolve()
            try:
                geo_path.relative_to(_PYHORN_ROOT)
            except ValueError:
                pass  # outside root — skip resolution
            else:
                if geo_path.exists() and geo_path.is_file():
                    geo_raw_content = geo_path.read_text(encoding="utf-8")
                    geo_raw_content = _inject_segments_scalars(geo_raw_content)
                    # Validate the resolved geometry YAML
                    geo_data = yaml.safe_load(geo_raw_content) or {}
                    missing = _validate_geometry_yaml(geo_data)
                    if missing:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Missing required field '{missing[0]}' in geometry YAML",
                        )
                    return FsReadResponse(
                        path=str(p),
                        geometry_path=str(geo_path),
                        content=geo_raw_content,
                        is_project_yaml=True,
                    )
    except HTTPException:
        raise
    except Exception:
        pass

    processed = _inject_segments_scalars(raw)

    # Validate raw geometry YAML when returned directly
    try:
        data = yaml.safe_load(processed) or {}
        # Detect driver vs geometry by presence of fs/qts vs throat_area
        is_geometry = (
            "throat_area" in data
            or "mouth_area" in data
            or "path_length" in data
            or "sections" in data
            or "rectangular_segments" in data
        )
        if is_geometry:
            missing = _validate_geometry_yaml(data)
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"Missing required field '{missing[0]}' in geometry YAML",
                )
    except HTTPException:
        raise
    except Exception:
        pass

    return FsReadResponse(path=str(p), content=processed, is_project_yaml=False)


@router.get("/wavefront", response_model=WavefrontListResponse)
def fs_wavefront_list(path: str):
    """List available wavefront PNG and GIF files in an output directory.

    Recursively scans the given directory for ``wavefront_<freq>Hz.png`` snapshot
    files and ``wavefront_animation_<freq>Hz.gif`` animation files, returning them
    grouped by frequency.

    Security: the path is resolved relative to the pyhorn repository root
    and must not escape that directory.
    """
    p = Path(path).expanduser().resolve()
    try:
        p.relative_to(_PYHORN_ROOT)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path outside allowed directory")
    if not p.is_dir():
        raise HTTPException(status_code=400, detail="Path is not a directory")

    snapshots: dict[str, str] = {}
    animations: dict[str, str] = {}

    for png in sorted(p.rglob("*.png")):
        stem = png.stem
        if stem.startswith("wavefront_") and not stem.startswith("wavefront_animation_"):
            freq = stem.replace("wavefront_", "").replace("Hz", "")
            snapshots[freq] = str(png)
        elif stem.startswith("wavefront_animation_"):
            freq = stem.replace("wavefront_animation_", "").replace("Hz", "")
            animations[freq] = str(png)

    frequencies = sorted(snapshots.keys(), key=lambda f: float(f))
    return WavefrontListResponse(
        frequencies=frequencies,
        snapshots=snapshots,
        animations=animations,
    )
