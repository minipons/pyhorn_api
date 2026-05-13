"""GET /projects — list available project YAML files."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pyhorn_api.schemas import ProjectSummary, ProjectsResponse

from ._shared import _DEFAULT_PROJECTS_DIR, _parse_yaml, _resolve_geometry_yaml

router = APIRouter(tags=["projects"])


@router.get("/projects", response_model=ProjectsResponse)
def list_projects(
    directory: str | None = None,
    base_path: str | None = None,
):
    """List available project YAML files.

    Scans ``directory`` (default: ``<pyhorn-root>/projects/``) for ``*.yaml`` files
    and returns one summary entry per file with name, enclosure type, and key
    geometry parameters.

    The endpoint detects when a project file uses ``geometry_path`` to point to an
    external geometry YAML — in that case geometry parameters are resolved from
    that referenced file and ``throat_area_cm2``, ``mouth_area_cm2``, and
    ``path_length_m`` are populated.
    """
    root: Path
    if base_path:
        root = Path(base_path)
    elif directory:
        root = Path(directory)
    else:
        root = _DEFAULT_PROJECTS_DIR

    # Security: resolve the path and guard against path traversal.
    # Reject paths that escape the allowed area via ".." components
    # (e.g. /tmp/../../../etc → /etc, which is a real dir but outside allowed scope).
    try:
        resolved_root = root.resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path: {exc}") from exc

    default_root = _DEFAULT_PROJECTS_DIR.resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()

    in_repo = str(resolved_root).startswith(str(default_root))
    in_temp = str(resolved_root).startswith(str(temp_root))
    if not in_repo and not in_temp:
        raise HTTPException(
            status_code=400,
            detail=f"Directory must be within the pyhorn root or system temp: {resolved_root}",
        )

    if not resolved_root.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {resolved_root}")

    summaries: list[ProjectSummary] = []
    for yaml_path in sorted(root.glob("*.yaml")):
        data = _parse_yaml(yaml_path)
        name = str(data.get("name", yaml_path.stem))
        geo = _resolve_geometry_yaml(yaml_path, data)

        enclosure_type = (
            geo.get("enclosure_type") or data.get("enclosure_type") or None
        )
        if isinstance(enclosure_type, list):
            enclosure_type = None

        throat_area_cm2: float | None = None
        mouth_area_cm2: float | None = None
        path_length_m: float | None = None
        ta = geo.get("throat_area") or data.get("throat_area")
        ma = geo.get("mouth_area") or data.get("mouth_area")
        pl = geo.get("path_length") or data.get("path_length")
        if ta is not None:
            throat_area_cm2 = float(ta) * 10_000
        if ma is not None:
            mouth_area_cm2 = float(ma) * 10_000
        if pl is not None:
            path_length_m = float(pl)

        rear_ch = data.get("rear_chamber") or geo.get("rear_chamber")
        throat_ch = data.get("throat_chamber") or geo.get("throat_chamber")
        vented = data.get("vented_box") or geo.get("vented_box")

        summaries.append(
            ProjectSummary(
                name=name,
                filename=yaml_path.name,
                path=str(yaml_path.resolve()),
                modified_ms=int(yaml_path.stat().st_mtime * 1000),
                enclosure_type=enclosure_type,
                throat_area_cm2=throat_area_cm2,
                mouth_area_cm2=mouth_area_cm2,
                path_length_m=path_length_m,
                has_rear_chamber=bool(rear_ch),
                has_throat_chamber=bool(throat_ch),
                has_vented_box=bool(vented),
            )
        )

    return ProjectsResponse(
        projects=summaries,
        total=len(summaries),
        base_path=str(root.resolve()),
    )
