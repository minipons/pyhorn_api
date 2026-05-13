"""Registry API endpoints for pyhorn API."""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional

from pyhorn_registry import Registry, RegistryEntry

router = APIRouter(prefix="/registry", tags=["registry"])
_registry: Optional[Registry] = None


def _reg() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry


# ─── Schemas ──────────────────────────────────────────────────────────────────


class RegistryEntryOut(BaseModel):
    name: str
    kind: str
    description: str
    tags: list[str]
    created: str
    modified: str
    file_path: str

    @classmethod
    def from_entry(cls, e: RegistryEntry) -> "RegistryEntryOut":
        return cls(
            name=e.name,
            kind=e.kind,
            description=e.description,
            tags=e.tags,
            created=e.created,
            modified=e.modified,
            file_path=e.file_path,
        )


class AddRequest(BaseModel):
    name: str
    kind: str  # "driver" | "project"
    description: str = ""
    tags: list[str] = []
    file_path: str  # absolute path to the source YAML


class UpdateMetadataRequest(BaseModel):
    description: Optional[str] = None
    tags: Optional[list[str]] = None


class FileContentResponse(BaseModel):
    name: str
    kind: str
    data: dict


# ─── Routes ───────────────────────────────────────────────────────────────────


@router.get("/", response_model=list[RegistryEntryOut])
def list_entries(kind: Optional[str] = Query(None, description="Filter by 'driver' or 'project'")):
    """List all registered drivers and/or projects."""
    return [RegistryEntryOut.from_entry(e) for e in _reg().list(kind=kind)]


@router.get("/{name}", response_model=RegistryEntryOut)
def get_entry(name: str):
    """Get a single entry by name."""
    e = _reg().get(name)
    if e is None:
        raise HTTPException(status_code=404, detail=f"No entry named '{name}'")
    return RegistryEntryOut.from_entry(e)


@router.post("/add", response_model=RegistryEntryOut)
def add_entry(req: AddRequest):
    """Add a driver or project to the registry (copies the file)."""
    from pathlib import Path
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"File not found: {path}")
    try:
        entry = _reg().add(
            name=req.name,
            kind=req.kind,
            source_path=path,
            description=req.description,
            tags=req.tags,
            copy=True,
        )
        return RegistryEntryOut.from_entry(entry)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.delete("/{name}")
def remove_entry(name: str, delete_file: bool = Query(False)):
    """Remove an entry. Set delete_file=true to also delete the YAML file."""
    try:
        _reg().remove(name, delete_file=delete_file)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No entry named '{name}'")
    return {"ok": True}


@router.patch("/{name}/metadata", response_model=RegistryEntryOut)
def update_metadata(name: str, req: UpdateMetadataRequest):
    """Update description and/or tags."""
    try:
        entry = _reg().update_metadata(
            name,
            description=req.description,
            tags=req.tags,
        )
        return RegistryEntryOut.from_entry(entry)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No entry named '{name}'")


@router.get("/{name}/file", response_model=FileContentResponse)
def get_file(name: str):
    """Load and return the YAML file contents for a registered entry."""
    try:
        data = _reg().load_yaml(name)
        e = _reg().get(name)
        return FileContentResponse(name=e.name, kind=e.kind, data=data)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No entry or file for '{name}'")


@router.put("/{name}/file")
def save_file(name: str, data: dict):
    """Write updated YAML data to a registered entry's file."""
    try:
        _reg().save_yaml(name, data)
        return {"ok": True}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No entry named '{name}'")


@router.get("/{name}/resolve")
def resolve_path(name: str):
    """Return the absolute file path for a registered entry."""
    path = _reg().resolve_path(name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"No entry named '{name}'")
    return {"name": name, "path": str(path)}