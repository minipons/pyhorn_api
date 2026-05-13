"""GET /health — service health check."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Return service health status."""
    return {"status": "ok", "service": "pyhorn_api"}
