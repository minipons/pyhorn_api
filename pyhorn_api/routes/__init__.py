"""Combined API router — aggregates all route modules."""

from fastapi import APIRouter

from .health import router as health_router
from .projects import router as projects_router
from .simulate import router as simulate_router
from .hornresp import router as hornresp_router
from .synthesize import router as synthesize_router
from .spectrogram import router as spectrogram_router
from .fs import router as fs_router
from .wavefront import router as wavefront_router
from .chamber_wizard import router as chamber_wizard_router
from .throat_adapter import router as throat_adapter_router
from .filter import router as filter_router
from .registry import router as registry_router
from .resize import router as resize_router
from .horn_synthesis import router as horn_synthesis_router
from .room import router as room_router
from .horn_segment import router as horn_segment_router

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(projects_router)
api_router.include_router(simulate_router)
api_router.include_router(hornresp_router)
api_router.include_router(synthesize_router)
api_router.include_router(spectrogram_router)
api_router.include_router(fs_router)
api_router.include_router(wavefront_router)
api_router.include_router(chamber_wizard_router)
api_router.include_router(throat_adapter_router)
api_router.include_router(filter_router)
api_router.include_router(registry_router)

api_router.include_router(resize_router)
api_router.include_router(horn_synthesis_router)
api_router.include_router(room_router)
api_router.include_router(horn_segment_router)
