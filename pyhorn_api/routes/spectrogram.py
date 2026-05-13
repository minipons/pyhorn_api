"""Spectrogram endpoints: compute."""



import numpy as np
from fastapi import APIRouter, HTTPException
from pyhorn_api.schemas import (
    SpectrogramRequest,
    SpectrogramResponse,
)

from pyhorn_core.solver.spectrogram import compute_spectrogram

router = APIRouter(prefix="/spectrogram", tags=["spectrogram"])


@router.post("/compute", response_model=SpectrogramResponse)
def spectrogram_compute(req: SpectrogramRequest):
    """Compute a spectrogram (STFT) from a complex pressure frequency spectrum.

    Returns JSON arrays of time (ms), frequency bins (Hz), and the 2-D dB SPL
    spectrogram matrix — suitable for custom rendering in the browser or elsewhere.
    """
    frequencies = np.array(req.frequencies)
    pressure = np.array(req.pressure_real) + 1j * np.array(req.pressure_imag)

    if len(frequencies) < 2:
        raise HTTPException(status_code=422, detail="Need at least 2 frequency points.")
    if req.overlap < 0 or req.overlap >= 1:
        raise HTTPException(status_code=422, detail="overlap must be in [0, 1).")

    time_ms, freq_bins, spec_db = compute_spectrogram(
        frequencies,
        pressure,
        window_ms=req.window_ms,
        overlap=req.overlap,
    )

    return SpectrogramResponse(
        time_ms=time_ms.tolist(),
        frequencies=freq_bins.tolist(),
        spectrogram_db=spec_db.tolist(),
    )


