"""Filter/EQ endpoints: /filter/apply, /filter/from-yaml."""

from pathlib import Path

import numpy as np
import yaml as _yaml
from fastapi import APIRouter, HTTPException
from pyhorn_api.schemas import (
    FilterBand,
    FilterApplyRequest,
    FilterApplyResponse,
    FilterFromYamlRequest,
    FilterFromYamlResponse,
)

from ._shared import _apply_filter_bands

router = APIRouter(prefix="/filter", tags=["filter"])


@router.post("/apply", response_model=FilterApplyResponse)
def filter_apply(req: FilterApplyRequest):
    """Apply a cascade of filter bands to a baseline horn response.

    Each band computes a filter transfer function H(jω) and its magnitude
    (in dB) is added to the baseline SPL — standard post-processing approach
    used by Hornresp's Filter Wizard.

    Supported filter types: lowpass, highpass, bandpass, peaking_eq,
    highshelf, lowshelf, le_cleach.
    """
    freqs = np.array(req.frequencies, dtype=float)
    spl = np.array(req.baseline_spl, dtype=float)
    imp = np.array(req.baseline_impedance, dtype=float)
    phase = np.array(req.baseline_phase, dtype=float)

    if not (len(freqs) == len(spl) == len(imp) == len(phase)):
        raise HTTPException(
            status_code=422,
            detail="frequencies, baseline_spl, baseline_impedance, baseline_phase must have the same length",
        )
    if len(freqs) < 2:
        raise HTTPException(status_code=422, detail="Need at least 2 frequency points")

    fmax = freqs[-1] if len(freqs) > 0 else 20000.0
    fs = max(fmax * 10.0, 44100.0)

    filt_spl, filt_imp, filt_phase, filt_mag_db = _apply_filter_bands(
        freqs, spl, imp, phase, req.filter_bands, fs=fs
    )

    return FilterApplyResponse(
        filtered_spl=filt_spl,
        filtered_impedance=filt_imp,
        filtered_phase=filt_phase,
        filter_magnitude_db=filt_mag_db,
    )


@router.post("/from-yaml", response_model=FilterFromYamlResponse)
def filter_from_yaml(req: FilterFromYamlRequest):
    """
    Apply filter bands from a YAML config file to a baseline horn response.

    Reads ``filter_bands`` from the YAML file at ``yaml_path`` and applies
    them to the baseline data using :func:`_apply_filter_bands`.

    Expected YAML format::

        filter_bands:
          - type: "lowpass"
            frequency: 4000
            q: 0.7
            order: 2
            enabled: true
          - type: "peaking_eq"
            frequency: 2500
            q: 1.4
            gain_db: 3.0
            order: 2
            enabled: true

    Parameters
    ----------
    yaml_path : str — path to the YAML filter config file
    frequencies, baseline_spl, baseline_impedance, baseline_phase :
        baseline horn response data (same length arrays)

    Returns
    -------
    FilterFromYamlResponse with filtered data and count of applied bands
    """
    # Security: resolve path, reject path-traversal patterns, require readable file
    try:
        yaml_path = Path(req.yaml_path).expanduser().resolve()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid yaml_path")

    if ".." in req.yaml_path:
        raise HTTPException(status_code=400, detail="yaml_path must not contain '..'")

    if not yaml_path.exists():
        raise HTTPException(status_code=404, detail=f"Filter YAML not found: {yaml_path}")

    if not yaml_path.is_file():
        raise HTTPException(status_code=400, detail="yaml_path must be a file")

    try:
        with open(yaml_path) as fh:
            filter_data = _yaml.safe_load(fh)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse YAML: {exc}")

    band_list = filter_data.get("filter_bands", []) if isinstance(filter_data, dict) else []
    if not band_list:
        raise HTTPException(status_code=422, detail="YAML must contain a non-empty 'filter_bands' list")

    bands: list[FilterBand] = [
        FilterBand(
            type=b.get("type", "peaking_eq"),
            frequency=float(b.get("frequency", 1000)),
            q=float(b.get("q", 1.0)),
            gain_db=float(b.get("gain_db", 0.0)),
            order=int(b.get("order", 2)),
            enabled=b.get("enabled", True),
        )
        for b in band_list
    ]

    freqs = np.array(req.frequencies, dtype=float)
    spl   = np.array(req.baseline_spl, dtype=float)
    imp   = np.array(req.baseline_impedance, dtype=float)
    phase = np.array(req.baseline_phase, dtype=float)

    if not (len(freqs) == len(spl) == len(imp) == len(phase)):
        raise HTTPException(
            status_code=422,
            detail="frequencies, baseline_spl, baseline_impedance, baseline_phase must have the same length",
        )
    if len(freqs) < 2:
        raise HTTPException(status_code=422, detail="Need at least 2 frequency points")

    fmax = freqs[-1] if len(freqs) > 0 else 20000.0
    fs = max(fmax * 10.0, 44100.0)

    filt_spl, filt_imp, filt_phase, filt_mag_db = _apply_filter_bands(
        freqs, spl, imp, phase, bands, fs=fs
    )

    enabled_count = sum(1 for b in bands if b.enabled)

    return FilterFromYamlResponse(
        filtered_spl=filt_spl,
        filtered_impedance=filt_imp,
        filtered_phase=filt_phase,
        filter_magnitude_db=filt_mag_db,
        bands_applied=enabled_count,
    )
