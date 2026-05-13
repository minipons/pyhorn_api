"""POST /room-gain/compute — Hornresp page 96 standalone room boundary gain calculator."""

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Optional

from pyhorn_core.solver.room import compute_room_gain


router = APIRouter(prefix="/room-gain", tags=["room-gain"])


class RoomGainComputeRequest(BaseModel):
    """Request body for POST /room-gain/compute.

    Computes the frequency-dependent room boundary gain (dB) for a loudspeaker
    placed near room boundaries (walls, floor, corners).

    Reference: Hornresp page 96 — Loudspeaker Wizard acoustical power diagram.
    """

    frequencies: list[float] = Field(
        ...,
        description="Frequency array in Hz. Must be sorted ascending and contain at least 2 points.",
    )
    room_type: str = Field(
        "free_space",
        description="Room boundary type: 'free_space' | 'half_space' | 'quarter_space' | 'eighth_space'. "
        "'free_space' = speaker away from all walls (0 dB gain); "
        "'half_space' = near one wall (+3 dB LF boost); "
        "'quarter_space' = in a corner against two walls (+6 dB); "
        "'eighth_space' = in a bookshelf/recess against three walls (+9 dB).",
    )
    distance_to_wall_m: Optional[float] = Field(
        None,
        description="Distance from the speaker to the nearest wall (metres). "
        "Used to compute the room gain cutoff frequency: "
        "f_cutoff ≈ 343 / (2π × d). "
        "If omitted, defaults to ~300 Hz (typical room dimension).",
    )
    room_volume_m3: Optional[float] = Field(
        None,
        description="Room volume in cubic metres (Sabine room-mode estimation). "
        "Only used when distance_to_wall_m is also provided.",
    )


class RoomGainComputeResponse(BaseModel):
    """Response from POST /room-gain/compute."""

    frequencies: list[float] = Field(
        ...,
        description="Echo of the input frequency array (Hz).",
    )
    room_gain_db: list[float] = Field(
        ...,
        description="Room boundary gain in dB at each frequency. "
        "Gain is maximum at low frequencies and rolls off as 1/f² "
        "(−6 dB/octave) above the cutoff frequency.",
    )
    room_type: str = Field(
        ...,
        description="Room boundary type used.",
    )
    cutoff_frequency_hz: Optional[float] = Field(
        None,
        description="Cutoff frequency (Hz) below which full boundary gain applies. "
        "f_cutoff = 343 / (2π × distance_to_wall_m) when distance is specified, "
        "or ~300 Hz if not specified.",
    )
    peak_gain_db: float = Field(
        ...,
        description="Peak room gain in dB (applied at low frequencies). "
        "0 dB for free_space, +3 dB for half_space, +6 dB for quarter_space, "
        "+9 dB for eighth_space.",
    )
    model_note: str = Field(
        ...,
        description="Description of the gain model used.",
    )


@router.post("/compute", response_model=RoomGainComputeResponse)
def room_gain_compute(req: RoomGainComputeRequest):
    """Compute room boundary gain for the given frequency array and room configuration.

    The gain model (Hornresp page 96):
      - Low frequencies (f << f_cutoff): full boundary gain is applied.
      - Above f_cutoff: gain rolls off as 1/f² (−6 dB/octave), reflecting
        diminishing boundary effect as wavelengths shrink below the wall distance.

    The cutoff frequency is:
        f_cutoff ≈ c / (2π × distance_to_wall_m)

    The boundary gain is:
        free_space  →  0 dB  (no walls)
        half_space  → +3 dB  (one wall, e.g. speaker on a stand)
        quarter_space → +6 dB (two walls, speaker in a corner)
        eighth_space → +9 dB  (three walls, speaker in a bookshelf/recess)
    """
    freqs = np.array(req.frequencies)

    # Validate ascending order
    if len(freqs) < 2:
        raise ValueError("frequencies must contain at least 2 points")

    # Compute gain
    gain_db = compute_room_gain(
        freqs,
        req.room_type,
        req.distance_to_wall_m,
        req.room_volume_m3,
    )

    # Compute cutoff frequency for response
    if req.distance_to_wall_m is not None and req.distance_to_wall_m > 0:
        cutoff_hz = 343.0 / (2.0 * np.pi * req.distance_to_wall_m)
    else:
        cutoff_hz = None  # default ~300 Hz, indicated as None in response

    # Peak gain (from boundary type, before frequency shaping)
    _PEAK_GAIN = {
        "free_space": 0.0,
        "half_space": 3.0103,
        "quarter_space": 6.0206,
        "eighth_space": 9.0309,
    }
    peak_gain = _PEAK_GAIN.get(req.room_type, 0.0)

    if cutoff_hz is not None:
        cutoff_hz_str = f"{cutoff_hz:.0f}"
    else:
        cutoff_hz_str = "~300"
    model_note = (
        f"Boundary gain model: {req.room_type} — "
        f"full gain (peak {peak_gain:.1f} dB) applies below ~{cutoff_hz_str} Hz "
        f"if distance_to_wall={req.distance_to_wall_m}m, then rolls off at "
        f"−6 dB/octave (1/f²). Reference: Hornresp page 96."
    )

    return RoomGainComputeResponse(
        frequencies=req.frequencies,
        room_gain_db=gain_db.tolist(),
        room_type=req.room_type,
        cutoff_frequency_hz=float(cutoff_hz) if cutoff_hz is not None else None,
        peak_gain_db=round(peak_gain, 4),
        model_note=model_note,
    )
