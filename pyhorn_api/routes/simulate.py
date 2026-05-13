"""POST /simulate — run horn acoustic simulation."""

import yaml
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError
from pyhorn_api.schemas import SimulateRequest, SimulateResponse, DriverSpecsIn, HornGeometryIn

from pyhorn_core.solver.models import horn_response
from pyhorn_core.solver.room import compute_room_gain

from ._shared import (
    _compute_piston_off_axis_spl,
    _compute_radiation_summary,
    _DEFAULT_OFF_AXIS_ANGLES,
)

router = APIRouter(tags=["simulation"])


def _parse_yaml(raw: str) -> dict:
    try:
        return yaml.safe_load(raw) or {}
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid YAML in driver_config or horn_config")


def _human_readable_validation_error(exc: ValidationError, section: str) -> str:
    """Build a user-friendly message from a Pydantic ValidationError."""
    missing = []
    for err in exc.errors():
        loc = err.get("loc", ())
        field = str(loc[-1]) if loc else "unknown"
        msg = err.get("msg", "").strip()
        input_type = err.get("type", "")
        # Detect truly missing (not just wrong type) fields
        if "missing" in input_type or "field required" in msg.lower():
            missing.append(field)
    if missing:
        fields_str = ", ".join(f"'{f}'" for f in missing)
        return (
            f"Missing required field(s) {fields_str} in {section}. "
            f"Please check your YAML."
        )
    # Fallback: generic summary of the first error
    first = exc.errors()[0] if exc.errors() else {}
    msg = first.get("msg", str(exc))
    loc = first.get("loc", ())
    field = str(loc[-1]) if loc else "field"
    return f"Invalid value for '{field}' in {section}: {msg}. Please check your YAML."


@router.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest):
    """Run the horn acoustic simulation and return frequency-domain results."""
    # Support UI compat: driver_config / horn_config as YAML strings
    if req.driver is None and req.driver_config:
        driver_data = _parse_yaml(req.driver_config)
        try:
            driver_in = DriverSpecsIn(**driver_data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=_human_readable_validation_error(exc, "driver T/S parameters")
            )
    else:
        driver_in = req.driver

    if req.horn is None and req.horn_config:
        horn_data = _parse_yaml(req.horn_config)
        try:
            horn_in = HornGeometryIn(**horn_data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=_human_readable_validation_error(exc, "horn geometry")
            )
    else:
        horn_in = req.horn

    if driver_in is None or horn_in is None:
        raise HTTPException(
            status_code=422,
            detail="Either 'driver'/'horn' objects or 'driver_config'/'horn_config' "
            "YAML strings must be provided.",
        )

    driver = driver_in.to_core()
    horn = horn_in.to_core()
    freqs = np.logspace(np.log10(req.fmin), np.log10(req.fmax), req.n_points)
    off_axis_angles = np.array(req.off_axis_angles or _DEFAULT_OFF_AXIS_ANGLES)

    # Normalise notch_frequencies: when notch_filter=True but no frequencies given,
    # use the same Hiro-characterised defaults as the CLI.
    _notch_frequencies = req.notch_frequencies
    if req.notch_filter and _notch_frequencies is None:
        _notch_frequencies = [1847.0, 2508.0, 2732.0, 2852.0, 2969.0]

    try:
        result = horn_response(
            freqs, driver, horn,
            off_axis_angles=off_axis_angles,
            fdd_mode=req.fdd_mode,
            fdd_fc=req.fdd_fc,
            fdd_dmax=req.fdd_dmax,
            notch_filter=req.notch_filter,
            notch_frequencies=_notch_frequencies,
            notch_q=req.notch_q,
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    off_axis_spl = _compute_piston_off_axis_spl(freqs, horn.mouth_area, off_axis_angles.tolist())
    radiation_summary = _compute_radiation_summary(freqs, result.spl, horn.mouth_area)

    # ── Room boundary gain (Hornresp page 96) ──────────────────────────────────
    if req.room_gain:
        room_gain_db = compute_room_gain(
            freqs,
            req.room_type,
            req.distance_to_wall_m,
            req.room_volume_m3,
        ).tolist()
        room_type_out = req.room_type
    else:
        room_gain_db = None
        room_type_out = None

    # ── Polyfill mass (Hornresp pages 73-74) ───────────────────────────────────
    # Sections with fr1 < 1000 Rayls/m and tal1 > 0 contain damping material.
    POLYFILL_DENSITY_KG_M3 = 15.0  # polyester fibre bulk density
    polyfill_mass_kg: float | None = None
    if horn.sections:
        total_mass = 0.0
        for sec in horn.sections:
            if sec.fr1 > 0 and sec.fr1 < 1000 and sec.tal1 > 0:
                volume_m3 = (sec.start_area + sec.end_area) / 2.0 * sec.length
                total_mass += volume_m3 * sec.tal1 * POLYFILL_DENSITY_KG_M3
        if total_mass > 0:
            polyfill_mass_kg = total_mass

    return SimulateResponse(
        freqs=freqs.tolist(),
        spl=result.spl.tolist(),
        impedance=np.abs(result.impedance).tolist(),
        impedance_real=result.impedance.real.tolist(),
        impedance_imag=result.impedance.imag.tolist(),
        impedance_phase_deg=(
            result.impedance_phase_deg.tolist()
            if result.impedance_phase_deg is not None
            else (np.angle(result.impedance) * 180.0 / np.pi).tolist()
        ),
        excursion=result.excursion.tolist(),
        ib_spl=result.ib_spl.tolist() if result.ib_spl is not None else None,
        direct_spl=result.direct_spl.tolist() if result.direct_spl is not None else None,
        horn_spl=result.horn_spl.tolist() if result.horn_spl is not None else None,
        phase_degrees=np.rad2deg(result.phase).tolist() if result.phase is not None else None,
        phase_deg=np.rad2deg(result.phase).tolist() if result.phase is not None else None,
        group_delay_ms=result.group_delay.tolist()
        if result.group_delay is not None
        else None,
        group_delay=result.group_delay.tolist()
        if result.group_delay is not None
        else None,
        group_delay_per_period=result.group_delay_per_period.tolist()
        if result.group_delay_per_period is not None
        else None,
        off_axis_spl=off_axis_spl,
        off_axis_angles=result.off_axis_angles.tolist()
        if result.off_axis_angles is not None
        else None,
        throat_impedance_real=result.throat_impedance.real.tolist()
        if result.throat_impedance is not None
        else None,
        throat_impedance_imag=result.throat_impedance.imag.tolist()
        if result.throat_impedance is not None
        else None,
        throat_impedance_magnitude=np.abs(result.throat_impedance).tolist()
        if result.throat_impedance is not None
        else None,
        numerical_artifacts=result.numerical_artifacts,
        segment_widths=result.segment_widths
        if result.segment_widths is not None
        else None,
        efficiency_pct=result.efficiency_pct.tolist()
        if result.efficiency_pct is not None
        else None,
        electrical_input_power=result.electrical_input_power.tolist()
        if result.electrical_input_power is not None
        else None,
        cone_velocity=result.cone_velocity.tolist()
        if result.cone_velocity is not None
        else None,
        cone_acceleration=result.cone_acceleration.tolist()
        if result.cone_acceleration is not None
        else None,
        diaphragm_pressure_total=(
            np.abs(result.diaphragm_pressure_total).tolist()
            if result.diaphragm_pressure_total is not None
            else None
        ),
        diaphragm_pressure_horn_side=(
            np.abs(result.diaphragm_pressure_horn_side).tolist()
            if result.diaphragm_pressure_horn_side is not None
            else None
        ),
        diaphragm_pressure_direct_side=(
            np.abs(result.diaphragm_pressure_direct_side).tolist()
            if result.diaphragm_pressure_direct_side is not None
            else None
        ),
        particle_velocity_throat=(
            result.particle_velocity_throat.tolist()
            if result.particle_velocity_throat is not None
            else None
        ),
        particle_velocity_mouth=(
            result.particle_velocity_mouth.tolist()
            if result.particle_velocity_mouth is not None
            else None
        ),
        particle_velocity_port=(
            result.particle_velocity_port.tolist()
            if result.particle_velocity_port is not None
            else None
        ),
        radiation_angle=result.radiation_angle,
        direction_index=[row.tolist() for row in result.direction_index]
        if result.direction_index is not None
        else None,
        radiation_summary=radiation_summary if radiation_summary else None,
        room_gain_db=room_gain_db,
        room_type=room_type_out,
        polyfill_mass_kg=polyfill_mass_kg,
        fdd_enabled=result.fdd_enabled,
        fdd_di=result.fdd_di.tolist() if result.fdd_di is not None else None,
        spl_notched=result.spl_notched.tolist() if result.spl_notched is not None else None,
        acoustic_power=result.acoustic_power.tolist() if result.acoustic_power is not None else None,
        spl_power_based=(
            result.spl_power_based.tolist() if result.spl_power_based is not None else None
        ),
    )
