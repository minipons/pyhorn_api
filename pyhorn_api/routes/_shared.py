"""Shared constants and helpers used across multiple route modules."""

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.special import j1

# ─── Project directory ─────────────────────────────────────────────────────────

# pyhorn_api/ → repo root
_PYHORN_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PROJECTS_DIR = _PYHORN_ROOT / "projects"

# ─── YAML helpers ─────────────────────────────────────────────────────────────


def _parse_yaml(path: Path) -> dict:
    """Parse a YAML file, returning an empty dict on error."""
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


def _resolve_geometry_yaml(project_path: Path, data: dict) -> dict:
    """If the project has a geometry_path, load and return that geometry YAML.

    Otherwise return the geometry block from the project YAML itself.
    """
    geo_path = data.get("geometry_path")
    if not geo_path:
        return data.get("geometry", {})
    resolved = (project_path.parent / geo_path).resolve()
    return _parse_yaml(resolved)


def _inject_segments_scalars(content: str) -> str:
    """If the YAML content has rectangular_segments but lacks throat/mouth/path scalars,
    compute them from the segment data and inject them into the YAML.
    """
    try:
        data = yaml.safe_load(content)
    except Exception:
        return content

    if not isinstance(data, dict):
        return content

    segs = data.get("rectangular_segments")
    has_throat = data.get("throat_area") is not None
    has_mouth = data.get("mouth_area") is not None
    has_path = data.get("path_length") is not None

    if not segs or (has_throat and has_mouth and has_path):
        return content

    try:
        first = segs[0]
        last = segs[-1]
        width = float(first[0])
        h1 = float(first[1])
        h2 = float(last[3])
        seg_lengths = [float(seg[4]) for seg in segs if len(seg) >= 5]
        throat_area = round(width * h1, 8)
        mouth_area = round(width * h2, 8)
        path_length = round(sum(seg_lengths), 6)
        if not has_throat:
            data["throat_area"] = throat_area
        if not has_mouth:
            data["mouth_area"] = mouth_area
        if not has_path:
            data["path_length"] = path_length
        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    except Exception:
        return content


# ─── Geometry / Driver YAML validation ────────────────────────────────────────

def _validate_geometry_yaml(data: dict[str, Any]) -> list[str]:
    """Check required fields in a geometry YAML dict.

    Returns a list of missing field names. Empty list means valid.

    Valid when EITHER:
      - ``throat_area``, ``mouth_area``, ``path_length`` are all present (scalars), OR
      - ``sections`` is present (chained-section format, overrides scalars).
    """
    missing: list[str] = []
    has_sections = data.get("sections") is not None
    if has_sections:
        return missing  # sections format — scalars not required
    if data.get("throat_area") is None:
        missing.append("throat_area")
    if data.get("mouth_area") is None:
        missing.append("mouth_area")
    if data.get("path_length") is None:
        missing.append("path_length")
    return missing


def _validate_driver_yaml(data: dict[str, Any]) -> list[str]:
    """Check required fields in a driver YAML dict.

    Returns a list of missing field names. Empty list means valid.
    Required: ``sd``, ``qts``, ``fs``, ``re``.
    """
    missing: list[str] = []
    if data.get("sd") is None:
        missing.append("sd")
    if data.get("qts") is None:
        missing.append("qts")
    if data.get("fs") is None:
        missing.append("fs")
    if data.get("re") is None:
        missing.append("re")
    return missing


# ─── Piston directivity helpers ───────────────────────────────────────────────

# Default off-axis angles for piston directivity computation (5° resolution).
_DEFAULT_OFF_AXIS_ANGLES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90]
_PRESET_SUMMARY_FREQS = [250, 500, 1000, 2000, 4000]

C = 343.0  # speed of sound m/s


def _piston_directivity_db(angle_deg: float, ka: float) -> float:
    """Levine/Inglis piston directivity: SPL reduction at angle θ vs on-axis (dB)."""
    if ka < 0.05:
        return 0.0
    theta = np.radians(angle_deg)
    sin_t = np.sin(theta)
    if sin_t < 1e-9:
        return 0.0
    x = ka * sin_t
    j1_val = j1(x)
    sinc = 2 * j1_val / (x + 1e-12)
    D = sinc**2
    return 10.0 * np.log10(max(D, 1e-12))


def _piston_directivity_factor(ka: float) -> np.ndarray:
    """D(θ) for all angles 0-90° at a given ka value (vectorised)."""
    angles = np.arange(0, 91, 1)
    sin_t = np.sin(np.radians(angles))
    x = ka[:, None] * sin_t[None, :]
    x_safe = np.where(x < 0.05, 0.05, x)
    j1_vals = j1(x_safe)
    sinc = 2.0 * j1_vals / (x_safe + 1e-12)
    D = np.where(ka[:, None] < 0.05, 1.0, sinc**2)
    return D


def _compute_radiation_summary(
    freqs: np.ndarray,
    spl: np.ndarray,
    mouth_area: float,
) -> dict:
    """Compute radiation summary at preset frequencies using piston model."""
    if mouth_area <= 0 or len(freqs) == 0:
        return {}

    a = np.sqrt(mouth_area / np.pi)
    k = 2.0 * np.pi * freqs / C
    ka = k * a

    summary: dict = {}
    for f_preset in _PRESET_SUMMARY_FREQS:
        idx = np.argmin(np.abs(freqs - f_preset))
        f_actual = freqs[idx]
        on_axis_spl_db = float(spl[idx])
        ka_val = float(ka[idx])

        # Directivity index via hemisphere integration
        theta_arr = np.linspace(0, np.pi / 2, 500)
        sin_theta = np.sin(theta_arr)
        x_arr = ka_val * sin_theta
        x_safe = np.where(x_arr < 0.05, 0.05, x_arr)
        j1_vals = j1(x_safe)
        sinc = 2.0 * j1_vals / (x_safe + 1e-12)
        D_arr = np.where(ka_val < 0.05, 1.0, sinc**2)
        D_avg = np.trapezoid(D_arr * sin_theta, theta_arr)
        DI = 10.0 * np.log10(1.0 / D_avg) if D_avg > 0 else 0.0

        # -6 dB beamwidth
        target_D = 0.251
        beamwidth = ">180"
        if ka_val >= 0.05:
            bw_angles = np.linspace(0, 90, 500)
            x_bw = ka_val * np.sin(np.radians(bw_angles))
            x_bw_safe = np.where(x_bw < 0.05, 0.05, x_bw)
            j1_bw = j1(x_bw_safe)
            D_bw = np.where(ka_val < 0.05, 1.0, (2.0 * j1_bw / (x_bw_safe + 1e-12)) ** 2)
            below = D_bw >= target_D
            if np.any(~below):
                beamwidth = f"{bw_angles[~below][0]:.0f}°"

        summary[str(f_preset)] = {
            "frequency_hz": f_actual,
            "on_axis_spl_db": round(on_axis_spl_db, 1),
            "beamwidth_6db_deg": beamwidth,
            "directivity_index_db": round(float(DI), 1),
        }

    return summary


def _compute_piston_off_axis_spl(
    freqs: np.ndarray,
    mouth_area: float,
    angles: list[int],
) -> dict[str, list[float]]:
    """Off-axis SPL relative to on-axis using Levine/Inglis piston model."""
    if mouth_area <= 0:
        return {str(a): [0.0] * len(freqs) for a in angles}

    a = np.sqrt(mouth_area / np.pi)
    k = 2.0 * np.pi * freqs / C
    out: dict[str, list[float]] = {}

    for angle in angles:
        ka = k * a
        ka_safe = np.where(ka < 0.05, 0.05, ka)
        sin_t = np.where(np.sin(np.radians(angle)) < 1e-9, 1e-9, np.sin(np.radians(angle)))
        x = ka_safe * sin_t
        j1_vals = j1(x)
        D = np.where(ka < 0.05, 1.0, (2.0 * j1_vals / (x + 1e-12)) ** 2)
        rel_spl = 10.0 * np.log10(np.maximum(D, 1e-12))
        out[str(angle)] = rel_spl.tolist()

    return out


# ─── Filter helpers ───────────────────────────────────────────────────────────


def _compute_biquad_coeffs(filter_type: str, freq: float, q: float, gain_db: float, order: int, fs: float):
    """Compute biquad (second-order) IIR coefficients for a single filter band."""
    import math
    from scipy.signal import iirfilter

    freq = max(min(freq, fs / 2 * 0.9999), 1e-6)
    Wn = freq / (fs / 2)

    if filter_type == "lowpass":
        sos = iirfilter(N=min(order, 12), Wn=Wn, btype="low", ftype="butter", output="sos")
        sec = sos[-1]
        return sec[:3].tolist(), sec[3:].tolist()
    elif filter_type == "highpass":
        sos = iirfilter(N=min(order, 12), Wn=Wn, btype="high", ftype="butter", output="sos")
        sec = sos[-1]
        return sec[:3].tolist(), sec[3:].tolist()
    elif filter_type == "bandpass":
        bw = freq / q / (fs / 2)
        W1 = max(Wn - bw / 2, 1e-6)
        W2 = min(Wn + bw / 2, 0.9999)
        sos = iirfilter(N=min(order, 12), Wn=[W1, W2], btype="band", ftype="butter", output="sos")
        sec = sos[-1]
        return sec[:3].tolist(), sec[3:].tolist()

    # Shelving and peakingEQ via RBJ
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * freq / fs
    alpha = math.sin(w0) / (2 * q)
    cos_w0 = math.cos(w0)

    if filter_type == "peakingEQ":
        if gain_db == 0:
            return [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]
        b = [1 + alpha * A, -2 * cos_w0, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cos_w0, 1 - alpha / A]
        return b, a

    return _compute_biquad_coeffs("peakingEQ", freq, 0.707, gain_db, order, fs)


def _biquad_freq_response(b, a, w):
    """Compute frequency response H(jω) at angular frequencies w (rad/sample)."""
    z = np.exp(1j * w)
    z_inv = 1.0 / z
    B = b[0] + b[1] * z_inv + b[2] * z_inv**2
    A = a[0] + a[1] * z_inv + a[2] * z_inv**2
    with np.errstate(divide="ignore", invalid="ignore"):
        H = B / A
    return np.abs(H), np.angle(H, deg=True)


def compute_le_cleach_filter(freqs, f_c, q=0.7, r_load=8.0):
    """Le Cléac'h passive L/C series high-pass filter transfer function."""
    import math

    L = r_load / (2.0 * math.pi * f_c * q)
    C = q / (2.0 * math.pi * f_c * r_load)
    omega = 2.0 * math.pi * freqs
    omega_sq_LC = (omega**2) * L * C
    denom = 1.0 - omega_sq_LC + 1j * omega * r_load * C
    H = np.where(freqs > 0, -omega_sq_LC / denom, 0.0 + 0.0j)
    mag = np.abs(H)
    phase = np.angle(H, deg=True)
    mag_db = 20.0 * np.log10(np.clip(mag, 1e-12, None))
    return mag_db, phase


def _apply_filter_bands(freqs_hz, baseline_spl_db, baseline_impedance, baseline_phase_deg, bands, fs=44100.0):
    """Cascade all enabled filter bands and apply to baseline data."""
    enabled = [b for b in bands if b.enabled]
    if not enabled:
        return (
            baseline_spl_db.tolist(),
            baseline_impedance.tolist(),
            baseline_phase_deg.tolist(),
            np.zeros_like(freqs_hz).tolist(),
        )

    w_digital = 2 * np.pi * freqs_hz / fs
    combined_mag_linear = np.ones_like(freqs_hz, dtype=float)
    combined_phase_deg = np.zeros_like(freqs_hz, dtype=float)

    for band in enabled:
        if band.type == "le_cleach":
            mag_db_le, phase_deg_le = compute_le_cleach_filter(freqs_hz, band.frequency, band.q, r_load=8.0)
            mag_lin = 10 ** (mag_db_le / 20.0)
            combined_mag_linear *= mag_lin
            combined_phase_deg += phase_deg_le
        else:
            b, a = _compute_biquad_coeffs(band.type, band.frequency, band.q, band.gain_db, band.order, fs)
            mag_lin, phase_deg = _biquad_freq_response(b, a, w_digital)
            mag_lin = np.clip(mag_lin, 1e-12, None)
            combined_mag_linear *= mag_lin
            combined_phase_deg += phase_deg

    filter_mag_db = 20 * np.log10(combined_mag_linear)
    return (
        (baseline_spl_db + filter_mag_db).tolist(),
        (baseline_impedance * combined_mag_linear).tolist(),
        (baseline_phase_deg + combined_phase_deg).tolist(),
        filter_mag_db.tolist(),
    )
