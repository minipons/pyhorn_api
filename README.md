# pyhorn API

FastAPI server for pyhorn acoustic simulation — wraps `pyhorn_core` and exposes horn simulation, chamber design, throat adapter, filter wizard, 2D wavefront, and registry endpoints over HTTP.

## Running

```bash
python -m pyhorn_api
# or
uvicorn pyhorn_api.app:app --reload --port 8765
```

CORS is wide open for Tauri desktop app integration. An OPTIONS fallback middleware handles preflight requests.

## API Reference

> **Legend** — `Added` column: `core` = present at first API design, `ui` = added for the Tauri UI, `sprint` = added during the May 2026 parallel sprint.

### Core Simulation

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/simulate` | Run full horn acoustic simulation — SPL, impedance, phase, group delay, efficiency, cone excursion, diaphragm pressure, radiation angle, off-axis SPL, thermal compression, and more | core |
| `POST` | `/synthesize` | Kick off async horn geometry synthesis via differential evolution (returns `task_id` immediately; poll `/synthesize/{task_id}`) | core |
| `GET` | `/synthesize/{task_id}` | Poll for the result of an async synthesis task | core |

### Hornresp Utilities

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/hornresp` | Solve Hornresp parameters for any profile type (Con/Exp/Par/Cat/Hyp) | core |
| `POST` | `/horn-synthesis/compute` | Synthesise a complete horn system from T-S parameters — Hornresp page 067 "System Design" wizard | core |

### Geometry Wizards

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/chamber-wizard/compute` | Compute rear-chamber and throat-chamber geometry (Vrc, Lrc, Vtc, Atc) from driver T-S params using target-Qts alignment | core |
| `POST` | `/throat-adapter/compute` | Compute minimum-length throat adapter (conical, exponential, parabolic, cylindrical) | core |
| `GET` | `/throat-adapter/profile` | Return the adapter area profile as a function of axial position (for preview chart) | core |
| `GET` | `/throat-adapter/export` | Export computed throat adapter as a ready-to-paste YAML snippet | core |
| `POST` | `/resize/compute` | Scale horn geometry proportionally: area × r², length × r, volume × r³ (Hornresp page 68) | core |

### 2D Wavefront

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/wavefront/compute` | Run 2-D Helmholtz FDTD/PML wave propagation simulation — returns complex pressure field | core |

### Spectrogram

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/spectrogram/compute` | Compute time-frequency spectrogram (STFT) from a complex pressure frequency spectrum | core |

### Filter Wizard

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/filter/apply` | Apply a cascade of filter bands to a baseline horn response (peaking, high-shelf, low-shelf, LR2 crossover, Le Cléac'h HP, etc.) | core |
| `POST` | `/filter/from-yaml` | Apply filter bands defined in a YAML configuration file | core |

### Room & Boundary Gain

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `POST` | `/room-gain/compute` | Compute on-axis room boundary gain for a speaker near a wall, floor, or corner (free/half/quarter/eighth-space) | core |

### Projects

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `GET` | `/projects` | List available project YAML files in a directory | core |

### Registry

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `GET` | `/registry/` | List all registry entries (drivers + projects), optionally filtered by `?kind=driver\|project` | core |
| `GET` | `/registry/{name}` | Get metadata for a specific registry entry | core |
| `POST` | `/registry/add` | Add a driver or project to the registry | core |
| `DELETE` | `/registry/{name}` | Remove a registry entry (optionally delete the file with `?delete_file=true`) | core |
| `PATCH` | `/registry/{name}/metadata` | Update entry description and/or tags | core |
| `GET` | `/registry/{name}/file` | Get the YAML file content for an entry (auto-resolves `geometry_path` for project entries) | core |
| `PUT` | `/registry/{name}/file` | Replace the YAML file for an entry | core |
| `GET` | `/registry/{name}/resolve` | Resolve a registry entry name to its absolute file path | core |

### File System

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `GET` | `/fs/read` | Read and auto-resolve any project or geometry YAML file; projects are resolved to their geometry YAML | core |
| `GET` | `/fs/wavefront` | List available wavefront PNG snapshots and GIF animations in an output directory | core |

### Health

| Method | Path | Description | Added |
|--------|------|-------------|-------|
| `GET` | `/health` | Service health check — returns `{"status": "ok", "service": "pyhorn_api"}` | core |

## `SimulateResponse` Schema

The richest response type — returned by `/simulate`. Contains:

| Field | Type | Description |
|-------|------|-------------|
| `freqs` | `float[]` | Frequency points (Hz) |
| `spl` | `float[]` | Combined SPL (dB) per frequency |
| `horn_spl` | `float[]` | Horn-only SPL (dB) |
| `direct_spl` | `float[]` | Direct radiation SPL (dB) |
| `ib_spl` | `float[]` | Infinite-baffle SPL (dB) — baseline without horn loading |
| `impedance` | `float[]` | Electrical impedance magnitude (Ω) |
| `impedance_real` | `float[]` | Impedance real part (Ω) |
| `impedance_imag` | `float[]` | Impedance imaginary part (Ω) |
| `impedance_phase_deg` | `float[]` | Electrical impedance phase (°) — Hornresp page 116 |
| `excursion` | `float[]` | Driver cone excursion (mm) |
| `phase_deg` | `float[]` | Acoustic phase (°) |
| `group_delay` | `float[]` | Group delay (ms) |
| `group_delay_per_period` | `float[]` | Group delay per signal period (dimensionless) — Hornresp page 120 |
| `cone_velocity` | `float[]` | Peak cone velocity (m/s) — Hornresp page 126 |
| `cone_acceleration` | `float[]` | Peak cone acceleration (m/s²) — Hornresp page 127 |
| `efficiency_pct` | `float[]` | System electrical-to-acoustic conversion efficiency (%) |
| `electrical_input_power` | `float[]` | Electrical input power (W) — Hornresp page 105 |
| `off_axis_spl` | `dict` | Off-axis SPL (dB) keyed by angle — Levine/Inglis piston model |
| `throat_impedance_real` | `float[]` | Real part of acoustic impedance at throat (acoustic Ω) |
| `throat_impedance_imag` | `float[]` | Imaginary part of acoustic impedance at throat (acoustic Ω) |
| `numerical_artifacts` | `float[]` | Frequencies (Hz) flagged as TMM numerical artifacts |
| `diaphragm_pressure_total` | `float[]` | Net diaphragm pressure magnitude (Pa) — Hornresp page 124-125 |
| `diaphragm_pressure_horn_side` | `float[]` | Pressure on horn-throat side of diaphragm (Pa) — Hornresp page 124-125 |
| `diaphragm_pressure_direct_side` | `float[]` | Pressure on rear-chamber side of diaphragm (Pa) — Hornresp page 124-125 |
| `particle_velocity_throat` | `float[]` | Peak particle velocity at horn throat (m/s) — Hornresp page 106 |
| `particle_velocity_mouth` | `float[]` | Peak particle velocity at horn mouth (m/s) — Hornresp page 106 |
| `particle_velocity_port` | `float[]` | Peak particle velocity at port (m/s) — Hornresp page 106 |
| `radiation_summary` | `dict` | Radiation metrics at preset frequencies: on_axis_spl, -6dB beamwidth (°), directivity index (dB) |
| `room_gain_db` | `float[]` | Room boundary gain (dB) — only when room_gain=True in request |
| `room_type` | `str` | Room boundary type: free_space / half_space / quarter_space / eighth_space |
| `polyfill_mass_kg` | `float` | Total estimated polyfill mass (kg) — only when damping material present |
| `fdd_enabled` | `bool` | Whether FDD (Frequency Dependent Directivity) mode was active |
| `fdd_di` | `float[]` | FDD directivity index (dB) — only when fdd_mode=True — Hornresp page 92 |
| `spl_notched` | `float[]` | SPL with notch filters applied at artifact frequencies — only when notch_filter=True |

## Dependencies

- `pyhorn_core`
- `fastapi >= 0.100.0`
- `uvicorn[standard] >= 0.22.0`
- `numpy`, `scipy`
- `pydantic`
