from pydantic import BaseModel, Field, model_validator
from typing import Any, Literal, Optional

from pyhorn_core.config.models import DriverSpecs, HornGeometry, PassiveRadiator, Section, VentedBox


class DriverSpecsIn(BaseModel):
    """Thiele-Small parameters for the loudspeaker driver. All values in SI units."""

    fs: float = Field(..., gt=0, description="Resonant frequency (Hz)")
    qts: float = Field(..., gt=0, description="Total Q")
    qes: float = Field(..., description="Electrical Q")
    qms: float = Field(..., description="Mechanical Q")
    vas: float = Field(..., description="Equivalent compliance volume (m³)")
    re: float = Field(..., description="Voice coil resistance (Ohms)")
    bl: float = Field(..., description="Force factor (N/A)")
    mms: float = Field(..., description="Moving mass (kg)")
    cms: float = Field(..., description="Compliance (m/N)")
    rms: float = Field(..., description="Mechanical resistance (kg/s)")
    sd: float = Field(..., gt=0, description="Piston area (m²)")
    voltage: float = Field(2.83, gt=0, description="Input voltage (V)")
    le: float = Field(0.0, description="Voice coil inductance (H)")
    xmax: float = Field(0.0, description="One-way linear excursion limit (m)")
    sensitivity_db: float = Field(
        0.0,
        description="SPL calibration offset in dB. Set to approximately -15.0 "
        "to match Hornresp dB/W/m at V=2.83 (CRIT-3 calibration). "
        "Applied to acoustic-power-based SPL (spl_power_based).",
    )

    def to_core(self) -> DriverSpecs:
        """Convert this schema object to a pyhorn_core DriverSpecs instance."""
        return DriverSpecs(
            fs=self.fs,
            qts=self.qts,
            qes=self.qes,
            qms=self.qms,
            vas=self.vas,
            re=self.re,
            bl=self.bl,
            mms=self.mms,
            cms=self.cms,
            rms=self.rms,
            sd=self.sd,
            voltage=self.voltage,
            le=self.le,
            xmax=self.xmax,
            sensitivity_db=self.sensitivity_db,
        )


class PassiveRadiatorIn(BaseModel):
    """Passive radiator (PR) parameters. All values in SI units."""

    mma: float = Field(..., description="Effective mass of PR moving system (kg)")
    sp: Optional[float] = Field(
        None,
        description="Radiating area of single panel (m²). Use this OR sp1–sp9.",
    )
    sp1: Optional[float] = Field(0.0, description="Radiating area of panel 1 (m²)")
    sp2: Optional[float] = Field(0.0, description="Radiating area of panel 2 (m²)")
    sp3: Optional[float] = Field(0.0, description="Radiating area of panel 3 (m²)")
    sp4: Optional[float] = Field(0.0, description="Radiating area of panel 4 (m²)")
    sp5: Optional[float] = Field(0.0, description="Radiating area of panel 5 (m²)")
    sp6: Optional[float] = Field(0.0, description="Radiating area of panel 6 (m²)")
    sp7: Optional[float] = Field(0.0, description="Radiating area of panel 7 (m²)")
    sp8: Optional[float] = Field(0.0, description="Radiating area of panel 8 (m²)")
    sp9: Optional[float] = Field(0.0, description="Radiating area of panel 9 (m²)")
    ql_pr: float = Field(
        5.0, description="Leak-loss Q factor (dimensionless)"
    )

    def to_core(self) -> PassiveRadiator:
        """Convert this schema object to a pyhorn_core PassiveRadiator instance."""
        kwargs: dict = {}
        if self.sp is not None:
            kwargs["sp1"] = self.sp
        else:
            for i in range(1, 10):
                val = getattr(self, f"sp{i}", 0.0)
                kwargs[f"sp{i}"] = val if val is not None else 0.0
        return PassiveRadiator(mma=self.mma, ql_pr=self.ql_pr, **kwargs)


class VentedBoxIn(BaseModel):
    """Bass-reflex (vented box) parameters. All values in SI units."""

    vrc: float = Field(..., description="Net box volume (m³)")
    fr: float = Field(..., description="Vent tuning frequency (Hz)")
    lrc: float = Field(..., description="Vent tube length (m)")
    ql: float = Field(5.0, description="Leak losses Q factor (dimensionless)")
    finite_horn_charged: bool = Field(
        False,
        description="Finite horn-charged bass reflex topology (driver fires into horn AND box simultaneously; port and horn SPL sum as pressures)",
    )
    path_length_difference: float = Field(
        0.0,
        description="Listening distance offset in metres. Positive values increase the effective path from the port to the listener, adding a frequency-dependent phase lag Δφ = 2π·pld/c·f to the port radiation before summing with the horn output. Reference: Hornresp page 91.",
    )
    finite_transmission_line: bool = Field(
        False,
        description="Finite transmission line topology (Hornresp page 091). When enabled, the driver additionally loads into a pipe (closed at far end) whose output is summed with the horn output at the listening point.",
    )
    ltl: float = Field(
        0.0,
        description="Transmission line acoustic length in metres (closed at far end). Used only when finite_transmission_line=True.",
    )

    def to_core(self) -> VentedBox:
        """Convert this schema object to a pyhorn_core VentedBox instance."""
        return VentedBox(
            vrc=self.vrc,
            fr=self.fr,
            lrc=self.lrc,
            ql=self.ql,
            finite_horn_charged=self.finite_horn_charged,
            path_length_difference=self.path_length_difference,
            finite_transmission_line=self.finite_transmission_line,
            ltl=self.ltl,
        )


class VentedBoxSummary(BaseModel):
    """Summary of a vented-box (bass-reflex) configuration, for read-only exposure in compare results."""

    vrc_m3: float = Field(..., description="Net box volume (m³)")
    fr_hz: float = Field(..., description="Vent tuning frequency (Hz)")
    lrc_m: float = Field(..., description="Vent tube length (m)")
    ql: float = Field(5.0, description="Leak losses Q factor (dimensionless)")
    finite_horn_charged: bool = Field(
        False,
        description="True when finite horn-charged bass reflex topology is active",
    )
    finite_transmission_line: bool = Field(
        False,
        description="True when finite transmission line topology is active",
    )
    ltl: float = Field(0.0, description="Transmission line length (m)")


class HornGeometryIn(BaseModel):
    """Horn geometry parameters. All values in SI units."""

    throat_area: float = Field(..., gt=0, description="Throat area (m²)")
    mouth_area: float = Field(..., gt=0, description="Mouth area (m²)")
    path_length: float = Field(..., gt=0, description="Total path length (m)")
    enclosure_type: str = Field("FLH", description="FLH or BLH")
    path_diff: float = Field(0.0, description="Path difference (m)")
    ang: float = Field(6.283185307, description="Solid radiation angle (steradians)")
    vrc: float = Field(0.0, description="Rear chamber volume (m³)")
    lrc: float = Field(0.0, description="Rear chamber average length (m)")
    fr_rc: float = Field(0.0, description="Rear chamber flow resistivity (Rayls/m)")
    vtc: float = Field(0.0, description="Throat chamber volume (m³)")
    atc: float = Field(0.0, description="Throat chamber cross-sectional area (m²)")
    fr_tc: float = Field(0.0, description="Throat chamber flow resistivity (Rayls/m)")
    profile_type: Optional[str] = Field(None, description="Expansion profile type")
    hyperbolic_t: float = Field(1.0, description="Hyperbolic T parameter")
    n_segments: int = Field(100, description="Discretisation segments")
    width: Optional[float] = Field(None, description="Internal width (m)")
    conical_segments: Optional[list[list[float]]] = Field(
        None, description="List of [dim_start, dim_end, length, ?fr]"
    )
    rectangular_segments: Optional[list[list[float]]] = Field(
        None,
        description="List of [w_start, h_start, w_end, h_end, length, ?fr]",
    )
    coordinates: Optional[list[list[float]]] = Field(
        None, description="2D centerline waypoints [(x,y), ...]"
    )
    enclosure_dims: Optional[list[float]] = Field(
        None, description="[depth_m, height_m]"
    )
    driver_coord: Optional[list[float]] = Field(None, description="[x, y]")
    ap1: Optional[float] = Field(
        0.0, description="Throat-adapter cross-sectional area at horn end (m²)"
    )
    lpt: Optional[float] = Field(
        0.0, description="Throat-adapter axial length (m)"
    )
    sections: Optional[list[Section]] = Field(
        None,
        description="Chained horn sections — alternative to single profile_type. "
        "Each section has its own profile_type, length, start_area, and end_area. "
        "Sections are solved sequentially, accumulating path length.",
    )
    vented_box: Optional[VentedBoxIn] = Field(
        None, description="Bass-reflex / vented box parameters"
    )
    passive_radiator: Optional[PassiveRadiatorIn] = Field(
        None, description="Passive radiator parameters"
    )

    def to_core(self) -> HornGeometry:
        """Convert this schema object to a pyhorn_core HornGeometry instance."""
        horn = HornGeometry(
            throat_area=self.throat_area,
            mouth_area=self.mouth_area,
            path_length=self.path_length,
            enclosure_type=self.enclosure_type,
            path_diff=self.path_diff,
            ang=self.ang,
            vrc=self.vrc,
            lrc=self.lrc,
            fr_rc=self.fr_rc,
            vtc=self.vtc,
            atc=self.atc,
            fr_tc=self.fr_tc,
            profile_type=self.profile_type,
            hyperbolic_t=self.hyperbolic_t,
            n_segments=self.n_segments,
            width=self.width,
            ap1=self.ap1,
            lpt=self.lpt,
        )
        if self.conical_segments is not None:
            horn.conical_segments = [tuple(s) for s in self.conical_segments]
        if self.rectangular_segments is not None:
            horn.rectangular_segments = [tuple(s) for s in self.rectangular_segments]
        if self.coordinates is not None:
            horn.coordinates = [(c[0], c[1]) for c in self.coordinates]
        if self.enclosure_dims is not None and len(self.enclosure_dims) == 2:
            horn.enclosure_dims = (self.enclosure_dims[0], self.enclosure_dims[1])
        if self.driver_coord is not None and len(self.driver_coord) == 2:
            horn.driver_coord = (self.driver_coord[0], self.driver_coord[1])
        if self.vented_box is not None:
            horn.vented_box = self.vented_box.to_core()
        if self.passive_radiator is not None:
            horn.passive_radiator = self.passive_radiator.to_core()
        if self.sections is not None:
            horn.sections = [self._to_section(s) for s in self.sections]
        return horn

    @staticmethod
    def _to_section(s: Section) -> Section:
        """Convert a Section schema to a pyhorn_core Section dataclass."""
        return Section(
            name=s.name,
            profile_type=s.profile_type,
            length=s.length,
            start_area=s.start_area,
            end_area=s.end_area,
            hyperbolic_t=s.hyperbolic_t,
            fr1=s.fr1,
            tal1=s.tal1,
        )


class SimulateRequest(BaseModel):
    driver: Optional[DriverSpecsIn] = None
    horn: Optional[HornGeometryIn] = None
    fmin: float = Field(20.0, gt=0, description="Minimum frequency (Hz)")
    fmax: float = Field(5000.0, description="Maximum frequency (Hz)")
    n_points: int = Field(
        500,
        gt=0,
        le=50000,
        description="Number of frequency points. Must be at least 1 and at most 50000. "
        "Typical values are 100–1000 for quick sweeps, 2000–5000 for publication-quality curves.",
    )
    off_axis_angles: Optional[list[int]] = Field(
        None,
        description="Off-axis angles (degrees) for Levine/Inglis piston directivity "
        "computation.  The piston model is the exact wave-theory solution for a "
        "circular mouth radiating into half-space.  Defaults to "
        "[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90] "
        "(5° resolution) if omitted.",
    )
    room_gain: bool = Field(
        False,
        description="Apply room boundary gain to the acoustical power response. "
        "Reference: Hornresp page 96 (Loudspeaker Wizard acoustical power diagram).",
    )
    room_type: str = Field(
        "free_space",
        description="Room boundary type: 'free_space' | 'half_space' | 'quarter_space' | 'eighth_space'. "
        "Used only when room_gain=True. "
        "'free_space' = speaker away from walls (no gain); "
        "'half_space' = near one wall (+3 dB); "
        "'quarter_space' = in a corner against two walls (+6 dB); "
        "'eighth_space' = in a bookshelf/recess against three walls (+9 dB).",
    )
    distance_to_wall_m: Optional[float] = Field(
        None,
        description="Distance from the speaker to the nearest wall (metres). "
        "Used to compute the low-frequency room gain cutoff: f_cutoff ≈ c / (2π × d). "
        "If omitted, a default cutoff of ~300 Hz is used.",
    )
    room_volume_m3: Optional[float] = Field(
        None,
        description="Room volume in cubic metres (for Sabine room-mode estimation). "
        "Used only when distance_to_wall_m is also provided.",
    )
    # ── UI compat: YAML-string alternatives to driver/horn objects ──────────────
    driver_config: Optional[str] = Field(
        None,
        description="[UI compat] YAML string providing driver T/S parameters. "
        "Alternative to the 'driver' object — the route will parse this if provided.",
    )
    horn_config: Optional[str] = Field(
        None,
        description="[UI compat] YAML string providing horn geometry parameters. "
        "Alternative to the 'horn' object — the route will parse this if provided.",
    )
    # ── Frequency Dependent Directivity (Hornresp pages 77, 92) ───────────────
    fdd_mode: bool = Field(
        False,
        description="Use the FDD (Frequency Dependent Directivity) model instead "
        "of the standard piston (Levine/Inglis) model for off-axis directivity. "
        "Reference: Hornresp pages 77 and 92.",
    )
    fdd_fc: float = Field(
        300.0,
        description="FDD characteristic transition frequency in Hz. "
        "Only active when fdd_mode=True.",
    )
    fdd_dmax: float = Field(
        5.0,
        description="FDD maximum directivity index in dB. "
        "Only active when fdd_mode=True.",
    )
    # ── Notch filter for TMM artifact suppression ────────────────────────────
    notch_filter: bool = Field(
        False,
        description="Apply narrow IIR notch filters at specified artifact "
        "frequencies to suppress TMM numerical artifacts (e.g. ~1847 Hz Hiro resonance). "
        "The notched SPL is stored in result.spl_notched alongside the raw SPL.",
    )
    notch_frequencies: Optional[list[float]] = Field(
        None,
        description="Centre frequencies in Hz for notch filters. "
        "Required when notch_filter=True. "
        "Defaults to [1847, 2508, 2732, 2852, 2969] Hz (Hiro project characterisation).",
    )
    notch_q: float = Field(
        10.0,
        description="Quality factor for each notch filter. Higher Q → narrower notch. "
        "Q=10 gives approximately 10%% bandwidth at the -3 dB points.",
    )
    # ── Filter Wizard group delay display mode (Hornresp page 120) ──────────────
    filter_delay_mode: Literal["group_delay", "per_period"] = Field(
        "group_delay",
        description="Group delay display mode for the Filter Wizard UI. "
        "'group_delay' returns standard group delay in ms. "
        "'per_period' returns τ_g × f (dimensionless) — group delay normalised by "
        "signal period, making it comparable across octaves. "
        "Reference: Hornresp page 120 — Filter Wizard 'Delay' option.",
    )

    @model_validator(mode="after")
    def fmax_must_exceed_fmin(self) -> "SimulateRequest":
        if self.fmax <= self.fmin:
            raise ValueError("fmax must be greater than fmin")
        return self


class SimulateResponse(BaseModel):
    freqs: list[float]
    spl: list[float]
    impedance: list[float]
    impedance_real: list[float]
    impedance_imag: list[float]
    impedance_phase_deg: Optional[list[float]] = Field(
        None,
        description="Electrical impedance phase in degrees. "
        "Computed as np.angle(Z_e) × 180/π where Z_e = R_e + j·ω·L_e is the "
        "total driver electrical impedance. Distinct from acoustic phase response. "
        "Reference: Hornresp page 116 (Impedance phase).",
    )
    excursion: list[float]
    ib_spl: Optional[list[float]] = None
    direct_spl: Optional[list[float]] = None
    horn_spl: Optional[list[float]] = None
    # Aliases for UI compatibility (pyhorn_ui/server.py uses these names):
    phase_degrees: Optional[list[float]] = Field(
        None,
        description="Acoustic phase in degrees at each frequency point. "
        "Computed as np.unwrap(np.angle(p_total)) × 180/π.  "
        "Alias of 'phase_deg' — use this field name for UI compatibility.",
    )
    # Backward-compat alias for external consumers:
    phase_deg: Optional[list[float]] = Field(
        None,
        description="Acoustic phase in degrees. Alias of 'phase_degrees'. "
        "Kept for backward compatibility with external API consumers.",
    )
    group_delay_ms: Optional[list[float]] = Field(
        None,
        description="Group delay in milliseconds at each frequency point. "
        "Computed as -d(phase)/dω × 1000.  "
        "Alias of 'group_delay' — use this field name for UI compatibility.",
    )
    # Backward-compat alias for external consumers:
    group_delay: Optional[list[float]] = Field(
        None,
        description="Group delay in seconds at each frequency point. "
        "Alias of 'group_delay_ms' / 1000.  "
        "Kept for backward compatibility with external API consumers.",
    )
    off_axis_spl: Optional[dict[str, list[float]]] = Field(
        None,
        description="Off-axis SPL (dB) at each requested angle, keyed by angle in degrees. "
        "Computed using Levine/Inglis piston model at the horn mouth.",
    )
    throat_impedance_real: Optional[list[float]] = Field(
        None,
        description="Real part of acoustic impedance at the throat (acoustic ohms = Pa·s/m³). "
        "Throat Z = pressure / volume_velocity at the horn input plane.",
    )
    throat_impedance_imag: Optional[list[float]] = Field(
        None,
        description="Imaginary part of acoustic impedance at the throat (acoustic ohms).",
    )
    throat_impedance_magnitude: Optional[list[float]] = Field(
        None,
        description="Magnitude of acoustic impedance at the throat (acoustic ohms = Pa·s/m³). "
        "Z_mag = √(Z_real² + Z_imag²).  Used by the UI AcousticImpedancePanel.",
    )
    off_axis_angles: Optional[list[float]] = Field(
        None,
        description="Off-axis angles in degrees corresponding to the off_axis_spl dict keys. "
        "Returns the same list as the request's off_axis_angles parameter (or the default "
        "[0, 5, 10, ..., 90] if not specified).  "
        "Used by the UI DirectivityPlot to label polar plot axes.",
    )
    numerical_artifacts: Optional[list[float]] = Field(
        None,
        description="Frequencies (Hz) flagged as TMM numerical artifacts — "
        "isolated SPL spikes/dips caused by matrix ill-conditioning, not physical response.",
    )
    segment_widths: Optional[list[float]] = Field(
        None,
        description="Width of each rectangular-segment cross-section in metres, "
        "parallel to the baffle plane. Only present for rectangular-segments horns. "
        "Length matches the number of segments. Used by the UI throat-adapter panel.",
    )
    efficiency_pct: Optional[list[float]] = Field(
        None,
        description="System electrical-to-acoustic conversion efficiency (%). "
        "P_acoustic = mouth radiation + direct driver radiation (BLH); "
        "P_elec = real electrical input power to the voice coil.",
    )
    electrical_input_power: Optional[list[float]] = Field(
        None,
        description="Real electrical input power to the voice coil in watts. "
        "P_elec = |V|² · Re(Z_in) / |Z_e|² where Z_e = R_e + j·ω·L_e. "
        "Reference: Hornresp page 105 (Driver power).",
    )
    cone_velocity: Optional[list[float]] = Field(
        None,
        description="Peak cone velocity in m/s. "
        "Computed as |v(ω)| = |jω × X(ω)| from diaphragm displacement X(ω). "
        "Reference: Hornresp page 126 (Velocity).",
    )
    cone_acceleration: Optional[list[float]] = Field(
        None,
        description="Peak cone acceleration in m/s². "
        "Computed as |a(ω)| = |−ω² × X(ω)| from diaphragm displacement X(ω). "
        "Reference: Hornresp page 126 (Acceleration).",
    )
    diaphragm_pressure_total: Optional[list[float]] = Field(
        None,
        description="Magnitude of net diaphragm pressure in Pa (complex). "
        "diaphragm_pressure_total = diaphragm_pressure_horn_side − diaphragm_pressure_direct_side. "
        "Reference: Hornresp page 124-125 (Diaphragm pressure — Total).",
    )
    diaphragm_pressure_horn_side: Optional[list[float]] = Field(
        None,
        description="Magnitude of pressure on the front (horn-throat) side of the diaphragm in Pa. "
        "Reference: Hornresp page 124-125 (Diaphragm pressure — Horn side).",
    )
    diaphragm_pressure_direct_side: Optional[list[float]] = Field(
        None,
        description="Magnitude of pressure on the back (rear-chamber) side of the diaphragm in Pa. "
        "Reference: Hornresp page 124-125 (Diaphragm pressure — Direct-radiation side).",
    )
    particle_velocity_throat: Optional[list[float]] = Field(
        None,
        description="Peak particle velocity at the horn throat in m/s. "
        "Computed as |U_throat| / throat_area. "
        "Reference: Hornresp page 106 (Particle velocity — Neck).",
    )
    particle_velocity_mouth: Optional[list[float]] = Field(
        None,
        description="Peak particle velocity at the horn mouth in m/s. "
        "Computed as |U_mouth| / mouth_area. "
        "Reference: Hornresp page 106 (Particle velocity — Horn mouth).",
    )
    particle_velocity_port: Optional[list[float]] = Field(
        None,
        description="Peak particle velocity at the port in m/s (finite horn-charged bass reflex only). "
        "Computed as |U_port| / A_port. "
        "Reference: Hornresp page 106 (Particle velocity — Port input).",
    )
    # ── Directivity (Hornresp pages 93–95) ────────────────────────────────────
    radiation_angle: Optional[float] = Field(
        None,
        description="Mean -6 dB beamwidth half-angle in degrees across the operating band. "
        "Computed from Levine/Inglis piston model: the frequency is found where "
        "DI(f) = 3 dB, then the corresponding half-angle is the radiation_angle.  "
        "Used by the UI DirectivityPlot panel.",
    )
    direction_index: Optional[list[list[float]]] = Field(
        None,
        description="Directivity index DI(f) in dB, same shape as off_axis_spl (n_freqs × n_angles). "
        "D(f) = |2·J1(ka)/ka|² is the Levine/Inglis piston directivity factor.  "
        "Used by the UI DirectivityPlot panel for the DI sub-panel.",
    )
    # ── Group delay variants ──────────────────────────────────────────────────
    group_delay_per_period: Optional[list[float]] = Field(
        None,
        description="Group delay normalised by signal period: τ_g × f (dimensionless). "
        "Reference: Hornresp page 120 (Filter Wizard 'Delay' option, per-period mode).  "
        "Used by the UI Group Delay panel when display mode is 'per_period'.",
    )
    radiation_summary: Optional[dict[str, Any]] = Field(
        None,
        description="Radiation summary at preset frequencies (250, 500, 1000, 2000, 4000 Hz): "
        "on_axis_spl, -6dB beamwidth (degrees), and directivity index (dB). "
        "Computed using Levine/Inglis piston-in-baffle model at the horn mouth.",
    )
    room_gain_db: Optional[list[float]] = Field(
        None,
        description="Room boundary gain in dB applied to the acoustical power response. "
        "Only present when room_gain=True in the request. "
        "Reference: Hornresp page 96 — Loudspeaker Wizard acoustical power diagram.",
    )
    room_type: Optional[str] = Field(
        None,
        description="Room boundary type used: 'free_space' | 'half_space' | 'quarter_space' | 'eighth_space'. "
        "Only present when room_gain=True.",
    )
    polyfill_mass_kg: Optional[float] = Field(
        None,
        description="Total estimated polyfill mass in kg. "
        "Computed as sum over horn sections where flow resistivity fr1 < 1000 Rayls/m "
        "and tal1 > 0: volume = (start_area + end_area)/2 × length; "
        "mass = volume × tal1 × 15 kg/m³ (polyester fibre bulk density). "
        "Returns null when no sections have fr1 < 1000 Rayls/m.",
    )
    fdd_enabled: bool = Field(
        False,
        description="Whether FDD (Frequency Dependent Directivity) mode was active. "
        "Reference: Hornresp pages 77 and 92.",
    )
    fdd_di: Optional[list[float]] = Field(
        None,
        description="FDD directivity index (dB) vs frequency. "
        "Only present when fdd_mode=True in the request.",
    )
    spl_notched: Optional[list[float]] = Field(
        None,
        description="SPL with notch filters applied at artifact frequencies (Hz). "
        "Only present when notch_filter=True in the request.",
    )
    acoustic_power: Optional[list[float]] = Field(
        None,
        description="Acoustic power output at the mouth in watts. "
        "Computed as P_acoustic = |U_mouth|² × R_rad_mouth (watts). "
        "Use with sensitivity_db to derive calibrated dB/W/m SPL for Hornresp comparison.",
    )
    spl_power_based: Optional[list[float]] = Field(
        None,
        description="Acoustic-power-based SPL in dB/W/m using the Hornresp dB/W/m reference. "
        "SPL = 10*log10(P_acoustic / 1e-12) + sensitivity_db. "
        "Set driver.sensitivity_db to approximately -15.0 dB in the YAML to match "
        "Hornresp at V=2.83 (CRIT-3 calibration). "
        "Only present when acoustic power computation is active.",
    )


class HornrespRequest(BaseModel):
    s1: Optional[float] = Field(None, gt=0, description="Throat area (cm²), must be > 0")
    s2: Optional[float] = Field(None, gt=0, description="Mouth area (cm²), must be > 0")
    f12: Optional[float] = Field(None, gt=0, description="Flare cutoff (Hz) [Exp/Hyp profiles], must be > 0")
    t: Optional[float] = Field(None, description="Hyperbolic T parameter [Hyp profile only]")
    hyp: Optional[float] = Field(None, gt=0, description="Horn axis length (cm) [Hyp/Con/Par/Cat profiles], must be > 0")
    l12: Optional[float] = Field(None, gt=0, description="Horn axis length (cm) [alias for hyp, Con/Exp/Par/Cat], must be > 0")
    profile_type: Literal[
        "hyp", "hyperbolic",
        "exp", "exponential",
        "con", "conical",
        "par", "parabolic",
        "cat", "catenoidal",
    ] = Field(
        "hyp",
        description="Profile type: hyp (hyperbolic) | exp (exponential) | "
        "con (conical) | par (parabolic) | cat (catenoidal)",
    )
    enclosure_type: Literal["BLH", "FLH"] = Field(
        "BLH",
        description="Enclosure type: FLH or BLH",
    )


class HornrespResponse(BaseModel):
    s1_cm2: float
    s2_cm2: float
    l12_cm: float
    f12_hz: float
    t: float
    hyp_cm: Optional[float] = None
    path_length_m: float
    throat_area_m2: float
    mouth_area_m2: float
    u: float
    flare_constant_m: float
    enclosure_type: str = "BLH"
    profile_type: str


# ─── Synthesize (horn from T/S params) ───────────────────────────────────────

class SynthesizeRequest(BaseModel):
    driver: DriverSpecsIn
    fmin: float = Field(80.0, ge=0, description="Target lower frequency (Hz)")
    fmax: float = Field(5000.0, ge=0, description="Target upper frequency (Hz)")
    n_freq_points: int = Field(200, description="Frequency points for optimization")
    flatness_weight: float = Field(1.0, description="Weight for SPL ripple minimisation")
    sensitivity_weight: float = Field(0.3, description="Weight for mean SPL maximisation")
    bass_extension_weight: float = Field(0.5, description="Weight for bass extension")
    excursion_penalty_weight: float = Field(2.0, description="Weight for excursion penalty")
    throat_area_penalty_weight: float = Field(0.5, description="Weight for oversized throat penalty")
    min_expansion_ratio: float = Field(4.0, description="Minimum mouth/throat area ratio")
    throat_area_min: Optional[float] = Field(None, ge=0, description="Throat area lower bound (m²)")
    throat_area_max: Optional[float] = Field(None, ge=0, description="Throat area upper bound (m²)")
    mouth_area_min: Optional[float] = Field(None, ge=0, description="Mouth area lower bound (m²)")
    mouth_area_max: Optional[float] = Field(None, ge=0, description="Mouth area upper bound (m²)")
    path_length_min: Optional[float] = Field(None, ge=0, description="Path length lower bound (m)")
    path_length_max: Optional[float] = Field(None, ge=0, description="Path length upper bound (m)")
    lrc_min: Optional[float] = Field(None, ge=0, description="Rear chamber length lower bound (m)")
    lrc_max: Optional[float] = Field(None, ge=0, description="Rear chamber length upper bound (m)")
    vtc_min: Optional[float] = Field(None, ge=0, description="Throat chamber volume lower bound (m³)")
    vtc_max: Optional[float] = Field(None, ge=0, description="Throat chamber volume upper bound (m³)")
    enclosure_type: Literal["FLH", "BLH"] = Field("BLH", description="Enclosure type: FLH or BLH")
    profile_types: Optional[list[str]] = Field(None, description="Profile types to optimise (default: all)")
    max_iter: int = Field(150, description="Maximum differential evolution iterations")
    popsize: int = Field(15, description="DE population size")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    top_n: int = Field(3, description="Number of top results to return")
    timeout: Optional[float] = Field(
        30.0,
        gt=0,
        description="Optimizer timeout in seconds. Returns 504 if exceeded.",
    )

    @model_validator(mode="after")
    def fmin_must_be_less_than_fmax(self) -> "SynthesizeRequest":
        if self.fmin >= self.fmax:
            raise ValueError("fmin must be less than fmax")
        return self


class HornGeometryOut(BaseModel):
    throat_area_m2: float
    mouth_area_m2: float
    path_length_m: float
    enclosure_type: str
    profile_type: str
    hyperbolic_t: float
    n_segments: int
    vrc_m3: Optional[float] = None
    lrc_m: Optional[float] = None
    fr_rc: Optional[float] = None
    vtc_m3: Optional[float] = None
    atc_m2: Optional[float] = None
    fr_tc: Optional[float] = None


class SynthesizeResultItem(BaseModel):
    rank: int
    profile_type: str
    cost: float
    flatness_db: float
    mean_spl_db: float
    bass_deficit_db: float
    cutoff_frequency_hz: float
    excursion_ok: bool
    n_evaluations: int
    throat_area_m2: float
    mouth_area_m2: float
    path_length_m: float
    lrc_m: Optional[float] = None
    vtc_m3: Optional[float] = None


class SynthesizeResponse(BaseModel):
    fmin_hz: float
    fmax_hz: float
    results: list[SynthesizeResultItem]


# ─── Projects listing ─────────────────────────────────────────────────────────

class ProjectSummary(BaseModel):
    """Summary of a single project YAML file."""

    name: str = Field(..., description="Project name from the YAML 'name' field")
    filename: str = Field(..., description="YAML filename (without path)")
    path: str = Field(..., description="Absolute path to the project file")
    modified_ms: int = Field(..., description="File mtime in milliseconds since epoch")
    enclosure_type: Optional[str] = Field(
        None, description="Enclosure type: BLH or FLH"
    )
    throat_area_cm2: Optional[float] = Field(
        None, description="Throat area in cm² (None if geometry_path points to external file)"
    )
    mouth_area_cm2: Optional[float] = Field(
        None, description="Mouth area in cm² (None if geometry_path points to external file)"
    )
    path_length_m: Optional[float] = Field(
        None, description="Path length in metres (None if geometry_path points to external file)"
    )
    has_rear_chamber: bool = Field(
        False, description="Whether the project has rear chamber parameters"
    )
    has_throat_chamber: bool = Field(
        False, description="Whether the project has throat chamber parameters"
    )
    has_vented_box: bool = Field(
        False, description="Whether the project has a vented-box (bass reflex) configuration"
    )


class ProjectsResponse(BaseModel):
    projects: list[ProjectSummary]
    total: int
    base_path: str


# ─── Spectrogram ────────────────────────────────────────────────────────────────

class SpectrogramRequest(BaseModel):
    """Request parameters for spectrogram computation."""

    frequencies: list[float] = Field(
        ...,
        description="Frequency array (Hz). Must be uniformly or log-spaced, minimum 2 points.",
    )
    pressure_real: list[float] = Field(
        ...,
        description="Real part of complex pressure spectrum at 1 m (Pa).",
    )
    pressure_imag: list[float] = Field(
        ...,
        description="Imaginary part of complex pressure spectrum at 1 m (Pa).",
    )
    window_ms: float = Field(
        50.0,
        description="STFT window duration in milliseconds. Smaller = better time resolution. Default: 50 ms.",
    )
    overlap: float = Field(
        0.5,
        description="STFT window overlap fraction (0–1). Default: 0.5 (50%).",
    )


class SpectrogramResponse(BaseModel):
    """Response containing the spectrogram data as JSON arrays."""

    time_ms: list[float] = Field(
        ...,
        description="Centre time of each STFT window (ms).",
    )
    frequencies: list[float] = Field(
        ...,
        description="Frequency bins of the spectrogram (Hz).",
    )
    spectrogram_db: list[list[float]] = Field(
        ...,
        description="2-D spectrogram magnitude in dB SPL, shape (n_windows, n_freqs). "
        "dB relative to peak (peak = 0 dB).",
    )


# ─── Wavefront 2-D simulator ─────────────────────────────────────────────────

class WavefrontComputeRequest(BaseModel):
    """Request parameters for 2-D wavefront pressure-field computation.

    The 2-D Helmholtz equation (∇²p + k²p = 0) is solved on a regular
    rectangular grid via a sparse finite-difference discretisation with
    PML (perfectly matched layer) absorbing boundary conditions.
    """

    coordinates: list[list[float]] = Field(
        ...,
        description="Horn centreline polygon vertices as [x, y] pairs in metres. "
        "Used to build the wall boundary mask.",
    )
    source_x: Optional[float] = Field(
        None,
        description="Driver/source x position in metres. Defaults to the "
        "centroid of the polygon.",
    )
    source_y: Optional[float] = Field(
        None,
        description="Driver/source y position in metres. Defaults to the "
        "centroid of the polygon.",
    )
    enclosure_dims: Optional[list[float]] = Field(
        None,
        description="[width_m, height_m] of the rectangular enclosure. "
        "If provided, the horn polygon is clipped to this rectangle.",
    )
    frequency: float = Field(
        500.0,
        description="Drive frequency in Hz.",
    )
    nx: int = Field(
        80,
        description="Number of grid points in x direction.",
    )
    ny: int = Field(
        40,
        description="Number of grid points in y direction.",
    )
    wall_thickness: float = Field(
        0.005,
        description="Wall exclusion band thickness in metres (default 5 mm).",
    )
    pml_width: int = Field(
        15,
        description="PML absorbing boundary width in grid cells.",
    )


class WavefrontComputeResponse(BaseModel):
    """Response from the 2-D wavefront pressure-field computation.

    The pressure magnitude field ``p_magnitude`` is a 2-D array (ny × nx)
    of pressure amplitudes in Pa.  Grid coordinates ``mesh_x`` and
    ``mesh_y`` give the physical position of each grid point in metres.
    The horn polygon used for the boundary mask is returned in
    ``horn_polygon_m`` for overlay rendering in the UI.
    """

    frequency_hz: float = Field(..., description="Drive frequency (Hz).")
    k_radm: float = Field(..., description="Wave number k = 2πf/c (rad/m).")
    nx: int = Field(..., description="Number of grid points in x.")
    ny: int = Field(..., description="Number of grid points in y.")
    dx_m: float = Field(..., description="Grid spacing in x (m).")
    dy_m: float = Field(..., description="Grid spacing in y (m).")
    mesh_x: list[list[float]] = Field(
        ...,
        description="2-D array (ny × nx) of x coordinates in metres.",
    )
    mesh_y: list[list[float]] = Field(
        ...,
        description="2-D array (ny × nx) of y coordinates in metres.",
    )
    p_magnitude: list[list[float]] = Field(
        ...,
        description="2-D array (ny × nx) of pressure magnitudes |p| in Pa.",
    )
    p_real: list[list[float]] = Field(
        ...,
        description="2-D array (ny × nx) of real(p) in Pa.",
    )
    horn_polygon_m: list[list[float]] = Field(
        ...,
        description="Closed polygon [x, y] vertices of the horn geometry in metres.",
    )
    source_x_m: float = Field(..., description="Source x position (m).")
    source_y_m: float = Field(..., description="Source y position (m).")
    ka_validity: str = Field(
        ...,
        description="k·a validity message: 'valid' if k·a < 0.5 (1-D assumption holds), "
        "or a warning string if k·a ≥ 0.5 (transverse modes may exist).",
    )


# ─── File-system read ──────────────────────────────────────────────────────────

class FsReadResponse(BaseModel):
    """Response from the /fs/read endpoint.

    When the requested file is a project YAML (contains ``geometry_path``),
    the ``content`` field holds the **geometry** YAML (the referenced file),
    and ``is_project_yaml`` is set to ``True``.  This allows clients to
    load a project file and automatically receive the geometry parameters
    without needing a second request.

    The endpoint also injects missing scalar fields (``throat_area``,
    ``mouth_area``, ``path_length``) into ``rectangular_segments`` geometry
    YAMLs so that consumers parsing those scalars get the values they need.
    """

    path: str = Field(..., description="Absolute path of the file that was actually read.")
    content: str = Field(..., description="File content (geometry YAML after auto-resolution).")
    is_project_yaml: bool = Field(
        False,
        description="True when the original file was a project YAML and ``geometry_path`` "
        "was resolved to return the geometry YAML instead.",
    )
    geometry_path: Optional[str] = Field(
        None,
        description="Absolute path of the resolved geometry YAML. Only present when "
        "``is_project_yaml`` is True.",
    )


class WavefrontListResponse(BaseModel):
    """Response from the GET /fs/wavefront endpoint.

    Lists available wavefront PNG snapshots and GIF animations in an output directory,
    scanned recursively so files are found whether the CLI saved them flat or in
    sub-directories named after the horn.
    """

    frequencies: list[str] = Field(
        ...,
        description="Sorted list of frequency keys (e.g. ['100', '200', '500']) found in the directory tree.",
    )
    snapshots: dict[str, str] = Field(
        ...,
        description="Mapping from frequency key → absolute path of the PNG snapshot file (wavefront_<freq>Hz.png).",
    )
    animations: dict[str, str] = Field(
        ...,
        description="Mapping from frequency key → absolute path of the GIF animation file (wavefront_animation_<freq>Hz.gif).",
    )


# ─── Chamber Wizard ────────────────────────────────────────────────────────────

class ChamberWizardComputeRequest(BaseModel):
    """Compute recommended rear-chamber and throat-chamber geometry from driver T-S params."""

    vas_m3: float = Field(..., description="Vas in m³ (litres / 1000)")
    qts: float = Field(..., description="Total Q of the driver")
    sd_m2: Optional[float] = Field(
        None,
        gt=0,
        description="Piston area in m². If omitted, a 58 mm diameter circle is assumed.",
    )
    qts_target: float = Field(
        0.6,
        ge=1e-9,
        description="Target Qts for the rear-chamber alignment (typical range 0.5–0.7). "
        "Vrc will be positive only when Qts > qts_target.",
    )
    atc_override_m2: Optional[float] = Field(
        None,
        description="Override the throat chamber area (Atc). Defaults to Sd.",
    )


class ChamberWizardComputeResponse(BaseModel):
    """Computed rear-chamber and throat-chamber parameters."""

    vrc_m3: float = Field(..., description="Rear chamber volume (m³)")
    vrc_L: float = Field(..., description="Rear chamber volume (litres)")
    lrc_m: float = Field(..., description="Rear chamber path length (m)")
    lrc_cm: float = Field(..., description="Rear chamber path length (cm)")
    vtc_m3: float = Field(..., description="Throat chamber volume (m³)")
    vtc_cm3: float = Field(..., description="Throat chamber volume (cm³)")
    atc_m2: float = Field(..., description="Throat chamber area (m²)")
    atc_cm2: float = Field(..., description="Throat chamber area (cm²)")
    ap1_m2: float = Field(..., description="Baffle aperture area (m²)")
    ap1_cm2: float = Field(..., description="Baffle aperture area (cm²)")
    lpt_m: float = Field(..., description="Baffle thickness (m)")
    lpt_cm: float = Field(..., description="Baffle thickness (cm)")
    warnings: dict[str, Optional[str]] = Field(
        ...,
        description="Validation warnings per parameter. None means OK; a string "
        "describes the concern.",
    )
    explanations: dict[str, str] = Field(
        ...,
        description="Plain-English explanation of each parameter and what it models.",
    )


# ─── Filter / EQ ───────────────────────────────────────────────────────────────

FilterType = Literal["lowpass", "highpass", "bandpass", "peaking_eq", "highshelf", "lowshelf", "le_cleach"]


class FilterBand(BaseModel):
    """A single filter band in a filter network."""
    type: FilterType
    frequency: float = Field(..., description="Centre / cutoff frequency (Hz)")
    q: float = Field(1.0, description="Quality factor")
    gain_db: float = Field(0.0, description="Boost/cut in dB (peakingEQ and shelves only)")
    order: int = Field(2, description="Filter order (1=6dB/oct, 2=12dB/oct)")
    enabled: bool = Field(True)


class FilterApplyRequest(BaseModel):
    """Apply a cascade of filter bands to a baseline horn response."""
    frequencies: list[float]
    baseline_spl: list[float]
    baseline_impedance: list[float]
    baseline_phase: list[float]
    filter_bands: list[FilterBand]


class FilterApplyResponse(BaseModel):
    """Response from POST /filter/apply."""
    filtered_spl: list[float]
    filtered_impedance: list[float]
    filtered_phase: list[float]
    filter_magnitude_db: list[float]


class FilterSchematicResponse(BaseModel):
    """Response from GET /filter/schematic."""
    schematic: str


class FilterFromYamlRequest(BaseModel):
    """Request body for POST /filter/from-yaml."""
    yaml_path: str = Field(..., description="Path to YAML filter config file")
    frequencies: list[float]
    baseline_spl: list[float]
    baseline_impedance: list[float]
    baseline_phase: list[float]


class FilterFromYamlResponse(BaseModel):
    """Response from POST /filter/from-yaml."""
    filtered_spl: list[float]
    filtered_impedance: list[float]
    filtered_phase: list[float]
    filter_magnitude_db: list[float]
    bands_applied: int = Field(..., description="Number of enabled bands applied")


# ─── Throat Adapter ───────────────────────────────────────────────────────────

class ThroatAdapterComputeRequest(BaseModel):
    """Request body for POST /throat-adapter/compute."""
    D1_mm: float = Field(..., description="Input diameter (throat chamber side) in mm")
    D2_mm: float = Field(..., description="Output diameter (horn throat side) in mm")
    A1_deg: float = Field(..., description="Input side flare half-angle in degrees")
    A2_deg: float = Field(..., description="Output side flare half-angle in degrees")
    profile_type: str = Field(..., description="Profile type: cylindrical, conical, exponential, parabolic")
    length_mm: Optional[float] = Field(None, description="Explicit adapter length in mm (None = geometric minimum)")


class ThroatAdapterComputeResponse(BaseModel):
    """Response from POST /throat-adapter/compute."""
    ap1_m2: float = Field(..., description="Output-end area (horn throat side) in m²")
    lpt_m: float = Field(..., description="Adapter axial length in m")
    minimum_length_m: float = Field(..., description="Minimum geometrically feasible length in m")
    profile_type: str = Field(..., description="Profile type used")
    profile: dict = Field(..., description="Profile dict with x[], area[], diam[], A0, Ap1")


class ThroatAdapterProfileResponse(BaseModel):
    """Response from GET /throat-adapter/profile — raw profile preview."""
    x: list[float] = Field(..., description="Axial positions (m), normalised 0 → Lpt")
    area: list[float] = Field(..., description="Cross-sectional areas (m²) at each x")
    diam: list[float] = Field(..., description="Circular diameters (m) at each x")
    A0: float = Field(..., description="Input-end area (throat chamber side) in m²")
    Ap1: float = Field(..., description="Output-end area (horn throat side) in m²")


# ─── Spectrogram presets ──────────────────────────────────────────────────────


class SpectrogramPreset(BaseModel):
    """A single spectrogram analysis preset offering a time-frequency resolution trade-off."""

    name: str = Field(..., description="Human-readable preset name.")
    window_ms: float = Field(..., description="STFT window duration in milliseconds.")
    overlap: float = Field(..., description="STFT window overlap fraction (0–1).")
    description: str = Field(..., description="Description of the preset's intended use.")


class SpectrogramPresetsResponse(BaseModel):
    """Response from GET /spectrogram/presets."""

    presets: list[SpectrogramPreset] = Field(
        ...,
        description="List of available spectrogram analysis presets.",
    )


# ─── Horn System Synthesis Wizard (Hornresp page 067) ─────────────────────────

class HornSynthesisDriverSpec(BaseModel):
    """T-S parameter inputs for the Horn System Synthesis Wizard.

    Either provide a complete T-S set (fs, qts, vas, sd) for "with drive" mode,
    or a subset for "from specifications" mode where an assumed FE166NV2 driver
    is used as the reference.
    """

    fs: float = Field(..., description="Driver resonant frequency (Hz)")
    qts: float = Field(..., description="Total Q of the driver")
    vas: float = Field(..., description="Equivalent compliance volume (m³)")
    sd: float = Field(..., description="Piston area (m²)")
    re: Optional[float] = Field(None, description="Voice coil resistance (Ohms)")
    bl: Optional[float] = Field(None, description="Force factor (N/A)")
    qms: Optional[float] = Field(None, description="Mechanical Q")
    qes: Optional[float] = Field(None, description="Electrical Q")


class HornSynthesisRequest(BaseModel):
    """Request body for POST /horn-synthesis/compute.

    Synthesizes a complete horn system (driver, horn geometry, chambers, baffle)
    from T-S parameters and a target frequency range.  Implements the Hornresp
    page 067 "System Design" analytical formulas.

    Two modes:
    - "with_drive" (default): uses the provided T-S parameters directly.
    - "from_specs": uses the provided fs as a target cutoff; T-S derived from
      an assumed FE166NV2 driver if not fully specified.
    """

    driver: Optional[HornSynthesisDriverSpec] = Field(
        None,
        description="T-S parameters of the driver. Required for 'with_drive' mode. "
        "If omitted, 'from_specs' mode is used.",
    )
    mode: str = Field(
        "with_drive",
        description="Synthesis mode: 'with_drive' (use actual T-S params) or "
        "'from_specs' (synthesize from desired cutoff, using FE166NV2 as assumed driver).",
    )
    f_lower: float = Field(
        50.0,
        gt=0,
        description="Desired lower frequency limit of the horn (Hz). "
        "Used to compute the target cutoff F12 ≈ f_lower × 0.79.",
    )
    f_upper: float = Field(
        5000.0,
        gt=0,
        description="Desired upper frequency limit (Hz). Used for reference only; "
        "the horn geometry is synthesised from f_lower.",
    )
    target_qts: float = Field(
        0.65,
        gt=0,
        description="Target Qts for the rear-chamber alignment (range 0.5–0.8). "
        "Used to compute Vrc = Vas × (Qts² / Qts_target² − 1).",
    )
    throat_fraction: float = Field(
        1.0,
        gt=0,
        le=1,
        description="Throat area as a fraction of Sd (0.3–1.0). "
        "Lower values reduce high-frequency breakup risk.",
    )
    expansion_ratio: Optional[float] = Field(
        None,
        gt=0,
        description="Target mouth/throat area expansion ratio. "
        "If None, computed from cutoff and path-length constraints (min 6).",
    )
    profile_type: Literal["hyperbolic", "catenoidal", "exponential", "conical"] = Field(
        "hyperbolic",
        description="Horn expansion profile: 'hyperbolic' (T=0.7), "
        "'catenoidal' (T=1.0), 'exponential' (T→0), or 'conical'.",
    )


class HornSynthesisGeometry(BaseModel):
    """Synthesised horn geometry parameters."""

    throat_area_m2: float = Field(..., description="Throat area (m²)")
    throat_area_cm2: float = Field(..., description="Throat area (cm²)")
    throat_diameter_m: float = Field(..., description="Throat diameter (m)")
    throat_diameter_mm: float = Field(..., description="Throat diameter (mm)")
    mouth_area_m2: float = Field(..., description="Mouth area (m²)")
    mouth_area_cm2: float = Field(..., description="Mouth area (cm²)")
    mouth_width_m: float = Field(..., description="Approximate mouth width for rectangular cross-section (m)")
    path_length_m: float = Field(..., description="Total horn path length (m)")
    path_length_cm: float = Field(..., description="Total horn path length (cm)")
    cutoff_frequency_hz: float = Field(..., description="Synthesised cutoff frequency F12 (Hz)")
    hyperbolic_t: float = Field(..., description="Hyperbolic T parameter (0=catenoidal, 1=sinh)")
    profile_type: str = Field(..., description="Expansion profile type used")
    enclosure_type: str = Field("BLH", description="Enclosure type: BLH or FLH")
    expansion_ratio_achieved: float = Field(
        ..., description="Actual achieved mouth/throat area ratio"
    )


class HornSynthesisChambers(BaseModel):
    """Synthesised rear and throat chamber parameters."""

    vrc_m3: float = Field(..., description="Rear chamber volume (m³)")
    vrc_L: float = Field(..., description="Rear chamber volume (litres)")
    lrc_m: float = Field(..., description="Rear chamber path length (m)")
    lrc_cm: float = Field(..., description="Rear chamber path length (cm)")
    vtc_m3: float = Field(..., description="Throat chamber volume (m³)")
    vtc_cm3: float = Field(..., description="Throat chamber volume (cm³)")
    atc_m2: float = Field(..., description="Throat chamber area (m²)")
    atc_cm2: float = Field(..., description="Throat chamber area (cm²)")


class HornSynthesisResponse(BaseModel):
    """Response from POST /horn-synthesis/compute.

    Returns the complete synthesised horn system: driver T-S, horn geometry,
    chamber geometry, and a ready-to-use YAML snippet.
    """

    driver: HornSynthesisDriverSpec = Field(..., description="Driver T-S parameters used")
    mode: str = Field(..., description="Synthesis mode used")
    f_lower_hz: float = Field(..., description="Target lower frequency (Hz)")
    f_upper_hz: float = Field(..., description="Target upper frequency (Hz)")
    target_qts: float = Field(..., description="Target Qts used for alignment")
    geometry: HornSynthesisGeometry = Field(..., description="Synthesised horn geometry")
    chambers: HornSynthesisChambers = Field(..., description="Synthesised chamber geometry")
    yaml_snippet: str = Field(
        ...,
        description="Ready-to-paste YAML geometry snippet for a project file.",
    )
    warnings: dict[str, Optional[str]] = Field(
        ...,
        description="Validation warnings per parameter. None means OK; a string describes the concern.",
    )
    explanations: dict[str, str] = Field(
        ...,
        description="Plain-English explanation of each synthesised parameter.",
    )

