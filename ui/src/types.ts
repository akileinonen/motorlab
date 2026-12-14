// Data contract between the UI and the Python bridge (ui/server/api.py).
// The design document uses SI units (metres, radians unless the name says
// otherwise) and mirrors the core dataclasses field for field.

export type RotorType = "inner" | "outer";
export type PhaseName = "A" | "B" | "C";

export interface Geometry {
  slots: number;
  poles: number;
  stator_gap_radius: number;
  airgap: number;
  magnet_thickness: number;
  stack_length: number;
  tooth_width: number;
  slot_depth: number;
  stator_yoke: number;
  rotor_yoke: number;
  slot_opening: number;
  tooth_tip_height: number;
  magnet_arc_ratio: number;
  rotor_type: RotorType;
  magnetization: "radial" | "parallel";
  skew_deg: number;
}

export interface WindingSpec {
  turns_per_coil: number;
  wire_diameter: number;
  strands: number;
  parallel_paths: number;
  connection: "star" | "delta";
  layers: 1 | 2;
  coil_span: number | null;
  slot_liner: number;
  end_extension: number;
  insulation_grade: number;
}

export interface Drive {
  v_dc: number;
  i_max: number;
  control: "sine" | "six_step";
  modulation: number;
  field_weakening: boolean;
}

export interface Thermal {
  ambient: number;
  h_conv: number;
  cooling_area: number | null;
  k_winding: number;
  k_liner: number;
  h_contact: number;
  h_end_winding: number | null;
  T_winding_max: number;
  magnet_coupling: number;
  iron_loss_factor: number;
  bearing_friction: number | null;
  windage_cf: number;
}

export interface Design {
  machine_type: "spm";
  geometry: Geometry;
  winding: WindingSpec;
  magnet: string;
  steel: string;
  rotor_steel: string;
  drive: Drive;
  thermal: Thermal;
  /** Optional rotor construction (affects rotor eddy losses); passed through to the core untouched. */
  rotor?: { back_iron?: "solid" | "laminated"; magnet_segments_circumferential?: number; magnet_segments_axial?: number; [k: string]: unknown };
}

export interface Radii {
  R_rotor_back: number;
  R_r: number;
  R_m: number;
  R_s: number;
  R_slot_top: number;
  R_slot_bottom: number;
  R_stator_back: number;
  outer_radius: number;
}

/** One coil: go side in slot_in, return side in slot_out. Slot s is centred at
 *  mechanical angle 360*s/Qs deg; tooth s sits between slot s and s+1.
 *  sign +1 = positive phase current flows counter-clockwise seen from the air gap. */
export interface Coil {
  phase: PhaseName;
  sign: 1 | -1;
  slot_in: number;
  slot_out: number;
}

export interface WindingInfo {
  slots: number;
  poles: number;
  layers: number;
  coil_span_slots: number;
  slots_per_pole_per_phase: number;
  concentrated: boolean;
  winding_factor_fundamental: number;
  winding_factors_electrical: Record<string, number>;
  coils_per_phase: number;
  valid_parallel_paths: number[];
  cogging_periods_per_rev: number;
  force_symmetry_gcd: number;
  unbalanced_magnetic_pull: boolean;
  periodicity: number;
  harmonic_leakage_factor: number;
  slot_layout: string;
  tooth_layout: string | null;
  coils: Coil[];
}

export interface PlanStep {
  coil: number; // index into WindingInfo.coils
  tooth: number | null; // tooth index for tooth-wound coils
  slot_in: number;
  slot_out: number;
  sign: 1 | -1;
  direction: "CCW" | "CW";
  turns: number;
  order: number; // 1-based position in the series chain of its path
}

export interface WindingPlan {
  concentrated: boolean;
  layers: number;
  coil_span_slots: number;
  parallel_paths: number;
  connection: "star" | "delta";
  turns_per_coil: number;
  strands_in_hand: number;
  wire_diameter_mm: number;
  insulated_diameter_mm: number;
  mean_turn_length_mm: number;
  wire_length_per_coil_m: number;
  wire_length_per_phase_m: number;
  wire_length_total_m: number;
  direction_convention: string;
  phases: { phase: PhaseName; paths: { path: number; coils: PlanStep[] }[] }[];
}

export interface Warning {
  level: "warning" | "error" | "info";
  code: string;
  message: string;
}

export interface IronFlux {
  saturation_factor: number;
  B_tooth: number;
  B_stator_yoke: number;
  B_rotor_yoke: number;
  B_gap_fund: number;
  B_gap_mean_over_magnet: number;
  flux_per_pole: number;
}

export interface Evaluation {
  design: Design;
  radii: Radii;
  geometry_derived: Record<string, number>;
  winding: WindingInfo;
  plan: WindingPlan;
  parameters: {
    pole_pairs: number;
    psi_m_Wb: number;
    R_phase_ohm: number;
    R_line_line_ohm: number;
    L_sync_H: number;
    L_line_line_H: number;
    electrical_time_constant_ms: number;
    ke_line_peak_Vs_per_rad: number;
    kv_rpm_per_V: number;
    kt_Nm_per_Apeak: number;
    kt_Nm_per_Arms: number;
    motor_constant_Nm_per_sqrtW: number;
    characteristic_current_A: number;
    inductance_breakdown_phase_H: Record<string, number>;
    carter_coefficient: number;
    series_turns_per_phase: number;
    winding_factor: number;
    [k: string]: unknown;
  };
  fill: {
    copper_fill: number;
    insulated_fill: number;
    conductors_per_slot: number;
    slot_area_mm2: number;
    slot_liner_area_mm2: number;
  };
  masses_kg: Record<string, number>;
  rotor_inertia_kgm2: number;
  iron: IronFlux;
  cogging_peak_Nm: number;
  drive: { v_max_phase_peak_V: number; no_load_speed_rpm: number };
  warnings: Warning[];
}

export interface Waveforms {
  speed_rpm: number;
  i_peak_A: number;
  mode: "sine" | "six_step";
  gamma_deg: number;
  T_magnet_C: number;
  theta_e_deg: number[];
  rotor_angle_deg: number[];
  emf_phase_V: number[][]; // [3][n]
  emf_line_V: number[][]; // [3][n]
  emf_line_labels: string[];
  flux_linkage_Wb: number[][];
  phase_current_A: number[][];
  torque_Nm: number[];
  torque_cogging_Nm: number[];
  torque_mean_Nm: number;
  torque_ripple_pp_Nm: number;
  torque_ripple_pct: number | null;
  emf_harmonics: {
    order: number[];
    phase_rel: number[];
    line_rel: number[];
    thd_phase: number;
    thd_line: number;
  };
  emf_phase_peak_V: number;
  emf_line_peak_V: number;
  emf_line_rms_V: number;
  cogging: {
    rotor_angle_deg: number[];
    torque_Nm: number[];
    period_deg: number;
    peak_Nm: number;
    note: string;
  };
}

export interface FieldResult {
  model: string;
  rotor_angle_deg: number;
  T_magnet_C: number;
  saturation_factor: number;
  theta_deg: number[]; // [n_theta], mechanical, stator frame
  gap: { radius_m: number; Br_T: number[]; Bt_T: number[]; Br_fundamental_T: number; Br_peak_T: number };
  harmonics: { order_electrical: number[]; Br_T: number[] };
  /** Polar grid from the rotor iron surface (R_r) to the stator surface. Arrays are [n_r][n_theta]. */
  map: {
    r_m: number[];
    Br_T: number[][];
    Bt_T: number[][];
    Bmag_T: number[][];
    R_r: number;
    R_m: number;
    R_s_eff: number;
    R_s: number;
  };
  iron: IronFlux;
}

export interface Losses {
  copper_dc: number;
  copper_ac: number;
  iron: number;
  magnet: number;
  rotor_iron: number;
  mechanical: number;
  total: number;
}

export interface OperatingPoint {
  speed_rpm: number;
  torque_Nm: number;
  torque_em_Nm: number;
  power_out_W: number;
  power_in_W: number;
  efficiency: number;
  i_d_A: number;
  i_q_A: number;
  i_peak_A: number;
  i_rms_A: number;
  v_peak_phase_V: number;
  v_limit_V: number;
  power_factor: number;
  frequency_Hz: number;
  current_density_A_per_mm2: number;
  losses_W: Losses;
  feasible: boolean;
  limit: string | null;
  T_winding_C: number;
  T_magnet_C: number;
  T_stator_C?: number;
  thermal_ok?: boolean;
  demag: {
    B_magnet_min: number;
    B_magnet_open_circuit_min: number;
    B_armature: number;
    B_knee: number;
    margin_T: number;
    safe: boolean;
  };
  thermal_network: Record<string, number>;
  limits: { T_winding_max_C: number; T_magnet_max_C: number; i_max_A: number; v_max_V: number };
}

export interface EfficiencyMap {
  speed_rpm: number[]; // [n_speed]
  torque_Nm: number[]; // [n_torque]
  efficiency: (number | null)[][]; // [n_torque][n_speed], null = infeasible
  loss_W: (number | null)[][];
  power_W: (number | null)[][];
  envelope_torque_Nm: number[]; // max torque at each speed
  envelope_power_W: number[];
  peak_efficiency: number | null;
  peak_efficiency_at: { speed_rpm: number; torque_Nm: number };
  T_winding_C: number;
  T_magnet_C: number;
  no_load_speed_rpm: number;
}

export interface Catalog {
  api_version: number;
  magnets: Record<string, { name: string; Br_20: number; mu_r: number; Hcj_20: number; T_max: number; density: number; [k: string]: unknown }>;
  steels: Record<string, { name: string; thickness: number; density: number; [k: string]: unknown }>;
  wire_sizes_mm: { metric: number[]; awg: number[] };
  presets: { name: string; description: string; design: Design }[];
  default_design: Design;
}

export interface ComboRow {
  slots: number;
  poles: number;
  q: number;
  coil_span: number;
  kw1: number;
  cogging_periods_per_rev: number;
  force_symmetry_gcd: number;
  unbalanced_magnetic_pull: boolean;
  harmonic_leakage_factor: number;
  max_parallel_paths: number;
}

/** One FEM solution resampled on an n x n grid (see ui/server/api.py fem_field). */
export interface FemField {
  model: string;
  mode: "open" | "load" | "armature";
  rotor_angle_deg: number;
  gamma_deg: number;
  i_peak_A: number;
  currents_A: number[]; // phase-winding currents [A, B, C]
  torque_Nm: number;
  flux_linkage_Wb: number[];
  converged: boolean;
  solve_time_s: number;
  n: number; // grid is n x n, row 0 at the top (y = +extent), x to the right
  extent_m: number; // grid spans [-extent, +extent] in x and y
  outer_radius_m: number;
  b_scale_T: number; // bmag byte 255 = this many tesla (fixed, so frames compare)
  b_max_T: number;
  a_min: number; // a uint16 0 = a_min, 65535 = a_max  [Wb/m]
  a_max: number;
  bmag: string; // base64 uint8[n*n]
  a: string; // base64 little-endian uint16[n*n]; contour lines of A are flux lines
  region: string; // base64 uint8[n*n]; 255 = outside the machine
  region_names: Record<string, string>; // "0": "air", "1": "stator_iron", "2": "rotor_iron", "3": "magnet", "4": "coil"
  iron: Record<string, number>;
  mesh: { nodes: number; triangles: number; sectors: number };
}

export interface Fem3dPart {
  n_vertices: number;
  n_triangles: number;
  n_triangles_mid: number;
  pos: string; // base64 little-endian float32[3 n_vertices], metres, stator frame, z along the shaft
  b: string; // base64 uint8[n_vertices]; 255 = b_scale_T
  h: string; // uint8, logarithmic over h_log_range (log10 A/m)
  mu: string; // uint8, logarithmic over mu_log_range (log10 mu_r)
  tri: string; // base64 little-endian uint32[3 n_triangles], counter-clockwise seen from outside
  tri_mid: string; // faces in the mirror plane z = 0 (half models)
}

export interface Fem3dLines {
  n_lines: number;
  n_points: number;
  bound_m: number; // int16 32767 = this many metres
  pos: string; // base64 little-endian int16[3 n_points]
  b: string; // base64 uint8[n_points]; 255 = b_scale_T
  start: string; // base64 uint32[n_lines + 1]: first point of each line
}

export interface Fem3dRegionStat { region: string; B_mean: number; B_max: number; B_p99: number; mu_r_min: number; volume_m3: number }

/** Everything about a 3-D job that does not change from frame to frame. */
export interface Fem3dMeta {
  model: string;
  mode: "open" | "load";
  gamma_deg: number;
  i_peak_A: number;
  quality: "fast" | "fine";
  overhang_mm: number;
  n_frames: number;
  period_deg: number; // one electrical period in mechanical degrees: the span of an animation
  mirror: boolean; // true: the solved parts cover z >= 0 only
  skewed: boolean;
  lines: boolean;
  line_cutoff?: number;
  b_scale_T: number;
  h_log_range: [number, number];
  mu_log_range: [number, number];
  stack_length_m: number;
  outer_radius_m: number;
  mesh: Record<string, unknown> & { dofs: number; tetrahedra: number; levels: number };
  end_effects: null | {
    flux_factor: number; L_end: number; L_sync_3d: number; L_sync_no_ends: number;
    torque_factor?: number; torque_3d?: number; torque_no_ends?: number; i_q?: number;
    B_tooth_mid_stack: number; B_tooth_stack_end: number;
  };
  end_effects_note: string | null;
  slice: {
    n_nodes: number; n_triangles: number;
    x: string; y: string; // float32[n_nodes], metres, each body in its own frame
    tri: string; // uint32[3 n_triangles]
    node_rotor: string; // uint8[n_nodes]: 1 = turns with the rotor
    region?: string; // uint8[n_layers * n_triangles]: material of each prism
    z_m: number[]; // layer boundaries
    n_sectors: number;
    region_names: Record<string, string>;
  };
}

/** One solved rotor position. */
export interface Fem3dFrame {
  index: number;
  rotor_angle_deg: number;
  currents_A: number[];
  torque_Nm: number;
  flux_linkage_Wb: number[];
  converged: boolean;
  iterations: number;
  solve_time_s: number;
  iron: Record<string, number>;
  regions: Fem3dRegionStat[];
  tooth_profile: { z_mm: number[]; B_T: number[] };
  lines: Fem3dLines;
  slice: { b: string; h: string; mu: string }; // uint8[n_layers * n_triangles] each
  cut_start_deg: number;
  cut_deg: number;
  parts: Partial<Record<"stator" | "rotor" | "magnet", Fem3dPart>>;
}

export interface Fem3dStatus {
  state: "running" | "done" | "error";
  step: number;
  stage: string;
  compare: boolean;
  frames_ready: number;
  n_frames: number;
  elapsed_s: number;
  stage_elapsed_s: number;
  meta: Fem3dMeta | null;
  error?: string;
}

export interface Fem3dProbe {
  x_mm: number; y_mm: number; z_mm: number;
  B_T: [number, number, number];
  B_abs_T: number; B_radial_T: number; B_tangential_T: number; B_axial_T: number;
}

/** motorlab.buildkit.winding_plan output; only the parts the UI relies on are typed. */
export interface BuildPlan {
  summary: Record<string, unknown>;
  conventions: Record<string, string>;
  phases: unknown[];
  connection: {
    type: string;
    parallel_paths: number;
    terminals: { terminal: string; join: string[] }[];
    joints: { name: string; join: string[]; insulate?: boolean }[];
    rotation: { phase_order: string; direction_from_lead_end: string; note: string };
  };
  wire: Record<string, unknown>;
  resistance: Record<string, unknown>;
  slot_fill: Record<string, unknown>;
  checks: Record<string, unknown>;
  warnings: unknown[];
  bom: { item: string; quantity: number; unit: string; spec: string; note: string }[];
  steps: { n: number; title: string; text: string; items: unknown[]; kind: string }[];
}

export interface BuildPlanResult {
  plan: BuildPlan;
  winding_svg: string;
  connection_svg: string;
}

export interface BuildFiles {
  token: string;
  files: { path: string; description: string; bytes: number; url: string }[];
  zip_url: string;
  zip_name: string;
}

// ---- "Design for me" (motorlab.opt.tools through the bridge) ----------------
export interface OptSchemaProp { type?: string | string[]; description?: string; default?: unknown; enum?: string[]; exclusiveMinimum?: number }
export interface OptSchema {
  schema: { required: string[]; properties: Record<string, OptSchemaProp> };
  objective_names: Record<string, { metric: string; sense: "max" | "min" }>;
  example: Record<string, unknown>;
  mcp_command: string;
}
export interface OptSpecInfo { description: string; assumptions: Record<string, unknown>; notes: string[] }
export interface OptStart extends OptSpecInfo { study: string; run: string; state: string; budget: number; algorithm?: string | null }
export type OptRunState = "running" | "done" | "failed" | "interrupted";
export interface OptStatus {
  study: string; run: string; state: OptRunState; algorithm?: string; budget?: number; error?: string | null;
  progress?: { n_evals: number; budget: number; n_feasible: number; n_failed?: number; elapsed_s?: number } | null;
}
export interface OptConstraint { name: string; metric: string; value: number | null; op: string; limit: number; satisfied: boolean; normalised_margin: number | null }
export interface OptCandidate {
  index: number; objectives: Record<string, number>; variables: Record<string, number>; feasible: boolean; violated: string[];
  constraints: OptConstraint[]; key_metrics: Record<string, number | null>; warnings: string[]; rationale: string; knee: boolean; design: Design;
}
export interface OptResults {
  study: string; run: string | null; n_evals: number; n_feasible: number;
  objectives: { name: string; sense: "max" | "min"; key: string; unit?: string }[];
  kind: "pareto_front" | "ranking"; knee: number | null; candidates: OptCandidate[]; note: string | null;
}
export interface OptStudies { root: string; studies: { name: string; created?: string; description?: string; objectives?: string[]; runs: string[] }[] }
