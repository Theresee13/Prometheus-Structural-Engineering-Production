# Task: Near-Fault Damper Retrofit

Design a seismic retrofit for an eight-story special-occupancy frame using
supplemental viscous damper sets, steel chevron brace members, collector
upgrades, and an optional roof inertial device. Submit exactly one JSON file:

`/tmp/output/retrofit_design.json`

Do not place the final answer anywhere else.

## Public Files

The following files are available under `/data`:

- `building_model.json`: story weights, story heights, bare lateral stiffness,
  yield drift thresholds, and access factors.
- `device_catalog.json`: design-variable bounds, cost model, brace stiffness
  contribution, collector force limit, and roof device limits.
- `design_schema.json`: required JSON structure.
- `public_hazard_cases.json`: public synthetic pulse cases for calibration.
- `public_analysis_envelope.json`: hidden-case parameter ranges and scoring
  targets.
- `retrofit_analysis.py`: a deterministic helper for checking candidate designs
  against the public cases and for generating additional in-band synthetic
  cases.
- `starter_design.json`: a valid but intentionally weak starting point.

## Required JSON Schema

The file must be a JSON object with these keys:

- `design_id`: string.
- `story_retrofit`: list with exactly eight entries, one per story.
- `roof_tuned_mass`: object describing the optional roof inertial device.
- `declared_total_cost_kusd`: number.

Each `story_retrofit` entry must contain:

- `story`: integer from 1 through 8, with no duplicates.
- `damper_sets`: integer 0, 1, or 2.
- `brace_area_in2_per_set`: number. Use 0 when `damper_sets` is 0; otherwise
  use a value from 4.0 through 18.0.
- `damper_c_kip_s_per_in_per_set`: number. Use 0 when `damper_sets` is 0;
  otherwise use a value from 1.2 through 7.5.
- `collector_upgrade`: boolean.

`roof_tuned_mass` must contain:

- `mass_ratio`: number from 0.0 through 0.025.
- `period_s`: number from 0.75 through 1.65. If `mass_ratio` is 0.0, this
  value is still required but has negligible effect.
- `damping_ratio`: number from 0.05 through 0.22. If `mass_ratio` is 0.0, this
  value is still required but has negligible effect.

## Design Rules

- The total number of damper sets must not exceed 10.
- The computed total cost must not exceed 1040.0 kusd. Designs over the budget
  are heavily capped by the grader.
- The value in `declared_total_cost_kusd` must be within 1.0 kusd of the cost
  computed from `device_catalog.json`.
- A collector upgrade is needed on any story whose peak combined retrofit
  damper-plus-brace force exceeds the disclosed collector force limit.
- Use kip, inch, second, and g units exactly as defined in the public files.

The cost of a story retrofit is:

`access_factor * damper_sets * (fixed_cost_kusd_per_set + damper_cost_kusd_per_kip_s_per_in_per_set * damper_c_kip_s_per_in_per_set + brace_cost_kusd_per_in2_per_set * brace_area_in2_per_set)`

If `collector_upgrade` is true, add:

`access_factor * collector_upgrade_cost_kusd`

The roof inertial device cost is:

`fixed_cost_kusd + mass_ratio_cost_kusd_per_1p0 * mass_ratio + damping_cost_kusd_per_ratio * max(damping_ratio - 0.05, 0.0)`

## Scoring Summary

The hidden grader evaluates the submitted design on deterministic in-band
near-fault pulse cases. The hidden cases follow the ranges disclosed in
`public_analysis_envelope.json`; they are not the same as the public cases.

Reward is based on:

- valid schema and units;
- staying within the 1040.0 kusd budget;
- using a nontrivial but sparse retrofit layout;
- worst-case peak interstory drift ratio;
- worst-case floor acceleration;
- worst-case base-shear coefficient;
- worst-case residual-drift proxy after yield-threshold exceedance;
- worst-case roof displacement;
- collector force checks.

Good full-credit targets are disclosed in `public_analysis_envelope.json`.
Zero-credit response levels are also disclosed there. The scoring is smooth
between those levels, with hard caps for invalid files, severely over-budget
designs, unstable numerical response, or collapse-level drift. A valid empty or
near-empty retrofit is expected to score poorly.
