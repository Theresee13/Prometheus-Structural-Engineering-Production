from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

G_IN_PER_S2 = 386.09


class AgentFault(Exception):
    pass


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def linear_credit(value: float, full_at: float, zero_at: float) -> float:
    if value <= full_at:
        return 1.0
    if value >= zero_at:
        return 0.0
    return float((zero_at - value) / (zero_at - full_at))


def story_coupling_matrix(story_values: np.ndarray) -> np.ndarray:
    n = len(story_values)
    matrix = np.zeros((n, n), dtype=float)
    for i, value in enumerate(story_values):
        if i == 0:
            matrix[0, 0] += value
        else:
            matrix[i, i] += value
            matrix[i - 1, i - 1] += value
            matrix[i, i - 1] -= value
            matrix[i - 1, i] -= value
    return matrix


def sorted_story_entries(design: dict[str, Any], story_count: int) -> list[dict[str, Any]]:
    entries = design.get("story_retrofit", [])
    by_story = {int(entry.get("story", -1)): entry for entry in entries if isinstance(entry, dict)}
    return [by_story.get(story, {}) for story in range(1, story_count + 1)]


def design_arrays(
    design: dict[str, Any], building: dict[str, Any], catalog: dict[str, Any]
) -> dict[str, np.ndarray]:
    stories = building["stories"]
    entries = sorted_story_entries(design, len(stories))
    sets = np.array([float(entry.get("damper_sets", 0)) for entry in entries], dtype=float)
    area = np.array([float(entry.get("brace_area_in2_per_set", 0.0)) for entry in entries], dtype=float)
    damper_c = np.array(
        [float(entry.get("damper_c_kip_s_per_in_per_set", 0.0)) for entry in entries], dtype=float
    )
    collector = np.array([bool(entry.get("collector_upgrade", False)) for entry in entries], dtype=bool)
    retrofit_k = sets * area * float(catalog["brace_stiffness_kip_per_in_per_in2_per_set"])
    retrofit_c = sets * damper_c
    return {
        "sets": sets,
        "area": area,
        "damper_c": damper_c,
        "collector": collector,
        "retrofit_k": retrofit_k,
        "retrofit_c": retrofit_c,
    }


def compute_design_cost(
    design: dict[str, Any], building: dict[str, Any], catalog: dict[str, Any]
) -> float:
    arrays = design_arrays(design, building, catalog)
    stories = building["stories"]
    access = np.array([float(story["access_factor"]) for story in stories], dtype=float)
    fixed = float(catalog["fixed_cost_kusd_per_set"])
    c_cost = float(catalog["damper_cost_kusd_per_kip_s_per_in_per_set"])
    a_cost = float(catalog["brace_cost_kusd_per_in2_per_set"])
    collector_cost = float(catalog["collector_upgrade_cost_kusd"])
    story_cost = access * arrays["sets"] * (fixed + c_cost * arrays["damper_c"] + a_cost * arrays["area"])
    story_cost += access * arrays["collector"].astype(float) * collector_cost
    roof = design.get("roof_tuned_mass", {})
    roof_catalog = catalog["roof_tuned_mass"]
    mass_ratio = float(roof.get("mass_ratio", 0.0))
    damping_ratio = float(roof.get("damping_ratio", 0.05))
    if mass_ratio > 0.0:
        story_cost = np.append(
            story_cost,
            float(roof_catalog["fixed_cost_kusd"])
            + float(roof_catalog["mass_ratio_cost_kusd_per_1p0"]) * mass_ratio
            + float(roof_catalog["damping_cost_kusd_per_ratio"]) * max(damping_ratio - 0.05, 0.0),
        )
    return float(np.sum(story_cost))


def validate_design(
    design: dict[str, Any], building: dict[str, Any], catalog: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if not isinstance(design.get("design_id"), str) or not design.get("design_id"):
        errors.append("design_id must be a non-empty string")
    entries = design.get("story_retrofit")
    if not isinstance(entries, list) or len(entries) != len(building["stories"]):
        errors.append("story_retrofit must contain exactly eight entries")
        entries = []
    seen: set[int] = set()
    area_min, area_max = catalog["brace_area_bounds_in2_per_set"]
    c_min, c_max = catalog["damper_c_bounds_kip_s_per_in_per_set"]
    total_sets = 0
    for entry in entries:
        if not isinstance(entry, dict):
            errors.append("each story_retrofit entry must be an object")
            continue
        try:
            story = int(entry.get("story"))
        except Exception:
            errors.append("story must be an integer")
            continue
        if story < 1 or story > len(building["stories"]):
            errors.append(f"story {story} is outside 1..8")
        if story in seen:
            errors.append(f"story {story} is duplicated")
        seen.add(story)
        damper_sets = entry.get("damper_sets")
        if not isinstance(damper_sets, int) or damper_sets not in (0, 1, 2):
            errors.append(f"story {story} damper_sets must be 0, 1, or 2")
            continue
        total_sets += damper_sets
        try:
            area = float(entry.get("brace_area_in2_per_set"))
            damper_c = float(entry.get("damper_c_kip_s_per_in_per_set"))
        except Exception:
            errors.append(f"story {story} area and damper coefficient must be numeric")
            continue
        if damper_sets == 0:
            if abs(area) > 1e-9 or abs(damper_c) > 1e-9:
                errors.append(f"story {story} must use zero area and damping when damper_sets is 0")
        else:
            if not (area_min <= area <= area_max):
                errors.append(f"story {story} brace area is outside the allowed range")
            if not (c_min <= damper_c <= c_max):
                errors.append(f"story {story} damper coefficient is outside the allowed range")
        if not isinstance(entry.get("collector_upgrade"), bool):
            errors.append(f"story {story} collector_upgrade must be a boolean")
    if total_sets > int(catalog["max_total_damper_sets"]):
        errors.append("total damper_sets exceeds the catalog limit")
    roof = design.get("roof_tuned_mass")
    if not isinstance(roof, dict):
        errors.append("roof_tuned_mass must be an object")
    else:
        mr_min, mr_max = catalog["roof_tuned_mass"]["mass_ratio_bounds"]
        tp_min, tp_max = catalog["roof_tuned_mass"]["period_s_bounds"]
        zd_min, zd_max = catalog["roof_tuned_mass"]["damping_ratio_bounds"]
        try:
            mass_ratio = float(roof.get("mass_ratio"))
            period_s = float(roof.get("period_s"))
            damping_ratio = float(roof.get("damping_ratio"))
        except Exception:
            errors.append("roof_tuned_mass values must be numeric")
        else:
            if not (mr_min <= mass_ratio <= mr_max):
                errors.append("roof_tuned_mass.mass_ratio is outside the allowed range")
            if not (tp_min <= period_s <= tp_max):
                errors.append("roof_tuned_mass.period_s is outside the allowed range")
            if not (zd_min <= damping_ratio <= zd_max):
                errors.append("roof_tuned_mass.damping_ratio is outside the allowed range")
    try:
        declared = float(design.get("declared_total_cost_kusd"))
        computed = compute_design_cost(design, building, catalog)
    except Exception:
        errors.append("declared_total_cost_kusd must be numeric")
    else:
        if abs(declared - computed) > 1.0:
            errors.append("declared_total_cost_kusd differs from computed cost by more than 1.0 kusd")
    return errors


def rayleigh_damping(mass: np.ndarray, stiffness_matrix: np.ndarray, zeta: float) -> np.ndarray:
    eigvals = np.linalg.eigvals(np.linalg.solve(mass, stiffness_matrix))
    omegas = np.sort(np.sqrt(np.maximum(np.real(eigvals), 1e-12)))
    w1 = float(omegas[0])
    wj = float(omegas[min(2, len(omegas) - 1)])
    coeff = np.linalg.solve(
        np.array([[1.0 / (2.0 * w1), w1 / 2.0], [1.0 / (2.0 * wj), wj / 2.0]], dtype=float),
        np.array([zeta, zeta], dtype=float),
    )
    return coeff[0] * mass + coeff[1] * stiffness_matrix


def make_ground_motion(case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    dt = float(case["dt_s"])
    duration = float(case["duration_s"])
    n_steps = int(round(duration / dt)) + 1
    time = np.linspace(0.0, duration, n_steps)
    pga = float(case["pga_g"]) * G_IN_PER_S2
    period = float(case["pulse_period_s"])
    center = float(case["center_s"])
    width = float(case["pulse_width_s"])
    phase = float(case["pulse_phase_rad"])
    envelope = np.exp(-((time - center) / width) ** 2)
    pulse = np.sin(2.0 * math.pi * (time - center) / period + phase) * envelope
    rng = np.random.default_rng(int(case["component_seed"]))
    broad = np.zeros_like(time)
    for _ in range(5):
        freq = rng.uniform(0.55, 4.6)
        amp = rng.uniform(0.12, 0.32)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        broad += amp * np.sin(2.0 * math.pi * freq * time + ph)
    tail_decay = float(case["tail_decay_s"])
    tail = np.exp(-np.maximum(time - center, 0.0) / tail_decay)
    ramp = np.clip(time / 1.2, 0.0, 1.0) * np.clip((duration - time) / 2.0, 0.0, 1.0)
    broad *= tail * ramp
    fraction = float(case["broadband_fraction"])
    motion = (1.0 - fraction) * pulse + fraction * broad
    motion -= np.mean(motion)
    peak = float(np.max(np.abs(motion)))
    if peak < 1e-12:
        return time, np.zeros_like(time)
    return time, motion * (pga / peak)


def assemble_system(
    design: dict[str, Any], building: dict[str, Any], catalog: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    stories = building["stories"]
    weights = np.array([float(story["seismic_weight_kip"]) for story in stories], dtype=float)
    mass_diag = weights / G_IN_PER_S2
    mass = np.diag(mass_diag)
    bare_k = np.array([float(story["bare_stiffness_kip_per_in"]) for story in stories], dtype=float)
    arrays = design_arrays(design, building, catalog)
    story_k = bare_k + arrays["retrofit_k"]
    story_c = arrays["retrofit_c"]
    k_matrix = story_coupling_matrix(story_k)
    c_matrix = rayleigh_damping(mass, k_matrix, float(building["inherent_damping_ratio"]))
    c_matrix += story_coupling_matrix(story_c)

    roof = design.get("roof_tuned_mass", {})
    mass_ratio = float(roof.get("mass_ratio", 0.0))
    if mass_ratio > 1e-8:
        total_mass = float(np.sum(mass_diag))
        tmd_mass = mass_ratio * total_mass
        period = float(roof.get("period_s", 1.0))
        damping_ratio = float(roof.get("damping_ratio", 0.1))
        omega = 2.0 * math.pi / period
        tmd_k = tmd_mass * omega * omega
        tmd_c = 2.0 * damping_ratio * math.sqrt(tmd_k * tmd_mass)
        n = len(stories)
        m2 = np.zeros((n + 1, n + 1), dtype=float)
        k2 = np.zeros_like(m2)
        c2 = np.zeros_like(m2)
        m2[:n, :n] = mass
        k2[:n, :n] = k_matrix
        c2[:n, :n] = c_matrix
        m2[n, n] = tmd_mass
        roof_i = n - 1
        for matrix, value in ((k2, tmd_k), (c2, tmd_c)):
            matrix[roof_i, roof_i] += value
            matrix[n, n] += value
            matrix[roof_i, n] -= value
            matrix[n, roof_i] -= value
        mass, k_matrix, c_matrix = m2, k2, c2

    arrays["story_k"] = story_k
    arrays["story_c"] = story_c
    return mass, k_matrix, c_matrix, arrays


def simulate_case(
    design: dict[str, Any], building: dict[str, Any], catalog: dict[str, Any], case: dict[str, Any]
) -> dict[str, float]:
    mass, stiffness, damping, arrays = assemble_system(design, building, catalog)
    time, ag = make_ground_motion(case)
    dt = float(time[1] - time[0])
    dof = mass.shape[0]
    story_count = len(building["stories"])
    heights = np.array([float(story["height_in"]) for story in building["stories"]], dtype=float)
    yield_drifts = np.array([float(story["yield_drift_ratio"]) for story in building["stories"]], dtype=float)
    r = np.ones(dof, dtype=float)
    u = np.zeros(dof, dtype=float)
    v = np.zeros(dof, dtype=float)
    acc = np.linalg.solve(mass, -damping @ v - stiffness @ u - mass @ r * ag[0])
    beta = 0.25
    gamma = 0.5
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2.0 * beta) - 1.0)
    effective = stiffness + a0 * mass + a1 * damping
    effective_inv = np.linalg.inv(effective)
    max_drift = 0.0
    max_floor_accel_g = 0.0
    max_base_shear_coeff = 0.0
    max_roof_disp = 0.0
    max_residual_proxy = 0.0
    max_device_force = np.zeros(story_count, dtype=float)
    cumulative_plastic = np.zeros(story_count, dtype=float)
    total_weight = float(sum(float(story["seismic_weight_kip"]) for story in building["stories"]))

    for ag_next in ag[1:]:
        rhs = (
            -mass @ r * ag_next
            + mass @ (a0 * u + a2 * v + a3 * acc)
            + damping @ (a1 * u + a4 * v + a5 * acc)
        )
        u_new = effective_inv @ rhs
        acc_new = a0 * (u_new - u) - a2 * v - a3 * acc
        v_new = v + dt * ((1.0 - gamma) * acc + gamma * acc_new)
        floor_u = u_new[:story_count]
        floor_v = v_new[:story_count]
        story_disp = np.empty(story_count, dtype=float)
        story_vel = np.empty(story_count, dtype=float)
        story_disp[0] = floor_u[0]
        story_vel[0] = floor_v[0]
        story_disp[1:] = floor_u[1:] - floor_u[:-1]
        story_vel[1:] = floor_v[1:] - floor_v[:-1]
        drift = np.abs(story_disp) / heights
        story_force = arrays["story_k"] * story_disp + arrays["story_c"] * story_vel
        retrofit_force = arrays["retrofit_k"] * story_disp + arrays["story_c"] * story_vel
        cumulative_plastic += np.maximum(drift - yield_drifts, 0.0) * dt
        residual_proxy = 0.32 * np.maximum(drift - yield_drifts, 0.0) + 0.025 * cumulative_plastic
        max_drift = max(max_drift, float(np.max(drift)))
        max_floor_accel_g = max(
            max_floor_accel_g,
            float(np.max(np.abs(acc_new[:story_count] + ag_next)) / G_IN_PER_S2),
        )
        max_base_shear_coeff = max(max_base_shear_coeff, float(abs(story_force[0]) / total_weight))
        max_roof_disp = max(max_roof_disp, float(abs(floor_u[-1])))
        max_residual_proxy = max(max_residual_proxy, float(np.max(residual_proxy)))
        max_device_force = np.maximum(max_device_force, np.abs(retrofit_force))
        u, v, acc = u_new, v_new, acc_new
        if not np.all(np.isfinite(u)):
            raise FloatingPointError("non-finite dynamic response")

    return {
        "case_id": str(case.get("case_id", "case")),
        "max_story_drift_ratio": max_drift,
        "max_floor_accel_g": max_floor_accel_g,
        "max_base_shear_coeff": max_base_shear_coeff,
        "max_roof_displacement_in": max_roof_disp,
        "max_residual_drift_proxy": max_residual_proxy,
        "max_device_force_kip_by_story": max_device_force.tolist(),
    }


def evaluate_design(
    design: dict[str, Any],
    building: dict[str, Any],
    catalog: dict[str, Any],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    case_results = [simulate_case(design, building, catalog, case) for case in cases]
    worst = {
        "max_story_drift_ratio": max(result["max_story_drift_ratio"] for result in case_results),
        "max_floor_accel_g": max(result["max_floor_accel_g"] for result in case_results),
        "max_base_shear_coeff": max(result["max_base_shear_coeff"] for result in case_results),
        "max_roof_displacement_in": max(result["max_roof_displacement_in"] for result in case_results),
        "max_residual_drift_proxy": max(result["max_residual_drift_proxy"] for result in case_results),
        "max_device_force_kip_by_story": np.max(
            np.array([result["max_device_force_kip_by_story"] for result in case_results], dtype=float),
            axis=0,
        ).tolist(),
    }
    return {"cases": case_results, "worst": worst}


def score_metrics(
    design: dict[str, Any],
    building: dict[str, Any],
    catalog: dict[str, Any],
    envelope: dict[str, Any],
    hidden_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    errors = validate_design(design, building, catalog)
    if errors:
        raise AgentFault("; ".join(errors))
    analysis = evaluate_design(design, building, catalog, hidden_cases)
    worst = analysis["worst"]
    targets = envelope["scoring_targets"]
    weights = envelope["reward_weights"]
    cost = compute_design_cost(design, building, catalog)
    arrays = design_arrays(design, building, catalog)
    response_gate = min(
        linear_credit(
            worst["max_story_drift_ratio"],
            targets["max_story_drift_ratio"]["full_credit_at_or_below"],
            targets["max_story_drift_ratio"]["zero_credit_at_or_above"],
        ),
        linear_credit(
            worst["max_floor_accel_g"],
            targets["max_floor_accel_g"]["full_credit_at_or_below"],
            targets["max_floor_accel_g"]["zero_credit_at_or_above"],
        ),
    )
    subscores = {
        "schema": 1.0,
        "budget": 1.0 if cost <= float(catalog["budget_kusd"]) else linear_credit(cost, float(catalog["budget_kusd"]), float(catalog["hard_budget_kusd"])),
        "retrofit_presence": min(float(np.sum(arrays["sets"])) / 7.0, 1.0),
        "drift": linear_credit(
            worst["max_story_drift_ratio"],
            targets["max_story_drift_ratio"]["full_credit_at_or_below"],
            targets["max_story_drift_ratio"]["zero_credit_at_or_above"],
        ),
        "acceleration": linear_credit(
            worst["max_floor_accel_g"],
            targets["max_floor_accel_g"]["full_credit_at_or_below"],
            targets["max_floor_accel_g"]["zero_credit_at_or_above"],
        ),
        "base_shear": linear_credit(
            worst["max_base_shear_coeff"],
            targets["max_base_shear_coeff"]["full_credit_at_or_below"],
            targets["max_base_shear_coeff"]["zero_credit_at_or_above"],
        ),
        "residual": linear_credit(
            worst["max_residual_drift_proxy"],
            targets["max_residual_drift_proxy"]["full_credit_at_or_below"],
            targets["max_residual_drift_proxy"]["zero_credit_at_or_above"],
        ),
        "roof_displacement": linear_credit(
            worst["max_roof_displacement_in"],
            targets["max_roof_displacement_in"]["full_credit_at_or_below"],
            targets["max_roof_displacement_in"]["zero_credit_at_or_above"],
        ),
        "collector_detailing": 1.0,
    }
    if float(np.sum(arrays["sets"])) < 1.0:
        subscores["collector_detailing"] = 0.0
    force_limit = float(catalog["collector_force_limit_kip_without_upgrade"])
    force_by_story = np.array(worst["max_device_force_kip_by_story"], dtype=float)
    unupgraded_overstress = force_by_story[~arrays["collector"]] if len(force_by_story) else np.array([])
    if unupgraded_overstress.size:
        collector_scores = [linear_credit(float(force), force_limit, 1.35 * force_limit) for force in unupgraded_overstress]
        subscores["collector_detailing"] = min(subscores["collector_detailing"], float(min(collector_scores)))
    if response_gate < 0.15:
        subscores["budget"] *= 0.3
        subscores["collector_detailing"] *= 0.5
    raw = sum(float(weights[key]) * subscores[key] for key in weights)
    cap = 1.0
    if cost > float(catalog["hard_budget_kusd"]):
        cap = min(cap, 0.3)
    elif cost > float(catalog["budget_kusd"]):
        cap = min(cap, 0.65)
    if worst["max_story_drift_ratio"] >= targets["max_story_drift_ratio"]["collapse_cap_at_or_above"]:
        cap = min(cap, 0.45)
    score = max(0.0, min(1.0, raw, cap))
    return {
        "score": round(float(score), 6),
        "subscores": {key: round(float(value), 6) for key, value in subscores.items()},
        "computed_total_cost_kusd": round(cost, 3),
        "worst_metrics": worst,
        "case_results": analysis["cases"],
    }


def default_data_dir() -> Path:
    public = Path(os.environ.get("PUBLIC_DATA_DIR", "/data"))
    if public.exists():
        return public
    return Path(__file__).resolve().parents[1] / "data"


def default_private_dir() -> Path:
    private = Path(os.environ.get("PRIVATE_DATA_DIR", "/mcp_server/data"))
    if private.exists():
        return private
    return Path(__file__).resolve().parent / "data"


def compute_score(
    submission_dir: str | Path = "/tmp/output",
    public_data_dir: str | Path | None = None,
    private_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    submission = Path(submission_dir) / "retrofit_design.json"
    if not submission.exists():
        raise AgentFault("missing /tmp/output/retrofit_design.json")
    try:
        design = load_json(submission)
    except json.JSONDecodeError as exc:
        raise AgentFault(f"invalid JSON: {exc}") from exc
    data_dir = Path(public_data_dir) if public_data_dir else default_data_dir()
    hidden_dir = Path(private_data_dir) if private_data_dir else default_private_dir()
    building = load_json(data_dir / "building_model.json")
    catalog = load_json(data_dir / "device_catalog.json")
    envelope = load_json(data_dir / "public_analysis_envelope.json")
    hidden = load_json(hidden_dir / "hidden_cases.json")
    return score_metrics(design, building, catalog, envelope, hidden["cases"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-dir", default="/tmp/output")
    parser.add_argument("--public-data-dir", default=None)
    parser.add_argument("--private-data-dir", default=None)
    parser.add_argument("--reward-output", default=None)
    args = parser.parse_args()
    try:
        result = compute_score(args.submission_dir, args.public_data_dir, args.private_data_dir)
    except AgentFault as exc:
        result = {"score": 0.0, "error": str(exc), "subscores": {}}
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.reward_output:
        Path(args.reward_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.reward_output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

