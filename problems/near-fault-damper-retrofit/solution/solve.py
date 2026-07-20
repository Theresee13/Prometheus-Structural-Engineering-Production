from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_public_helper(data_dir: Path):
    helper_path = data_dir / "retrofit_analysis.py"
    spec = importlib.util.spec_from_file_location("retrofit_analysis_public", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load public helper from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def design_from_values(
    building: dict[str, Any],
    catalog: dict[str, Any],
    sets: list[int],
    areas: list[float],
    dampers: list[float],
    collectors: list[bool],
    mass_ratio: float,
    period_s: float,
    damping_ratio: float,
    helper,
    design_id: str,
) -> dict[str, Any]:
    entries = []
    for story, damper_sets, area, damper_c, collector in zip(
        range(1, len(building["stories"]) + 1), sets, areas, dampers, collectors
    ):
        if damper_sets == 0:
            area = 0.0
            damper_c = 0.0
            collector = False
        entries.append(
            {
                "story": story,
                "damper_sets": int(damper_sets),
                "brace_area_in2_per_set": round(float(area), 3),
                "damper_c_kip_s_per_in_per_set": round(float(damper_c), 3),
                "collector_upgrade": bool(collector),
            }
        )
    design = {
        "design_id": design_id,
        "story_retrofit": entries,
        "roof_tuned_mass": {
            "mass_ratio": round(float(mass_ratio), 4),
            "period_s": round(float(period_s), 3),
            "damping_ratio": round(float(damping_ratio), 3),
        },
        "declared_total_cost_kusd": 0.0,
    }
    design["declared_total_cost_kusd"] = round(helper.compute_design_cost(design, building, catalog), 3)
    return design


def response_score_for_search(metrics: dict[str, Any], cost: float, budget: float) -> float:
    worst = metrics["worst"]
    drift = max(0.0, (0.0185 - worst["max_story_drift_ratio"]) / (0.0185 - 0.0122))
    accel = max(0.0, (3.85 - worst["max_floor_accel_g"]) / (3.85 - 2.5))
    base = max(0.0, (2.25 - worst["max_base_shear_coeff"]) / (2.25 - 1.62))
    roof = max(0.0, (19.0 - worst["max_roof_displacement_in"]) / (19.0 - 13.4))
    resid = max(0.0, (0.0045 - worst["max_residual_drift_proxy"]) / (0.0045 - 0.00135))
    budget_score = 1.0 if cost <= budget else max(0.0, (budget * 1.04 - cost) / (budget * 0.04))
    return 0.31 * drift + 0.22 * accel + 0.16 * base + 0.12 * roof + 0.12 * resid + 0.07 * budget_score


def build_search_cases(data_dir: Path, envelope: dict[str, Any], helper) -> list[dict[str, Any]]:
    cases = helper.load_json(data_dir / "public_hazard_cases.json")["cases"]
    seeds = [1501, 1511, 1523, 1543, 1571]
    cases.extend(helper.generated_case_from_seed(envelope, seed) for seed in seeds)
    return cases


def make_candidate(rng: np.random.Generator, building: dict[str, Any], catalog: dict[str, Any], helper, index: int):
    weights = np.array([story["seismic_weight_kip"] for story in building["stories"]], dtype=float)
    stiffness = np.array([story["bare_stiffness_kip_per_in"] for story in building["stories"]], dtype=float)
    vulnerability = weights / stiffness
    vulnerability /= vulnerability.max()
    lower_story_bias = np.array([1.25, 1.2, 1.13, 1.04, 0.92, 0.82, 0.72, 0.62])
    score = vulnerability * lower_story_bias * rng.uniform(0.82, 1.18, size=8)
    chosen = np.argsort(score)[::-1]
    sets = [0] * 8
    remaining = int(catalog["max_total_damper_sets"])
    for story_index in chosen:
        if remaining <= 0:
            break
        take = 2 if remaining >= 2 and rng.random() < 0.62 else 1
        sets[int(story_index)] = take
        remaining -= take
        if rng.random() < 0.18 and remaining < 3:
            break
    area_base = np.interp(vulnerability, [vulnerability.min(), vulnerability.max()], [8.5, 16.5])
    c_base = np.interp(vulnerability, [vulnerability.min(), vulnerability.max()], [3.6, 6.8])
    areas = np.clip(area_base * rng.uniform(0.86, 1.11, size=8), 4.0, 18.0).tolist()
    dampers = np.clip(c_base * rng.uniform(0.82, 1.12, size=8), 1.2, 7.5).tolist()
    collectors = [(sets[i] > 0 and i < 5) or (sets[i] == 2 and dampers[i] > 5.2) for i in range(8)]
    periods = helper.modal_periods_s(
        np.diag(np.array([story["seismic_weight_kip"] for story in building["stories"]], dtype=float) / 386.09),
        stiffness,
    )
    mass_ratio = float(rng.uniform(0.012, 0.0245))
    period_s = float(np.clip(periods[0] * rng.uniform(0.82, 1.04), 0.75, 1.65))
    damping_ratio = float(rng.uniform(0.11, 0.2))
    return design_from_values(
        building,
        catalog,
        sets,
        areas,
        dampers,
        collectors,
        mass_ratio,
        period_s,
        damping_ratio,
        helper,
        f"oracle-search-{index:04d}",
    )


def deterministic_seed_candidates(building: dict[str, Any], catalog: dict[str, Any], helper) -> list[dict[str, Any]]:
    periods = helper.modal_periods_s(
        np.diag(np.array([story["seismic_weight_kip"] for story in building["stories"]], dtype=float) / 386.09),
        np.array([story["bare_stiffness_kip_per_in"] for story in building["stories"]], dtype=float),
    )
    candidates = []
    base_sets = [
        [1, 2, 2, 2, 2, 0, 0, 1],
        [2, 2, 2, 1, 1, 1, 1, 0],
        [2, 2, 1, 2, 1, 1, 1, 0],
        [2, 2, 2, 2, 1, 1, 0, 0],
        [2, 1, 2, 2, 1, 1, 1, 0],
    ]
    for i, sets in enumerate(base_sets):
        if i == 0:
            areas = [7.503, 8.517, 9.972, 9.806, 10.38, 0.0, 0.0, 14.967]
            dampers = [3.939, 3.872, 3.372, 3.621, 5.193, 0.0, 0.0, 5.905]
            collectors = [sets[j] > 0 for j in range(8)]
            mass_ratio = 0.0202
            period_factor = 0.82
            damping_ratio = 0.111
        else:
            areas = [15.5, 15.0, 14.0, 13.0, 11.5, 10.5, 9.0, 0.0]
            dampers = [6.7, 6.5, 6.1, 5.6, 5.0, 4.6, 4.1, 0.0]
            collectors = [sets[j] > 0 and j <= 4 for j in range(8)]
            mass_ratio = 0.021
            period_factor = 0.92
            damping_ratio = 0.16
        candidates.append(
            design_from_values(
                building,
                catalog,
                sets,
                areas,
                dampers,
                collectors,
                mass_ratio,
                float(np.clip(periods[0] * period_factor, 0.75, 1.65)),
                damping_ratio,
                helper,
                f"oracle-seed-{i}",
            )
        )
    return candidates


def solve(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    helper = load_public_helper(data_dir)
    building = helper.load_json(data_dir / "building_model.json")
    catalog = helper.load_json(data_dir / "device_catalog.json")
    envelope = helper.load_json(data_dir / "public_analysis_envelope.json")
    cases = build_search_cases(data_dir, envelope, helper)
    budget = float(catalog["budget_kusd"])
    rng = np.random.default_rng(20260720)
    best: tuple[float, float, dict[str, Any]] | None = None
    candidates = deterministic_seed_candidates(building, catalog, helper)
    candidates.extend(make_candidate(rng, building, catalog, helper, index) for index in range(12))
    for design in candidates:
        cost = helper.compute_design_cost(design, building, catalog)
        if cost > budget * 1.035:
            continue
        try:
            metrics = helper.evaluate_design(design, building, catalog, cases)
        except Exception:
            continue
        score = response_score_for_search(metrics, cost, budget)
        penalty = max(0.0, cost - budget) / budget
        ranking = score - 0.35 * penalty
        if best is None or ranking > best[0]:
            best = (ranking, score, design)
    if best is None:
        raise RuntimeError("search did not find a feasible design")
    design = best[2]
    design["design_id"] = "oracle-public-envelope-search"
    design["declared_total_cost_kusd"] = round(helper.compute_design_cost(design, building, catalog), 3)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "retrofit_design.json"
    output_path.write_text(json.dumps(design, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return design


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--output-dir", default="/tmp/output")
    args = parser.parse_args()
    solve(Path(args.data_dir), Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
