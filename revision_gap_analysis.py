"""Post-hoc paired decoder analysis of immutable, complete reader outputs.

CPU only. These are reference proxies, not new semantic labels or causal
mediation estimates. All denominators remain fixed and uncertainty is descriptive.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

ARMS = ("p00", "p10", "p01", "p11")
MODES = ("free", "json")
METRICS = ("token_f1_proxy", "strict_token_f1_proxy", "reference_em", "schema_valid")
CONTRASTS = {
    "combined_speaker_by_decoder": {"p11": 1, "p00": -1},
    "ranking_by_presentation_by_decoder": {"p11": 1, "p10": -1, "p01": -1, "p00": 1},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate(items, expected_cases):
    if not items:
        raise ValueError("Empty matched population")
    index = {}
    for row in items:
        if row["dataset"] != "voxmem" or row["arm"] not in ARMS or row["mode"] not in MODES:
            raise ValueError("Only the frozen four ordinary VoxMem cells are accepted")
        key = (row["id"], row["arm"], row["mode"])
        if key in index:
            raise ValueError("Duplicate result cell")
        for metric in METRICS + ("frozen_proxy_valid",):
            value = row[metric]
            if not isinstance(value, (bool, int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Nonfinite or out-of-range endpoint")
        if row["stratum"] not in ("answerable", "refusal"):
            raise ValueError("Unknown stratum")
        if row["evidence_type"] not in ("speaker_information", "speech_semantics"):
            raise ValueError("Unknown evidence stratum")
        if not row["group_id"]:
            raise ValueError("Missing family group")
        if abs(row["strict_token_f1_proxy"] - row["token_f1_proxy"] * row["schema_valid"]) > 1e-12:
            raise ValueError("Strict-credit decomposition disagrees with frozen metric")
        if not row["frozen_proxy_valid"] and row["token_f1_proxy"] != 0:
            raise ValueError("Invalid parsed response cannot carry frozen credit")
        index[key] = row
    identifiers = sorted({row["id"] for row in items})
    if len(identifiers) != expected_cases or len(index) != expected_cases * 8:
        raise ValueError("Incomplete four-cell/two-mode population")
    for identifier in identifiers:
        cells = [index.get((identifier, arm, mode)) for arm in ARMS for mode in MODES]
        if any(row is None for row in cells):
            raise ValueError("Missing paired cell")
        if any(tuple(row[k] for k in ("group_id", "stratum", "evidence_type", "model")) !=
               tuple(cells[0][k] for k in ("group_id", "stratum", "evidence_type", "model")) for row in cells):
            raise ValueError("Pairing metadata differs across conditions")
    if len({row["model"] for row in items}) != 1:
        raise ValueError("Mixed reader models")
    return index, identifiers


def paired_interval(values, iterations=2000):
    if not values:
        raise ValueError("Empty group contrast")
    if len(values) == 1:
        return None
    rng = random.Random(42)
    draws = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(iterations))
    return [draws[49], draws[1949]]


def analyze(items, expected_cases=379):
    index, identifiers = validate(items, expected_cases)
    model = items[0]["model"]
    subsets = ("all", "speaker_information", "speech_semantics")
    contrasts, decomposition, churn = [], [], []
    for stratum in ("answerable", "refusal"):
        for subset in subsets:
            ids = [i for i in identifiers if index[i, "p00", "free"]["stratum"] == stratum and
                   (subset == "all" or index[i, "p00", "free"]["evidence_type"] == subset)]
            if not ids:
                continue
            for name, weights in CONTRASTS.items():
                for metric in METRICS:
                    groups = defaultdict(list)
                    for identifier in ids:
                        value = sum(weight * (float(index[identifier, arm, "json"][metric]) -
                                              float(index[identifier, arm, "free"][metric])) for arm, weight in weights.items())
                        groups[index[identifier, "p00", "free"]["group_id"]].append(value)
                    means = [sum(v) / len(v) for _, v in sorted(groups.items())]
                    contrasts.append({"model": model, "contrast": name,
                                      "direction": "JSON contrast minus free contrast",
                                      "within_mode_weights": weights, "stratum": stratum,
                                      "subset": subset, "metric": metric, "n": len(ids), "groups": len(means),
                                      "group_equal_mean_delta": sum(means) / len(means),
                                      "descriptive_group_bootstrap_95": paired_interval(means),
                                      "confirmatory": False, "multiplicity_adjusted": False})
            for arm in ARMS:
                for mode in MODES:
                    rows = [index[i, arm, mode] for i in ids]
                    strict = sum(r["strict_token_f1_proxy"] for r in rows)
                    nonstrict = sum(r["token_f1_proxy"] for r in rows if not r["schema_valid"])
                    total = sum(r["token_f1_proxy"] for r in rows)
                    if abs(strict + nonstrict - total) > 1e-9:
                        raise ValueError("Credit mass was lost")
                    decomposition.append({"model": model, "arm": arm, "mode": mode,
                        "stratum": stratum, "subset": subset, "n": len(rows),
                        "strict_shape_n": sum(r["schema_valid"] for r in rows),
                        "accepted_nonstrict_n": sum(r["frozen_proxy_valid"] and not r["schema_valid"] for r in rows),
                        "frozen_parse_failure_n": sum(not r["frozen_proxy_valid"] for r in rows),
                        "frozen_credit_sum": total, "strict_credit_sum": strict,
                        "accepted_nonstrict_credit_sum": nonstrict,
                        "frozen_credit_mean": total / len(rows),
                        "strict_credit_mean": strict / len(rows),
                        "not_semantic_accuracy": True})
            for mode in MODES:
                deltas = [index[i, "p11", mode]["token_f1_proxy"] - index[i, "p00", mode]["token_f1_proxy"] for i in ids]
                churn.append({"model": model, "mode": mode, "stratum": stratum, "subset": subset,
                              "n": len(ids), "proxy_improved": sum(x > 0 for x in deltas),
                              "proxy_worsened": sum(x < 0 for x in deltas), "proxy_unchanged": sum(x == 0 for x in deltas),
                              "gain_mass": sum(max(x, 0) for x in deltas),
                              "loss_mass": sum(max(-x, 0) for x in deltas),
                              "item_equal_net_change": sum(deltas) / len(deltas),
                              "not_semantic_answer_churn": True})
    return {"complete": True, "posthoc": True, "new_inference": False, "gpu_used": False,
            "model": model, "source_case_count": expected_cases, "source_cells": len(items),
            "semantic_generalization_gap_closed": False,
            "uncertainty_scope": "Descriptive family bootstrap; shared histories/voices and exposed questions preclude independent-population inference.",
            "contrasts": contrasts, "credit_decomposition": decomposition, "proxy_churn": churn}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-item", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        raise ValueError("Use a new analysis destination")
    source = read_rows(args.per_item)
    report = analyze([row for row in source if row["arm"] in ARMS])
    report["provenance"] = {"source": str(args.per_item), "source_sha256": sha(args.per_item),
                            "analysis_sha256": sha(__file__)}
    args.destination.mkdir(parents=True)
    (args.destination / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"complete": True, "model": report["model"], "contrasts": len(report["contrasts"]),
                      "decomposition_rows": len(report["credit_decomposition"]), "new_inference": False}))


if __name__ == "__main__":
    main()
