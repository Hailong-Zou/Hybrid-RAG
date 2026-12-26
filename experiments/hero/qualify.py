"""Recompute C/E model bounds from a completed, externally admitted diagnostic run."""

import argparse
import configparser
import csv
import hashlib
import json
import math
from pathlib import Path

from metrics import measure, require


def qualify(folder, mode):
    result = measure(folder, mode)
    require(result["drop_B"] < 2_490_000_000, "Insufficient calibration headroom")
    raw = (folder / "request.json").read_bytes()
    request = json.loads(raw)
    require(request.pop("memory_diagnostic", False) is True, "Expected diagnostic request")
    require(
        request["memory_mode"] == "layer_paging" and request["max_retrieval_retries"] == 3,
        "Requires a three-retry paging workload",
    )
    response = json.loads((folder / "response.json").read_bytes())
    require(
        response["memory_diagnostic"] and len(response["retry_history"]) == result["retries"] == 3,
        "Incomplete diagnostic workload",
    )
    timeline = response["reranking_timeline"]
    require(
        len(timeline["branch_start_ns"]) >= 2
        and max(timeline["branch_start_ns"]) < min(timeline["branch_end_ns"])
        and timeline["software_overlap_ns"] > 0,
        "Concurrent reranker not exercised",
    )
    with (folder / "memory-fast.csv").open(encoding="utf-8") as f:
        points = [
            (int(r["monotonic_ns"]), int(r["read_end_ns"]), int(r["MemAvailable_bytes"]))
            for r in csv.DictReader(f)
        ]
    require(
        len(points) >= 5
        and all(a <= b and y > 0 for a, b, y in points)
        and all(0 <= r[0] - l[1] < 100_000_000 for l, r in zip(points, points[1:])),
        "Missing or out-of-order memory samples",
    )
    events = response["residency_events"]
    config = configparser.ConfigParser(interpolation=None)
    config.read(folder / "models.ini", encoding="utf-8")
    data = json.loads(Path(__file__).with_name("floors.json").read_bytes())[mode]
    require(
        set(data)
        == {request[k + "_model"] for k in ("generation", "planner", "embedding", "rerank")},
        "Model set does not match PLK110 reference",
    )
    digest = hashlib.sha256(
        (json.dumps(request, ensure_ascii=False, indent=2) + "\n").encode()
    ).hexdigest()
    evidence = hashlib.sha256()
    for filename in (
        "request.json",
        "models.ini",
        "response.json",
        "server.log",
        "memory-fast.csv",
        "memory-runtime.tsv",
    ):
        evidence.update(hashlib.sha256((folder / filename).read_bytes()).digest())
    cycle = ["LOAD_BEGIN", "LOAD_END", "UNLOAD_BEGIN", "UNLOAD_END"]
    for model, p in data.items():
        require(config[model].getint("layer-chunks") == p["layer_chunks"], "Wrong layer count")
        spans = [e for e in events if e.get("model") == model and e["event"] in cycle]
        require(
            spans and [e["event"] for e in spans] == cycle * (len(spans) // 4),
            "Incomplete lifecycle",
        )
        increments = []
        for j in range(0, len(spans), 4):
            a, b, c, d = [e["monotonic_ns"] for e in spans[j : j + 4]]
            require(a < b < c < d, "Invalid lifecycle ordering")
            windows = [(a, d)]
            # The planner loads inside the first embedding lifetime. Charge it once.
            if model == request["embedding_model"] and j == 0:
                planner = [e for e in events if e.get("model") == request["planner_model"]]
                start = next(e["monotonic_ns"] for e in planner if e["event"] == "LOAD_BEGIN")
                end = next(e["monotonic_ns"] for e in planner if e["event"] == "UNLOAD_END")
                require(a < start < end < d, "Expected nested planner lifetime")
                windows = [(a, start), (end, d)]
            before = next(y for _, r, y in reversed(points) if r <= a)
            samples = [y for l, r, y in points if any(x <= r and l <= z for x, z in windows)]
            require(len(samples) >= 5, "Insufficient samples in load window")
            increments.append(max(0, before - min(samples)))
        peak = max(increments)
        uncertainty = max(p["extra_uncertainty_B"], math.ceil(peak * 0.15))
        bound = max(p["load_peak_drop_B"], peak + uncertainty)
        require(bound + 200_000_000 < 2_500_000_000, "Profile exceeds budget")
        p.update(
            calibrated=True,
            calibration_scope="complete_workload",
            all_retries_covered=True,
            simultaneous_requests_measured=2 if model == request["rerank_model"] else 1,
            model_path=config[model]["model"],
            workload_sha256=digest,
            measured_peak_or_increment_B=peak,
            extra_uncertainty_B=uncertainty,
            retained_drop_B=bound,
            load_peak_drop_B=bound,
            source=evidence.hexdigest(),
        )
    return dict(
        metric="request_relative_MemAvailable_drop_B",
        budget_B=2_500_000_000,
        safety_margin_B=200_000_000,
        workload_sha256=digest,
        request=request,
        models=data,
        diagnostic=False,
        request_swap_free_baseline_B=0,
        swap_free_drop_tolerance_bytes=268_435_456,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["C", "E"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        profile = qualify(args.folder, args.mode)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except (OSError, KeyError, ValueError, StopIteration, configparser.Error) as exc:
        parser.error(f"Calibration rejected: {exc}")
