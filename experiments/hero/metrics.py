"""Read one PLK110 trial directory. No archives are extracted and no server is started."""

import argparse
import csv
import json
import re
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def single(values, name):
    values = list(values)
    require(len(values) == 1, f"Expected one {name}, found {len(values)}")
    return values[0]


def log_tick(log, tag):
    pattern = r"^(\d+)\.(\d+)\.(\d+)\.(\d+) .*?" + tag
    h, m, ms, us = map(int, single(re.findall(pattern, log, re.M), tag))
    return ((h * 60 + m) * 1_000_000 + ms * 1000 + us) * 1000


def outputs(log, length):
    pattern = r"^\[(\d+)\] HANDOFF_NATIVE_RESTORE_DONE: .*?next_position=" + str(length) + r"\b"
    pid = single(re.findall(pattern, log, re.M), "handoff")
    token = (
        r"^\["
        + pid
        + r"\] PIPE_EXEC event=CPU_OUTPUT_TOKEN mono_us=(\d+) .*? batch=(\d+) candidate=-1"
    )
    frames = [(int(t) * 1000, int(i)) for t, i in re.findall(token, log, re.M)]
    require(frames and all(a[0] <= b[0] for a, b in zip(frames, frames[1:])), "Invalid token clock")
    return frames


def workflow(response, log, mode):
    require(response["workflow"] == "planner_agentic", "Unexpected workflow")
    nodes = response["nodes"]
    require(nodes and all(n["state"] == "completed" for n in nodes), "Incomplete execution")
    require(
        response["memory_mode"] == ("unrestricted" if mode == "A" else "layer_paging"),
        "Mode mismatch",
    )
    g = response["generation"]
    require(
        g["prefill_backend_requested"] == "npu" and g["decode_backend_requested"] == "cpu",
        "Routing mismatch",
    )
    require(g["stop_reason"] == "eos", "This study requires a trailing EOS")
    prompt = response["generation_prompt"]
    length = len(prompt["token_ids"])
    require(length == prompt["input_tokens"], "Prompt length mismatch")
    decode = single((n for n in nodes if n["stage"] == "generation_decode"), "decode stage")
    frames = [
        (t, i)
        for t, i in outputs(log, length)
        if decode["start_monotonic_ns"] <= t <= decode["end_monotonic_ns"]
    ]
    require(len(frames) == g["generated_tokens"] >= 2, "Output length mismatch")
    require(frames[-1][1] == 151645 and all(i != 151645 for t, i in frames[:-1]), "Invalid EOS")
    last = frames[-2][0]
    request = response["workflow_start_monotonic_ns"]
    if mode == "A":
        load = log_tick(log, "MODEL_LOAD_BEGIN model=qwen3-embedding")
        delta = load - log_tick(log, "RAG_STAGE_BEGIN .*task=0 stage=document_embedding")
        require(0 <= delta < 10_000_000, "Cannot align first load with document encoding")
        start = nodes[0]["start_monotonic_ns"] + delta
    else:
        event = next((e for e in response["residency_events"] if e["event"] == "LOAD_BEGIN"), None)
        require(event and event["model"] == "qwen3-embedding-0.6b", "Missing embedding load")
        start = event["monotonic_ns"]
    require(request <= start < frames[0][0] <= last < frames[-1][0], "Invalid workflow clock")
    return dict(
        prompt_tokens=length,
        visible_tokens=len(frames) - 1,
        retries=response["re_retrieval_count"],
        approximate_load_start=(mode == "A"),
        cold_e2e_s=(last - start) / 1e9,
        request_e2e_s=(last - request) / 1e9,
    )


def generation(folder, log):
    def stamp(name):
        return int((folder / (name + ".ns")).read_bytes())

    pre = json.loads((folder / "prefill.json").read_bytes())
    dec = json.loads((folder / "decode.json").read_bytes())
    require(
        pre["generation_handoff_handle"] == dec["generation_handoff_handle"] > 0, "Handle mismatch"
    )
    require(
        len(dec["prompt"]) == 2048 and dec["generation_decode_backend"] == "cpu",
        "Unexpected decode",
    )
    frames = outputs(log, 2048)
    require(1 <= len(frames) <= 32 and frames[0][1] != 151645, "Invalid generation output")
    first = frames[0][0]
    start = stamp("d0-request-start")
    require(
        start < stamp("prefill-end") <= stamp("decode-start") <= first <= stamp("d0-request-end"),
        "Inconsistent request boundaries",
    )
    load = log_tick(log, r"MODEL_LOAD_END model=qwen3-4b\b") - log_tick(
        log, r"MODEL_LOAD_BEGIN model=qwen3-4b\b"
    )
    require(0 < load < first - start, "Invalid model load duration")
    waits = re.findall(r"COLD_PREFILL_PACE tokens=(\d+) wait_us=(\d+)", log)
    if waits:
        require(sum(int(n) for n, _ in waits) == 2048, "Incomplete pacing trace")
    return dict(
        prompt_tokens=2048,
        load_s=load / 1e9,
        cold_ttft_s=(first - start) / 1e9,
        loaded_ttft_s=(first - start - load) / 1e9,
        paced_batches=len(waits),
        paced_wait_s=sum(int(us) for _, us in waits) / 1e6,
    )


def measure(folder, mode):
    log = (folder / "server.log").read_text(encoding="utf-8", errors="replace")
    chunks = set(map(int, re.findall(r"REPACK_PREPACK_(?:SYNC_)?LOAD: chunk=(\d+)", log)))
    expected = set(range(9)) if mode in ("offline", "C", "E") else set()
    require(
        chunks == expected and not re.search(r"REPACK_PREPACK_(?:SYNC_)?LOAD_MISS", log),
        "Prepack coverage mismatch or fallback",
    )
    require(
        ("NGRAM_SPEC_ROUND: mode=tree framework=native" in log) == (mode == "E"), "Tree mismatch"
    )
    require(
        bool(re.search(r"RING_FINAL .*read_failures=0\b", log)) == (mode == "E"), "Ring mismatch"
    )
    require(not re.search(r"RING_FINAL .*read_failures=[1-9]", log), "Ring read failed")
    if mode in ("A", "C", "E"):
        result = workflow(json.loads((folder / "response.json").read_bytes()), log, mode)
    else:
        require(mode in ("resident", "online", "offline"), "Unknown generation mode")
        result = generation(folder, log)
    if (folder / "memory-fast.csv").exists() or (folder / "memory-runtime.tsv").exists():
        with (folder / "memory-runtime.tsv").open(encoding="utf-8") as f:
            baseline = int(next(csv.DictReader(f, delimiter="\t"))["mem_baseline_B"])
        with (folder / "memory-fast.csv").open(encoding="utf-8") as f:
            minimum = min(int(r["MemAvailable_bytes"]) for r in csv.DictReader(f))
        result["drop_B"] = baseline - minimum
        if mode in ("C", "E"):
            result["under_budget"] = result["drop_B"] < 2_500_000_000
    return dict(mode=mode, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["A", "C", "E", "resident", "online", "offline"])
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    try:
        print(json.dumps(measure(options.folder, options.mode), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as exc:
        parser.error(str(exc))
