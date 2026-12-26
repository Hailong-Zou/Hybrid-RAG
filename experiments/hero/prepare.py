"""Create isolated inputs for the PLK110 workflow and generation studies. No device I/O."""

import argparse
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
MODES = ("A", "C", "E", "resident", "online", "offline")
PAGED = {"C", "E", "online", "offline"}


def absolute(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or any(c in value for c in "\n\r\0"):
        raise ValueError("Use an absolute device path without parent references")
    return str(path)


def generation(ids):
    if (
        not isinstance(ids, list)
        or len(ids) != 2048
        or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
    ):
        raise ValueError("Expected exactly 2048 Qwen3 token IDs")
    common = dict(
        model="qwen3-4b",
        prompt=ids,
        n_predict=32,
        n_cmpl=1,
        temperature=0.1,
        top_k=40,
        top_p=0.95,
        min_p=0,
        repeat_last_n=64,
        repeat_penalty=1,
        presence_penalty=0,
        frequency_penalty=0,
        samplers=["penalties", "top_k", "temperature", "top_p"],
        seed=1234,
        stream=False,
        cache_prompt=False,
        generation_handoff=True,
        generation_decode_backend="cpu",
        backend_sampling=False,
        id_slot=0,
    )
    return {
        "request.json": dict(
            common, generation_prefill_only=True, generation_prefill_backend="npu"
        ),
        "decode-template.json": dict(common, generation_handoff_handle="HANDLE"),
    }


def prepare(mode, model_dir, *, doc=None, query=None, ids=None, profile=None, load=None, dump=None):
    if mode not in MODES:
        raise ValueError("Unknown mode")
    workflow = mode in ("A", "C", "E")
    paged = mode in PAGED
    if (mode in ("C", "E")) != bool(profile):
        raise ValueError("Only C/E require a workload-specific residency profile")
    if (mode in ("C", "E", "offline")) != bool(load) or (dump and mode != "online"):
        raise ValueError("Use load for C/E/offline and dump only for online preparation")
    template = "paged.ini.in" if paged else "resident.ini.in"
    ini = (ROOT / template).read_text(encoding="utf-8").replace("@MODEL_DIR@", absolute(model_dir))
    env = dict(
        LLAMA_ARG_REPACK="0",
        LLAMA_GEN_DECODE_TRACE="1",
        LLAMA_PIPELINE_DRAIN_SHUTDOWN="1",
        LLAMA_PIPELINE_EXEC_TRACE="1",
        LLAMA_PIPELINE_FOUR_JOB_NONBLOCKING="1",
        LLAMA_RAG_ASYNC_CPU_INIT="0",
        LLAMA_RAG_CPU_DECODE_THREADS="4",
        LLAMA_RAG_CPU_GRAPH_MAX_CONCURRENCY="4",
        LLAMA_RAG_CPU_GRAPH_SCHED_TRACE="1",
        LLAMA_RAG_OMP_TEAM_TRACE="1",
        LLAMA_ARG_CONFLAYER="0",
        LLAMA_ARG_CONFLAYER_NGRAM_SPEC="0",
        LLAMA_AGENTIC_BASELINE_MMAP="1",
    )
    if paged:
        env.update(LLAMA_AGENTIC_PAGING_ONLY="1", LLAMA_LAYER_PAGING_TRACE="1")
    if load:
        env["LLAMA_AGENTIC_GEN_PREPACK_LOAD_DIR"] = absolute(load)
    if dump:
        env["LLAMA_AGENTIC_GEN_PREPACK_DUMP_DIR"] = absolute(dump)
    if workflow:
        if not doc or not query or ids is not None:
            raise ValueError("RAG requires a document and query, without token IDs")
        body = json.loads((ROOT / "workflow.json").read_bytes())
        body.update(doc=doc, query=query, memory_mode="layer_paging" if paged else "unrestricted")
        requests = {"request.json": body}
        if paged:
            env.update(
                LLAMA_AGENTIC_RESIDENCY_PROFILE=absolute(profile),
                LLAMA_RAG_STAGE_MODEL_RESIDENCY="1",
                LLAMA_AGENTIC_RETRIEVAL_EXCLUSIVE="1",
            )
        if mode == "E":
            env.update(LLAMA_D1_CONF="0", LLAMA_D1_TREE="1", LLAMA_D1_RING="1")
    else:
        if doc is not None or query is not None:
            raise ValueError("Generation takes token IDs only")
        requests = generation(ids)
        ini = ini.split("[qwen3-embedding")[0].replace("ctx-size = 2048", "ctx-size = 2304", 1)
    return {"models.ini": ini, "env.json": env, **requests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--doc", type=Path)
    parser.add_argument("--query")
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--load")
    parser.add_argument("--dump")
    args = parser.parse_args()
    try:
        inputs = prepare(
            args.mode,
            args.model_dir,
            doc=args.doc.read_bytes().decode("utf-8") if args.doc else None,
            query=args.query,
            ids=json.loads(args.ids.read_bytes()) if args.ids else None,
            profile=args.profile,
            load=args.load,
            dump=args.dump,
        )
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, value in inputs.items():
            text = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False, indent=2) + "\n"
            )
            (args.output / name).write_bytes(text.encode("utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
