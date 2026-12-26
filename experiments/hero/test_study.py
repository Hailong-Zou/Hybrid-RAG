"""Offline checks for the request and measurement code."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from metrics import measure
from prepare import prepare


class StudyTests(unittest.TestCase):
    def test_routes(self):
        opts = dict(doc="sample", query="question")
        a = prepare("A", "/models", **opts)
        opts.update(profile="/run/bounds.json", load="/run/prepacked")
        c = prepare("C", "/models", **opts)
        e = prepare("E", "/models", **opts)
        self.assertEqual(a["request.json"]["memory_mode"], "unrestricted")
        self.assertNotIn("LLAMA_AGENTIC_GEN_PREPACK_LOAD_DIR", a["env.json"])
        self.assertIn("layer-chunks = 9", c["models.ini"])
        self.assertEqual(c["request.json"], e["request.json"])
        self.assertNotIn("LLAMA_D1_TREE", c["env.json"])
        self.assertEqual(e["env.json"]["LLAMA_D1_RING"], "1")
        with self.assertRaises(ValueError):
            prepare("A", "/models", **opts)
        with self.assertRaises(ValueError):
            prepare("online", "/models", ids=[0] * 2047)

    def test_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec = prepare("online", "/models", ids=[7] * 2048)
            dec = spec["decode-template.json"]
            dec["generation_handoff_handle"] = 41
            (d / "prefill.json").write_text('{"generation_handoff_handle":41}')
            (d / "decode.json").write_text(json.dumps(dec))
            for i, n in enumerate(
                ["d0-request-start", "prefill-end", "decode-start", "d0-request-end"]
            ):
                (d / (n + ".ns")).write_text(str([1000, 3000, 4000, 8000][i]))
            (d / "server.log").write_text(
                "0.0.0.001 srv MODEL_LOAD_BEGIN model=qwen3-4b\n"
                "0.0.0.003 srv MODEL_LOAD_END model=qwen3-4b\n"
                "[7] HANDOFF_NATIVE_RESTORE_DONE: test next_position=2048\n"
                "[7] PIPE_EXEC event=CPU_OUTPUT_TOKEN mono_us=6 slot=0 batch=42 candidate=-1\n"
            )
            self.assertEqual(measure(d, "online")["loaded_ttft_s"], 0.000003)
            with self.assertRaises(ValueError):
                measure(d, "offline")

    def test_eos_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            response = dict(
                workflow="planner_agentic",
                memory_mode="layer_paging",
                re_retrieval_count=3,
                workflow_start_monotonic_ns=500,
                residency_events=[
                    dict(event="LOAD_BEGIN", model="qwen3-embedding-0.6b", monotonic_ns=1000)
                ],
                nodes=[
                    dict(
                        stage="generation_decode",
                        state="completed",
                        start_monotonic_ns=2000,
                        end_monotonic_ns=9000,
                    )
                ],
                generation_prompt=dict(input_tokens=2, token_ids=[1, 2]),
                generation=dict(
                    generated_tokens=3,
                    stop_reason="eos",
                    prefill_backend_requested="npu",
                    decode_backend_requested="cpu",
                ),
            )
            (d / "response.json").write_text(json.dumps(response))
            log = "".join(f"REPACK_PREPACK_LOAD: chunk={i}\n" for i in range(9))
            log += "[9] HANDOFF_NATIVE_RESTORE_DONE: test next_position=2\n"
            for i, token in enumerate([42, 43, 151645]):
                log += f"[9] PIPE_EXEC event=CPU_OUTPUT_TOKEN mono_us={4 + i} slot=0 batch={token} candidate=-1\n"
            (d / "server.log").write_text(log)
            self.assertEqual(measure(d, "C")["cold_e2e_s"], 0.000004)
            self.assertEqual(measure(d, "C")["visible_tokens"], 2)
            with self.assertRaises(ValueError):
                measure(d, "E")

    def test_client(self):
        import shutil

        if not all(shutil.which(t) for t in ("sh", "cc")):
            self.skipTest("POSIX shell and C compiler required")
        with tempfile.TemporaryDirectory() as tmp:
            import os

            d = Path(tmp)
            src = Path(__file__).resolve().parent
            shutil.copy(src / "client.sh", d)
            subprocess.run(["cc", str(src / "monotonic.c"), "-o", str(d / "monotonic")], check=True)
            # Substitute a local response fixture for curl. No HTTP is sent.
            fake = d / "curl"
            fake.write_text("""#!/bin/sh
while [ "$1" != "-o" ]; do shift; done
printf '{"generation_handoff_handle":42}' > "$2"
printf 200
""")
            fake.chmod(0o700)
            env = dict(os.environ, PATH=str(d) + os.pathsep + os.environ["PATH"])
            for mode, kw in [("A", dict(doc="d", query="q")), ("resident", dict(ids=[0] * 2048))]:
                inp = d / mode
                inp.mkdir()
                for k, v in prepare(mode, "/models", **kw).items():
                    (inp / k).write_text(v if isinstance(v, str) else json.dumps(v))
                out = d / ("out-" + mode)
                subprocess.run(
                    ["sh", str(d / "client.sh"), str(inp), str(out), "8000"],
                    env=env,
                    check=True,
                    timeout=10,
                )
                self.assertTrue((out / "response.json").exists())
                if mode == "resident":
                    self.assertEqual(
                        json.loads((out / "decode.json").read_bytes())["generation_handoff_handle"],
                        42,
                    )


if __name__ == "__main__":
    unittest.main()
