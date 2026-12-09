import json
import tempfile
import threading
import unittest
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import benchmark as b
import prepare


class Response:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_lines(self, chunk_size):
        assert chunk_size == 1
        return iter(self.events)


class MetricsTests(unittest.TestCase):
    def test_timing_formulas(self):
        metrics = b.request_metrics(10, 11, 13, 14, 5)
        self.assertEqual(metrics["ttft_ms"], 1000)
        self.assertEqual(metrics["tpot_ms"], 500)
        self.assertEqual(metrics["latency_ms"], 4000)
        self.assertEqual(metrics["output_tps"], 1.25)
        self.assertEqual(metrics["decode_tps"], 2)

    def test_invalid_measurement(self):
        for values in [(0, None, None, 1, 5), (0, 1, 2, 3, 1), (2, 1, 3, 4, 5)]:
            with self.assertRaises(ValueError):
                b.request_metrics(*values)

    def test_percentile_interpolation(self):
        self.assertEqual(b.percentile([1, 2, 3], 0.5), 2)
        self.assertAlmostEqual(b.percentile([1, 2, 3], 0.95), 2.9)
        self.assertEqual(b.percentile([7], 0.95), 7)

    def test_grid_changes_one_axis(self):
        cases = b.cases()
        self.assertEqual(len(cases), 5)
        baseline = cases[0]
        for case in cases[1:]:
            self.assertEqual(
                sum(case[k] != baseline[k] for k in ["prompt", "output", "parallel"]), 1
            )

    def test_payloads_use_same_raw_prompt_and_cpu(self):
        config = b.load_config()
        _, llama = b.payload("llama", "fixed", 128, config)
        _, ollama = b.payload("ollama", "fixed", 128, config)
        self.assertEqual(llama["prompt"], ollama["prompt"])
        self.assertEqual(llama["temperature"], ollama["options"]["temperature"])
        self.assertTrue(ollama["raw"])
        self.assertEqual(ollama["options"]["num_gpu"], 0)
        self.assertFalse(llama["cache_prompt"])

    def test_stream_llama_ignores_empty_chunks(self):
        events = [
            b'data: {"content":""}',
            b'data: {"content":"a"}',
            b'data: {"content":"b"}',
            b'data: {"stop":true,"tokens_predicted":2}',
            b"data: [DONE]",
        ]
        with (
            patch.object(b.requests, "post", return_value=Response(events)),
            patch.object(b.time, "perf_counter", side_effect=[0, 1, 2, 3]),
        ):
            result = b.measure("llama", "http://localhost", "fixed", 2, b.load_config())
        self.assertEqual(result["ttft_ms"], 1000)
        self.assertEqual(result["tpot_ms"], 1000)
        self.assertTrue(result["length_ok"])

    def test_stream_ollama_reports_early_stop(self):
        events = [
            b'{"response":"a"}',
            b'{"response":"b"}',
            b'{"done":true,"eval_count":2,"done_reason":"stop"}',
        ]
        with (
            patch.object(b.requests, "post", return_value=Response(events)),
            patch.object(b.time, "perf_counter", side_effect=[0, 1, 2, 3]),
        ):
            result = b.measure(
                "ollama", "http://localhost", "fixed", 128, b.load_config()
            )
        self.assertFalse(result["length_ok"])
        self.assertEqual(result["output_tokens"], 2)

    def test_truncated_stream_rejected(self):
        with patch.object(
            b.requests, "post", return_value=Response([b'{"response":"a"}'])
        ):
            with self.assertRaises(ValueError):
                b.measure("ollama", "http://localhost", "fixed", 128, b.load_config())

    def test_error_stream_rejected(self):
        with patch.object(
            b.requests, "post", return_value=Response([b'{"error":"out of memory"}'])
        ):
            with self.assertRaises(RuntimeError):
                b.measure("ollama", "http://localhost", "fixed", 128, b.load_config())

    def test_summary_separates_cache_and_averages_group_once(self):
        rows = []
        for repeat, throughput in [(1, 10), (2, 30), (3, 20)]:
            for _ in range(2):
                rows.append(
                    {
                        "engine": "llama",
                        "quant": "q4_k_m",
                        "case": "parallel_2",
                        "phase": "fresh",
                        "repeat": repeat,
                        "parallel": 2,
                        "input_tokens": 100,
                        "requested_output_tokens": 128,
                        "length_ok": True,
                        "group_tps": throughput,
                        **{
                            k: 128 if k == "output_tokens" else 2
                            for k in [
                                "ttft_ms",
                                "tpot_ms",
                                "latency_ms",
                                "output_tps",
                                "output_tokens",
                                "rss_before_mib",
                                "rss_peak_mib",
                            ]
                        },
                    }
                )
        rows.append({**rows[0], "phase": "cache_1"})
        summary = b.summarize(rows)
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["requests"], 6)
        self.assertEqual(summary[0]["repeats"], 3)
        self.assertEqual(summary[0]["group_tps_mean"], 20)
        self.assertEqual(summary[0]["group_tps_median"], 20)

    def test_prompt_preparation_counts_actual_tokens(self):
        def fake_tokenize(base, path, body):
            return {"tokens": list(range(len(body["content"])))}

        with patch.object(b, "post_json", side_effect=fake_tokenize):
            prompt = b.make_prompt("http://localhost", 500)
        self.assertEqual(prompt["tokens"], 500)
        self.assertEqual(len(prompt["text"]), 500)
        self.assertEqual(len(prompt["sha256"]), 64)

    def test_no_context_loss_when_parallel_changes(self):
        config = b.load_config()
        with patch.object(b, "executable", return_value=Path("llama-server.exe")):
            for parallel in [1, 2, 3]:
                command = b.server_command("llama", "q4_k_m", parallel, config)
                self.assertEqual(int(command[command.index("-c") + 1]), 4096)
                self.assertEqual(command[command.index("-ngl") + 1], "0")
                self.assertIn("-kvu", command)

    def test_actual_slot_layout_checked(self):
        b.check_llama_layout("n_seq_max = 1\nn_ctx_seq = 4096", 1, 4096)
        for log in [
            "n_seq_max = 4\nn_ctx_seq = 4096",
            "n_seq_max = 1\nn_ctx_seq = 1024",
            "missing",
        ]:
            with self.assertRaises(ValueError):
                b.check_llama_layout(log, 1, 4096)

    def test_complete_matrix_validation(self):
        metadata = {
            "status": "running",
            "smoke_only": False,
            "stacks": [("llama", "q4_k_m")],
            "config": b.load_config(),
        }
        rows = []
        for case in b.cases():
            for repeat in range(1, 4):
                rows.extend(
                    {
                        "engine": "llama",
                        "quant": "q4_k_m",
                        "case": case["case"],
                        "phase": "fresh",
                        "repeat": repeat,
                        "length_ok": True,
                    }
                    for _ in range(case["parallel"])
                )
        for position in range(1, 4):
            for repeat in range(1, 4):
                rows.append(
                    {
                        "engine": "llama",
                        "quant": "q4_k_m",
                        "case": "long_input",
                        "phase": f"cache_{position}",
                        "repeat": repeat,
                        "length_ok": True,
                    }
                )
        self.assertEqual(len(rows), 33)
        b.validate_results(rows, metadata)
        for bad_rows in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                b.validate_results(bad_rows, metadata)

    def test_failed_run_cannot_generate_table(self):
        with self.assertRaises(ValueError):
            b.validate_results([], {"status": "failed"})

    def test_write_summary_to_files(self):
        metadata = {
            "status": "running",
            "smoke_only": True,
            "stacks": [("llama", "q4_k_m")],
            "config": b.load_config(),
        }
        rows = [
            {
                "engine": "llama",
                "quant": "q4_k_m",
                "case": "baseline",
                "phase": "fresh",
                "repeat": repeat,
                "parallel": 1,
                "input_tokens": 100,
                "requested_output_tokens": 128,
                "length_ok": True,
                "group_tps": 10,
                **{
                    k: 128 if k == "output_tokens" else 2
                    for k in [
                        "ttft_ms",
                        "tpot_ms",
                        "latency_ms",
                        "output_tps",
                        "output_tokens",
                        "rss_before_mib",
                        "rss_peak_mib",
                    ]
                },
            }
            for repeat in range(1, 4)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "run.json").write_text(json.dumps(metadata))
            (folder / "requests.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows)
            )
            b.write_summary(folder)
            table = (folder / "table.md").read_text(encoding="utf-8")
            self.assertIn("baseline", table)
            self.assertIn("Пробный запуск", table)
            self.assertIn("latency_ms_p95", (folder / "summary.csv").read_text())

    def test_private_runtime_environment(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(b, "RUNTIME", Path(temporary)),
        ):
            env = b.runtime_env(3)
            self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "3")
            for name in [
                "USERPROFILE",
                "TEMP",
                "TMP",
                "OLLAMA_MODELS",
                "APPDATA",
                "LOCALAPPDATA",
            ]:
                self.assertTrue(Path(env[name]).is_relative_to(Path(temporary)))


@contextmanager
def fake_http_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/completion":
                events = [
                    {"content": "a"},
                    {"content": "b"},
                    {"stop": True, "tokens_predicted": 2},
                ]
                prefix = "data: "
            else:
                events = [
                    {"response": "a"},
                    {"response": "b"},
                    {"done": True, "eval_count": 2},
                ]
                prefix = ""
            assert body["stream"]
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/event-stream" if prefix else "application/x-ndjson",
            )
            self.send_header("Connection", "close")
            self.end_headers()
            for event in events:
                self.wfile.write((prefix + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class HTTPTests(unittest.TestCase):
    def test_both_real_http_stream_parsers(self):
        with fake_http_server() as base:
            for engine in ["llama", "ollama"]:
                record = b.measure(engine, base, "fixed", 2, b.load_config())
                self.assertTrue(record["length_ok"])
                self.assertGreater(record["latency_ms"], 0)
                self.assertLessEqual(record["ttft_ms"], record["latency_ms"])

    def test_concurrent_requests_and_group_throughput(self):
        import psutil
        import os

        case = {"parallel": 3, "output": 2}
        prompt = {"text": "fixed", "tokens": 100, "sha256": "a" * 64}
        with fake_http_server() as base:
            rows = b.measure_group(
                "ollama",
                base,
                psutil.Process(os.getpid()),
                case,
                prompt,
                b.load_config(),
            )
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["length_ok"] for r in rows))
        self.assertAlmostEqual(rows[0]["group_tps"], 6 / rows[0]["group_seconds"])
        self.assertGreater(rows[0]["rss_peak_mib"], 0)


class PreparationTests(unittest.TestCase):
    def test_zip_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("../escaped.txt", "bad")
            with self.assertRaises(ValueError):
                prepare.extract_archive(archive, root / "target")
            self.assertFalse((root / "escaped.txt").exists())

    def test_huggingface_revision_and_digest_pinned(self):
        def api(url):
            if "huggingface.co" in url:
                return {
                    "sha": "revision123",
                    "siblings": [
                        {
                            "rfilename": f"qwen2.5-0.5b-instruct-{quant}.gguf",
                            "lfs": {"sha256": "a" * 64},
                        }
                        for quant in ["q4_k_m", "q8_0"]
                    ],
                }
            name = (
                "llama-b7332-bin-win-cpu-x64.zip"
                if "llama.cpp" in url
                else "ollama-windows-amd64.zip"
            )
            return {
                "assets": [
                    {
                        "name": name,
                        "browser_download_url": "https://example.test/" + name,
                        "digest": "sha256:" + "b" * 64,
                    }
                ]
            }

        with patch.object(prepare, "read_json", side_effect=api):
            assets = prepare.resolve_assets(b.load_config(), bonus=True)
        self.assertEqual(len(assets), 4)
        for asset in assets:
            self.assertEqual(len(asset["sha256"]), 64)
        self.assertIn("/resolve/revision123/", assets[-1]["url"])


if __name__ == "__main__":
    unittest.main()
