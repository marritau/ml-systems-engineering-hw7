"""Local streaming inference benchmark. Importing or --plan never starts engines."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

from prepare import ROOT, RUNTIME, sha256


def load_config():
    config = json.loads((ROOT / "config.json").read_text())
    if config["repeats"] < 3 or config["temperature"] != 0:
        raise ValueError("At least 3 repeats and temperature=0 are required")
    if config["context_per_slot"] < config["long_tokens"] + 512:
        raise ValueError("Context must fit prompt and output without truncation")
    return config


def cases():
    return [
        {"case": "baseline", "prompt": "short", "output": 128, "parallel": 1},
        {"case": "long_input", "prompt": "long", "output": 128, "parallel": 1},
        {"case": "long_output", "prompt": "short", "output": 512, "parallel": 1},
        {"case": "parallel_2", "prompt": "short", "output": 128, "parallel": 2},
        {"case": "parallel_3", "prompt": "short", "output": 128, "parallel": 3},
    ]


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def request_metrics(start, first, last, end, tokens):
    if tokens < 2 or first is None or not start <= first <= last <= end:
        raise ValueError("Incomplete or invalid streaming measurement")
    return {
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (last - first) * 1000 / (tokens - 1),
        "latency_ms": (end - start) * 1000,
        "output_tps": tokens / (end - start),
        "decode_tps": (tokens - 1) / (last - first) if last > first else None,
    }


def post_json(base, path, body):
    response = requests.post(base + path, json=body, timeout=900)
    response.raise_for_status()
    return response.json()


def payload(engine, prompt, output, config, cache=False, slot=0):
    if engine == "llama":
        return "/completion", {
            "prompt": prompt,
            "n_predict": output,
            "temperature": 0,
            "seed": config["seed"],
            "stream": True,
            "cache_prompt": cache,
            "id_slot": slot,
            "repeat_penalty": 1.0,
        }
    return "/api/generate", {
        "model": "hw7",
        "prompt": prompt,
        "raw": True,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "num_predict": output,
            "temperature": 0,
            "seed": config["seed"],
            "num_ctx": config["context_per_slot"],
            "num_gpu": 0,
            "num_thread": config["threads"],
            "num_batch": config["batch_size"],
            "repeat_penalty": 1.0,
        },
    }


def measure(engine, base, prompt, output, config, cache=False, slot=0, barrier=None):
    path, body = payload(engine, prompt, output, config, cache, slot)
    if barrier:
        barrier.wait(timeout=30)
    start = time.perf_counter()
    first = last = None
    final = None
    pieces = []
    with requests.post(
        base + path, json=body, stream=True, timeout=config["timeout_seconds"]
    ) as response:
        response.raise_for_status()
        # chunk_size=1 avoids requests' default 512-byte buffering of NDJSON.
        for line in response.iter_lines(chunk_size=1):
            if not line or line.startswith(b":"):
                continue
            data = line.removeprefix(b"data: ")
            if data == b"[DONE]":
                continue
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            content = (
                event.get("content", "")
                if engine == "llama"
                else event.get("response", "")
            )
            if content:
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                pieces.append(content)
            if event.get("stop") or event.get("done"):
                final = event
    end = time.perf_counter()
    if final is None:
        raise ValueError("Stream ended without final counters")
    tokens = final["tokens_predicted"] if engine == "llama" else final["eval_count"]
    record = request_metrics(start, first, last, end, tokens)
    record.update(
        {
            "output_tokens": tokens,
            "requested_output_tokens": output,
            "length_ok": tokens == output,
            "native": final,
            "response_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
        }
    )
    return record


class RSSSampler:
    """Sum Windows working sets for the server and its runner descendants."""

    def __init__(self, process, interval):
        self.process, self.interval = process, interval
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def read(self):
        total = 0
        try:
            processes = [self.process, *self.process.children(recursive=True)]
        except psutil.NoSuchProcess:
            return 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def sample(self):
        while not self.stop_event.is_set():
            self.peak = max(self.peak, self.read())
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.read())
        self.stop_event.set()
        self.thread.join()


def executable(engine):
    name = "llama-server.exe" if engine == "llama" else "ollama.exe"
    found = list((RUNTIME / engine).rglob(name))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {name}; run prepare.py first")
    return found[0]


def model_file(quant):
    return RUNTIME / "models" / f"qwen2.5-0.5b-instruct-{quant}.gguf"


def server_command(engine, quant, parallel, config):
    binary = str(executable(engine))
    if engine == "ollama":
        return [binary, "serve"]
    return [
        binary,
        "-m",
        str(model_file(quant)),
        "--host",
        "127.0.0.1",
        "--port",
        "18087",
        "-ngl",
        "0",
        "-t",
        str(config["threads"]),
        "-tb",
        str(config["threads"]),
        "-np",
        str(parallel),
        "-c",
        str(config["context_per_slot"]),
        "-b",
        str(config["batch_size"]),
        "-ub",
        str(config["batch_size"]),
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-fa",
        "off",
        "--no-context-shift",
        "-kvu",
    ]


def runtime_env(parallel, context=4096):
    env = os.environ.copy()
    private = RUNTIME / "state"
    for name in ["home", "temp", "cache", "models"]:
        (private / name).mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "OLLAMA_HOST": "127.0.0.1:18088",
            "OLLAMA_MODELS": str(private / "models"),
            "OLLAMA_NUM_PARALLEL": str(parallel),
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_FLASH_ATTENTION": "0",
            "OLLAMA_KV_CACHE_TYPE": "f16",
            "OLLAMA_CONTEXT_LENGTH": str(context),
            "OLLAMA_NO_CLOUD": "1",
            "HOME": str(private / "home"),
            "USERPROFILE": str(private / "home"),
            "LOCALAPPDATA": str(private / "home"),
            "APPDATA": str(private / "home"),
            "TEMP": str(private / "temp"),
            "TMP": str(private / "temp"),
            "XDG_CACHE_HOME": str(private / "cache"),
        }
    )
    return env


def stop_process_tree(pid):
    try:
        parent = psutil.Process(pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=10)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=10)


@contextmanager
def server(engine, quant, parallel, config, log_path):
    port = 18087 if engine == "llama" else 18088
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))  # Refuse to attach to an unrelated server.
    command = server_command(engine, quant, parallel, config)
    env = runtime_env(parallel, config["context_per_slot"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=RUNTIME,
            env=env,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        (RUNTIME / "active.json").write_text(
            json.dumps(
                {
                    "pid": process.pid,
                    "created": psutil.Process(process.pid).create_time(),
                }
            )
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 180
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{engine} exited; inspect {log_path}")
                try:
                    response = requests.get(
                        base + ("/health" if engine == "llama" else "/api/version"),
                        timeout=1,
                    )
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Engine readiness timeout")
                time.sleep(0.25)
            if engine == "ollama":
                modelfile = RUNTIME / "Modelfile"
                modelfile.write_text(f'FROM "{model_file(quant).as_posix()}"\n')
                subprocess.run(
                    [str(executable(engine)), "create", "hw7", "-f", str(modelfile)],
                    env=env,
                    cwd=RUNTIME,
                    stdout=log,
                    stderr=log,
                    check=True,
                    timeout=180,
                )
            if engine == "llama":
                check_llama_layout(
                    log_path.read_text(encoding="utf-8", errors="replace"),
                    parallel,
                    config["context_per_slot"],
                )
            yield base, psutil.Process(process.pid), command
        finally:
            stop_process_tree(process.pid)
            process.wait(timeout=15)
            (RUNTIME / "active.json").unlink(missing_ok=True)


def check_llama_layout(log, parallel, context):
    sequences = re.search(r"n_seq_max\s*=\s*(\d+)", log)
    per_sequence = re.search(r"n_ctx_seq\s*=\s*(\d+)", log)
    if not sequences or not per_sequence:
        raise ValueError("Engine did not report its effective context/slot layout")
    if int(sequences.group(1)) != parallel or int(per_sequence.group(1)) != context:
        raise ValueError(
            "Actual engine slots/context differ from the requested experiment"
        )


def render_prompt(text):
    return (
        "<|im_start|>system\nYou write detailed, continuous prose.<|im_end|>\n"
        "<|im_start|>user\n"
        + text
        + "\nContinue the notebook in English for at least 2000 words. "
        "Do not summarize or conclude. Start writing now.<|im_end|>\n<|im_start|>assistant\n"
    )


def make_prompt(base, target):
    source = (ROOT / "prompts/source.txt").read_text(encoding="utf-8").strip()
    text = (source + "\n") * 80

    def count(value):
        return len(
            post_json(
                base,
                "/tokenize",
                {
                    "content": value,
                    "add_special": True,
                    "parse_special": True,
                },
            )["tokens"]
        )

    low, high = 0, len(text)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = render_prompt(text[:middle])
        size = count(candidate)
        if best is None or abs(size - target) < abs(best[1] - target):
            best = candidate, size
        if size == target:
            break
        if size < target:
            low = middle + 1
        else:
            high = middle - 1
    if abs(best[1] - target) > 2:
        raise ValueError("Could not construct a prompt of the required length")
    return {
        "text": best[0],
        "tokens": best[1],
        "sha256": hashlib.sha256(best[0].encode()).hexdigest(),
    }


def warmup(engine, base, config):
    # Different text; no measured full prompt appears in warmup.
    path, body = payload(engine, "List the days of the week.", 4, config)
    body["stream"] = False
    post_json(base, path, body)


def measure_group(engine, base, process, case, prompt, config, cache=False):
    parallel = case["parallel"]
    barrier = threading.Barrier(parallel + 1)
    sampler = RSSSampler(process, config["rss_interval_seconds"])
    before = sampler.read()
    with sampler, ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = [
            pool.submit(
                measure,
                engine,
                base,
                prompt["text"],
                case["output"],
                config,
                cache,
                slot,
                barrier,
            )
            for slot in range(parallel)
        ]
        start = time.perf_counter()
        barrier.wait(timeout=30)
        records = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    group_tps = sum(r["output_tokens"] for r in records) / elapsed
    for record in records:
        record.update(
            {
                "group_seconds": elapsed,
                "group_tps": group_tps,
                "rss_before_mib": before / 2**20,
                "rss_peak_mib": sampler.peak / 2**20,
                "input_tokens": prompt["tokens"],
                "prompt_sha256": prompt["sha256"],
            }
        )
    return records


def summarize(records):
    groups = {}
    for row in records:
        key = (row["engine"], row["quant"], row["case"], row["phase"])
        groups.setdefault(key, []).append(row)
    result = []
    for (engine, quant, case, phase), rows in groups.items():
        entry = {
            "engine": engine,
            "quant": quant,
            "case": case,
            "phase": phase,
            "requests": len(rows),
            "repeats": len({r["repeat"] for r in rows}),
            "parallel": rows[0]["parallel"],
            "input_tokens": rows[0]["input_tokens"],
            "requested_output_tokens": rows[0]["requested_output_tokens"],
            "length_ok": all(r["length_ok"] for r in rows),
        }
        for name in [
            "ttft_ms",
            "tpot_ms",
            "latency_ms",
            "output_tps",
            "output_tokens",
            "rss_before_mib",
            "rss_peak_mib",
        ]:
            values = [r[name] for r in rows]
            entry[name + "_mean"] = statistics.mean(values)
            entry[name + "_median"] = statistics.median(values)
            if name in ["ttft_ms", "latency_ms", "tpot_ms"]:
                entry[name + "_p50"] = percentile(values, 0.5)
                entry[name + "_p95"] = percentile(values, 0.95)
        # One throughput observation per group, not per request.
        group_values = {r["repeat"]: r["group_tps"] for r in rows}.values()
        entry["group_tps_mean"] = statistics.mean(group_values)
        entry["group_tps_median"] = statistics.median(group_values)
        result.append(entry)
    return result


def write_summary(folder):
    records = [
        json.loads(line)
        for line in (folder / "requests.jsonl").read_text().splitlines()
    ]
    metadata = json.loads((folder / "run.json").read_text())
    validate_results(records, metadata)
    rows = summarize(records)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Пробный запуск" if metadata["smoke_only"] else "# Результаты замеров",
        "",
        "Среднее / медиана; время в миллисекундах, RSS в МиБ.",
        "",
        "| Стек | Квант | Точка | Фаза | N | TTFT | TPOT | Latency | output ток/с | общий ток/с | RSS peak |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            f"{row[k + '_mean']:.2f} / {row[k + '_median']:.2f}"
            for k in [
                "ttft_ms",
                "tpot_ms",
                "latency_ms",
                "output_tps",
                "group_tps",
                "rss_peak_mib",
            ]
        ]
        lines.append(
            f"| {row['engine']} | {row['quant']} | {row['case']} | {row['phase']} | {row['requests']} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "p50/p95 и фактические длины приведены в summary.csv. Условия и разбор результатов: [README](../../README.md).",
    ]
    (folder / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_results(records, metadata):
    if metadata["status"] == "failed":
        raise ValueError("Failed runs cannot produce a submission table")
    expected = {}
    repeats = metadata["config"]["repeats"]
    chosen_cases = cases()[:1] if metadata["smoke_only"] else cases()
    for engine, quant in metadata["stacks"]:
        for case in chosen_cases:
            for repeat in range(1, repeats + 1):
                expected[(engine, quant, case["case"], "fresh", repeat)] = case[
                    "parallel"
                ]
        if not metadata["smoke_only"]:
            for phase in ["cache_1", "cache_2", "cache_3"]:
                for repeat in range(1, repeats + 1):
                    expected[(engine, quant, "long_input", phase, repeat)] = 1
    observed = {}
    for row in records:
        if not row["length_ok"]:
            raise ValueError("Incomplete output length in raw records")
        key = tuple(row[k] for k in ["engine", "quant", "case", "phase", "repeat"])
        observed[key] = observed.get(key, 0) + 1
    if observed != expected:
        raise ValueError("Result matrix is incomplete or contains duplicate requests")


def verify_assets():
    assets = json.loads((ROOT / "assets.lock.json").read_text())
    for asset in assets:
        path = RUNTIME / asset["path"]
        if not asset["sha256"] or sha256(path) != asset["sha256"]:
            raise ValueError(f"Unverified artifact: {path.name}")
    return assets


def engine_info(engine, base, parallel, config, command):
    if engine == "ollama":
        response = requests.get(base + "/api/version", timeout=10)
        response.raise_for_status()
        version = response.json()
    else:
        result = subprocess.run(
            [str(executable(engine)), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        version = (result.stdout + result.stderr).strip()
    return {
        "engine": engine,
        "command": command,
        "version": version,
        "binary_sha256": sha256(executable(engine)),
        "environment": {
            key: value
            for key, value in runtime_env(parallel, config["context_per_slot"]).items()
            if key.startswith("OLLAMA_")
        },
    }


def run(config, bonus, smoke):
    assets = verify_assets()
    configs = [("llama", "q4_k_m"), ("ollama", "q4_k_m")]
    if bonus:
        if not model_file("q8_0").exists():
            raise ValueError("Bonus GGUF was not prepared")
        configs.append(("llama", "q8_0"))
    folder = ROOT / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "smoke_only": smoke,
        "config": config,
        "assets": assets,
        "stacks": configs,
        "protocol_version": 2,
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "available_ram_bytes": psutil.virtual_memory().available,
            "power_plugged": getattr(psutil.sensors_battery(), "power_plugged", None),
        },
        "python": platform.python_version(),
        "launches": [],
        "dependencies": {
            name: importlib.metadata.version(name) for name in ["requests", "psutil"]
        },
    }
    meta_path = folder / "run.json"

    def save():
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    def record_group(engine, quant, case, phase, repeat, records):
        with (folder / "requests.jsonl").open("a", encoding="utf-8") as out:
            for record in records:
                record.update(
                    {
                        "engine": engine,
                        "quant": quant,
                        "case": case["case"],
                        "phase": phase,
                        "repeat": repeat,
                        "parallel": case["parallel"],
                    }
                )
                out.write(json.dumps(record) + "\n")
        if not all(r["length_ok"] for r in records):
            raise ValueError(
                "Early EOS: actual output is shorter than target; pilot prompt must be revised before full measurements"
            )

    save()
    try:
        with server("llama", "q4_k_m", 1, config, folder / "logs/prompts.log") as (
            base,
            _,
            _,
        ):
            prompts = {
                name: make_prompt(base, config[name + "_tokens"])
                for name in ["short", "long"]
            }
        (folder / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
        for engine, quant in configs:
            chosen_cases = cases()[:1] if smoke else cases()
            for case in chosen_cases:
                for repeat in range(1, config["repeats"] + 1):
                    print(engine, quant, case["case"], repeat, flush=True)
                    log = (
                        folder
                        / "logs"
                        / f"{engine}-{quant}-{case['case']}-{repeat}.log"
                    )
                    # A fresh process for every main repeat prevents full prompt cache hits.
                    with server(engine, quant, case["parallel"], config, log) as (
                        base,
                        process,
                        command,
                    ):
                        metadata["launches"].append(
                            engine_info(engine, base, case["parallel"], config, command)
                        )
                        warmup(engine, base, config)
                        records = measure_group(
                            engine, base, process, case, prompts[case["prompt"]], config
                        )
                        record_group(engine, quant, case, "fresh", repeat, records)
                    save()
            if not smoke:
                case = cases()[1]
                # Three independent cache sequences, each with a first, second, third request.
                for sequence in range(1, config["repeats"] + 1):
                    log = folder / "logs" / f"{engine}-{quant}-cache-{sequence}.log"
                    with server(engine, quant, 1, config, log) as (
                        base,
                        process,
                        command,
                    ):
                        metadata["launches"].append(
                            engine_info(engine, base, 1, config, command)
                        )
                        warmup(engine, base, config)
                        for position in range(1, 4):
                            records = measure_group(
                                engine,
                                base,
                                process,
                                case,
                                prompts["long"],
                                config,
                                cache=True,
                            )
                            record_group(
                                engine,
                                quant,
                                case,
                                f"cache_{position}",
                                sequence,
                                records,
                            )
        write_summary(folder)
        metadata["status"] = "smoke_completed" if smoke else "completed"
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"Saved: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true", help="Print matrix without starting anything"
    )
    parser.add_argument("--bonus", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Only baseline; not a complete homework run",
    )
    parser.add_argument(
        "--summarize", type=Path, help="Rebuild tables from existing requests.jsonl"
    )
    args = parser.parse_args()
    if args.summarize:
        write_summary(args.summarize)
    elif args.plan:
        print(
            json.dumps(
                {
                    "config": load_config(),
                    "cases_per_stack": cases(),
                    "stacks": ["llama Q4_K_M", "ollama Q4_K_M"]
                    + (["llama Q8_0"] if args.bonus else []),
                    "cache": "3 independent sequences of first/second/third long requests",
                },
                indent=2,
            )
        )
    else:
        run(load_config(), args.bonus, args.smoke)


if __name__ == "__main__":
    main()
