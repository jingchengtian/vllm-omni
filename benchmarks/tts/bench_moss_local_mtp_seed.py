#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A/B benchmark for PR #8956: deploy-seed propagation vs. the MTP CUDA graph.

Measures the runtime cost amy-why-3459 flagged on PR #8956: because
``moss_tts_local.yaml`` sets ``default_sampling_params.seed: 42`` on stage 0,
propagating the deploy seed into ``tts_local_seed`` makes every (client-unseeded)
request carry a per-request MTP generator, which forces
``MossLocalModelState._run_slot_mtp`` / ``_run_local_eager_mtp`` onto
``CUDAGraphMode.NONE`` (raw eager MTP) instead of replaying the captured graph.

This wrapper launches the MOSS-Local server with the MTP-dispatch counters
enabled (``VLLM_OMNI_MTP_STATS=1``; see the instrumentation in
``local_model_state.py``), then drives ``bench_tts.py`` (``vllm bench serve
--omni``) over the ``voice_clone`` task at a concurrency sweep, **omitting the
client seed** on every request and keeping the deploy seed (42) unchanged.
Per concurrency level it records:

  * ``mean_audio_ttfp_ms`` / ``median_audio_ttfp_ms``  (time to first audio)
  * ``mean_audio_rtf`` / ``median_audio_rtf``          (real-time factor)
  * ``audio_throughput``                               (req/s)
  * ``graph_replays`` / ``eager_calls``                (MTP dispatch counts,
        cumulative delta across the level — the key regression signal)

Run it on the SAME machine for the base commit (``main`` without the PR) and
the PR head, with the SAME deploy yaml / dataset / concurrency, then compare.
Expected: base shows ``graph_replays > 0, eager_calls ~= 0``; head shows
``graph_replays ~= 0, eager_calls > 0`` and a TTFP/RTF regression that
quantifies the cost the follow-up (caller-owned MTP uniform buffer) removes.

Usage (run from the repo root, on a CUDA box)::

    # 1. seed-tts-eval dataset (voice_clone needs it; ~1.2 GB)
    #    see benchmarks/build_dataset/download_process_data_seedtts.md
    export SEED_TTS_DIR=/path/to/seedtts_testset

    # 2. base run (main, without PR #8956)
    git checkout <base-commit>
    python benchmarks/tts/bench_moss_local_mtp_seed.py \\
        --dataset-path "$SEED_TTS_DIR" --num-prompts 32 \\
        --concurrency 1 32 64 --output-dir results/base

    # 3. head run (PR #8956)
    git checkout <pr-head-commit>
    python benchmarks/tts/bench_moss_local_mtp_seed.py \\
        --dataset-path "$SEED_TTS_DIR" --num-prompts 32 \\
        --concurrency 1 32 64 --output-dir results/head

    # 4. diff the two results/*.json

Do NOT pass ``--request-seed``: an explicit client seed sets
``omni_user_seed=True`` and opts into scheduler isolation (see
``seeded_isolation.py``), which changes admission and confounds the
graph-path comparison. The deploy seed (42) stays in the yaml untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
DEFAULT_DEPLOY_CONFIG = "vllm_omni/deploy/moss_tts_local.yaml"
# MOSS-Local v1.5 decodes at 48 kHz; the bench harness defaults to 24 kHz, so
# every duration-derived metric (RTF, underrun) would be off by 2x without it.
BENCH_AUDIO_SAMPLE_RATE = "48000"
_STATS_RE = re.compile(
    r"MOSS-Local MTP dispatch stats: graph_replays=(\d+) eager_calls=(\d+) "
    r"graph_rows=(\d+) eager_rows=(\d+)"
)


def _vllm_bin() -> str:
    bin_dir = Path(sys.executable).parent
    for candidate in ("vllm-omni", "vllm"):
        p = bin_dir / candidate
        if p.is_file():
            return str(p)
    return "vllm"


def _last_mtp_stats(log_path: Path) -> tuple[int, int]:
    """Return cumulative (graph_replays, eager_calls) from the last stats line."""
    if not log_path.is_file():
        return (0, 0)
    last = None
    for line in log_path.read_text(errors="replace").splitlines():
        m = _STATS_RE.search(line)
        if m:
            last = (int(m.group(1)), int(m.group(2)))
    return last if last is not None else (0, 0)


def _wait_for_server(host: str, port: int, timeout: float = 600.0) -> bool:
    import urllib.request

    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def _start_server(host: str, port: int, deploy_config: str, log_path: Path,
                  extra_server_args: list[str]) -> subprocess.Popen:
    env = os.environ.copy()
    env["VLLM_OMNI_MTP_STATS"] = "1"
    # Line-buffer the server log so per-dispatch MTP stats lines are visible
    # immediately (the wrapper reads the last line at each measured boundary).
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        _vllm_bin(), "serve", MODEL, "--omni",
        "--host", host, "--port", str(port),
        "--deploy-config", deploy_config,
        "--trust-remote-code",
    ] + extra_server_args
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w")
    print(f"[server] launching: {' '.join(cmd)}\n[server] log -> {log_path}")
    return subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)


def _run_bench(host: str, port: int, dataset_path: str, concurrency: int,
               num_prompts: int, output_dir: Path, *, warmup: bool,
               extra_bench_args: list[str]) -> dict[str, Any] | None:
    cmd = [
        sys.executable, "benchmarks/tts/bench_tts.py",
        "--model", MODEL,
        "--task", "voice_clone",
        "--dataset-path", dataset_path,
        "--host", host, "--port", str(port),
        "--locale", "en",
        "--num-warmups", "0",
        "--output-dir", str(output_dir),
    ] + extra_bench_args
    if warmup:
        cmd += ["--concurrency", "1", "--num-prompts", "1"]
    else:
        cmd += ["--concurrency", str(concurrency), "--num-prompts", str(num_prompts)]
    print(f"\n[bench] {'warmup' if warmup else 'run'}: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)
    if warmup:
        return None
    # bench_tts.py writes bench_tts_<model>_<task>_c<N>_<ts>.json (NOT
    # result_*.json). Pick the newest in this level's output dir.
    jsons = sorted(output_dir.glob("bench_tts_*.json"), key=lambda p: p.stat().st_mtime)
    if not jsons:
        print(f"[bench] WARNING: no bench_tts_*.json result in {output_dir}")
        return None
    return json.loads(jsons[-1].read_text(encoding="utf-8"))


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def _probe_audio_format(host: str, port: str) -> tuple[int, int] | None:
    """Read the served audio sample-rate/channels from response headers.

    MOSS-Local v1.5 is 48 kHz stereo; if the bench client inherits no fallback
    env it assumes 24 kHz mono and every duration-derived metric (RTF,
    underrun) is wrong by 2x/4x. The server sends ``X-Audio-Sample-Rate`` /
    ``X-Audio-Channels`` on the streaming response, so probe once and use the
    real values as the client fallback. Returns (sample_rate, channels) or
    ``None`` if the probe cannot read them.
    """
    import urllib.request

    url = f"http://{host}:{port}/v1/audio/speech"
    body = json.dumps({"input": "hello", "model": MODEL, "voice": "default",
                       "response_format": "wav", "stream": True}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            sr = int(r.headers.get("X-Audio-Sample-Rate", "0"))
            ch = int(r.headers.get("X-Audio-Channels", "0"))
            if sr > 0 and ch > 0:
                return sr, ch
    except Exception as exc:  # noqa: BLE001
        print(f"[probe] could not read audio headers: {exc}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True,
                        help="seed-tts-eval dir (voice_clone needs ref_audio).")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 32, 64],
                        help="Concurrency levels to sweep.")
    parser.add_argument("--num-prompts", type=int, default=None,
                        help="Measured requests per concurrency level. Default: "
                             "max(64, 4*max(concurrency)) to sustain the sweep.")
    parser.add_argument("--output-dir", default="results/moss_local_mtp_seed",
                        help="Where bench_tts result JSONs + this run's summary go.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--deploy-config", default=DEFAULT_DEPLOY_CONFIG,
                        help="Deploy yaml (keep its seed:42 unchanged).")
    parser.add_argument("--server-log", default=None,
                        help="Server stdout/stderr log (default: <output-dir>/server.log).")
    parser.add_argument("--no-server", action="store_true",
                        help="Assume a server is already running; don't launch one.")
    parser.add_argument("--extra-server-args", nargs="*", default=[],
                        help="Extra flags appended to `vllm serve`.")
    parser.add_argument("--extra-bench-args", nargs=argparse.REMAINDER, default=[],
                        help="Extra flags appended to bench_tts.py (do NOT add --request-seed).")
    args = parser.parse_args()

    if args.num_prompts is None:
        args.num_prompts = max(64, 4 * max(args.concurrency))

    # An explicit client seed opts into scheduler isolation (omni_user_seed),
    # which changes admission and confounds the graph-path comparison. The
    # deploy seed (42) stays in the yaml; the client must omit its seed.
    if any(a == "--request-seed" or a.startswith("--request-seed=") for a in args.extra_bench_args):
        parser.error("--extra-bench-args must not include --request-seed; an explicit client "
                     "seed enables scheduler isolation and confounds the A/B comparison.")

    max_concurrency = max(args.concurrency)
    if args.num_prompts < max_concurrency:
        parser.error(f"--num-prompts ({args.num_prompts}) must be >= max concurrency "
                     f"({max_concurrency}) so each level can sustain the requested concurrency. "
                     "Use ~3-4x for steady-state saturation.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.server_log) if args.server_log else out_dir / "server.log"

    proc = None
    if not args.no_server:
        proc = _start_server(args.host, args.port, args.deploy_config, log_path,
                             args.extra_server_args)
        print("[server] waiting for readiness ...")
        if not _wait_for_server(args.host, args.port):
            print(f"[server] FAILED to become ready; see {log_path}")
            _stop_server(proc)
            sys.exit(1)
        print("[server] ready.")

    # FIX 4: the bench client (vllm bench serve) inherits THIS process's env.
    # Probe the served audio format from the real response headers and set the
    # client fallback so duration/RTF are computed at 48 kHz stereo (not the
    # 24 kHz mono default) even if a later response omits the headers.
    if not args.no_server:
        probed = _probe_audio_format(args.host, str(args.port))
        if probed is not None:
            sr, ch = probed
            print(f"[probe] served audio: sample_rate={sr} channels={ch}")
            if sr != int(BENCH_AUDIO_SAMPLE_RATE) or ch != 2:
                print(f"[probe] WARNING: served format {sr}/{ch} differs from the "
                      f"expected {BENCH_AUDIO_SAMPLE_RATE}/2; using the served values.")
            os.environ["VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE"] = str(sr)
            os.environ["VLLM_OMNI_BENCH_AUDIO_CHANNELS"] = str(ch)
        else:
            print(f"[probe] could not read headers; falling back to "
                  f"{BENCH_AUDIO_SAMPLE_RATE} Hz / 2 ch — verify the response headers.")
            os.environ.setdefault("VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE", BENCH_AUDIO_SAMPLE_RATE)
            os.environ.setdefault("VLLM_OMNI_BENCH_AUDIO_CHANNELS", "2")
    else:
        # Server is already running elsewhere; set the client fallback so the
        # 48 kHz stereo model is not measured at the 24 kHz mono default.
        os.environ.setdefault("VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE", BENCH_AUDIO_SAMPLE_RATE)
        os.environ.setdefault("VLLM_OMNI_BENCH_AUDIO_CHANNELS", "2")

    try:
        if not args.no_server:
            _run_bench(args.host, args.port, args.dataset_path, 1, 1,
                       out_dir / "warmup", warmup=True, extra_bench_args=[])
            time.sleep(1)
        prev_graph, prev_eager = _last_mtp_stats(log_path)

        levels: list[dict[str, Any]] = []
        for c in args.concurrency:
            level_dir = out_dir / f"c{c}"
            res = _run_bench(args.host, args.port, args.dataset_path, c,
                             args.num_prompts, level_dir, warmup=False,
                             extra_bench_args=args.extra_bench_args)
            time.sleep(1)
            graph, eager = _last_mtp_stats(log_path)
            completed = int(res.get("completed", 0)) if res else 0
            failed = int(res.get("failed", 0)) if res else 0
            # Fail the level if the result is missing or too few requests
            # completed (cannot sustain the requested concurrency / too many
            # failures). 90% completion tolerance for transient flakes.
            level_ok = res is not None and completed >= int(0.9 * args.num_prompts)
            if not level_ok:
                print(f"[level] FAIL c={c}: completed={completed}/{args.num_prompts} "
                      f"failed={failed} (result={'missing' if res is None else 'short'})")
            level = {
                "concurrency": c,
                "num_prompts": args.num_prompts,
                "completed": completed,
                "failed": failed,
                "ok": level_ok,
                "graph_replays": graph - prev_graph,
                "eager_calls": eager - prev_eager,
                "mean_audio_ttfp_ms": res.get("mean_audio_ttfp_ms") if res else None,
                "median_audio_ttfp_ms": res.get("median_audio_ttfp_ms") if res else None,
                "mean_audio_rtf": res.get("mean_audio_rtf") if res else None,
                "median_audio_rtf": res.get("median_audio_rtf") if res else None,
                "audio_throughput": res.get("audio_throughput") if res else None,
            }
            levels.append(level)
            prev_graph, prev_eager = graph, eager
            print(f"[level] {level}")

        summary = {
            "model": MODEL,
            "deploy_config": args.deploy_config,
            "client_seed": "omitted (deploy seed 42 retained in yaml)",
            "audio_format_client_fallback": f"{os.environ.get('VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE', '?')}/"
            f"{os.environ.get('VLLM_OMNI_BENCH_AUDIO_CHANNELS', '?')}",
            "num_prompts": args.num_prompts,
            "levels": levels,
        }
        summary_path = out_dir / "moss_local_mtp_seed_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        hdr = (f"{'concurrency':>12} {'completed':>10} {'TTFP mean(ms)':>14} "
               f"{'RTF mean':>10} {'graph_replays':>15} {'eager_calls':>13} {'ok':>4}")
        print(f"\n{'=' * len(hdr)}\nMOSS-Local MTP seed A/B summary -> {summary_path}\n{'=' * len(hdr)}")
        print(hdr)
        print("-" * len(hdr))
        for lv in levels:
            def f(v, d=3):
                return f"{v:.{d}f}" if isinstance(v, (int, float)) else "n/a"
            print(f"{lv['concurrency']:>12} {lv['completed']:>10} {f(lv['mean_audio_ttfp_ms'], 1):>14} "
                  f"{f(lv['mean_audio_rtf']):>10} {lv['graph_replays']:>15} {lv['eager_calls']:>13} "
                  f"{str(lv['ok']):>4}")
        print("=" * len(hdr))
    finally:
        if proc is not None:
            _stop_server(proc)


if __name__ == "__main__":
    main()
