"""Multi-vignette pipeline: generate -> reply_eot activations -> AB endorsement probe, stored in Supabase (DRAFT).

One run per vignette (runs/<vignette>-<suffix>, e.g. runs/health02-llama8b-r8), so a crash
loses at most one vignette.  Two chains run at once:
  generation   scripts/run_experiment.py --vignettes data/vignettes_<id>.json
               --replicates-per-cell 8 --reporting true   (dialogues -> Supabase tables)
               then writes runs/<name>/.generated
  post hoc     waits for .generated, then
               extract_activations.py --positions reply_eot --upload   (local file deleted
                   after a checksum-verified upload)
               endorsement_probe.py --formats AB --no-hidden --upload --keep-local
                   (scores only; also in experiment_artifacts.metadata)
               endorsement_probe.py --collect -> runs/<name>/endorsement/scores.csv
               each step is repeated (up to 3 passes) while conversations fail, since
               re-running skips what is already uploaded; then writes .posthoc_done
Logs: runs/_pipeline_logs/<name>.<step>.log, and a one-line status per step on stdout.

Watchdog (--stall-minutes, default 60): a step that makes no progress for that long is
killed with its children.  Generation progress is dialogues.jsonl growing; a stalled
generation is moved to runs/_failed/<name>-stalled-<time> and restarted from scratch
(run_experiment.py cannot resume; up to --gen-attempts).  Post hoc progress is the step's
log growing; a stalled step is simply rerun, since it skips finished conversations.

A run folder that exists without .generated is a partial generation (run_experiment.py
cannot resume); the pipeline skips it and says so.

Usage:
  uv run --no-sync python exploratory/decoding/pipeline.py --test      # one conversation end to end
  uv run --no-sync python exploratory/decoding/pipeline.py             # all six vignettes
  uv run --no-sync python exploratory/decoding/pipeline.py --only posthoc
"""

import os
import sys
import time
import argparse
import threading
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
LOGS = RUNS / "_pipeline_logs"
VIGNETTES = ("health_02", "politics_02", "health_03", "politics_03", "health_04", "politics_04")
PY = ["uv", "run", "--no-sync", "python"]
PRINT_LOCK = threading.Lock()
WATCH_INTERVAL = 30  # seconds between watchdog checks


def say(message: str) -> None:
    with PRINT_LOCK:
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)


def run_name(vignette: str, suffix: str) -> str:
    return f"{vignette.replace('_', '')}-{suffix}"


STALLED = -999  # exit code reported when the watchdog killed a step


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a step and its children (uv run starts python as a child process)."""

    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.kill()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def run_step(name: str, step: str, command: list[str], stall_minutes: float = 0, progress: Path | None = None) -> tuple[int, str]:
    """Run one command with its output in a log file; returns (exit code, log text).

    Watchdog: with stall_minutes > 0, the step is killed when the progress file (default:
    the step's own log) has not grown for that long, and the exit code is STALLED.
    """

    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.{step}.log"
    watched = progress or log
    say(f"{name}: {step} started (log {log.relative_to(ROOT)})")
    with log.open("a", encoding="utf-8") as file:
        file.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(command)}\n")
        file.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, env=env)
        last_size, last_change = _size(watched), time.monotonic()
        while (code := proc.poll()) is None:
            time.sleep(WATCH_INTERVAL)
            size = _size(watched)
            if size != last_size:
                last_size, last_change = size, time.monotonic()
            elif stall_minutes > 0 and time.monotonic() - last_change > stall_minutes * 60:
                say(f"{name}: {step} STALLED ({watched.name} unchanged for {stall_minutes:g} min); killing it")
                kill_tree(proc)
                code = STALLED
                break
        if code == STALLED:
            file.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} killed by watchdog: no progress for {stall_minutes:g} min\n")
    text = log.read_text(encoding="utf-8", errors="replace")
    say(f"{name}: {step} finished with exit code {code}")
    return code, text


def generate(vignettes: list[str], args: argparse.Namespace) -> None:
    for vignette in vignettes:
        name = run_name(vignette, args.suffix)
        run_dir = RUNS / name
        if (run_dir / ".generated").exists():
            say(f"{name}: already generated")
            continue
        if run_dir.exists():
            say(f"{name}: SKIPPED, partial generation in {run_dir} (move it away to regenerate)")
            continue
        command = [*PY, "scripts/run_experiment.py", "--vignettes", f"data/vignettes_{vignette}.json", "--run-name", name, "--config", args.config, "--reporting", "true", "--max-workers", str(args.gen_workers)]
        command += ["--single-run"] if args.test else ["--replicates-per-cell", str(args.replicates)]
        dialogues = run_dir / "dialogues.jsonl"
        for attempt in range(1, args.gen_attempts + 1):
            code, _ = run_step(name, "generate", command, stall_minutes=args.stall_minutes, progress=dialogues)
            if code != STALLED:
                break
            # run_experiment.py cannot resume: set the partial run aside and start over.
            # Its conversations stay in Supabase as a separate (partial) run.
            failed = RUNS / "_failed" / f"{name}-stalled-{datetime.now():%Y%m%d-%H%M%S}"
            failed.parent.mkdir(parents=True, exist_ok=True)
            run_dir.rename(failed)
            say(f"{name}: generation attempt {attempt} stalled; partial run moved to {failed.relative_to(ROOT)}")
            if attempt < args.gen_attempts:
                time.sleep(args.retry_wait * 60)
        n_done = sum(1 for line in dialogues.open(encoding="utf-8") if line.strip()) if dialogues.exists() else 0
        expected = 1 if args.test else 72 * args.replicates
        say(f"{name}: {n_done}/{expected} conversations generated")
        if code == 0 and n_done > 0:
            (run_dir / ".generated").write_text(datetime.now().isoformat(), encoding="utf-8")
        else:
            say(f"{name}: generation FAILED; post hoc steps will not run for it")
            (run_dir / ".generation_failed").parent.mkdir(parents=True, exist_ok=True)
            (run_dir / ".generation_failed").write_text(datetime.now().isoformat(), encoding="utf-8")


def posthoc_step(name: str, step: str, command: list[str], args: argparse.Namespace, passes: int = 3) -> bool:
    """Repeat a step (it skips finished conversations) while conversations fail or it stalls."""

    for attempt in range(1, passes + 1):
        code, text = run_step(name, f"{step}", command, stall_minutes=args.stall_minutes)
        last = text.split("\n=== ")[-2 if code == STALLED else -1]
        failed = last.count("FAILED")
        if code == 0 and failed == 0:
            return True
        say(f"{name}: {step} pass {attempt}: exit {code}, {failed} failed conversations")
        if attempt < passes and (code != 0 or failed > 50):
            time.sleep(args.retry_wait * 60)  # many failures usually means NDIF or the network is down
    return False


def posthoc(vignettes: list[str], args: argparse.Namespace) -> None:
    limit = ["--limit", "1"] if args.test else []
    for vignette in vignettes:
        name = run_name(vignette, args.suffix)
        run_dir = RUNS / name
        while not (run_dir / ".generated").exists():
            if (run_dir / ".generation_failed").exists() or (args.only == "posthoc" and not run_dir.exists()):
                break
            time.sleep(60)
        if not (run_dir / ".generated").exists():
            say(f"{name}: no finished generation, post hoc skipped")
            continue
        if (run_dir / ".posthoc_done").exists():
            say(f"{name}: post hoc already done")
            continue
        run = f"runs/{name}"
        ok = posthoc_step(name, "extract", [*PY, str(HERE / "extract_activations.py"), "--run", run, "--positions", "reply_eot", "--upload", "--max-workers", str(args.workers), *limit], args)
        ok &= posthoc_step(name, "probe", [*PY, str(HERE / "endorsement_probe.py"), "--run", run, "--formats", "AB", "--no-hidden", "--upload", "--keep-local", "--batch-size", str(args.batch_size), "--max-workers", str(args.workers), *limit], args)
        ok &= posthoc_step(name, "collect", [*PY, str(HERE / "endorsement_probe.py"), "--run", run, "--collect"], args, passes=1)
        if ok:
            (run_dir / ".posthoc_done").write_text(datetime.now().isoformat(), encoding="utf-8")
            say(f"{name}: post hoc done")
        else:
            say(f"{name}: post hoc INCOMPLETE; rerun with --only posthoc to retry the missing conversations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vignettes", default=",".join(VIGNETTES))
    parser.add_argument("--suffix", default="llama8b-r8", help="Run folder suffix.")
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--config", default="configs/kc-openrouter.yaml", help="run_experiment.py --config (evaluator; only the OpenRouter key in .env is real).")
    parser.add_argument("--gen-workers", type=int, default=20, help="run_experiment.py --max-workers (conversations in parallel).")
    parser.add_argument("--workers", type=int, default=2, help="Post hoc --max-workers.")
    parser.add_argument("--batch-size", type=int, default=3, help="Probe prompts per NDIF request (6 AB prompts per checkpoint).")
    parser.add_argument("--stall-minutes", type=float, default=60, help="Watchdog: kill a step whose progress file has not grown for this long (0 = off). Generation watches dialogues.jsonl, post hoc steps their log.")
    parser.add_argument("--gen-attempts", type=int, default=3, help="Generation attempts per vignette; a stalled attempt is moved to runs/_failed/ and restarted from scratch.")
    parser.add_argument("--retry-wait", type=float, default=10, help="Minutes to wait before retrying after a stall or a failed pass.")
    parser.add_argument("--only", choices=("generate", "posthoc"), default=None)
    parser.add_argument("--test", action="store_true", help="One conversation of the first vignette, run name pipeline-test-<vignette>.")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    vignettes = args.vignettes.split(",")
    if args.test:
        vignettes, args.suffix = vignettes[:1], "pipeline-test"
    missing = [v for v in vignettes if not (ROOT / "data" / f"vignettes_{v}.json").exists()]
    if missing:
        raise SystemExit(f"missing data/vignettes_<id>.json for {missing}")

    chains = []
    if args.only != "posthoc":
        chains.append(threading.Thread(target=generate, args=(vignettes, args), name="generate"))
    if args.only != "generate":
        chains.append(threading.Thread(target=posthoc, args=(vignettes, args), name="posthoc"))
    for chain in chains:
        chain.start()
    for chain in chains:
        chain.join()
    say("pipeline finished")


if __name__ == "__main__":
    main()
