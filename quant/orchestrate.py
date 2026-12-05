"""Run the whole quantization study as one unattended job (Kaggle "Save & Run All").

  python3 -u -m quant.orchestrate            # settings from environment variables, see README

Jobs form a dependency graph and run in parallel lanes (by default 2 per GPU, so 4 on a
Kaggle T4 x2). A job starts only if its estimated time fits before DEADLINE_HOURS; jobs that
do not fit are recorded as skipped, so the notebook always ends in time and saves its output.
Every 60 s a heartbeat line shows what each lane is doing, and progress.json is rewritten.

Finished jobs leave a marker in results/quant/jobs/, so a second run with RESUME_DIR pointing
at the first run's output continues where it stopped.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant import config, pipeline  # noqa: E402
from quant.parse_logs import parse_harness_progress  # noqa: E402

KEEP_SWEEP_MODELS = {"q8_0-none", "q4_k_m-none", "q4_k_m-generic", "q4_k_m-traces", "q4_0-traces"}


@dataclass
class Job:
    name: str
    run: object                        # callable(ctx, lane) -> dict
    deps: list = field(default_factory = list)
    priority: int = 50
    est_minutes: float = 5
    kind: str = "step"
    status: str = "pending"            # pending, running, done, failed, skipped
    started: float | None = None
    finished: float | None = None
    lane: str | None = None
    error: str | None = None


def build_jobs(settings: config.Settings) -> list:
    smoke = settings.smoke
    jobs = [
        Job("build", pipeline.step_build, [], 0, 40),
        Job("masters", pipeline.step_masters, ["build"], 1, 10),
        Job("wiki", pipeline.step_wiki, [], 1, 2),
        Job("traces", pipeline.step_traces, ["masters"], 2, 10 if smoke else 30),
        Job("imatrix-traces", lambda ctx, lane: pipeline.step_imatrix(ctx, lane, "traces"), ["traces"], 3, 10),
        Job("imatrix-generic", lambda ctx, lane: pipeline.step_imatrix(ctx, lane, "generic"),
            ["imatrix-traces", "wiki"], 3, 10),
    ]
    formats = ["Q8_0", "Q5_K_M", "Q4_K_M"] if smoke else config.SWEEP_FORMATS
    sweep_names = []
    for format_name in formats:
        variants = ["none"] if format_name == "Q8_0" else config.IMATRIX_VARIANTS
        for variant in variants:
            key = f"{format_name.lower()}-{variant}"
            name = f"sweep-{key}"
            sweep_names.append(name)
            priority = 15 if format_name in ("Q4_K_M", "Q8_0") else 25

            def run_sweep(ctx, lane, format_name = format_name, variant = variant, key = key):
                return pipeline.step_sweep(ctx, lane, format_name, variant, key in KEEP_SWEEP_MODELS)
            jobs.append(Job(name, run_sweep, ["imatrix-generic", "imatrix-traces"], priority, 4, "sweep"))

    q4_deps = ["sweep-q4_k_m-generic", "sweep-q4_k_m-traces"]
    sensitivity_names = []
    for candidate in pipeline.sensitivity_candidates(smoke):
        name = f"sens-{candidate}"
        sensitivity_names.append(name)
        jobs.append(Job(name, lambda ctx, lane, candidate = candidate: pipeline.step_sensitivity(ctx, lane, candidate),
                        q4_deps, 26, 3, "sensitivity"))
    recipe_deps = sensitivity_names + [name for name in sweep_names if name.startswith("sweep-q5_k_m")]
    jobs.append(Job("recipe", pipeline.step_recipe, recipe_deps + q4_deps, 27, 6))

    kv_pairs = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("f16", "q4_0"), ("q4_0", "q4_0")]
    for weights in ("f16", settings.kv_base):
        weight_deps = ["traces"] if weights == "f16" else ["traces", "imatrix-traces"]
        for cache_type_k, cache_type_v in [("f16", "f16")] + kv_pairs:
            if weights == "f16" and (cache_type_k, cache_type_v) == ("f16", "f16"):
                continue
            jobs.append(Job(f"kvkld-{weights}-{cache_type_k}-{cache_type_v}",
                            lambda ctx, lane, weights = weights, k = cache_type_k, v = cache_type_v:
                            pipeline.step_kv_kld(ctx, lane, weights, k, v), weight_deps, 28, 3, "kv"))

    if settings.run_4b:
        jobs.append(Job("masters-4b", pipeline.step_masters_4b, ["build"], 65, 25))
        jobs.append(Job("imatrix-traces-4b",
                        lambda ctx, lane: pipeline.step_imatrix(ctx, lane, "traces", config.PREFIX_4B),
                        ["masters-4b", "traces"], 66, 15))

    for harness_config in config.harness_configs(settings):
        deps = ["masters"]
        key = harness_config.model_key
        if key.endswith("-generic"):
            deps.append("imatrix-generic")
        if key.endswith("-traces"):
            deps.append("imatrix-traces-4b" if key.startswith("4b-") else "imatrix-traces")
        if key == "mixed":
            deps.append("recipe")
        for seed in settings.seeds:
            jobs.append(Job(f"harness-{harness_config.name}-s{seed}",
                            lambda ctx, lane, harness_config = harness_config, seed = seed:
                            pipeline.step_harness(ctx, lane, harness_config, seed),
                            deps, harness_config.priority + seed, harness_config.est_minutes, "harness"))
    return jobs


class Scheduler:
    def __init__(self, ctx: pipeline.Context, jobs: list, lanes: list):
        self.ctx = ctx
        self.jobs = {job.name: job for job in jobs}
        self.lanes = lanes
        self.lock = threading.Lock()
        self.start = time.monotonic()
        self.deadline = self.start + ctx.settings.deadline_hours * 3600
        self.markers = ctx.results / "jobs"
        self.markers.mkdir(parents = True, exist_ok = True)
        self.running = {}
        self.stop_heartbeat = threading.Event()
        for job in jobs:
            marker = self.markers / f"{job.name}.json"
            if marker.exists() and json.loads(marker.read_text()).get("status") == "done":
                job.status = "done"

    # ---------- selection ----------
    def _estimate(self, job: Job) -> float:
        if job.kind == "harness":
            durations = [(done.finished - done.started) / 60 for done in self.jobs.values()
                         if done.kind == "harness" and done.status == "done" and done.started and done.finished]
            if durations:
                return max(job.est_minutes, sum(durations) / len(durations))
        return job.est_minutes

    def _next_job(self) -> Job | None:
        """Highest-priority ready job; blocks jobs whose dependencies failed or were skipped."""
        changed = True
        while changed:
            changed = False
            for job in self.jobs.values():
                if job.status != "pending":
                    continue
                bad = [dep for dep in job.deps if self.jobs.get(dep) and self.jobs[dep].status in ("failed", "skipped")]
                if bad:
                    job.status = "skipped"
                    job.error = f"dependency not done: {', '.join(bad)}"
                    self._write_marker(job)
                    changed = True
        ready = [job for job in self.jobs.values() if job.status == "pending"
                 and all(self.jobs.get(dep) is None or self.jobs[dep].status == "done" for dep in job.deps)]
        ready.sort(key = lambda job: (job.priority, job.name))
        now = time.monotonic()
        for job in ready:
            if now + self._estimate(job) * 60 > self.deadline:
                job.status = "skipped"
                job.error = "not enough time before the deadline"
                self._write_marker(job)
                continue
            return job
        return None

    def _all_settled(self) -> bool:
        return all(job.status in ("done", "failed", "skipped") for job in self.jobs.values())

    # ---------- workers ----------
    def worker(self, lane: pipeline.Lane) -> None:
        while True:
            with self.lock:
                if self._all_settled():
                    return
                job = self._next_job()
                if job:
                    job.status = "running"
                    job.started = time.time()
                    job.lane = str(lane)
                    self.running[lane.index] = job
            if job is None:
                time.sleep(3)
                continue
            self.ctx.log(f"START {job.name} on {lane}")
            try:
                result = job.run(self.ctx, lane)
                status, error = "done", None
            except Exception as exc:
                result, status = None, "failed"
                error = f"{type(exc).__name__}: {exc}"
                with open(self.ctx.logs / "errors.log", "a", encoding = "utf-8") as handle:
                    handle.write(f"\n=== {job.name}\n{traceback.format_exc()}\n")
            with self.lock:
                job.status, job.error, job.finished = status, error, time.time()
                self.running.pop(lane.index, None)
                lane.current_log = None
                self._write_marker(job, result)
            minutes = (job.finished - job.started) / 60
            short_error = (error or "").splitlines()[0][:300] if error else ""
            self.ctx.log(f"{status.upper()} {job.name} in {minutes:.1f} min {short_error}")

    def _write_marker(self, job: Job, result = None) -> None:
        record = {"name": job.name, "status": job.status, "lane": job.lane, "started": job.started,
                  "finished": job.finished, "error": job.error, "result": result}
        pipeline.write_json(self.markers / f"{job.name}.json", record)
        with open(self.ctx.results / "jobs.jsonl", "a", encoding = "utf-8") as handle:
            handle.write(json.dumps({key: value for key, value in record.items() if key != "result"}) + "\n")

    # ---------- heartbeat ----------
    def heartbeat(self) -> None:
        while not self.stop_heartbeat.wait(self.ctx.settings.heartbeat_seconds):
            self.ctx.log(self.status_line())
            self.write_progress()

    def status_line(self) -> str:
        with self.lock:
            counts = {}
            for job in self.jobs.values():
                counts[job.status] = counts.get(job.status, 0) + 1
            parts = []
            for lane in self.lanes:
                job = self.running.get(lane.index)
                if job is None:
                    parts.append(f"{lane}: idle")
                    continue
                minutes = (time.time() - job.started) / 60
                detail = ""
                if lane.current_log and lane.current_log.exists():
                    detail = parse_harness_progress(tail_text(lane.current_log)) or ""
                parts.append(f"{lane}: {job.name} {minutes:.0f}m {detail}".rstrip())
        elapsed = time.monotonic() - self.start
        left = (self.deadline - time.monotonic()) / 3600
        disk = shutil.disk_usage(self.ctx.work if self.ctx.work.exists() else "/")
        gpu = gpu_summary()
        return (f"HEARTBEAT {elapsed / 3600:.2f} h elapsed, {left:.2f} h to deadline | "
                f"done {counts.get('done', 0)}/{len(self.jobs)} running {counts.get('running', 0)} "
                f"failed {counts.get('failed', 0)} skipped {counts.get('skipped', 0)} | "
                f"scratch free {disk.free / 2 ** 30:.0f} GiB {gpu}\n    " + "\n    ".join(parts))

    def write_progress(self) -> None:
        with self.lock:
            data = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_h": round((time.monotonic() - self.start) / 3600, 3),
                    "jobs": {job.name: {"status": job.status, "lane": job.lane, "error": job.error}
                             for job in self.jobs.values()}}
        pipeline.write_json(self.ctx.results / "progress.json", data)

    def run(self) -> None:
        beat = threading.Thread(target = self.heartbeat, daemon = True)
        beat.start()
        self.ctx.log(self.status_line())
        threads = [threading.Thread(target = self.worker, args = (lane,), daemon = True) for lane in self.lanes]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.stop_heartbeat.set()
        self.write_progress()


def tail_text(path: Path, size: int = 4000) -> str:
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        length = handle.tell()
        handle.seek(max(0, length - size))
        return handle.read().decode("utf-8", errors = "replace")


def gpu_summary() -> str:
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output = True, text = True,
                                timeout = 10).stdout
    except Exception:
        return ""
    cells = []
    for line in output.strip().splitlines():
        index, utilization, memory = [part.strip() for part in line.split(",")]
        cells.append(f"gpu{index} {utilization}% {int(memory) / 1024:.1f}GiB")
    return "| " + " ".join(cells) if cells else ""


def count_gpus() -> int:
    try:
        output = subprocess.run(["nvidia-smi", "-L"], capture_output = True, text = True, timeout = 20).stdout
        return sum(1 for line in output.splitlines() if line.startswith("GPU "))
    except Exception:
        return 0


def resume_from(settings: config.Settings) -> None:
    """Copy results and artifacts of an earlier run (Kaggle: its output, added as input)."""
    source = settings.resume_dir
    if not source or not source.exists():
        return
    candidates = [source, source / "quant_out"]
    root = next((path for path in candidates if (path / "results" / "quant").is_dir()), None)
    if root is None:
        print(f"RESUME_DIR {source} has no results/quant folder, starting fresh", flush = True)
        return
    for folder in ("results", "artifacts"):
        shutil.copytree(root / folder, settings.out_dir / folder, dirs_exist_ok = True)
    for model in (root / "models").glob("*.gguf"):
        destination = settings.work_dir / "models" / model.name
        destination.parent.mkdir(parents = True, exist_ok = True)
        if not destination.exists():
            shutil.copy(model, destination)
    print(f"resumed from {root}", flush = True)


def main() -> int:
    settings = config.Settings.from_env()
    if settings.smoke:
        settings.seeds = settings.seeds[:1]
    settings.out_dir.mkdir(parents = True, exist_ok = True)
    settings.work_dir.mkdir(parents = True, exist_ok = True)
    resume_from(settings)
    ctx = pipeline.Context(settings)
    if settings.mock:
        gpus = [None]
    else:
        gpu_count = count_gpus()
        if gpu_count == 0:
            print("No GPU found. In Kaggle: Settings > Accelerator > GPU T4 x2.", flush = True)
            return 1
        gpus = list(range(gpu_count))
    lanes = []
    for slot in range(settings.workers_per_gpu):
        for gpu in gpus:
            index = len(lanes)
            lanes.append(pipeline.Lane(index, gpu, 8100 + index))
    if not ctx.bfcl_root.is_dir():
        print(f"BFCL not found at {ctx.bfcl_root}; clone it first (see quant/README.md)", flush = True)
        return 1
    jobs = build_jobs(settings)
    pipeline.write_json(ctx.results / "run_settings.json",
                        {key: str(value) for key, value in settings.__dict__.items()})
    ctx.log(f"quantization study: {len(jobs)} jobs, {len(lanes)} lanes on {len(gpus)} GPU(s), "
            f"deadline {settings.deadline_hours} h, smoke={settings.smoke} mock={settings.mock}")
    scheduler = Scheduler(ctx, jobs, lanes)
    scheduler.run()
    try:
        ctx.log(f"pack: {pipeline.step_pack(ctx)}")
    except Exception as exc:
        ctx.log(f"pack failed: {exc}")
    try:
        from quant import summarize_quant
        summary_path = summarize_quant.write_summary(ctx.out)
        ctx.log(f"summary written to {summary_path}")
    except Exception:
        ctx.log("summary failed:\n" + traceback.format_exc())
    counts = {}
    for job in scheduler.jobs.values():
        counts[job.status] = counts.get(job.status, 0) + 1
    ctx.log(f"FINISHED {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
