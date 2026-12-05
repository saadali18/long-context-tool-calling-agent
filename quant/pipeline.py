"""Steps of the quantization study: build, models, traces, importance matrices, KL divergence,
sensitivity, mixed recipe and harness runs.

Every expensive prerequisite (llama.cpp build, BF16/F16 masters, quantized files, KL-divergence
base logits) is made on demand through `Context.ensure`, under a per-key lock, so a step can run
in any lane and a resumed run rebuilds only what is missing from scratch space.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config
from .parse_logs import parse_final_ppl, parse_imatrix_chunks, parse_kld, parse_quant_size
from .recipe import candidate_overrides, rank_candidates, recipe_options, select

LLAMA_TARGETS = ["llama-server", "llama-quantize", "llama-imatrix", "llama-perplexity", "llama-bench"]


class StepError(RuntimeError):
    pass


class Lane:
    """One worker: a GPU index (None in mock mode) and a server port."""

    def __init__(self, index: int, gpu: int | None, port: int):
        self.index = index
        self.gpu = gpu
        self.port = port
        self.current_log: Path | None = None

    def env(self) -> dict:
        environment = dict(os.environ)
        if self.gpu is not None:
            environment["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        return environment

    def __str__(self) -> str:
        return f"lane{self.index}(gpu{self.gpu})"


class Context:
    def __init__(self, settings: config.Settings):
        self.settings = settings
        self.repo = config.REPO_ROOT
        self.out = settings.out_dir
        self.results = self.out / "results" / "quant"
        self.artifacts = self.out / "artifacts"
        self.models_out = self.out / "models"
        self.logs = self.results / "logs"
        self.work = settings.work_dir
        self.models_work = self.work / "models"
        self.llama_dir = self.work / "llama.cpp"
        self.bin_dir = self.llama_dir / "build-cuda" / "bin"
        self.bfcl_root = self.repo / "third_party" / "gorilla" / "berkeley-function-call-leaderboard"
        for path in (self.results, self.artifacts, self.models_out, self.logs, self.models_work,
                     self.results / "kld", self.results / "harness", self.results / "sensitivity"):
            path.mkdir(parents = True, exist_ok = True)
        self._locks = {}
        self._locks_guard = threading.Lock()
        self.eval_sets = config.eval_sets(settings.smoke)
        self.print_lock = threading.Lock()
        # commands are cut off at this point so the notebook ends before Kaggle's 12 h limit
        self.hard_stop = time.monotonic() + settings.deadline_hours * 3600 + 40 * 60

    # ---------- helpers ----------
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self.print_lock:
            print(line, flush = True)
            with open(self.logs / "orchestrator.log", "a", encoding = "utf-8") as handle:
                handle.write(line + "\n")

    def lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            if key not in self._locks:
                self._locks[key] = threading.Lock()
            return self._locks[key]

    def tool(self, name: str) -> str:
        return str(self.bin_dir / name)

    def run(self, command: list, log_path: Path, lane: Lane | None = None, timeout: float | None = None,
            cwd: Path | None = None, extra_env: dict | None = None) -> str:
        """Run a command, write its output to log_path, raise StepError with the tail on failure."""
        log_path.parent.mkdir(parents = True, exist_ok = True)
        environment = lane.env() if lane else dict(os.environ)
        if extra_env:
            environment.update(extra_env)
        if lane:
            lane.current_log = log_path
        remaining = max(60, self.hard_stop - time.monotonic())
        timeout = min(timeout, remaining) if timeout else remaining
        with open(log_path, "a", encoding = "utf-8") as handle:
            handle.write(f"\n$ {' '.join(str(part) for part in command)}\n")
            handle.flush()
            try:
                completed = subprocess.run([str(part) for part in command], stdout = handle,
                                           stderr = subprocess.STDOUT, cwd = str(cwd or self.repo),
                                           env = environment, timeout = timeout)
            except subprocess.TimeoutExpired:
                raise StepError(f"{Path(str(command[0])).name} timed out after {timeout / 60:.0f} min; log {log_path}")
        text = log_path.read_text(encoding = "utf-8", errors = "replace")
        if completed.returncode != 0:
            tail = "\n".join(text.splitlines()[-25:])
            raise StepError(f"{Path(str(command[0])).name} exited {completed.returncode}; log {log_path}\n{tail}")
        return text

    # ---------- llama.cpp build ----------
    def ensure_build(self, lane: Lane | None = None) -> None:
        with self.lock("build"):
            if all((self.bin_dir / target).exists() for target in LLAMA_TARGETS):
                return
            if self.settings.mock:
                self._make_mock_bin()
                return
            build_log = self.logs / "build.log"
            if not (self.llama_dir / ".git").is_dir():
                self.llama_dir.parent.mkdir(parents = True, exist_ok = True)
                self.run(["git", "clone", "--filter=blob:none", config.LLAMA_REPO, self.llama_dir], build_log)
            self.run(["git", "-C", self.llama_dir, "checkout", "-q", config.LLAMA_COMMIT], build_log)
            cached = self._cached_build_archive()
            if cached:
                self.log(f"build: using cached binaries {cached}")
                self.bin_dir.mkdir(parents = True, exist_ok = True)
                with tarfile.open(cached) as archive:
                    archive.extractall(self.bin_dir)
                if all((self.bin_dir / target).exists() for target in LLAMA_TARGETS):
                    self._record_build_info()
                    return
            arch = self._cuda_arch()
            self.log(f"build: compiling llama.cpp {config.LLAMA_COMMIT[:9]} for CUDA arch {arch} (20 to 40 min)")
            build_env = {}
            if shutil.which("nvcc") is None and Path("/usr/local/cuda/bin/nvcc").exists():
                build_env["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
                build_env["CUDACXX"] = "/usr/local/cuda/bin/nvcc"
            self.run(["cmake", "--version"], build_log)
            self.run(["nvcc", "--version"], build_log, extra_env = build_env)
            fa_pairs = ",".join(config.FA_KV_PAIRS)
            self.run(["cmake", "-S", self.llama_dir, "-B", self.llama_dir / "build-cuda", "-DGGML_CUDA=ON",
                      f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DGGML_CUDA_FA_QUANTS={fa_pairs}",
                      "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                      "-DLLAMA_OPENSSL=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
                      # Kaggle's CUDA 13 image has no libcuda for CMake to link (CUDA::cuda_driver missing);
                      # without VMM ggml uses its plain memory pool, same kernels and results
                      "-DGGML_CUDA_NO_VMM=ON"], build_log, extra_env = build_env)
            jobs = str(os.cpu_count() or 4)
            self.run(["cmake", "--build", self.llama_dir / "build-cuda", "--config", "Release", "-j", jobs,
                      "--target", *LLAMA_TARGETS], build_log, extra_env = build_env)
            self._record_build_info()
            archive_path = self.artifacts / "llama_build_bin.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                for item in self.bin_dir.iterdir():
                    if item.is_file() and (item.name.startswith("llama-") or ".so" in item.name):
                        archive.add(item, arcname = item.name)
            self.log(f"build: done, binaries cached in {archive_path}")

    def _cached_build_archive(self) -> Path | None:
        for root in (self.settings.resume_dir, self.out):
            if root:
                for candidate in (root / "artifacts" / "llama_build_bin.tar.gz", root / "llama_build_bin.tar.gz"):
                    if candidate.exists():
                        return candidate
        return None

    def _cuda_arch(self) -> str:
        try:
            output = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                    capture_output = True, text = True, timeout = 30).stdout
            caps = sorted({line.strip().replace(".", "") for line in output.splitlines() if line.strip()})
            if caps:
                return ";".join(caps)
        except Exception:
            pass
        return "75"

    def _record_build_info(self) -> None:
        version = subprocess.run([self.tool("llama-server"), "--version"], capture_output = True, text = True)
        info = {"commit": config.LLAMA_COMMIT, "version": (version.stdout + version.stderr).strip()[-400:],
                "fa_kv_pairs": config.FA_KV_PAIRS, "cuda_arch": self._cuda_arch() if not self.settings.mock else None}
        (self.artifacts / "llama_build_info.json").write_text(json.dumps(info, indent = 2))

    def _make_mock_bin(self) -> None:
        self.bin_dir.mkdir(parents = True, exist_ok = True)
        fake = self.repo / "quant" / "tests" / "fake_llama.py"
        for target in LLAMA_TARGETS:
            script = self.bin_dir / target
            script.write_text(f"#!/bin/sh\nexec {sys.executable} {fake} {target} \"$@\"\n")
            script.chmod(0o755)

    # ---------- models ----------
    def master_path(self, prefix: str, outtype: str) -> Path:
        return self.models_work / f"{prefix}-{outtype}.gguf"

    def ensure_master(self, prefix: str = config.PREFIX_1P7B, outtypes: tuple = ("bf16", "f16"),
                      lane: Lane | None = None) -> None:
        with self.lock(f"master-{prefix}"):
            missing = [outtype for outtype in outtypes if not self.master_path(prefix, outtype).exists()]
            if not missing:
                return
            self.ensure_build(lane)
            if self.settings.mock:
                for outtype in missing:
                    self.master_path(prefix, outtype).write_bytes(b"GGUF-mock-" + outtype.encode() * 1000)
                return
            hf_id = config.HF_MODEL_1P7B if prefix == config.PREFIX_1P7B else config.HF_MODEL_4B
            hf_dir = self.work / "hf" / hf_id.split("/")[-1]
            if not (hf_dir / ".download_complete").exists():
                self.log(f"models: downloading {hf_id}")
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id = hf_id, local_dir = str(hf_dir))
                (hf_dir / ".download_complete").write_text(hf_id)
            for outtype in missing:
                target = self.master_path(prefix, outtype)
                self.log(f"models: converting {hf_id} -> {target.name}")
                self._convert(hf_dir, outtype, target)
            with open(self.artifacts / "models_sha256.txt", "a", encoding = "utf-8") as handle:
                for outtype in missing:
                    handle.write(f"{sha256(self.master_path(prefix, outtype))}  {prefix}-{outtype}.gguf\n")
            # the original weights are not needed after conversion (LoRA keeps its own copy)
            shutil.rmtree(hf_dir, ignore_errors = True)

    def _convert(self, hf_dir: Path, outtype: str, target: Path) -> None:
        log_path = self.logs / f"convert_{target.stem}.log"
        partial = target.with_name(target.stem + ".partial.gguf")
        command = [sys.executable, self.llama_dir / "convert_hf_to_gguf.py", hf_dir, "--outtype", outtype,
                   "--outfile", partial]
        for _ in range(5):
            try:
                self.run(command, log_path)
                partial.replace(target)
                return
            except StepError as error:
                match = re.search(r"No module named '([\w.]+)'", str(error))
                if not match:
                    raise
                module = match.group(1).split(".")[0]
                package = {"google": "protobuf", "mistral_common": "mistral-common", "sentencepiece": "sentencepiece",
                           "safetensors": "safetensors"}.get(module, module)
                self.log(f"models: installing missing Python module {package}")
                self.run([sys.executable, "-m", "pip", "install", "-q", package], log_path)
        raise StepError(f"conversion to {outtype} failed, see {log_path}")

    def imatrix_path(self, variant: str, prefix: str = config.PREFIX_1P7B) -> Path | None:
        if variant == "none":
            return None
        name = f"imatrix_{variant}.gguf" if prefix == config.PREFIX_1P7B else f"imatrix_{variant}_{prefix}.gguf"
        return self.artifacts / name

    def model_path(self, key: str) -> Path:
        """Path of a model key: f16, <format>-<imatrix variant>, mixed, 4b-<format>-<variant>."""
        if key == "f16":
            return self.master_path(config.PREFIX_1P7B, "f16")
        if key == "mixed":
            return self.models_work / f"{config.PREFIX_1P7B}-mixed.gguf"
        if key.startswith("4b-"):
            return self.models_work / f"{config.PREFIX_4B}-{key[3:]}.gguf"
        return self.models_work / f"{config.PREFIX_1P7B}-{key}.gguf"

    def ensure_model(self, key: str, lane: Lane | None = None) -> Path:
        """Make a quantized file if it is missing (quantization is deterministic and cheap)."""
        path = self.model_path(key)
        with self.lock(f"model-{key}"):
            if path.exists():
                return path
            if key == "f16":
                self.ensure_master(lane = lane)
                return path
            if key == "mixed":
                recipe_file = self.artifacts / "recipe_mixed.json"
                if not recipe_file.exists():
                    raise StepError("mixed model requested before the recipe exists")
                recipe = json.loads(recipe_file.read_text())
                self.quantize(recipe["base_format"], recipe["imatrix"], path, recipe["options"], lane)
                return path
            prefix = config.PREFIX_4B if key.startswith("4b-") else config.PREFIX_1P7B
            body = key[3:] if key.startswith("4b-") else key
            format_name, variant = body.rsplit("-", 1)
            self.quantize(format_name.upper(), variant, path, None, lane, prefix = prefix)
            return path

    def quantize(self, format_name: str, variant: str, target: Path, options: dict | None, lane: Lane | None,
                 prefix: str = config.PREFIX_1P7B) -> dict:
        self.ensure_master(prefix, ("bf16",) if prefix != config.PREFIX_1P7B else ("bf16", "f16"), lane)
        command = [self.tool("llama-quantize")]
        imatrix = self.imatrix_path(variant, prefix)
        if imatrix is not None:
            if not imatrix.exists():
                raise StepError(f"importance matrix {imatrix.name} is missing")
            command.extend(["--imatrix", imatrix])
        if options:
            if options.get("patterns"):
                for pattern in options["patterns"]:
                    command.extend(["--tensor-type", pattern])
            if options.get("token_embedding_type"):
                command.extend(["--token-embedding-type", options["token_embedding_type"]])
        # write to a temporary name so an interrupted run never leaves a file that looks finished
        partial = target.with_name(target.stem + ".partial.gguf")
        command.extend([self.master_path(prefix, "bf16"), partial, format_name, str(os.cpu_count() or 4)])
        log_path = self.logs / "quantize" / f"{target.stem}.log"
        if log_path.exists():
            log_path.unlink()
        text = self.run(command, log_path, lane, timeout = 45 * 60)
        partial.replace(target)
        size_mib, bpw = parse_quant_size(text)
        info = {"file": target.name, "format": format_name, "imatrix": variant, "options": options,
                "size_mib": size_mib, "bpw": bpw, "bytes": target.stat().st_size}
        (self.results / "models").mkdir(exist_ok = True)
        (self.results / "models" / f"{target.stem}.json").write_text(json.dumps(info, indent = 2))
        return info

    # ---------- texts ----------
    def text_path(self, name: str) -> Path:
        return {"calib_traces": self.artifacts / "calib_traces.txt", "eval_traces": self.artifacts / "eval_traces.txt",
                "calib_generic": self.artifacts / "calib_generic.txt", "eval_wiki": self.artifacts / "eval_wiki.txt"}[name]

    def eval_text(self, set_name: str) -> Path:
        return self.text_path("eval_wiki") if set_name == "wiki_eval" else self.text_path("eval_traces")

    def ensure_kld_base(self, set_name: str, lane: Lane) -> Path:
        """F16 reference logits for one evaluation text (the deployed model before this step)."""
        eval_set = self.eval_sets[set_name]
        base = self.work / "kld_base" / f"{set_name}.kld"
        with self.lock(f"kld-base-{set_name}"):
            if base.exists():
                return base
            base.parent.mkdir(parents = True, exist_ok = True)
            model = self.ensure_model("f16", lane)
            log_path = self.logs / "kld" / f"base_{set_name}.log"
            partial = base.with_name(base.stem + ".partial.kld")
            text = self.run(self._perplexity_command(model, set_name) + ["--kl-divergence-base", partial],
                            log_path, lane)
            partial.replace(base)
            info = {"set": set_name, "ctx": eval_set.ctx, "chunks": eval_set.chunks, "ppl_f16": parse_final_ppl(text),
                    "text_sha256": sha256(self.eval_text(set_name))}
            (self.results / "kld" / f"base_{set_name}.json").write_text(json.dumps(info, indent = 2))
            return base

    def _perplexity_command(self, model: Path, set_name: str, cache_type_k: str = "f16",
                            cache_type_v: str = "f16") -> list:
        eval_set = self.eval_sets[set_name]
        return [self.tool("llama-perplexity"), "-m", model, "-f", self.eval_text(set_name), "-c", str(eval_set.ctx),
                "-b", str(min(eval_set.ctx, 2048)), "--chunks", str(eval_set.chunks), "-ngl", "99", "-fa", "on",
                "-ctk", cache_type_k, "-ctv", cache_type_v]

    def kld(self, model: Path, set_name: str, lane: Lane, tag: str, cache_type_k: str = "f16",
            cache_type_v: str = "f16") -> dict:
        self.ensure_build(lane)
        base = self.ensure_kld_base(set_name, lane)
        log_path = self.logs / "kld" / f"{tag}_{set_name}.log"
        if log_path.exists():
            log_path.unlink()
        text = self.run(self._perplexity_command(model, set_name, cache_type_k, cache_type_v)
                        + ["--kl-divergence-base", base, "--kl-divergence"], log_path, lane)
        result = parse_kld(text)
        if "kld_mean" not in result:
            raise StepError(f"no KL divergence in {log_path}")
        return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent = 2, default = str))
    temporary.replace(path)


# ======================================================================================
# Server handling
# ======================================================================================

class Server:
    """llama-server for one lane, stopped on exit."""

    def __init__(self, ctx: Context, lane: Lane, model: Path, log_path: Path, ctx_tokens: int = 16384,
                 cache_type_k: str = "f16", cache_type_v: str = "f16"):
        self.ctx = ctx
        self.lane = lane
        self.url = f"http://127.0.0.1:{lane.port}"
        self.log_path = log_path
        if ctx.settings.mock:
            self.command = [sys.executable, ctx.repo / "quant" / "tests" / "mock_server_extra.py", "--bfcl-root", ctx.bfcl_root,
                            "--port", str(lane.port)]
        else:
            self.command = [ctx.tool("llama-server"), "-m", model, "-c", str(ctx_tokens), "-ngl", "99", "--jinja",
                            "-np", "1", "--host", "127.0.0.1", "--port", str(lane.port), "-fa", "on",
                            "-ctk", cache_type_k, "-ctv", cache_type_v, "-t", "2",
                            # host-RAM prompt cache defaults to 8 GiB per server; 4 servers on a 31 GiB
                            # Kaggle VM ran out of memory and the kernel killed them (exit -9). The slot's
                            # own KV cache still serves prefix reuse, so outputs do not change.
                            "--cache-ram", "2048"]
        self.process = None

    def __enter__(self) -> "Server":
        # a resumed run copies GGUF files but not the binaries, so a job can reach this point first
        self.ctx.ensure_build(self.lane)
        self.log_path.parent.mkdir(parents = True, exist_ok = True)
        handle = open(self.log_path, "w", encoding = "utf-8")
        handle.write("$ " + " ".join(str(part) for part in self.command) + "\n")
        handle.flush()
        self.process = subprocess.Popen([str(part) for part in self.command], stdout = handle,
                                        stderr = subprocess.STDOUT, env = self.lane.env(), cwd = str(self.ctx.repo))
        deadline = time.monotonic() + 900
        health = "/health" if not self.ctx.settings.mock else "/props"
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = "\n".join(self.log_path.read_text(errors = "replace").splitlines()[-20:])
                raise StepError(f"llama-server exited {self.process.returncode}\n{tail}")
            try:
                with urllib.request.urlopen(self.url + health, timeout = 5) as response:
                    if response.status == 200:
                        return self
            except urllib.error.HTTPError as error:
                if self.ctx.settings.mock and error.code in (404, 501):
                    return self
            except Exception:
                pass
            time.sleep(1)
        raise StepError("llama-server did not become ready in 15 min")

    def died(self) -> int | None:
        """Exit code if the server stopped on its own (negative = killed by that signal)."""
        return self.process.poll() if self.process else None

    def __exit__(self, *exc) -> None:
        code = self.died()
        if code is not None:
            # the first run lost five seeds to servers that vanished without a log line; keep how they ended
            with open(self.log_path, "a", encoding = "utf-8") as handle:
                handle.write(f"\n[quant] llama-server exited on its own with code {code}\n")
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout = 30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


# ======================================================================================
# Steps
# ======================================================================================

def step_build(ctx: Context, lane: Lane) -> dict:
    ctx.ensure_build(lane)
    return json.loads((ctx.artifacts / "llama_build_info.json").read_text()) if (
        ctx.artifacts / "llama_build_info.json").exists() else {}


def step_masters(ctx: Context, lane: Lane) -> dict:
    ctx.ensure_master(lane = lane)
    return {outtype: ctx.master_path(config.PREFIX_1P7B, outtype).stat().st_size for outtype in ("bf16", "f16")}


def step_wiki(ctx: Context, lane: Lane) -> dict:
    """Generic calibration text (WikiText-2 train) and a generic evaluation text (WikiText-2 test)."""
    calib, evaluation = ctx.text_path("calib_generic"), ctx.text_path("eval_wiki")
    if calib.exists() and evaluation.exists():
        return {"calib_chars": len(calib.read_text(encoding = "utf-8"))}
    if ctx.settings.mock:
        words = " ".join(f"word{index % 97} the of and history river city" for index in range(20000))
        calib.write_text(words, encoding = "utf-8")
        evaluation.write_text(words[::-1], encoding = "utf-8")
        return {"mock": True}
    import pandas
    from huggingface_hub import hf_hub_download
    texts = {}
    for split in ("train", "test"):
        parquet = hf_hub_download(repo_id = "Salesforce/wikitext", repo_type = "dataset",
                                  filename = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
        frame = pandas.read_parquet(parquet)
        texts[split] = "".join(line for line in frame["text"].tolist() if line.strip())
    calib.write_text(texts["train"][:2000000], encoding = "utf-8")
    evaluation.write_text(texts["test"], encoding = "utf-8")
    return {"source": "Salesforce/wikitext wikitext-2-raw-v1", "calib_chars": min(len(texts["train"]), 2000000),
            "eval_chars": len(texts["test"])}


def step_traces(ctx: Context, lane: Lane) -> dict:
    """F16 sessions on the trace split (never the test split), recorded in full, then rendered
    into calibration and evaluation text with the model's own chat template."""
    run_dir = ctx.results / "trace_run_f16"
    transcripts = run_dir / "transcripts.jsonl"
    model = ctx.ensure_model("f16", lane)
    with Server(ctx, lane, model, ctx.logs / "server_traces.log"):
        if not (run_dir / "sessions.jsonl").exists() or not transcripts.exists():
            if run_dir.exists():
                shutil.rmtree(run_dir)
            command = [sys.executable, "-m", "quant.record_traces", "--bfcl-root", ctx.bfcl_root,
                       "--split", config.SPLIT_FILE, "--which", "trace", "--extra-tasks", config.LONG_TASKS_FILE,
                       "--server-url", f"http://127.0.0.1:{lane.port}", "--thinking", "on", "--seed", "0",
                       "--no-score", "--out", run_dir]
            if ctx.settings.cache_prompt:
                command.append("--cache-prompt")
            if ctx.settings.smoke:
                command.extend(["--limit", "3", "--max-turns", "2"])
            ctx.run(command, ctx.logs / "trace_run.log", lane)
        corpus_command = [sys.executable, "-m", "quant.build_corpus", transcripts, "--bfcl-root", ctx.bfcl_root,
                          "--extra-tasks", config.LONG_TASKS_FILE, "--split", config.SPLIT_FILE,
                          "--server-url", f"http://127.0.0.1:{lane.port}",
                          "--eval-tasks", str(1 if ctx.settings.smoke else ctx.settings.trace_eval_tasks),
                          "--out", ctx.artifacts]
        ctx.run(corpus_command, ctx.logs / "build_corpus.log", lane)
    shutil.copy(transcripts, ctx.artifacts / "trace_transcripts.jsonl")
    return json.loads((ctx.artifacts / "corpus_stats.json").read_text())


def step_imatrix(ctx: Context, lane: Lane, variant: str, prefix: str = config.PREFIX_1P7B) -> dict:
    """Importance matrix on the F16 model (4B: on its Q8_0 file, which fits the T4)."""
    target = ctx.imatrix_path(variant, prefix)
    meta_path = target.with_suffix(".json")
    if target.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())
    if prefix == config.PREFIX_1P7B:
        model = ctx.ensure_model("f16", lane)
    else:
        model = ctx.ensure_model("4b-q8_0-none", lane)
    calib = ctx.text_path("calib_traces" if variant == "traces" else "calib_generic")
    chunks = 4 if ctx.settings.smoke else 400
    if variant == "generic":
        # same number of 512-token chunks as the trace matrix, so only the text differs
        traces_meta = ctx.imatrix_path("traces", prefix).with_suffix(".json")
        if traces_meta.exists():
            chunks = json.loads(traces_meta.read_text()).get("chunks") or chunks
    command = [ctx.tool("llama-imatrix"), "-m", model, "-f", calib, "-o", target, "-ngl", "99", "-c", "512",
               "-b", "512", "--chunks", str(chunks), "--parse-special", "--no-ppl"]
    log_path = ctx.logs / f"imatrix_{variant}_{prefix}.log"
    text = ctx.run(command, log_path, lane)
    meta = {"variant": variant, "model": model.name, "calib_file": calib.name, "calib_sha256": sha256(calib),
            "chunks": parse_imatrix_chunks(text) or chunks, "ctx": 512}
    meta["tokens"] = meta["chunks"] * 512
    write_json(meta_path, meta)
    return meta


def step_sweep(ctx: Context, lane: Lane, format_name: str, variant: str, keep: bool) -> dict:
    """One weight format: size, KL divergence against F16 on trace and generic text."""
    key = f"{format_name.lower()}-{variant}"
    out_file = ctx.results / "kld" / f"{key}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    model = ctx.ensure_model(key, lane)
    info_file = ctx.results / "models" / f"{model.stem}.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    result = {"key": key, "format": format_name, "imatrix": variant, "size_mib": info.get("size_mib"),
              "bpw": info.get("bpw"), "bytes": model.stat().st_size}
    for set_name in ("trace_eval", "wiki_eval"):
        result[set_name] = ctx.kld(model, set_name, lane, key)
    write_json(out_file, result)
    if not keep:
        model.unlink(missing_ok = True)
    return result


def step_kv_kld(ctx: Context, lane: Lane, weights_key: str, cache_type_k: str, cache_type_v: str) -> dict:
    """KV-cache type at long context (8k), alone (F16 weights) and with the quantized weights."""
    tag = f"{weights_key}__kv-{cache_type_k}-{cache_type_v}"
    out_file = ctx.results / "kld" / f"kv_{tag}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    model = ctx.ensure_model(weights_key, lane)
    result = {"weights": weights_key, "cache_type_k": cache_type_k, "cache_type_v": cache_type_v,
              "kv_bytes_per_token": config.kv_bytes_per_token(config.PREFIX_1P7B, cache_type_k, cache_type_v),
              "trace_long": ctx.kld(model, "trace_long", lane, tag, cache_type_k, cache_type_v)}
    write_json(out_file, result)
    return result


def best_imatrix(ctx: Context, format_name: str = "Q4_K_M") -> str:
    """The importance matrix with the lower KL divergence on held-out traces at format_name."""
    scores = {}
    for variant in ("generic", "traces"):
        path = ctx.results / "kld" / f"{format_name.lower()}-{variant}.json"
        if path.exists():
            scores[variant] = json.loads(path.read_text())["trace_eval"]["kld_mean"]
    if not scores:
        raise StepError(f"no {format_name} sweep results to choose an importance matrix")
    return min(scores, key = scores.get)


def sensitivity_candidates(smoke: bool) -> list:
    if smoke:
        return ["attn_v", "layer_0"]
    layers = config.ARCH[config.PREFIX_1P7B]["layers"]
    return config.SENSITIVITY_TENSOR_TYPES + ["token_embd"] + [f"layer_{index}" for index in range(layers)]


def step_sensitivity(ctx: Context, lane: Lane, candidate: str) -> dict:
    """Base Q4_K_M with one tensor group raised to Q8_0: KL drop and bytes added."""
    out_file = ctx.results / "sensitivity" / f"{candidate}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    variant = best_imatrix(ctx)
    options = candidate_overrides(candidate, config.SENSITIVITY_TYPE)
    target = ctx.models_work / f"{config.PREFIX_1P7B}-sens-{candidate}.gguf"
    info = ctx.quantize("Q4_K_M", variant, target, options, lane)
    result = {"candidate": candidate, "base": f"q4_k_m-{variant}", "upgrade_type": config.SENSITIVITY_TYPE,
              "options": options, "size_mib": info["size_mib"], "bytes": info["bytes"]}
    result.update(ctx.kld(target, "trace_eval", lane, f"sens_{candidate}"))
    write_json(out_file, result)
    target.unlink(missing_ok = True)
    return result


def step_recipe(ctx: Context, lane: Lane) -> dict:
    """Greedy mixed precision at the size of uniform Q5_K_M: is the bit allocation better?"""
    out_file = ctx.artifacts / "recipe_mixed.json"
    if out_file.exists() and ctx.model_path("mixed").exists():
        return json.loads(out_file.read_text())
    variant = best_imatrix(ctx)
    base = json.loads((ctx.results / "kld" / f"q4_k_m-{variant}.json").read_text())
    q5_path = ctx.results / "kld" / f"q5_k_m-{variant}.json"
    base_mib = base["size_mib"] or base["bytes"] / 2 ** 20
    if q5_path.exists():
        q5 = json.loads(q5_path.read_text())
        budget_total = q5["size_mib"] or q5["bytes"] / 2 ** 20
    else:
        budget_total = base_mib * 1.15
    measurements = {}
    for path in (ctx.results / "sensitivity").glob("*.json"):
        data = json.loads(path.read_text())
        measurements[data["candidate"]] = {"kld_mean": data.get("kld_mean"), "size_mib": data.get("size_mib")}
    ranked = rank_candidates(base["trace_eval"]["kld_mean"], base_mib, measurements)
    budget = budget_total - base_mib
    attempts = []
    chosen = select(ranked, budget)
    target = ctx.model_path("mixed")
    for _ in range(3):
        options = recipe_options(chosen, config.SENSITIVITY_TYPE)
        target.unlink(missing_ok = True)
        info = ctx.quantize("Q4_K_M", variant, target, options, lane)
        attempts.append({"chosen": list(chosen), "size_mib": info["size_mib"]})
        if (info["size_mib"] or 0) <= budget_total * 1.01 or len(chosen) <= 1:
            break
        chosen = chosen[:-1]
    recipe = {"base_format": "Q4_K_M", "imatrix": variant, "upgrade_type": config.SENSITIVITY_TYPE,
              "budget_total_mib": budget_total, "base_mib": base_mib, "chosen": chosen,
              "options": recipe_options(chosen, config.SENSITIVITY_TYPE), "ranking": ranked, "attempts": attempts}
    write_json(out_file, recipe)
    lines = list(recipe["options"]["patterns"])
    (ctx.artifacts / "recipe_mixed_tensor_types.txt").write_text("\n".join(lines) + "\n")
    result = {"key": "mixed", "format": "mixed", "imatrix": variant, "size_mib": attempts[-1]["size_mib"],
              "bytes": target.stat().st_size}
    for set_name in ("trace_eval", "wiki_eval"):
        result[set_name] = ctx.kld(target, set_name, lane, "mixed")
    write_json(ctx.results / "kld" / "mixed.json", result)
    return recipe


def step_harness(ctx: Context, lane: Lane, harness_config: config.HarnessConfig, seed: int,
                 attempts: int = 2) -> dict:
    """One seed of the test split (18 tasks) for one configuration.

    If llama-server dies during the run (the first Kaggle run lost 5 of 33 seeds this way: the
    harness got "Remote end closed connection" and the server log stopped mid-generation), the
    seed is run again from the start with a fresh server, so every seed is a complete, clean run."""
    run_dir = ctx.results / "harness" / f"{harness_config.name}_seed{seed}"
    if (run_dir / "bfcl_scores.json").exists():
        return json.loads((run_dir / "bfcl_scores.json").read_text())
    model = ctx.ensure_model(harness_config.model_key, lane)
    server_log = ctx.logs / "servers" / f"{harness_config.name}_seed{seed}.log"
    failures = []
    for attempt in range(1, attempts + 1):
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(run_dir.name + f".partial.{int(time.time())}"))
        if attempt > 1:
            ctx.log(f"retrying {harness_config.name} seed {seed} (attempt {attempt}): {failures[-1]}")
            server_log = ctx.logs / "servers" / f"{harness_config.name}_seed{seed}_attempt{attempt}.log"
        server = Server(ctx, lane, model, server_log, harness_config.ctx, harness_config.cache_type_k,
                        harness_config.cache_type_v)
        try:
            with server:
                command = [sys.executable, "-m", "harness.run", "--bfcl-root", ctx.bfcl_root,
                           "--split", config.SPLIT_FILE, "--which", "test", "--extra-tasks", config.LONG_TASKS_FILE,
                           "--thinking", "on", "--seed", str(seed), "--server-url", f"http://127.0.0.1:{lane.port}",
                           "--out", run_dir]
                if ctx.settings.cache_prompt:
                    command.append("--cache-prompt")
                if ctx.settings.smoke:
                    command.extend(["--limit", "2", "--max-turns", "1"])
                ctx.run(command, ctx.logs / "harness" / f"{harness_config.name}_seed{seed}.log", lane,
                        timeout = max(90, 4 * harness_config.est_minutes) * 60)
        except StepError as error:
            code = server.died()
            failures.append(f"server exit code {code}" if code is not None else str(error).splitlines()[0])
            if attempt == attempts:
                raise StepError(f"{harness_config.name} seed {seed} failed {attempts} times: {failures}")
            continue
        break
    shutil.copy(server_log, run_dir / "server.log")
    run_info = {"config": harness_config.__dict__, "model_file": model.name, "seed": seed,
                "cache_prompt": ctx.settings.cache_prompt, "host": "kaggle" if Path("/kaggle").exists() else "local",
                "llama_commit": config.LLAMA_COMMIT, "attempts": len(failures) + 1, "earlier_failures": failures}
    write_json(run_dir / "quant_run.json", run_info)
    scores = run_dir / "bfcl_scores.json"
    if not scores.exists():
        raise StepError(f"harness finished without {scores}")
    return json.loads(scores.read_text())


def step_masters_4b(ctx: Context, lane: Lane) -> dict:
    ctx.ensure_master(config.PREFIX_4B, ("bf16",), lane)
    path = ctx.ensure_model("4b-q8_0-none", lane)
    return {"q8_0_bytes": path.stat().st_size}


def step_pack(ctx: Context) -> dict:
    """Copy the files the Pi needs into the saved output, with checksums."""
    keep = ["q8_0-none", "q4_k_m-traces", "q4_k_m-generic", "q4_0-traces", "mixed"]
    if ctx.settings.run_4b:
        keep.append("4b-q4_k_m-traces")
    copied = []
    for key in keep:
        source = ctx.model_path(key)
        if source.exists():
            destination = ctx.models_out / source.name
            if not destination.exists():
                shutil.copy(source, destination)
            copied.append(f"{sha256(destination)}  {destination.name}")
    (ctx.models_out / "sha256.txt").write_text("\n".join(copied) + "\n")
    return {"models": copied}
