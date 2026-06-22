from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import webview


APP_NAME = "Remove AI Watermarks UI"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET_MODEL_ID = "xinsir/controlnet-canny-sdxl-1.0"
CUDA_TORCH_VERSION = "2.12.0+cu126"
CUDA_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", app_root()))
    return base / relative


def config_dir() -> Path:
    if os.name == "nt":
        root = Path(os.getenv("APPDATA") or Path.home() / "AppData" / "Roaming")
        return root / "RemoveAIWatermarksUI"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "RemoveAIWatermarksUI"
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "remove-ai-watermarks-ui"


def config_path() -> Path:
    return config_dir() / "config.json"


def is_repo(path: Path) -> bool:
    return (path / "pyproject.toml").exists() and (path / "src" / "remove_ai_watermarks" / "cli.py").exists()


def default_repo_path() -> str:
    candidates = [
        Path.cwd(),
        app_root(),
        app_root().parent,
        resource_path("."),
        resource_path(".").parent,
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if is_repo(resolved):
            return str(resolved)
    return str(Path.cwd().resolve())


def default_config() -> dict[str, Any]:
    repo = Path(default_repo_path())
    return {
        "repoPath": str(repo),
        "outputPath": str(repo / "output"),
        "hfToken": "",
        "mode": "visible",
        "recursive": False,
        "options": {
            "maxResolution": 1536,
            "humanize": 0.0,
            "pipeline": "sdxl",
            "device": "auto",
            "steps": 30,
            "speedPreset": "fast",
        },
    }


def load_config() -> dict[str, Any]:
    config = default_config()
    path = config_path()
    if not path.exists():
        return config
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return config

    if isinstance(saved, dict):
        config.update({k: v for k, v in saved.items() if k not in {"options", "repoPath"}})
        options = config.get("options", {})
        if isinstance(saved.get("options"), dict):
            options.update(saved["options"])
        config["options"] = options
    config["repoPath"] = default_repo_path()
    return config


def save_config(config: dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_hf_token(config: dict[str, Any] | None = None) -> str:
    if config:
        token = str(config.get("hfToken") or "").strip()
        if token:
            return token
    return (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip()


def as_path(value: str | None) -> Path | None:
    if not value:
        return None
    return Path(value).expanduser().resolve()


def file_info(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return {
        "path": str(path),
        "name": path.name,
        "folder": str(path.parent),
        "size": size,
        "extension": path.suffix.lower(),
    }


def hf_cache_root() -> Path:
    if cache := os.getenv("HUGGINGFACE_HUB_CACHE"):
        return Path(cache).expanduser()
    if home := os.getenv("HF_HOME"):
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_model_cache_dir(model_id: str) -> Path:
    return hf_cache_root() / ("models--" + model_id.replace("/", "--"))


def shlex_quote(value: str) -> str:
    if not value:
        return "''"
    safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-"
    if all(char in safe for char in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


@dataclass(frozen=True)
class CliRunner:
    command: list[str]
    env: dict[str, str]
    label: str


class AppAPI:
    def __init__(self) -> None:
        self._window: webview.Window | None = None
        self._job_thread: threading.Thread | None = None
        self._setup_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._current_process: subprocess.Popen[str] | None = None
        self._file_progress_floor: dict[int, float] = {}
        self._total_progress_floor = 0.0

    # ----- pywebview API -------------------------------------------------

    def get_initial_state(self) -> dict[str, Any]:
        config = self._normalize_config(load_config())
        return {
            "ok": True,
            "config": config,
            "repo": self.validate_repo(config["repoPath"]),
            "diagnostics": self.get_diagnostics(),
            "platform": platform.system(),
            "supportedExtensions": sorted(SUPPORTED_EXTENSIONS),
        }

    def save_config(self, config: dict[str, Any]) -> dict[str, Any]:
        cleaned = self._normalize_config(config)
        save_config(cleaned)
        return {"ok": True, "config": cleaned}

    def choose_output_folder(self) -> dict[str, Any]:
        folder = self._choose_folder_dialog()
        if folder is None:
            return {"ok": False, "cancelled": True}
        return {"ok": True, "path": folder}

    def choose_files(self) -> dict[str, Any]:
        if self._window is None:
            return {"ok": False, "error": "Window is not ready."}
        result = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=True,
            file_types=("Image files (*.png;*.jpg;*.jpeg;*.webp)", "All files (*.*)"),
        )
        if not result:
            return {"ok": False, "cancelled": True}
        paths = [Path(p).resolve() for p in result]
        images = [p for p in paths if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file()]
        skipped = len(paths) - len(images)
        return {"ok": True, "files": [file_info(p) for p in images], "skipped": skipped}

    def choose_input_folder(self, recursive: bool = False) -> dict[str, Any]:
        folder = self._choose_folder_dialog()
        if folder is None:
            return {"ok": False, "cancelled": True}
        files = self._scan_folder(Path(folder), bool(recursive))
        return {"ok": True, "folder": folder, "files": [file_info(p) for p in files], "count": len(files)}

    def validate_repo(self, repo_path: str | None = None) -> dict[str, Any]:
        repo = as_path(repo_path or default_repo_path())
        if repo is None or not repo.exists() or not repo.is_dir():
            return {"ok": False, "message": "Bundled repo not found."}

        missing: list[str] = []
        if not (repo / "pyproject.toml").exists():
            missing.append("pyproject.toml")
        if not (repo / "src" / "remove_ai_watermarks" / "cli.py").exists():
            missing.append("src/remove_ai_watermarks/cli.py")
        if missing:
            return {
                "ok": False,
                "message": "Bundled repo is incomplete.",
                "detail": "Missing: " + ", ".join(missing),
            }

        try:
            runner = self._resolve_cli(repo)
            version = self._run_version_probe(repo, runner)
        except RuntimeError as exc:
            return {"ok": False, "message": str(exc), "detail": self._repo_setup_hint(repo)}

        return {"ok": True, "message": f"CLI ready via {runner.label}", "detail": version, "runner": runner.label}

    def get_diagnostics(self) -> list[dict[str, Any]]:
        repo = Path(default_repo_path())
        checks: list[dict[str, Any]] = []

        repo_ok = is_repo(repo)
        checks.append(
            {
                "id": "repo",
                "title": "Bundled repo",
                "status": "ok" if repo_ok else "missing",
                "message": "Bundled remove-ai-watermarks files detected." if repo_ok else "Cannot find bundled remove-ai-watermarks files.",
                "action": None,
            }
        )

        uv = shutil.which("uv")
        cli = self.validate_repo(str(repo)) if repo_ok else {"ok": False, "message": "Repo missing."}
        checks.append(
            {
                "id": "cli",
                "title": "CLI environment",
                "status": "ok" if cli.get("ok") else "missing",
                "message": cli.get("detail") or cli.get("message") or "CLI is not ready.",
                "action": "setup-core" if uv and not cli.get("ok") else None,
                "actionLabel": "Install core deps" if uv and not cli.get("ok") else None,
            }
        )

        invisible = self._probe_invisible_available(repo)
        checks.append(
            {
                "id": "gpu",
                "title": "Invisible/GPU deps",
                "status": "ok" if invisible.get("ok") else "missing",
                "message": invisible.get("message"),
                "action": "setup-gpu" if uv and not invisible.get("ok") else None,
                "actionLabel": "Install GPU deps" if uv and not invisible.get("ok") else None,
            }
        )

        nvidia = self._has_nvidia_gpu()
        cuda = self._probe_torch_cuda(repo)
        if not nvidia:
            cuda_status = "warning"
            cuda_message = "No NVIDIA GPU detected. Invisible mode can still run on CPU, but it will be slow."
            cuda_action = None
        elif cuda.get("ok"):
            cuda_status = "ok"
            cuda_message = cuda.get("message")
            cuda_action = None
        else:
            cuda_status = "missing"
            cuda_message = cuda.get("message") or "NVIDIA GPU detected, but PyTorch CUDA is not ready."
            cuda_action = "setup-cuda-torch"
        checks.append(
            {
                "id": "cuda",
                "title": "CUDA torch",
                "status": cuda_status,
                "message": cuda_message,
                "action": cuda_action,
                "actionLabel": "Install CUDA torch" if cuda_action else None,
            }
        )

        models = self._model_cache_summary()
        checks.append(
            {
                "id": "models",
                "title": "Diffusion models",
                "status": "ok" if models["ok"] else "missing",
                "message": models["message"],
                "action": "download-models" if not models["ok"] else None,
                "actionLabel": "Download models" if not models["ok"] else None,
            }
        )

        if not resolve_hf_token(load_config()):
            checks.append(
                {
                    "id": "hf-token",
                    "title": "Hugging Face token",
                    "status": "warning",
                    "message": "No HF token set. Add one in the app to avoid slower/rate-limited model downloads.",
                    "action": None,
                }
            )
        else:
            checks.append(
                {
                    "id": "hf-token",
                    "title": "Hugging Face token",
                    "status": "ok",
                    "message": "HF token is saved for downloads in this app.",
                    "action": None,
                }
            )

        return checks

    def run_setup_action(self, action: str) -> dict[str, Any]:
        with self._lock:
            if self._job_thread and self._job_thread.is_alive():
                return {"ok": False, "error": "A processing job is running. Cancel it before setup."}
            if self._setup_thread and self._setup_thread.is_alive():
                return {"ok": False, "error": "A setup task is already running."}
            self._cancel_event.clear()
            self._setup_thread = threading.Thread(target=self._run_setup_action, args=(action,), daemon=True)
            self._setup_thread.start()
        return {"ok": True}

    def open_output_folder(self, output_path: str | None) -> dict[str, Any]:
        folder = as_path(output_path)
        if folder is None:
            return {"ok": False, "error": "Choose an output folder first."}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            return {"ok": False, "error": f"Cannot open output folder: {exc}"}
        return {"ok": True}

    def start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._setup_thread and self._setup_thread.is_alive():
                return {"ok": False, "error": "Setup is running. Wait for it to finish."}
            if self._job_thread and self._job_thread.is_alive():
                return {"ok": False, "error": "A job is already running. Cancel it before starting another one."}

            self._cancel_event.clear()
            self._job_thread = threading.Thread(target=self._run_job, args=(payload,), daemon=True)
            self._job_thread.start()
        return {"ok": True}

    def cancel_job(self) -> dict[str, Any]:
        self._cancel_event.set()
        self._emit("log", {"line": "Cancel requested from UI."})
        with self._lock:
            process = self._current_process
        if process and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
        return {"ok": True}

    # ----- setup ---------------------------------------------------------

    def _run_setup_action(self, action: str) -> None:
        repo = Path(default_repo_path())
        config = self._normalize_config(load_config())
        started = time.monotonic()
        self._emit("setup-started", {"action": action})
        self._emit("log", {"line": f"Setup action: {action}"})
        try:
            if action == "setup-core":
                self._require_uv()
                self._run_streaming_command([self._require_uv(), "sync", "--frozen"], repo, config)
            elif action == "setup-gpu":
                self._require_uv()
                self._run_streaming_command([self._require_uv(), "sync", "--frozen", "--extra", "gpu"], repo, config)
            elif action == "setup-cuda-torch":
                python = self._ensure_venv_python(repo)
                self._run_streaming_command([str(python), "-m", "ensurepip", "--upgrade"], repo, config)
                self._run_streaming_command(
                    [
                        str(python),
                        "-m",
                        "pip",
                        "install",
                        "--upgrade",
                        "--force-reinstall",
                        f"torch=={CUDA_TORCH_VERSION}",
                        "--index-url",
                        CUDA_TORCH_INDEX,
                    ],
                    repo,
                    config,
                )
            elif action == "download-models":
                python = self._ensure_venv_python(repo)
                hub_check = self._run_probe([str(python), "-c", "import huggingface_hub"], repo, timeout=30)
                if not hub_check.get("ok"):
                    self._emit("log", {"line": "huggingface_hub is missing; installing GPU deps first."})
                    self._run_streaming_command([self._require_uv(), "sync", "--frozen", "--extra", "gpu"], repo, config)
                    python = self._ensure_venv_python(repo)
                script = (
                    "from huggingface_hub import snapshot_download\n"
                    "downloads = [\n"
                    f"    ({SDXL_MODEL_ID!r}, [\n"
                    "        'model_index.json',\n"
                    "        'scheduler/scheduler_config.json',\n"
                    "        'text_encoder/config.json', 'text_encoder/model.safetensors',\n"
                    "        'text_encoder_2/config.json', 'text_encoder_2/model.safetensors',\n"
                    "        'tokenizer/*', 'tokenizer_2/*',\n"
                    "        'unet/config.json', 'unet/diffusion_pytorch_model.safetensors',\n"
                    "        'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',\n"
                    "    ]),\n"
                    f"    ({CONTROLNET_MODEL_ID!r}, ['config.json', 'diffusion_pytorch_model.safetensors']),\n"
                    "    ('madebyollin/sdxl-vae-fp16-fix', ['config.json', 'diffusion_pytorch_model.safetensors']),\n"
                    "]\n"
                    "for model, patterns in downloads:\n"
                    "    print(f'Downloading {model} ...', flush=True)\n"
                    "    snapshot_download(model, allow_patterns=patterns)\n"
                    "    print(f'Done {model}', flush=True)\n"
                )
                self._run_streaming_command([str(python), "-c", script], repo, config)
            else:
                raise RuntimeError(f"Unknown setup action: {action}")

            elapsed = time.monotonic() - started
            self._emit("log", {"line": f"Setup finished in {elapsed:.1f}s."})
            self._emit("setup-finished", {"ok": True, "diagnostics": self.get_diagnostics()})
        except Exception as exc:
            self._emit("log", {"line": f"SETUP ERROR: {exc}"})
            self._emit("setup-finished", {"ok": False, "error": str(exc), "diagnostics": self.get_diagnostics()})
        finally:
            with self._lock:
                self._current_process = None
            self._cancel_event.clear()

    def _run_streaming_command(self, command: list[str], cwd: Path, config: dict[str, Any] | None = None) -> None:
        self._emit("log", {"line": "$ " + self._format_command(command, cwd)})
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if token := resolve_hf_token(config):
            env["HF_TOKEN"] = token
            env["HUGGINGFACE_HUB_TOKEN"] = token
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        with self._lock:
            self._current_process = process
        try:
            assert process.stdout is not None
            for raw in process.stdout:
                self._emit("log", {"line": raw.rstrip("\n")})
                if self._cancel_event.is_set() and process.poll() is None:
                    process.terminate()
            returncode = process.wait()
        finally:
            with self._lock:
                if self._current_process is process:
                    self._current_process = None
        if self._cancel_event.is_set():
            raise RuntimeError("Setup cancelled.")
        if returncode != 0:
            raise RuntimeError(f"Command failed with exit code {returncode}.")

    def _ensure_venv_python(self, repo: Path) -> Path:
        python = self._venv_python(repo)
        if python.exists():
            return python
        uv = self._require_uv()
        self._emit("log", {"line": "No .venv found; installing core dependencies first."})
        self._run_streaming_command([uv, "sync", "--frozen"], repo, load_config())
        if not python.exists():
            raise RuntimeError("Core setup finished, but .venv python was not created.")
        return python

    # ----- job runner ----------------------------------------------------

    def _run_job(self, payload: dict[str, Any]) -> None:
        started = time.monotonic()
        self._emit("job-started", {})
        try:
            self._file_progress_floor = {}
            self._total_progress_floor = 0.0
            config = self._normalize_config(payload.get("config") or {})
            save_config(config)

            repo = Path(default_repo_path())
            output_dir = as_path(config.get("outputPath"))
            if output_dir is None:
                raise RuntimeError("Output path is empty.")
            output_dir.mkdir(parents=True, exist_ok=True)

            mode = str(payload.get("mode") or config.get("mode") or "visible").lower()
            if mode not in {"identify", "visible", "metadata", "invisible", "all"}:
                raise RuntimeError(f"Invalid mode: {mode}")

            files = self._payload_files(payload)
            if not files:
                raise RuntimeError("No input images selected.")

            repo_check = self.validate_repo(str(repo))
            if not repo_check.get("ok"):
                detail = repo_check.get("detail")
                message = repo_check.get("message", "Repo is not ready.")
                raise RuntimeError(f"{message}\n{detail}" if detail else str(message))

            runner = self._resolve_cli(repo)
            options = config.get("options") if isinstance(config.get("options"), dict) else {}
            self._emit(
                "log",
                {
                    "line": (
                        f"Runner: {runner.label}\n"
                        f"Output: {output_dir}\n"
                        f"Mode: {mode}\n"
                        f"Files: {len(files)}"
                    )
                },
            )
            if mode in {"invisible", "all"}:
                self._emit(
                    "log",
                    {
                        "line": (
                            "Note: invisible/all may download SDXL/ControlNet model weights on first run. "
                            "Use Setup checks -> Download models to do that before processing."
                        )
                    },
                )

            used_outputs: set[Path] = set()
            totals = {"success": 0, "partial": 0, "failed": 0, "cancelled": 0}
            self._emit("queue", {"files": [file_info(p) for p in files], "mode": mode})

            if self._should_use_fast_batch(mode, files):
                totals = self._process_fast_batch(
                    repo=repo,
                    runner=runner,
                    files=files,
                    output_dir=output_dir,
                    mode=mode,
                    options=options,
                    used_outputs=used_outputs,
                )
            else:
                for index, source in enumerate(files):
                    if self._cancel_event.is_set():
                        totals["cancelled"] += len(files) - index
                        break

                    output = self._output_path(source, output_dir, mode, used_outputs)
                    used_outputs.add(output)
                    self._emit(
                        "file-status",
                        {"index": index, "status": "running", "message": "Running", "output": str(output)},
                    )
                    self._emit_file_progress(index, len(files), 0.0, f"Starting {source.name}")

                    status, message, returncode = self._process_one(
                        repo=repo,
                        runner=runner,
                        source=source,
                        output=output,
                        mode=mode,
                        options=options,
                        index=index,
                        total=len(files),
                    )
                    totals[status] = totals.get(status, 0) + 1
                    self._emit(
                        "file-status",
                        {
                            "index": index,
                            "status": status,
                            "message": message,
                            "output": str(output),
                            "returncode": returncode,
                        },
                    )
                    self._emit_file_progress(index, len(files), 100.0, message)
                    self._emit(
                        "progress",
                        {
                            "index": index,
                            "done": index + 1,
                            "total": len(files),
                            "totalPercent": round(((index + 1) / max(1, len(files))) * 100.0, 1),
                            "filePercent": 100.0,
                            "totals": totals,
                            "phase": message,
                        },
                    )

            elapsed = time.monotonic() - started
            if not self._cancel_event.is_set():
                self._emit(
                    "progress",
                    {
                        "done": len(files),
                        "total": len(files),
                        "totalPercent": 100.0,
                        "phase": "Finished",
                    },
                )
            if self._cancel_event.is_set():
                self._emit("log", {"line": f"Job cancelled after {elapsed:.1f}s."})
            else:
                self._emit("log", {"line": f"Finished in {elapsed:.1f}s."})
            self._emit("job-finished", {"elapsed": elapsed, "totals": totals, "cancelled": self._cancel_event.is_set()})
        except Exception as exc:
            self._emit("job-error", {"message": str(exc)})
        finally:
            with self._lock:
                self._current_process = None
            self._cancel_event.clear()

    def _should_use_fast_batch(self, mode: str, files: list[Path]) -> bool:
        return mode in {"invisible", "all"} and len(files) > 1

    def _process_one(
        self,
        repo: Path,
        runner: CliRunner,
        source: Path,
        output: Path,
        mode: str,
        options: dict[str, Any],
        index: int,
        total: int,
    ) -> tuple[str, str, int | None]:
        command = self._build_command(runner.command, source, output, mode, options)
        self._emit("log", {"line": "\n$ " + self._format_command(command, repo)})

        try:
            if output.exists():
                output.unlink()
                self._emit("log", {"line": f"Removed old output before processing: {output}"})
        except Exception as exc:
            return "failed", f"Cannot remove existing output before processing: {exc}", None

        lines: list[str] = []
        try:
            process = subprocess.Popen(
                command,
                cwd=str(repo),
                env=runner.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except FileNotFoundError as exc:
            return "failed", f"CLI runner not found: {exc}", None
        except Exception as exc:
            return "failed", f"Cannot start CLI: {exc}", None

        with self._lock:
            self._current_process = process

        try:
            assert process.stdout is not None
            for raw in process.stdout:
                line = raw.rstrip("\n")
                lines.append(raw)
                self._emit("log", {"line": line})
                if progress := self._progress_from_line(mode, line):
                    file_percent, phase = progress
                    self._emit_file_progress(index, total, file_percent, phase)
                if self._cancel_event.is_set() and process.poll() is None:
                    process.terminate()
            returncode = process.wait()
        finally:
            with self._lock:
                if self._current_process is process:
                    self._current_process = None

        text = "".join(lines)
        if self._cancel_event.is_set():
            return "cancelled", "Cancelled", returncode

        if mode == "identify" and returncode == 0:
            try:
                output.write_text(text, encoding="utf-8")
            except Exception as exc:
                return "failed", f"Identify finished but report could not be written: {exc}", returncode
            return "success", "Report saved", returncode

        if returncode == 0:
            if mode != "identify" and not output.exists():
                return "failed", "CLI returned success but output file was not found.", returncode
            return "success", "Done", returncode

        if mode == "visible" and returncode == 2:
            return "failed", "No registered visible watermark was detected. Try all mode or erase --region.", returncode

        if mode == "all" and output.exists() and "invisible (SynthID) watermark was NOT removed" in text:
            return "partial", "Output exists, but invisible/SynthID removal was skipped because GPU deps are missing.", returncode

        return "failed", self._failure_hint(mode, text, returncode), returncode

    def _process_fast_batch(
        self,
        repo: Path,
        runner: CliRunner,
        files: list[Path],
        output_dir: Path,
        mode: str,
        options: dict[str, Any],
        used_outputs: set[Path],
    ) -> dict[str, int]:
        total = len(files)
        totals = {"success": 0, "partial": 0, "failed": 0, "cancelled": 0}
        staged: list[tuple[int, Path, Path, Path]] = []
        stage_to_index: dict[str, int] = {}
        output_by_index: dict[int, Path] = {}
        stage_root = Path(tempfile.mkdtemp(prefix=".raiw-ui-batch-", dir=str(output_dir)))
        stage_in = stage_root / "input"
        stage_out = stage_root / "output"
        stage_in.mkdir(parents=True, exist_ok=True)
        stage_out.mkdir(parents=True, exist_ok=True)

        self._emit(
            "log",
            {
                "line": (
                    "Fast GPU batch enabled: one CLI batch process will keep the diffusion "
                    "model loaded for all selected images."
                )
            },
        )

        try:
            for index, source in enumerate(files):
                output = self._output_path(source, output_dir, mode, used_outputs)
                used_outputs.add(output)
                output_by_index[index] = output
                stage_name = self._stage_file_name(index, source)
                stage_source = stage_in / stage_name
                stage_output = stage_out / stage_name
                try:
                    self._stage_input_file(source, stage_source)
                except Exception as exc:
                    totals["failed"] += 1
                    self._emit(
                        "file-status",
                        {
                            "index": index,
                            "status": "failed",
                            "message": f"Cannot stage input for fast batch: {exc}",
                            "output": str(output),
                        },
                    )
                    continue

                staged.append((index, stage_source, stage_output, output))
                stage_to_index[stage_name] = index
                self._emit(
                    "file-status",
                    {
                        "index": index,
                        "status": "pending",
                        "message": "Queued for fast GPU batch",
                        "output": str(output),
                    },
                )

            if not staged:
                return totals

            command = self._build_batch_command(runner.command, stage_in, stage_out, mode, options)
            self._emit("log", {"line": "\n$ " + self._format_command(command, repo)})

            lines: list[str] = []
            current_index: int | None = None
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(repo),
                    env=runner.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(f"CLI runner not found: {exc}") from exc
            except Exception as exc:
                raise RuntimeError(f"Cannot start CLI batch: {exc}") from exc

            with self._lock:
                self._current_process = process

            try:
                assert process.stdout is not None
                for raw in process.stdout:
                    line = raw.rstrip("\n")
                    lines.append(raw)
                    self._emit("log", {"line": line})
                    current_index = self._handle_fast_batch_line(
                        line=line,
                        current_index=current_index,
                        stage_to_index=stage_to_index,
                        output_by_index=output_by_index,
                        total=total,
                        mode=mode,
                    )
                    if self._cancel_event.is_set() and process.poll() is None:
                        process.terminate()
                returncode = process.wait()
            finally:
                with self._lock:
                    if self._current_process is process:
                        self._current_process = None

            text = "".join(lines)
            if self._cancel_event.is_set():
                for index, _stage_source, _stage_output, output in staged:
                    self._emit(
                        "file-status",
                        {"index": index, "status": "cancelled", "message": "Cancelled", "output": str(output)},
                    )
                totals["cancelled"] = len(staged)
                return totals

            batch_error = self._failure_hint(mode, text, returncode) if returncode else None
            for index, _stage_source, stage_output, output in staged:
                if stage_output.exists():
                    try:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        if output.exists():
                            output.unlink()
                        shutil.move(str(stage_output), str(output))
                    except Exception as exc:
                        totals["failed"] += 1
                        self._emit(
                            "file-status",
                            {
                                "index": index,
                                "status": "failed",
                                "message": f"Cannot move batch output: {exc}",
                                "output": str(output),
                                "returncode": returncode,
                            },
                        )
                        continue
                    totals["success"] += 1
                    self._emit(
                        "file-status",
                        {
                            "index": index,
                            "status": "success",
                            "message": "Done",
                            "output": str(output),
                            "returncode": returncode,
                        },
                    )
                    self._emit_file_progress(index, total, 100.0, "Done")
                else:
                    totals["failed"] += 1
                    self._emit(
                        "file-status",
                        {
                            "index": index,
                            "status": "failed",
                            "message": batch_error or "CLI batch did not produce output for this file.",
                            "output": str(output),
                            "returncode": returncode,
                        },
                    )
            return totals
        finally:
            self._safe_remove_stage(stage_root, output_dir)

    def _handle_fast_batch_line(
        self,
        line: str,
        current_index: int | None,
        stage_to_index: dict[str, int],
        output_by_index: dict[int, Path],
        total: int,
        mode: str,
    ) -> int | None:
        text = line.strip()
        if not text:
            return current_index

        processing = re.match(r"Processing:\s+(.+)$", text)
        if processing:
            stage_name = processing.group(1)
            index = stage_to_index.get(stage_name)
            if index is not None:
                self._emit(
                    "file-status",
                    {
                        "index": index,
                        "status": "running",
                        "message": "Running fast GPU batch",
                        "output": str(output_by_index.get(index, "")),
                    },
                )
                self._emit_file_progress(index, total, 0.0, "Starting")
                return index
            return current_index

        progress = re.match(r"Progress\s+(.+?):\s+(.*)$", text)
        if progress:
            stage_name, message = progress.group(1), progress.group(2)
            index = stage_to_index.get(stage_name, current_index)
            if index is not None:
                parsed = self._progress_from_line(mode, message)
                if parsed:
                    file_percent, phase = parsed
                    self._emit_file_progress(index, total, file_percent, phase)
                return index
            return current_index

        done = re.match(r"Done:\s+(.+)$", text)
        if done:
            index = stage_to_index.get(done.group(1), current_index)
            if index is not None:
                self._emit_file_progress(index, total, 100.0, "Batch item done")
                return index
            return current_index

        error = re.match(r"Error:\s+(.+?):\s+(.*)$", text)
        if error:
            stage_name, message = error.group(1), error.group(2)
            index = stage_to_index.get(stage_name, current_index)
            if index is not None:
                self._emit(
                    "file-status",
                    {
                        "index": index,
                        "status": "failed",
                        "message": message,
                        "output": str(output_by_index.get(index, "")),
                    },
                )
                return index
        return current_index

    def _build_command(
        self,
        prefix: list[str],
        source: Path,
        output: Path,
        mode: str,
        options: dict[str, Any],
    ) -> list[str]:
        command = [*prefix, mode, str(source)]
        if mode == "identify":
            return command

        if mode == "metadata":
            return [*command, "--remove", "-o", str(output)]

        command.extend(["-o", str(output)])
        if mode in {"invisible", "all"}:
            self._append_diffusion_options(command, options)
        return command

    def _build_batch_command(
        self,
        prefix: list[str],
        input_dir: Path,
        output_dir: Path,
        mode: str,
        options: dict[str, Any],
    ) -> list[str]:
        command = [*prefix, "batch", str(input_dir), "-o", str(output_dir), "--mode", mode]
        self._append_diffusion_options(command, options)
        return command

    def _append_diffusion_options(self, command: list[str], options: dict[str, Any]) -> None:
        command.extend(["--pipeline", self._choice(options.get("pipeline"), {"controlnet", "sdxl"}, "sdxl")])
        command.extend(["--device", self._choice(options.get("device"), {"auto", "cuda", "cpu", "mps", "xpu"}, "auto")])
        command.extend(["--max-resolution", str(self._non_negative_int(options.get("maxResolution"), 0))])
        command.extend(["--steps", str(self._positive_int(options.get("steps"), 50))])
        humanize = self._non_negative_float(options.get("humanize"), 0.0)
        if humanize > 0:
            command.extend(["--humanize", str(humanize)])

    def _stage_file_name(self, index: int, source: Path) -> str:
        suffix = source.suffix.lower()
        stem = source.stem[:120]
        return f"{index:06d}__{stem}{suffix}"

    def _stage_input_file(self, source: Path, target: Path) -> None:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)

    def _safe_remove_stage(self, stage_root: Path, output_dir: Path) -> None:
        with contextlib.suppress(Exception):
            resolved_stage = stage_root.resolve()
            resolved_output = output_dir.resolve()
            if (
                resolved_stage.name.startswith(".raiw-ui-batch-")
                and resolved_stage != resolved_output
                and resolved_output in resolved_stage.parents
            ):
                shutil.rmtree(resolved_stage, ignore_errors=True)

    def _emit_file_progress(self, index: int, total: int, file_percent: float, phase: str) -> None:
        total = max(1, total)
        clamped = max(0.0, min(100.0, file_percent))
        clamped = max(clamped, self._file_progress_floor.get(index, 0.0))
        self._file_progress_floor[index] = clamped
        overall = ((index + clamped / 100.0) / total) * 100.0
        overall = max(overall, self._total_progress_floor)
        self._total_progress_floor = overall
        self._emit(
            "progress",
            {
                "index": index,
                "done": index,
                "total": total,
                "percent": round(overall, 1),
                "totalPercent": round(overall, 1),
                "filePercent": round(clamped, 1),
                "phase": phase,
            },
        )

    def _progress_from_line(self, mode: str, line: str) -> tuple[float, str] | None:
        text = line.strip()
        if not text:
            return None
        lower = text.lower()

        denoise = re.search(r"(\d+)\s*/\s*(\d+)", text)
        if "denoising" in lower and denoise:
            current = int(denoise.group(1))
            total = max(1, int(denoise.group(2)))
            inner = max(0.0, min(1.0, current / total))
            return (62.0 + inner * 22.0, text)

        all_map: list[tuple[str, float, str]] = [
            ("1) visible watermark removal", 5.0, "Visible watermark pass"),
            ("removing visible watermark", 10.0, "Detecting/removing visible watermark"),
            ("visible watermark removed", 18.0, "Visible watermark removed"),
            ("skipped (no visible watermark detected)", 18.0, "No visible watermark detected"),
            ("2) invisible watermark removal", 20.0, "Invisible watermark pass"),
            ("loading and preprocessing input image", 23.0, "Loading input image"),
            ("image loaded:", 27.0, "Input image loaded"),
            ("config:", 29.0, "Runtime configured"),
            ("loading controlnet", 32.0, "Loading ControlNet"),
            ("loading fp16-fixed sdxl vae", 38.0, "Loading fp16 VAE fix"),
            ("loading model weights", 44.0, "Loading SDXL model weights"),
            ("moving model to device", 55.0, "Moving model to GPU/CPU"),
            ("enabling memory optimizations", 58.0, "Enabling memory optimizations"),
            ("model initialized", 60.0, "Model initialized"),
            ("configuring runtime", 61.0, "Configuring runtime"),
            ("executing watermark removal pipeline", 62.0, "Running diffusion"),
            ("encoding image with vae encoder", 62.0, "Encoding image"),
            ("mapping pixel data", 63.0, "Mapping latent space"),
            ("injecting noise", 64.0, "Injecting noise"),
            ("building denoiser schedule", 65.0, "Building denoiser schedule"),
            ("starting reverse diffusion sampler", 66.0, "Starting sampler"),
            ("running first denoising iteration", 67.0, "Running diffusion"),
            ("still processing", 70.0, "Running diffusion"),
            ("pipeline running", 78.0, "Running diffusion"),
            ("denoising complete", 84.0, "Decoding image"),
            ("decoding latent channels", 85.0, "Decoding image"),
            ("reconstructing pixel grid", 86.0, "Reconstructing pixels"),
            ("applying color space", 87.0, "Converting color"),
            ("finalizing pixel output", 88.0, "Finalizing pixels"),
            ("still decoding", 89.0, "Decoding image"),
            ("almost done", 90.0, "Decoding image"),
            ("regeneration complete", 91.0, "Regeneration complete"),
            ("encoding as jpeg", 90.0, "Encoding JPEG"),
            ("encoding as png", 90.0, "Encoding PNG"),
            ("stripping ai metadata from output", 93.0, "Stripping metadata"),
            ("applying analog humanizer", 96.0, "Applying humanizer"),
            ("adaptive polish", 96.0, "Adaptive polish"),
            ("sharpening", 97.0, "Sharpening"),
            ("invisible watermark removed", 94.0, "Invisible watermark removed"),
            ("3) ai metadata stripping", 95.0, "Final metadata pass"),
            ("ai metadata stripped", 97.0, "Metadata stripped"),
            ("done:", 100.0, "Done"),
            ("saved", 100.0, "Saved"),
        ]

        invisible_map: list[tuple[str, float, str]] = [
            ("loading and preprocessing input image", 5.0, "Loading input image"),
            ("image loaded:", 10.0, "Input image loaded"),
            ("config:", 14.0, "Runtime configured"),
            ("loading controlnet", 18.0, "Loading ControlNet"),
            ("loading fp16-fixed sdxl vae", 25.0, "Loading fp16 VAE fix"),
            ("loading model weights", 34.0, "Loading SDXL model weights"),
            ("moving model to device", 48.0, "Moving model to GPU/CPU"),
            ("model initialized", 55.0, "Model initialized"),
            ("configuring runtime", 57.0, "Configuring runtime"),
            ("executing watermark removal pipeline", 58.0, "Running diffusion"),
            ("encoding image with vae encoder", 58.0, "Encoding image"),
            ("mapping pixel data", 59.0, "Mapping latent space"),
            ("injecting noise", 60.0, "Injecting noise"),
            ("building denoiser schedule", 61.0, "Building denoiser schedule"),
            ("starting reverse diffusion sampler", 62.0, "Starting sampler"),
            ("running first denoising iteration", 62.0, "Running diffusion"),
            ("still processing", 70.0, "Running diffusion"),
            ("pipeline running", 78.0, "Running diffusion"),
            ("denoising complete", 84.0, "Decoding image"),
            ("decoding latent channels", 85.0, "Decoding image"),
            ("reconstructing pixel grid", 86.0, "Reconstructing pixels"),
            ("applying color space", 87.0, "Converting color"),
            ("finalizing pixel output", 88.0, "Finalizing pixels"),
            ("still decoding", 90.0, "Decoding image"),
            ("almost done", 91.0, "Decoding image"),
            ("regeneration complete", 92.0, "Regeneration complete"),
            ("encoding as jpeg", 92.0, "Encoding JPEG"),
            ("encoding as png", 92.0, "Encoding PNG"),
            ("stripping ai metadata from output", 96.0, "Stripping metadata"),
            ("applying analog humanizer", 96.0, "Applying humanizer"),
            ("adaptive polish", 97.0, "Adaptive polish"),
            ("sharpening", 98.0, "Sharpening"),
            ("saved", 100.0, "Saved"),
        ]

        simple_map: list[tuple[str, float, str]] = [
            ("input:", 10.0, "Reading input"),
            ("removing visible watermark", 35.0, "Detecting/removing visible watermark"),
            ("visible watermark removed", 75.0, "Visible watermark removed"),
            ("skipped (no visible watermark detected)", 75.0, "No visible watermark detected"),
            ("ai metadata stripped", 90.0, "Metadata stripped"),
            ("saved", 100.0, "Saved"),
            ("done:", 100.0, "Done"),
            ("->", 100.0, "Saved"),
        ]

        if mode == "all":
            candidates = all_map
        elif mode == "invisible":
            candidates = invisible_map
        else:
            candidates = simple_map

        for needle, percent, phase in candidates:
            if needle in lower:
                return percent, phase
        return None

    # ----- probes and helpers -------------------------------------------

    def _resolve_cli(self, repo: Path) -> CliRunner:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(repo / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        if token := resolve_hf_token(load_config()):
            env["HF_TOKEN"] = token
            env["HUGGINGFACE_HUB_TOKEN"] = token

        cli_exe = self._venv_cli(repo)
        python_exe = self._venv_python(repo)
        if cli_exe.exists():
            return CliRunner([str(cli_exe)], env, ".venv CLI")
        if python_exe.exists():
            return CliRunner([str(python_exe), "-m", "remove_ai_watermarks.cli"], env, ".venv python -m")

        uv = shutil.which("uv")
        if uv:
            return CliRunner([uv, "run", "remove-ai-watermarks"], env, "uv run")

        global_cli = shutil.which("remove-ai-watermarks")
        if global_cli:
            return CliRunner([global_cli], env, "PATH CLI")

        if not getattr(sys, "frozen", False):
            return CliRunner([sys.executable, "-m", "remove_ai_watermarks.cli"], env, "current python -m")

        raise RuntimeError("No CLI runner found. Use Setup checks to install core dependencies.")

    def _run_version_probe(self, repo: Path, runner: CliRunner) -> str:
        try:
            result = subprocess.run(
                [*runner.command, "--version"],
                cwd=str(repo),
                env=runner.env,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=45,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("CLI probe timed out.") from exc
        except Exception as exc:
            raise RuntimeError(f"Cannot run CLI probe: {exc}") from exc

        output = (result.stdout or "").strip()
        if result.returncode != 0:
            raise RuntimeError(f"CLI is not ready.\n{output or 'No output from CLI.'}")
        return output

    def _probe_invisible_available(self, repo: Path) -> dict[str, Any]:
        python = self._venv_python(repo)
        if not python.exists():
            return {"ok": False, "message": ".venv is missing. Install core/GPU deps first."}
        script = "from remove_ai_watermarks.invisible_engine import is_available; print(is_available())"
        result = self._run_probe([str(python), "-c", script], repo, timeout=45)
        if result.get("ok") and result.get("stdout", "").strip().endswith("True"):
            return {"ok": True, "message": "Diffusion dependencies are installed."}
        return {"ok": False, "message": "Diffusion dependencies are missing. Install GPU deps."}

    def _probe_torch_cuda(self, repo: Path) -> dict[str, Any]:
        python = self._venv_python(repo)
        if not python.exists():
            return {"ok": False, "message": ".venv is missing."}
        script = (
            "import torch\n"
            "print(torch.__version__)\n"
            "print(torch.version.cuda)\n"
            "print(torch.cuda.is_available())\n"
            "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')\n"
        )
        result = self._run_probe([str(python), "-c", script], repo, timeout=60)
        if not result.get("ok"):
            return {"ok": False, "message": "Torch is not importable."}
        lines = [line.strip() for line in result.get("stdout", "").splitlines()]
        if len(lines) >= 4 and lines[2] == "True":
            return {"ok": True, "message": f"{lines[0]} CUDA {lines[1]} on {lines[3]}"}
        version = lines[0] if lines else "torch unknown"
        return {"ok": False, "message": f"{version} is installed, but CUDA is not available."}

    def _run_probe(self, command: list[str], cwd: Path, timeout: int) -> dict[str, Any]:
        try:
            result = subprocess.run(
                command,
                cwd=str(cwd),
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except Exception as exc:
            return {"ok": False, "stdout": str(exc)}
        return {"ok": result.returncode == 0, "stdout": result.stdout or ""}

    def _model_cache_summary(self) -> dict[str, Any]:
        statuses = [self._model_cache_status(SDXL_MODEL_ID), self._model_cache_status(CONTROLNET_MODEL_ID)]
        missing = [status for status in statuses if status["status"] != "present"]
        if not missing:
            return {"ok": True, "message": "SDXL and ControlNet snapshots are present in the Hugging Face cache."}
        message = "; ".join(f"{item['model']}: {item['status']}" for item in missing)
        return {"ok": False, "message": message}

    def _model_cache_status(self, model_id: str) -> dict[str, str]:
        path = hf_model_cache_dir(model_id)
        if not path.exists():
            return {"model": model_id, "status": "missing"}
        incomplete = list(path.rglob("*.incomplete"))
        if incomplete:
            return {"model": model_id, "status": "incomplete download"}
        snapshots = path / "snapshots"
        if not snapshots.exists() or not any(snapshots.iterdir()):
            return {"model": model_id, "status": "missing snapshot"}
        return {"model": model_id, "status": "present"}

    def _has_nvidia_gpu(self) -> bool:
        if not shutil.which("nvidia-smi"):
            return False
        result = self._run_probe(["nvidia-smi", "-L"], Path.cwd(), timeout=10)
        return bool(result.get("ok") and "GPU" in result.get("stdout", ""))

    def _require_uv(self) -> str:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("uv is not installed or not on PATH. Install uv first: https://docs.astral.sh/uv/")
        return uv

    def _venv_cli(self, repo: Path) -> Path:
        if os.name == "nt":
            return repo / ".venv" / "Scripts" / "remove-ai-watermarks.exe"
        return repo / ".venv" / "bin" / "remove-ai-watermarks"

    def _venv_python(self, repo: Path) -> Path:
        if os.name == "nt":
            return repo / ".venv" / "Scripts" / "python.exe"
        return repo / ".venv" / "bin" / "python"

    def _payload_files(self, payload: dict[str, Any]) -> list[Path]:
        raw_files = payload.get("files")
        if not isinstance(raw_files, list):
            return []

        seen: set[Path] = set()
        files: list[Path] = []
        for item in raw_files:
            path_text = item.get("path") if isinstance(item, dict) else item
            path = as_path(str(path_text)) if path_text else None
            if path is None or path in seen:
                continue
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                seen.add(path)
                files.append(path)
        return files

    def _output_path(self, source: Path, output_dir: Path, mode: str, used: set[Path]) -> Path:
        suffix = "_identify.txt" if mode == "identify" else f"_clean{source.suffix}"
        base = output_dir / f"{source.stem}{suffix}"
        if base not in used:
            return base
        counter = 2
        while True:
            if mode == "identify":
                candidate = output_dir / f"{source.stem}_identify_{counter}.txt"
            else:
                candidate = output_dir / f"{source.stem}_clean_{counter}{source.suffix}"
            if candidate not in used:
                return candidate
            counter += 1

    def _scan_folder(self, folder: Path, recursive: bool) -> list[Path]:
        if not folder.exists() or not folder.is_dir():
            return []
        iterator = folder.rglob("*") if recursive else folder.iterdir()
        return sorted(
            (p.resolve() for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
            key=lambda p: str(p).lower(),
        )

    def _choose_folder_dialog(self) -> str | None:
        if self._window is None:
            return None
        result = self._window.create_file_dialog(webview.FOLDER_DIALOG)
        if not result:
            return None
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else None
        return str(result)

    def _normalize_config(self, config: dict[str, Any]) -> dict[str, Any]:
        defaults = default_config()
        merged = defaults | {k: v for k, v in config.items() if k not in {"options", "repoPath"}}
        options = defaults["options"].copy()
        raw_options = config.get("options") if isinstance(config.get("options"), dict) else {}
        if raw_options:
            options.update(raw_options)
        preset = self._choice(options.get("speedPreset"), {"fast", "balanced", "quality", "custom"}, "custom")
        if preset == "fast":
            options.update({"maxResolution": 1536, "pipeline": "sdxl", "steps": 30, "device": "auto"})
        elif preset == "balanced":
            options.update({"maxResolution": 1536, "pipeline": "controlnet", "steps": 40, "device": "auto"})
        elif preset == "quality":
            options.update({"maxResolution": 0, "pipeline": "controlnet", "steps": 50, "device": "auto"})

        merged["repoPath"] = default_repo_path()
        merged["hfToken"] = str(merged.get("hfToken") or "").strip()
        merged["mode"] = self._choice(merged.get("mode"), {"identify", "visible", "metadata", "invisible", "all"}, "visible")
        merged["recursive"] = bool(merged.get("recursive", False))
        merged["outputPath"] = str(as_path(str(merged.get("outputPath") or defaults["outputPath"])) or defaults["outputPath"])
        merged["options"] = {
            "maxResolution": self._non_negative_int(options.get("maxResolution"), 0),
            "humanize": self._non_negative_float(options.get("humanize"), 0.0),
            "pipeline": self._choice(options.get("pipeline"), {"controlnet", "sdxl"}, "sdxl"),
            "device": self._choice(options.get("device"), {"auto", "cuda", "cpu", "mps", "xpu"}, "auto"),
            "steps": self._positive_int(options.get("steps"), 50),
            "speedPreset": self._choice(options.get("speedPreset"), {"fast", "balanced", "quality", "custom"}, "custom"),
        }
        return merged

    def _repo_setup_hint(self, repo: Path) -> str:
        return (
            "Use the Setup checks buttons in the app, or run:\n"
            "  cd <app>\n"
            "  uv sync --frozen\n"
            "  uv sync --frozen --extra gpu"
        )

    def _failure_hint(self, mode: str, text: str, returncode: int) -> str:
        lower = text.lower()
        if "gpu dependencies not installed" in lower or "diffusers" in lower or "torch" in lower:
            return "Missing invisible/SynthID dependencies. Use Setup checks -> Install GPU deps."
        if "cuda out of memory" in lower or "outofmemory" in lower or "mps backend out of memory" in lower:
            return "Out of VRAM/RAM. Lower max-resolution, use CPU, or switch pipeline to sdxl."
        if "cuda" in lower and mode in {"invisible", "all"}:
            return "CUDA/GPU error. Use Setup checks -> Install CUDA torch, or switch device to cpu."
        if "no supported images" in lower:
            return "No supported images found."
        tail = "\n".join(text.strip().splitlines()[-4:])
        return f"CLI failed with exit code {returncode}. {tail}" if tail else f"CLI failed with exit code {returncode}."

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._window is None:
            return
        event = {"type": event_type, "payload": payload}
        script = f"window.AppBridge && window.AppBridge.receive({json.dumps(event, ensure_ascii=False)});"
        try:
            self._window.evaluate_js(script)
        except Exception:
            pass

    @staticmethod
    def _format_command(command: list[str], repo: Path | None = None) -> str:
        display = [str(part) for part in command]
        if repo is not None:
            repo_text = str(repo)
            display = [part.replace(repo_text, "<app>") for part in display]
        return subprocess.list2cmdline(display) if os.name == "nt" else " ".join(shlex_quote(part) for part in display)

    @staticmethod
    def _choice(value: Any, choices: set[str], fallback: str) -> str:
        text = str(value or "").strip().lower()
        return text if text in choices else fallback

    @staticmethod
    def _non_negative_int(value: Any, fallback: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return fallback
        return max(0, parsed)

    @staticmethod
    def _positive_int(value: Any, fallback: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return fallback
        return max(1, parsed)

    @staticmethod
    def _non_negative_float(value: Any, fallback: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return fallback
        return max(0.0, parsed)


def main() -> None:
    api = AppAPI()
    index = resource_path("web/index.html")
    window = webview.create_window(
        APP_NAME,
        index.as_uri(),
        js_api=api,
        min_size=(1040, 720),
        width=1180,
        height=780,
        text_select=True,
    )
    api._window = window
    webview.start(debug=False)


if __name__ == "__main__":
    main()
