import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import TrainConfig
from .data import validate_manifest

IS_WINDOWS = os.name == "nt"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _spawn_kwargs():
    """训练子进程的跨平台启动参数。

    Linux 使用 start_new_session 以便 killpg 整组停止；
    Windows 使用 CREATE_NEW_PROCESS_GROUP + CREATE_NO_WINDOW，
    停止时改用 taskkill /T 终止整棵进程树。
    """
    if IS_WINDOWS:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def _windows_cmdline(pid):
    """读取 Windows 进程命令行；进程不可读时返回 None。"""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _terminate_tree(pid, process=None):
    """跨平台终止训练进程及其子进程。"""
    if IS_WINDOWS:
        try:
            subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                           capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
        if process is not None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        return
    os.killpg(pid, signal.SIGTERM)
    if process is None:
        time.sleep(1)
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(pid, signal.SIGKILL)
        process.wait(timeout=5)


class JobManager:
    def __init__(self, output_root, worker_module="whisper_factory.train_worker"):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.worker_module = worker_module
        self.project_root = Path(__file__).resolve().parent.parent
        self._processes = {}
        self._lock = threading.RLock()

    def _meta_path(self, run_name):
        return self.output_root / run_name / "job.json"

    def _read(self, run_name):
        data = json.loads(self._meta_path(run_name).read_text(encoding="utf-8"))
        data["output_dir"] = Path(data["output_dir"])
        return data

    def _write(self, job):
        data = dict(job)
        data["output_dir"] = str(data["output_dir"])
        self._meta_path(job["run_name"]).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _pid_running(self, pid, run_name):
        if not pid:
            return False
        try:
            os.kill(pid, 0)
        except (OSError, ProcessLookupError):
            return False
        if IS_WINDOWS:
            cmdline = _windows_cmdline(pid)
            if cmdline is None:
                # 进程存在但命令行不可读（权限等），按存活处理，避免误报任务退出
                return True
        else:
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
            except (OSError, ProcessLookupError):
                return False
        return ("train_worker" in cmdline or "fake_worker" in cmdline) and run_name in cmdline

    def _refresh(self, job):
        if job["status"] != "running":
            return job
        process = self._processes.get(job["run_name"])
        returncode = process.poll() if process else None
        alive = returncode is None and (process is not None or self._pid_running(job.get("pid"), job["run_name"]))
        if alive:
            return job
        result_path = job["output_dir"] / "worker_result.json"
        result = {}
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        if returncode == 0 or result.get("status") == "completed":
            job["status"] = "completed"
        else:
            job["status"] = "failed"
            job["error"] = result.get("error", f"训练进程退出，returncode={returncode}")
        job["returncode"] = returncode
        job["ended_at"] = utc_now()
        self._write(job)
        return job

    def start(self, config: TrainConfig):
        with self._lock:
            config.output_root = str(self.output_root)
            config.validate()
            for split, path in (("训练集", config.train_manifest), ("验证集", config.eval_manifest)):
                report = validate_manifest(path)
                if not report["valid"]:
                    raise ValueError(f"{split}校验失败：{report['errors'][:5]}")
            active = self.active_job()
            if active:
                raise RuntimeError(f"已有训练任务运行：{active['run_name']}，请先停止或等待完成")
            output_dir = config.output_dir
            if (output_dir / "job.json").exists() and not config.resume_from_checkpoint:
                raise FileExistsError(f"任务已存在：{config.run_name}，请更换任务名")
            output_dir.mkdir(parents=True, exist_ok=True)
            config_path = output_dir / "run_config.json"
            config.save(config_path)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONPATH"] = str(self.project_root) + os.pathsep + env.get("PYTHONPATH", "")
            command = [sys.executable, "-m", self.worker_module, "--config", str(config_path)]
            log_path = output_dir / "training.log"
            with log_path.open("a", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=self.project_root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, **_spawn_kwargs())
            self._processes[config.run_name] = process
            job = {"run_name": config.run_name, "status": "running", "pid": process.pid,
                   "output_dir": output_dir, "started_at": utc_now(), "ended_at": None,
                   "returncode": None, "error": "", "command": command}
            self._write(job)
            return job

    def get(self, run_name):
        with self._lock:
            return self._refresh(self._read(run_name))

    def list(self):
        jobs = []
        for path in self.output_root.glob("*/job.json"):
            try:
                jobs.append(self.get(path.parent.name))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(jobs, key=lambda row: row["started_at"], reverse=True)

    def active_job(self):
        return next((job for job in self.list() if job["status"] == "running"), None)

    def logs(self, run_name, max_chars=30000):
        path = self.output_root / run_name / "training.log"
        if not path.exists():
            return "日志尚未生成。"
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:]

    def stop(self, run_name):
        with self._lock:
            job = self.get(run_name)
            if job["status"] != "running":
                return job
            process = self._processes.get(run_name)
            pid = process.pid if process is not None and process.poll() is None else job.get("pid")
            try:
                if pid and (process is not None or self._pid_running(pid, run_name)):
                    _terminate_tree(pid, process)
            except ProcessLookupError:
                pass
            job["status"] = "stopped"
            job["ended_at"] = utc_now()
            job["error"] = "用户手动停止"
            self._write(job)
            return job
