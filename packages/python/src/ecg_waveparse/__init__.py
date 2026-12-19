"""ECG WaveParse: local digitization using one shared engine."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
from typing import Any, NotRequired, TypedDict

__version__ = "0.7.0"


class RunAsset(TypedDict):
    label: str
    path: str
    absolutePath: str
    mimeType: NotRequired[str]
    sizeBytes: NotRequired[int]
    identity: NotRequired[dict[str, Any]]


class RunResult(TypedDict):
    schemaVersion: int
    id: str
    status: str
    source: str
    fileName: str
    createdAt: str
    updatedAt: str
    localPath: str
    sourceIdentity: NotRequired[dict[str, Any]]
    captureQuality: NotRequired[dict[str, Any]]
    digitizer: NotRequired[dict[str, Any]]
    qa: NotRequired[dict[str, Any]]
    waveparse: dict[str, Any]
    assets: dict[str, RunAsset]
    message: NotRequired[str]
    layout: NotRequired[str]
    layoutCost: NotRequired[float]
    sampleRateHz: NotRequired[int]
    effectiveSampleRateHz: NotRequired[float]
    paperSpeedMmPerSecond: NotRequired[float]
    gainMmPerMv: NotRequired[float]
    selectedCandidateId: NotRequired[str]
    publicationDecision: NotRequired[dict[str, Any]]
    traceRecovery: NotRequired[dict[str, Any]]
    provisionalTrace: NotRequired[dict[str, Any]]
    reliability: NotRequired[dict[str, Any]]
    review: NotRequired[dict[str, Any]]
    processing: NotRequired[dict[str, Any]]
    retention: NotRequired[dict[str, Any]]


class WaveParseError(RuntimeError):
    def __init__(self, code: str, message: str, run_id: str | None = None):
        super().__init__(message)
        self.code, self.run_id = code, run_id


def _resources() -> Path:
    return Path(__file__).resolve().parent / "runtime"


def _node() -> str:
    value = os.environ.get("WAVEPARSE_NODE") or shutil.which("node")
    if not value:
        raise WaveParseError("runtime_unavailable", "Node.js 22.22.2 is required; set WAVEPARSE_NODE to its executable.")
    return value


def _decode(stdout: bytes, stderr: bytes, code: int | None) -> Any:
    run_id, final = None, None
    try:
        for line in stdout.decode().splitlines():
            event = json.loads(line)
            if event["type"] == "started":
                run_id = event["runId"]
            elif event["type"] in ("result", "error"):
                final = event
            else:
                raise ValueError("Unknown runner event")
    except (ValueError, KeyError, UnicodeError) as error:
        raise WaveParseError("protocol_error", str(error), run_id) from error
    if final and "error" in final:
        error = final["error"]
        raise WaveParseError(error["code"], error["message"], error.get("runId"))
    if code != 0 or final is None or "result" not in final:
        raise WaveParseError("runner_failed", stderr.decode(errors="replace")[-8192:] or f"Runner exited with code {code}.", run_id)
    return final["result"]


def _kill_process_group(pid: int | None, sig: int) -> None:
    if pid is None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except OSError:
        pass


class Digitizer:
    """A workspace-scoped engine. Imports never download files or start processes.

    Use as a context manager (`with Digitizer(...) as d:` or `async with Digitizer(...) as d:`)
    or pass `keep_warm=True` (with explicit `.close()` / `await .aclose()`) to reuse one warm
    model session across multiple ECGs without reloading weights or OCR between calls.
    """

    def __init__(self, *, workspace_dir: str | Path, runtime_dir: str | Path | None = None, keep_warm: bool = False):
        if not str(workspace_dir):
            raise WaveParseError("invalid_request", "workspace_dir is required.")
        self.workspace_dir = str(Path(workspace_dir).resolve())
        self.runtime_dir = str(Path(runtime_dir).resolve()) if runtime_dir else None
        self._keep_warm = bool(keep_warm)
        self._sync_lock = threading.Lock()
        self._sync_proc: subprocess.Popen[bytes] | None = None
        self._sync_stderr: deque[bytes] = deque(maxlen=64)
        self._sync_context_prev: bool | None = None
        self._async_lock: asyncio.Lock | None = None
        self._async_proc: asyncio.subprocess.Process | None = None
        self._async_stderr: deque[bytes] = deque(maxlen=64)
        self._async_stderr_task: asyncio.Task[None] | None = None
        self._async_context_prev: bool | None = None

    def __enter__(self) -> Digitizer:
        self._sync_context_prev = self._keep_warm
        self._keep_warm = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.close()
        finally:
            if self._sync_context_prev is not None:
                self._keep_warm = self._sync_context_prev
                self._sync_context_prev = None

    async def __aenter__(self) -> Digitizer:
        self._async_context_prev = self._keep_warm
        self._keep_warm = True
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            await self.aclose()
        finally:
            if self._async_context_prev is not None:
                self._keep_warm = self._async_context_prev
                self._async_context_prev = None

    def _invocation(self, operation: str, *, session: bool = False, **kwargs: Any) -> tuple[list[str], dict[str, str], bytes]:
        root = _resources()
        request = {"protocolVersion": 1, "operation": operation, "workspaceDir": self.workspace_dir, **kwargs}
        if self.runtime_dir:
            request["runtimeDir"] = self.runtime_dir
        env = {**os.environ, "WAVEPARSE_RESOURCE_ROOT": str(root), "WAVEPARSE_WORKSPACE_ROOT": self.workspace_dir}
        cmd = [_node(), str(root / "runner.cjs")]
        if session:
            cmd.append("--session")
        return cmd, env, (json.dumps(request) + "\n").encode()

    def _drain_sync_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                self._sync_stderr.append(chunk)
        except OSError:
            pass

    def _ensure_sync_session(self) -> subprocess.Popen[bytes]:
        if self._sync_proc is not None and self._sync_proc.poll() is None:
            return self._sync_proc
        cmd, env, _ = self._invocation("shutdown", session=True)
        self._sync_stderr.clear()
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as error:
            raise WaveParseError("runtime_unavailable", str(error)) from error
        self._sync_proc = proc
        threading.Thread(target=self._drain_sync_stderr, args=(proc,), daemon=True).start()
        return proc

    def _teardown_sync_session(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        if self._sync_proc is proc:
            self._sync_proc = None
        if proc.poll() is None:
            _kill_process_group(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc.pid, signal.SIGKILL)
                proc.wait()

    def close(self) -> None:
        """Cleanly shut down any persistent warm runner session."""
        with self._sync_lock:
            proc = self._sync_proc
            self._sync_proc = None
            if proc is None or proc.poll() is not None:
                return
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write((json.dumps({"protocolVersion": 1, "operation": "shutdown"}) + "\n").encode())
                proc.stdin.flush()
                proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                self._teardown_sync_session(proc)

    def _request_sync_session(self, operation: str, **kwargs: Any) -> Any:
        with self._sync_lock:
            proc = self._ensure_sync_session()
            _, _, data = self._invocation(operation, session=True, **kwargs)
            assert proc.stdin is not None and proc.stdout is not None
            run_id: str | None = None
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
                while True:
                    raw = proc.stdout.readline()
                    if not raw:
                        code = proc.wait(timeout=5)
                        stderr_tail = b"".join(self._sync_stderr).decode(errors="replace")[-8192:]
                        self._sync_proc = None
                        raise WaveParseError("runner_failed", stderr_tail or f"Runner exited with code {code}.", run_id)
                    try:
                        event = json.loads(raw.decode())
                    except (ValueError, UnicodeError) as error:
                        self._teardown_sync_session(proc)
                        raise WaveParseError("protocol_error", str(error), run_id) from error
                    ev_type = event.get("type")
                    if ev_type == "started":
                        run_id = event.get("runId")
                    elif ev_type == "result":
                        return event["result"]
                    elif ev_type == "error":
                        err = event["error"]
                        raise WaveParseError(err["code"], err["message"], err.get("runId") or run_id)
                    else:
                        self._teardown_sync_session(proc)
                        raise WaveParseError("protocol_error", "Unknown runner event", run_id)
            except WaveParseError:
                raise
            except BaseException:
                self._teardown_sync_session(proc)
                raise

    async def _drain_async_stderr(self, proc: asyncio.subprocess.Process) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                self._async_stderr.append(chunk)
        except Exception:
            pass

    async def _ensure_async_session(self) -> asyncio.subprocess.Process:
        if self._async_proc is not None and self._async_proc.returncode is None:
            return self._async_proc
        cmd, env, _ = self._invocation("shutdown", session=True)
        self._async_stderr.clear()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as error:
            raise WaveParseError("runtime_unavailable", str(error)) from error
        self._async_proc = proc
        self._async_stderr_task = asyncio.create_task(self._drain_async_stderr(proc))
        return proc

    async def _teardown_async_session(self, proc: asyncio.subprocess.Process | None) -> None:
        if proc is None:
            return
        if self._async_proc is proc:
            self._async_proc = None
        if proc.returncode is None:
            _kill_process_group(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                _kill_process_group(proc.pid, signal.SIGKILL)
                await proc.wait()
        if self._async_stderr_task is not None:
            self._async_stderr_task.cancel()
            try:
                await self._async_stderr_task
            except asyncio.CancelledError:
                pass
            self._async_stderr_task = None

    async def aclose(self) -> None:
        """Cleanly shut down any persistent async warm runner session."""
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        async with self._async_lock:
            proc = self._async_proc
            self._async_proc = None
            if proc is None or proc.returncode is not None:
                return
            try:
                assert proc.stdin is not None
                proc.stdin.write((json.dumps({"protocolVersion": 1, "operation": "shutdown"}) + "\n").encode())
                await proc.stdin.drain()
                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=5)
            except Exception:
                await self._teardown_async_session(proc)
            else:
                if self._async_stderr_task is not None:
                    self._async_stderr_task.cancel()
                    try:
                        await self._async_stderr_task
                    except asyncio.CancelledError:
                        pass
                    self._async_stderr_task = None

    async def _request_async_session(self, operation: str, **kwargs: Any) -> Any:
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        async with self._async_lock:
            proc = await self._ensure_async_session()
            _, _, data = self._invocation(operation, session=True, **kwargs)
            assert proc.stdin is not None and proc.stdout is not None
            run_id: str | None = None
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        code = await asyncio.wait_for(proc.wait(), timeout=5)
                        stderr_tail = b"".join(self._async_stderr).decode(errors="replace")[-8192:]
                        self._async_proc = None
                        raise WaveParseError("runner_failed", stderr_tail or f"Runner exited with code {code}.", run_id)
                    try:
                        event = json.loads(raw.decode())
                    except (ValueError, UnicodeError) as error:
                        await self._teardown_async_session(proc)
                        raise WaveParseError("protocol_error", str(error), run_id) from error
                    ev_type = event.get("type")
                    if ev_type == "started":
                        run_id = event.get("runId")
                    elif ev_type == "result":
                        return event["result"]
                    elif ev_type == "error":
                        err = event["error"]
                        raise WaveParseError(err["code"], err["message"], err.get("runId") or run_id)
                    else:
                        await self._teardown_async_session(proc)
                        raise WaveParseError("protocol_error", "Unknown runner event", run_id)
            except WaveParseError:
                raise
            except BaseException:
                await self._teardown_async_session(proc)
                raise

    def _request(self, operation: str, **kwargs: Any) -> Any:
        if self._keep_warm:
            return self._request_sync_session(operation, **kwargs)
        command, env, data = self._invocation(operation, **kwargs)
        try:
            process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        except OSError as error:
            raise WaveParseError("runtime_unavailable", str(error)) from error
        try:
            stdout, stderr = process.communicate(data)
        except BaseException:
            process.terminate()
            try:
                process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                _kill_process_group(process.pid, signal.SIGKILL)
                process.communicate()
            raise
        return _decode(stdout, stderr, process.returncode)

    async def _request_async(self, operation: str, **kwargs: Any) -> Any:
        if self._keep_warm:
            return await self._request_async_session(operation, **kwargs)
        command, env, data = self._invocation(operation, **kwargs)
        try:
            process = await asyncio.create_subprocess_exec(*command, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
        except OSError as error:
            raise WaveParseError("runtime_unavailable", str(error)) from error
        communication = asyncio.create_task(process.communicate(data))
        try:
            stdout, stderr = await asyncio.shield(communication)
        except asyncio.CancelledError:
            if process.returncode is None:
                process.terminate()
            try:
                await asyncio.wait_for(asyncio.shield(communication), 30)
            except asyncio.TimeoutError:
                _kill_process_group(process.pid, signal.SIGKILL)
                await communication
            raise
        return _decode(stdout, stderr, process.returncode)

    def digitize(self, input_path: str | Path, *, device: str = "auto", mode: str = "production", quality: str = "fast", timeout_ms: int = 1_800_000) -> RunResult:
        return self._request("digitize", inputPath=str(Path(input_path).resolve()), device=device, mode=mode, quality=quality, timeoutMs=timeout_ms)

    async def digitize_async(self, input_path: str | Path, *, device: str = "auto", mode: str = "production", quality: str = "fast", timeout_ms: int = 1_800_000) -> RunResult:
        return await self._request_async("digitize", inputPath=str(Path(input_path).resolve()), device=device, mode=mode, quality=quality, timeoutMs=timeout_ms)

    def get_run(self, run_id: str) -> RunResult | None:
        return self._request("get", runId=run_id)

    async def get_run_async(self, run_id: str) -> RunResult | None:
        return await self._request_async("get", runId=run_id)

    def get_evidence(self, run_id: str) -> dict[str, Any] | None:
        """Verified local source/segment references; works when extraction abstains."""
        return self._request("evidence", runId=run_id)

    async def get_evidence_async(self, run_id: str) -> dict[str, Any] | None:
        return await self._request_async("evidence", runId=run_id)

    def review(self, run_id: str, *, decision: str, reviewer: str, notes: str, confirmations: dict[str, bool] | None = None) -> RunResult:
        return self._request("review", runId=run_id, decision=decision, reviewer=reviewer, notes=notes, confirmations=confirmations)

    async def review_async(self, run_id: str, *, decision: str, reviewer: str, notes: str, confirmations: dict[str, bool] | None = None) -> RunResult:
        return await self._request_async("review", runId=run_id, decision=decision, reviewer=reviewer, notes=notes, confirmations=confirmations)
