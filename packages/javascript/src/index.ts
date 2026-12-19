import { spawn, type ChildProcessByStdio } from "node:child_process"
import path from "node:path"
import type { Readable, Writable } from "node:stream"
import { fileURLToPath } from "node:url"
import type { RunRecord, RunAssetKey, RunAsset } from "../../../src/lib/runs"
import type { InterpreterEvidence } from "../../../src/lib/digitizer/interpreter-evidence"
export type { InterpreterEvidence, MeasurementEvidenceReference } from "../../../src/lib/digitizer/interpreter-evidence"

declare const __WAVEPARSE_VERSION__: string
declare const __WAVEPARSE_FORMAT__: string
export const version = __WAVEPARSE_VERSION__

export type QualityPreset = "fast" | "flagship"
export type ComputeDevice = "auto" | "cpu" | "mps"

export type RunResult = Omit<RunRecord, "assets"> & {
  schemaVersion: 1
  waveparse: { version: string; runtimeManifestSha256: string; device: string; requestedDevice?: string; mode?: "production" | "trace"; quality?: QualityPreset }
  assets: Partial<Record<RunAssetKey, RunAsset & { absolutePath: string }>>
}
export type ReviewOptions = {
  decision: "accepted" | "rejected"
  reviewer: string
  notes: string
  confirmations?: { sourceCompared: boolean; leadIdentityVerified: boolean; scaleAndGapsReviewed: boolean }
}
export type DigitizerOptions = { workspaceDir: string; runtimeDir?: string; keepWarm?: boolean }
export type DigitizeOptions = {
  mode?: "production" | "trace"
  quality?: QualityPreset
  device?: ComputeDevice
  timeoutMs?: number
  signal?: AbortSignal
  onProgress?: (event: { type: "started"; runId: string }) => void
}
export class WaveParseError extends Error {
  constructor(public code: string, message: string, public runId?: string) {
    super(message)
    this.name = "WaveParseError"
  }
}

function resourceRoot() {
  const directory = __WAVEPARSE_FORMAT__ === "cjs" ? __dirname : path.dirname(fileURLToPath(import.meta.url))
  return path.resolve(directory, "../runtime")
}

type SessionWaiter = {
  resolve: (value: unknown) => void
  reject: (error: Error) => void
  onProgress?: (event: { type: "started"; runId: string }) => void
  runId?: string
}

/** Runs the installed engine locally. No downloads or network calls occur here. */
export class Digitizer {
  private readonly options: { workspaceDir: string; runtimeDir?: string }
  private readonly keepWarm: boolean
  private sessionChild: ChildProcessByStdio<Writable, Readable, Readable> | null = null
  private sessionBuffer = ""
  private sessionErrors = ""
  private sessionWaiter: SessionWaiter | null = null
  private sessionQueue: Promise<void> = Promise.resolve()

  constructor(options: DigitizerOptions) {
    if (!options?.workspaceDir) throw new WaveParseError("invalid_request", "workspaceDir is required.")
    this.options = {
      workspaceDir: path.resolve(options.workspaceDir),
      ...(options.runtimeDir ? { runtimeDir: path.resolve(options.runtimeDir) } : {}),
    }
    this.keepWarm = Boolean(options.keepWarm)
  }

  digitize(inputPath: string, options: DigitizeOptions = {}): Promise<RunResult> {
    return this.request({ operation: "digitize", inputPath: path.resolve(inputPath), device: options.device ?? "auto", mode: options.mode === undefined ? "production" : options.mode, quality: options.quality === undefined ? "fast" : options.quality, timeoutMs: options.timeoutMs ?? 1_800_000 }, options)
  }
  getRun(runId: string): Promise<RunResult | null> {
    return this.request({ operation: "get", runId })
  }
  getEvidence(runId: string): Promise<InterpreterEvidence | null> {
    return this.request({ operation: "evidence", runId })
  }
  review(runId: string, options: ReviewOptions): Promise<RunResult> {
    return this.request({ operation: "review", runId, ...options })
  }

  /** Cleanly stops the warm session worker (if `keepWarm: true` was used). Safe to call multiple times. */
  async close(): Promise<void> {
    const child = this.sessionChild
    if (!child) return
    await this.enqueueSession(async () => {
      const current = this.sessionChild
      if (!current || current.exitCode !== null) {
        this.sessionChild = null
        return
      }
      try {
        await this.sendSessionRequest({ operation: "shutdown" }, {})
      } catch {
        /* Fallback to forced teardown below. */
      }
      await this.teardownSession(current)
    })
  }

  private enqueueSession<T>(task: () => Promise<T>): Promise<T> {
    const run = this.sessionQueue.then(task, task)
    this.sessionQueue = run.then(() => undefined, () => undefined)
    return run
  }

  private killChildGroup(child: ChildProcessByStdio<Writable, Readable, Readable>, sig: NodeJS.Signals) {
    try {
      if (child.pid) {
        if (process.platform !== "win32") process.kill(-child.pid, sig)
        else child.kill(sig)
      }
    } catch { /* Already exited. */ }
  }

  private async teardownSession(child: ChildProcessByStdio<Writable, Readable, Readable>): Promise<void> {
    if (this.sessionChild === child) {
      this.sessionChild = null
      this.sessionBuffer = ""
      this.sessionErrors = ""
    }
    if (child.exitCode !== null) return
    try { child.stdin.end() } catch { /* Ignore broken pipe. */ }
    await new Promise<void>((resolve) => {
      const termTimer = setTimeout(() => {
        this.killChildGroup(child, "SIGTERM")
        const killTimer = setTimeout(() => {
          this.killChildGroup(child, "SIGKILL")
          resolve()
        }, 5_000)
        killTimer.unref()
      }, 2_000)
      termTimer.unref()
      child.once("close", () => { clearTimeout(termTimer); resolve() })
    })
  }

  private ensureSessionChild(): ChildProcessByStdio<Writable, Readable, Readable> {
    if (this.sessionChild && this.sessionChild.exitCode === null && !this.sessionChild.killed) {
      return this.sessionChild
    }
    const root = resourceRoot()
    const child = spawn(process.execPath, [path.join(root, "runner.cjs"), "--session"], {
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
      env: { ...process.env, WAVEPARSE_RESOURCE_ROOT: root, WAVEPARSE_WORKSPACE_ROOT: this.options.workspaceDir },
    })
    this.sessionChild = child
    this.sessionBuffer = ""
    this.sessionErrors = ""
    child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
      this.sessionBuffer += chunk
      if (this.sessionBuffer.length > 16 * 1024 * 1024) {
        const w = this.sessionWaiter
        this.sessionWaiter = null
        w?.reject(new WaveParseError("protocol_error", "Runner output exceeded the protocol limit.", w.runId))
        this.killChildGroup(child, "SIGTERM")
        return
      }
      let end: number
      while ((end = this.sessionBuffer.indexOf("\n")) >= 0) {
        const line = this.sessionBuffer.slice(0, end)
        this.sessionBuffer = this.sessionBuffer.slice(end + 1)
        if (!line.trim()) continue
        const w = this.sessionWaiter
        if (!w) continue
        try {
          const event = JSON.parse(line)
          if (event.type === "started") {
            w.runId = event.runId
            w.onProgress?.(event)
          } else if (event.type === "result") {
            this.sessionWaiter = null
            w.resolve(event.result)
          } else if (event.type === "error") {
            this.sessionWaiter = null
            w.reject(new WaveParseError(event.error.code, event.error.message, event.error.runId ?? w.runId))
          } else {
            throw new Error("Unknown runner event.")
          }
        } catch (error) {
          this.sessionWaiter = null
          w.reject(error instanceof Error ? error : new Error(String(error)))
          this.killChildGroup(child, "SIGTERM")
        }
      }
    })
    child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
      this.sessionErrors = (this.sessionErrors + chunk).slice(-8192)
    })
    child.stdin.on("error", () => { /* Close handler reports failure. */ })
    child.on("error", (error) => {
      if (this.sessionChild === child) this.sessionChild = null
      const w = this.sessionWaiter
      if (w) {
        this.sessionWaiter = null
        w.reject(new WaveParseError("runtime_unavailable", error.message))
      }
    })
    child.on("close", (code) => {
      if (this.sessionChild === child) this.sessionChild = null
      const w = this.sessionWaiter
      if (w) {
        this.sessionWaiter = null
        w.reject(new WaveParseError("runner_failed", this.sessionErrors || `Runner exited with code ${code}.`, w.runId))
      }
    })
    return child
  }

  private sendSessionRequest<T>(request: Record<string, unknown>, options: DigitizeOptions): Promise<T> {
    if (options.signal?.aborted) return Promise.reject(new WaveParseError("cancelled", "Digitization cancelled."))
    const child = this.ensureSessionChild()
    return new Promise<T>((resolve, reject) => {
      let forceTimer: ReturnType<typeof setTimeout> | undefined
      const waiter: SessionWaiter = {
        resolve: (value) => {
          if (forceTimer) clearTimeout(forceTimer)
          options.signal?.removeEventListener("abort", onAbort)
          resolve(value as T)
        },
        reject: (error) => {
          if (forceTimer) clearTimeout(forceTimer)
          options.signal?.removeEventListener("abort", onAbort)
          reject(error)
        },
        onProgress: options.onProgress,
      }
      const onAbort = () => {
        if (this.sessionWaiter === waiter) {
          this.sessionWaiter = null
        }
        this.killChildGroup(child, "SIGTERM")
        forceTimer ??= setTimeout(() => this.killChildGroup(child, "SIGKILL"), 30_000)
        forceTimer.unref()
        waiter.reject(new WaveParseError("cancelled", "Digitization cancelled; the admitted source is preserved.", waiter.runId))
      }
      options.signal?.addEventListener("abort", onAbort, { once: true })
      this.sessionWaiter = waiter
      child.stdin.write(JSON.stringify({ protocolVersion: 1, ...request, ...this.options }) + "\n")
    })
  }

  private request<T>(request: Record<string, unknown>, options: DigitizeOptions = {}): Promise<T> {
    if (options.signal?.aborted) return Promise.reject(new WaveParseError("cancelled", "Digitization cancelled."))
    if (this.keepWarm) {
      return this.enqueueSession(() => this.sendSessionRequest<T>(request, options))
    }
    return new Promise((resolve, reject) => {
      const root = resourceRoot()
      const child = spawn(process.execPath, [path.join(root, "runner.cjs")], {
        stdio: ["pipe", "pipe", "pipe"], detached: process.platform !== "win32",
        env: { ...process.env, WAVEPARSE_RESOURCE_ROOT: root, WAVEPARSE_WORKSPACE_ROOT: this.options.workspaceDir },
      })
      let buffer = "", errors = "", runId: string | undefined
      let final: { result?: T; error?: { code: string; message: string; runId?: string } } | undefined
      let forceTimer: ReturnType<typeof setTimeout> | undefined
      let callbackError: Error | undefined
      const terminate = () => {
        child.kill("SIGTERM")
        forceTimer ??= setTimeout(() => {
          try { if (child.pid) process.kill(process.platform === "win32" ? child.pid : -child.pid, "SIGKILL") } catch { /* Already exited. */ }
        }, 30_000)
        forceTimer.unref()
      }
      options.signal?.addEventListener("abort", terminate, { once: true })
      if (options.signal?.aborted) terminate()
      child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
        buffer += chunk
        if (buffer.length > 16 * 1024 * 1024) { callbackError = new WaveParseError("protocol_error", "Runner output exceeded the protocol limit."); terminate(); return }
        let end: number
        while ((end = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, end); buffer = buffer.slice(end + 1)
          try {
            const event = JSON.parse(line)
            if (event.type === "started") { runId = event.runId; options.onProgress?.(event) }
            else if (event.type === "result" || event.type === "error") final = event
            else throw new Error("Unknown runner event.")
          } catch (error) { callbackError = error instanceof Error ? error : new Error(String(error)); terminate() }
        }
      })
      child.stderr.setEncoding("utf8").on("data", (chunk: string) => { errors = (errors + chunk).slice(-8192) })
      child.stdin.on("error", () => { /* Exit/error event reports the failure. */ })
      child.on("error", (error) => reject(new WaveParseError("runtime_unavailable", error.message)))
      child.on("close", (code) => {
        if (forceTimer) clearTimeout(forceTimer)
        options.signal?.removeEventListener("abort", terminate)
        if (callbackError) return reject(callbackError)
        if (final?.error) return reject(new WaveParseError(final.error.code, final.error.message, final.error.runId))
        if (options.signal?.aborted) return reject(new WaveParseError("cancelled", "Digitization cancelled; the admitted source is preserved.", runId))
        if (code !== 0 || !final || !("result" in final)) return reject(new WaveParseError("runner_failed", errors || `Runner exited with code ${code}.`, runId))
        resolve(final.result as T)
      })
      child.stdin.end(JSON.stringify({ protocolVersion: 1, ...request, ...this.options }) + "\n")
    })
  }
}
