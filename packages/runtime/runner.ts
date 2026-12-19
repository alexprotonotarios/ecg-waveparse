import { promises as fs } from "node:fs"
import path from "node:path"
import { randomUUID, createHash } from "node:crypto"
import { digitizeRun } from "../../src/lib/digitizer"
import { preflightCaptureBytes } from "../../src/lib/digitizer/capture-preflight"
import { CleanroomRuntimeIntegrityError, CleanroomWorkerSession } from "../../src/lib/neural-digitizer"
import { RESOURCE_ROOT, WORKSPACE_ROOT } from "../../src/lib/runtime-paths"
import {
  createStoredRunFromBytes, getRun, saveRun,
  appendRunReview, readVerifiedRunSource, readVerifiedRunAsset,
  tryClaimStoredRunProcessing, releaseStoredRunProcessingClaim,
  type RunRecord, type RunAssetKey,
} from "../../src/lib/runs"
import release from "../../config/ecgparse-release.json"
import { runtimeDirectory } from "./runtime-location"
import { validateSegmentEvidence } from "../../src/lib/digitizer/segment-evidence"
import { interpreterEvidence } from "../../src/lib/digitizer/interpreter-evidence"

const MINIMUM_FREE_BYTES = 20_000_000_000

type RuntimeModelEntry = {
  path: string
  bytes: number
  sha256: string
  quality?: string
  qualities?: string[]
}

type RuntimeManifest = {
  runtimeId: string
  node: string
  python: string
  cleanroomModels?: RuntimeModelEntry[]
  optionalModels?: RuntimeModelEntry[]
  ocrModels?: Array<{ path: string; bytes: number; sha256: string }>
  platforms: Record<string, { requirements: string; requirementsSha256: string }>
}

const sessionMode = process.argv.includes("--session")
const shutdownController = new AbortController()
let activeRequestController: AbortController | null = null
let activeId: string | undefined
let payloadVerified = false
let cachedRuntimeHash = ""
let cachedManifest: RuntimeManifest | null = null
const output = (value: unknown) => process.stdout.write(JSON.stringify(value) + "\n")
// Stdout is reserved exclusively for the versioned line protocol.
console.log = (...args) => console.error(...args)
const abortAll = () => {
  shutdownController.abort(new Error("cancelled"))
  activeRequestController?.abort(new Error("cancelled"))
}
process.on("SIGTERM", abortAll)
process.on("SIGINT", abortAll)

class RequestError extends Error {
  constructor(public code: string, message: string) { super(message) }
}

function textField(request: Record<string, unknown>, key: string): string {
  const value = request[key]
  if (typeof value !== "string" || !value.trim()) throw new RequestError("invalid_request", `${key} must be a non-empty string.`)
  return value
}

function hostTarget(): string {
  const sys = process.platform === "darwin" ? "darwin" : process.platform === "linux" ? "linux" : "unsupported"
  const arch = process.arch === "arm64" ? "arm64" : process.arch === "x64" ? "x64" : process.arch
  return `${sys}-${arch}`
}

async function assertFreeDiskSpace(directory: string): Promise<void> {
  let probe = directory
  while (true) {
    try {
      const stat = await fs.statfs(probe)
      const freeBytes = Number(stat.bavail) * Number(stat.bsize)
      if (Number.isFinite(freeBytes) && freeBytes < MINIMUM_FREE_BYTES) {
        throw new RequestError(
          "runtime_unavailable",
          `Storage write paused: ${freeBytes} bytes available; preserve at least ${MINIMUM_FREE_BYTES} free bytes.`
        )
      }
      return
    } catch (error) {
      if (error instanceof RequestError) throw error
      const parent = path.dirname(probe)
      if (parent === probe) return
      probe = parent
    }
  }
}

async function verifiedResult(
  run: RunRecord | null,
  fallbackMeta: { runtimeManifestSha256: string; device: string; requestedDevice?: string; mode: "production" | "trace"; quality: "fast" | "flagship" }
) {
  if (!run) return null
  await readVerifiedRunSource(run)
  const assets: Partial<Record<RunAssetKey, NonNullable<RunRecord["assets"][RunAssetKey]> & { absolutePath: string }>> = {}
  for (const [key, asset] of Object.entries(run.assets)) {
    if (!asset) continue
    if (key !== "input") await readVerifiedRunAsset(run, key as Exclude<RunAssetKey, "input">)
    assets[key as RunAssetKey] = { ...asset, absolutePath: path.resolve(WORKSPACE_ROOT, asset.path) }
  }
  if (run.assets.segmentMapJson) {
    const verified = await readVerifiedRunAsset(run, "segmentMapJson")
    if (!run.sourceIdentity || !run.assets.canonicalCsv?.identity || !verified) throw new RequestError("invalid_evidence_contract", "Segment map lacks its source or signal identity.")
    validateSegmentEvidence(JSON.parse(verified.bytes.toString("utf8")), { sourceSha256: run.sourceIdentity.sha256, canonicalSha256: run.assets.canonicalCsv.identity.sha256 })
  }
  let ecgparse: Record<string, unknown> = { version: release.version, ...fallbackMeta }
  try { ecgparse = JSON.parse(await fs.readFile(path.join(WORKSPACE_ROOT, run.localPath, "ecgparse.json"), "utf8")) } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      try { ecgparse = JSON.parse(await fs.readFile(path.join(WORKSPACE_ROOT, run.localPath, "waveparse.json"), "utf8")) } catch (legacyError) {
        if ((legacyError as NodeJS.ErrnoException).code !== "ENOENT") throw legacyError
      }
    } else {
      throw error
    }
  }
  return { schemaVersion: release.schemaVersion, ...run, ecgparse, assets }
}

function modelsForQuality(manifest: RuntimeManifest, quality: "fast" | "flagship"): RuntimeModelEntry[] {
  const cleanroomModels = manifest.cleanroomModels ?? []
  if (cleanroomModels.length === 0) {
    throw new RequestError("runtime_unavailable", "Runtime manifest contains no clean-room MIT models.")
  }
  if (quality === "fast") return cleanroomModels
  const optionalModels = (manifest.optionalModels ?? []).filter(
    (m) => m.quality === "flagship" || (m.qualities ?? []).includes("flagship")
  )
  if (optionalModels.length === 0) {
    throw new RequestError("runtime_unavailable", "Runtime manifest contains no optional flagship MIT models.")
  }
  return [...cleanroomModels, ...optionalModels]
}

async function checkRuntimeFast(
  runtimeDir: string,
  requestedDevice: "auto" | "cpu" | "mps",
  requestedQuality: "fast" | "flagship"
): Promise<{ runtimeHash: string }> {
  await assertFreeDiskSpace(runtimeDir)
  if (!payloadVerified) {
    const payload = JSON.parse(await fs.readFile(path.join(RESOURCE_ROOT, "payload-manifest.json"), "utf8")) as { files: Record<string, string> }
    for (const [relative, expected] of Object.entries(payload.files)) {
      const file = path.resolve(RESOURCE_ROOT, relative)
      if (!file.startsWith(RESOURCE_ROOT + path.sep) || createHash("sha256").update(await fs.readFile(file)).digest("hex") !== expected) {
        throw new RequestError("runtime_unavailable", `Packaged resource integrity mismatch: ${relative}`)
      }
    }
    const manifestBytes = await fs.readFile(path.join(RESOURCE_ROOT, "config", "ecgparse-runtime.json"))
    cachedRuntimeHash = createHash("sha256").update(manifestBytes).digest("hex")
    cachedManifest = JSON.parse(manifestBytes.toString("utf8")) as RuntimeManifest
    payloadVerified = true
  }
  const manifest = cachedManifest!
  const runtimeHash = cachedRuntimeHash
  const target = hostTarget()
  if (process.version !== "v" + manifest.node) {
    throw new RequestError("runtime_unavailable", `Node.js ${manifest.node} required; found ${process.version}.`)
  }
  const platformEntry = manifest.platforms[target]
  if (!platformEntry) {
    throw new RequestError("runtime_unavailable", `Unsupported runtime target ${target}; supported: ${Object.keys(manifest.platforms).join(", ")}.`)
  }
  if (requestedDevice === "mps" && target !== "darwin-arm64") {
    throw new RequestError("runtime_unavailable", "The requested device is unsupported.")
  }
  const setupHint = `Run ecgparse setup${requestedQuality === "flagship" ? " --quality flagship" : ""}, then doctor.`
  let receipt: { manifestSha256?: string; target?: string }
  try {
    receipt = JSON.parse(await fs.readFile(path.join(runtimeDir, "installed.json"), "utf8"))
  } catch {
    throw new RequestError("runtime_unavailable", `${setupHint} Runtime receipt missing at ${runtimeDir}.`)
  }
  if (receipt.manifestSha256 !== runtimeHash || receipt.target !== target) {
    throw new RequestError("runtime_unavailable", `${setupHint} Installed runtime belongs to a different manifest or platform.`)
  }
  const reqPath = path.join(RESOURCE_ROOT, platformEntry.requirements)
  const reqHash = createHash("sha256").update(await fs.readFile(reqPath)).digest("hex")
  if (reqHash !== platformEntry.requirementsSha256) {
    throw new RequestError("runtime_unavailable", "Packaged requirements lock was modified.")
  }
  const engineDir = path.join(runtimeDir, "engine")
  const python = path.join(engineDir, ".venv", "bin", "python")
  try {
    const pyStat = await fs.stat(python)
    if (!pyStat.isFile()) throw new Error("not a file")
  } catch {
    throw new RequestError("runtime_unavailable", `${setupHint} Runtime Python missing at ${python}.`)
  }

  const requiredModels = modelsForQuality(manifest, requestedQuality)
  const optionalPaths = new Set((manifest.optionalModels ?? []).map((m) => m.path))
  const verifyWeightsMap: Record<string, string> = {}
  for (const model of requiredModels) {
    const file = path.join(engineDir, model.path)
    let st
    try {
      st = await fs.lstat(file)
    } catch {
      st = null
    }
    if (!st || st.isSymbolicLink() || !st.isFile() || st.size !== model.bytes) {
      if (optionalPaths.has(model.path)) {
        throw new RequestError(
          "runtime_unavailable",
          `Optional flagship MIT model missing or invalid: ${model.path}. Run 'ecgparse setup --quality flagship' to install it.`
        )
      }
      throw new RequestError("runtime_unavailable", `${setupHint} Clean-room MIT model missing or invalid: ${model.path}`)
    }
    verifyWeightsMap[await fs.realpath(file)] = model.sha256
  }

  // Exact SHA-256 verification of every .pt checkpoint happens on the single read inside
  // `_load_cleanroom_checkpoint`, and CPython/OCR ONNX SHA-256 verification happens in-process
  // inside `digitize_cleanroom.py`—eliminating redundant 560 MB double-reads & doctor subprocesses.
  process.env.ECGPARSE_VERIFY_RUNTIME_ENV = "1"
  process.env.ECGPARSE_EXPECTED_PYTHON = manifest.python
  process.env.ECGPARSE_VERIFY_WEIGHTS_JSON = JSON.stringify(verifyWeightsMap)
  process.env.ECGPARSE_OCR_MODELS_JSON = JSON.stringify(manifest.ocrModels ?? [])

  return { runtimeHash }
}

async function recoverInterruptedRun(current: RunRecord | null) {
  const ownerId = current?.processing?.ownerId
  if (current?.processing?.state !== "running" || !(ownerId?.startsWith("ecgparse-") || ownerId?.startsWith("waveparse-"))) return current
  const owner = `recovery-${process.pid}-${randomUUID()}`
  // Only reclaim a dead local owner; elapsed time alone cannot steal a live run.
  if (!await tryClaimStoredRunProcessing({ id: current.id, ownerId: owner, staleAfterMs: Number.MAX_SAFE_INTEGER })) return current
  try {
    const latest = await getRun(current.id)
    if (!latest || latest.processing?.state !== "running") return latest
    await readVerifiedRunSource(latest)
    latest.status = "failed"
    latest.message = "The local runner exited before completion; source preserved."
    latest.updatedAt = new Date().toISOString()
    latest.assets = { input: latest.assets.input }
    latest.processing = { ...latest.processing, state: "failed", failureCode: "worker_failure", finishedAt: latest.updatedAt }
    await saveRun(latest)
    return latest
  } finally { await releaseStoredRunProcessingClaim(current.id, owner) }
}

async function handleRequest(
  request: Record<string, unknown>,
  controller: AbortController,
  workerSession?: CleanroomWorkerSession
) {
  activeId = undefined
  const stageDurationsMs: Record<string, number> = {}
  if (!request || Array.isArray(request) || request.protocolVersion !== release.protocolVersion) {
    throw new RequestError("invalid_request", "Unsupported protocol version.")
  }
  const operation = textField(request, "operation")
  if (operation === "shutdown") {
    if (workerSession) await workerSession.close()
    return { closed: true }
  }
  if (path.resolve(textField(request, "workspaceDir")) !== WORKSPACE_ROOT) throw new RequestError("invalid_request", "Workspace mismatch.")
  if (WORKSPACE_ROOT === RESOURCE_ROOT || WORKSPACE_ROOT.startsWith(RESOURCE_ROOT + path.sep)) throw new RequestError("invalid_request", "Run storage must be outside the installed package.")

  const fallbackMeta = { runtimeManifestSha256: cachedRuntimeHash, device: "auto", mode: "production" as const, quality: "fast" as const }
  if (operation === "get" || operation === "review" || operation === "evidence") {
    const id = textField(request, "runId")
    if (!/^run_[a-zA-Z0-9_-]+$/.test(id)) throw new RequestError("invalid_request", "Invalid ECGParse run ID.")
    const current = await recoverInterruptedRun(await getRun(id))
    if (operation === "get") return verifiedResult(current, fallbackMeta)
    if (operation === "evidence") {
      const verified = await verifiedResult(current, fallbackMeta)
      if (!current || !verified) return null
      const map = current.assets.segmentMapJson ? await readVerifiedRunAsset(current, "segmentMapJson") : undefined
      return interpreterEvidence(current, verified.assets, map ? JSON.parse(map.bytes.toString("utf8")) : undefined)
    }
    if (!current) throw new RequestError("not_found", "Run not found.")
    if (current.processing?.state === "running") throw new RequestError("run_busy", "Cannot review a running job.")
    if (request.decision !== "accepted" && request.decision !== "rejected") throw new RequestError("invalid_request", "decision must be accepted or rejected.")
    const owner = `review-${process.pid}-${randomUUID()}`
    if (!await tryClaimStoredRunProcessing({ id, ownerId: owner, staleAfterMs: 120_000, now: Date.now() })) throw new RequestError("run_busy", "Another process is using this run.")
    try {
      const reviewed = await appendRunReview({ id, decision: request.decision, reviewer: textField(request, "reviewer"), notes: textField(request, "notes"), confirmations: request.confirmations as Parameters<typeof appendRunReview>[0]["confirmations"] })
      return verifiedResult(reviewed, fallbackMeta)
    } finally { await releaseStoredRunProcessingClaim(id, owner) }
  }

  if (operation !== "digitize") throw new RequestError("invalid_request", "Unknown operation.")
  const timeoutMs = request.timeoutMs ?? 1_800_000
  if (!Number.isSafeInteger(timeoutMs) || Number(timeoutMs) < 60_000 || Number(timeoutMs) > 7_200_000) throw new RequestError("invalid_request", "timeoutMs must be between 60000 and 7200000.")
  const requestedDeviceRaw = request.device === undefined ? "auto" : String(request.device)
  if (requestedDeviceRaw !== "auto" && requestedDeviceRaw !== "cpu" && requestedDeviceRaw !== "mps") {
    throw new RequestError("invalid_request", "device must be auto, cpu, or mps.")
  }
  const requestedDevice: "auto" | "cpu" | "mps" = requestedDeviceRaw
  if (request.mode !== undefined && request.mode !== "production" && request.mode !== "trace") {
    throw new RequestError("invalid_request", "mode must be production or trace.")
  }
  const mode: "production" | "trace" = request.mode === "trace" ? "trace" : "production"
  if (request.quality !== undefined && request.quality !== "fast" && request.quality !== "flagship") {
    throw new RequestError("invalid_request", "quality must be fast or flagship.")
  }
  const quality: "fast" | "flagship" = request.quality === "flagship" ? "flagship" : "fast"
  const runtimeDir = request.runtimeDir ? path.resolve(textField(request, "runtimeDir")) : runtimeDirectory(RESOURCE_ROOT)
  process.env.OPEN_ECG_DIGITIZER_DIR = path.join(runtimeDir, "engine")
  process.env.ECGPARSE_CLEANROOM_WEIGHTS_DIR = path.join(runtimeDir, "engine", "cleanroom")
  process.env.ECGPARSE_NEURAL_ENGINE = "cleanroom"
  process.env.ECGPARSE_CLEANROOM_ONLY = "1"
  process.env.ECG_DIGITIZER_DEVICE = requestedDevice

  let stageStarted = performance.now()
  const { runtimeHash } = await checkRuntimeFast(runtimeDir, requestedDevice, quality)
  stageDurationsMs.runtime_verification = performance.now() - stageStarted

  const source = path.resolve(textField(request, "inputPath"))
  if (![".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".pdf"].includes(path.extname(source).toLowerCase())) throw new RequestError("invalid_input", "Unsupported ECG file format. Supported: PNG, JPEG, WebP, TIFF, PDF.")
  const sourceStat = await fs.stat(source)
  if (!sourceStat.isFile() || sourceStat.size === 0 || sourceStat.size > 50 * 1024 * 1024) throw new RequestError("invalid_input", "Input must be a non-empty ECG image or PDF file no larger than 50 MB.")
  const bytes = await fs.readFile(source)
  stageStarted = performance.now()
  const captureQuality = await preflightCaptureBytes({ fileName: path.basename(source), bytes, captureMethod: "upload" })
  stageDurationsMs.capture_preflight = performance.now() - stageStarted
  controller.signal.throwIfAborted()
  stageStarted = performance.now()
  let run = await createStoredRunFromBytes({ id: `run_${randomUUID().replaceAll("-", "")}`, fileName: path.basename(source), bytes, captureQuality })
  stageDurationsMs.source_admission = performance.now() - stageStarted
  activeId = run.id
  const owner = `ecgparse-${process.pid}-${randomUUID()}`
  if (!await tryClaimStoredRunProcessing({ id: run.id, ownerId: owner, staleAfterMs: Number(timeoutMs) + 60_000, now: Date.now() })) throw new RequestError("run_busy", "Another process is using this run.")
  const startedAt = new Date().toISOString()
  run.processing = { version: 1, state: "running", attempt: 1, recoveryCount: 0, queuedAt: startedAt, startedAt, heartbeatAt: startedAt, deadlineAt: new Date(Date.now() + Number(timeoutMs)).toISOString(), timeoutMs: Number(timeoutMs), ownerId: owner }
  run.status = "running"
  await saveRun(run)
  let resolvedDevice: string = requestedDevice
  const ecgparseMetaPath = path.join(WORKSPACE_ROOT, run.localPath, "ecgparse.json")
  await fs.writeFile(ecgparseMetaPath, JSON.stringify({ version: release.version, runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality }), { mode: 0o600 })
  output({ type: "started", runId: run.id })
  let timedOut = false
  let integrityError: CleanroomRuntimeIntegrityError | null = null
  const deadline = setTimeout(() => { timedOut = true; controller.abort(new Error("timeout")) }, Number(timeoutMs))
  // Heartbeats update only mtime; metadata is written by a single run owner.
  const heartbeat = setInterval(() => { const now = new Date(); void fs.utimes(path.join(WORKSPACE_ROOT, run.localPath), now, now).catch(() => undefined) }, 5000)
  try {
    stageStarted = performance.now()
    const patch = await digitizeRun(run, {
      candidateMode: mode,
      quality,
      signal: controller.signal,
      workerSession,
      onResolvedDevice: (dev) => { resolvedDevice = dev },
      onStage: (stage, duration) => { stageDurationsMs[stage] = duration },
    })
    if (!controller.signal.aborted) run = { ...run, ...patch, assets: { ...run.assets, ...patch.assets } }
  } catch (error) {
    if (error instanceof CleanroomRuntimeIntegrityError) {
      integrityError = error
    }
    run.status = "failed"
    run.message = (error as Error).message
  } finally {
    stageDurationsMs.engine_total = performance.now() - stageStarted
    run.executionProfile = {
      version: 1, stageDurationsMs, runnerMaxRssBytes: process.resourceUsage().maxRSS * 1024,
      scope: "Runner RSS excludes subprocesses; candidate times include loading, inference and vectorization. Use the process-tree profiler for sampled combined memory.",
    }
    clearTimeout(deadline); clearInterval(heartbeat)
    if (controller.signal.aborted) {
      run.status = timedOut ? "timed_out" : "failed"
      run.message = timedOut ? "Digitization timed out; source preserved." : "Digitization cancelled; source preserved."
      run.assets = { input: run.assets.input }
    }
    if (run.status === "running" || run.status === "pending_digitizer") { run.status = "failed"; run.message = "Engine did not produce a terminal result." }
    run.updatedAt = new Date().toISOString()
    const policyAbstention = run.status === "failed" && run.publicationDecision?.outcome === "failed"
    run.processing = { ...run.processing!, state: run.status === "timed_out" ? "timed_out" : run.status === "failed" ? "failed" : "completed", finishedAt: run.updatedAt, ...(run.status === "failed" && !policyAbstention ? { failureCode: "worker_failure" as const } : {}), ...(timedOut ? { failureCode: "job_timeout" as const } : {}) }
    try {
      await fs.writeFile(ecgparseMetaPath, JSON.stringify({ version: release.version, runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality }), { mode: 0o600 })
      await saveRun(run)
    } finally { await releaseStoredRunProcessingClaim(run.id, owner) }
  }
  if (integrityError) {
    throw new RequestError(
      "runtime_unavailable",
      `Run ecgparse setup${quality === "flagship" ? " --quality flagship" : ""}, then doctor. ${integrityError.message}`
    )
  }
  if (controller.signal.aborted && !timedOut) throw new RequestError("cancelled", "Digitization cancelled; admitted source preserved.")
  return verifiedResult(run, { runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality })
}

async function runSingleShot() {
  let input = ""
  for await (const chunk of process.stdin) {
    input += chunk
    if (input.length > 64 * 1024) throw new RequestError("invalid_request", "Request is too large.")
  }
  const request = JSON.parse(input) as Record<string, unknown>
  const controller = new AbortController()
  activeRequestController = controller
  if (shutdownController.signal.aborted) controller.abort(new Error("cancelled"))
  const result = await handleRequest(request, controller, undefined)
  output({ type: "result", result })
}

async function runSession() {
  const workerSession = new CleanroomWorkerSession()
  let buffer = ""
  try {
    process.stdin.setEncoding("utf8")
    for await (const chunk of process.stdin) {
      buffer += String(chunk)
      if (buffer.length > 256 * 1024) {
        output({ type: "error", error: { code: "invalid_request", message: "Request is too large." } })
        break
      }
      let nl: number
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim()
        buffer = buffer.slice(nl + 1)
        if (!line) continue
        const controller = new AbortController()
        activeRequestController = controller
        if (shutdownController.signal.aborted) controller.abort(new Error("cancelled"))
        try {
          const request = JSON.parse(line) as Record<string, unknown>
          const result = await handleRequest(request, controller, workerSession)
          output({ type: "result", result })
          if (request?.operation === "shutdown") return
        } catch (error) {
          const err = error as { code?: string; message?: string }
          output({
            type: "error",
            error: {
              code: controller.signal.aborted ? "cancelled" : err.code ?? "execution_error",
              message: err.message ?? String(error),
              ...(activeId ? { runId: activeId } : {}),
            },
          })
          if (shutdownController.signal.aborted) return
        } finally {
          activeRequestController = null
        }
      }
    }
  } finally {
    await workerSession.close()
  }
}

if (sessionMode) {
  runSession().catch((error) => {
    output({ type: "error", error: { code: "execution_error", message: (error as Error).message ?? String(error) } })
    process.exitCode = 1
  })
} else {
  runSingleShot().catch((error) => {
    const err = error as { code?: string; message?: string }
    output({ type: "error", error: { code: activeRequestController?.signal.aborted ? "cancelled" : err.code ?? "execution_error", message: err.message ?? String(error), ...(activeId ? { runId: activeId } : {}) } })
    process.exitCode = 1
  })
}
