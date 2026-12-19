import { execFile, spawn, type ChildProcessByStdio } from "node:child_process"
import { createHash, randomUUID } from "node:crypto"
import { existsSync } from "node:fs"
import { promises as fs } from "node:fs"
import path from "node:path"
import type { Readable, Writable } from "node:stream"
import { promisify } from "node:util"

import {
  DIGITIZER_POLICY_ID,
  DIGITIZER_POLICY_VERSION,
} from "@/lib/digitizer/policy"
import type {
  DigitizerLeadQa,
  DigitizerQaWarning,
  RunAsset,
  RunRecord,
} from "@/lib/runs"
import { RESOURCE_ROOT, WORKSPACE_ROOT } from "@/lib/runtime-paths"

const execFileAsync = promisify(execFile)

function resolveNeuralPythonPath(): string {
  const oedDir = process.env.OPEN_ECG_DIGITIZER_DIR?.trim()
  if (oedDir) {
    const candidate = path.join(oedDir, ".venv", "bin", "python")
    if (existsSync(candidate)) return candidate
  }
  return path.join(WORKSPACE_ROOT, ".external/open-ecg-digitizer/.venv/bin/python")
}

function resolveCleanroomScriptPath(): string {
  const packaged = path.join(RESOURCE_ROOT, "scripts/digitize_cleanroom.py")
  if (existsSync(packaged)) return packaged
  return path.join(WORKSPACE_ROOT, "scripts/digitize_cleanroom.py")
}

export type CleanroomQuality = "fast" | "flagship"

export class CleanroomRuntimeIntegrityError extends Error {
  readonly code = "runtime_unavailable"
  constructor(message: string) {
    super(message)
    this.name = "CleanroomRuntimeIntegrityError"
  }
}

type ResolvedCleanroomWeights = {
  rectifier: string
  cropAligner: string | null
  decoder: string
  secondaryDecoder: string | null
  bilatDxMm: number
  bilatRangeMm: number
  quality: CleanroomQuality
}

function resolveCleanroomWeights(quality: CleanroomQuality = "fast"): ResolvedCleanroomWeights | null {
  const explicitDir = process.env.ECGPARSE_CLEANROOM_WEIGHTS_DIR?.trim()
  const roots = explicitDir
    ? [explicitDir]
    : [
        process.env.OPEN_ECG_DIGITIZER_DIR?.trim()
          ? path.join(process.env.OPEN_ECG_DIGITIZER_DIR.trim(), "cleanroom")
          : undefined,
        path.join(WORKSPACE_ROOT, ".external/ecgparse-cleanroom-v1"),
        "/Volumes/SeagatePort/alex/ECGParse-CleanRoom-v1",
      ].filter((x): x is string => Boolean(x))

  const firstExisting = (root: string, candidates: string[]): string | null => {
    for (const rel of candidates) {
      const p = path.join(root, rel)
      if (existsSync(p)) return p
    }
    return null
  }

  // Primary v0.8.0 pure-MIT (0%-D0) hybrid stack (Cycle 27 GFv7.2), falling back to v0.6.0 GFv7.1 only if v0.8.0 absent:
  //   Fast Solo (~329 MiB): RectV5 + GridAlignerV10.1 (bilat 2.8/0.08) + GFv7.2 ConvNeXt-Base
  //   Flagship 2BB (+205 MiB): adds GFv7.2 SwinV2-Base for dual-backbone ensemble & selective-QA
  const rectV5Names = [
    "v3/grid-rectifier-v5-zerod0/ecgparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/ecgparse-grid-rectifier-v5-best-fp16.pt",
    "ecgparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-best-fp16.pt",
    "waveparse-grid-rectifier-v5-fp16.pt",
  ]
  const alignV101Names = [
    "v3/grid-aligner-v101-adfcliff-zerod0/ecgparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/ecgparse-grid-aligner-v10-best-fp16.pt",
    "ecgparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v10-best-fp16.pt",
    "waveparse-grid-aligner-v101-fp16.pt",
  ]
  const decoderFamilies = [
    {
      primary: [
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/ecgparse-gridformer-v72-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/ecgparse-gridformer-v7-convnext-base-best-fp16.pt",
        "ecgparse-gridformer-v72-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v72-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v7-convnext-base-best-fp16.pt",
        "waveparse-gridformer-v72-convnext-base-fp16.pt",
      ],
      secondary: [
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/ecgparse-gridformer-v72-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/ecgparse-gridformer-v7-swin-v2-b-best-fp16.pt",
        "ecgparse-gridformer-v72-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v72-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v7-swin-v2-b-best-fp16.pt",
        "waveparse-gridformer-v72-swinv2-base-fp16.pt",
      ],
    },
    {
      primary: [
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/ecgparse-gridformer-v71-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/ecgparse-gridformer-v7-convnext-base-best-fp16.pt",
        "ecgparse-gridformer-v71-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/waveparse-gridformer-v71-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/waveparse-gridformer-v7-convnext-base-best-fp16.pt",
        "waveparse-gridformer-v71-convnext-base-fp16.pt",
      ],
      secondary: [
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/ecgparse-gridformer-v71-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/ecgparse-gridformer-v7-swin-v2-b-latest-fp16.pt",
        "ecgparse-gridformer-v71-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/waveparse-gridformer-v71-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/waveparse-gridformer-v7-swin-v2-b-latest-fp16.pt",
        "waveparse-gridformer-v71-swinv2-base-fp16.pt",
      ],
    },
  ]

  for (const family of decoderFamilies) {
    let rect: string | null = null
    let align: string | null = null
    let dec: string | null = null
    let sec: string | null = null
    for (const r of roots) {
      if (!rect) rect = firstExisting(r, rectV5Names)
      if (!align) align = firstExisting(r, alignV101Names)
      if (!dec) dec = firstExisting(r, family.primary)
      if (!sec) sec = firstExisting(r, family.secondary)
      if (rect && align && dec) {
        if (quality === "flagship") {
          if (sec) {
            return {
              rectifier: rect,
              cropAligner: align,
              decoder: dec,
              secondaryDecoder: sec,
              bilatDxMm: 2.8,
              bilatRangeMm: 0.08,
              quality: "flagship",
            }
          }
          continue
        }
        return {
          rectifier: rect,
          cropAligner: align,
          decoder: dec,
          secondaryDecoder: null,
          bilatDxMm: 2.8,
          bilatRangeMm: 0.08,
          quality: "fast",
        }
      }
    }
  }
  // Fail closed when flagship 2-backbone ensemble was explicitly requested but SwinV2-Base is missing
  if (quality === "flagship") {
    return null
  }

  // Backward-compatible v0.5.0 pure-MIT fallback (RectV4 + self-aligning GFv6d)
  const rectNames = [
    "v3/grid-rectifier-v4/ecgparse-grid-rectifier-v4-fp16.pt",
    "grid-rectifier/ecgparse-grid-rectifier-v4-fp16.pt",
    "ecgparse-grid-rectifier-v4-fp16.pt",
  ]
  const selfAlignDecNames = [
    "v3/lead-decoder-gridformer-v6d-zerod0/ecgparse-gridformer-v6d-zerod0-fp16.pt",
    "v3/lead-decoder-gridformer-v6d-zerod0/ecgparse-gridformer-v6-best-fp16.pt",
    "ecgparse-gridformer-v6d-zerod0-fp16.pt",
  ]
  // Internal local 3-stage stack (requires V7b crop aligner alongside Stage-2 V2e)
  const alignerNames = [
    "v3/self-align-v7b-puredx/ecgparse-self-align-v7b-bestd0-fp16.pt",
    "ecgparse-self-align-v7b-bestd0-fp16.pt",
  ]
  const decNames = [
    "v3/lead-decoder-v2e-stage2-v7b/ecgparse-v2e-stage2-v7b-step2400-fp16.pt",
    "ecgparse-v2e-stage2-v7b-step2400-fp16.pt",
  ]

  let rectifier: string | null = null
  let cropAligner: string | null = null
  let decoder: string | null = null
  for (const r of roots) {
    const rRect = firstExisting(r, rectNames)
    const rSelfAlignDec = firstExisting(r, selfAlignDecNames)
    if ((rRect || rectifier) && rSelfAlignDec) {
      return {
        rectifier: (rRect ?? rectifier)!,
        cropAligner: null,
        decoder: rSelfAlignDec,
        secondaryDecoder: null,
        bilatDxMm: 0.0,
        bilatRangeMm: 0.08,
        quality: "fast",
      }
    }
    if (!rectifier && rRect) {
      rectifier = rRect
    }
    if (!cropAligner) {
      cropAligner = firstExisting(r, alignerNames)
    }
    if (!decoder) {
      decoder = firstExisting(r, decNames)
    }
    if (rectifier && cropAligner && decoder) {
      return {
        rectifier,
        cropAligner,
        decoder,
        secondaryDecoder: null,
        bilatDxMm: 0.0,
        bilatRangeMm: 0.08,
        quality: "fast",
      }
    }
  }
  return null
}

const NEURAL_SCRIPT_PATH = path.join(WORKSPACE_ROOT, "scripts/digitize_ecg.py")
const STAGE0_WEIGHT_PATH = path.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/weight/stage0-last.checkpoint.pth"
)
const STAGE1_WEIGHT_PATH = path.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/weight/stage1-last.checkpoint.pth"
)
const COAT_VGG_WEIGHT_PATH = path.join(
  WORKSPACE_ROOT,
  ".external/heatmap-decoder-20261115-v1/assets/FINAL_01-19__21-15-59.746642_ALLDATA_FINAL_COAT512_VGG1024_GT1000_LR2en4_SEED980611_ep3_step70007_val_SNR28.006985.ckpt"
)
const STAGE2_WEIGHT_PATH = path.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/decoder-review-v1/weight/stage2-00005810.checkpoint.pth"
)

type NeuralMetadata = {
  engine: string
  quality?: string
  layout?: string
  inputShapeHW: [number, number]
  calibration?: {
    paperSpeedMmPerSecond: number
    gainMmPerMv: number
    effectiveSampleRateHz: number
    calibrationSource: string
    confidence: number
    conflict: boolean
    warnings: string[]
  }
  decoder: {
    decoder: string
    device: string
    clippedLeadsRescued?: string[]
  }
  clinicalQuality: {
    disposition: "usable" | "usable_with_warnings" | "review_required"
    refuseAutomaticInterpretation?: boolean
    refusalReasons?: string[]
    uncertaintyScore01?: number
    uncertaintySignals?: Record<string, unknown>
    warnings: string[]
    geometry?: {
      stage0Inliers: number
      gridObserved: number
      gridTotal: number
      gridFraction: number
      orientationRot90: number
    }
    physicsSelfChecks?: {
      shortVsLongII: { rmseUv: number | null; corr: number | null; shiftSamples: number | null }
      einthovenIPlusIIIvsII: { rmseUv: number | null; corr: number | null; shiftSamples: number | null }
      goldbergerSumRmsUv: number | null
    }
    perLead?: Record<
      string,
      {
        coverage: number
        meanConfidence: number
        p05Confidence: number
        gapIntervalsSec: [number, number][]
        lowConfidenceIntervalsSec: [number, number][]
        tallAmplitudeRescued: boolean
      }
    >
  }
  uncertaintySummary?: {
    uncertainSampleCount: number
    missingSampleCount: number
  }
  rectSeconds: number
  decodeSeconds: number
  totalSeconds: number
}

export type NeuralDecoderMode = "cleanroom" | "coat_vgg" | "stage2"

export function configuredNeuralDecoderMode(quality: CleanroomQuality = "fast"): NeuralDecoderMode | null {
  const raw = (process.env.ECGPARSE_NEURAL_ENGINE ?? "auto").trim().toLowerCase()
  if (raw === "off" || raw === "false" || raw === "0" || raw === "legacy") {
    return null
  }
  const pyPath = resolveNeuralPythonPath()
  if (!existsSync(pyPath)) {
    return null
  }
  const cleanroomScript = resolveCleanroomScriptPath()
  const cleanroomWeights = resolveCleanroomWeights(quality)
  if (raw === "cleanroom") {
    return existsSync(cleanroomScript) && cleanroomWeights ? "cleanroom" : null
  }
  if (raw === "auto" && existsSync(cleanroomScript) && cleanroomWeights) {
    return "cleanroom"
  }
  if (!existsSync(NEURAL_SCRIPT_PATH)) {
    return null
  }
  if (!existsSync(STAGE0_WEIGHT_PATH) || !existsSync(STAGE1_WEIGHT_PATH)) {
    return null
  }
  if (raw === "stage2") {
    return existsSync(STAGE2_WEIGHT_PATH) ? "stage2" : null
  }
  if (existsSync(COAT_VGG_WEIGHT_PATH)) {
    return "coat_vgg"
  }
  if (existsSync(STAGE2_WEIGHT_PATH)) {
    return "stage2"
  }
  return null
}

async function signedAsset(
  label: string,
  absolutePath: string,
  mimeType: string,
  sourceSha256: string
): Promise<RunAsset> {
  const bytes = await fs.readFile(absolutePath)
  const rel = path.relative(WORKSPACE_ROOT, absolutePath).split(path.sep).join("/")
  return {
    label,
    path: rel,
    mimeType,
    sizeBytes: bytes.byteLength,
    identity: {
      version: 1,
      algorithm: "sha256",
      sha256: createHash("sha256").update(bytes).digest("hex"),
      sizeBytes: bytes.byteLength,
      sourceSha256,
      recordedAt: new Date().toISOString(),
    },
  }
}

const RUNTIME_INTEGRITY_EXIT_CODE = 78

function buildCleanroomWeightArgs(
  cleanroomWeights: ResolvedCleanroomWeights | null
): string[] {
  if (!cleanroomWeights) return []
  return [
    "--quality",
    cleanroomWeights.quality,
    "--rectifier-weights",
    cleanroomWeights.rectifier,
    ...(cleanroomWeights.cropAligner
      ? ["--crop-aligner-weights", cleanroomWeights.cropAligner]
      : []),
    "--decoder-weights",
    cleanroomWeights.decoder,
    ...(cleanroomWeights.secondaryDecoder
      ? ["--secondary-decoder-weights", cleanroomWeights.secondaryDecoder]
      : []),
    ...(cleanroomWeights.bilatDxMm > 0
      ? [
          "--aligner-bilat-dx-mm",
          String(cleanroomWeights.bilatDxMm),
          "--aligner-bilat-range-mm",
          String(cleanroomWeights.bilatRangeMm),
        ]
      : []),
  ]
}

function buildCleanroomSubprocessEnv(requestedDevice?: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    PYTHONPATH: [RESOURCE_ROOT, WORKSPACE_ROOT, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    PYTORCH_ENABLE_MPS_FALLBACK: "1",
    MPLBACKEND: "Agg",
  }
  if (process.platform === "darwin" && requestedDevice === "cpu") {
    env.MallocLargeCache = "0"
  }
  return env
}

function extractIntegrityError(stderr: string | undefined, code: number | string | undefined): string | null {
  const text = typeof stderr === "string" ? stderr : ""
  const idx = text.lastIndexOf("ECGPARSE_RUNTIME_INTEGRITY_ERROR:")
  if (idx >= 0) {
    return text.slice(idx + "ECGPARSE_RUNTIME_INTEGRITY_ERROR:".length).trim().split("\n")[0] || "Runtime integrity verification failed."
  }
  if (code === RUNTIME_INTEGRITY_EXIT_CODE) {
    return text.trim().slice(-2000) || "Runtime integrity verification failed."
  }
  return null
}

/**
 * Persistent warm Python worker keeping Clean-Room MIT models and RapidOCR loaded
 * in memory across consecutive `digitize()` calls inside a single session.
 */
export class CleanroomWorkerSession {
  private child: ChildProcessByStdio<Writable, Readable, Readable> | null = null
  private configKey: string | null = null
  private buffer = ""
  private stderrTail = ""
  private pending: {
    resolve: (msg: Record<string, unknown>) => void
    reject: (err: Error) => void
  } | null = null
  private readyPromise: Promise<void> | null = null

  private killGroup(child: ChildProcessByStdio<Writable, Readable, Readable>, sig: NodeJS.Signals) {
    try {
      if (child.pid) {
        if (process.platform !== "win32") process.kill(-child.pid, sig)
        else child.kill(sig)
      }
    } catch {
      /* Already exited. */
    }
  }

  private async ensureStarted(
    pyPath: string,
    scriptPath: string,
    device: string,
    cleanroomWeights: ResolvedCleanroomWeights | null
  ): Promise<void> {
    const env = buildCleanroomSubprocessEnv(device)
    const key = JSON.stringify([
      pyPath,
      scriptPath,
      device,
      cleanroomWeights,
      env.ECGPARSE_VERIFY_RUNTIME_ENV ?? "",
      env.ECGPARSE_VERIFY_WEIGHTS_JSON ?? "",
      env.ECGPARSE_OCR_MODELS_JSON ?? "",
      env.ECGPARSE_EXPECTED_PYTHON ?? "",
    ])

    if (this.child && this.child.exitCode === null && !this.child.killed && this.configKey === key) {
      if (this.readyPromise) await this.readyPromise
      return
    }

    await this.close()

    const args = [
      scriptPath,
      "--worker-stdio",
      "--device",
      device,
      ...buildCleanroomWeightArgs(cleanroomWeights),
      "--export-wfdb",
      "--export-json",
    ]
    const child = spawn(pyPath, args, {
      cwd: WORKSPACE_ROOT,
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
      env,
    })
    this.child = child
    this.configKey = key
    this.buffer = ""
    this.stderrTail = ""

    child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
      this.stderrTail = (this.stderrTail + chunk).slice(-8192)
    })
    child.stdin.on("error", () => {
      /* Close handler reports the failure. */
    })
    child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
      this.buffer += chunk
      let nl: number
      while ((nl = this.buffer.indexOf("\n")) >= 0) {
        const line = this.buffer.slice(0, nl).trim()
        this.buffer = this.buffer.slice(nl + 1)
        if (!line) continue
        try {
          const msg = JSON.parse(line) as Record<string, unknown>
          const waiter = this.pending
          if (waiter) {
            this.pending = null
            waiter.resolve(msg)
          }
        } catch (err) {
          const waiter = this.pending
          if (waiter) {
            this.pending = null
            waiter.reject(err instanceof Error ? err : new Error(String(err)))
          }
        }
      }
    })
    child.on("close", (code) => {
      if (this.child === child) {
        this.child = null
        this.configKey = null
        this.readyPromise = null
      }
      const waiter = this.pending
      if (waiter) {
        this.pending = null
        const integrityMsg = extractIntegrityError(this.stderrTail, code ?? undefined)
        if (integrityMsg) {
          waiter.reject(new CleanroomRuntimeIntegrityError(integrityMsg))
        } else {
          waiter.reject(new Error(this.stderrTail.trim() || `Clean-room worker exited with code ${code}.`))
        }
      }
    })
    child.on("error", (err) => {
      if (this.child === child) {
        this.child = null
        this.configKey = null
        this.readyPromise = null
      }
      const waiter = this.pending
      if (waiter) {
        this.pending = null
        waiter.reject(err)
      }
    })

    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.pending = {
        resolve: (msg) => {
          if (msg.type === "ready") {
            resolve()
          } else if (msg.type === "fatal" && msg.code === "runtime_unavailable") {
            reject(new CleanroomRuntimeIntegrityError(String(msg.error ?? "Runtime integrity verification failed.")))
          } else {
            reject(new Error(String(msg.error ?? `Unexpected worker startup message: ${JSON.stringify(msg)}`)))
          }
        },
        reject,
      }
    })

    try {
      await this.readyPromise
    } catch (err) {
      await this.close()
      throw err
    }
  }

  async digitize(params: {
    pyPath: string
    scriptPath: string
    device: string
    cleanroomWeights: ResolvedCleanroomWeights | null
    sourcePath: string
    exportsDir: string
    signal?: AbortSignal
  }): Promise<void> {
    if (params.signal?.aborted) {
      throw new Error("cancelled")
    }
    await this.ensureStarted(params.pyPath, params.scriptPath, params.device, params.cleanroomWeights)
    const child = this.child
    if (!child || child.exitCode !== null) {
      throw new Error("Clean-room worker is not running.")
    }

    const reqId = randomUUID()
    let aborted = false
    const onAbort = () => {
      aborted = true
      void this.forceReset()
    }
    params.signal?.addEventListener("abort", onAbort, { once: true })
    try {
      const msg = await new Promise<Record<string, unknown>>((resolve, reject) => {
        if (params.signal?.aborted) {
          reject(new Error("cancelled"))
          return
        }
        this.pending = { resolve, reject }
        child.stdin.write(
          JSON.stringify({
            type: "digitize",
            id: reqId,
            input: params.sourcePath,
            outDir: params.exportsDir,
            exportWfdb: true,
            exportJson: true,
          }) + "\n"
        )
      })
      if (msg.type === "error") {
        throw new Error(String(msg.error ?? "Clean-room worker digitization failed."))
      }
      if (msg.type !== "ok") {
        throw new Error(`Unexpected clean-room worker response: ${JSON.stringify(msg)}`)
      }
    } catch (err) {
      if (aborted || params.signal?.aborted) {
        throw new Error("cancelled")
      }
      throw err
    } finally {
      params.signal?.removeEventListener("abort", onAbort)
    }
  }

  private async forceReset(): Promise<void> {
    const child = this.child
    this.child = null
    this.configKey = null
    this.readyPromise = null
    const waiter = this.pending
    if (waiter) {
      this.pending = null
      waiter.reject(new Error("cancelled"))
    }
    if (child && child.exitCode === null) {
      this.killGroup(child, "SIGTERM")
      await new Promise<void>((resolve) => {
        const t = setTimeout(() => {
          this.killGroup(child, "SIGKILL")
          resolve()
        }, 3000)
        t.unref()
        child.once("close", () => {
          clearTimeout(t)
          resolve()
        })
      })
    }
  }

  async close(): Promise<void> {
    const child = this.child
    this.child = null
    this.configKey = null
    this.readyPromise = null
    if (!child || child.exitCode !== null) return
    try {
      child.stdin.write(JSON.stringify({ type: "shutdown" }) + "\n")
      child.stdin.end()
    } catch {
      /* Ignore broken pipe on close. */
    }
    await new Promise<void>((resolve) => {
      const t = setTimeout(() => {
        this.killGroup(child, "SIGTERM")
        const t2 = setTimeout(() => {
          this.killGroup(child, "SIGKILL")
          resolve()
        }, 2000)
        t2.unref()
      }, 3000)
      t.unref()
      child.once("close", () => {
        clearTimeout(t)
        resolve()
      })
    })
  }
}

/**
 * Attempt end-to-end neural 3x4 digitization (Clean-Room MIT or DenseGrid TPS + CoaT/VGG19 / Stage 2).
 *
 * Returns `null` when the engine is disabled/unavailable OR when the image is not a
 * standard 3x4+rhythm-II layout (exit code 3), allowing the caller to fall back cleanly
 * to Open-ECG-Digitizer (e.g. for 6x2 scans).
 */
export async function tryNeuralDigitizeRun(
  run: RunRecord,
  verifiedSourceSha256: string,
  options: {
    signal?: AbortSignal
    quality?: CleanroomQuality
    workerSession?: CleanroomWorkerSession
    onResolvedDevice?: (device: string) => void
  } = {}
): Promise<Partial<RunRecord> | null> {
  const requestedQuality: CleanroomQuality = options.quality ?? "fast"
  const decoderMode = configuredNeuralDecoderMode(requestedQuality)
  if (!decoderMode || !run.assets.input) {
    return null
  }

  const sourcePath = path.resolve(WORKSPACE_ROOT, run.assets.input.path)
  const exportsDir = path.join(WORKSPACE_ROOT, "storage", "runs", run.id, "exports")
  await fs.mkdir(exportsDir, { recursive: true })

  const startedAt = performance.now()
  const pyPath = resolveNeuralPythonPath()
  const cleanroomWeights = decoderMode === "cleanroom" ? resolveCleanroomWeights(requestedQuality) : null
  const requestedDevice = process.env.ECG_DIGITIZER_DEVICE ?? "auto"

  if (decoderMode === "cleanroom" && options.workerSession) {
    try {
      await options.workerSession.digitize({
        pyPath,
        scriptPath: resolveCleanroomScriptPath(),
        device: requestedDevice,
        cleanroomWeights,
        sourcePath,
        exportsDir,
        signal: options.signal,
      })
    } catch (error) {
      if (error instanceof CleanroomRuntimeIntegrityError) {
        throw error
      }
      if (options.signal?.aborted) {
        throw error
      }
      return null
    }
  } else {
    const args =
      decoderMode === "cleanroom"
        ? [
            resolveCleanroomScriptPath(),
            sourcePath,
            "--out-dir",
            exportsDir,
            "--device",
            requestedDevice,
            ...buildCleanroomWeightArgs(cleanroomWeights),
            "--export-wfdb",
            "--export-json",
          ]
        : [
            NEURAL_SCRIPT_PATH,
            sourcePath,
            "--out-dir",
            exportsDir,
            "--decoder",
            decoderMode,
            "--layout",
            path.extname(sourcePath).toLowerCase() === ".pdf" ? "auto" : "3x4",
            "--export-wfdb",
            "--export-json",
          ]

    try {
      await execFileAsync(pyPath, args, {
        cwd: WORKSPACE_ROOT,
        signal: options.signal,
        maxBuffer: 10 * 1024 * 1024,
        env: buildCleanroomSubprocessEnv(requestedDevice),
      })
    } catch (error) {
      const code =
        typeof error === "object" && error !== null && "code" in error
          ? (error as { code?: number | string }).code
          : undefined
      const stderr =
        typeof error === "object" && error !== null && "stderr" in error
          ? String((error as { stderr?: unknown }).stderr ?? "")
          : undefined
      const integrityMsg = extractIntegrityError(stderr, code)
      if (integrityMsg) {
        throw new CleanroomRuntimeIntegrityError(integrityMsg)
      }
      // Exit code 3 = explicit LayoutNotSupportedError (e.g., 6x2 scan) -> clean fallback
      if (code === 3) {
        return null
      }
      // Any abort must propagate; unexpected errors also fall back gracefully so uploads are never bricked
      if (options.signal?.aborted) {
        throw error
      }
      return null
    }
  }

  const metadataPath = path.join(exportsDir, "metadata.json")
  const rawMeta = await fs.readFile(metadataPath, "utf8")
  const preprocessingDir = path.join(WORKSPACE_ROOT, "storage", "runs", run.id, "preprocessing")
  await fs.mkdir(preprocessingDir, { recursive: true })
  const provenancePath = path.join(preprocessingDir, "provenance.json")
  await fs.writeFile(provenancePath, rawMeta, "utf8")
  const meta = JSON.parse(rawMeta) as NeuralMetadata
  if (meta.decoder?.device) {
    options.onResolvedDevice?.(meta.decoder.device)
  }
  const [sourceHeight, sourceWidth] = meta.inputShapeHW
  const cq = meta.clinicalQuality
  const layout = meta.layout ?? "standard_3x4_with_r1"
  const isFlagshipCleanroom =
    decoderMode === "cleanroom" &&
    meta.engine !== "ecgparse_vector_pdf_lossless" &&
    (meta.quality === "flagship" || requestedQuality === "flagship" || Boolean(cleanroomWeights?.secondaryDecoder))
  const candidateId =
    meta.engine === "ecgparse_vector_pdf_lossless"
      ? "ecgparse-vector-pdf-lossless"
      : decoderMode === "cleanroom"
        ? isFlagshipCleanroom
          ? "ecgparse-cleanroom-mit-flagship"
          : "ecgparse-cleanroom-mit-v1"
        : decoderMode === "coat_vgg"
          ? "neural-densegrid-coat-vgg19"
          : "neural-densegrid-stage2"
  const candidateLabel =
    meta.engine === "ecgparse_vector_pdf_lossless"
      ? "ECGParse Lossless Vector PDF (MIT)"
      : decoderMode === "cleanroom"
        ? isFlagshipCleanroom
          ? "ECGParse Clean-Room MIT (Flagship 2-Backbone Ensemble)"
          : "ECGParse Clean-Room MIT (Universal Any-Layout)"
        : decoderMode === "coat_vgg"
          ? "DenseGrid TPS + CoaT/VGG19 (1024px)"
          : "DenseGrid TPS + Stage 2 (fast)"

  const refuseAutomaticInterpretation = Boolean(
    cq.refuseAutomaticInterpretation || cq.disposition === "review_required"
  )
  const refusalReasons = Array.isArray(cq.refusalReasons)
    ? cq.refusalReasons.filter((r): r is string => typeof r === "string" && r.length > 0)
    : []
  const uncertaintyScore01 =
    typeof cq.uncertaintyScore01 === "number" && Number.isFinite(cq.uncertaintyScore01)
      ? cq.uncertaintyScore01
      : undefined
  const uncertaintySignals =
    cq.uncertaintySignals && typeof cq.uncertaintySignals === "object" && !Array.isArray(cq.uncertaintySignals)
      ? cq.uncertaintySignals
      : undefined

  // Map clinical quality warnings & per-lead coverage into ECGParse QA schema
  const warnings: DigitizerQaWarning[] = cq.warnings.map((w) => ({
    severity: cq.disposition === "review_required" || refuseAutomaticInterpretation ? "error" : "warning",
    message: w,
  }))
  const qaLeads: Record<string, DigitizerLeadQa> = {}
  for (const [lead, info] of Object.entries(cq.perLead ?? {})) {
    const expected = lead === "II" ? 5000 : 1250
    const finiteSamples = Math.round(info.coverage * expected)
    const missingSamples = Math.max(0, expected - finiteSamples)
    qaLeads[lead] = {
      expectedSamples: expected,
      finiteSamples,
      missingSamples,
      maxGapSamples: 0,
      outsideSegmentSamples: 0,
    }
  }

  const shortRmse = cq.physicsSelfChecks?.shortVsLongII.rmseUv ?? null
  const einthovenRmse = cq.physicsSelfChecks?.einthovenIPlusIIIvsII.rmseUv ?? null
  const gridFrac = cq.geometry?.gridFraction ?? 1
  const physicsSummary = [
    shortRmse !== null ? `Short-vs-Long II ${shortRmse.toFixed(1)} µV` : null,
    einthovenRmse !== null ? `Einthoven ${einthovenRmse.toFixed(1)} µV` : null,
    cq.geometry ? `grid ${cq.geometry.gridObserved}/${cq.geometry.gridTotal}` : meta.engine,
  ]
    .filter(Boolean)
    .join(", ")

  const qaPassed = cq.disposition !== "review_required" && !refuseAutomaticInterpretation
  const runtimeMs = Math.round(performance.now() - startedAt)

  const [diagnostic, paperRender, canonicalCsv, segmentsCsv, uncertaintyCsv, provenanceJson] =
    await Promise.all([
      signedAsset(
        "Untouched-source trace overlay",
        path.join(exportsDir, "source-overlay.png"),
        "image/png",
        verifiedSourceSha256
      ),
      signedAsset(
        "ECG-paper render",
        path.join(exportsDir, "paper-render.png"),
        "image/png",
        verifiedSourceSha256
      ),
      signedAsset(
        "Canonical CSV",
        path.join(exportsDir, "canonical-uv.csv"),
        "text/csv; charset=utf-8",
        verifiedSourceSha256
      ),
      signedAsset(
        "Compact 500 Hz CSV",
        path.join(exportsDir, "segments-500hz.csv"),
        "text/csv; charset=utf-8",
        verifiedSourceSha256
      ),
      signedAsset(
        "Sample-level uncertainty",
        path.join(exportsDir, "uncertainty-500hz.csv"),
        "text/csv; charset=utf-8",
        verifiedSourceSha256
      ),
      signedAsset(
        "Digitization metadata & clinical quality",
        provenancePath,
        "application/json; charset=utf-8",
        verifiedSourceSha256
      ),
    ])

  const wfdbHeaPath = path.join(exportsDir, "digitized_ecg.hea")
  const wfdbDatPath = path.join(exportsDir, "digitized_ecg.dat")
  const downstreamJsonPath = path.join(exportsDir, "downstream-ecg.json")
  const [wfdbHeader, wfdbSignal, downstreamJson] = await Promise.all([
    existsSync(wfdbHeaPath)
      ? signedAsset("PhysioNet WFDB Header (.hea)", wfdbHeaPath, "text/plain; charset=utf-8", verifiedSourceSha256)
      : Promise.resolve(undefined),
    existsSync(wfdbDatPath)
      ? signedAsset("PhysioNet WFDB Signal (.dat)", wfdbDatPath, "application/octet-stream", verifiedSourceSha256)
      : Promise.resolve(undefined),
    existsSync(downstreamJsonPath)
      ? signedAsset("Downstream Medical JSON", downstreamJsonPath, "application/json; charset=utf-8", verifiedSourceSha256)
      : Promise.resolve(undefined),
  ])

  const confidenceReasons: string[] = []
  if (cq.warnings.length > 0) {
    confidenceReasons.push(...cq.warnings)
  }
  for (const reason of refusalReasons) {
    if (!confidenceReasons.includes(reason)) {
      confidenceReasons.push(reason)
    }
  }

  const paperSpeed = meta.calibration?.paperSpeedMmPerSecond ?? 25
  const gainMmPerMv = meta.calibration?.gainMmPerMv ?? 10
  const effectiveSampleRateHz = meta.calibration?.effectiveSampleRateHz ?? 500
  const calibrationConfidence = Number(
    (meta.calibration?.confidence ?? gridFrac).toFixed(4)
  )

  return {
    status: "needs_review",
    publicationDecision: {
      policyId: DIGITIZER_POLICY_ID,
      policyVersion: DIGITIZER_POLICY_VERSION,
      outcome: "needs_review",
      reasonCode: cq.disposition === "usable" && !refuseAutomaticInterpretation ? "source_verified" : "reviewable_constrained",
      candidateId,
    },
    message:
      refuseAutomaticInterpretation
        ? `ECGParse Neural (${candidateLabel}) flagged automatic interpretation refusal (${refusalReasons.join(", ") || cq.disposition}; ${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Source comparison is required before clinical use.`
        : cq.disposition === "usable"
          ? `ECGParse Neural (${candidateLabel}) completed locally (${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Visual verification against the source overlay is required before clinical use.`
          : `ECGParse Neural (${candidateLabel}) completed with ${cq.warnings.length} clinical quality warning(s) (${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Compare the source overlay before clinical use.`,
    layout,
    layoutCost: Number((1 - gridFrac).toFixed(4)),
    sampleRateHz: 500,
    effectiveSampleRateHz,
    paperSpeedMmPerSecond: paperSpeed,
    gainMmPerMv,
    calibrationConfidence,
    leadCount: 12,
    selectedCandidateId: candidateId,
    digitizer: {
      engine:
        meta.engine === "ecgparse_vector_pdf_lossless"
          ? "ECGParse-Vector-PDF-MIT"
          : decoderMode === "cleanroom"
            ? "ECGParse-CleanRoom-MIT"
            : "ECGParse-Neural-3x4",
      selectedCandidateId: candidateId,
      candidates: [
        {
          id: candidateId,
          label: candidateLabel,
          selected: true,
          status: "completed",
          parameters: {
            resampleSize: decoderMode === "stage2" ? 1696 : 1024,
            rotateOnResample: true,
            inputVariant: "original",
            planningPhase: "core",
          },
          layout,
          layoutCost: Number((1 - gridFrac).toFixed(4)),
          effectiveSampleRateHz,
          runtimeMs,
          qa: {
            passed: qaPassed,
            summary: `${cq.disposition} (${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary})`,
            warnings,
            leads: qaLeads,
            refuseAutomaticInterpretation,
            ...(refusalReasons.length > 0 ? { refusalReasons } : {}),
            ...(uncertaintyScore01 !== undefined ? { uncertaintyScore01 } : {}),
            ...(uncertaintySignals ? { uncertaintySignals } : {}),
          },
        },
      ],
    },
    reliability: {
      version: 1,
      originalPreserved: true,
      morphologyReconstructed: false,
      sourceSha256: verifiedSourceSha256,
      sourceWidth,
      sourceHeight,
      annotationMaskedPixels: 0,
      annotationMaskedFraction: 0,
      annotationComponents: [],
      nominalSampleRateHz: 500,
      effectiveSampleRateHz,
      uncertainSampleCount: meta.uncertaintySummary?.uncertainSampleCount ?? 0,
      missingSampleCount: meta.uncertaintySummary?.missingSampleCount ?? 0,
      confidence: cq.disposition === "usable" && !refuseAutomaticInterpretation ? "standard" : "lower",
      ...(confidenceReasons.length > 0 ? { confidenceReasons } : {}),
      refuseAutomaticInterpretation,
      ...(refusalReasons.length > 0 ? { refusalReasons } : {}),
      ...(uncertaintyScore01 !== undefined ? { uncertaintyScore01 } : {}),
      ...(uncertaintySignals ? { uncertaintySignals } : {}),
      reviewRequired: true,
    },
    assets: {
      ...run.assets,
      diagnostic,
      paperRender,
      canonicalCsv,
      segmentsCsv,
      uncertaintyCsv,
      ...(wfdbHeader ? { wfdbHeader } : {}),
      ...(wfdbSignal ? { wfdbSignal } : {}),
      ...(downstreamJson ? { downstreamJson } : {}),
      provenanceJson,
    },
    updatedAt: new Date().toISOString(),
  }
}
