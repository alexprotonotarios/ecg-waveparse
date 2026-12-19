import { execFile } from "node:child_process"
import { createHash } from "node:crypto"
import { promises as fs } from "node:fs"
import path from "node:path"
import { calibrationEvidence, preferUnmaskedSourceGeometry, preserveCalibratedSourceGeometry, segmentSourceRegion, sourceTransformChain, transformPoint, shouldUseSourceGridNativeMode, shouldInspectUnmaskedSourceGeometry } from "@/lib/digitizer/geometry-evidence"
import { canCaptureDecoderCoordinates, candidatePreparationMatchesRequest, parseCandidatePreparation, type CandidatePreparationReceipt } from "@/lib/digitizer/candidate-preparation"
import { canUseSourceRhythmAssignment, SOURCE_RHYTHM_ASSIGNMENT_METHOD, validateSourceRhythmAssignment, type SourceRhythmAssignmentEvidence } from "@/lib/digitizer/source-rhythm-assignment"
import { directContributor, intervalLineage, validateIntervalLineage, type IntervalLineage } from "@/lib/digitizer/lineage"
import { candidateAncestry } from "@/lib/digitizer/candidate-ancestry"
import { bindPrintedCalibrationSource, calibrationIsUsable, calibrationPublicationBlock } from "@/lib/digitizer/calibration-settings"
import { validateSourceGridEvidence } from "@/lib/digitizer/source-grid-contract"
import { beginSelectionPredicate, SelectionEvidenceRecorder, type SelectionDiagnostics } from "@/lib/digitizer/selection-evidence"
import { retainSourcePhotoDiagnostic } from "@/lib/digitizer/source-photo-fallback"
import { retainCandidateTraceDiagnostic } from "@/lib/digitizer/candidate-trace-recovery"
import { buildProvisionalTracePlan, collectProvisionalTraceCandidates, expectedProvisionalLeads } from "@/lib/digitizer/provisional-trace-plan"
import { applySourceTimePublication, sourceTimePublicationEligible, type PublicationUncertaintyRow, type SourceTimeManifest } from "@/lib/digitizer/source-time-publication"
import { tryNeuralDigitizeRun, type CleanroomWorkerSession } from "@/lib/neural-digitizer"
import { promisify } from "node:util"

import type {
  AnnotationComponent,
  DigitizerCandidateSummary,
  DigitizerCandidateScoreBreakdown,
  DigitizerComputeDevice,
  DigitizerInputVariant,
  DigitizerLeadQa,
  DigitizerPanelTimingCorrection,
  DigitizerPipelineEvidence,
  DigitizerQa,
  DigitizerQaWarning,
  DigitizerReliabilitySummary,
  DigitizerSourceFidelitySummary,
  DigitizerStabilityEvidence,
  DigitizerVectorizer,
  RunAsset,
  RunAssetKey,
  RunRecord,
} from "@/lib/runs"
import {
  readVerifiedRunAsset,
  readVerifiedRunSource,
} from "@/lib/runs"
import {
  ECG_LAYOUTS as LAYOUT_ROWS,
  ECG_LEADS as LEAD_ORDER,
  LAYOUT_COLUMNS,
  PAGE_DURATION_SECONDS,
  PARTIAL_LAYOUT_LEADS,
  SAMPLE_RATE_HZ,
} from "@/lib/digitizer/domain"
import {
  candidateCapabilities,
  candidateKind,
  isBaselineSourceModelCandidate,
} from "@/lib/digitizer/candidate-capabilities"
import {
  analyzeCandidatePlanningContext,
  buildPrimaryCandidatePlan,
  candidatePlanningPhase,
  candidateScheduleReason,
  semanticLeadIdentityParameters,
  type CandidatePlanningContext,
  type DigitizerCandidateConfig,
  type NativeGridLayoutConstraint,
} from "@/lib/digitizer/candidate-plan"
import {
  parseLayoutGeometryReport,
  parseNativeExtractionReport,
  parsePreprocessingReport,
  type LayoutGeometryReport,
  type PreparedRunInput,
  type PreprocessingReport,
  type RasterCropBox,
} from "@/lib/digitizer/contracts"
import {
  DIGITIZER_POLICY,
  DIGITIZER_POLICY_EVIDENCE_BASIS,
  DIGITIZER_POLICY_ID,
  DIGITIZER_POLICY_VERSION,
} from "@/lib/digitizer/policy"
import {
  SELECTOR_CALIBRATION_PROFILE_ID,
  SELECTOR_CALIBRATION_TRAINING,
  selectorCalibrationEvidence,
} from "@/lib/digitizer/selector-calibration"
import {
  retainReviewableOutputWithAdvisoryQuality,
  resolvePublicationDecision,
  type PublicationReasonCode,
} from "@/lib/digitizer/publication-policy"
import { normalizeSupportedEcgLayout } from "@/lib/ecg-layouts"
import { EvidenceContractError, sourceTimingEvidenceState } from "@/lib/digitizer/physical-contracts"
import { buildSegmentEvidence, signalSupport, type SegmentDescriptor } from "@/lib/digitizer/segment-evidence"

const execFileAsync = promisify(execFile)

import { RESOURCE_ROOT, WORKSPACE_ROOT as ROOT_DIR } from "@/lib/runtime-paths"
const DISAGREEMENT_THRESHOLD_UV = DIGITIZER_POLICY.disagreementThresholdUv
const ALIGNMENT_RADIUS_SAMPLES = DIGITIZER_POLICY.alignmentRadiusSamples
const ALIGNMENT_TIME_SCALES = DIGITIZER_POLICY.alignmentTimeScales
const ALIGNMENT_TRIM_FRACTION = DIGITIZER_POLICY.alignmentTrimFraction
const ALIGNMENT_SEARCH_MAX_SAMPLES = DIGITIZER_POLICY.alignmentSearchMaxSamples
const MIN_SCORABLE_LEAD_SAMPLES = DIGITIZER_POLICY.minimumScorableLeadSamples
const MIN_SCORABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumScorableLeadCoverage
const MIN_PUBLISHABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumPublishableLeadCoverage
const MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE =
  DIGITIZER_POLICY.minimumSourceVerifiedBoundaryCoverage
const MIN_REVIEWABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumReviewableLeadCoverage
const MIN_REVIEW_LAYOUT_CONFIDENCE = DIGITIZER_POLICY.minimumReviewLayoutConfidence
const MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE =
  DIGITIZER_POLICY.minimumNativeReviewLayoutConfidence
const MIN_NATIVE_REVIEW_EVIDENCE_MEDIAN =
  DIGITIZER_POLICY.minimumNativeReviewEvidenceMedian
const MIN_NATIVE_REVIEW_EVIDENCE_P10 = DIGITIZER_POLICY.minimumNativeReviewEvidenceP10
const LOW_RESOLUTION_NATIVE_CORROBORATION_MAX_DIMENSION =
  DIGITIZER_POLICY.lowResolutionNativeMaxDimension
const LOW_RESOLUTION_NATIVE_CORROBORATION_MEDIAN_RMSE_UV =
  DIGITIZER_POLICY.lowResolutionNativeMedianRmseUv
const LOW_RESOLUTION_NATIVE_CORROBORATION_LEAD_RMSE_UV =
  DIGITIZER_POLICY.lowResolutionNativeLeadRmseUv
const LOW_RESOLUTION_NATIVE_CORROBORATION_MINIMUM_LEADS =
  DIGITIZER_POLICY.lowResolutionNativeMinimumLeads
const LOW_RESOLUTION_NATIVE_CORROBORATION_JUMP_MARGIN =
  DIGITIZER_POLICY.lowResolutionNativeJumpMargin
const MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE =
  DIGITIZER_POLICY.minimumGeometry3x4Confidence
const MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE =
  DIGITIZER_POLICY.minimumGeometry6x2Confidence
const MIN_REVIEW_LAYOUT_LEAD_FRACTION = DIGITIZER_POLICY.minimumReviewLayoutLeadFraction
const MIN_ROBUST_LEAD_AMPLITUDE_UV = DIGITIZER_POLICY.minimumRobustLeadAmplitudeUv
const CONSTRAINED_PANEL_START_MASK_FRACTION =
  DIGITIZER_POLICY.constrainedPanelStartMaskFraction
const CONSTRAINED_PANEL_END_MASK_FRACTION =
  DIGITIZER_POLICY.constrainedPanelEndMaskFraction
const MIN_NATIVE_MODEL_INPUT_DIMENSION = DIGITIZER_POLICY.minimumNativeModelInputDimension
const ANNOTATION_OUTPUT_MARGIN_FRACTION = DIGITIZER_POLICY.annotationOutputMarginFraction
const BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION =
  DIGITIZER_POLICY.blueAnnotationOutputMarginFraction
const LEAD_FUSION_CANDIDATE_ID = "lead-fusion"
const PEER_GAP_REPAIR_CANDIDATE_ID = "peer-gap-repair"
const MAX_PEER_GAP_REPAIR_SAMPLES = DIGITIZER_POLICY.maximumPeerGapRepairSamples
const SIX_BY_TWO_RHYTHM_COMPOSITE_PREFIX = "six-by-two-rhythm-composite"
const LABEL_CONFIRMED_RETRY_LAYOUTS = [
  "standard_3x4_with_r1",
  "standard_3x4_with_r2",
  "standard_3x4_with_r3",
  "cabrera_12x1",
  "standard_6x1_limb_constrained",
  "cabrera_6x1_limb_constrained",
  "precordial_6x1_constrained",
] as const
const PAPER_RENDERER_PATH = path.join(RESOURCE_ROOT, "output", "render_digitized_paper.py")
const INPUT_PREPARER_PATH = path.join(RESOURCE_ROOT, "scripts", "prepare_ecg_input.py")
const LAYOUT_DETECTOR_PATH = path.join(RESOURCE_ROOT, "scripts", "detect_ecg_layout.py")
const NATIVE_GRID_DIGITIZER_PATH = path.join(
  /*turbopackIgnore: true*/ RESOURCE_ROOT,
  "ecg_pipeline",
  "native_grid_digitizer.py"
)
const RELIABLE_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layouts_reliable.yml"
)
const STANDARD_3X4_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_3x4.yml"
)
const STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_3x4_with_r1.yml"
)
const STANDARD_6X2_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_6x2.yml"
)
const STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_6x2_with_r1_ignored.yml"
)
const STANDARD_12X1_LAYOUT_CONFIG_PATH = path.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_12x1.yml"
)
const DIRECT_DIGITIZER_EXTENSIONS = [".png", ".jpg", ".jpeg"]
const CONVERTIBLE_DIGITIZER_EXTENSIONS = [".webp", ".tif", ".tiff"]
const NEURAL_INFERENCE_CONCURRENCY = parseBoundedInteger(
  process.env.ECG_DIGITIZER_NEURAL_CONCURRENCY,
  1,
  1,
  8
)
const NATIVE_EXTRACTION_CONCURRENCY = parseBoundedInteger(
  process.env.ECG_DIGITIZER_NATIVE_CONCURRENCY,
  1,
  1,
  4
)
const PREPROCESSING_PERMITS = parseBoundedInteger(
  process.env.ECG_DIGITIZER_PREPROCESSING_PERMITS,
  3,
  1,
  8
)
const PREPROCESSING_ATTEMPTS = [3200, 2400] as const
const PREPROCESSING_TIMEOUT_MS = 180_000
// Portable OCR on physical scans can exceed one minute on CPU (D208).
// Keep layout work bounded and cancellable within the overall job deadline.
const LAYOUT_DETECTION_TIMEOUT_MS = 180_000
// Source-label-grid OCR exceeded 60 seconds on the supported Linux CPU path
// (D212). Other native modes retain their existing one-minute bound.
const SOURCE_LABEL_GRID_NATIVE_TIMEOUT_MS = 180_000

class AsyncSemaphore {
  private active = 0
  private readonly waiting: Array<{
    weight: number
    resolve: (release: () => void) => void
  }> = []

  constructor(private readonly limit: number) {}

  acquire(requestedWeight = 1): Promise<() => void> {
    const weight = Math.max(1, Math.min(this.limit, requestedWeight))
    if (this.waiting.length === 0 && this.active + weight <= this.limit) {
      this.active += weight
      return Promise.resolve(this.releaseFunction(weight))
    }
    return new Promise((resolve) => this.waiting.push({ weight, resolve }))
  }

  private releaseFunction(weight: number) {
    let released = false
    return () => {
      if (released) return
      released = true
      this.active -= weight
      while (this.waiting.length > 0) {
        const next = this.waiting[0]
        if (this.active + next.weight > this.limit) break
        this.waiting.shift()
        this.active += next.weight
        next.resolve(this.releaseFunction(next.weight))
      }
    }
  }
}

const neuralInferenceSemaphore = new AsyncSemaphore(
  NEURAL_INFERENCE_CONCURRENCY
)
const nativeExtractionSemaphore = new AsyncSemaphore(
  NATIVE_EXTRACTION_CONCURRENCY
)
const preprocessingSemaphore = new AsyncSemaphore(PREPROCESSING_PERMITS)

function parseBoundedInteger(
  value: string | undefined,
  fallback: number,
  minimum: number,
  maximum: number
) {
  const parsed = value ? Number.parseInt(value, 10) : fallback
  return Number.isSafeInteger(parsed) && parsed >= minimum && parsed <= maximum
    ? parsed
    : fallback
}

type CanonicalCsv = {
  leads: string[]
  rows: number[][]
}

type CandidateResult = DigitizerCandidateSummary & {
  inputPreparation?: CandidatePreparationReceipt
  decoderCoordinatePath?: string
  panelObservationPath?: string
  sourceCoordinatePath?: string
  sourceCoordinateEvidence?: {
    sha256: string
    sourceSha256: string
    rawCanonicalSha256: string
    coordinateScope: "original_source_raster"
    preparationCorrespondenceVerified: true
    physicalTimingVerified: false
    waveformChanged: false
    sourceRhythmAssignment?: SourceRhythmAssignmentEvidence
  }
  canonicalPath?: string
  diagnosticPath?: string
  metadataPath?: string
  sourceFidelityPath?: string
  score: number
  scoreBreakdown?: DigitizerCandidateScoreBreakdown
  canonical?: CanonicalCsv
  featureCacheHit?: boolean
}

const LEAD_ALIGNMENT_RMSE_CACHE = new WeakMap<
  CandidateResult,
  WeakMap<CandidateResult, Map<string, number>>
>()

type UncertaintyRow = PublicationUncertaintyRow

type PublishedCandidateResult = {
  assets: Partial<Record<RunAssetKey, RunAsset>>
  reliability: DigitizerReliabilitySummary
}

type DigitizerExecutionOptions = {
  signal?: AbortSignal
  candidateMode?: "production" | "exhaustive" | "trace"
  quality?: "fast" | "flagship"
  workerSession?: CleanroomWorkerSession
  onResolvedDevice?: (device: string) => void
  onStage?: (stage: string, durationMs: number) => void
}

function subprocessEnvironment(
  device?: string,
  hostPlatform: NodeJS.Platform = process.platform
): NodeJS.ProcessEnv {
  const environment = { ...process.env }
  delete environment.CUES_ECG_DIGITIZER_WORKER_SECRET
  // Extraction writes files and must never initialize a desktop GUI backend.
  environment.MPLBACKEND = "Agg"
  environment.MPLCONFIGDIR ||= path.join(ROOT_DIR, ".cache", "matplotlib")
  environment.PYTHONPATH = [RESOURCE_ROOT, environment.PYTHONPATH]
    .filter(Boolean)
    .join(path.delimiter)
  if (hostPlatform === "darwin" && device === "cpu") {
    // These short-lived inference processes must release large temporary CPU
    // matrices instead of retaining them in Apple's allocator cache.
    environment.MallocLargeCache = "0"
  }
  return environment
}

export async function digitizeRun(
  run: RunRecord,
  options: DigitizerExecutionOptions = {}
): Promise<Partial<RunRecord>> {
  const inputAsset = run.assets.input

  if (!inputAsset) {
    return {
      status: "failed",
      message: "No uploaded ECG file was found for this run.",
      updatedAt: new Date().toISOString(),
    }
  }

  let verifiedSourceSha256: string
  try {
    const verifiedSource = await readVerifiedRunSource(run)
    verifiedSourceSha256 = verifiedSource.sha256
  } catch (error) {
    return {
      status: "failed",
      message:
        error instanceof Error
          ? `Source integrity verification failed: ${error.message}`
          : "Source integrity verification failed.",
      updatedAt: new Date().toISOString(),
    }
  }

  const cleanroomOnly = process.env.WAVEPARSE_CLEANROOM_ONLY === "1"
  if (cleanroomOnly && (options.candidateMode === "trace" || options.candidateMode === "exhaustive")) {
    return {
      status: "failed",
      message:
        "Legacy provisional trace mode was removed in WaveParse v0.5.0+ with the Open-ECG-Digitizer fallback; use default production mode.",
      updatedAt: new Date().toISOString(),
    }
  }

  if (options.candidateMode !== "trace" && options.candidateMode !== "exhaustive") {
    const neuralStarted = performance.now()
    const neuralResult = await tryNeuralDigitizeRun(run, verifiedSourceSha256, {
      signal: options.signal,
      quality: options.quality,
      workerSession: options.workerSession,
      onResolvedDevice: options.onResolvedDevice,
    })
    if (neuralResult) {
      options.onStage?.("neural_3x4_digitizer", performance.now() - neuralStarted)
      return neuralResult
    }
    if (cleanroomOnly) {
      return {
        status: "failed",
        message: "WaveParse clean-room MIT digitization did not produce a usable result; source image preserved.",
        updatedAt: new Date().toISOString(),
      }
    }
  }

  const availabilityMessage = await checkDigitizerAvailable()
  if (availabilityMessage) {
    return {
      status: "pending_digitizer",
      message: availabilityMessage,
      updatedAt: new Date().toISOString(),
    }
  }

  let device: DigitizerComputeDevice
  try {
    device = await resolveDigitizerDevice()
  } catch (error) {
    return {
      status: "failed",
      message:
        error instanceof Error
          ? `Digitizer compute device configuration failed: ${error.message}`
          : "Digitizer compute device configuration failed.",
      updatedAt: new Date().toISOString(),
    }
  }

  let prepared: PreparedRunInput
  const preparationStarted = performance.now()
  try {
    prepared = await prepareRunInput(run, inputAsset, options.signal)
    if (prepared.report.sourceSha256 !== verifiedSourceSha256) {
      throw new Error(
        "The source image changed after admission and before deterministic preparation completed."
      )
    }
  } catch (error) {
    return {
      status: "failed",
      message:
        error instanceof Error
          ? `Deterministic input preparation failed: ${error.message}`
          : "Deterministic input preparation failed.",
      updatedAt: new Date().toISOString(),
    }
  }

  options.onStage?.("preprocessing",performance.now()-preparationStarted)
  const exhaustiveMode = options.candidateMode === "exhaustive"
  const layoutStarted=performance.now()
  const geometry = await detectLayoutGeometry(prepared, options.signal)
  options.onStage?.("ocr_and_layout",performance.now()-layoutStarted)
  if (options.candidateMode === "trace") {
    const started = performance.now()
    const candidates = await collectProvisionalTraceCandidates(
      buildProvisionalTracePlan(prepared.report, geometry, device),
      config => runCandidate(run, prepared, config, options.signal, geometry, true),
      expectedProvisionalLeads(geometry), options.signal)
    options.onStage?.("provisional_trace_search", performance.now() - started)
    const failure: Partial<RunRecord> = {
      status: "failed",
      publicationDecision: { policyId: DIGITIZER_POLICY_ID, policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed", reasonCode: "semantic_identity_unconfirmed" },
      message: "Provisional tracing requires source comparison before measurements.",
      digitizer: { engine: "Open-ECG-Digitizer", candidates: candidates.map(publicCandidate) },
      assets: { ...run.assets, ...await preprocessingRunAssets(prepared) },
      updatedAt: new Date().toISOString(),
    }
    return await retainFailedRunPhotoDiagnostic(run, prepared, failure, options, candidates) ?? failure
  }
  const planning = analyzeCandidatePlanningContext(prepared.report, geometry)
  const calibrationBlock = calibrationPublicationBlock(geometry.calibration)
  // Calibration constrains measurements, while a provisional trace can still
  // be recovered with explicitly unverified timing and amplitudes.
  const {
    adaptivePreprocessingEligible,
    lowResolutionNativeUpscaleTarget,
    constrainedInputVariant,
    nativeGridLayout,
    nativeGridInputVariant,
  } = planning
  const [
    nativeGridCandidate,
    preprocessedNativeGridCandidate,
    upscaledPreprocessedNativeGridCandidate,
  ] =
    nativeGridLayout
      ? await Promise.all([
          runNativeGridCandidate(
            run,
            prepared,
            geometry,
            nativeGridInputVariant,
            nativeGridLayout,
            false,
            false,
            options.signal
          ),
          exhaustiveMode || adaptivePreprocessingEligible
            ? runNativeGridCandidate(
                run,
                prepared,
                geometry,
                "preprocessed",
                nativeGridLayout,
                true,
                adaptivePreprocessingEligible,
                options.signal
              )
            : Promise.resolve(undefined),
          adaptivePreprocessingEligible && lowResolutionNativeUpscaleTarget
            ? runNativeGridCandidate(
                run,
                prepared,
                geometry,
                "preprocessed",
                nativeGridLayout,
                true,
                adaptivePreprocessingEligible,
                options.signal,
                lowResolutionNativeUpscaleTarget
              )
            : Promise.resolve(undefined),
        ])
      : [undefined, undefined, undefined]
  const nativeGridCandidates = [
    nativeGridCandidate,
    preprocessedNativeGridCandidate,
    upscaledPreprocessedNativeGridCandidate,
  ].filter((candidate): candidate is CandidateResult => Boolean(candidate))
  const nativeGridStructurallyComplete = nativeGridCandidates.some(
    (candidate) =>
      candidate.sourceFidelity?.passed &&
      LEAD_ORDER.every((lead) => candidateHasPublishableLead(candidate, lead))
  )
  const candidates: CandidateResult[] = [...nativeGridCandidates]
  const sourceCalibration = validatedCalibration(geometry)
  let productionNeuralCandidateCount = 0
  const runProductionCandidate = async (
    candidate: DigitizerCandidateConfig
  ): Promise<CandidateResult | undefined> => {
    if (
      !exhaustiveMode &&
      productionNeuralCandidateCount >=
        DIGITIZER_POLICY.maximumProductionNeuralCandidates
    ) {
      return undefined
    }
    productionNeuralCandidateCount += 1
    return runCandidate(
      run,
      prepared,
      {
        ...candidate,
        ...(sourceCalibration && sourceCalibration.gainMmPerMv !== 10
          ? { gainMmPerMv: sourceCalibration.gainMmPerMv }
          : {}),
        planningPhase:
          candidate.planningPhase ?? (exhaustiveMode ? "exhaustive" : "recovery"),
        scheduleReason:
          candidate.scheduleReason ??
          (exhaustiveMode
            ? "exhaustive candidate"
            : "dynamic specialist recovery within the production budget"),
      },
      options.signal,
      geometry
    )
  }
  const primaryPlan = buildPrimaryCandidatePlan({
    context: planning,
    geometry,
    exhaustiveMode,
    device,
    annotationMasked: prepared.report.annotationMask.maskedPixels > 0,
  })
  const corePlan = primaryPlan
    .filter((candidate) => candidatePlanningPhase(candidate) === "core")
    .slice(0, DIGITIZER_POLICY.maximumProductionCoreCandidates)
  const expandedPlan = primaryPlan.filter(
    (candidate) => candidatePlanningPhase(candidate) !== "core"
  )
  for (const candidate of corePlan) {
    const result = await runProductionCandidate({
      ...candidate,
      planningPhase: candidatePlanningPhase(candidate),
      scheduleReason: candidateScheduleReason(candidate, planning),
    })
    if (result) candidates.push(result)
  }
  const coreAgreementReached = hasIndependentCompleteAgreement(candidates)
  if (exhaustiveMode || !coreAgreementReached) {
    for (const candidate of expandedPlan) {
      const result = await runProductionCandidate({
        ...candidate,
        planningPhase: candidatePlanningPhase(candidate),
        scheduleReason: candidateScheduleReason(candidate, planning),
      })
      if (result) candidates.push(result)
    }
  }
  const defaultCandidate = candidates.find((candidate) =>
    isBaselineSourceModelCandidate(candidate.parameters)
  )

  if (
    exhaustiveMode ||
    (!nativeGridStructurallyComplete &&
      defaultCandidate?.status === "completed" &&
      !defaultCandidate.qa?.passed)
  ) {
    const thresholdRetry = await runProductionCandidate({
      kind: "source-model",
      id: "label-thresh-005",
      label: "Retry: lower signal threshold",
      resampleSize: 1500,
      labelThresh: 0.05,
      inputVariant: "original",
      vectorizer: "probability-centroid",
      device,
    })
    if (thresholdRetry) candidates.push(thresholdRetry)
  }

  if (!exhaustiveMode) {
    for (const layoutConstraint of LABEL_CONFIRMED_RETRY_LAYOUTS) {
      const hint = candidates
        .filter(
          (candidate) =>
            candidate.status === "completed" &&
            normalizeQaLayout(candidate.layout) === normalizeQaLayout(layoutConstraint) &&
            Number.isFinite(candidate.layoutCost) &&
            (candidate.layoutCost ?? Number.POSITIVE_INFINITY) <= 0.75
        )
        .sort(
          (a, b) =>
            (a.layoutCost ?? Number.POSITIVE_INFINITY) -
              (b.layoutCost ?? Number.POSITIVE_INFINITY) ||
            a.score - b.score
        )[0]
      if (!hint) continue
      const inputVariant =
        hint.parameters.inputVariant === "preprocessed" &&
        hint.parameters.adaptivePreprocessingEligible !== true
          ? constrainedInputVariant
          : (hint.parameters.inputVariant ?? constrainedInputVariant)
      for (const retry of [
        {
          suffix: "centroid-1500",
          resampleSize: 1500,
          vectorizer: "probability-centroid" as const,
        },
        {
          suffix: "path-2200",
          resampleSize: 2200,
          vectorizer: "dynamic-path" as const,
        },
      ]) {
        const layoutRetry = await runProductionCandidate({
          kind: "geometry-constrained",
          id: `label-confirmed-${layoutConstraint}-${retry.suffix}`,
          label: `Label-confirmed ${layoutConstraint} ${retry.vectorizer} extraction`,
          resampleSize: retry.resampleSize,
          upscaleToMaxDimension: retry.resampleSize,
          darkInkEnhancement: true,
          layoutConstraint,
          maximumLayoutCost: 0.75,
          ...(inputVariant === "preprocessed"
            ? {
                adaptivePreprocessingEligible:
                  hint.parameters.adaptivePreprocessingEligible,
              }
            : {}),
          inputVariant,
          vectorizer: retry.vectorizer,
          device,
        })
        if (layoutRetry) candidates.push(layoutRetry)
      }
    }
  }

  if (
    exhaustiveMode ||
    !candidates.some(candidateHasAllScorableLeads)
  ) {
    if (geometry.layoutHint === "standard_6x2_with_r1_ignored") {
      if (exhaustiveMode || !nativeGridCandidate?.sourceFidelity?.passed) {
        const cropBoxes = sixByTwoPanelCropBoxes(prepared.report, geometry)
        const fallbackGroups = [
          {
            suffix: "path-local-ink-24-1500",
            vectorizer: "dynamic-path" as const,
            darkInkEnhancement: true,
            darkInkSupportRadius: 24,
            labelThresh: undefined,
          },
          {
            suffix: "path-local-ink-40-1500",
            vectorizer: "dynamic-path" as const,
            darkInkEnhancement: true,
            darkInkSupportRadius: 40,
            labelThresh: 0.02,
          },
        ]
        for (const fallback of fallbackGroups) {
          const left = await runProductionCandidate({
              kind: "panel-component",
              id: `six-by-two-rhythm-limb-${fallback.suffix}`,
              label: "6 × 2 + rhythm left-panel extraction",
              resampleSize: 1500,
              upscaleToMaxDimension: 1500,
              darkInkEnhancement: fallback.darkInkEnhancement,
              darkInkSupportRadius: fallback.darkInkSupportRadius,
              ...(fallback.labelThresh !== undefined
                ? { labelThresh: fallback.labelThresh }
                : {}),
              layoutConstraint: "standard_6x1_limb_constrained",
              maximumLayoutCost: 1,
              cropBox: cropBoxes.left,
              inputVariant: constrainedInputVariant,
              vectorizer: fallback.vectorizer,
              device,
          })
          const right = await runProductionCandidate({
              kind: "panel-component",
              id: `six-by-two-rhythm-precordial-${fallback.suffix}`,
              label: "6 × 2 + rhythm right-panel extraction",
              resampleSize: 1500,
              upscaleToMaxDimension: 1500,
              darkInkEnhancement: fallback.darkInkEnhancement,
              darkInkSupportRadius: fallback.darkInkSupportRadius,
              ...(fallback.labelThresh !== undefined
                ? { labelThresh: fallback.labelThresh }
                : {}),
              layoutConstraint: "precordial_6x1_constrained",
              maximumLayoutCost: 1,
              cropBox: cropBoxes.right,
              inputVariant: constrainedInputVariant,
              vectorizer: fallback.vectorizer,
              device,
          })
          if (!left || !right) break
          candidates.push(left, right)
          candidates.push(
            await buildSixByTwoRhythmCompositeCandidate({
              run,
              prepared,
              left,
              right,
              suffix: fallback.suffix,
              vectorizer: fallback.vectorizer,
              darkInkEnhancement: fallback.darkInkEnhancement,
              darkInkSupportRadius: fallback.darkInkSupportRadius,
              labelThresh: fallback.labelThresh,
              device,
              signal: options.signal,
            })
          )
        }
      }
    }
  }

  if (
    !exhaustiveMode &&
    !candidates.some(candidateHasAllScorableLeads) &&
    geometry.compoundPanels &&
    geometry.compoundPanels.confidence >= 0.08
  ) {
    const panels = geometry.compoundPanels
    for (const limbConvention of ["standard", "cabrera"] as const) {
      const limbConstraint =
        limbConvention === "cabrera"
          ? "cabrera_6x1_limb_constrained"
          : "standard_6x1_limb_constrained"
      const limb = await runProductionCandidate({
          kind: "panel-component",
          id: `compound-${panels.orientation}-${limbConvention}-limb`,
          label: `${limbConvention === "cabrera" ? "Cabrera" : "Standard"} limb-panel label recovery`,
          resampleSize: 2200,
          upscaleToMaxDimension: 2200,
          darkInkEnhancement: true,
          darkInkSupportRadius: 24,
          layoutConstraint: limbConstraint,
          maximumLayoutCost: 0.75,
          cropBox: panels.first,
          // A cropped component is evidence for the composite only. Its lead
          // names are not safe to publish unless the complementary panel also
          // validates its exact constrained layout.
          selectionEligible: false,
          inputVariant: constrainedInputVariant,
          vectorizer: "probability-centroid",
          device,
      })
      const precordial = await runProductionCandidate({
          kind: "panel-component",
          id: `compound-${panels.orientation}-${limbConvention}-precordial`,
          label: "Precordial-panel label recovery",
          resampleSize: 2200,
          upscaleToMaxDimension: 2200,
          darkInkEnhancement: true,
          darkInkSupportRadius: 24,
          layoutConstraint: "precordial_6x1_constrained",
          maximumLayoutCost: 0.75,
          cropBox: panels.second,
          selectionEligible: false,
          inputVariant: constrainedInputVariant,
          vectorizer: "probability-centroid",
          device,
      })
      if (!limb || !precordial) break
      candidates.push(limb, precordial)
      candidates.push(
        await buildSixByTwoRhythmCompositeCandidate({
          run,
          prepared,
          left: limb,
          right: precordial,
          suffix: `compound-${panels.orientation}-${limbConvention}`,
          vectorizer: "probability-centroid",
          darkInkEnhancement: true,
          darkInkSupportRadius: 24,
          device,
          signal: options.signal,
          orientation: panels.orientation,
          targetLayout:
            panels.orientation === "stacked"
              ? "standard_12x1"
              : "standard_6x2",
          label: `${limbConvention === "cabrera" ? "Cabrera" : "Standard"} limb/precordial panel composite`,
        })
      )
    }
  }

  if (!candidates.some(candidateHasAllScorableLeads)) {
    for (const proposal of deterministicCropProposals(prepared.report, geometry)) {
      for (const variant of [
        {
          suffix: "centroid-1500",
          label: "centroid",
          resampleSize: 1500,
          vectorizer: "probability-centroid" as const,
          darkInkEnhancement: false,
        },
        {
          suffix: "path-2200",
          label: "source-ink path",
          resampleSize: 2200,
          vectorizer: "dynamic-path" as const,
          darkInkEnhancement: true,
        },
      ]) {
        const cropCandidate = await runProductionCandidate({
          kind: "crop-proposal",
          id: `crop-${proposal.id}-${variant.suffix}`,
          label: `${proposal.label} ${variant.label} extraction`,
          resampleSize: variant.resampleSize,
          upscaleToMaxDimension: variant.resampleSize,
          ...(variant.darkInkEnhancement
            ? { darkInkEnhancement: true }
            : {}),
          cropBox: proposal.cropBox,
          selectionEligible: proposal.selectionEligible,
          inputVariant: constrainedInputVariant,
          vectorizer: variant.vectorizer,
          device,
        })
        if (cropCandidate) candidates.push(cropCandidate)
      }
    }
  }

  const completedCandidates = candidates.filter(
    (candidate) => candidate.status === "completed" && candidate.canonicalPath
  )

  if (calibrationBlock) {
    const failure: Partial<RunRecord> = {
      status: "failed",
      publicationDecision: { policyId: DIGITIZER_POLICY_ID, policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed", reasonCode: calibrationBlock },
      message: "The ECG speed or gain is unresolved. Recovered traces require calibration review before measurements.",
      digitizer: { engine: "Open-ECG-Digitizer", candidates: candidates.map(publicCandidate), evidence: buildPipelineEvidence({
        preprocessing: prepared.report, geometry, planning, primaryPlan, candidates, selectionCandidates: [],
        nativeGridCandidates, nativeGridStructurallyComplete, coreAgreementReached,
        recoveryExpanded: exhaustiveMode || !coreAgreementReached, reasonCode: calibrationBlock,
        stability: notRequiredStabilityEvidence(),
      }) },
      assets: { ...run.assets, ...await preprocessingRunAssets(prepared) },
      updatedAt: new Date().toISOString(),
    }
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates)
  }

  if (completedCandidates.length === 0) {
    const preprocessingAssets = await preprocessingRunAssets(prepared)
    const evidence = buildPipelineEvidence({
      preprocessing: prepared.report,
      geometry,
      planning,
      primaryPlan,
      candidates,
      selectionCandidates: [],
      nativeGridCandidates,
      nativeGridStructurallyComplete,
      coreAgreementReached,
      recoveryExpanded: exhaustiveMode || !coreAgreementReached,
      stability: notRequiredStabilityEvidence(),
    })
    const failure: Partial<RunRecord> = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed",
        reasonCode: "no_publishable_candidate",
      },
      message: "Open-ECG-Digitizer did not produce a usable canonical CSV.",
      digitizer: {
        engine: "Open-ECG-Digitizer",
        candidates: candidates.map(publicCandidate),
        evidence,
      },
      assets: {
        ...run.assets,
        ...preprocessingAssets,
      },
      updatedAt: new Date().toISOString(),
    }
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates)
  }

  const selectionRecorder = new SelectionEvidenceRecorder()
  selectionRecorder.candidates.push(...candidates.filter(candidate => candidate.status !== "completed")
    .map(candidate => ({ candidateId: candidate.id, status: candidate.status, eligible: false, reason: "not-completed" })))
  const selectionCandidates = completedCandidates.filter(candidate => {
    const ineligible = candidateSelectionIneligibility(candidate)
    const eligible = ineligible === undefined ||
      hasLowResolutionNativeTraceCorroboration(candidate, completedCandidates, prepared.report)
    selectionRecorder.candidates.push({ candidateId: candidate.id, status: candidate.status, eligible,
      reason: ineligible === undefined ? "ordinary-eligibility" : eligible ? "low-resolution-native-corroboration" : ineligible })
    return eligible
  })
  selectionRecorder.observe(selectionCandidates, "publication-selection")
  applyCandidateDisagreementScores(selectionCandidates)
  const gapRepairCandidate = await buildPeerGapRepairCandidate(
    run,
    selectionCandidates,
    prepared.report
  )
  if (gapRepairCandidate) {
    candidates.push(gapRepairCandidate)
    completedCandidates.push(gapRepairCandidate)
    selectionCandidates.push(gapRepairCandidate)
    selectionRecorder.candidates.push({ candidateId: gapRepairCandidate.id, status: gapRepairCandidate.status,
      eligible: true, reason: "constructed-peer-gap-repair" })
    applyCandidateDisagreementScores(selectionCandidates)
  }
  const fusedCandidate = await buildLeadFusionCandidate(
    run,
    selectionCandidates,
    prepared.report,
    selectionRecorder
  )
  if (fusedCandidate) {
    candidates.push(fusedCandidate)
    completedCandidates.push(fusedCandidate)
    selectionCandidates.push(fusedCandidate)
    selectionRecorder.candidates.push({ candidateId: fusedCandidate.id, status: fusedCandidate.status,
      eligible: true, reason: "constructed-lead-fusion" })
  }
  const sourceVerifiedCandidate = selectionCandidates
    .filter(
      (candidate) =>
        candidate.sourceFidelity?.passed &&
        LEAD_ORDER.every((lead) =>
          candidateHasTrustedLead(candidate, selectionCandidates, lead)
        )
    )
    .sort(
      (a, b) =>
        candidatePublicationRank(a) - candidatePublicationRank(b) ||
        a.id.localeCompare(b.id)
    )[0]
  const sourceTimingVerifiedCandidate = selectionCandidates
    .filter((candidate) => candidateHasTrustedSourceGridTiming(candidate, selectionCandidates))
    .sort((a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id))[0]
  const adaptivePreprocessedCandidate =
    selectAdaptivePreprocessedCandidate(selectionCandidates)
  const publishableFusedCandidate =
    fusedCandidate && candidateHasAllScorableLeads(fusedCandidate)
      ? fusedCandidate
      : undefined
  const hasPrimarySelection = Boolean(
    sourceVerifiedCandidate ||
      adaptivePreprocessedCandidate ||
      publishableFusedCandidate
  )
  const safestCandidate = selectSafestCandidate(
    selectionCandidates,
    prepared.report
  )
  const reviewableCandidate =
    hasPrimarySelection || safestCandidate
      ? undefined
      : selectReviewableConstrainedCandidate(selectionCandidates)
  const partialCandidate =
    hasPrimarySelection || safestCandidate || reviewableCandidate
      ? undefined
      : selectPartialLeadCandidate(selectionCandidates)
  const decision = retainReviewableOutputWithAdvisoryQuality(
    resolvePublicationDecision({
      sourceTimingVerified: sourceTimingVerifiedCandidate,
      sourceVerified: sourceVerifiedCandidate,
      adaptivePreprocessed: adaptivePreprocessedCandidate,
      fused: publishableFusedCandidate,
      safest: safestCandidate,
      reviewableConstrained: reviewableCandidate,
      supportedPartial: partialCandidate,
      rankCandidate: candidatePublicationRank,
    }),
    prepared.report.inputQuality?.outcome
  )
  const selectionDiagnostics = selectionRecorder.snapshot({ outcome: decision.outcome,
    reasonCode: decision.reasonCode, ...(decision.outcome === "failed" ? {} : { candidateId: decision.candidate.id }) })
  if (decision.outcome === "failed") {
    const semanticIdentityUnconfirmed = Boolean(
      decision.reasonCode === "no_publishable_candidate" &&
        selectionCandidates.some(candidateHasAllScorableLeads) &&
        !selectionCandidates.some(candidateHasExplicitSemanticLayoutEvidence)
    )
    const failureReasonCode: PublicationReasonCode = semanticIdentityUnconfirmed
      ? "semantic_identity_unconfirmed"
      : decision.reasonCode
    const preprocessingAssets = await preprocessingRunAssets(prepared)
    const evidence = buildPipelineEvidence({
      preprocessing: prepared.report,
      geometry,
      planning,
      primaryPlan,
      candidates,
      selectionCandidates,
      nativeGridCandidates,
      nativeGridStructurallyComplete,
      coreAgreementReached,
      recoveryExpanded: exhaustiveMode || !coreAgreementReached,
      stability: notRequiredStabilityEvidence(),
      selectionDiagnostics,
    })
    const failure: Partial<RunRecord> = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: decision.outcome,
        reasonCode: failureReasonCode,
      },
      message: semanticIdentityUnconfirmed
        ? "Open-ECG-Digitizer recovered candidate traces, but no value-aware label recognizer confirmed the printed lead names and order. No quantitative CSV was published."
        : "Open-ECG-Digitizer produced candidate CSVs, but no candidate satisfied the per-lead publication requirements for coverage, gap safety, and cross-candidate agreement. No digitized output was published.",
      digitizer: {
        engine: "Open-ECG-Digitizer",
        candidates: candidates.map(publicCandidate),
        evidence,
      },
      assets: {
        ...run.assets,
        ...preprocessingAssets,
      },
      updatedAt: new Date().toISOString(),
    }
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates)
  }
  const selected = decision.candidate
  const stabilityResult = await confirmBorderlineMpsSelection({
    run,
    prepared,
    geometry,
    selected,
    selectionCandidates,
    decisionOutcome: decision.outcome,
    decisionReasonCode: decision.reasonCode,
    exhaustiveMode,
    signal: options.signal,
  })
  candidates.push(...stabilityResult.candidates)
  const evidence = buildPipelineEvidence({
    preprocessing: prepared.report,
    geometry,
    planning,
    primaryPlan,
    candidates,
    selectionCandidates,
    nativeGridCandidates,
    nativeGridStructurallyComplete,
    coreAgreementReached,
    recoveryExpanded: exhaustiveMode || !coreAgreementReached,
    selected,
    reasonCode: stabilityResult.confirmed
      ? decision.reasonCode
      : "unstable_neural_confirmation",
    stability: stabilityResult.evidence,
    selectionDiagnostics,
  })
  const publicationReasonCode: PublicationReasonCode =
    stabilityResult.confirmed
      ? decision.reasonCode
      : "unstable_neural_confirmation"
  const exportStarted=performance.now()
  const published = await publishSelectedCandidate(
    run,
    selected,
    candidates,
    prepared,
    geometry,
    evidence,
    decision.outcome === "needs_review",
    publicationReasonCode,
    options.signal
  )
  const preprocessingAssets = await preprocessingRunAssets(prepared)
  options.onStage?.("export_and_provenance",performance.now()-exportStarted)
  const publicCandidates = candidates.map((candidate) => ({
    ...publicCandidate(candidate),
    selected: candidate.id === selected.id,
  }))

  const result: Partial<RunRecord> = {
    status: decision.outcome,
    publicationDecision: {
      policyId: DIGITIZER_POLICY_ID,
      policyVersion: DIGITIZER_POLICY_VERSION,
      outcome: decision.outcome,
      reasonCode: publicationReasonCode,
      candidateId: selected.id,
    },
    message: !stabilityResult.confirmed && decision.outcome === "needs_review"
      ? `The ECG Digitizer retained all 12 expected trace positions as a lower-confidence quantitative output. Repeat neural confirmation was not fully stable; compare the overlay and uncertainty file with the source before use.`
      : decision.outcome === "partial"
      ? decision.reasonCode === "input_quality_review_only"
        ? `The ECG Digitizer produced a diagnostic review view for the ${selected.layout ?? "ECG"} layout, but the source has a detected screen or glare artifact. No quantitative CSV was published.`
      : decision.partialLeadSelection
        ? `The ECG Digitizer recognized a ${selected.layout ?? "partial-lead"} source and produced a diagnostic review view. Because the expected 12 leads are not present, no quantitative CSV was published.`
        : selected.sourceFidelity?.passed
        ? `The ECG Digitizer recognized the ${selected.layout ?? "ECG"} layout and produced a source-verified diagnostic review view. This result did not satisfy the quantitative publication threshold, so no CSV was published.`
        : `The ECG Digitizer recognized the ${selected.layout ?? "ECG"} layout and produced a label-corroborated diagnostic review view. This result did not satisfy the quantitative publication threshold, so no CSV was published.`
      : selected.qa?.passed
        ? `The ECG Digitizer completed locally. Selected ${selected.label}; visual review is required.`
        : `The ECG Digitizer completed locally, but QA flagged ${selected.qa?.warnings.length ?? 0} issue(s).`,
    layout: selected.layout,
    layoutCost: selected.layoutCost,
    ...(decision.outcome === "needs_review"
      ? {
          sampleRateHz: SAMPLE_RATE_HZ,
          effectiveSampleRateHz: selected.effectiveSampleRateHz,
        }
      : {}),
    ...(validatedCalibration(geometry)
      ? {
          paperSpeedMmPerSecond:
            validatedCalibration(geometry)?.paperSpeedMmPerSecond,
          gainMmPerMv: validatedCalibration(geometry)?.gainMmPerMv,
          calibrationConfidence: validatedCalibration(geometry)?.confidence,
        }
      : {}),
    leadCount:
      decision.outcome === "needs_review"
        ? LEAD_ORDER.length
        : expectedLayoutLeads(selected.layout).length,
    selectedCandidateId: selected.id,
    digitizer: {
      engine: "Open-ECG-Digitizer",
      selectedCandidateId: selected.id,
      candidates: publicCandidates,
      evidence,
    },
    assets: {
      ...(decision.outcome === "needs_review"
        ? run.assets
        : assetsWithoutQuantitativeOutputs(run.assets)),
      ...preprocessingAssets,
      ...published.assets,
    },
    reliability: published.reliability,
    updatedAt: new Date().toISOString(),
  }
  return await retainRunCandidateTrace(run, prepared, result, options, completedCandidates) ?? result
}

async function retainRunCandidateTrace(
  run: RunRecord,
  prepared: PreparedRunInput,
  failure: Partial<RunRecord>,
  options: DigitizerExecutionOptions,
  candidates: CandidateResult[]
) {
  const started = performance.now()
  const recovered = await retainCandidateTraceDiagnostic(failure, {
    candidates: candidates.map(candidate => ({ id: candidate.id, status: candidate.status,
      canonicalPath: candidate.canonicalPath, diagnosticPath: candidate.diagnosticPath,
      decoderCoordinatePath: candidate.decoderCoordinatePath,
      panelObservationPath: candidate.panelObservationPath,
      rank: candidatePublicationRank(candidate), summary: publicCandidate(candidate), preparation: candidate.inputPreparation })),
    originalSourcePath: prepared.sourcePath, sourceSha256: prepared.report.sourceSha256,
    runDirectory: runDirectory(run.id), python: openEcgPythonPath(), environment: subprocessEnvironment("cpu"),
    resourceRoot: RESOURCE_ROOT,
    signal: options.signal, asset: assetFromAbsolutePath,
  })
  if (recovered) {
    options.onStage?.("candidate_trace_recovery", performance.now() - started)
  }
  return recovered
}

async function retainFailedRunPhotoDiagnostic(
  run: RunRecord,
  prepared: PreparedRunInput,
  failure: Partial<RunRecord>,
  options: DigitizerExecutionOptions,
  candidates: CandidateResult[] = []
) {
  const recovered = await retainRunCandidateTrace(run, prepared, failure, options, candidates)
  if (recovered) return recovered
  const started = performance.now()
  const result = await retainSourcePhotoDiagnostic(failure, {
    workingSourcePath: prepared.workingSourcePath,
    originalSourcePath: prepared.sourcePath,
    imageSize: [prepared.report.workingImage?.width ?? prepared.report.source.width,
      prepared.report.workingImage?.height ?? prepared.report.source.height],
    sourceSha256: prepared.report.sourceSha256,
    runDirectory: runDirectory(run.id),
    python: openEcgPythonPath(), resourceRoot: RESOURCE_ROOT,
    environment: subprocessEnvironment("cpu"), signal: options.signal,
    acquire: () => nativeExtractionSemaphore.acquire(), asset: assetFromAbsolutePath,
  })
  options.onStage?.("source_photo_diagnostic", performance.now() - started)
  return result
}

function assetsWithoutQuantitativeOutputs(
  assets: Partial<Record<RunAssetKey, RunAsset>>
) {
  const reviewAssets = { ...assets }
  delete reviewAssets.canonicalCsv
  delete reviewAssets.segmentsCsv
  delete reviewAssets.uncertaintyCsv
  delete reviewAssets.segmentMapJson
  delete reviewAssets.coordinateEvidence
  delete reviewAssets.sourceTimeEvidence
  delete reviewAssets.paperRender
  return reviewAssets
}

export async function persistPaperRenderForRun(
  run: RunRecord,
  options: DigitizerExecutionOptions = {}
) {
  const segmentsAsset = run.assets.segmentsCsv
  if (!segmentsAsset) return null
  if (run.source !== "upload") {
    throw new Error(
      "Only locally admitted uploads can persist a new derived paper render."
    )
  }

  const verifiedSegments = await readVerifiedRunAsset(run, "segmentsCsv")
  if (!verifiedSegments) return null
  const verifiedUncertainty = run.assets.uncertaintyCsv
    ? await readVerifiedRunAsset(run, "uncertaintyCsv")
    : null
  const exportsDir = path.join(runDirectory(run.id), "exports")
  const stem = path.parse(segmentsAsset.path).name.replace(/_segments_500hz$/, "")
  const outputPath = path.join(exportsDir, `${stem}_paper_render.png`)

  await fs.mkdir(exportsDir, { recursive: true, mode: 0o700 })
  const verifiedInputDir = await fs.mkdtemp(
    path.join(exportsDir, ".verified-paper-input-")
  )
  try {
    await fs.chmod(verifiedInputDir, 0o700)
    const csvPath = path.join(verifiedInputDir, "segments.csv")
    await fs.writeFile(csvPath, verifiedSegments.bytes, { mode: 0o600 })
    const uncertaintyPath = verifiedUncertainty
      ? path.join(verifiedInputDir, "uncertainty.csv")
      : undefined
    if (uncertaintyPath && verifiedUncertainty) {
      await fs.writeFile(uncertaintyPath, verifiedUncertainty.bytes, {
        mode: 0o600,
      })
    }
    await renderPaperFromSegmentsCsv({
      csvPath,
      outputPath,
      uncertaintyPath,
      layout: run.layout,
      effectiveSampleRateHz: run.effectiveSampleRateHz,
      paperSpeedMmPerSecond: run.paperSpeedMmPerSecond,
      gainMmPerMv: run.gainMmPerMv,
      signal: options.signal,
    })
  } finally {
    await fs.rm(verifiedInputDir, { recursive: true, force: true })
  }

  return assetFromAbsolutePath(
    "ECG-paper render",
    outputPath,
    verifiedSegments.identity.sourceSha256
  )
}

async function checkDigitizerAvailable() {
  const openEcgDir = openEcgDirPath()
  const pythonPath = openEcgPythonPath()
  const requiredPaths = [
    openEcgDir,
    pythonPath,
    path.join(openEcgDir, "weights", "unet_weights_07072025.pt"),
    path.join(openEcgDir, "weights", "lead_name_unet_weights_07072025.pt"),
    RELIABLE_LAYOUT_CONFIG_PATH,
    STANDARD_3X4_LAYOUT_CONFIG_PATH,
    STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH,
    STANDARD_6X2_LAYOUT_CONFIG_PATH,
    STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH,
    STANDARD_12X1_LAYOUT_CONFIG_PATH,
  ]

  for (const requiredPath of requiredPaths) {
    try {
      await fs.access(requiredPath)
    } catch {
      return "Input saved locally. Open-ECG-Digitizer is not set up under .external/open-ecg-digitizer, so automatic extraction was skipped."
    }
  }

  return null
}

async function runCandidate(
  run: RunRecord,
  prepared: PreparedRunInput,
  candidate: DigitizerCandidateConfig,
  signal?: AbortSignal,
  geometry?: LayoutGeometryReport,
  provisionalOperation = false,
): Promise<CandidateResult> {
  assertProvisionalLayoutHint(candidate, provisionalOperation)
  const startedAt = performance.now()
  const inputPath = candidateInputPath(prepared, candidate.inputVariant)
  const candidateDir = path.join(
    /* turbopackIgnore: true */ runDirectory(run.id),
    "candidates",
    candidate.id
  )
  const candidateInputDir = path.join(
    /* turbopackIgnore: true */ runDirectory(run.id),
    "candidate-inputs",
    candidate.id
  )
  const configPath = path.join(candidateDir, "open_ecg_config.yml")
  const localPath = relativePath(candidateDir)

  try {
    await fs.mkdir(candidateDir, { recursive: true })
    const preparedInput = await prepareCandidateInput(
      inputPath,
      candidateInputDir,
      signal,
      candidate.upscaleToMaxDimension,
      candidate.cropBox
    )
    const featureCachePath = await neuralFeatureCachePath(
      run,
      preparedInput.inputPath,
      candidate.resampleSize,
      candidate.device,
      candidate.rotateOnResample
    )
    const featureCacheHit = await pathExists(featureCachePath)
    const decoderCoordinatePath = canCaptureDecoderCoordinates(candidate)
      ? path.join(candidateDir, "decoder-coordinates.npz") : undefined
    const panelObservationPath = candidate.vectorizer === "probability-centroid" && !candidate.cropBox
      ? path.join(candidateDir, "decoder-panels.npz") : undefined
    let sourceRhythmContextPath: string | undefined
    let expectedRhythmIdentity: Parameters<typeof validateSourceRhythmAssignment>[1] | undefined
    if (canUseSourceRhythmAssignment(candidate, geometry)) {
      const workingSourceSha256 = createHash("sha256").update(await fs.readFile(prepared.workingSourcePath)).digest("hex")
      // The upstream exporter clears candidateDir; keep the input context beside
      // the prepared image until inference completes, then retain a copy.
      sourceRhythmContextPath = path.join(candidateInputDir, "source-rhythm-context.json")
      const context = JSON.stringify({
        version: 1, method: SOURCE_RHYTHM_ASSIGNMENT_METHOD,
        originalSource: { path: prepared.sourcePath, sha256: prepared.report.sourceSha256 },
        workingSource: { path: prepared.workingSourcePath, sha256: workingSourceSha256 },
        preparedInput: { path: preparedInput.inputPath, sha256: preparedInput.preparation.preparedSha256 },
        geometry, preparation: preparedInput.preparation,
        workingToCandidateEdges: preparedInput.preparation.inputToPreparedEdges,
      }, null, 2) + "\n"
      await fs.writeFile(sourceRhythmContextPath, context, "utf8")
      expectedRhythmIdentity = {
        contextSha256: createHash("sha256").update(context).digest("hex"),
        sourceSha256: prepared.report.sourceSha256, workingSourceSha256,
        preparedInputSha256: preparedInput.preparation.preparedSha256,
      }
    }
    const configText = openEcgConfig({
      inputDir: preparedInput.inputDir,
      outputDir: candidateDir,
      resampleSize: candidate.resampleSize,
      labelThresh: candidate.labelThresh,
      vectorizer: candidate.vectorizer,
      device: candidate.device,
      rotateOnResample: candidate.rotateOnResample,
      darkInkEnhancement: candidate.darkInkEnhancement,
      darkInkSupportRadius: candidate.darkInkSupportRadius,
      gainMmPerMv: candidate.gainMmPerMv,
      layoutConstraint: candidate.layoutConstraint,
      provisionalLayoutHint: candidate.provisionalLayoutHint,
      provisionalSourceInk: candidate.provisionalSourceInk,
      featureCachePath,
      decoderCoordinatePath,
      panelObservationPath,
      sourceRhythmContextPath,
    })

    await fs.writeFile(configPath, configText, "utf8")
    const releaseNeuralInference = await neuralInferenceSemaphore.acquire()
    try {
      await execFileAsync(
        openEcgPythonPath(),
        ["-m", "src.digitize", "--config", configPath],
        {
          cwd: openEcgDirPath(),
          env: subprocessEnvironment(candidate.device),
          maxBuffer: 32 * 1024 * 1024,
          signal,
          timeout: 180_000,
        }
      )
    } finally {
      releaseNeuralInference()
    }
    await fs.writeFile(configPath, configText, "utf8")
    await fs.writeFile(path.join(candidateDir, "input-preparation.json"), JSON.stringify(preparedInput.preparation, null, 2) + "\n", "utf8")
    if (sourceRhythmContextPath) {
      await fs.copyFile(sourceRhythmContextPath, path.join(candidateDir, "source-rhythm-context.json"))
    }

    const canonicalPath = path.join(
      /* turbopackIgnore: true */ candidateDir,
      `${preparedInput.stem}_timeseries_canonical.csv`
    )
    const diagnosticPath = path.join(
      /* turbopackIgnore: true */ candidateDir,
      `${preparedInput.stem}.png`
    )
    const metadataPath = path.join(
      /* turbopackIgnore: true */ candidateDir,
      "digitization_metadata.csv"
    )

    const rawCanonical = await readCanonicalCsv(canonicalPath)
    if (decoderCoordinatePath && !(await pathExists(decoderCoordinatePath))) {
      throw new Error("The requested decoder-coordinate capture was not produced.")
    }
    let sourceCoordinatePath: string | undefined
    let sourceCoordinateEvidence: CandidateResult["sourceCoordinateEvidence"]
    if (decoderCoordinatePath) {
      const chain = sourceTransformChain(prepared.report, candidate, preparedInput.preparation)
      const transformPath = path.join(candidateDir, "source-transform.json")
      await fs.writeFile(transformPath, JSON.stringify(chain, null, 2) + "\n", "utf8")
      sourceCoordinatePath = path.join(candidateDir, "decoder-source-coordinates.npz")
      const { stdout } = await executePipelineModule("decoder_correspondence", [
        "--capture", decoderCoordinatePath,
        "--transform", transformPath, "--canonical", canonicalPath,
        "--prepared-input", preparedInput.inputPath, "--original-source", prepared.sourcePath,
        "--output", sourceCoordinatePath,
      ], signal)
      const evidence = JSON.parse(stdout)
      if (evidence.version !== 1 || evidence.method !== "observed-decoder-preparation-correspondence-v1" ||
          evidence.coordinateScope !== "original_source_raster" || evidence.preparationCorrespondenceVerified !== true ||
          evidence.physicalTimingVerified !== false || evidence.waveformChanged !== false ||
          evidence.sourceInkVerified !== false || evidence.productionSelectionLineageTransported !== false ||
          evidence.sourceSha256 !== prepared.report.sourceSha256 ||
          evidence.captureSha256 !== createHash("sha256").update(await fs.readFile(decoderCoordinatePath)).digest("hex") ||
          evidence.sha256 !== createHash("sha256").update(await fs.readFile(sourceCoordinatePath)).digest("hex") ||
          evidence.rawCanonicalSha256 !== createHash("sha256").update(await fs.readFile(canonicalPath)).digest("hex")) {
        throw new EvidenceContractError("decoder_correspondence_identity_mismatch", "Decoder correspondence does not match this source and candidate.")
      }
      sourceCoordinateEvidence = evidence
      if (expectedRhythmIdentity) validateSourceRhythmAssignment(evidence.sourceRhythmAssignment, expectedRhythmIdentity)
      else if (evidence.sourceRhythmAssignment !== undefined) {
        throw new EvidenceContractError("unexpected_source_rhythm_assignment", "An unrequested rhythm assignment was reported.")
      }
    }
    const metadata = await readDigitizerMetadata(metadataPath)
    const minimumGeometryConfidence =
      candidate.layoutConstraint === "standard_6x2" ||
      candidate.layoutConstraint === "standard_6x2_with_r1_ignored"
        ? MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE
        : MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE
    const geometryConfirmedLayoutFallback = Boolean(
      candidate.geometryConfirmedLayout &&
        normalizeSupportedEcgLayout(candidate.layoutConstraint) &&
        (candidate.geometryLayoutConfidence ?? 0) >=
          minimumGeometryConfidence &&
        (!metadata.layout || metadata.layout === "Unknown layout")
    )
    if (
      candidate.layoutConstraint &&
      ((!geometryConfirmedLayoutFallback && !candidate.provisionalLayoutHint &&
        !Number.isFinite(metadata.layoutCost)) ||
        (candidate.maximumLayoutCost !== undefined &&
          (metadata.layoutCost ?? Number.POSITIVE_INFINITY) >
            candidate.maximumLayoutCost))
    ) {
      throw new Error(
        `The constrained ${candidate.layoutConstraint} layout did not have sufficient lead-label evidence.`
      )
    }
    const effectiveLayout = geometryConfirmedLayoutFallback || candidate.provisionalLayoutHint
      ? candidate.layoutConstraint
      : metadata.layout
    const effectiveLayoutCost = candidate.provisionalLayoutHint ? 1 : geometryConfirmedLayoutFallback
      ? 1 - (candidate.geometryLayoutConfidence ?? 0)
      : metadata.layoutCost
    const timingNormalization = normalizeCanonicalPanelTiming(
      rawCanonical,
      effectiveLayout
    )
    const canonical = timingNormalization.canonical
    if (timingNormalization.corrections.length > 0) {
      const rawCanonicalPath = path.join(
        candidateDir,
        `${preparedInput.stem}_timeseries_canonical_raw.csv`
      )
      await fs.copyFile(canonicalPath, rawCanonicalPath)
      await writeCanonicalCsv(canonical, canonicalPath)
    }
    const qa = evaluateQa(canonical, effectiveLayout)
    const effectiveSampleRateHz = estimateEffectiveSampleRateHz(
      prepared.report,
      candidate.resampleSize
    )
    const scoreBreakdown = scoreCandidate(
      qa,
      effectiveLayout,
      effectiveLayoutCost,
      candidate,
      prepared.report
    )
    const score = Object.values(scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    )
    qa.score = score
    qa.scoreBreakdown = scoreBreakdown

    return {
      id: candidate.id,
      label: candidate.label,
      localPath,
      status: "completed",
      parameters: parametersForCandidate(candidate),
      layout: effectiveLayout,
      layoutCost: effectiveLayoutCost,
      effectiveSampleRateHz,
      panelTimingCorrections: timingNormalization.corrections,
      runtimeMs: performance.now() - startedAt,
      qa,
      canonicalPath,
      diagnosticPath,
      metadataPath,
      canonical,
      score,
      scoreBreakdown,
      featureCacheHit,
      inputPreparation: preparedInput.preparation,
      decoderCoordinatePath,
      panelObservationPath: panelObservationPath && await pathExists(panelObservationPath) ? panelObservationPath : undefined,
      sourceCoordinatePath,
      sourceCoordinateEvidence,
    }
  } catch (error) {
    return {
      id: candidate.id,
      label: candidate.label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(candidate),
      runtimeMs: performance.now() - startedAt,
      message:
        error instanceof Error
          ? error.message
          : "Digitizer output could not be inspected.",
      score: Number.POSITIVE_INFINITY,
    }
  }
}

function candidateInputPath(
  prepared: PreparedRunInput,
  inputVariant: DigitizerInputVariant
) {
  if (inputVariant === "annotation-masked") return prepared.preparedPath
  if (inputVariant === "preprocessed") return prepared.enhancedPath
  if (inputVariant === "geometry-corrected") {
    return prepared.geometryCorrectedPath
  }
  if (inputVariant === "artifact-preprocessed") {
    return prepared.artifactPreprocessedPath
  }
  return prepared.workingSourcePath
}

async function runNativeGridCandidate(
  run: RunRecord,
  prepared: PreparedRunInput,
  geometry: LayoutGeometryReport,
  inputVariant: DigitizerInputVariant,
  layoutConstraint: NativeGridLayoutConstraint,
  usePreparedEvidence = false,
  adaptivePreprocessingEligible = false,
  signal?: AbortSignal,
  upscaleToMaxDimension?: number
): Promise<CandidateResult> {
  const baseId = usePreparedEvidence
    ? "preprocessed-native-grid-path"
    : layoutConstraint === "standard_3x4"
      ? "three-by-four-native-grid-path"
    : layoutConstraint === "standard_3x4_with_r1"
      ? "three-by-four-rhythm-native-grid-path"
      : layoutConstraint === "standard_12x1"
        ? "twelve-row-native-grid-path"
      : layoutConstraint === "row_local_compound_12lead"
        ? "compound-row-local-native-grid-path"
      : layoutConstraint === "row_local_labeled_6x2"
        ? "labeled-six-by-two-row-local-native-grid-path"
      : layoutConstraint === "standard_6x2"
        ? "six-by-two-native-grid-path"
      : "six-by-two-rhythm-native-grid-path"
  const id = upscaleToMaxDimension
    ? `${baseId}-upscaled-${upscaleToMaxDimension}`
    : baseId
  const label = usePreparedEvidence
    ? upscaleToMaxDimension
      ? `Colour/grid preprocessed native extraction (${upscaleToMaxDimension}px deterministic scale)`
      : "Colour/grid preprocessed native extraction"
    : "Native grid-aware deterministic extraction"
  const publishedLayoutConstraint =
    layoutConstraint === "row_local_compound_12lead"
      ? "standard_6x2"
      : layoutConstraint === "row_local_labeled_6x2"
        ? "standard_6x2"
        : layoutConstraint
  const candidateDir = path.join(
    /* turbopackIgnore: true */ runDirectory(run.id),
    "candidates",
    id
  )
  const localPath = relativePath(candidateDir)
  const startedAt = performance.now()
  const sourceCalibration = validatedCalibration(geometry)
  const parameters: DigitizerCandidateConfig = {
    kind: "native-grid",
    id,
    label,
    ...(sourceCalibration && sourceCalibration.gainMmPerMv !== 10
      ? { gainMmPerMv: sourceCalibration.gainMmPerMv } : {}),
    resampleSize:
      prepared.report.workingImage?.width ?? prepared.report.source.width,
    ...(upscaleToMaxDimension ? { upscaleToMaxDimension } : {}),
    layoutConstraint,
    ...(normalizeQaLayout(publishedLayoutConstraint) ===
      normalizeQaLayout(geometry.layoutHint ?? undefined) &&
    (geometry.confidence ?? 0) >= MIN_REVIEW_LAYOUT_CONFIDENCE
      ? {
          geometryConfirmedLayout: true,
          geometryLayoutConfidence: geometry.confidence,
        }
      : {}),
    ...semanticLeadIdentityParameters(geometry),
    ...(usePreparedEvidence ? { adaptivePreprocessingEligible } : {}),
    inputVariant,
    vectorizer: "native-grid-path",
    device: "cpu",
    planningPhase: "core",
    scheduleReason: "deterministic native grid and source-pixel extraction",
  }

  try {
    await fs.rm(candidateDir, { force: true, recursive: true })
    await fs.mkdir(candidateDir, { recursive: true })
    const extractionPath = usePreparedEvidence
      ? prepared.preparedPath
      : candidateInputPath(prepared, inputVariant)
    const fidelitySourcePath =
      inputVariant === "geometry-corrected"
        ? prepared.geometryCorrectedPath
        : prepared.workingSourcePath
    const sourceGridMode = layoutConstraint === "standard_3x4_with_r1" &&
      shouldUseSourceGridNativeMode(geometry, inputVariant, usePreparedEvidence, upscaleToMaxDimension)
    const expectedSourceIdentity = sourceGridMode ? {
      sourceRasterFileSha256: createHash("sha256").update(await fs.readFile(fidelitySourcePath)).digest("hex"),
      calibrationSourceSha256: prepared.report.sourceSha256,
      annotationMaskFileSha256: createHash("sha256").update(await fs.readFile(prepared.exclusionMaskPath)).digest("hex"),
      imageSize: geometry.sourceLabelGrid!.imageSize,
    } : undefined
    const commandArguments = [
      NATIVE_GRID_DIGITIZER_PATH,
      "--input",
      extractionPath,
      "--source",
      fidelitySourcePath,
      "--output-dir",
      candidateDir,
      "--expected-layout",
      publishedLayoutConstraint,
    ]
    if (sourceGridMode) {
      commandArguments.push("--source-label-grid", "--calibration-source", prepared.sourcePath,
        "--source-annotation-mask", prepared.exclusionMaskPath)
    }
    if (usePreparedEvidence) {
      commandArguments.push("--evidence", prepared.traceProbabilityPath)
    }
    if (upscaleToMaxDimension) {
      commandArguments.push(
        "--upscale-max-dimension",
        String(upscaleToMaxDimension)
      )
    }
    if (
      layoutConstraint === "standard_6x2_with_r1_ignored" &&
      geometry.rhythmLeadValidation?.passed === true &&
      geometry.rhythmLeadValidation.semanticIdentityConfirmed === true &&
      geometry.rhythmLeadValidation.lead === "II"
    ) {
      commandArguments.push("--verified-rhythm-lead", "II")
    }
    const releaseNativeExtraction = await nativeExtractionSemaphore.acquire()
    let stdout: string
    try {
      const result = await execFileAsync(
        openEcgPythonPath(),
        commandArguments,
        {
          cwd: RESOURCE_ROOT,
          env: subprocessEnvironment(),
          maxBuffer: 4 * 1024 * 1024,
          signal,
          timeout: sourceGridMode ? SOURCE_LABEL_GRID_NATIVE_TIMEOUT_MS : 60_000,
        }
      )
      stdout = result.stdout
    } finally {
      releaseNativeExtraction()
    }
    const result = parseNativeExtractionReport(
      stdout.trim(),
      publishedLayoutConstraint,
      expectedSourceIdentity
    )
    const sourceFidelity = prepared.report.workingImage
      ? {
          ...result.sourceFidelity,
          boundedSourceRaster: {
            method: prepared.report.workingImage.method,
            originalWidth: prepared.report.source.width,
            originalHeight: prepared.report.source.height,
            workingWidth: prepared.report.workingImage.width,
            workingHeight: prepared.report.workingImage.height,
            scaleX: prepared.report.workingImage.scaleX,
            scaleY: prepared.report.workingImage.scaleY,
            morphologyReconstructed: false as const,
          },
        }
      : result.sourceFidelity

    const canonicalPath = path.join(
      candidateDir,
      "native_grid_timeseries_canonical.csv"
    )
    const diagnosticPath = path.join(candidateDir, "native_grid_overlay.png")
    const metadataPath = path.join(
      /* turbopackIgnore: true */ candidateDir,
      "digitization_metadata.csv"
    )
    const sourceFidelityPath = path.join(candidateDir, "source_fidelity.json")
    const extractedCanonical = await readCanonicalCsv(canonicalPath)
    const canonical =
      nativeCanonicalRequiresBoundarySuppression(
        publishedLayoutConstraint,
        sourceFidelity
      )
        ? suppressConstrainedPanelBoundaries(extractedCanonical)
        : extractedCanonical
    if (canonical !== extractedCanonical) {
      await fs.copyFile(
        canonicalPath,
        path.join(candidateDir, "native_grid_timeseries_canonical_raw.csv")
      )
      await writeCanonicalCsv(canonical, canonicalPath)
    }
    const qa = evaluateQa(canonical, result.layout,
      candidateHasSourceGridTiming({ layout: result.layout, parameters, sourceFidelity }))
    const scoreBreakdown = scoreCandidate(
      qa,
      result.layout,
      result.layoutCost,
      parameters,
      prepared.report
    )
    const score = Object.values(scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    )
    qa.score = score
    qa.scoreBreakdown = scoreBreakdown

    return {
      id,
      label,
      localPath,
      status: "completed",
      parameters: parametersForCandidate(parameters),
      layout: result.layout,
      layoutCost: result.layoutCost,
      effectiveSampleRateHz: result.effectiveSampleRateHz,
      panelTimingCorrections: [],
      sourceFidelity,
      runtimeMs: performance.now() - startedAt,
      qa,
      canonicalPath,
      diagnosticPath,
      metadataPath,
      sourceFidelityPath,
      canonical,
      score,
      scoreBreakdown,
    }
  } catch (error) {
    return {
      id,
      label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(parameters),
      runtimeMs: performance.now() - startedAt,
      message:
        error instanceof Error
          ? boundedSubprocessFailureDetail(error)
          : "Native grid extraction could not be inspected.",
      score: Number.POSITIVE_INFINITY,
    }
  }
}

function nativeCanonicalRequiresBoundarySuppression(
  layout: string,
  sourceFidelity: DigitizerSourceFidelitySummary
) {
  return (
    layout === "standard_6x2" &&
    sourceFidelity.sourcePanelTimingDetected !== true
  )
}

async function prepareRunInput(
  run: RunRecord,
  inputAsset: RunAsset,
  signal?: AbortSignal
): Promise<PreparedRunInput> {
  const sourcePath = resolveWorkspacePath(inputAsset.path)
  const preprocessingDir = path.join(
    /* turbopackIgnore: true */ runDirectory(run.id),
    "preprocessing"
  )
  const workingSourcePath = path.join(preprocessingDir, "working_source.png")
  const preparedPath = path.join(preprocessingDir, "annotation_suppressed.png")
  const maskPath = path.join(preprocessingDir, "annotation_mask.png")
  const enhancedPath = path.join(preprocessingDir, "enhanced.png")
  const backgroundPath = path.join(
    preprocessingDir,
    "background_flattened.png"
  )
  const traceProbabilityPath = path.join(
    preprocessingDir,
    "trace_probability.png"
  )
  const gridProbabilityPath = path.join(
    preprocessingDir,
    "grid_probability.png"
  )
  const exclusionMaskPath = path.join(
    preprocessingDir,
    "exclusion_mask.png"
  )
  const geometryCorrectedPath = path.join(
    preprocessingDir,
    "geometry_corrected.png"
  )
  const artifactPreprocessedPath = path.join(
    preprocessingDir,
    "artifact_preprocessed.png"
  )
  const reportPath = path.join(preprocessingDir, "provenance.json")
  const { stdout: inspectionStdout } = await execFileAsync(
    openEcgPythonPath(),
    [INPUT_PREPARER_PATH, "--input", sourcePath, "--inspect"],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 1024 * 1024,
      signal,
      timeout: 15_000,
    }
  )
  const inspection = JSON.parse(inspectionStdout) as {
    width?: number
    height?: number
    pixelCount?: number
  }
  if (
    !Number.isFinite(inspection.width) ||
    !Number.isFinite(inspection.height) ||
    !Number.isFinite(inspection.pixelCount)
  ) {
    throw new Error("The source image metadata probe returned invalid dimensions.")
  }
  const sourceMegapixels = (inspection.pixelCount ?? 0) / 1_000_000
  const preprocessingWeight =
    sourceMegapixels >= 25 ? 3 : sourceMegapixels >= 12 ? 2 : 1
  const release = await preprocessingSemaphore.acquire(preprocessingWeight)
  const attempts: NonNullable<PreprocessingReport["execution"]>["attempts"] = []
  let report: PreprocessingReport | undefined
  try {
    for (const maxWorkingLongEdgePixels of PREPROCESSING_ATTEMPTS) {
      await fs.rm(preprocessingDir, { force: true, recursive: true })
      await fs.mkdir(preprocessingDir, { recursive: true })
      const startedAt = performance.now()
      try {
        await execFileAsync(
          openEcgPythonPath(),
          [
            INPUT_PREPARER_PATH,
            "--input",
            sourcePath,
            "--max-working-long-edge",
            String(maxWorkingLongEdgePixels),
            "--prepared",
            preparedPath,
            "--working-source",
            workingSourcePath,
            "--mask",
            maskPath,
            "--enhanced",
            enhancedPath,
            "--background",
            backgroundPath,
            "--trace-probability",
            traceProbabilityPath,
            "--grid-probability",
            gridProbabilityPath,
            "--exclusion-mask",
            exclusionMaskPath,
            "--geometry-corrected",
            geometryCorrectedPath,
            "--artifact-preprocessed",
            artifactPreprocessedPath,
            "--report",
            reportPath,
          ],
          {
            cwd: RESOURCE_ROOT,
            env: subprocessEnvironment(),
            maxBuffer: 4 * 1024 * 1024,
            signal,
            timeout: PREPROCESSING_TIMEOUT_MS,
          }
        )
        attempts.push({
          maxWorkingLongEdgePixels,
          runtimeMs: Math.round(performance.now() - startedAt),
          succeeded: true,
        })
        report = parsePreprocessingReport(
          await fs.readFile(reportPath, "utf8")
        )
        break
      } catch (error) {
        const detail = preprocessingFailureDetail(error)
        attempts.push({
          maxWorkingLongEdgePixels,
          runtimeMs: Math.round(performance.now() - startedAt),
          succeeded: false,
          error: detail,
        })
        if (signal?.aborted) throw error
      }
    }
    if (!report) {
      const failurePath = path.join(
        preprocessingDir,
        "preprocessing_failure.json"
      )
      await fs.writeFile(
        failurePath,
        `${JSON.stringify(
          {
            version: 1,
            sourceMegapixels,
            preprocessingWeight,
            attempts,
          },
          null,
          2
        )}\n`,
        "utf8"
      )
      throw new Error(
        `resource-bounded preprocessing failed after ${attempts.length} attempt(s): ${attempts.at(-1)?.error ?? "unknown error"}`
      )
    }
    report.execution = {
      attempts,
      preprocessingPermits: preprocessingWeight,
      sourceMegapixels,
    }
    await fs.writeFile(
      reportPath,
      `${JSON.stringify(report, null, 2)}\n`,
      "utf8"
    )
  } finally {
    release()
  }

  return {
    sourcePath,
    workingSourcePath,
    preparedPath,
    enhancedPath,
    backgroundPath,
    traceProbabilityPath,
    gridProbabilityPath,
    exclusionMaskPath,
    geometryCorrectedPath,
    artifactPreprocessedPath,
    maskPath,
    reportPath,
    report,
  }
}

function preprocessingFailureDetail(error: unknown) {
  if (!error || typeof error !== "object") {
    return String(error)
  }
  const record = error as {
    message?: unknown
    code?: unknown
    signal?: unknown
    stderr?: unknown
  }
  const stderr =
    typeof record.stderr === "string"
      ? record.stderr.trim().slice(-2000)
      : ""
  return [
    typeof record.message === "string" ? record.message : "subprocess failed",
    record.code !== undefined ? `code=${String(record.code)}` : "",
    record.signal !== undefined ? `signal=${String(record.signal)}` : "",
    stderr ? `stderr=${stderr}` : "",
  ]
    .filter(Boolean)
    .join("; ")
}

function boundedSubprocessFailureDetail(error: unknown) {
  if (!error || typeof error !== "object") return String(error).slice(0, 2_000)
  const record = error as { message?: unknown; code?: unknown; signal?: unknown; killed?: unknown; stderr?: unknown }
  // execFile puts stderr in its message too. Preserve termination information
  // and the diagnostic tail before long OCR startup logs consume the limit.
  return [
    record.code !== undefined ? `code=${String(record.code)}` : "",
    record.signal !== undefined ? `signal=${String(record.signal)}` : "",
    record.killed !== undefined ? `killed=${String(record.killed)}` : "",
    typeof record.message === "string" ? record.message.split("\n", 1)[0].slice(0, 500) : "subprocess failed",
    typeof record.stderr === "string" && record.stderr.trim()
      ? `stderr=${record.stderr.trim().slice(-1_200)}` : "",
  ].filter(Boolean).join("; ").slice(0, 2_000)
}

async function detectLayoutGeometry(
  prepared: PreparedRunInput,
  signal?: AbortSignal
): Promise<LayoutGeometryReport> {
  let workingGeometry: LayoutGeometryReport = {
    ...(await detectLayoutGeometryAtPath(prepared.preparedPath, signal, prepared.sourcePath, prepared.report.sourceSha256, prepared.report.source)),
    detectedInputVariant:
      prepared.report.annotationMask.maskedPixels > 0
        ? ("annotation-masked" as const)
        : ("original" as const),
    coordinateSpace: "working" as const,
  }
  if (shouldInspectUnmaskedSourceGeometry(workingGeometry) && prepared.report.annotationMask.maskedPixels > 0) {
    const sourceGeometry: LayoutGeometryReport = {
      ...(await detectLayoutGeometryAtPath(prepared.workingSourcePath, signal, prepared.sourcePath, prepared.report.sourceSha256, prepared.report.source)),
      detectedInputVariant: "original",
      coordinateSpace: "working",
    }
    if (preferUnmaskedSourceGeometry(workingGeometry, sourceGeometry)) workingGeometry = sourceGeometry
  }
  if (prepared.report.geometryCorrection?.applied !== true) {
    return workingGeometry
  }

  const correctedGeometry = {
    ...(await detectLayoutGeometryAtPath(
      prepared.geometryCorrectedPath,
      signal,
      prepared.sourcePath,
      prepared.report.sourceSha256,
      prepared.report.source
    )),
    detectedInputVariant: "geometry-corrected" as const,
    coordinateSpace: "geometry-corrected" as const,
  }
  if (preserveCalibratedSourceGeometry(workingGeometry, correctedGeometry)) return workingGeometry
  const sourceConfidence = workingGeometry.confidence ?? 0
  const correctedConfidence = correctedGeometry.confidence ?? 0
  const correctedIsUsable = Boolean(
    correctedGeometry.layoutHint &&
      correctedConfidence >= 0.2 &&
      (workingGeometry.layoutHint === undefined ||
        workingGeometry.layoutHint === null ||
        correctedGeometry.layoutHint === workingGeometry.layoutHint ||
        correctedConfidence >= sourceConfidence + 0.2) &&
      correctedConfidence + 0.15 >= sourceConfidence
  )
  return correctedIsUsable
    ? correctedGeometry
    : workingGeometry
}

async function detectLayoutGeometryAtPath(
  inputPath: string,
  signal?: AbortSignal,
  calibrationSourcePath?: string,
  sourceSha256?: string,
  sourceSize?: { width: number; height: number },
): Promise<LayoutGeometryReport> {
  try {
    const { stdout } = await execFileAsync(
      openEcgPythonPath(),
      [
        LAYOUT_DETECTOR_PATH,
        "--input",
        inputPath,
        ...(calibrationSourcePath ? ["--calibration-source", calibrationSourcePath] : []),
      ],
      {
        cwd: RESOURCE_ROOT,
        env: subprocessEnvironment(),
        maxBuffer: 1024 * 1024,
        signal,
        timeout: LAYOUT_DETECTION_TIMEOUT_MS,
      }
    )
    const geometry = parseLayoutGeometryReport(stdout)
    if (sourceSha256 && sourceSize) {
      bindPrintedCalibrationSource(geometry.calibration?.printedSettings, { sha256: sourceSha256, ...sourceSize })
    }
    return attachSemanticLeadEvidence(geometry)
  } catch (error) {
    if (error instanceof EvidenceContractError) throw error
    return {
      detectionFailure: {
        method: "layout-detector-subprocess-v1",
        message: boundedSubprocessFailureDetail(error),
      },
    }
  }
}

function attachSemanticLeadEvidence(
  geometry: LayoutGeometryReport
): LayoutGeometryReport {
  const expectedLeads = expectedLayoutLeads(geometry.layoutHint ?? undefined)
  const normalizedLayout = normalizeQaLayout(geometry.layoutHint ?? undefined)
  const expectedOrder = normalizedLayout?.startsWith("cabrera")
    ? "cabrera"
    : "standard"
  const semanticRecognitionConfirmed = (
    validation:
      | LayoutGeometryReport["leadLabelValidation"]
      | LayoutGeometryReport["precordialLabelValidation"]
      | LayoutGeometryReport["limbLabelValidation"]
      | undefined
  ) => {
    const recognition = validation?.semanticRecognition
    return Boolean(
      validation?.passed === true &&
        validation.order === expectedOrder &&
        validation.semanticIdentityConfirmed === true &&
        recognition?.passed === true &&
        recognition.semanticIdentityConfirmed === true &&
        recognition.order === expectedOrder &&
        recognition.method === validation.method &&
        recognition.confidence > 0 &&
        recognition.failureReasons.length === 0 &&
        recognition.expectedLabels?.length === expectedLeads.length &&
        recognition.expectedLabels.every(
          (lead, index) => lead === expectedLeads[index]
        ) &&
        recognition.recognizedLabels?.length === expectedLeads.length &&
        recognition.recognizedLabels.every(
          (lead, index) => lead === expectedLeads[index]
        )
    )
  }
  const labelValidated = Boolean(
    semanticRecognitionConfirmed(geometry.leadLabelValidation)
  )
  const pairedLimbLabels = Boolean(
    semanticRecognitionConfirmed(geometry.limbLabelValidation)
  )
  const pairedPanelLabels =
    semanticRecognitionConfirmed(geometry.precordialLabelValidation) &&
    pairedLimbLabels
  const passed = Boolean(
    expectedLeads.length > 0 &&
      (labelValidated || pairedPanelLabels)
  )
  const reasons = passed
    ? [
        labelValidated
          ? "explicit-lead-label-sequence"
          : "paired-limb-and-precordial-labels",
      ]
    : [
        expectedLeads.length === 0
          ? "unsupported-or-unknown-layout"
          : "lead-label-values-and-order-not-confirmed",
      ]
  return {
    ...geometry,
    semanticLeadEvidence: {
      passed,
      confidence: passed ? geometry.confidence ?? 0 : 0,
      method: "pre-extraction-lead-label-and-layout-gate-v1",
      visibleLeads: passed ? expectedLeads : [],
      reasons,
    },
  }
}

function validatedCalibration(geometry: LayoutGeometryReport) {
  const calibration = geometry.calibration
  if (!calibrationIsUsable(calibration)) {
    return undefined
  }
  return calibration as Required<
    Pick<
      NonNullable<LayoutGeometryReport["calibration"]>,
      "paperSpeedMmPerSecond" | "gainMmPerMv" | "confidence"
    >
  > & NonNullable<LayoutGeometryReport["calibration"]>
}

function sixByTwoPanelCropBoxes(
  preprocessing: PreprocessingReport,
  geometry: LayoutGeometryReport
): { left: RasterCropBox; right: RasterCropBox } {
  const { width, height } = geometryRasterDimensions(preprocessing, geometry)
  const centers = geometry.rowCenters ?? []
  const primaryBottom =
    centers.length >= 7
      ? clamp(
          Math.round((centers[5] + centers[6]) / 2),
          1,
          height
        )
      : Math.round(height * 0.84)
  const overlap = Math.max(4, Math.round(width * 0.025))
  const split = Math.round(width / 2)
  return {
    left: {
      left: 0,
      top: 0,
      right: Math.min(width, split + overlap),
      bottom: primaryBottom,
    },
    right: {
      left: Math.max(0, split - overlap),
      top: 0,
      right: width,
      bottom: primaryBottom,
    },
  }
}

function deterministicCropProposals(
  preprocessing: PreprocessingReport,
  geometry: LayoutGeometryReport
) {
  const { width, height } = geometryRasterDimensions(preprocessing, geometry)
  const proposals: Array<{
    id: string
    label: string
    cropBox: RasterCropBox
    selectionEligible: boolean
  }> = []
  const content = validCropBox(geometry.contentBox, width, height)
  const contentAreaFraction = content
    ? ((content.right - content.left) * (content.bottom - content.top)) /
      (width * height)
    : 1
  if (
    content &&
    (geometry.contentConfidence ?? 0) >= 0.5 &&
    contentAreaFraction <= 0.92
  ) {
    proposals.push({
      id: "content",
      label: "Grid/content-cropped",
      cropBox: content,
      selectionEligible: true,
    })
  }

  const base = content ?? { left: 0, top: 0, right: width, bottom: height }
  const baseWidth = base.right - base.left
  const baseHeight = base.bottom - base.top
  const aspectRatio = baseWidth / Math.max(baseHeight, 1)
  if (aspectRatio < 1.35 && baseHeight >= 480) {
    const overlap = Math.max(8, Math.round(baseHeight * 0.04))
    const middle = Math.round((base.top + base.bottom) / 2)
    proposals.push(
      {
        id: "upper-panel",
        label: "Upper composite panel",
        cropBox: {
          left: base.left,
          top: base.top,
          right: base.right,
          bottom: Math.min(base.bottom, middle + overlap),
        },
        selectionEligible: false,
      },
      {
        id: "lower-panel",
        label: "Lower composite panel",
        cropBox: {
          left: base.left,
          top: Math.max(base.top, middle - overlap),
          right: base.right,
          bottom: base.bottom,
        },
        selectionEligible: false,
      }
    )
  } else if (aspectRatio > 3.2 && baseWidth >= 900) {
    const overlap = Math.max(8, Math.round(baseWidth * 0.025))
    const middle = Math.round((base.left + base.right) / 2)
    proposals.push(
      {
        id: "left-panel",
        label: "Left composite panel",
        cropBox: {
          left: base.left,
          top: base.top,
          right: Math.min(base.right, middle + overlap),
          bottom: base.bottom,
        },
        selectionEligible: false,
      },
      {
        id: "right-panel",
        label: "Right composite panel",
        cropBox: {
          left: Math.max(base.left, middle - overlap),
          top: base.top,
          right: base.right,
          bottom: base.bottom,
        },
        selectionEligible: false,
      }
    )
  }

  const unique = new Map<string, (typeof proposals)[number]>()
  for (const proposal of proposals) {
    const crop = validCropBox(proposal.cropBox, width, height)
    if (!crop) continue
    const key = `${crop.left}:${crop.top}:${crop.right}:${crop.bottom}`
    unique.set(key, { ...proposal, cropBox: crop })
  }
  return [...unique.values()]
}

function geometryRasterDimensions(
  preprocessing: PreprocessingReport,
  geometry: LayoutGeometryReport
) {
  if (geometry.coordinateSpace === "geometry-corrected") {
    return {
      width:
        preprocessing.geometryCorrection?.outputWidth ??
        preprocessing.workingImage?.width ??
        preprocessing.source.width,
      height:
        preprocessing.geometryCorrection?.outputHeight ??
        preprocessing.workingImage?.height ??
        preprocessing.source.height,
    }
  }
  return {
    width: preprocessing.workingImage?.width ?? preprocessing.source.width,
    height: preprocessing.workingImage?.height ?? preprocessing.source.height,
  }
}

function validCropBox(
  cropBox: RasterCropBox | null | undefined,
  width: number,
  height: number
) {
  if (!cropBox) return undefined
  const crop = {
    left: clamp(Math.round(cropBox.left), 0, width - 1),
    top: clamp(Math.round(cropBox.top), 0, height - 1),
    right: clamp(Math.round(cropBox.right), 1, width),
    bottom: clamp(Math.round(cropBox.bottom), 1, height),
  }
  if (
    crop.right - crop.left < 320 ||
    crop.bottom - crop.top < 160 ||
    crop.right <= crop.left ||
    crop.bottom <= crop.top
  ) {
    return undefined
  }
  return crop
}

async function buildSixByTwoRhythmCompositeCandidate({
  run,
  prepared,
  left,
  right,
  suffix,
  vectorizer,
  darkInkEnhancement,
  darkInkSupportRadius,
  labelThresh,
  device,
  signal,
  orientation = "side_by_side",
  targetLayout = "standard_6x2_with_r1_ignored",
  label: suppliedLabel,
}: {
  run: RunRecord
  prepared: PreparedRunInput
  left: CandidateResult
  right: CandidateResult
  suffix: string
  vectorizer: DigitizerVectorizer
  darkInkEnhancement: boolean
  darkInkSupportRadius?: number
  labelThresh?: number
  device: DigitizerComputeDevice
  signal?: AbortSignal
  orientation?: "side_by_side" | "stacked"
  targetLayout?: "standard_6x2_with_r1_ignored" | "standard_6x2" | "standard_12x1"
  label?: string
}): Promise<CandidateResult> {
  const id = `${SIX_BY_TWO_RHYTHM_COMPOSITE_PREFIX}-${suffix}`
  const label = suppliedLabel ?? "6 × 2 + rhythm panel-composite extraction"
  const compositeOrientation = orientation ?? "side_by_side"
  const candidateDir = path.join(runDirectory(run.id), "candidates", id)
  const localPath = relativePath(candidateDir)
  const startedAt = performance.now()
  const leftInputVariant = left.parameters.inputVariant ?? "original"
  const rightInputVariant = right.parameters.inputVariant ?? "original"
  const compositeInputVariant =
    leftInputVariant === rightInputVariant
      ? leftInputVariant
      : [leftInputVariant, rightInputVariant].every(
            isAnnotationSafeInputVariant
          )
        ? "annotation-masked"
        : "original"
  const parameters: DigitizerCandidateConfig = {
    kind: "panel-composite",
    id,
    label,
    resampleSize: 1500,
    upscaleToMaxDimension: 1500,
    ...(darkInkEnhancement ? { darkInkEnhancement: true } : {}),
    ...(darkInkSupportRadius ? { darkInkSupportRadius } : {}),
    ...(labelThresh !== undefined ? { labelThresh } : {}),
    layoutConstraint: targetLayout,
    inputVariant: compositeInputVariant,
    vectorizer,
    device,
  }

  if (
    left.status !== "completed" ||
    right.status !== "completed" ||
    !left.canonical ||
    !right.canonical ||
    !left.diagnosticPath ||
    !right.diagnosticPath ||
    !left.parameters.layoutConstraint ||
    left.layout !== left.parameters.layoutConstraint ||
    !right.parameters.layoutConstraint ||
    right.layout !== right.parameters.layoutConstraint
  ) {
    return {
      id,
      label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(parameters),
      runtimeMs: performance.now() - startedAt,
      message:
        "The paired limb and precordial panel extractions did not both satisfy constrained layout evidence.",
      score: Number.POSITIVE_INFINITY,
    }
  }

  const layout = targetLayout
  const canonical =
    compositeOrientation === "stacked"
      ? suppressFullWidthPanelBoundaries(
          combineStackedPanelCanonicals(left.canonical, right.canonical)
        )
      : suppressConstrainedPanelBoundaries(
          combineSixByTwoPanelCanonicals(left.canonical, right.canonical)
        )
  const qa = evaluateQa(canonical, layout)
  const layoutCosts = [left.layoutCost, right.layoutCost].filter(
    (cost): cost is number => Number.isFinite(cost)
  )
  const layoutCost =
    layoutCosts.length > 0 ? Math.max(...layoutCosts) : undefined
  const scoreBreakdown = scoreCandidate(
    qa,
    layout,
    layoutCost,
    parameters,
    prepared.report
  )
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  )
  qa.score = score
  qa.scoreBreakdown = scoreBreakdown

  const canonicalPath = path.join(
    candidateDir,
    "panel_composite_timeseries_canonical.csv"
  )
  const diagnosticPath = path.join(candidateDir, "panel_composite.png")
  const metadataPath = path.join(candidateDir, "digitization_metadata.csv")
  await fs.rm(candidateDir, { force: true, recursive: true })
  await fs.mkdir(candidateDir, { recursive: true })
  await writeCanonicalCsv(canonical, canonicalPath)
  await stitchDiagnosticOverlays(
    left.diagnosticPath,
    right.diagnosticPath,
    diagnosticPath,
    compositeOrientation,
    signal
  )
  await fs.writeFile(
    metadataPath,
    [
      "file_path,matching_cost,is_flipped,lead_layout",
      `panel_composite,${layoutCost ?? ""},False,${layout}`,
      "",
    ].join("\n"),
    "utf8"
  )

  return {
    id,
    label,
    localPath,
    leadSources: Object.fromEntries(
      LEAD_ORDER.map((lead) => [
        lead,
        LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? left.id : right.id,
      ])
    ),
    intervalLineage: Object.fromEntries(LEAD_ORDER.flatMap(lead=>{
      const source=LAYOUT_COLUMNS.standard_6x2[lead]===0 ? left : right
      const segment=canonicalLeadSegment(canonical,layout,lead)
      if (!source.canonical || !segment) return []
      const sourceCount=source.canonical.rows.length,targetCount=segment.values.length
      const contributor={...directContributor(source.id,0,sourceCount),alignment:{referenceLength:targetCount,timeScale:(sourceCount-1)/(targetCount-1),shiftSamples:(sourceCount-targetCount)/2,subtractOffsetUv:0}}
      return [[lead,intervalLineage(segment.values,contributor)]]
    })),
    status: "completed",
    parameters: parametersForCandidate(parameters),
    layout,
    layoutCost,
    effectiveSampleRateHz: Math.min(
      left.effectiveSampleRateHz ?? SAMPLE_RATE_HZ,
      right.effectiveSampleRateHz ?? SAMPLE_RATE_HZ
    ),
    panelTimingCorrections: [],
    runtimeMs:
      (left.runtimeMs ?? 0) +
      (right.runtimeMs ?? 0) +
      (performance.now() - startedAt),
    qa,
    canonicalPath,
    diagnosticPath,
    metadataPath,
    canonical,
    score,
    scoreBreakdown,
  }
}

async function stitchDiagnosticOverlays(
  firstPath: string,
  secondPath: string,
  outputPath: string,
  orientation: "side_by_side" | "stacked",
  signal?: AbortSignal
) {
  const script = [
    "from PIL import Image",
    "import sys",
    "with Image.open(sys.argv[1]) as first_source, Image.open(sys.argv[2]) as second_source:",
    "    first = first_source.convert('RGB')",
    "    second = second_source.convert('RGB')",
    "    if sys.argv[4] == 'stacked':",
    "        canvas = Image.new('RGB', (max(first.width, second.width), first.height + second.height), 'white')",
    "        canvas.paste(first, (0, 0))",
    "        canvas.paste(second, (0, first.height))",
    "    else:",
    "        canvas = Image.new('RGB', (first.width + second.width, max(first.height, second.height)), 'white')",
    "        canvas.paste(first, (0, 0))",
    "        canvas.paste(second, (first.width, 0))",
    "    canvas.save(sys.argv[3], format='PNG')",
  ].join("\n")
  await execFileAsync(
    openEcgPythonPath(),
    ["-c", script, firstPath, secondPath, outputPath, orientation],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 1024 * 1024,
      signal,
      timeout: 30_000,
    }
  )
}

function combineSixByTwoPanelCanonicals(
  left: CanonicalCsv,
  right: CanonicalCsv
): CanonicalCsv {
  const panelSamples = (SAMPLE_RATE_HZ * PAGE_DURATION_SECONDS) / 2
  const rows = Array.from(
    { length: panelSamples * 2 },
    () => LEAD_ORDER.map(() => Number.NaN)
  )

  for (const lead of LEAD_ORDER) {
    const source =
      LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? left : right
    const sourceIndex = source.leads.indexOf(lead)
    const targetIndex = LEAD_ORDER.indexOf(lead)
    if (sourceIndex === -1 || targetIndex === -1) continue

    const sourceValues = source.rows.map((row) => row[sourceIndex])
    const values = resamplePanelValues(
      sourceValues,
      0,
      Math.max(0, sourceValues.length - 1),
      panelSamples
    )
    const targetStart =
      LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? 0 : panelSamples
    values.forEach((value, sample) => {
      rows[targetStart + sample][targetIndex] = value
    })
  }

  return {
    leads: [...LEAD_ORDER],
    rows,
  }
}

function combineStackedPanelCanonicals(
  limb: CanonicalCsv,
  precordial: CanonicalCsv
): CanonicalCsv {
  const rows = Array.from(
    { length: SAMPLE_RATE_HZ * PAGE_DURATION_SECONDS },
    () => LEAD_ORDER.map(() => Number.NaN)
  )
  for (const lead of LEAD_ORDER) {
    const source = lead.startsWith("V") ? precordial : limb
    const sourceIndex = source.leads.indexOf(lead)
    const targetIndex = LEAD_ORDER.indexOf(lead)
    if (sourceIndex === -1 || targetIndex === -1) continue
    const sourceValues = source.rows.map((row) => row[sourceIndex])
    const values = resamplePanelValues(
      sourceValues,
      0,
      Math.max(0, sourceValues.length - 1),
      rows.length
    )
    values.forEach((value, sample) => {
      rows[sample][targetIndex] = value
    })
  }
  return { leads: [...LEAD_ORDER], rows }
}

function suppressFullWidthPanelBoundaries(canonical: CanonicalCsv): CanonicalCsv {
  const rows = canonical.rows.map((row) => [...row])
  const startMaskSamples = Math.ceil(
    rows.length * CONSTRAINED_PANEL_START_MASK_FRACTION
  )
  const endMaskSamples = Math.ceil(
    rows.length * CONSTRAINED_PANEL_END_MASK_FRACTION
  )
  for (const lead of LEAD_ORDER) {
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) continue
    for (let sample = 0; sample < startMaskSamples; sample += 1) {
      rows[sample][leadIndex] = Number.NaN
    }
    for (
      let sample = rows.length - endMaskSamples;
      sample < rows.length;
      sample += 1
    ) {
      rows[sample][leadIndex] = Number.NaN
    }
  }
  return { leads: [...canonical.leads], rows }
}

function suppressConstrainedPanelBoundaries(
  canonical: CanonicalCsv
): CanonicalCsv {
  const panelSamples = canonical.rows.length / 2
  const startMaskSamples = Math.ceil(
    panelSamples * CONSTRAINED_PANEL_START_MASK_FRACTION
  )
  const endMaskSamples = Math.ceil(
    panelSamples * CONSTRAINED_PANEL_END_MASK_FRACTION
  )
  const rows = canonical.rows.map((row) => [...row])

  for (const lead of LEAD_ORDER) {
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) continue
    const panelStart =
      LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? 0 : panelSamples
    const panelEnd = panelStart + panelSamples
    for (
      let sample = panelStart;
      sample < panelStart + startMaskSamples;
      sample += 1
    ) {
      rows[sample][leadIndex] = Number.NaN
    }
    for (
      let sample = panelEnd - endMaskSamples;
      sample < panelEnd;
      sample += 1
    ) {
      rows[sample][leadIndex] = Number.NaN
    }
  }

  return {
    leads: [...canonical.leads],
    rows,
  }
}

async function preprocessingRunAssets(
  prepared: PreparedRunInput
): Promise<Partial<Record<RunAssetKey, RunAsset>>> {
  return {
    preparedInput: await assetFromAbsolutePath(
      "Colour/grid preprocessed input",
      prepared.enhancedPath,
      prepared.report.sourceSha256
    ),
    geometryCorrectedInput: await assetFromAbsolutePath(
      "Geometry-corrected input",
      prepared.geometryCorrectedPath,
      prepared.report.sourceSha256
    ),
    artifactPreprocessedInput: await assetFromAbsolutePath(
      "Artifact-specialist input",
      prepared.artifactPreprocessedPath,
      prepared.report.sourceSha256
    ),
    annotationMask: await assetFromAbsolutePath(
      "Detected annotation mask",
      prepared.maskPath,
      prepared.report.sourceSha256
    ),
    provenanceJson: await assetFromAbsolutePath(
      "Digitization provenance",
      prepared.reportPath,
      prepared.report.sourceSha256
    ),
  }
}

async function prepareCandidateInput(
  inputPath: string,
  inputDir: string,
  signal?: AbortSignal,
  upscaleToMaxDimension?: number,
  cropBox?: RasterCropBox
) {
  const extension = path.extname(inputPath).toLowerCase()
  const stem = safeOutputStem(path.parse(inputPath).name)
  await fs.rm(inputDir, { force: true, recursive: true })
  await fs.mkdir(inputDir, { recursive: true })
  const direct = DIRECT_DIGITIZER_EXTENSIONS.includes(extension)
  if (!direct && !CONVERTIBLE_DIGITIZER_EXTENSIONS.includes(extension)) {
    throw new Error(`Unsupported ECG image extension for digitization: ${extension}`)
  }
  const mode = upscaleToMaxDimension || cropBox || !direct ? "png" : "copy"
  const preparedInputPath = path.join(inputDir, `${stem}${mode === "png" ? ".png" : extension}`)
  const preparation = await prepareCandidateRaster(inputPath, preparedInputPath, mode, signal, upscaleToMaxDimension, cropBox)
  await fs.writeFile(path.join(inputDir, "preparation.json"), JSON.stringify(preparation, null, 2) + "\n", "utf8")
  return { inputDir, stem, inputPath: preparedInputPath, preparation }
}

async function neuralFeatureCachePath(
  run: RunRecord,
  inputPath: string,
  resampleSize: number,
  device: DigitizerComputeDevice,
  rotateOnResample?: boolean
) {
  const digest = neuralFeatureCacheDigest(await fs.readFile(inputPath), resampleSize, device, rotateOnResample)
  const cacheDirectory = path.join(runDirectory(run.id), "neural-cache")
  await fs.mkdir(cacheDirectory, { recursive: true })
  return path.join(cacheDirectory, `${digest}.pt`)
}

function neuralFeatureCacheDigest(input: Buffer, resampleSize: number,
  device: DigitizerComputeDevice, rotateOnResample?: boolean) {
  const hash = createHash("sha256")
    .update("open-ecg-segmentation-cache-v1\0")
    .update(input)
    .update(`\0${resampleSize}\0${device}`)
  // Undefined/true retain historical cache identity. A source-preserving tensor
  // needs its own key even when resampling produces the same tensor dimensions.
  if (rotateOnResample === false) hash.update("\0source-orientation-v1")
  return hash.digest("hex")
}

async function pathExists(filePath: string) {
  try {
    await fs.access(filePath)
    return true
  } catch {
    return false
  }
}

function executePipelineModule(
  module: "candidate_preparation" | "decoder_correspondence",
  arguments_: string[],
  signal?: AbortSignal
) {
  // Python adds cwd ahead of PYTHONPATH. Callers may have an older package
  // in their checkout, so both helpers must resolve from this resource root.
  return execFileAsync(openEcgPythonPath(), ["-m", `ecg_pipeline.${module}`, ...arguments_], {
    cwd: RESOURCE_ROOT, env: subprocessEnvironment(), maxBuffer: 4 * 1024 * 1024, signal, timeout: 60_000,
  })
}

async function prepareCandidateRaster(
  inputPath: string,
  outputPath: string,
  mode: "copy" | "png",
  signal?: AbortSignal,
  upscaleToMaxDimension?: number,
  cropBox?: RasterCropBox
) {
  const { stdout } = await executePipelineModule("candidate_preparation", [
    "--input", inputPath, "--output", outputPath,
    "--mode", mode, "--target", String(upscaleToMaxDimension ?? 0),
    ...(cropBox ? ["--crop", String(cropBox.left), String(cropBox.top), String(cropBox.right), String(cropBox.bottom)] : []),
  ], signal)
  const receipt = parseCandidatePreparation(JSON.parse(stdout))
  const [input, prepared] = await Promise.all([fs.readFile(inputPath), fs.readFile(outputPath)])
  if (receipt.mode !== mode || !candidatePreparationMatchesRequest(receipt, upscaleToMaxDimension, cropBox) ||
      createHash("sha256").update(input).digest("hex") !== receipt.inputSha256 ||
      createHash("sha256").update(prepared).digest("hex") !== receipt.preparedSha256) {
    throw new EvidenceContractError("candidate_preparation_identity_mismatch", "Prepared candidate image does not match its preparation receipt.")
  }
  return receipt
}

async function publishSelectedCandidate(
  run: RunRecord,
  selected: CandidateResult,
  candidates: CandidateResult[],
  prepared: PreparedRunInput,
  geometry: LayoutGeometryReport,
  pipelineEvidence: DigitizerPipelineEvidence,
  quantitativeOutput: boolean,
  publicationReasonCode: PublicationReasonCode,
  signal?: AbortSignal
): Promise<PublishedCandidateResult> {
  if (
    !selected.canonical ||
    !selected.canonicalPath ||
    !selected.diagnosticPath ||
    !selected.metadataPath
  ) {
    throw new Error("The selected candidate is missing required output files.")
  }

  const exportsDir = path.join(runDirectory(run.id), "exports")
  await fs.rm(exportsDir, { force: true, recursive: true })
  await fs.mkdir(exportsDir, { recursive: true })

  const stem = path.parse(selected.canonicalPath).name.replace(
    /_timeseries_canonical$/,
    ""
  )
  const diagnosticPath = path.join(exportsDir, `${stem}.png`)
  const canonicalPath = path.join(exportsDir, `${stem}_timeseries_canonical.csv`)
  const metadataPath = path.join(exportsDir, "digitization_metadata.csv")
  const segmentsPath = path.join(exportsDir, `${stem}_segments_500hz.csv`)
  const uncertaintyPath = path.join(exportsDir, `${stem}_uncertainty.csv`)
  const segmentMapPath = path.join(exportsDir, `${stem}_segments.json`)
  const paperRenderPath = path.join(exportsDir, `${stem}_paper_render.png`)
  const coordinateEvidencePath = selected.sourceCoordinatePath && selected.sourceCoordinateEvidence
    ? path.join(exportsDir, "decoder-source-coordinates.npz") : undefined

  const sanitizedCanonical =
    suppressNearFlatLeads(
      sanitizeCanonicalForLayout(selected.canonical, selected.layout),
      selected.layout
    )
  let publishedCanonical = publishWithAnnotationEvidence(selected, prepared.report, sanitizedCanonical)
  let uncertaintyRows = buildUncertaintyRows(
    selected,
    candidates,
    prepared.report,
    publishedCanonical,
    { forPublication: true }
  )
  let sourceTimeEvidencePath: string | undefined
  let sourceTimePublication: (SourceTimeManifest & { evidenceFile: string; evidenceSha256: string; selectionQa?: DigitizerQa }) | undefined

  await fs.copyFile(selected.diagnosticPath, diagnosticPath)
  await writePublishedDigitizerMetadata(selected, metadataPath)
  if (quantitativeOutput) {
    if (coordinateEvidencePath && selected.sourceCoordinatePath) {
      await fs.copyFile(selected.sourceCoordinatePath, coordinateEvidencePath)
    }
    await writeCanonicalCsv(publishedCanonical, canonicalPath)
    await writeCompactSegmentsCsv(canonicalPath, segmentsPath, selected.layout)
    await writeUncertaintyCsv(uncertaintyRows, uncertaintyPath)
    const descriptors = buildSelectedSegmentDescriptors(selected, candidates, prepared.report, geometry, publishedCanonical)
    const segmentMap = buildSegmentEvidence({ runId: run.id, sourceSha256: prepared.report.sourceSha256,
      canonicalSha256: createHash("sha256").update(await fs.readFile(canonicalPath)).digest("hex"),
      canonicalSampleCount: publishedCanonical.rows.length, descriptors,
      omittedSourceSegments: selected.layout?.includes("with_r1")
        ? [{ lead: "II", role: selected.layout.includes("ignored") ? "rhythm" : "panel", reason: "Separate repeated source segment is not represented by this canonical lead column." }] : [] })
    await fs.writeFile(segmentMapPath, JSON.stringify(segmentMap, null, 2) + "\n", "utf8")
    if (selected.sourceCoordinatePath && selected.sourceCoordinateEvidence && sourceTimePublicationEligible(selected, isDerivedCandidate(selected),
      [prepared.report.source.width, prepared.report.source.height])) {
      const converted = await applySourceTimePublication({
        sourcePath: prepared.sourcePath, sourceSha256: prepared.report.sourceSha256,
        coordinatePath: selected.sourceCoordinatePath, coordinateSha256: selected.sourceCoordinateEvidence.sha256,
        canonicalPath, uncertaintyPath, segmentPath: segmentMapPath,
        directory: path.join(runDirectory(run.id), "candidates", "source-time-publication"),
        python: openEcgPythonPath(), resourceRoot: RESOURCE_ROOT, environment: subprocessEnvironment("cpu"), signal,
        acquire: () => nativeExtractionSemaphore.acquire(),
      })
      sourceTimeEvidencePath = path.join(exportsDir, "source-time-evidence.zip")
      await fs.copyFile(converted.bundlePath, sourceTimeEvidencePath)
      if (createHash("sha256").update(await fs.readFile(sourceTimeEvidencePath)).digest("hex") !== converted.bundleSha256) {
        throw new EvidenceContractError("source_time_retention_mismatch", "Source timing evidence changed during retention.")
      }
      sourceTimePublication = { ...converted.manifest, evidenceFile: "exports/source-time-evidence.zip", evidenceSha256: converted.bundleSha256 }
      if (converted.manifest.state === "converted") {
        publishedCanonical = await readCanonicalCsv(converted.canonicalPath!)
        uncertaintyRows = converted.uncertaintyRows!
        sourceTimePublication.selectionQa = selected.qa
        selected.qa = evaluateQa(publishedCanonical, selected.layout, true)
        await fs.copyFile(converted.canonicalPath!, canonicalPath)
        await fs.copyFile(converted.uncertaintyPath!, uncertaintyPath)
        await fs.copyFile(converted.segmentPath!, segmentMapPath)
        await fs.copyFile(converted.diagnosticPath!, diagnosticPath)
        await writeCompactSegmentsCsv(canonicalPath, segmentsPath, selected.layout)
      }
    }
    await renderPaperFromSegmentsCsv({
      csvPath: segmentsPath,
      outputPath: paperRenderPath,
      uncertaintyPath,
      layout: selected.layout,
      effectiveSampleRateHz: selected.effectiveSampleRateHz,
      paperSpeedMmPerSecond:
        validatedCalibration(geometry)?.paperSpeedMmPerSecond,
      gainMmPerMv: validatedCalibration(geometry)?.gainMmPerMv,
      signal,
    })
  }
  updateQaWithUncertainty(selected, uncertaintyRows)
  const reliability = reliabilitySummary(selected, uncertaintyRows, prepared.report, publicationReasonCode)
  if (sourceTimePublication?.state === "converted") {
    reliability.confidence = "lower"
    reliability.confidenceReasons = [...(reliability.confidenceReasons ?? []), "Time coordinates use source-grid observations. Compare the remapped source overlay and timing evidence with the original; source trace and lead identities still require review."]
  }
  await writeDigitizationProvenance({
    path: prepared.reportPath,
    preprocessing: prepared.report,
    selected,
    candidates,
    reliability,
    calibration: geometry.calibration,
    pipelineEvidence,
    coordinateEvidenceFile: quantitativeOutput && coordinateEvidencePath ? "exports/decoder-source-coordinates.npz" : undefined,
    sourceTimePublication,
  })

  return {
    assets: {
      diagnostic: await assetFromAbsolutePath(
        diagnosticAssetLabel(selected),
        diagnosticPath,
        prepared.report.sourceSha256
      ),
      ...(quantitativeOutput
        ? {
            paperRender: await assetFromAbsolutePath(
              "ECG-paper render",
              paperRenderPath,
              prepared.report.sourceSha256
            ),
            canonicalCsv: await assetFromAbsolutePath(
              "Canonical CSV",
              canonicalPath,
              prepared.report.sourceSha256
            ),
            segmentsCsv: await assetFromAbsolutePath(
              "Compact 500 Hz CSV",
              segmentsPath,
              prepared.report.sourceSha256
            ),
            uncertaintyCsv: await assetFromAbsolutePath(
              "Sample-level uncertainty",
              uncertaintyPath,
              prepared.report.sourceSha256
            ),
            segmentMapJson: await assetFromAbsolutePath("Segment identity and timing evidence", segmentMapPath, prepared.report.sourceSha256),
            ...(coordinateEvidencePath ? { coordinateEvidence: await assetFromAbsolutePath("Decoder coordinate evidence", coordinateEvidencePath, prepared.report.sourceSha256) } : {}),
            ...(sourceTimeEvidencePath ? { sourceTimeEvidence: await assetFromAbsolutePath("Source timing and sample lineage", sourceTimeEvidencePath, prepared.report.sourceSha256) } : {}),
          }
        : {}),
      metadataCsv: await assetFromAbsolutePath(
        "Digitizer metadata",
        metadataPath,
        prepared.report.sourceSha256
      ),
    },
    reliability,
  }
}

function buildSelectedSegmentDescriptors(
  selected: CandidateResult,
  candidates: CandidateResult[],
  preprocessing: PreprocessingReport,
  geometry: LayoutGeometryReport,
  publishedCanonical: CanonicalCsv
): SegmentDescriptor[] {
  const descriptors: SegmentDescriptor[] = []
  const sourceSupportedRhythm = candidateHasSourceGridTiming(selected)
  const timing = sourceSupportedRhythm ? selected.sourceFidelity?.sourcePanelTiming : undefined
  const normalizedLayout = normalizeQaLayout(selected.layout)
  const rows = normalizedLayout ? LAYOUT_ROWS[normalizedLayout]?.rows : undefined
  if (!rows) throw new Error("Cannot export quantitative segment evidence for an unsupported layout.")
  for (const lead of expectedLayoutLeads(selected.layout)) {
    // The CSV already contains the full rhythm column. Its evidence must describe
    // every sample even when the source identity/timing has not been verified.
    const segment = canonicalLeadSegment(publishedCanonical, selected.layout, lead, true)
    if (!segment) continue
    const role = lead === "II" && segment.values.length === publishedCanonical.rows.length && rows[0].length > 1 ? "rhythm" : "panel"
    const rowIndex = role === "rhythm" ? 3 : rows.findIndex(row => row.includes(lead))
    const panelIndex = role === "rhythm" ? 0 : rows[rowIndex]?.indexOf(lead) ?? -1
    const sourceId = selected.leadSources?.[lead] ?? selected.id
    const identity = role === "rhythm" && !sourceSupportedRhythm
      ? { state: "inferred" as const, method: "full-width-candidate-rhythm-requires-source-review" }
      : exportedLeadIdentity(selected, candidates, lead)
    let recordedLineage = selected.intervalLineage?.[lead]
    if (recordedLineage) {
      try {
        validateIntervalLineage(recordedLineage, segment.values.length)
      } catch {
        // A quarter-length derivation cannot establish the full rhythm's origin.
        recordedLineage = undefined
      }
    }
    const hasIntervalLineage = Boolean(recordedLineage) || !isDerivedCandidate(selected)
    descriptors.push({ lead, panelIndex, rowIndex, canonicalStartSample: segment.start,
      sampleCount: segment.values.length, role,
      identityState: identity.state,
      identityMethod: identity.method,
      candidateId: sourceId, lineageState: hasIntervalLineage ? "interval_recorded" : "candidate_summary_only",
      ...(hasIntervalLineage ? {
        intervalLineage: intervalLineage(segment.values,directContributor(sourceId,segment.start,segment.values.length),recordedLineage),
      } : {}),
      sourceCrop: segmentSourceRegion(preprocessing, geometry, rowIndex, panelIndex, rows[0].length, role === "rhythm", role === "rhythm" ? timing?.rhythmRange : (timing?.version === 4 || timing?.version === 5) ? timing.rowPanelRanges[rowIndex]?.[panelIndex] : timing?.panelRanges[panelIndex]),
      ...(lead === "aVR" && (selected.parameters.semanticLeadIdentityOrder === "cabrera" || selected.layout?.startsWith("cabrera")) ? { sourceLabel: "-aVR", polarity: -1 as const } : {}),
      support: signalSupport(segment.values) })
  }
  return descriptors
}

function sanitizeCanonicalForLayout(
  canonical: CanonicalCsv,
  layout?: string
): CanonicalCsv {
  const rows = canonical.rows.map((row) => [...row])
  const expectedLeads = new Set(expectedLayoutLeads(layout))
  const normalizedLayout = normalizeQaLayout(layout)
  const layoutColumns = normalizedLayout
    ? LAYOUT_COLUMNS[normalizedLayout]
    : undefined
  if (!layoutColumns || expectedLeads.size === 0) {
    return { leads: [...canonical.leads], rows }
  }

  const columnCount = Math.max(...Object.values(layoutColumns)) + 1
  const segmentSamples = Math.floor(rows.length / columnCount)
  for (const lead of LEAD_ORDER) {
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) continue
    if (!expectedLeads.has(lead)) {
      for (const row of rows) row[leadIndex] = Number.NaN
      continue
    }
    if (lead === "II" && layout?.toLowerCase().includes("with_r1")) {
      continue
    }
    const column = layoutColumns[lead]
    const start = column * segmentSamples
    const end =
      column === columnCount - 1 ? rows.length : start + segmentSamples
    for (let sample = 0; sample < rows.length; sample += 1) {
      if (sample < start || sample >= end) {
        rows[sample][leadIndex] = Number.NaN
      }
    }
  }
  return { leads: [...canonical.leads], rows }
}

function suppressNearFlatLeads(canonical: CanonicalCsv, layout?: string) {
  const rows = canonical.rows.map((row) => [...row])
  const normalizedLayout = normalizeQaLayout(layout)
  const layoutColumns = normalizedLayout
    ? LAYOUT_COLUMNS[normalizedLayout]
    : undefined
  if (!layoutColumns) return { leads: [...canonical.leads], rows }

  const columnCount = Math.max(...Object.values(layoutColumns)) + 1
  const segmentSamples = Math.floor(rows.length / columnCount)
  for (const lead of expectedLayoutLeads(layout)) {
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) continue
    const fullWidthRhythm =
      lead === "II" && Boolean(layout?.toLowerCase().includes("with_r1"))
    const column = layoutColumns[lead]
    const start = fullWidthRhythm ? 0 : column * segmentSamples
    const end = fullWidthRhythm
      ? rows.length
      : column === columnCount - 1
        ? rows.length
        : start + segmentSamples
    const finiteValues = rows
      .slice(start, end)
      .map((row) => row[leadIndex])
      .filter(Number.isFinite)
      .sort((a, b) => a - b)
    if (finiteValues.length < MIN_SCORABLE_LEAD_SAMPLES) continue
    const robustAmplitudeUv =
      percentile(finiteValues, 0.99) - percentile(finiteValues, 0.01)
    if (robustAmplitudeUv >= MIN_ROBUST_LEAD_AMPLITUDE_UV) continue
    for (const row of rows) row[leadIndex] = Number.NaN
  }
  return { leads: [...canonical.leads], rows }
}

async function renderPaperFromSegmentsCsv({
  csvPath,
  outputPath,
  uncertaintyPath,
  layout,
  effectiveSampleRateHz,
  paperSpeedMmPerSecond,
  gainMmPerMv,
  signal,
}: {
  csvPath: string
  outputPath: string
  uncertaintyPath?: string
  layout?: string
  effectiveSampleRateHz?: number
  paperSpeedMmPerSecond?: number
  gainMmPerMv?: number
  signal?: AbortSignal
}) {
  await execFileAsync(
    openEcgPythonPath(),
    [
      PAPER_RENDERER_PATH,
      "--csv",
      csvPath,
      "--output",
      outputPath,
      ...(uncertaintyPath
        ? [
            "--uncertainty",
            uncertaintyPath,
          ]
        : []),
      "--layout",
      layout ?? "standard_6x2",
      "--title",
      "",
      ...(effectiveSampleRateHz
        ? [
            "--effective-sample-rate",
            String(effectiveSampleRateHz),
          ]
        : []),
      ...(paperSpeedMmPerSecond
        ? ["--paper-speed", String(paperSpeedMmPerSecond)]
        : []),
      ...(gainMmPerMv ? ["--gain", String(gainMmPerMv)] : []),
    ],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 4 * 1024 * 1024,
      signal,
      timeout: 60_000,
    }
  )
}

function applyCandidateDisagreementScores(candidates: CandidateResult[]) {
  for (const candidate of candidates) {
    if (!candidate.canonical || !candidate.scoreBreakdown) continue

    const disagreements: number[] = []
    for (const peer of candidates) {
      if (
        peer.id === candidate.id ||
        !peer.canonical ||
        candidateCropKey(peer) !== candidateCropKey(candidate) ||
        normalizeQaLayout(peer.layout) !== normalizeQaLayout(candidate.layout)
      ) {
        continue
      }

      for (const lead of LEAD_ORDER) {
        const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead)
        if (Number.isFinite(rmseUv)) {
          disagreements.push(rmseUv)
        }
      }
    }

    const typicalDisagreementUv = median(disagreements)
    const penalty = Number.isFinite(typicalDisagreementUv)
      ? Math.round(typicalDisagreementUv * 25)
      : 0
    candidate.scoreBreakdown.candidateDisagreementPenalty = penalty
    candidate.score = Object.values(candidate.scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    )
    if (candidate.qa) {
      candidate.qa.score = candidate.score
      candidate.qa.scoreBreakdown = candidate.scoreBreakdown
    }
  }
}

async function buildPeerGapRepairCandidate(
  run: RunRecord,
  candidates: CandidateResult[],
  preprocessing: PreprocessingReport
): Promise<CandidateResult | undefined> {
  const compatible = largestCompatibleCandidateGroup(
    candidates.filter((candidate) => !isDerivedCandidate(candidate))
  )
  const reference = compatible
    .filter(
      (candidate) =>
        candidate.canonical &&
        candidate.canonicalPath &&
        candidate.diagnosticPath &&
        candidate.metadataPath &&
        isConservativeCandidate(candidate) &&
        Boolean(normalizeSupportedEcgLayout(candidate.layout)) &&
        LEAD_ORDER.every((lead) =>
          candidateHasSemanticLeadIdentity(candidate, compatible, lead)
        ) &&
        LEAD_ORDER.every((lead) => candidateHasScorableLead(candidate, lead))
    )
    .sort(
      (a, b) =>
        candidateMissingSamples(a) - candidateMissingSamples(b) ||
        candidateErrorCount(a) - candidateErrorCount(b) ||
        a.score - b.score
    )[0]
  if (
    !reference?.canonical ||
    !reference.canonicalPath ||
    !reference.diagnosticPath ||
    !reference.metadataPath ||
    !reference.layout
  ) {
    return undefined
  }

  const canonical: CanonicalCsv = {
    leads: [...reference.canonical.leads],
    rows: reference.canonical.rows.map((row) => [...row]),
  }
  const leadSources: Record<string, string> = {}
  const leadLineage: Record<string, IntervalLineage[]> = {}
  let repairedSamples = 0

  for (const lead of LEAD_ORDER) {
    const referenceSegment = canonicalLeadSegment(
      reference.canonical,
      reference.layout,
      lead
    )
    const outputSegment = canonicalLeadSegment(canonical, reference.layout, lead)
    const leadIndex = canonical.leads.indexOf(lead)
    if (!referenceSegment || !outputSegment || leadIndex === -1) continue

    const alignedPeers = compatible.flatMap((peer) => {
      if (
        peer.id === reference.id ||
        isDerivedCandidate(peer) ||
        !candidateHasQuantitativeTimingEvidence(peer) ||
        !peer.canonical ||
        !isConservativeCandidate(peer) ||
        normalizeQaLayout(peer.layout) !== normalizeQaLayout(reference.layout) ||
        !candidateHasScorableLead(peer, lead) ||
        !candidateHasSemanticLeadIdentity(peer, compatible, lead)
      ) {
        return []
      }
      const peerSegment = canonicalLeadSegment(peer.canonical, peer.layout, lead)
      if (!peerSegment) return []
      const alignment = alignSeries(referenceSegment.values, peerSegment.values)
      if (
        !Number.isFinite(alignment.rmseUv) ||
        alignment.rmseUv > DISAGREEMENT_THRESHOLD_UV
      ) {
        return []
      }
      return [
        {
          id: peer.id,
          values: alignment.values,
          sourceVerified: peer.sourceFidelity?.passed === true,
          contributor: {candidateId:peer.id,sourceCanonicalStartSample:peerSegment.start,sourceSampleCount:peerSegment.values.length,
            alignment:{referenceLength:referenceSegment.values.length,timeScale:alignment.timeScale,shiftSamples:alignment.shift,subtractOffsetUv:alignment.offsetUv}},
        },
      ]
    })
    const repaired = repairShortPeerSupportedGaps(
      referenceSegment.values,
      alignedPeers
    )
    repaired.values.forEach((value, index) => {
      canonical.rows[outputSegment.start + index][leadIndex] = value
    })
    repairedSamples += repaired.repairedSamples
    leadLineage[lead] = intervalLineage(repaired.values,directContributor(reference.id,referenceSegment.start,referenceSegment.values.length),
      repaired.intervals.map(span=>({...span,operation:"aligned_peer_median",contributors:span.candidateIds.map(id=>alignedPeers.find(peer=>peer.id===id)!.contributor)})))
    leadSources[lead] =
      repaired.supportingCandidateIds.length > 0
        ? `${reference.id}+${repaired.supportingCandidateIds.join("+")}`
        : reference.id
  }

  if (repairedSamples === 0) return undefined
  const qa = evaluateQa(canonical, reference.layout)
  const config: DigitizerCandidateConfig = {
    kind: "peer-gap-repair",
    id: PEER_GAP_REPAIR_CANDIDATE_ID,
    label: "Peer-supported short-gap repair",
    resampleSize: reference.parameters.resampleSize,
    inputVariant: reference.parameters.inputVariant ?? "original",
    vectorizer: reference.parameters.vectorizer ?? "probability-centroid",
    device: reference.parameters.device ?? "cpu",
    ...(reference.parameters.cropBox
      ? { cropBox: reference.parameters.cropBox }
      : {}),
    planningPhase: "recovery",
    scheduleReason: "derived short-gap repair supported by agreeing peers",
  }
  const scoreBreakdown = scoreCandidate(
    qa,
    reference.layout,
    reference.layoutCost,
    config,
    preprocessing
  )
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  )
  qa.score = score
  qa.scoreBreakdown = scoreBreakdown

  const candidateDir = path.join(
    runDirectory(run.id),
    "candidates",
    PEER_GAP_REPAIR_CANDIDATE_ID
  )
  const canonicalPath = path.join(
    candidateDir,
    "peer_gap_repair_timeseries_canonical.csv"
  )
  const diagnosticPath = path.join(candidateDir, "peer_gap_repair.png")
  const metadataPath = path.join(candidateDir, "digitization_metadata.csv")
  await fs.rm(candidateDir, { force: true, recursive: true })
  await fs.mkdir(candidateDir, { recursive: true })
  await writeCanonicalCsv(canonical, canonicalPath)
  await fs.copyFile(reference.diagnosticPath, diagnosticPath)
  await fs.copyFile(reference.metadataPath, metadataPath)

  return {
    id: PEER_GAP_REPAIR_CANDIDATE_ID,
    label: config.label,
    localPath: relativePath(candidateDir),
    leadSources,
    intervalLineage: leadLineage,
    status: "completed",
    parameters: parametersForCandidate(config),
    layout: reference.layout,
    layoutCost: reference.layoutCost,
    effectiveSampleRateHz: reference.effectiveSampleRateHz,
    panelTimingCorrections: reference.panelTimingCorrections,
    runtimeMs: 0,
    qa,
    canonicalPath,
    diagnosticPath,
    metadataPath,
    canonical,
    score,
    scoreBreakdown,
  }
}

function repairShortPeerSupportedGaps(
  reference: number[],
  peers: Array<{
    id: string
    values: number[]
    sourceVerified: boolean
  }>
) {
  const values = [...reference]
  const supportingCandidateIds = new Set<string>()
  const intervals: Array<{startSample:number;endSample:number;candidateIds:string[]}> = []
  let repairedSamples = 0
  const gaps = contiguousGaps(reference.map(Number.isFinite)).filter(
    (gap) =>
      gap.start > 0 &&
      gap.end < reference.length &&
      gap.length <= MAX_PEER_GAP_REPAIR_SAMPLES
  )

  for (const gap of gaps) {
    const supporters = peers.filter((peer) => {
      const supportsGap = peer.values
        .slice(gap.start, gap.end)
        .every(Number.isFinite)
      if (!supportsGap) return false
      const left = peer.values[gap.start - 1]
      const right = peer.values[gap.end]
      return (
        Number.isFinite(left) &&
        Number.isFinite(right) &&
        Math.abs(left - reference[gap.start - 1]) <=
          DISAGREEMENT_THRESHOLD_UV &&
        Math.abs(right - reference[gap.end]) <= DISAGREEMENT_THRESHOLD_UV
      )
    })
    if (
      !supporters.some((peer) => peer.sourceVerified) &&
      supporters.length < 2
    ) {
      continue
    }

    const replacements: number[] = []
    let supported = true
    for (let index = gap.start; index < gap.end; index += 1) {
      const sampleValues = supporters
        .map((peer) => peer.values[index])
        .filter(Number.isFinite)
      const minimum = Math.min(...sampleValues)
      const maximum = Math.max(...sampleValues)
      if (
        sampleValues.length === 0 ||
        maximum - minimum > DISAGREEMENT_THRESHOLD_UV
      ) {
        supported = false
        break
      }
      replacements.push(median(sampleValues))
    }
    if (!supported) continue
    replacements.forEach((value, offset) => {
      values[gap.start + offset] = value
    })
    repairedSamples += gap.length
    intervals.push({startSample:gap.start,endSample:gap.end,candidateIds:supporters.map(peer=>peer.id).sort()})
    supporters.forEach((peer) => supportingCandidateIds.add(peer.id))
  }

  return {
    values,
    repairedSamples,
    supportingCandidateIds: [...supportingCandidateIds].sort(),
    intervals,
  }
}

function isDerivedCandidate(candidate: CandidateResult) {
  return candidateCapabilities(candidate.parameters).derived
}

async function buildLeadFusionCandidate(
  run: RunRecord,
  candidates: CandidateResult[],
  preprocessing: PreprocessingReport,
  recorder?: SelectionEvidenceRecorder
): Promise<CandidateResult | undefined> {
  const compatible = largestCompatibleCandidateGroup(candidates)
  recorder?.observe(compatible, "fusion-compatible-pool")
  if (compatible.length === 0) return undefined

  const reference = [...compatible].sort((a, b) => {
    const scorableDelta =
      candidateScorableLeadCount(b) - candidateScorableLeadCount(a)
    return scorableDelta || a.score - b.score
  })[0]
  if (
    !reference.canonical ||
    !reference.layout ||
    !reference.diagnosticPath ||
    !reference.metadataPath
  ) {
    return undefined
  }

  const leadSources: Record<string, CandidateResult> = {}
  const leadCorroborators: Record<string, string[]> = {}
  const fullWidthRhythmLeads = new Set<string>()
  for (const lead of LEAD_ORDER) {
    const trustedCandidates = compatible.filter((candidate) =>
      candidateHasTrustedLead(candidate, compatible, lead)
    )
    const fullWidthRhythmCandidates = trustedCandidates.filter((candidate) =>
      candidateHasCorroboratedFullWidthRhythmLead(
        candidate,
        compatible,
        lead
      )
    )
    const source = selectLeadSourceCandidate(
      fullWidthRhythmCandidates.length > 0
        ? fullWidthRhythmCandidates
        : trustedCandidates,
      preprocessing,
      reference.layout,
      lead
    )
    if (!source) return undefined
    leadSources[lead] = source
    if (fullWidthRhythmCandidates.some((candidate) => candidate.id === source.id)) {
      fullWidthRhythmLeads.add(lead)
    }
    leadCorroborators[lead] = trustedCandidates
      .map((candidate) => candidate.id)
      .sort()
  }

  const canonical = fuseLeadCandidates(
    reference.canonical,
    reference.layout,
    leadSources,
    fullWidthRhythmLeads
  )
  if (recorder) {
    recorder.fusion = {
      referenceCandidateId: reference.id,
      diagnostic: { kind: "copied-reference-candidate", candidateId: reference.id, representsFinalFusion: false },
      leads: LEAD_ORDER.flatMap(lead => {
        const source = leadSources[lead]
        const fullWidthRhythm = fullWidthRhythmLeads.has(lead)
        const segment = source.canonical && canonicalLeadSegment(source.canonical, source.layout, lead, fullWidthRhythm)
        return segment ? [{ lead, sourceCandidateId: source.id, fullWidthRhythm,
          sourceStartSample: segment.start, sourceSampleCount: segment.values.length }] : []
      }),
    }
  }
  const qa = evaluateQa(canonical, reference.layout)
  const sourceCandidates = [...new Set(Object.values(leadSources))]
  const device =
    sourceCandidates.find((candidate) => candidate.parameters.device)?.parameters
      .device ?? "cpu"
  const sourceInputVariants = [
    ...new Set(
      sourceCandidates.map(
        (candidate) => candidate.parameters.inputVariant ?? "original"
      )
    ),
  ]
  const inputVariant =
    sourceInputVariants.length === 1
      ? sourceInputVariants[0]
      : sourceInputVariants.every(isAnnotationSafeInputVariant)
        ? "annotation-masked"
        : "original"
  const vectorizer = sourceCandidates.every(
    (candidate) => candidate.parameters.vectorizer === "dynamic-path"
  )
    ? "dynamic-path"
    : "probability-centroid"
  const resampleSize = Math.max(
    ...sourceCandidates.map((candidate) => candidate.parameters.resampleSize)
  )
  const fusionConfig: DigitizerCandidateConfig = {
    kind: "lead-fusion",
    id: LEAD_FUSION_CANDIDATE_ID,
    label: "Per-lead consensus extraction",
    resampleSize,
    inputVariant,
    vectorizer,
    device,
    ...(reference.parameters.cropBox
      ? { cropBox: reference.parameters.cropBox }
      : {}),
    planningPhase: "recovery",
    scheduleReason: "per-lead fusion of independently trusted candidates",
  }
  const scoreBreakdown = scoreCandidate(
    qa,
    reference.layout,
    reference.layoutCost,
    fusionConfig,
    preprocessing
  )
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  )
  qa.score = score
  qa.scoreBreakdown = scoreBreakdown

  const candidateDir = path.join(
    runDirectory(run.id),
    "candidates",
    LEAD_FUSION_CANDIDATE_ID
  )
  const canonicalPath = path.join(
    candidateDir,
    "lead_fusion_timeseries_canonical.csv"
  )
  const diagnosticPath = path.join(candidateDir, "lead_fusion.png")
  const metadataPath = path.join(candidateDir, "digitization_metadata.csv")
  await fs.rm(candidateDir, { force: true, recursive: true })
  await fs.mkdir(candidateDir, { recursive: true })
  await writeCanonicalCsv(canonical, canonicalPath)
  await fs.copyFile(reference.diagnosticPath, diagnosticPath)
  await fs.copyFile(reference.metadataPath, metadataPath)

  const fusedResult: CandidateResult = {
    id: LEAD_FUSION_CANDIDATE_ID,
    label: fusionConfig.label,
    localPath: relativePath(candidateDir),
    leadSources: Object.fromEntries(
      LEAD_ORDER.map((lead) => [lead, leadSources[lead].id])
    ),
    leadCorroborators,
    intervalLineage: Object.fromEntries(LEAD_ORDER.flatMap(lead=>{
      const source=leadSources[lead]
      const sourceSegment=source.canonical && canonicalLeadSegment(source.canonical,source.layout,lead)
      const outputSegment=canonicalLeadSegment(canonical,reference.layout,lead)
      if (!sourceSegment || !outputSegment) return []
      const contributor=directContributor(source.id,sourceSegment.start,sourceSegment.values.length)
      contributor.alignment.referenceLength=outputSegment.values.length
      return [[lead,intervalLineage(outputSegment.values,contributor)]]
    })),
    status: "completed",
    parameters: parametersForCandidate(fusionConfig),
    layout: reference.layout,
    layoutCost: reference.layoutCost,
    effectiveSampleRateHz: Math.min(
      ...sourceCandidates.map(
        (candidate) => candidate.effectiveSampleRateHz ?? SAMPLE_RATE_HZ
      )
    ),
    panelTimingCorrections: reference.panelTimingCorrections,
    runtimeMs: 0,
    qa,
    canonicalPath,
    diagnosticPath,
    metadataPath,
    canonical,
    score,
    scoreBreakdown,
  }
  const disagreementPenalty = fusionDisagreementPenalty(
    buildUncertaintyRows(
      fusedResult,
      [...candidates, fusedResult],
      preprocessing
    )
  )
  scoreBreakdown.candidateDisagreementPenalty += disagreementPenalty
  fusedResult.score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  )
  qa.score = fusedResult.score

  return fusedResult
}

function fusionDisagreementPenalty(
  rows: Array<Pick<UncertaintyRow, "status">>
) {
  const disagreementSamples = rows.filter((row) =>
    row.status.includes("disagreement")
  ).length
  return (
    disagreementSamples *
    DIGITIZER_POLICY.fusionDisagreementPenaltyPerSample
  )
}

function largestCompatibleCandidateGroup(candidates: CandidateResult[]) {
  const groups = new Map<string, CandidateResult[]>()
  for (const candidate of candidates) {
    if (!candidate.canonical) continue
    const layout = normalizeQaLayout(candidate.layout)
    if (!layout) continue
    const key = `${layout}:${candidate.canonical.rows.length}:${candidateCropKey(candidate)}`
    const group = groups.get(key) ?? []
    group.push(candidate)
    groups.set(key, group)
  }
  return [...groups.values()].sort((a, b) => {
    const leadDelta =
      Math.max(...b.map(candidateScorableLeadCount)) -
      Math.max(...a.map(candidateScorableLeadCount))
    const layoutCostDelta =
      minimumFiniteLayoutCost(a) - minimumFiniteLayoutCost(b)
    return leadDelta || layoutCostDelta || b.length - a.length
  })[0] ?? []
}

function minimumFiniteLayoutCost(candidates: CandidateResult[]) {
  const costs = candidates
    .map((candidate) => candidate.layoutCost)
    .filter((cost): cost is number => Number.isFinite(cost))
  return costs.length > 0 ? Math.min(...costs) : Number.POSITIVE_INFINITY
}

function candidateScorableLeadCount(candidate: CandidateResult) {
  return LEAD_ORDER.filter((lead) => candidateHasScorableLead(candidate, lead))
    .length
}

function candidateHasScorableLead(candidate: CandidateResult, lead: string) {
  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = leadQa?.expectedSamples ?? 0
  const hasNearFlatError = (candidate.qa?.warnings ?? []).some(
    (warning) =>
      warning.lead === lead &&
      warning.severity === "error" &&
      warning.message.includes("near-flat")
  )
  return (
    expectedSamples > 0 &&
    (leadQa?.finiteSamples ?? 0) >=
      minimumScorableLeadSamples(expectedSamples) &&
    !hasNearFlatError
  )
}

function candidateHasStructurallyCompleteLead(
  candidate: CandidateResult,
  lead: string
) {
  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = leadQa?.expectedSamples ?? 0
  const minimumSamples = Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_PUBLISHABLE_LEAD_COVERAGE)
    )
  )
  const hasBlockingLeadError = (candidate.qa?.warnings ?? []).some(
    (warning) => warning.lead === lead && warning.severity === "error"
  )
  return (
    expectedSamples > 0 &&
    (leadQa?.finiteSamples ?? 0) >= minimumSamples &&
    !hasBlockingLeadError
  )
}

function candidateHasSourceVerifiedBoundaryLead(
  candidate: CandidateResult,
  lead: string
) {
  if (
    !candidate.canonical ||
    candidate.sourceFidelity?.passed !== true ||
    !candidateHasValidatedBoundaryLayout(candidate)
  ) {
    return false
  }

  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = leadQa?.expectedSamples ?? 0
  const minimumSamples = Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE)
    )
  )
  const segment = canonicalLeadSegment(
    candidate.canonical,
    candidate.layout,
    lead
  )
  const hasBlockingLeadError = (candidate.qa?.warnings ?? []).some(
    (warning) => warning.lead === lead && warning.severity === "error"
  )
  const fidelityLead = candidate.sourceFidelity.leadMetrics[lead]
  if (
    !segment ||
    expectedSamples <= 0 ||
    (leadQa?.finiteSamples ?? 0) < minimumSamples ||
    (leadQa?.outsideSegmentSamples ?? 0) > 0 ||
    hasBlockingLeadError ||
    candidate.sourceFidelity.minimumCoverage <
      MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE ||
    (candidate.sourceFidelity.unsafeExcursionCount ?? 0) > 0 ||
    (fidelityLead?.unsafeExcursionCount ?? 0) > 0
  ) {
    return false
  }

  const finite = segment.values.map(Number.isFinite)
  const firstFinite = finite.indexOf(true)
  const lastFinite = finite.lastIndexOf(true)
  return (
    firstFinite >= 0 &&
    finite
      .slice(firstFinite, lastFinite + 1)
      .every((sampleIsFinite) => sampleIsFinite)
  )
}

function candidateHasValidatedBoundaryLayout(candidate: CandidateResult) {
  const fidelity = candidate.sourceFidelity
  if (!fidelity) return false

  if (fidelity.method === "row-local-compound-label-and-algebra-v1") {
    return (
      fidelity.leadOrderValidation?.passed === true &&
      fidelity.precordialLabelValidation?.passed === true
    )
  }
  if (
    fidelity.method === "row-local-twelve-lead-unverified-v2" ||
    fidelity.method === "row-local-labeled-six-by-two-algebra-validated-v1"
  ) {
    return (
      fidelity.leadOrderValidation?.passed === true &&
      (fidelity.method !==
        "row-local-labeled-six-by-two-algebra-validated-v1" ||
        fidelity.precordialLabelValidation?.passed === true)
    )
  }
  if (
    fidelity.method === "row-local-sequential-label-validated-v2" ||
    fidelity.method === "row-local-sequential-label-validated-v3"
  ) {
    return (
      fidelity.leadOrderValidation?.passed === true &&
      fidelity.leadLabelValidation?.passed === true
    )
  }
  if (fidelity.method === "row-local-calibration-anchored-six-by-two-v1") {
    return fidelity.layoutConfidence >= 0.8
  }
  if (
    fidelity.method ===
    "rhythm-anchored-label-validated-three-by-four-v1"
  ) {
    return Boolean(
      fidelity.leadLabelValidation?.passed === true &&
        fidelity.leadLabelValidation.order === "standard" &&
        (fidelity.rhythmAnchorCount ?? 0) >= 3 &&
        fidelity.rhythmTracePassed === true &&
        fidelity.layoutConfidence >= 0.35
    )
  }

  return Boolean(
    candidate.layout?.includes("with_r1") &&
      (fidelity.rhythmAnchorCount ?? 0) >= 3 &&
      fidelity.rhythmTracePassed === true &&
      fidelity.layoutConfidence >= 0.75
  )
}

function candidateHasPublishableLead(
  candidate: CandidateResult,
  lead: string
) {
  return (
    candidateHasStructurallyCompleteLead(candidate, lead) ||
    candidateHasSourceVerifiedBoundaryLead(candidate, lead)
  )
}

function candidateHasExplicitSemanticLayoutEvidence(
  candidate: CandidateResult
) {
  const layout = normalizeQaLayout(candidate.layout)
  if (!layout || expectedLayoutLeads(layout).length === 0) {
    return false
  }
  const expectedOrder = layout.startsWith("cabrera")
    ? "cabrera"
    : "standard"
  const proofLayout = normalizeQaLayout(
    candidate.parameters.semanticLeadIdentityLayout
  )
  if (
    candidate.parameters.semanticLeadIdentityConfirmed === true &&
    candidate.parameters.semanticLeadIdentityOrder === expectedOrder &&
    Boolean(candidate.parameters.semanticLeadIdentityMethod) &&
    (!proofLayout || proofLayout === layout)
  ) {
    return true
  }
  // This function represents explicit printed-label identity only. Bounded
  // layout-inferred identity is evaluated separately so provenance and the UI
  // cannot mistake a provisional assignment for OCR confirmation.
  const fidelity = candidate.sourceFidelity
  if (!fidelity) return false
  if (layout === "standard_6x1_limb" || layout === "cabrera_6x1_limb") {
    return Boolean(
      fidelity.leadOrderValidation?.passed === true &&
        fidelity.leadOrderValidation.selectedOrder === expectedOrder
    )
  }
  return false
}

// Export-only evidence propagation. This must not become a selection heuristic:
// matching waveform shape or an agreeing peer cannot verify a printed lead name.
function exportedLeadIdentity(
  candidate: CandidateResult,
  candidates: CandidateResult[],
  lead: string
): { state: "verified" | "inferred"; method: string } {
  const inferred = {
    state: "inferred" as const,
    method: "candidate-and-layout-evidence-requires-source-review",
  }
  if (candidateKind(candidate.parameters) !== "lead-fusion") {
    return {
      state: candidateHasExplicitSemanticLayoutEvidence(candidate) ? "verified" : "inferred",
      method: candidate.parameters.semanticLeadIdentityMethod ?? inferred.method,
    }
  }

  const sourceId = candidate.leadSources?.[lead]
  const sources = candidates.filter(source => source.id === sourceId)
  const source = sources[0]
  const layout = normalizeQaLayout(candidate.layout)
  // Repeated rhythm panels and nested/averaged derivations need their own proof
  // rules. This contract covers direct, unchanged panel copies only.
  if (!layout || candidate.layout?.includes("with_r1") || !candidate.canonical ||
      sources.length !== 1 || source.id === candidate.id || source.status !== "completed" ||
      isDerivedCandidate(source) || !source.canonical ||
      normalizeQaLayout(source.layout) !== layout ||
      source.layout?.includes("with_r1") ||
      candidateCropKey(source) !== candidateCropKey(candidate) ||
      !candidateHasExplicitSemanticLayoutEvidence(source)) return inferred

  const output = canonicalLeadSegment(candidate.canonical, candidate.layout, lead)
  const input = canonicalLeadSegment(source.canonical, source.layout, lead)
  const lineage = candidate.intervalLineage?.[lead]
  if (!output || !input || !lineage || output.start !== input.start ||
      output.values.length !== input.values.length ||
      candidate.canonical.rows.length !== source.canonical.rows.length) return inferred
  try {
    validateIntervalLineage(lineage, output.values.length)
  } catch {
    return inferred
  }
  let observed = 0
  for (const span of lineage) {
    if (span.operation === "missing") {
      if (output.values.slice(span.startSample, span.endSample).some(Number.isFinite)) return inferred
      continue
    }
    if (span.operation !== "selected_samples" || span.contributors.length !== 1) return inferred
    const contributor = span.contributors[0]
    const alignment = contributor.alignment
    if (contributor.candidateId !== source.id ||
        contributor.sourceCanonicalStartSample !== input.start ||
        contributor.sourceSampleCount !== input.values.length ||
        alignment.timeScale !== 1 || alignment.shiftSamples !== 0 ||
        alignment.subtractOffsetUv !== 0) return inferred
    for (let index = span.startSample; index < span.endSample; index += 1) {
      if (!Number.isFinite(output.values[index]) || output.values[index] !== input.values[index]) return inferred
      observed += 1
    }
  }
  if (!observed) return inferred
  return {
    state: "verified",
    method: `direct-copy-interval-lineage-v1:${source.parameters.semanticLeadIdentityMethod ?? "source-lead-order-validation"}`,
  }
}

function candidateHasProvisionalLayoutLeadIdentity(
  candidate: CandidateResult
) {
  const layout = normalizeQaLayout(candidate.layout)
  const constrainedLayout = normalizeQaLayout(
    candidate.parameters.layoutConstraint
  )
  const fidelity = candidate.sourceFidelity
  return Boolean(
    layout &&
      !candidateHasExplicitSemanticLayoutEvidence(candidate) &&
      expectedLayoutLeads(layout).length === LEAD_ORDER.length &&
      constrainedLayout === layout &&
      candidate.parameters.vectorizer === "native-grid-path" &&
      candidate.parameters.geometryConfirmedLayout === true &&
      (candidate.parameters.geometryLayoutConfidence ?? 0) >=
        MIN_REVIEW_LAYOUT_CONFIDENCE &&
      fidelity &&
      fidelity.layoutConfidence >= MIN_REVIEW_LAYOUT_CONFIDENCE
  )
}

function candidateHasSemanticLeadIdentity(
  candidate: CandidateResult,
  peers: CandidateResult[],
  lead: string
) {
  if (!expectedLayoutLeads(candidate.layout).includes(lead)) return false
  if (candidateHasExplicitSemanticLayoutEvidence(candidate)) return true
  if (candidateHasProvisionalLayoutLeadIdentity(candidate)) return true
  if (candidateInheritsProvisionalGeometryLeadIdentity(candidate, peers)) {
    return true
  }
  if (!candidate.canonical) return false
  return peers.some((anchor) => {
    if (
      anchor.id === candidate.id ||
      !anchor.canonical ||
      !candidateHasExplicitSemanticLayoutEvidence(anchor) ||
      candidateCropKey(anchor) !== candidateCropKey(candidate) ||
      normalizeQaLayout(anchor.layout) !== normalizeQaLayout(candidate.layout)
    ) {
      return false
    }
    return (
      candidateLeadAlignmentRmse(candidate, anchor, lead) <=
      DISAGREEMENT_THRESHOLD_UV
    )
  })
}

function candidateInheritsProvisionalGeometryLeadIdentity(
  candidate: CandidateResult,
  peers: CandidateResult[]
) {
  if (
    !candidate.canonical ||
    (candidate.parameters.inputVariant !== "geometry-corrected" &&
      candidate.parameters.inputVariant !== "artifact-preprocessed" &&
      candidate.parameters.inputVariant !== "preprocessed")
  ) {
    return false
  }
  return peers.some(
    (anchor) =>
      anchor.id !== candidate.id &&
      anchor.parameters.inputVariant === "geometry-corrected" &&
      candidateHasProvisionalLayoutLeadIdentity(anchor) &&
      candidateCropKey(anchor) === candidateCropKey(candidate) &&
      normalizeQaLayout(anchor.layout) === normalizeQaLayout(candidate.layout)
  )
}

function candidateHasSourceGridTiming(
  candidate: Pick<CandidateResult, "layout" | "parameters" | "sourceFidelity">
) {
  const fidelity = candidate.sourceFidelity
  if (candidate.layout !== "standard_3x4_with_r1" ||
      candidate.parameters.inputVariant !== "original" || candidate.parameters.cropBox ||
      !candidateCapabilities(candidate.parameters).nativeGrid ||
      fidelity?.passed !== true || !["source-label-separator-local-grid-supported-ink-v1", "source-label-separator-local-grid-supported-ink-v2", "source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(fidelity.method) ||
      !fidelity.sourcePanelTiming || !fidelity.sourceInkEvidence) return false
  try {
    validateSourceGridEvidence({ ...fidelity })
    return true
  } catch {
    return false
  }
}

function candidateHasTrustedSourceGridTiming(candidate: CandidateResult, peers: CandidateResult[]) {
  const observation = beginSelectionPredicate(peers, candidate.id, "all", "source-grid-trust")
  const gate = (name: string, passed: boolean) => observation?.check(name, passed) ?? passed
  const passed = gate("source-grid-timing", candidateHasSourceGridTiming(candidate)) &&
    LEAD_ORDER.every(lead => gate("trusted-lead:" + lead, candidateHasTrustedLead(candidate, peers, lead))) &&
    gate("full-rhythm-corroboration", candidateHasCorroboratedFullWidthRhythmLead(candidate, peers, "II"))
  return observation?.finish(passed) ?? passed
}

function diagnosticAssetLabel(candidate: CandidateResult) {
  return candidateKind(candidate.parameters) === "lead-fusion"
    ? "Reference candidate diagnostic (before fusion)" : "Diagnostic overlay"
}

function candidateHasPixelAnnotationExclusion(candidate: CandidateResult) {
  return candidateHasSourceGridTiming(candidate) &&
    candidate.sourceFidelity?.sourceInkEvidence?.annotationExclusion?.pixelExclusionApplied === true
}

function publishWithAnnotationEvidence(candidate: CandidateResult, preprocessing: PreprocessingReport, canonical: CanonicalCsv) {
  // This path has already excluded the exact mask pixels before vectorization,
  // with identical gaps used for source validation and the diagnostic overlay.
  return candidateHasPixelAnnotationExclusion(candidate) ? canonical : suppressAnnotatedSamples(
    canonical, preprocessing, candidate.layout, candidate.panelTimingCorrections, candidate.parameters)
}

function candidateHasTrustedLead(
  candidate: CandidateResult,
  peers: CandidateResult[],
  lead: string
) {
  const observation = beginSelectionPredicate(peers, candidate.id, lead, "lead-trust")
  const gate = (name: string, passed: boolean, measurements?: Record<string, number | null>) =>
    observation?.check(name, passed, measurements) ?? passed
  const finish = (passed: boolean) => observation?.finish(passed) ?? passed
  const capabilities = candidateCapabilities(candidate.parameters)
  if (!gate("canonical-present", Boolean(candidate.canonical)) ||
      !gate("quantitative-timing", candidateHasQuantitativeTimingEvidence(candidate)) ||
      !gate("native-fidelity", !capabilities.nativeGrid || candidate.sourceFidelity?.passed === true) ||
      !gate("publishable-lead", candidateHasPublishableLead(candidate, lead), {
        expectedSamples: candidate.qa?.leads[lead]?.expectedSamples ?? null,
        finiteSamples: candidate.qa?.leads[lead]?.finiteSamples ?? null,
        outsideSegmentSamples: candidate.qa?.leads[lead]?.outsideSegmentSamples ?? null,
      }) ||
      !gate("semantic-identity", candidateHasSemanticLeadIdentity(candidate, peers, lead))) return finish(false)
  const reference = canonicalLeadSegment(candidate.canonical!, candidate.layout, lead)
  if (!gate("canonical-panel", Boolean(reference))) return finish(false)
  const permissive = typeof candidate.parameters.labelThresh === "number" && candidate.parameters.labelThresh < 0.1
  return finish(peers.some(peer => {
    const peerObservation = observation?.peer(peer.id)
    const peerGate = (name: string, passed: boolean) => peerObservation?.check(name, passed) ?? passed
    const peerFinish = (passed: boolean) => peerObservation?.finish(passed) ?? passed
    const peerCapabilities = candidateCapabilities(peer.parameters)
    const peerPermissive = typeof peer.parameters.labelThresh === "number" && peer.parameters.labelThresh < 0.1
    if (!peerGate("different-candidate", peer.id !== candidate.id) ||
        !peerGate("direct-candidate", !isDerivedCandidate(peer)) ||
        !peerGate("quantitative-timing", candidateHasQuantitativeTimingEvidence(peer)) ||
        !peerGate("independent-path", candidatePathsAreIndependent(candidate, peer)) ||
        !peerGate("native-fidelity", !peerCapabilities.nativeGrid || peer.sourceFidelity?.passed === true) ||
        !peerGate("canonical-present", Boolean(peer.canonical)) ||
        !peerGate("same-crop", candidateCropKey(peer) === candidateCropKey(candidate)) ||
        !peerGate("compatible-layout", normalizeQaLayout(peer.layout) === normalizeQaLayout(candidate.layout)) ||
        !peerGate("not-both-permissive", !(permissive && peerPermissive)) ||
        !peerGate("structurally-complete-lead", candidateHasStructurallyCompleteLead(peer, lead)) ||
        !peerGate("semantic-identity", candidateHasSemanticLeadIdentity(peer, peers, lead))) return peerFinish(false)
    const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead)
    const passed = rmseUv <= DISAGREEMENT_THRESHOLD_UV
    peerObservation?.check("panel-alignment", passed, {
      rmseUv: Number.isFinite(rmseUv) ? rmseUv : null, maximumRmseUv: DISAGREEMENT_THRESHOLD_UV,
    })
    return peerFinish(passed)
  }))
}

function candidateHasQuantitativeTimingEvidence(candidate: CandidateResult) {
  // Routes without source-span inference still pass their existing independent
  // calibration checks. A present inference must explicitly confirm its units.
  return sourceTimingEvidenceState(candidate.sourceFidelity?.sourceTimingInference) !== "unresolved"
}

function candidatePathsAreIndependent(
  candidate: CandidateResult,
  peer: CandidateResult
) {
  const candidateCapabilitiesSummary = candidateCapabilities(
    candidate.parameters
  )
  const peerCapabilitiesSummary = candidateCapabilities(peer.parameters)
  // Transforming an image or changing the vectorizer does not make two paths
  // epistemically independent when both still rely on the same neural signal
  // model. Quantitative publication requires agreement between a deterministic
  // native-grid trace and a neural extraction; neural-only agreement remains
  // useful for diagnostics and uncertainty, but cannot establish trust.
  return (
    candidateCapabilitiesSummary.nativeGrid !==
    peerCapabilitiesSummary.nativeGrid
  )
}

function candidateHasAllTrustedLeads(
  candidate: CandidateResult,
  peers: CandidateResult[]
) {
  return LEAD_ORDER.every((lead) =>
    candidateHasTrustedLead(candidate, peers, lead)
  )
}

function hasIndependentCompleteAgreement(candidates: CandidateResult[]) {
  const completed = candidates.filter(
    (candidate) =>
      candidate.status === "completed" &&
      candidateEligibleForSelection(candidate) &&
      !isDerivedCandidate(candidate)
  )
  return completed.some((candidate) =>
    candidateHasAllTrustedLeads(candidate, completed)
  )
}

function notRequiredStabilityEvidence(): DigitizerStabilityEvidence {
  return {
    required: false,
    reasons: [],
    outcome: "not-required",
    repeatCandidateIds: [],
    cpuCandidateIds: [],
    repeatAgreementLeadCount: LEAD_ORDER.length,
    confirmedLeadCount: LEAD_ORDER.length,
  }
}

function buildPipelineEvidence({
  preprocessing,
  geometry,
  planning,
  primaryPlan,
  candidates,
  selectionCandidates,
  nativeGridCandidates,
  nativeGridStructurallyComplete,
  coreAgreementReached,
  recoveryExpanded,
  selected,
  reasonCode,
  stability,
  selectionDiagnostics,
}: {
  preprocessing: PreprocessingReport
  geometry: LayoutGeometryReport
  planning: CandidatePlanningContext
  primaryPlan: DigitizerCandidateConfig[]
  candidates: CandidateResult[]
  selectionCandidates: CandidateResult[]
  nativeGridCandidates: CandidateResult[]
  nativeGridStructurallyComplete: boolean
  coreAgreementReached: boolean
  recoveryExpanded: boolean
  selected?: CandidateResult
  reasonCode?: PublicationReasonCode
  stability: DigitizerStabilityEvidence
  selectionDiagnostics?: SelectionDiagnostics
}): DigitizerPipelineEvidence {
  const executedIds = new Set(candidates.map((candidate) => candidate.id))
  const escalationReasons = [
    "complete publication requires independent morphology corroboration",
  ]
  if (nativeGridCandidates.length === 0) {
    escalationReasons.push("no deterministic native candidate was available")
  } else if (!nativeGridStructurallyComplete) {
    escalationReasons.push(
      "deterministic native candidates were not structurally publishable"
    )
  }
  if (planning.artifactPreprocessingEligible) {
    escalationReasons.push("artifact-specific deterministic preprocessing was eligible")
  }
  if (planning.geometryCorrectionApplied) {
    escalationReasons.push("page geometry correction was applied")
  }

  const rankedAlternatives = selected
    ? selectionCandidates
        .filter(
          (candidate) =>
            candidate.id !== selected.id && Number.isFinite(candidate.score)
        )
        .sort(
          (a, b) =>
            candidatePublicationRank(a) - candidatePublicationRank(b) ||
            a.id.localeCompare(b.id)
        )
    : []
  const strongestAlternative = rankedAlternatives[0]
  const neuralCandidates = candidates.filter(
    (candidate) =>
      candidate.parameters.vectorizer !== "native-grid-path" &&
      candidate.featureCacheHit !== undefined
  )
  const selectedCalibration = selected
    ? selectorCalibrationEvidence(
        selected.layout,
        {
          ...selected.parameters,
          id: selected.id,
          kind: selected.parameters.kind,
          capabilities: selected.parameters.capabilities,
          inputVariant: selected.parameters.inputVariant ?? "original",
          vectorizer:
            selected.parameters.vectorizer ?? "probability-centroid",
        },
        preprocessing
      )
    : undefined

  return {
    version: 1,
    ...(selectionDiagnostics ? { selectionDiagnostics } : {}),
    selectorCalibrationProfileId: SELECTOR_CALIBRATION_PROFILE_ID,
    // Retain the source-bound physical decision even when publication stops
    // before any candidate or quantitative provenance can be produced.
    ...(geometry.calibration ? { physicalCalibration: geometry.calibration } : {}),
    ...(geometry.sourceLabelGrid ? { sourceLabelGeometry: {
      sourceSha256: preprocessing.sourceSha256,
      coordinateSpace: geometry.coordinateSpace ?? "working",
      grid: geometry.sourceLabelGrid,
    } } : {}),
    neuralEscalated: primaryPlan.some(
      (candidate) =>
        candidatePlanningPhase(candidate) === "core" &&
        executedIds.has(candidate.id)
    ),
    escalationReasons,
    coreAgreementReached,
    recoveryExpanded,
    candidatePlan: primaryPlan.map((candidate) => ({
      candidateId: candidate.id,
      phase: candidatePlanningPhase(candidate),
      reason: candidateScheduleReason(candidate, planning),
      executed: executedIds.has(candidate.id),
    })),
    ...(selected && reasonCode
      ? {
          selection: {
            selectedCandidateId: selected.id,
            ...(strongestAlternative
              ? { strongestAlternativeId: strongestAlternative.id }
              : {}),
            selectedSource: isDerivedCandidate(selected)
              ? ("fused" as const)
              : selected.parameters.vectorizer === "native-grid-path"
                ? ("native" as const)
                : ("neural" as const),
            reasonCode,
            calibration: {
              source: selectedCalibration?.source ?? "unavailable",
              ...(selectedCalibration?.artifactContext
                ? { artifactContext: selectedCalibration.artifactContext }
                : {}),
              confidence:
                selectedCalibration?.calibrationConfidence ?? "uncalibrated",
              trainingCaseCount:
                selectedCalibration?.trainingCaseCount ?? 0,
              trainingPipelineCommit:
                selectedCalibration?.trainingPipelineCommit ?? "unknown",
              calibrationContractVersion:
                selectedCalibration?.calibrationContractVersion ?? 0,
              requiredCalibrationContractVersion:
                selectedCalibration?.requiredCalibrationContractVersion ?? 0,
              priorsApplied: selectedCalibration?.priorsApplied ?? false,
              heldoutUsed: selectedCalibration?.heldoutUsed ?? false,
              exactCandidateCalibrated:
                selectedCalibration?.exactCandidateCalibrated ?? false,
              outOfDomainReasons:
                selectedCalibration?.outOfDomainReasons ?? [
                  "selector-calibration-unavailable",
                ],
            },
            semanticLeadIdentity: {
              passed: expectedLayoutLeads(selected.layout).every((lead) =>
                candidateHasSemanticLeadIdentity(
                  selected,
                  selectionCandidates,
                  lead
                )
              ),
              explicitlyAnchored:
                expectedLayoutLeads(selected.layout).length > 0 &&
                expectedLayoutLeads(selected.layout).every(lead =>
                  exportedLeadIdentity(selected, selectionCandidates, lead).state === "verified"
                ),
              inferredFromLayout:
                candidateHasProvisionalLayoutLeadIdentity(selected),
              requiresManualVerification:
                candidateHasProvisionalLayoutLeadIdentity(selected),
              expectedLeads: expectedLayoutLeads(selected.layout),
              sourceCandidateIds: selected.leadCorroborators
                ? [
                    ...new Set(
                      Object.values(selected.leadCorroborators).flat()
                    ),
                  ].sort()
                : selected.leadSources
                ? [
                    ...new Set(
                      Object.values(selected.leadSources).flatMap((source) =>
                        source.split("+")
                      )
                    ),
                  ].sort()
                : [selected.id],
            },
            quantitativeOutputEligible: [
              "source_verified",
              "adaptive_preprocessed",
              "lead_fusion",
              "peer_trusted",
              "reviewable_constrained",
              "unstable_neural_confirmation",
            ].includes(reasonCode),
            ...(strongestAlternative && Number.isFinite(selected.score)
              ? {
                  scoreGap: Math.abs(
                    candidatePublicationRank(strongestAlternative) -
                      candidatePublicationRank(selected)
                  ),
                }
              : {}),
          },
        }
      : {}),
    stability,
    layoutDetection: {
      outcome: geometry.layoutHint
        ? "detected"
        : geometry.detectionFailure
          ? "failed"
          : "not-detected",
      ...(geometry.detectedInputVariant
        ? { inputVariant: geometry.detectedInputVariant }
        : {}),
      ...(geometry.coordinateSpace
        ? { coordinateSpace: geometry.coordinateSpace }
        : {}),
      ...(geometry.layoutHint ? { layoutHint: geometry.layoutHint } : {}),
      ...(Number.isFinite(geometry.confidence)
        ? { confidence: geometry.confidence }
        : {}),
      ...(geometry.detectionFailure
        ? { failure: geometry.detectionFailure }
        : {}),
      ...(() => {
        const recognition =
          geometry.leadLabelValidation?.semanticRecognition ??
          geometry.limbLabelValidation?.semanticRecognition ??
          geometry.precordialLabelValidation?.semanticRecognition
        return recognition
          ? {
              semanticRecognition: {
                passed: recognition.passed,
                method: recognition.method,
                confidence: recognition.confidence,
                recognizedLabels: recognition.recognizedLabels ?? [],
                failureReasons: recognition.failureReasons,
                ...(recognition.engine
                  ? { engine: recognition.engine }
                  : {}),
              },
            }
          : {}
      })(),
    },
    neuralFeatureCache: {
      hits: neuralCandidates.filter((candidate) => candidate.featureCacheHit)
        .length,
      misses: neuralCandidates.filter(
        (candidate) => candidate.featureCacheHit === false
      ).length,
    },
  }
}

async function confirmBorderlineMpsSelection({
  run,
  prepared,
  geometry,
  selected,
  selectionCandidates,
  decisionOutcome,
  decisionReasonCode,
  exhaustiveMode,
  signal,
}: {
  run: RunRecord
  prepared: PreparedRunInput
  geometry?: LayoutGeometryReport
  selected: CandidateResult
  selectionCandidates: CandidateResult[]
  decisionOutcome: "needs_review" | "partial"
  decisionReasonCode: PublicationReasonCode
  exhaustiveMode: boolean
  signal?: AbortSignal
}): Promise<{
  confirmed: boolean
  candidates: CandidateResult[]
  evidence: DigitizerStabilityEvidence
}> {
  if (
    exhaustiveMode ||
    !selected.canonical ||
    !stabilityRequiredForPublicationOutcome(decisionOutcome)
  ) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence(),
    }
  }

  const assignments = mpsConfirmationAssignments(
    selected,
    selectionCandidates
  )
  if (assignments.size === 0) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence(),
    }
  }

  const rankedAlternatives = selectionCandidates
    .filter(
      (candidate) =>
        candidate.id !== selected.id &&
        candidate.status === "completed" &&
        Number.isFinite(candidate.score)
    )
    .sort(
      (a, b) =>
        candidatePublicationRank(a) - candidatePublicationRank(b) ||
        a.id.localeCompare(b.id)
    )
  const scoreGap =
    rankedAlternatives.length > 0 && Number.isFinite(selected.score)
      ? Math.abs(
          candidatePublicationRank(rankedAlternatives[0]) -
            candidatePublicationRank(selected)
        )
      : Infinity
  const assignedAgreementRmse = [...assignments.entries()].flatMap(
    ([candidate, leads]) =>
      leads.map((lead) => candidateLeadAlignmentRmse(selected, candidate, lead))
  )
  const typicalAgreementRmse = median(
    assignedAgreementRmse.filter(Number.isFinite)
  )
  const reasons: string[] = []
  if (decisionReasonCode === "source_verified") {
    reasons.push("source-verified publication depends on neural corroboration")
  }
  if (scoreGap <= DIGITIZER_POLICY.borderlineSelectionScoreGap) {
    reasons.push(`top candidate score gap was ${Math.round(scoreGap)}`)
  }
  if (
    Number.isFinite(typicalAgreementRmse) &&
    typicalAgreementRmse >=
      DISAGREEMENT_THRESHOLD_UV - DIGITIZER_POLICY.borderlineAgreementMarginUv
  ) {
    reasons.push(
      `typical corroboration error was ${typicalAgreementRmse.toFixed(1)} µV`
    )
  }
  if (reasons.length === 0) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence(),
    }
  }

  const repeatedCandidates: CandidateResult[] = []
  const repeatConfirmedLeads = new Set<string>()
  const deterministicLeadCount = LEAD_ORDER.length - new Set(
    [...assignments.values()].flat()
  ).size
  for (const [source, leads] of assignments) {
    const repeat = await runCandidate(
      run,
      prepared,
      stabilityCandidateConfig(source, "mps-repeat", "mps"),
      signal,
      geometry
    )
    repeatedCandidates.push(repeat)
    if (!repeat.canonical) continue
    for (const lead of leads) {
      if (
        candidateLeadAlignmentRmse(selected, repeat, lead) <=
        DISAGREEMENT_THRESHOLD_UV
      ) {
        repeatConfirmedLeads.add(lead)
      }
    }
  }
  const repeatAgreementLeadCount =
    deterministicLeadCount + repeatConfirmedLeads.size
  if (
    repeatAgreementLeadCount >=
    DIGITIZER_POLICY.minimumMpsRepeatAgreementLeads
  ) {
    return {
      confirmed: true,
      candidates: repeatedCandidates,
      evidence: {
        required: true,
        reasons,
        outcome: "confirmed-repeat",
        repeatCandidateIds: repeatedCandidates.map((candidate) => candidate.id),
        cpuCandidateIds: [],
        repeatAgreementLeadCount,
        confirmedLeadCount: repeatAgreementLeadCount,
      },
    }
  }

  const cpuCandidates: CandidateResult[] = []
  const cpuConfirmedLeads = new Set(repeatConfirmedLeads)
  for (const [source, leads] of assignments) {
    const unresolvedLeads = leads.filter(
      (lead) => !repeatConfirmedLeads.has(lead)
    )
    if (unresolvedLeads.length === 0) continue
    const cpu = await runCandidate(
      run,
      prepared,
      stabilityCandidateConfig(source, "cpu-confirmation", "cpu"),
      signal,
      geometry
    )
    cpuCandidates.push(cpu)
    if (!cpu.canonical) continue
    for (const lead of unresolvedLeads) {
      if (
        candidateLeadAlignmentRmse(selected, cpu, lead) <=
        DISAGREEMENT_THRESHOLD_UV
      ) {
        cpuConfirmedLeads.add(lead)
      }
    }
  }
  const confirmedLeadCount = deterministicLeadCount + cpuConfirmedLeads.size
  const confirmed =
    confirmedLeadCount >= DIGITIZER_POLICY.minimumMpsRepeatAgreementLeads
  return {
    confirmed,
    candidates: [...repeatedCandidates, ...cpuCandidates],
    evidence: {
      required: true,
      reasons,
      outcome: confirmed ? "confirmed-cpu" : "unstable",
      repeatCandidateIds: repeatedCandidates.map((candidate) => candidate.id),
      cpuCandidateIds: cpuCandidates.map((candidate) => candidate.id),
      repeatAgreementLeadCount,
      confirmedLeadCount,
    },
  }
}

function stabilityRequiredForPublicationOutcome(
  outcome: "needs_review" | "partial"
) {
  return outcome === "needs_review"
}

function mpsConfirmationAssignments(
  selected: CandidateResult,
  candidates: CandidateResult[]
) {
  const eligibleMpsCandidates = candidates
    .filter(
      (candidate) =>
        candidate.status === "completed" &&
        candidate.parameters.device === "mps" &&
        candidate.parameters.vectorizer !== "native-grid-path" &&
        !isDerivedCandidate(candidate) &&
        isConservativeCandidate(candidate) &&
        candidate.canonical &&
        candidateEligibleForSelection(candidate) &&
        candidateCropKey(candidate) === candidateCropKey(selected) &&
        normalizeQaLayout(candidate.layout) === normalizeQaLayout(selected.layout)
    )
    .sort(
      (a, b) =>
        candidatePublicationRank(a) - candidatePublicationRank(b) ||
        a.id.localeCompare(b.id)
    )
  const assignments = new Map<CandidateResult, string[]>()
  for (const lead of LEAD_ORDER) {
    const declaredSourceId = selected.leadSources?.[lead]
    const declaredSource = declaredSourceId
      ? eligibleMpsCandidates.find((candidate) => candidate.id === declaredSourceId)
      : undefined
    const source =
      declaredSource ??
      (eligibleMpsCandidates.includes(selected) &&
      candidateHasStructurallyCompleteLead(selected, lead)
        ? selected
        : eligibleMpsCandidates.find(
            (candidate) =>
              candidateHasStructurallyCompleteLead(candidate, lead) &&
              candidateLeadAlignmentRmse(selected, candidate, lead) <=
                DISAGREEMENT_THRESHOLD_UV
          ))
    if (!source) continue
    const leads = assignments.get(source) ?? []
    leads.push(lead)
    assignments.set(source, leads)
  }
  return assignments
}

function stabilityCandidateConfig(
  source: CandidateResult,
  suffix: string,
  device: DigitizerComputeDevice
): DigitizerCandidateConfig {
  const parameters = source.parameters
  return {
    kind: candidateKind(parameters),
    id: `stability-${safeOutputStem(source.id)}-${suffix}`,
    label: `${source.label} (${suffix.replaceAll("-", " ")})`,
    resampleSize: parameters.resampleSize,
    ...(parameters.gainMmPerMv !== undefined ? { gainMmPerMv: parameters.gainMmPerMv } : {}),
    ...(parameters.upscaleToMaxDimension
      ? { upscaleToMaxDimension: parameters.upscaleToMaxDimension }
      : {}),
    ...(parameters.darkInkEnhancement
      ? { darkInkEnhancement: true }
      : {}),
    ...(parameters.darkInkSupportRadius
      ? { darkInkSupportRadius: parameters.darkInkSupportRadius }
      : {}),
    ...(typeof parameters.labelThresh === "number"
      ? { labelThresh: parameters.labelThresh }
      : {}),
    ...(parameters.layoutConstraint
      ? { layoutConstraint: parameters.layoutConstraint }
      : {}),
    ...(parameters.geometryConfirmedLayout
      ? { geometryConfirmedLayout: true }
      : {}),
    ...(typeof parameters.geometryLayoutConfidence === "number"
      ? { geometryLayoutConfidence: parameters.geometryLayoutConfidence }
      : {}),
    ...(parameters.semanticLeadIdentityConfirmed
      ? { semanticLeadIdentityConfirmed: true }
      : {}),
    ...(parameters.semanticLeadIdentityMethod
      ? { semanticLeadIdentityMethod: parameters.semanticLeadIdentityMethod }
      : {}),
    ...(parameters.semanticLeadIdentityOrder
      ? { semanticLeadIdentityOrder: parameters.semanticLeadIdentityOrder }
      : {}),
    ...(parameters.semanticLeadIdentityLayout
      ? { semanticLeadIdentityLayout: parameters.semanticLeadIdentityLayout }
      : {}),
    ...(typeof parameters.adaptivePreprocessingEligible === "boolean"
      ? {
          adaptivePreprocessingEligible:
            parameters.adaptivePreprocessingEligible,
        }
      : {}),
    ...(typeof parameters.artifactPreprocessingEligible === "boolean"
      ? {
          artifactPreprocessingEligible:
            parameters.artifactPreprocessingEligible,
        }
      : {}),
    ...(typeof parameters.maximumLayoutCost === "number"
      ? { maximumLayoutCost: parameters.maximumLayoutCost }
      : {}),
    ...(parameters.cropBox ? { cropBox: parameters.cropBox } : {}),
    selectionEligible: false,
    inputVariant: parameters.inputVariant ?? "original",
    vectorizer: parameters.vectorizer ?? "probability-centroid",
    device,
    planningPhase: "recovery",
    scheduleReason: "borderline neural stability confirmation",
  }
}

function selectLeadSourceCandidate(
  candidates: CandidateResult[],
  preprocessing: PreprocessingReport,
  layout: string,
  lead: string
) {
  let pool = candidates.filter(
    (candidate) =>
      candidate.canonical &&
      normalizeQaLayout(candidate.layout) === normalizeQaLayout(layout) &&
      candidateHasScorableLead(candidate, lead)
  )
  if (pool.length === 0) return undefined

  if (preprocessing.annotationMask.maskedPixels > 0) {
    const annotationSafe = pool.filter(
      (candidate) => isAnnotationSafeInputVariant(
        candidate.parameters.inputVariant
      )
    )
    if (annotationSafe.length > 0) pool = annotationSafe
  }

  const conservative = pool.filter(
    (candidate) =>
      candidate.parameters.labelThresh === undefined ||
      candidate.parameters.labelThresh >= 0.1
  )
  if (conservative.length > 0) pool = conservative

  // A source-verified native trace may be trusted with explicit edge gaps,
  // but those gaps are a publication exception rather than a reason to
  // replace a complete, independently corroborated model trace. Keep the
  // native path as the identity/source anchor and select morphology from the
  // complete pool when one exists.
  const structurallyComplete = pool.filter((candidate) =>
    candidateHasStructurallyCompleteLead(candidate, lead)
  )
  if (structurallyComplete.length > 0) pool = structurallyComplete

  // A label-anchored 12x1 native path remains valuable independent source
  // evidence when it crosses a near-vertical ink stroke. It is not necessarily
  // the best morphology source, however: one state per raster column cannot
  // represent the sub-column ordering of a jump spanning more than a quarter
  // row. Once an independently trusted non-aliased candidate exists, retain
  // the native trace as the corroborator instead of copying its lossy samples
  // into the fused output.
  const topologyResolved = pool.filter(
    (candidate) => !candidateHasNativeRasterColumnSamplingRisk(candidate, lead)
  )
  if (topologyResolved.length > 0) pool = topologyResolved

  const sourceMaxDimension = Math.max(
    preprocessing.source.width,
    preprocessing.source.height
  )
  if (sourceMaxDimension < MIN_NATIVE_MODEL_INPUT_DIMENSION) {
    const modelScaleSafe = pool.filter(
      (candidate) =>
        (candidate.parameters.upscaleToMaxDimension ?? 0) >=
        MIN_NATIVE_MODEL_INPUT_DIMENSION
    )
    if (modelScaleSafe.length > 0) pool = modelScaleSafe
  }

  const nativeCentroidAvailable = pool.some(
    (candidate) =>
      !candidate.parameters.upscaleToMaxDimension &&
      candidate.parameters.vectorizer !== "dynamic-path"
  )
  const maximumResampleSize = Math.max(
    ...pool.map((candidate) => candidate.parameters.resampleSize)
  )

  const consensusScores = new Map(
    pool.map((candidate) => [
      candidate.id,
      leadConsensusSelectionScore(
        candidate,
        pool,
        lead,
        nativeCentroidAvailable,
        maximumResampleSize
      ),
    ])
  )
  return [...pool].sort((a, b) => {
    const scoreA = consensusScores.get(a.id) ?? Number.POSITIVE_INFINITY
    const scoreB = consensusScores.get(b.id) ?? Number.POSITIVE_INFINITY
    return scoreA - scoreB || a.score - b.score || a.id.localeCompare(b.id)
  })[0]
}

function candidateHasNativeRasterColumnSamplingRisk(
  candidate: CandidateResult,
  lead: string
) {
  const fidelity = candidate.sourceFidelity
  const leadFidelity = fidelity?.leadMetrics[lead]
  return Boolean(
    candidateCapabilities(candidate.parameters).nativeGrid &&
      candidate.parameters.vectorizer === "native-grid-path" &&
      fidelity?.inkConnectedTransitionRecovery?.method ===
        "near-continuous-vertical-source-ink-v1" &&
      (leadFidelity?.largeJumpCount ?? 0) > 0
  )
}

function leadConsensusSelectionScore(
  candidate: CandidateResult,
  peers: CandidateResult[],
  lead: string,
  nativeCentroidAvailable: boolean,
  maximumResampleSize: number
) {
  if (!candidate.canonical) return Number.POSITIVE_INFINITY
  const reference = canonicalLeadSegment(
    candidate.canonical,
    candidate.layout,
    lead
  )
  if (!reference) return Number.POSITIVE_INFINITY

  const disagreements = peers.flatMap((peer) => {
    if (peer.id === candidate.id || !peer.canonical) return []
    const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead)
    return Number.isFinite(rmseUv) ? [rmseUv] : []
  })
  const consensusPenalty = disagreements.length > 0 ? median(disagreements) : 0
  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = Math.max(leadQa?.expectedSamples ?? 0, 1)
  const missingPenalty =
    ((leadQa?.missingSamples ?? expectedSamples) / expectedSamples) * 40
  const gapPenalty =
    ((leadQa?.maxGapSamples ?? expectedSamples) / expectedSamples) * 10
  const upscalePenalty =
    nativeCentroidAvailable && candidate.parameters.upscaleToMaxDimension
      ? 12
      : 0
  const pathPenalty =
    nativeCentroidAvailable &&
    candidate.parameters.vectorizer === "dynamic-path"
      ? 6
      : 0
  const resolutionPenalty =
    nativeCentroidAvailable &&
    !candidate.parameters.upscaleToMaxDimension &&
    candidate.parameters.vectorizer !== "dynamic-path"
      ? Math.max(
          0,
          (maximumResampleSize - candidate.parameters.resampleSize) / 100
        )
      : 0
  const sourceInkFidelityBonus = candidate.parameters.darkInkEnhancement
    ? -30
    : 0

  return (
    consensusPenalty +
    missingPenalty +
    gapPenalty +
    upscalePenalty +
    pathPenalty +
    resolutionPenalty +
    sourceInkFidelityBonus
  )
}

function fuseLeadCandidates(
  reference: CanonicalCsv,
  layout: string,
  leadSources: Record<string, CandidateResult>,
  fullWidthRhythmLeads: ReadonlySet<string> = new Set()
): CanonicalCsv {
  const rows = reference.rows.map((row) =>
    row.map(() => Number.NaN)
  )
  const fused: CanonicalCsv = {
    leads: [...reference.leads],
    rows,
  }

  for (const lead of LEAD_ORDER) {
    const source = leadSources[lead]
    if (!source?.canonical) continue
    const leadIndex = fused.leads.indexOf(lead)
    if (leadIndex === -1) continue
    if (fullWidthRhythmLeads.has(lead)) {
      const sourceLeadIndex = source.canonical.leads.indexOf(lead)
      if (sourceLeadIndex === -1) continue
      const sampleCount = Math.min(rows.length, source.canonical.rows.length)
      for (let sample = 0; sample < sampleCount; sample += 1) {
        rows[sample][leadIndex] = source.canonical.rows[sample][sourceLeadIndex]
      }
      continue
    }
    const sourceSegment = canonicalLeadSegment(
      source.canonical,
      source.layout,
      lead
    )
    const targetSegment = canonicalLeadSegment(fused, layout, lead)
    if (!sourceSegment || !targetSegment) continue

    const sampleCount = Math.min(
      sourceSegment.values.length,
      targetSegment.values.length
    )
    for (let sample = 0; sample < sampleCount; sample += 1) {
      rows[targetSegment.start + sample][leadIndex] =
        sourceSegment.values[sample]
    }
  }

  return fused
}

function candidateHasCorroboratedFullWidthRhythmLead(
  candidate: CandidateResult,
  peers: CandidateResult[],
  lead: string
) {
  const observation = beginSelectionPredicate(peers, candidate.id, lead, "full-rhythm")
  const gate = (name: string, passed: boolean, measurements?: Record<string, number | null>) =>
    observation?.check(name, passed, measurements) ?? passed
  const finish = (passed: boolean) => observation?.finish(passed) ?? passed
  if (!gate("rhythm-layout", candidate.layout === "standard_3x4_with_r1") ||
      !gate("rhythm-lead-II", lead === "II") ||
      !gate("canonical-present", Boolean(candidate.canonical)) ||
      !gate("trusted-panel", candidateHasTrustedLead(candidate, peers, lead))) return finish(false)
  const canonical = candidate.canonical!
  const leadIndex = canonical.leads.indexOf(lead)
  if (!gate("nonempty-rhythm-column", leadIndex !== -1 && canonical.rows.length > 0)) return finish(false)
  const values = canonical.rows.map(row => row[leadIndex])
  const finiteSamples = values.filter(Number.isFinite).length
  const minimumSamples = Math.ceil(values.length * MIN_PUBLISHABLE_LEAD_COVERAGE)
  if (!gate("full-rhythm-coverage", finiteSamples >= minimumSamples,
    { finiteSamples, expectedSamples: values.length, minimumSamples })) return finish(false)

  return finish(peers.some(peer => {
    const peerObservation = observation?.peer(peer.id)
    const peerGate = (name: string, passed: boolean, measurements?: Record<string, number | null>) =>
      peerObservation?.check(name, passed, measurements) ?? passed
    const peerFinish = (passed: boolean) => peerObservation?.finish(passed) ?? passed
    if (!peerGate("different-candidate", peer.id !== candidate.id) ||
        !peerGate("direct-candidate", !isDerivedCandidate(peer)) ||
        !peerGate("independent-path", candidatePathsAreIndependent(candidate, peer)) ||
        !peerGate("quantitative-timing", candidateHasQuantitativeTimingEvidence(peer)) ||
        !peerGate("canonical-present", Boolean(peer.canonical)) ||
        !peerGate("same-rhythm-layout", peer.layout === candidate.layout) ||
        !peerGate("same-crop", candidateCropKey(peer) === candidateCropKey(candidate)) ||
        !peerGate("semantic-identity", candidateHasSemanticLeadIdentity(peer, peers, lead))) return peerFinish(false)
    const capabilities = candidateCapabilities(peer.parameters)
    if (!peerGate("native-fidelity", !capabilities.nativeGrid || peer.sourceFidelity?.passed === true)) return peerFinish(false)
    const peerCanonical = peer.canonical!
    const peerLeadIndex = peerCanonical.leads.indexOf(lead)
    if (!peerGate("matching-rhythm-column", peerLeadIndex !== -1 && peerCanonical.rows.length === values.length)) return peerFinish(false)
    const peerValues = peerCanonical.rows.map(row => row[peerLeadIndex])
    const peerFinite = peerValues.filter(Number.isFinite).length
    if (!peerGate("full-rhythm-coverage", peerFinite >= minimumSamples,
      { finiteSamples: peerFinite, expectedSamples: peerValues.length, minimumSamples })) return peerFinish(false)
    const rmseUv = alignSeries(values, peerValues).rmseUv
    return peerFinish(peerGate("full-rhythm-alignment", rmseUv <= DISAGREEMENT_THRESHOLD_UV,
      { rmseUv: Number.isFinite(rmseUv) ? rmseUv : null, maximumRmseUv: DISAGREEMENT_THRESHOLD_UV }))
  }))
}

function buildUncertaintyRows(
  selected: CandidateResult,
  candidates: CandidateResult[],
  preprocessing: PreprocessingReport,
  publishedCanonical = selected.canonical,
  options: { forPublication?: boolean } = {}
): UncertaintyRow[] {
  if (!publishedCanonical) return []

  const sourceSupportedRhythm = candidateHasSourceGridTiming(selected)
  // Fusion ranking also calls this function; publication must not change its
  // historical comparison window or turn an evidence repair into a selector.
  const includeFullRhythm = sourceSupportedRhythm || options.forPublication === true
  const comparableCandidates = candidates.filter(
    (candidate) =>
      candidateEligibleForSelection(candidate) &&
      (candidate.id === selected.id || !isDerivedCandidate(candidate)) &&
      candidate.canonical &&
      candidateCropKey(candidate) === candidateCropKey(selected) &&
      normalizeQaLayout(candidate.layout) === normalizeQaLayout(selected.layout) &&
      (!selected.sourceFidelity?.passed || candidate.sourceFidelity?.passed)
  )
  const annotationRanges = candidateHasPixelAnnotationExclusion(selected) ? {} : annotationRangesByLead(
    preprocessing,
    selected.layout,
    publishedCanonical.rows.length,
    selected.panelTimingCorrections,
    selected.parameters
  )
  const result: UncertaintyRow[] = []

  for (const lead of LEAD_ORDER) {
    const publishedSegment = canonicalLeadSegment(
      publishedCanonical,
      selected.layout,
      lead,
      includeFullRhythm
    )
    const reviewSegment = selected.canonical
      ? canonicalLeadSegment(selected.canonical, selected.layout, lead, includeFullRhythm)
      : publishedSegment
    if (!publishedSegment || !reviewSegment) continue

    const alignedSeries = comparableCandidates.flatMap((candidate) => {
      if (
        candidate.id !== selected.id &&
        !candidateHasStructurallyCompleteLead(candidate, lead)
      ) {
        return []
      }
      if (includeFullRhythm && selected.layout === "standard_3x4_with_r1" && lead === "II" && candidate.id !== selected.id &&
          !candidateHasCorroboratedFullWidthRhythmLead(candidate, candidates, lead)) return []
      const segment = candidate.canonical
        ? canonicalLeadSegment(candidate.canonical, candidate.layout, lead, includeFullRhythm)
        : null
      if (!segment) return []
      if (candidate.id === selected.id) {
        return [{ values: reviewSegment.values }]
      }
      return [{ values: alignSeries(reviewSegment.values, segment.values).values }]
    })

    publishedSegment.values.forEach((selectedValue, leadSample) => {
      const canonicalSample = publishedSegment.start + leadSample
      const candidateValues = alignedSeries
        .map((series) => series.values[leadSample])
        .filter(Number.isFinite)
      const candidateSpreadUv =
        candidateValues.length > 1
          ? Math.max(...candidateValues) - Math.min(...candidateValues)
          : 0
      const annotationOverlap = (annotationRanges[lead] ?? []).some(
        ({ start, end }) =>
          canonicalSample >= start && canonicalSample < end
      )
      const disagreement =
        candidateValues.length > 1 &&
        candidateSpreadUv >= DISAGREEMENT_THRESHOLD_UV
      let status: UncertaintyRow["status"] = "observed"

      if (annotationOverlap && disagreement) {
        status = "uncertain_annotation_and_disagreement"
      } else if (annotationOverlap) {
        status = "uncertain_annotation"
      } else if (!Number.isFinite(selectedValue)) {
        status = "missing"
      } else if (disagreement) {
        status = "uncertain_candidate_disagreement"
      }

      result.push({
        lead,
        leadSample,
        timeSeconds: leadSample / SAMPLE_RATE_HZ,
        canonicalSample,
        valueUv: selectedValue,
        reviewEstimateUv: annotationOverlap
          ? reviewSegment.values[leadSample]
          : Number.NaN,
        status,
        annotationOverlap,
        candidateCount: candidateValues.length,
        candidateSpreadUv,
      })
    })
  }

  return result
}

function updateQaWithUncertainty(
  selected: CandidateResult,
  uncertaintyRows: UncertaintyRow[]
) {
  if (!selected.qa) return

  let uncertainTotal = 0
  for (const lead of LEAD_ORDER) {
    const rows = uncertaintyRows.filter((row) => row.lead === lead)
    const spreads = rows
      .map((row) => row.candidateSpreadUv)
      .filter(Number.isFinite)
      .sort((a, b) => a - b)
    const uncertainSamples = rows.filter((row) =>
      row.status.startsWith("uncertain_") || row.status === "uncertainty_unavailable"
    ).length
    uncertainTotal += uncertainSamples

    const leadQa = selected.qa.leads[lead]
    if (!leadQa) continue
    leadQa.candidateSpreadUvP95 = percentile(spreads, 0.95)
    leadQa.candidateSpreadUvMax = spreads.at(-1) ?? 0
    leadQa.uncertainSamples = uncertainSamples

    if (uncertainSamples > 0) {
      selected.qa.warnings.push({
        lead,
        severity: "warning",
        message: rows.some(row => row.status === "uncertainty_unavailable")
          ? `${lead} has ${uncertainSamples} sample(s) flagged for annotation overlap, candidate disagreement or unavailable quantitative uncertainty.`
          : `${lead} has ${uncertainSamples} sample(s) flagged for annotation overlap or candidate disagreement.`,
      })
    }
  }

  if (uncertainTotal > 0) {
    selected.qa.summary = `${selected.qa.summary} ${uncertainTotal} sample(s) carry explicit uncertainty flags.`
  }
}

function reliabilitySummary(
  selected: CandidateResult,
  uncertaintyRows: UncertaintyRow[],
  preprocessing: PreprocessingReport,
  publicationReasonCode: PublicationReasonCode
): DigitizerReliabilitySummary {
  const inputQualityOutcome = preprocessing.inputQuality?.outcome
  const confidenceReasons: string[] = []
  if (publicationReasonCode === "reviewable_constrained") {
    confidenceReasons.push(
      "All 12 expected trace positions were recoverable, but the result did not meet the strongest independent-agreement or source-verification threshold."
    )
  }
  if (publicationReasonCode === "unstable_neural_confirmation") {
    confidenceReasons.push(
      "Repeated neural extraction was not fully stable; the recoverable result was retained for source comparison."
    )
  }
  if (
    !candidateHasExplicitSemanticLayoutEvidence(selected) &&
    candidateHasProvisionalLayoutLeadIdentity(selected)
  ) {
    confidenceReasons.push(
      "Printed lead labels were not fully confirmed by OCR. Lead identities are provisionally assigned from the detected standard layout; verify every label against the source before acceptance."
    )
  }
  if (inputQualityOutcome && inputQualityOutcome !== "acceptable") {
    confidenceReasons.push(
      "The source is below one or more preferred acquisition-fidelity targets; effective resolution and uncertainty should be reviewed."
    )
  }
  if (selected.sourceFidelity && !selected.sourceFidelity.passed) {
    confidenceReasons.push(
      "Direct pixel-to-trace source verification did not pass for the selected candidate."
    )
  }
  if (selected.qa && !selected.qa.passed) {
    confidenceReasons.push(
      `Lead-level QA reported ${selected.qa.warnings.length} warning(s).`
    )
  }
  return {
    version: 1,
    originalPreserved: true,
    morphologyReconstructed: false,
    sourceSha256: preprocessing.sourceSha256,
    sourceWidth: preprocessing.source.width,
    sourceHeight: preprocessing.source.height,
    annotationMaskedPixels: preprocessing.annotationMask.maskedPixels,
    annotationMaskedFraction: preprocessing.annotationMask.maskedFraction,
    annotationComponents: preprocessing.annotationMask.components,
    nominalSampleRateHz: SAMPLE_RATE_HZ,
    effectiveSampleRateHz:
      selected.effectiveSampleRateHz ?? SAMPLE_RATE_HZ,
    uncertainSampleCount: uncertaintyRows.filter((row) =>
      row.status.startsWith("uncertain_") || row.status === "uncertainty_unavailable"
    ).length,
    missingSampleCount: uncertaintyRows.filter(
      (row) => !Number.isFinite(row.valueUv)
    ).length,
    confidence: confidenceReasons.length > 0 ? "lower" : "standard",
    confidenceReasons,
    ...(inputQualityOutcome ? { inputQualityOutcome } : {}),
    inputQualityReasons: preprocessing.inputQuality?.reasons ?? [],
    reviewRequired: true,
  }
}

async function writeUncertaintyCsv(
  uncertaintyRows: UncertaintyRow[],
  outputPath: string
) {
  const lines = [
    [
      "lead",
      "lead_sample",
      "t_s_at_500hz",
      "canonical_sample",
      "value_uv",
      "review_estimate_uv",
      "status",
      "annotation_overlap",
      "candidate_count",
      "candidate_spread_uv",
    ].join(","),
  ]

  for (const row of uncertaintyRows) {
    lines.push(
      [
        row.lead,
        row.leadSample,
        row.timeSeconds,
        row.canonicalSample,
        Number.isFinite(row.valueUv) ? row.valueUv : "",
        Number.isFinite(row.reviewEstimateUv) ? row.reviewEstimateUv : "",
        row.status,
        row.annotationOverlap ? 1 : 0,
        row.candidateCount,
        row.candidateSpreadUv,
      ].join(",")
    )
  }

  await fs.writeFile(outputPath, `${lines.join("\n")}\n`, "utf8")
}

async function writeDigitizationProvenance({
  path: outputPath,
  preprocessing,
  selected,
  candidates,
  reliability,
  calibration,
  pipelineEvidence,
  coordinateEvidenceFile,
  sourceTimePublication,
}: {
  path: string
  preprocessing: PreprocessingReport
  selected: CandidateResult
  candidates: CandidateResult[]
  reliability: DigitizerReliabilitySummary
  calibration?: LayoutGeometryReport["calibration"]
  pipelineEvidence: DigitizerPipelineEvidence
  coordinateEvidenceFile?: string
  sourceTimePublication?: SourceTimeManifest & { evidenceFile: string; evidenceSha256: string; selectionQa?: DigitizerQa }
}) {
  const provenance = {
    version: 5,
    generatedAt: new Date().toISOString(),
    input: {
      sourceSha256: preprocessing.sourceSha256,
      width: preprocessing.source.width,
      height: preprocessing.source.height,
      format: preprocessing.source.format,
      originalPreserved: true,
    },
    preprocessing: {
      workingImage: preprocessing.workingImage
        ? {
            ...preprocessing.workingImage,
            file: "preprocessing/working_source.png",
            morphologyReconstructed: false,
          }
        : undefined,
      inputQuality: preprocessing.inputQuality,
      execution: preprocessing.execution,
      annotationMask: preprocessing.annotationMask,
      preparedImage: preprocessing.preparedImage,
      evidenceMaps: preprocessing.evidenceMaps
        ? {
            ...preprocessing.evidenceMaps,
            files: {
              enhanced: "preprocessing/enhanced.png",
              backgroundFlattened:
                "preprocessing/background_flattened.png",
              traceProbability:
                "preprocessing/trace_probability.png",
              gridProbability: "preprocessing/grid_probability.png",
              exclusionMask: "preprocessing/exclusion_mask.png",
            },
          }
        : undefined,
      adaptivePreprocessing: preprocessing.adaptivePreprocessing,
      geometryCorrection: preprocessing.geometryCorrection,
      artifactPreprocessing: preprocessing.artifactPreprocessing,
    },
    digitization: {
      engine: "Open-ECG-Digitizer",
      nominalSampleRateHz: SAMPLE_RATE_HZ,
      publicationPolicy: {
        id: DIGITIZER_POLICY_ID,
        version: DIGITIZER_POLICY_VERSION,
        evidenceBasis: DIGITIZER_POLICY_EVIDENCE_BASIS,
      },
      pipelineEvidence,
      selectorCalibrationProfileId: SELECTOR_CALIBRATION_PROFILE_ID,
      selectorCalibrationTraining: SELECTOR_CALIBRATION_TRAINING,
      selectedCandidateId: selected.id,
      selectedLayout: selected.layout,
      selectedLayoutCost: selected.layoutCost,
      selectedEffectiveSampleRateHz: selected.effectiveSampleRateHz,
      selectedComputeDevice: selected.parameters.device,
      ...(sourceTimePublication ? { sourceTimePublication } : {}),
      ...(selected.sourceCoordinateEvidence ? { decoderCorrespondence: {
        ...selected.sourceCoordinateEvidence, file: coordinateEvidenceFile ?? null,
        scope: "raw selected decoder before publication exclusions and any time conversion",
      } } : {}),
      sourceTransforms: candidates.filter(candidate => candidate.status === "completed" && !isDerivedCandidate(candidate)).map(candidate => ({
        candidateId: candidate.id, ...sourceTransformChain(preprocessing, candidate.parameters, candidate.inputPreparation),
        decoderResampling: { targetLongEdgePixels: candidate.parameters.resampleSize ?? null,
          note: "The transform ends at the candidate input raster; decoder-internal resampling is separate." },
      })),
      physicalEvidence: calibrationEvidence(calibration),
      calibration: calibration ?? {
        method: "not-detected",
        detected: false,
        confidence: 0,
      },
      panelTimingNormalization: {
        method: "layout-column affine expansion from shared dense lead support",
        corrections: selected.panelTimingCorrections ?? [],
        rawCandidateCsvPreserved:
          (selected.panelTimingCorrections?.length ?? 0) > 0,
      },
      selectionPolicy: {
        minimumFiniteSamplesPerLead: MIN_SCORABLE_LEAD_SAMPLES,
        minimumFiniteCoveragePerLead: MIN_SCORABLE_LEAD_COVERAGE,
        minimumPublishableCoveragePerLead:
          MIN_PUBLISHABLE_LEAD_COVERAGE,
        minimumSourceVerifiedBoundaryCoveragePerLead:
          MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE,
        minimumReviewOnlyCoveragePerLead:
          MIN_REVIEWABLE_LEAD_COVERAGE,
        minimumNativeGridLayoutConfidenceForReviewOnly:
          MIN_REVIEW_LAYOUT_CONFIDENCE,
        minimumGeometryConstrained3x4Confidence:
          MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE,
        minimumGeometryConstrained6x2Confidence:
          MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE,
        minimumNativeGridReviewableLeadFractionForReviewOnly:
          MIN_REVIEW_LAYOUT_LEAD_FRACTION,
        requireCandidateAgreementWithinUv: DISAGREEMENT_THRESHOLD_UV,
        candidateAlignmentTimeScales: ALIGNMENT_TIME_SCALES,
        candidateAlignmentTrimFraction: ALIGNMENT_TRIM_FRACTION,
        candidateAlignmentSearchMaximumSamples:
          ALIGNMENT_SEARCH_MAX_SAMPLES,
        maximumPeerSupportedGapRepairSamples:
          MAX_PEER_GAP_REPAIR_SAMPLES,
        peerGapRepairRequires:
          "Two aligned conservative peers, or one source-pixel-verified peer, with boundary and per-sample agreement.",
        rejectLeadScopedQaErrorsForPublishableOutput: true,
        allowSourceVerifiedBoundaryLimitedPublication: true,
        sourceVerifiedBoundaryLimitedPublicationRequires:
          "Contiguous source-backed samples, no internal gap, no outside-panel samples, no lead QA error, and no unsafe excursion.",
        reviewOnlyOutputMayRetainExplicitMissingIntervals: true,
        abstainWhenNoCandidateQualifies: true,
        normalizeSharedInterPanelWhitespace: true,
        publishDetectedAnnotationOverlapAsMissing: true,
        useRhythmStripAsSoftQrsTimingEvidence: true,
        crossLeadEventCorroborationMinimumOtherLeads: 2,
        excludeVerticalArtifactsFromCrossLeadEventCorroboration: true,
        preserveIndependentLeadMorphology: true,
        rejectUncorroboratedLargeExcursions: true,
        recoverRejectedExcursionsOnlyFromConservativeSourceInkPath: true,
        publishRejectedExcursionsAsMissing: true,
        lowResolutionNativeCorroborationRequires:
          "Review-only retention requires agreement between the untouched and prepared native traces; a deterministic upscaled trace is retained as a third audit view, and effective sampling remains capped to source resolution.",
        annotationReviewVisualization:
          "Dashed selected-candidate estimate in shaded annotation intervals; excluded from quantitative signal CSVs.",
        annotationOutputMarginFraction: {
          default: ANNOTATION_OUTPUT_MARGIN_FRACTION,
          blue: BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION,
        },
        constrainedPanelBoundaryMaskFraction: {
          start: CONSTRAINED_PANEL_START_MASK_FRACTION,
          end: CONSTRAINED_PANEL_END_MASK_FRACTION,
        },
        minimumRobustLeadAmplitudeUv: MIN_ROBUST_LEAD_AMPLITUDE_UV,
      },
      candidates: candidates.map((candidate) => ({
        ...publicCandidate(candidate),
        ancestry: candidateAncestry(candidate,preprocessing,calibration),
        selected: candidate.id === selected.id,
      })),
    },
    uncertainty: {
      candidateAlignmentRadiusSamples: ALIGNMENT_RADIUS_SAMPLES,
      disagreementThresholdUv: DISAGREEMENT_THRESHOLD_UV,
      annotationMapping: candidateHasPixelAnnotationExclusion(selected)
        ? "Exact annotation mask pixels were excluded in the verified working-source frame before native vectorization and source-support checks; excluded waveform samples remain explicit gaps. Mask identities and counts are retained in sourceInkEvidence.annotationExclusion."
        : "Source-coordinate annotation boxes were transformed into the selected working/corrected/cropped candidate raster before mapping to the nearest supported lead panel with a horizontal safety margin.",
      ...reliability,
    },
  }

  await fs.writeFile(
    outputPath,
    `${JSON.stringify(provenance, finiteJsonNumber, 2)}\n`,
    "utf8"
  )
}

function annotationRangesByLead(
  preprocessing: PreprocessingReport,
  layout: string | undefined,
  canonicalLength: number,
  timingCorrections: DigitizerPanelTimingCorrection[] = [],
  candidateParameters?: Pick<
    DigitizerCandidateSummary["parameters"],
    "inputVariant" | "cropBox"
  >
) {
  const normalizedLayout = normalizeQaLayout(layout)
  const layoutRows = normalizedLayout ? LAYOUT_ROWS[normalizedLayout] : undefined
  const ranges: Record<string, { start: number; end: number }[]> = {}
  if (!layoutRows) return ranges

  const columnCount = Math.max(...layoutRows.rows.map((row) => row.length))
  const annotationFrame = annotationCandidateFrame(
    preprocessing,
    candidateParameters
  )
  for (const sourceComponent of preprocessing.annotationMask.components) {
    const component = annotationFrame.map(sourceComponent)
    if (!component) continue
    const marginFraction =
      component.dominantColor === "blue"
        ? BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION
        : ANNOTATION_OUTPUT_MARGIN_FRACTION
    const horizontalMargin = Math.max(
      6,
      Math.round(annotationFrame.width * marginFraction)
    )
    const centerX = (component.x0 + component.x1) / 2
    const centerY = (component.y0 + component.y1) / 2
    const column = clamp(
      Math.floor((centerX / annotationFrame.width) * columnCount),
      0,
      columnCount - 1
    )
    const row = layoutRows.rows.reduce(
      (best, _entry, index) => {
        const rowCenter =
          ((index + 0.5) / layoutRows.pageRows) *
          annotationFrame.height
        const distance = Math.abs(centerY - rowCenter)
        return distance < best.distance ? { index, distance } : best
      },
      { index: 0, distance: Number.POSITIVE_INFINITY }
    ).index
    const lead = layoutRows.rows[row]?.[column]
    if (!lead) continue

    let start = clamp(
      Math.floor(
        ((component.x0 - horizontalMargin) /
          annotationFrame.width) *
          canonicalLength
      ),
      0,
      canonicalLength
    )
    let end = clamp(
      Math.ceil(
        ((component.x1 + horizontalMargin) /
          annotationFrame.width) *
          canonicalLength
      ),
      0,
      canonicalLength
    )
    const correction = timingCorrections.find(
      (candidate) => candidate.column === column
    )
    if (correction) {
      const segmentSamples = Math.floor(canonicalLength / columnCount)
      const segmentStart = column * segmentSamples
      const segmentEnd =
        column === columnCount - 1
          ? canonicalLength
          : segmentStart + segmentSamples
      start = clamp(
        Math.floor(
          segmentStart +
            (start - segmentStart - correction.sourceStart) *
              correction.scale
        ),
        segmentStart,
        segmentEnd
      )
      end = clamp(
        Math.ceil(
          segmentStart +
            (end - segmentStart - correction.sourceStart) *
              correction.scale
        ),
        segmentStart,
        segmentEnd
      )
    }
    ;(ranges[lead] ??= []).push({ start, end })
  }

  return ranges
}

function annotationCandidateFrame(
  preprocessing: PreprocessingReport,
  candidateParameters?: Pick<
    DigitizerCandidateSummary["parameters"],
    "inputVariant" | "cropBox"
  >
) {
  const chain = sourceTransformChain(preprocessing, { inputVariant: candidateParameters?.inputVariant })
  const baseWidth = chain.candidateSize.width
  const baseHeight = chain.candidateSize.height
  const crop = candidateParameters?.cropBox
  const width = crop ? crop.right - crop.left : baseWidth
  const height = crop ? crop.bottom - crop.top : baseHeight

  const mapPoint = (x: number, y: number) => transformPoint(chain.originalToCandidate, { x, y })

  return {
    width: Math.max(1, width),
    height: Math.max(1, height),
    map(component: AnnotationComponent) {
      const corners = [
        mapPoint(component.x0, component.y0),
        mapPoint(component.x1, component.y0),
        mapPoint(component.x1, component.y1),
        mapPoint(component.x0, component.y1),
      ]
      const xValues = corners.map((point) => point.x - (crop?.left ?? 0))
      const yValues = corners.map((point) => point.y - (crop?.top ?? 0))
      const x0 = Math.max(0, Math.min(...xValues))
      const y0 = Math.max(0, Math.min(...yValues))
      const x1 = Math.min(width, Math.max(...xValues))
      const y1 = Math.min(height, Math.max(...yValues))
      if (x1 <= x0 || y1 <= y0) return null
      return { ...component, x0, y0, x1, y1 }
    },
  }
}

function suppressAnnotatedSamples(
  canonical: CanonicalCsv,
  preprocessing: PreprocessingReport,
  layout: string | undefined,
  timingCorrections: DigitizerPanelTimingCorrection[] = [],
  candidateParameters?: Pick<
    DigitizerCandidateSummary["parameters"],
    "inputVariant" | "cropBox"
  >
) {
  const rows = canonical.rows.map((row) => [...row])
  const ranges = annotationRangesByLead(
    preprocessing,
    layout,
    canonical.rows.length,
    timingCorrections,
    candidateParameters
  )

  for (const [lead, leadRanges] of Object.entries(ranges)) {
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) continue

    for (const { start, end } of leadRanges) {
      for (let sample = start; sample < end; sample += 1) {
        if (rows[sample]) rows[sample][leadIndex] = Number.NaN
      }
    }
  }

  return {
    leads: [...canonical.leads],
    rows,
  }
}

function canonicalLeadSegment(
  canonical: CanonicalCsv,
  layout: string | undefined,
  lead: string,
  sourceSupportedRhythm = false
) {
  const leadIndex = canonical.leads.indexOf(lead)
  if (leadIndex === -1) return null

  const normalizedLayout = normalizeQaLayout(layout)
  const layoutColumns = normalizedLayout
    ? LAYOUT_COLUMNS[normalizedLayout]
    : undefined
  if (!layoutColumns || !(lead in layoutColumns)) return null

  if (sourceSupportedRhythm && layout === "standard_3x4_with_r1" && lead === "II") {
    return { start: 0, end: canonical.rows.length, values: canonical.rows.map(row => row[leadIndex]) }
  }

  const columnCount = Math.max(...Object.values(layoutColumns)) + 1
  const segmentSamples = Math.floor(canonical.rows.length / columnCount)
  const column = layoutColumns[lead] ?? 0
  const start = column * segmentSamples
  const end =
    column === columnCount - 1
      ? canonical.rows.length
      : start + segmentSamples

  return {
    start,
    end,
    values: canonical.rows
      .slice(start, end)
      .map((row) => row[leadIndex]),
  }
}

function normalizeCanonicalPanelTiming(
  canonical: CanonicalCsv,
  layout: string | undefined
): {
  canonical: CanonicalCsv
  corrections: DigitizerPanelTimingCorrection[]
} {
  const normalizedLayout = normalizeQaLayout(layout)
  const layoutColumns = normalizedLayout
    ? LAYOUT_COLUMNS[normalizedLayout]
    : undefined
  if (!layoutColumns) return { canonical, corrections: [] }

  const columnCount = Math.max(...Object.values(layoutColumns)) + 1
  if (columnCount <= 1) return { canonical, corrections: [] }

  const segmentSamples = Math.floor(canonical.rows.length / columnCount)
  if (segmentSamples < 2) return { canonical, corrections: [] }

  const rows = canonical.rows.map((row) => [...row])
  const corrections: DigitizerPanelTimingCorrection[] = []

  for (let column = 0; column < columnCount; column += 1) {
    const segmentStart = column * segmentSamples
    const segmentEnd =
      column === columnCount - 1
        ? canonical.rows.length
        : segmentStart + segmentSamples
    const targetSamples = segmentEnd - segmentStart
    const supports = Object.entries(layoutColumns)
      .filter(([, leadColumn]) => leadColumn === column)
      .flatMap(([lead]) => {
        const leadIndex = canonical.leads.indexOf(lead)
        if (leadIndex === -1) return []
        const values = canonical.rows
          .slice(segmentStart, segmentEnd)
          .map((row) => row[leadIndex])
        const finiteIndices = values.flatMap((value, index) =>
          Number.isFinite(value) ? [index] : []
        )
        if (finiteIndices.length === 0) return []
        const first = finiteIndices[0]
        const last = finiteIndices.at(-1) ?? first
        const span = last - first + 1
        return [{
          lead,
          leadIndex,
          values,
          first,
          last,
          span,
          density: finiteIndices.length / span,
        }]
      })
    const references = supports.filter(
      (support) =>
        support.span >= targetSamples * 0.9 &&
        support.density >= 0.9
    )
    if (references.length < 2) continue

    const sourceStart = Math.min(...references.map((support) => support.first))
    const sourceEnd = Math.max(...references.map((support) => support.last))
    const sourceIntervals = sourceEnd - sourceStart
    const targetIntervals = targetSamples - 1
    if (sourceIntervals <= 0) continue

    const scale = targetIntervals / sourceIntervals
    const boundaryTolerance = Math.ceil(targetSamples * 0.05)
    const startSpread =
      Math.max(...references.map((support) => support.first)) - sourceStart
    const endSpread =
      sourceEnd - Math.min(...references.map((support) => support.last))
    if (
      scale < 1.005 ||
      scale > 1.2 ||
      startSpread > boundaryTolerance ||
      endSpread > boundaryTolerance
    ) {
      continue
    }

    for (const support of supports) {
      const normalizedValues = resamplePanelValues(
        support.values,
        sourceStart,
        sourceEnd,
        targetSamples
      )
      normalizedValues.forEach((value, index) => {
        rows[segmentStart + index][support.leadIndex] = value
      })
    }
    corrections.push({
      column,
      sourceStart,
      sourceEnd,
      scale,
      referenceLeads: references.map((support) => support.lead),
    })
  }

  return {
    canonical: {
      leads: [...canonical.leads],
      rows,
    },
    corrections,
  }
}

function resamplePanelValues(
  values: number[],
  sourceStart: number,
  sourceEnd: number,
  targetSamples: number
) {
  const output = Array.from({ length: targetSamples }, () => Number.NaN)
  if (targetSamples < 2 || sourceEnd <= sourceStart) return output

  const scale = (targetSamples - 1) / (sourceEnd - sourceStart)
  let runStart: number | null = null

  for (let index = 0; index <= values.length; index += 1) {
    const finite = index < values.length && Number.isFinite(values[index])
    if (finite && runStart === null) runStart = index
    if (finite || runStart === null) continue

    const runEnd = index - 1
    if (runStart === runEnd) {
      const targetIndex = Math.round((runStart - sourceStart) * scale)
      if (targetIndex >= 0 && targetIndex < targetSamples) {
        output[targetIndex] = values[runStart]
      }
      runStart = null
      continue
    }

    const targetStart = Math.max(
      0,
      Math.ceil((runStart - sourceStart) * scale - 1e-9)
    )
    const targetEnd = Math.min(
      targetSamples - 1,
      Math.floor((runEnd - sourceStart) * scale + 1e-9)
    )
    for (
      let targetIndex = targetStart;
      targetIndex <= targetEnd;
      targetIndex += 1
    ) {
      const sourceIndex = sourceStart + targetIndex / scale
      const lower = Math.max(runStart, Math.floor(sourceIndex))
      const upper = Math.min(runEnd, Math.ceil(sourceIndex))
      if (lower === upper) {
        output[targetIndex] = values[lower]
      } else {
        const weight = sourceIndex - lower
        output[targetIndex] =
          values[lower] * (1 - weight) + values[upper] * weight
      }
    }
    runStart = null
  }

  return output
}

function alignSeries(reference: number[], comparison: number[]) {
  let best = {
    shift: 0,
    timeScale: 1,
    offsetUv: 0,
    rmseUv: Number.POSITIVE_INFINITY,
  }

  const searchStride = Math.max(
    1,
    Math.ceil(reference.length / ALIGNMENT_SEARCH_MAX_SAMPLES)
  )

  for (const timeScale of ALIGNMENT_TIME_SCALES) {
    for (
      let shift = -ALIGNMENT_RADIUS_SAMPLES;
      shift <= ALIGNMENT_RADIUS_SAMPLES;
      shift += 1
    ) {
      const metrics = alignmentMetrics(
        reference,
        comparison,
        timeScale,
        shift,
        searchStride
      )
      if (metrics && metrics.rmseUv < best.rmseUv) {
        best = { shift, timeScale, ...metrics }
      }
    }
  }

  const fullMetrics = alignmentMetrics(
    reference,
    comparison,
    best.timeScale,
    best.shift,
    1
  )
  if (fullMetrics) {
    best = { ...best, ...fullMetrics }
  }

  const values = reference.map((_, index) => {
    const value = sampleAffineSeries(
      comparison,
      index,
      reference.length,
      best.timeScale,
      best.shift
    )
    return Number.isFinite(value) ? value - best.offsetUv : Number.NaN
  })
  return { ...best, values }
}

function candidateLeadAlignmentRmse(
  first: CandidateResult,
  second: CandidateResult,
  lead: string
) {
  const [referenceCandidate, comparisonCandidate] =
    first.id.localeCompare(second.id) <= 0
      ? [first, second]
      : [second, first]
  let comparisonCache = LEAD_ALIGNMENT_RMSE_CACHE.get(referenceCandidate)
  if (!comparisonCache) {
    comparisonCache = new WeakMap()
    LEAD_ALIGNMENT_RMSE_CACHE.set(referenceCandidate, comparisonCache)
  }
  let leadCache = comparisonCache.get(comparisonCandidate)
  if (!leadCache) {
    leadCache = new Map()
    comparisonCache.set(comparisonCandidate, leadCache)
  }
  const cached = leadCache.get(lead)
  if (cached !== undefined) return cached

  const reference = referenceCandidate.canonical
    ? canonicalLeadSegment(
        referenceCandidate.canonical,
        referenceCandidate.layout,
        lead
      )
    : null
  const comparison = comparisonCandidate.canonical
    ? canonicalLeadSegment(
        comparisonCandidate.canonical,
        comparisonCandidate.layout,
        lead
      )
    : null
  const rmseUv =
    reference && comparison
      ? alignSeries(reference.values, comparison.values).rmseUv
      : Number.POSITIVE_INFINITY
  leadCache.set(lead, rmseUv)
  return rmseUv
}

function alignmentMetrics(
  reference: number[],
  comparison: number[],
  timeScale: number,
  shift: number,
  stride: number
) {
  const differences: number[] = []
  let inspectedSamples = 0
  for (let index = 0; index < reference.length; index += stride) {
    inspectedSamples += 1
    const a = reference[index]
    const b = sampleAffineSeries(
      comparison,
      index,
      reference.length,
      timeScale,
      shift
    )
    if (Number.isFinite(a) && Number.isFinite(b)) {
      differences.push(b - a)
    }
  }
  if (
    differences.length <
    Math.min(inspectedSamples, Math.max(20, Math.ceil(inspectedSamples * 0.6)))
  ) {
    return undefined
  }

  const offsetUv = median(differences)
  const residuals = differences
    .map((difference) => difference - offsetUv)
    .sort((a, b) => Math.abs(a) - Math.abs(b))
  const retainedCount = Math.max(
    1,
    Math.ceil(residuals.length * (1 - ALIGNMENT_TRIM_FRACTION))
  )
  let squaredError = 0
  for (let index = 0; index < retainedCount; index += 1) {
    squaredError += residuals[index] ** 2
  }
  return {
    offsetUv,
    rmseUv: Math.sqrt(squaredError / retainedCount),
  }
}

function sampleAffineSeries(
  values: number[],
  referenceIndex: number,
  referenceLength: number,
  timeScale: number,
  shift: number
) {
  const referenceCenter = (referenceLength - 1) / 2
  const comparisonIndex =
    referenceCenter +
    (referenceIndex - referenceCenter) * timeScale +
    shift
  const lower = Math.floor(comparisonIndex)
  const upper = Math.ceil(comparisonIndex)
  if (lower < 0 || upper >= values.length) return Number.NaN
  const lowerValue = values[lower]
  const upperValue = values[upper]
  if (!Number.isFinite(lowerValue) || !Number.isFinite(upperValue)) {
    return Number.NaN
  }
  if (lower === upper) return lowerValue
  const weight = comparisonIndex - lower
  return lowerValue * (1 - weight) + upperValue * weight
}

function median(values: number[]) {
  const finite = values.filter(Number.isFinite).sort((a, b) => a - b)
  if (finite.length === 0) return Number.NaN
  const midpoint = Math.floor(finite.length / 2)
  return finite.length % 2 === 0
    ? (finite[midpoint - 1] + finite[midpoint]) / 2
    : finite[midpoint]
}

function percentile(sortedValues: number[], fraction: number) {
  if (sortedValues.length === 0) return 0
  const index = Math.min(
    sortedValues.length - 1,
    Math.max(0, Math.ceil(sortedValues.length * fraction) - 1)
  )
  return sortedValues[index]
}

function clamp(value: number, minimum: number, maximum: number) {
  return Math.min(maximum, Math.max(minimum, value))
}

function finiteJsonNumber(_key: string, value: unknown) {
  return typeof value === "number" && !Number.isFinite(value) ? null : value
}

function evaluateQa(canonical: CanonicalCsv, layout?: string, sourceSupportedRhythm = false): DigitizerQa {
  const warnings: DigitizerQaWarning[] = []
  const leads: Record<string, DigitizerLeadQa> = {}
  const qaLayout = normalizeQaLayout(layout)
  const layoutColumns = qaLayout ? LAYOUT_COLUMNS[qaLayout] : undefined
  const configuredColumnCount = qaLayout
    ? Math.max(...Object.values(layoutColumns ?? { only: 0 })) + 1
    : 0
  const columnCount = configuredColumnCount || 1
  const segmentSamples = Math.floor(canonical.rows.length / columnCount)

  if (!layoutColumns) {
    warnings.push({
      severity: "warning",
      message: layout
        ? `Lead QA does not know the ${layout} layout.`
        : "Lead QA could not read the detected layout.",
    })
  }

  for (const lead of LEAD_ORDER) {
    if (layoutColumns && !(lead in layoutColumns)) {
      leads[lead] = {
        expectedSamples: 0,
        finiteSamples: 0,
        missingSamples: 0,
        maxGapSamples: 0,
        outsideSegmentSamples: 0,
      }
      continue
    }
    const leadIndex = canonical.leads.indexOf(lead)
    if (leadIndex === -1) {
      leads[lead] = {
        finiteSamples: 0,
        missingSamples: segmentSamples,
        maxGapSamples: segmentSamples,
        outsideSegmentSamples: 0,
      }
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} is missing from the canonical CSV.`,
      })
      continue
    }

    const expectedColumn = layoutColumns?.[lead] ?? 0
    const fullRhythm = sourceSupportedRhythm && layout === "standard_3x4_with_r1" && lead === "II"
    const start = fullRhythm ? 0 : expectedColumn * segmentSamples
    const end =
      fullRhythm || expectedColumn === columnCount - 1
        ? canonical.rows.length
        : start + segmentSamples
    const values = canonical.rows.map((row) => row[leadIndex])
    const finite = values.map((value) => Number.isFinite(value))
    const segmentFinite = finite.slice(start, end)
    const finiteSamples = segmentFinite.filter(Boolean).length
    const expectedSamples = end - start
    const missingSamples = expectedSamples - finiteSamples
    const finiteSegmentValues = values
      .slice(start, end)
      .filter(Number.isFinite)
      .sort((a, b) => a - b)
    const robustAmplitudeUv =
      finiteSegmentValues.length > 0
        ? percentile(finiteSegmentValues, 0.99) -
          percentile(finiteSegmentValues, 0.01)
        : 0
    const isFullWidthRhythmLead =
      lead === "II" && Boolean(layout?.toLowerCase().includes("with_r1"))
    const outsideSegmentSamples = layoutColumns && !isFullWidthRhythmLead
      ? finite.filter((value, index) => value && (index < start || index >= end)).length
      : 0
    const gaps = contiguousGaps(segmentFinite)
    const maxGapSamples = gaps.reduce((max, gap) => Math.max(max, gap.length), 0)

    leads[lead] = {
      expectedSamples,
      finiteSamples,
      missingSamples,
      maxGapSamples,
      outsideSegmentSamples,
    }

    if (missingSamples > 0) {
      warnings.push({
        lead,
        severity: "warning",
        message: `${lead} has ${missingSamples} missing sample(s) in its expected panel.`,
      })
    }

    const minimumScorableSamples = minimumScorableLeadSamples(expectedSamples)
    if (finiteSamples < minimumScorableSamples) {
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} has only ${finiteSamples} of ${expectedSamples} expected samples; at least ${minimumScorableSamples} (${Math.round(MIN_SCORABLE_LEAD_COVERAGE * 100)}%) are required for selection.`,
      })
    }
    if (
      finiteSamples >= minimumScorableSamples &&
      robustAmplitudeUv < MIN_ROBUST_LEAD_AMPLITUDE_UV
    ) {
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} is near-flat (${robustAmplitudeUv.toFixed(1)} µV robust amplitude); finite placeholder samples are not treated as an observed ECG trace.`,
      })
    }

    const longGaps = gaps.filter((gap) => gap.length >= 10)
    for (const gap of longGaps.slice(0, 2)) {
      const isPanelTransition =
        gap.start < expectedSamples * 0.15 ||
        gap.end > expectedSamples * 0.85
      warnings.push({
        lead,
        severity: isPanelTransition ? "warning" : "error",
        message: `${lead} has a ${gap.length}-sample ${isPanelTransition ? "panel-transition" : "internal"} gap near sample ${start + gap.start}.`,
      })
    }

    if (outsideSegmentSamples > 0) {
      warnings.push({
        lead,
        severity: "warning",
        message: `${lead} has ${outsideSegmentSamples} finite sample(s) outside its expected segment.`,
      })
    }
  }

  const passed = warnings.every((warning) => warning.severity !== "error")
  const errorCount = warnings.filter((warning) => warning.severity === "error").length
  const warningCount = warnings.length - errorCount

  return {
    passed,
    summary: passed
      ? warningCount > 0
        ? `Lead QA found no internal-gap errors; ${warningCount} coverage warning(s) still require review.`
        : "Lead QA passed with complete expected segments."
      : `${errorCount} lead QA error(s) need visual review.`,
    warnings,
    leads,
  }
}

function normalizeQaLayout(layout?: string) {
  return (
    normalizeSupportedEcgLayout(layout) ??
    Object.keys(PARTIAL_LAYOUT_LEADS).find(
      (candidate) =>
        layout === candidate || layout?.startsWith(`${candidate}_`)
    ) ??
    layout
  )
}

function scoreCandidate(
  qa: DigitizerQa,
  layout: string | undefined,
  layoutCost: number | undefined,
  candidate: DigitizerCandidateConfig,
  preprocessing: PreprocessingReport
): DigitizerCandidateScoreBreakdown {
  const errorCount = qa.warnings.filter((warning) => warning.severity === "error").length
  const warningCount = qa.warnings.length - errorCount
  const missingSamples = Object.values(qa.leads).reduce(
    (total, lead) => total + lead.missingSamples,
    0
  )
  const maxGap = Object.values(qa.leads).reduce(
    (max, lead) => Math.max(max, lead.maxGapSamples),
    0
  )

  return {
    errorPenalty: errorCount * 100_000,
    warningPenalty: warningCount * 10_000,
    missingPenalty: missingSamples * 10,
    gapPenalty: maxGap,
    layoutPenalty: (layoutCost ?? 1) * 100,
    annotationRiskPenalty:
      preprocessing.annotationMask.maskedPixels > 0 &&
      candidate.inputVariant === "original"
        ? 25_000
        : 0,
    permissiveThresholdPenalty:
      typeof candidate.labelThresh === "number" &&
      candidate.labelThresh < 0.1
        ? 250_000
        : 0,
    candidateDisagreementPenalty: 0,
    layoutCalibrationPenalty: selectorCalibrationEvidence(
      layout,
      candidate,
      preprocessing
    ).penalty,
  }
}

function candidatePublicationRank(candidate: Pick<
  CandidateResult,
  "score" | "scoreBreakdown"
>) {
  const warningPenalty = candidate.scoreBreakdown?.warningPenalty ?? 0
  return (
    candidate.score -
    warningPenalty +
    warningPenalty * DIGITIZER_POLICY.publicationWarningPenaltyWeight
  )
}

function selectSafestCandidate(
  completed: CandidateResult[],
  preprocessing: PreprocessingReport
) {
  const scorable = completed.filter((candidate) =>
    candidateHasAllTrustedLeads(candidate, completed)
  )
  if (scorable.length === 0) return undefined

  const conservative = scorable.filter(
    (candidate) =>
      candidate.parameters.labelThresh === undefined ||
      candidate.parameters.labelThresh >= 0.1
  )
  const pool = conservative.length > 0 ? conservative : scorable
  const totalExpectedSamples = Math.max(
    ...pool.map((candidate) =>
      Object.values(candidate.qa?.leads ?? {}).reduce(
        (total, lead) => total + (lead.expectedSamples ?? 0),
        0
      )
    ),
    1
  )
  const minimumMissing = Math.min(
    ...pool.map((candidate) => candidateMissingSamples(candidate))
  )
  const minimumErrors = Math.min(
    ...pool.map((candidate) => candidateErrorCount(candidate))
  )

  const conservativeCoverageFailed =
    minimumMissing > totalExpectedSamples * 0.05
  const viablePool = conservativeCoverageFailed
    ? scorable
    : pool.filter(
        (candidate) =>
          candidateErrorCount(candidate) <= minimumErrors + 1 &&
          candidateMissingSamples(candidate) <=
            minimumMissing + Math.max(25, totalExpectedSamples * 0.01)
      )

  const annotationSafe =
    preprocessing.annotationMask.maskedPixels > 0
      ? viablePool.filter(
          (candidate) => isAnnotationSafeInputVariant(
            candidate.parameters.inputVariant
          )
        )
      : []
  const finalPool =
    annotationSafe.length > 0
      ? annotationSafe
      : viablePool.length > 0
        ? viablePool
        : pool

  return [...finalPool].sort(
    (a, b) =>
      candidatePublicationRank(a) - candidatePublicationRank(b) ||
      a.id.localeCompare(b.id)
  )[0]
}

function isAnnotationSafeInputVariant(
  inputVariant: DigitizerInputVariant | undefined
) {
  return (
    inputVariant === "annotation-masked" ||
    inputVariant === "preprocessed" ||
    inputVariant === "geometry-corrected" ||
    inputVariant === "artifact-preprocessed"
  )
}

function nativeCandidateHasUnverifiedPanelTiming(candidate: CandidateResult) {
  const layout = normalizeQaLayout(candidate.layout)
  return (
    candidateCapabilities(candidate.parameters).nativeGrid &&
    (layout === "standard_3x4" || layout === "standard_12x1") &&
    candidate.sourceFidelity?.sourcePanelTimingDetected !== true &&
    candidate.sourceFidelity?.rowLocalSourceTimingDetected !== true
  )
}

function candidateSelectionIneligibility(candidate: CandidateResult): string | undefined {
  const capabilities = candidateCapabilities(candidate.parameters)
  if (!capabilities.selectionEligible) return "capability-ineligible"
  if (nativeCandidateHasUnverifiedPanelTiming(candidate)) return "native-panel-timing-unverified"
  if (candidate.parameters.inputVariant === "preprocessed" &&
      candidate.parameters.adaptivePreprocessingEligible !== true &&
      candidate.parameters.geometryConfirmedLayout !== true) return "preprocessing-unconfirmed"
  if (candidate.parameters.inputVariant === "artifact-preprocessed" &&
      candidate.parameters.artifactPreprocessingEligible !== true) return "artifact-preprocessing-unconfirmed"
  if (capabilities.nativeGrid && capabilities.preprocessed && candidate.sourceFidelity?.passed !== true) {
    return "preprocessed-native-fidelity-failed"
  }
  return undefined
}

function candidateEligibleForSelection(candidate: CandidateResult) {
  return candidateSelectionIneligibility(candidate) === undefined
}

function hasLowResolutionNativeTraceCorroboration(
  candidate: CandidateResult,
  completed: CandidateResult[],
  preprocessing: PreprocessingReport
) {
  const sourceMaxDimension = Math.max(
    preprocessing.source.width,
    preprocessing.source.height
  )
  const fidelity = candidate.sourceFidelity
  const capabilities = candidateCapabilities(candidate.parameters)
  if (
    nativeCandidateHasUnverifiedPanelTiming(candidate) ||
    sourceMaxDimension > LOW_RESOLUTION_NATIVE_CORROBORATION_MAX_DIMENSION ||
    !capabilities.nativeGrid ||
    !capabilities.preprocessed ||
    candidate.parameters.inputVariant !== "preprocessed" ||
    candidate.parameters.adaptivePreprocessingEligible !== true ||
    candidate.parameters.vectorizer !== "native-grid-path" ||
    fidelity?.passed !== false ||
    !candidate.canonical ||
    !normalizeSupportedEcgLayout(candidate.layout) ||
    fidelity.layoutConfidence < MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE ||
    fidelity.minimumCoverage < MIN_REVIEWABLE_LEAD_COVERAGE ||
    (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) >
      (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) +
        LOW_RESOLUTION_NATIVE_CORROBORATION_JUMP_MARGIN ||
    !LEAD_ORDER.every((lead) => candidateHasReviewableLead(candidate, lead))
  ) {
    return false
  }

  const matchingPeers = completed.filter((peer) => {
    const peerFidelity = peer.sourceFidelity
    if (
      peer.id === candidate.id ||
      nativeCandidateHasUnverifiedPanelTiming(peer) ||
      peer.parameters.vectorizer !== "native-grid-path" ||
      !peer.canonical ||
      normalizeQaLayout(peer.layout) !== normalizeQaLayout(candidate.layout) ||
      candidateCropKey(peer) !== candidateCropKey(candidate) ||
      !peerFidelity ||
      peerFidelity.layoutConfidence < MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE ||
      peerFidelity.minimumCoverage < MIN_REVIEWABLE_LEAD_COVERAGE ||
      (peerFidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) >
        (peerFidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) ||
      !LEAD_ORDER.every((lead) => candidateHasReviewableLead(peer, lead))
    ) {
      return false
    }

    const leadRmse = LEAD_ORDER.map((lead) =>
      candidateLeadAlignmentRmse(candidate, peer, lead)
    )
    if (!leadRmse.every(Number.isFinite)) return false
    return Boolean(
      median(leadRmse) <= LOW_RESOLUTION_NATIVE_CORROBORATION_MEDIAN_RMSE_UV &&
      leadRmse.filter(
        (rmseUv) =>
          rmseUv <= LOW_RESOLUTION_NATIVE_CORROBORATION_LEAD_RMSE_UV
      ).length >= LOW_RESOLUTION_NATIVE_CORROBORATION_MINIMUM_LEADS
    )
  })
  return (
    matchingPeers.some(
      (peer) => peer.parameters.inputVariant !== "preprocessed"
    )
  )
}

function selectAdaptivePreprocessedCandidate(
  completed: CandidateResult[]
) {
  return completed
    .filter(
      (candidate) =>
        candidateKind(candidate.parameters) === "adaptive-preprocessed" &&
        candidate.parameters.vectorizer === "dynamic-path" &&
        candidate.parameters.adaptivePreprocessingEligible === true &&
        candidate.qa?.passed === true &&
        LEAD_ORDER.every((lead) =>
          candidateHasStructurallyCompleteLead(candidate, lead)
        ) &&
        candidateHasAllTrustedLeads(candidate, completed)
    )
    .sort(
      (a, b) =>
        candidatePublicationRank(a) - candidatePublicationRank(b) ||
        a.id.localeCompare(b.id)
    )[0]
}

function selectReviewableConstrainedCandidate(
  completed: CandidateResult[]
) {
  const reviewable = completed.filter(
    (candidate) =>
      Boolean(normalizeSupportedEcgLayout(candidate.layout)) &&
      LEAD_ORDER.every((lead) =>
        candidateHasMinimumCoverage(candidate, lead, MIN_REVIEWABLE_LEAD_COVERAGE) &&
        candidateHasSemanticLeadIdentity(candidate, completed, lead)
      )
  )
  const corroborated = reviewable.filter(
    (candidate) =>
      candidate.sourceFidelity?.passed ||
      hasSupportedReviewLayoutConstraint(candidate) ||
      hasNativeGridLayoutCorroboration(candidate, completed) ||
      hasConservativeLayoutPeer(candidate, completed)
  )
  const conservative = corroborated.filter(isConservativeCandidate)
  if (conservative.length === 0) return undefined
  const peerCorroborated = new Set(
    conservative
      .filter((candidate) =>
        hasCompleteConservativeLayoutPeer(candidate, completed)
      )
      .map((candidate) => candidate.id)
  )
  // A native path can cover every sample while losing the order of steep
  // strokes inside one raster column. Keep it as source corroboration, but
  // prefer another eligible extraction with the same scorable-lead count.
  // This does not discard the native candidate when no alternative exists.
  const columnSamplingRisk = new Set(
    conservative
      .filter((candidate) =>
        LEAD_ORDER.some((lead) =>
          candidateHasNativeRasterColumnSamplingRisk(candidate, lead)
        )
      )
      .map((candidate) => candidate.id)
  )
  // This native method enforces strict source-ink continuity and rhythm
  // anchoring. Prefer its confirmed source time over agreement between
  // correlated model outputs. Other native modes use different fidelity gates.
  const strictSourceTiming = new Set(
    conservative
      .filter((candidate) =>
        candidate.parameters.vectorizer === "native-grid-path" &&
        candidate.qa?.passed === true &&
        candidate.sourceFidelity?.passed === true &&
        candidate.sourceFidelity.sourcePanelTimingDetected === true &&
        candidate.sourceFidelity.method ===
          "rhythm-anchored-connected-multievidence-native-path-v6"
      )
      .map((candidate) => candidate.id)
  )
  return [...conservative].sort(
    (a, b) =>
      candidateScorableLeadCount(b) - candidateScorableLeadCount(a) ||
      Number(columnSamplingRisk.has(a.id)) -
        Number(columnSamplingRisk.has(b.id)) ||
      candidateStructurallyCompleteLeadCount(b) -
        candidateStructurallyCompleteLeadCount(a) ||
      Number(strictSourceTiming.has(b.id)) -
        Number(strictSourceTiming.has(a.id)) ||
      Number(peerCorroborated.has(b.id)) -
        Number(peerCorroborated.has(a.id)) ||
      candidatePublicationRank(a) - candidatePublicationRank(b) ||
      a.id.localeCompare(b.id)
  )[0]
}

function selectPartialLeadCandidate(completed: CandidateResult[]) {
  const reviewable = completed.filter((candidate) => {
    const expectedLeads = expectedLayoutLeads(candidate.layout)
    return (
      isSupportedPartialLayout(candidate.layout) &&
      expectedLeads.length >= 3 &&
      expectedLeads.every((lead) =>
        candidateHasMinimumCoverage(
          candidate,
          lead,
          MIN_REVIEWABLE_LEAD_COVERAGE
        ) && candidateHasSemanticLeadIdentity(candidate, completed, lead)
      )
    )
  })
  const corroborated = reviewable.filter(
    (candidate) =>
      candidate.sourceFidelity?.passed ||
      hasConservativeLayoutPeer(candidate, completed)
  )
  const conservative = corroborated.filter(isConservativeCandidate)
  if (conservative.length === 0) return undefined
  const peerCorroborated = new Set(
    conservative
      .filter((candidate) =>
        hasCompleteConservativeLayoutPeer(candidate, completed)
      )
      .map((candidate) => candidate.id)
  )
  return [...conservative].sort(
    (a, b) =>
      expectedLayoutLeads(b.layout).length -
        expectedLayoutLeads(a.layout).length ||
      Number(peerCorroborated.has(b.id)) -
        Number(peerCorroborated.has(a.id)) ||
      candidateExpectedLeadCoverage(b) - candidateExpectedLeadCoverage(a) ||
      a.score - b.score ||
      a.id.localeCompare(b.id)
  )[0]
}

function isConservativeCandidate(candidate: CandidateResult) {
  return (
    candidate.parameters.labelThresh === undefined ||
    candidate.parameters.labelThresh >= 0.1
  )
}

function hasConservativeLayoutPeer(
  candidate: CandidateResult,
  completed: CandidateResult[]
) {
  if (!isConservativeCandidate(candidate) || !candidate.canonical) return false
  const layout = normalizeQaLayout(candidate.layout)
  if (!layout || !LAYOUT_COLUMNS[layout]) return false
  const expectedLeads = expectedLayoutLeads(candidate.layout)
  if (expectedLeads.length === 0) return false
  return completed.some(
    (peer) => {
      if (
        peer.id === candidate.id ||
        isDerivedCandidate(peer) ||
        !isConservativeCandidate(peer) ||
        !peer.canonical ||
        candidateCropKey(peer) !== candidateCropKey(candidate) ||
        normalizeQaLayout(peer.layout) !== layout ||
        !expectedLeads.every((lead) =>
          candidateHasMinimumCoverage(
            peer,
            lead,
            MIN_REVIEWABLE_LEAD_COVERAGE
          )
        )
      ) {
        return false
      }
      return expectedLeads.every(
        (lead) =>
          candidateLeadAlignmentRmse(candidate, peer, lead) <=
          DISAGREEMENT_THRESHOLD_UV
      )
    }
  )
}

function hasCompleteConservativeLayoutPeer(
  candidate: CandidateResult,
  completed: CandidateResult[]
) {
  const expectedLeads = expectedLayoutLeads(candidate.layout)
  return (
    expectedLeads.length > 0 &&
    expectedLeads.every((lead) =>
      candidateHasStructurallyCompleteLead(candidate, lead)
    ) &&
    hasConservativeLayoutPeer(candidate, completed)
  )
}

function candidateCropKey(candidate: CandidateResult) {
  const crop = candidate.parameters.cropBox
  return crop
    ? `${crop.left}:${crop.top}:${crop.right}:${crop.bottom}`
    : "full-source"
}

function expectedLayoutLeads(layout?: string) {
  const normalized = normalizeQaLayout(layout)
  if (!normalized) return []
  if (PARTIAL_LAYOUT_LEADS[normalized]) {
    return [...PARTIAL_LAYOUT_LEADS[normalized]]
  }
  return normalizeSupportedEcgLayout(layout) ? [...LEAD_ORDER] : []
}

function isSupportedPartialLayout(layout?: string) {
  const normalized = normalizeQaLayout(layout)
  return Boolean(normalized && PARTIAL_LAYOUT_LEADS[normalized])
}

function candidateExpectedLeadCoverage(candidate: CandidateResult) {
  const coverages = expectedLayoutLeads(candidate.layout).map((lead) => {
    const qa = candidate.qa?.leads[lead]
    return qa?.expectedSamples
      ? qa.finiteSamples / qa.expectedSamples
      : 0
  })
  return coverages.length > 0 ? Math.min(...coverages) : 0
}

function candidateHasMinimumCoverage(
  candidate: CandidateResult,
  lead: string,
  fraction: number
) {
  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = leadQa?.expectedSamples ?? 0
  return (
    expectedSamples > 0 &&
    (leadQa?.finiteSamples ?? 0) >= Math.ceil(expectedSamples * fraction)
  )
}

function candidateStructurallyCompleteLeadCount(candidate: CandidateResult) {
  return expectedLayoutLeads(candidate.layout).filter((lead) =>
    candidateHasStructurallyCompleteLead(candidate, lead)
  ).length
}

function hasSupportedReviewLayoutConstraint(candidate: CandidateResult) {
  const constraint = candidate.parameters.layoutConstraint
  const layoutMatchesConstraint =
    (constraint === "standard_6x2" ||
      constraint === "standard_6x2_with_r1_ignored" ||
      constraint === "standard_3x4" ||
      constraint === "standard_3x4_with_r1" ||
      constraint === "standard_3x4_with_r2" ||
      constraint === "standard_3x4_with_r3" ||
      constraint === "cabrera_12x1" ||
      constraint === "standard_12x1") &&
    candidate.layout === constraint
  if (!layoutMatchesConstraint) return false

  const fidelity = candidate.sourceFidelity
  if (
    candidate.parameters.vectorizer === "native-grid-path" &&
    fidelity &&
    !fidelity.passed
  ) {
    if (
      (fidelity.method === "row-local-sequential-label-validated-v2" ||
        fidelity.method === "row-local-sequential-label-validated-v3") &&
      fidelity.leadLabelValidation?.passed === true &&
      fidelity.leadLabelValidation.order === "standard" &&
      fidelity.leadOrderValidation?.passed === true &&
      fidelity.leadOrderValidation.selectedOrder === "standard"
    ) {
      const leadMetrics = Object.values(fidelity.leadMetrics)
      const weakLeads = leadMetrics.filter(
        (lead) => lead.evidenceMedian < 0.5
      )
      const strongLeads = leadMetrics.filter(
        (lead) => lead.evidenceMedian >= 0.5
      )
      return (
        fidelity.layoutConfidence >= 0.8 &&
        fidelity.evidenceMedian >= 0.9 &&
        fidelity.minimumCoverage >= 0.85 &&
        (fidelity.minimumHomeRowFraction ?? 0) >= 0.75 &&
        (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <=
          (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) &&
        weakLeads.length === 1 &&
        weakLeads[0].evidenceMedian >= 0.1 &&
        (weakLeads[0].homeRowFraction ?? 0) >= 0.9 &&
        weakLeads[0].p95NativeJumpPixels <= 10 &&
        (weakLeads[0].unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <=
          1 &&
        strongLeads.length === LEAD_ORDER.length - 1 &&
        strongLeads.every(
          (lead) =>
            lead.evidenceMedian >= 0.9 &&
            lead.evidenceP10 >= 0.6 &&
            (lead.homeRowFraction ?? 1) >= 0.8
        )
      )
    }
    if (
      candidate.layout === "standard_3x4_with_r1" &&
      fidelity.method.startsWith("rhythm-anchored-connected-") &&
      candidate.qa?.passed === true &&
      fidelity.layoutConfidence >= 0.9 &&
      fidelity.evidenceMedian >= 0.95 &&
      fidelity.minimumCoverage >= 0.9 &&
      (fidelity.minimumHomeRowFraction ?? 0) >= 0.95 &&
      (fidelity.rhythmAnchorCount ?? 0) >= 6 &&
      fidelity.rhythmTracePassed === true &&
      (fidelity.unsafeExcursionCount ?? 0) === 0 &&
      (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <=
        (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) &&
      Object.values(fidelity.leadMetrics).every(
        (lead) =>
          lead.evidenceMedian >= 0.95 &&
          (lead.homeRowFraction ?? 0) >= 0.95 &&
          (lead.unsafeExcursionCount ?? 0) === 0
      )
    ) {
      return true
    }
    return (
      fidelity.layoutConfidence >= MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE &&
      fidelity.evidenceMedian >= MIN_NATIVE_REVIEW_EVIDENCE_MEDIAN &&
      fidelity.evidenceP10 >= MIN_NATIVE_REVIEW_EVIDENCE_P10 &&
      fidelity.minimumCoverage >= MIN_REVIEWABLE_LEAD_COVERAGE &&
      (fidelity.minimumHomeRowFraction ?? 1) >= 0.55
    )
  }
  return true
}

function hasNativeGridLayoutCorroboration(
  candidate: CandidateResult,
  completed: CandidateResult[]
) {
  if (!candidate.layout || !normalizeSupportedEcgLayout(candidate.layout)) {
    return false
  }

  const minimumReviewableLeads = Math.ceil(
    LEAD_ORDER.length * MIN_REVIEW_LAYOUT_LEAD_FRACTION
  )
  return completed.some((peer) => {
    const sourceFidelity = peer.sourceFidelity
    return (
      peer.id !== candidate.id &&
      peer.parameters.vectorizer === "native-grid-path" &&
      peer.parameters.layoutConstraint === peer.layout &&
      peer.layout === candidate.layout &&
      Boolean(sourceFidelity) &&
      (sourceFidelity?.layoutConfidence ?? 0) >=
        MIN_REVIEW_LAYOUT_CONFIDENCE &&
      LEAD_ORDER.filter((lead) => candidateHasReviewableLead(peer, lead))
        .length >= minimumReviewableLeads
    )
  })
}

function candidateHasReviewableLead(
  candidate: CandidateResult,
  lead: string
) {
  const leadQa = candidate.qa?.leads[lead]
  const expectedSamples = leadQa?.expectedSamples ?? 0
  return (
    expectedSamples > 0 &&
    (leadQa?.finiteSamples ?? 0) >=
      Math.ceil(expectedSamples * MIN_REVIEWABLE_LEAD_COVERAGE) &&
    (leadQa?.outsideSegmentSamples ?? 0) === 0
  )
}

function candidateHasAllScorableLeads(candidate: CandidateResult) {
  return LEAD_ORDER.every((lead) => candidateHasScorableLead(candidate, lead))
}

function minimumScorableLeadSamples(expectedSamples: number) {
  return Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_SCORABLE_LEAD_COVERAGE)
    )
  )
}

function candidateMissingSamples(candidate: CandidateResult) {
  return Object.values(candidate.qa?.leads ?? {}).reduce(
    (total, lead) => total + lead.missingSamples,
    0
  )
}

function candidateErrorCount(candidate: CandidateResult) {
  return (
    candidate.qa?.warnings.filter((warning) => warning.severity === "error")
      .length ?? Number.POSITIVE_INFINITY
  )
}

function estimateEffectiveSampleRateHz(
  preprocessing: PreprocessingReport,
  resampleSize: number
) {
  const { width, height } = preprocessing.source
  const landscapeWidth = Math.min(Math.max(width, height), resampleSize)
  return Math.min(
    SAMPLE_RATE_HZ,
    landscapeWidth / PAGE_DURATION_SECONDS
  )
}

function contiguousGaps(values: boolean[]) {
  const gaps: { start: number; end: number; length: number }[] = []
  let start: number | null = null

  values.forEach((finite, index) => {
    if (!finite && start === null) {
      start = index
    }

    if ((finite || index === values.length - 1) && start !== null) {
      const end = finite ? index : index + 1
      gaps.push({ start, end, length: end - start })
      start = null
    }
  })

  return gaps
}

async function readCanonicalCsv(filePath: string): Promise<CanonicalCsv> {
  const text = await fs.readFile(filePath, "utf8")
  const lines = text.trim().split(/\r?\n/)
  const leads = lines[0]?.split(",") ?? []

  if (leads.length === 0) {
    throw new Error("Canonical CSV has no header.")
  }

  const rows = lines.slice(1).map((line) =>
    line.split(",").map((cell) => {
      return parseCanonicalCell(cell)
    })
  )

  return { leads, rows }
}

function parseCanonicalCell(cell: string) {
  if (cell.trim() === "") return Number.NaN
  const value = Number(cell)
  return Number.isFinite(value) ? value : Number.NaN
}

async function writeCanonicalCsv(canonical: CanonicalCsv, outputPath: string) {
  const lines = [canonical.leads.join(",")]
  for (const row of canonical.rows) {
    lines.push(
      row.map((value) => (Number.isFinite(value) ? String(value) : "")).join(",")
    )
  }
  await fs.writeFile(outputPath, `${lines.join("\n")}\n`, "utf8")
}

async function readDigitizerMetadata(filePath: string) {
  const text = await fs.readFile(filePath, "utf8")
  const [headerLine, dataLine] = text.trim().split(/\r?\n/)
  const headers = headerLine.split(",")
  const data = dataLine.split(",")
  const record = Object.fromEntries(headers.map((header, index) => [header, data[index]]))
  const layoutCost = Number(record.matching_cost)

  return {
    layout: record.lead_layout || undefined,
    layoutCost: Number.isFinite(layoutCost) ? layoutCost : undefined,
  }
}

async function writePublishedDigitizerMetadata(
  selected: CandidateResult,
  outputPath: string
) {
  if (!selected.metadataPath) {
    throw new Error("The selected candidate is missing digitizer metadata.")
  }
  if (!selected.parameters.geometryConfirmedLayout || !selected.layout) {
    await fs.copyFile(selected.metadataPath, outputPath)
    return
  }

  const text = await fs.readFile(selected.metadataPath, "utf8")
  const [headerLine, dataLine] = text.trim().split(/\r?\n/)
  const headers = headerLine.split(",")
  const data = dataLine.split(",")
  const layoutIndex = headers.indexOf("lead_layout")
  const costIndex = headers.indexOf("matching_cost")
  if (layoutIndex === -1 || costIndex === -1) {
    throw new Error("Digitizer metadata is missing layout fields.")
  }
  data[layoutIndex] = selected.layout
  data[costIndex] = String(selected.layoutCost ?? 1)
  await fs.writeFile(
    outputPath,
    `${headers.join(",")}\n${data.join(",")}\n`,
    "utf8"
  )
}

async function writeCompactSegmentsCsv(
  canonicalPath: string,
  outputPath: string,
  layout?: string
) {
  const canonical = await readCanonicalCsv(canonicalPath)
  const compactColumns = LEAD_ORDER.map((lead) => {
    if (
      lead === "II" &&
      layout?.toLowerCase().includes("with_r1")
    ) {
      const leadIndex = canonical.leads.indexOf(lead)
      if (leadIndex !== -1) {
        const fullWidth = canonical.rows.map((row) => row[leadIndex])
        const normalizedLayout = normalizeQaLayout(layout)
        const layoutColumns = normalizedLayout
          ? LAYOUT_COLUMNS[normalizedLayout]
          : undefined
        const columnCount = layoutColumns
          ? Math.max(...Object.values(layoutColumns)) + 1
          : 1
        const segmentSamples = Math.floor(
          canonical.rows.length / columnCount
        )
        if (
          fullWidth
            .slice(segmentSamples)
            .some((value) => Number.isFinite(value))
        ) {
          return fullWidth
        }
      }
    }
    const segment = canonicalLeadSegment(canonical, layout, lead)
    if (segment) return segment.values

    const index = canonical.leads.indexOf(lead)
    if (index === -1) return []
    return canonical.rows.map((row) => row[index])
  })
  const maxRows = compactColumns.reduce(
    (max, column) => Math.max(max, column.length),
    0
  )
  const rows = [`sample,t_s_at_500hz,${LEAD_ORDER.join(",")}`]

  for (let sample = 0; sample < maxRows; sample += 1) {
    const values = compactColumns.map((column) =>
      Number.isFinite(column[sample]) ? String(column[sample]) : ""
    )
    rows.push(`${sample},${sample / SAMPLE_RATE_HZ},${values.join(",")}`)
  }

  await fs.writeFile(outputPath, `${rows.join("\n")}\n`, "utf8")
}

function assertProvisionalLayoutHint(candidate: DigitizerCandidateConfig, provisionalOperation: boolean) {
  if (candidate.provisionalSourceInk && (!candidate.provisionalLayoutHint || candidate.darkInkEnhancement)) {
    throw new EvidenceContractError("invalid_provisional_source_ink", "Source contrast tracing requires the explicit provisional layout fallback.")
  }
  if (!candidate.provisionalLayoutHint) return
  if (!provisionalOperation || candidate.layoutConstraint !== "standard_3x4_with_r1" ||
      candidate.selectionEligible !== false || candidate.rotateOnResample !== false ||
      candidate.vectorizer !== "probability-centroid" || candidate.resampleSize !== 1500 ||
      candidate.cropBox || candidate.geometryConfirmedLayout || candidate.semanticLeadIdentityConfirmed) {
    throw new EvidenceContractError("invalid_provisional_layout_hint", "An unverified layout hypothesis requires an explicit provisional trace operation.")
  }
}

function openEcgConfig({
  inputDir,
  outputDir,
  resampleSize,
  labelThresh,
  vectorizer,
  device,
  rotateOnResample,
  darkInkEnhancement,
  darkInkSupportRadius,
  gainMmPerMv,
  layoutConstraint,
  provisionalLayoutHint,
  provisionalSourceInk,
  featureCachePath,
  decoderCoordinatePath,
  panelObservationPath,
  sourceRhythmContextPath,
}: {
  inputDir: string
  outputDir: string
  resampleSize: number
  labelThresh?: number
  vectorizer: DigitizerVectorizer
  device: DigitizerComputeDevice
  rotateOnResample?: boolean
  darkInkEnhancement?: boolean
  darkInkSupportRadius?: number
  gainMmPerMv?: number
  layoutConstraint?: string
  provisionalLayoutHint?: boolean
  provisionalSourceInk?: boolean
  featureCachePath?: string
  decoderCoordinatePath?: string
  panelObservationPath?: string
  sourceRhythmContextPath?: string
}) {
  if (gainMmPerMv !== undefined && ![5, 10, 20].includes(gainMmPerMv)) {
    throw new EvidenceContractError("unsupported_neural_gain", "Neural extraction requires a supported physical gain.")
  }
  if (provisionalSourceInk && (!provisionalLayoutHint || layoutConstraint !== "standard_3x4_with_r1" ||
      vectorizer !== "probability-centroid" || resampleSize !== 1500 || rotateOnResample !== false || darkInkEnhancement)) {
    throw new EvidenceContractError("invalid_provisional_source_ink", "Source contrast tracing requires the explicit provisional r1 fallback.")
  }
  const signalExtractorKwargs = provisionalSourceInk
    ? `\n          label_thresh: ${labelThresh ?? .1}\n          threshold_line_in_mask: 0.95`
    : typeof labelThresh === "number"
      ? `\n          label_thresh: ${labelThresh}`
      : " {}"
  const isConstrainedSixRowPanel =
    layoutConstraint?.includes("_6x1_") ?? false
  const signalExtractorClass = isConstrainedSixRowPanel
    ? vectorizer === "dynamic-path"
      ? "ecg_pipeline.fixed_row_signal_extractor.FixedRowPathSignalExtractor"
      : "ecg_pipeline.fixed_row_signal_extractor.FixedRowCentroidSignalExtractor"
    : vectorizer === "dynamic-path"
      ? "ecg_pipeline.reliable_signal_extractor.ReliableSignalExtractor"
      : "src.model.signal_extractor.SignalExtractor"

  const inferenceWrapperClass =
    "ecg_pipeline.fidelity_inference_wrapper.FidelityInferenceWrapper"
  const fidelityKwargs = darkInkEnhancement
    ? isConstrainedSixRowPanel
      ? `
    dark_ink_threshold: 0.35
    dark_ink_strength: 0.75
    dark_ink_support_radius: ${darkInkSupportRadius ?? 128}`
      : `
    dark_ink_strength: 0.5
    dark_ink_support_radius: ${darkInkSupportRadius ?? 48}`
    : `
    dark_ink_strength: 0.0`
  const forcedLayoutKwarg =
    (darkInkEnhancement || provisionalLayoutHint) && layoutConstraint
      ? `\n    forced_layout_substring: ${JSON.stringify(layoutConstraint)}`
      : ""
  const provisionalSourceInkKwarg = provisionalSourceInk
    ? "\n    provisional_source_ink: true" : ""
  const leadLabelThresholdKwarg =
    darkInkEnhancement && isConstrainedSixRowPanel
      ? "\n    lead_label_threshold: 0.5"
      : ""
  const featureCacheKwarg = featureCachePath
    ? `\n    feature_cache_path: ${JSON.stringify(featureCachePath)}`
    : ""
  if (decoderCoordinatePath && !canCaptureDecoderCoordinates({ vectorizer, layoutConstraint })) {
    throw new EvidenceContractError("unsupported_decoder_capture", "Coordinate capture requires a supported full-page dynamic-path layout.")
  }
  const coordinateKwarg = decoderCoordinatePath
    ? `\n    decoder_coordinate_path: ${JSON.stringify(decoderCoordinatePath)}` : ""
  if (panelObservationPath && (vectorizer !== "probability-centroid" || decoderCoordinatePath)) {
    throw new EvidenceContractError("unsupported_numeric_panel_observation", "Numeric panel observation is separate from coordinate capture.")
  }
  const panelObservationKwarg = panelObservationPath
    ? `\n    decoder_panel_observation_path: ${JSON.stringify(panelObservationPath)}` : ""
  if (sourceRhythmContextPath && !decoderCoordinatePath) {
    throw new EvidenceContractError("missing_rhythm_coordinate_capture", "Source rhythm assignment requires coordinate capture.")
  }
  const rhythmKwarg = sourceRhythmContextPath
    ? `\n    source_rhythm_context_path: ${JSON.stringify(sourceRhythmContextPath)}` : ""
  const gainKwarg = gainMmPerMv !== undefined && gainMmPerMv !== 10
    ? `\n    gain_mm_per_mv: ${gainMmPerMv}`
    : ""

  return `MODEL:
  class_path: '${inferenceWrapperClass}'
  KWARGS:
    config:
      SIGNAL_EXTRACTOR:
        class_path: '${signalExtractorClass}'
        KWARGS:${signalExtractorKwargs}

      PERSPECTIVE_DETECTOR:
        class_path: 'src.model.perspective_detector.PerspectiveDetector'
        KWARGS:
          num_thetas: 250

      DEWARPER:
        class_path: 'src.model.dewarper.Dewarper'
        KWARGS:
          abs_peak_threshold: 0.1

      SEGMENTATION_MODEL:
        class_path: 'src.model.unet.UNet'
        weight_path: './weights/unet_weights_07072025.pt'
        KWARGS:
          num_in_channels: 3
          num_out_channels: 4
          dims: [32, 64, 128, 256, 320, 320, 320, 320]
          depth: 2

      CROPPER:
        class_path: 'src.model.cropper.Cropper'
        KWARGS:
          granularity: 80
          percentiles: [0.02, 0.98]
          alpha: 0.85

      PIXEL_SIZE_FINDER:
        class_path: 'src.model.pixel_size_finder.PixelSizeFinder'
        KWARGS:
          min_number_of_grid_lines: 30
          max_number_of_grid_lines: 70
          lower_grid_line_factor: 0.3

      LAYOUT_IDENTIFIER:
        class_path: '${provisionalLayoutHint ? "ecg_pipeline.provisional_layout_identifier.ProvisionalLayoutLeadIdentifier" : "src.model.lead_identifier.LeadIdentifier"}'
        config_path: ${JSON.stringify(
          layoutConfigPathForConstraint(layoutConstraint)
        )}
        unet_config_path: 'src/config/lead_name_unet.yml'
        unet_weight_path: './weights/lead_name_unet_weights_07072025.pt'
        KWARGS:
          debug: false
          device: '${device}'
          possibly_flipped: false

    device: '${device}'
    resample_size: ${resampleSize}
    rotate_on_resample: ${rotateOnResample !== false}
    enable_timing: false
    apply_dewarping: false
    ${fidelityKwargs}${forcedLayoutKwarg}${provisionalSourceInkKwarg}${leadLabelThresholdKwarg}${featureCacheKwarg}${gainKwarg}${coordinateKwarg}${panelObservationKwarg}${rhythmKwarg}

DATA:
  images_path: ${JSON.stringify(inputDir)}
  image_extensions: [${DIRECT_DIGITIZER_EXTENSIONS.map((extension) => JSON.stringify(extension)).join(", ")}]
  output_path: ${JSON.stringify(outputDir)}
  save_mode: 'all'
  layout_should_include_substring: ${
    layoutConstraint ? JSON.stringify(layoutConstraint) : "null"
  }
  clear_output_dir_if_exists: true
`
}

function layoutConfigPathForConstraint(layoutConstraint?: string) {
  if (!layoutConstraint) return "src/config/lead_layouts_all.yml"
  if (layoutConstraint === "standard_3x4") {
    return STANDARD_3X4_LAYOUT_CONFIG_PATH
  }
  if (layoutConstraint === "standard_3x4_with_r1") {
    return STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH
  }
  if (layoutConstraint === "standard_6x2") {
    return STANDARD_6X2_LAYOUT_CONFIG_PATH
  }
  if (layoutConstraint === "standard_6x2_with_r1_ignored") {
    return STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH
  }
  if (layoutConstraint === "standard_12x1") {
    return STANDARD_12X1_LAYOUT_CONFIG_PATH
  }
  return RELIABLE_LAYOUT_CONFIG_PATH
}

function parametersForCandidate(candidate: DigitizerCandidateConfig) {
  return {
    kind: candidateKind(candidate),
    capabilities: candidateCapabilities(candidate),
    resampleSize: candidate.resampleSize,
    ...(candidate.rotateOnResample !== undefined ? { rotateOnResample: candidate.rotateOnResample } : {}),
    ...(candidate.provisionalLayoutHint ? { provisionalLayoutHint: true } : {}),
    ...(candidate.provisionalSourceInk ? { provisionalSourceInk: true } : {}),
    ...(candidate.gainMmPerMv !== undefined ? { gainMmPerMv: candidate.gainMmPerMv } : {}),
    ...(candidate.upscaleToMaxDimension
      ? { upscaleToMaxDimension: candidate.upscaleToMaxDimension }
      : {}),
    ...(candidate.darkInkEnhancement ? { darkInkEnhancement: true } : {}),
    ...(candidate.darkInkSupportRadius
      ? { darkInkSupportRadius: candidate.darkInkSupportRadius }
      : {}),
    ...(typeof candidate.labelThresh === "number"
      ? { labelThresh: candidate.labelThresh }
      : {}),
    ...(candidate.layoutConstraint
      ? { layoutConstraint: candidate.layoutConstraint }
      : {}),
    ...(candidate.geometryConfirmedLayout
      ? { geometryConfirmedLayout: true }
      : {}),
    ...(typeof candidate.geometryLayoutConfidence === "number"
      ? { geometryLayoutConfidence: candidate.geometryLayoutConfidence }
      : {}),
    ...(candidate.semanticLeadIdentityConfirmed
      ? { semanticLeadIdentityConfirmed: true }
      : {}),
    ...(candidate.semanticLeadIdentityMethod
      ? { semanticLeadIdentityMethod: candidate.semanticLeadIdentityMethod }
      : {}),
    ...(candidate.semanticLeadIdentityOrder
      ? { semanticLeadIdentityOrder: candidate.semanticLeadIdentityOrder }
      : {}),
    ...(candidate.semanticLeadIdentityLayout
      ? { semanticLeadIdentityLayout: candidate.semanticLeadIdentityLayout }
      : {}),
    ...(typeof candidate.adaptivePreprocessingEligible === "boolean"
      ? {
          adaptivePreprocessingEligible:
            candidate.adaptivePreprocessingEligible,
        }
      : {}),
    ...(typeof candidate.artifactPreprocessingEligible === "boolean"
      ? {
          artifactPreprocessingEligible:
            candidate.artifactPreprocessingEligible,
        }
      : {}),
    ...(typeof candidate.maximumLayoutCost === "number"
      ? { maximumLayoutCost: candidate.maximumLayoutCost }
      : {}),
    ...(candidate.cropBox ? { cropBox: candidate.cropBox } : {}),
    ...(typeof candidate.selectionEligible === "boolean"
      ? { selectionEligible: candidate.selectionEligible }
      : {}),
    inputVariant: candidate.inputVariant,
    vectorizer: candidate.vectorizer,
    device: candidate.device,
    ...(candidate.planningPhase
      ? { planningPhase: candidate.planningPhase }
      : {}),
    ...(candidate.scheduleReason
      ? { scheduleReason: candidate.scheduleReason }
      : {}),
  }
}

function selectDigitizerDevice(
  configuredValue: string | undefined,
  mpsAvailable: boolean
): DigitizerComputeDevice {
  const preference = configuredValue?.trim().toLowerCase() || "auto"
  if (!["auto", "cpu", "mps"].includes(preference)) {
    throw new Error(
      "ECG_DIGITIZER_DEVICE must be one of auto, cpu, or mps."
    )
  }
  if (preference === "cpu") return "cpu"
  if (preference === "mps" && !mpsAvailable) {
    throw new Error(
      "ECG_DIGITIZER_DEVICE=mps was requested, but this PyTorch runtime does not expose an available MPS backend."
    )
  }
  return mpsAvailable ? "mps" : "cpu"
}

async function resolveDigitizerDevice(): Promise<DigitizerComputeDevice> {
  const configuredValue = process.env.ECG_DIGITIZER_DEVICE
  const preference = configuredValue?.trim().toLowerCase() || "auto"
  if (preference === "cpu") return "cpu"
  if (!["auto", "mps"].includes(preference)) {
    return selectDigitizerDevice(configuredValue, false)
  }

  try {
    const { stdout } = await execFileAsync(
      openEcgPythonPath(),
      [
        "-c",
        "import torch; print('1' if torch.backends.mps.is_available() else '0')",
      ],
      {
        cwd: openEcgDirPath(),
        env: subprocessEnvironment(),
        maxBuffer: 1024 * 1024,
        timeout: 15_000,
      }
    )
    return selectDigitizerDevice(configuredValue, stdout.trim() === "1")
  } catch (error) {
    if (preference === "mps") {
      throw new Error(
        `MPS availability probe failed: ${
          error instanceof Error ? error.message : "unknown error"
        }`
      )
    }
    return "cpu"
  }
}

function safeOutputStem(stem: string) {
  return stem.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "ecg-upload"
}

function openEcgDirPath() {
  return path.resolve(
    /* turbopackIgnore: true */ RESOURCE_ROOT,
    process.env.OPEN_ECG_DIGITIZER_DIR ??
      [".external", "open-ecg-digitizer"].join(path.sep)
  )
}

function openEcgPythonPath() {
  return path.join(openEcgDirPath(), ".venv", "bin", "python")
}

function publicCandidate(candidate: CandidateResult): DigitizerCandidateSummary {
  return {
    id: candidate.id,
    label: candidate.label,
    localPath: candidate.localPath,
    workingFilesRetained: true,
    leadSources: candidate.leadSources,
    intervalLineage: candidate.intervalLineage,
    leadCorroborators: candidate.leadCorroborators,
    status: candidate.status,
    parameters: candidate.parameters,
    layout: candidate.layout,
    layoutCost: candidate.layoutCost,
    effectiveSampleRateHz: candidate.effectiveSampleRateHz,
    panelTimingCorrections: candidate.panelTimingCorrections,
    sourceFidelity: candidate.sourceFidelity,
    runtimeMs: candidate.runtimeMs,
    score: candidate.score,
    scoreBreakdown: candidate.scoreBreakdown,
    featureCacheHit: candidate.featureCacheHit,
    qa: candidate.qa,
    message: candidate.message,
  }
}

async function assetFromAbsolutePath(
  label: string,
  absolutePath: string,
  sourceSha256: string
): Promise<RunAsset> {
  const bytes = await fs.readFile(absolutePath)

  return {
    label,
    path: relativePath(absolutePath),
    mimeType: contentTypeForPath(absolutePath),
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

function contentTypeForPath(filePath: string) {
  const ext = path.extname(filePath).toLowerCase()

  if (ext === ".png") return "image/png"
  if (ext === ".jpg" || ext === ".jpeg") return "image/jpeg"
  if (ext === ".webp") return "image/webp"
  if (ext === ".tif" || ext === ".tiff") return "image/tiff"
  if (ext === ".csv") return "text/csv; charset=utf-8"
  if (ext === ".zip") return "application/zip"
  if (ext === ".json") return "application/json; charset=utf-8"

  return "application/octet-stream"
}

function runDirectory(id: string) {
  if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
    throw new Error("Invalid run id")
  }

  return path.join(
    /* turbopackIgnore: true */ ROOT_DIR,
    "storage",
    "runs",
    id
  )
}

function resolveWorkspacePath(relativeFilePath: string) {
  const absolutePath = path.resolve(
    /* turbopackIgnore: true */ ROOT_DIR,
    relativeFilePath
  )

  if (absolutePath !== ROOT_DIR && !absolutePath.startsWith(`${ROOT_DIR}${path.sep}`)) {
    throw new Error("Path escapes workspace")
  }

  return absolutePath
}

function relativePath(absolutePath: string) {
  return path.relative(ROOT_DIR, absolutePath).split(path.sep).join("/")
}

export const digitizerTestUtils = {
  executePipelineModule,
  runNativeGridCandidate,
  diagnosticAssetLabel,
  SelectionEvidenceRecorder,
  buildLeadFusionCandidate,
  buildPipelineEvidence,
  boundedSubprocessFailureDetail,
  subprocessEnvironment,
  AsyncSemaphore,
  alignSeries,
  annotationRangesByLead,
  assetsWithoutQuantitativeOutputs,
  attachSemanticLeadEvidence,
  buildUncertaintyRows,
  buildSelectedSegmentDescriptors,
  candidateHasSourceGridTiming,
  candidateHasTrustedSourceGridTiming,
  candidateHasPixelAnnotationExclusion,
  publishWithAnnotationEvidence,
  candidateEligibleForSelection,
  candidatePublicationRank,
  hasLowResolutionNativeTraceCorroboration,
  selectAdaptivePreprocessedCandidate,
  candidateHasAllScorableLeads,
  candidateHasAllTrustedLeads,
  candidateHasCorroboratedFullWidthRhythmLead,
  candidateHasPublishableLead,
  candidateHasExplicitSemanticLayoutEvidence,
  exportedLeadIdentity,
  candidateInheritsProvisionalGeometryLeadIdentity,
  candidateHasProvisionalLayoutLeadIdentity,
  candidateHasNativeRasterColumnSamplingRisk,
  candidateHasSemanticLeadIdentity,
  candidateHasSourceVerifiedBoundaryLead,
  candidateHasValidatedBoundaryLayout,
  candidateHasStructurallyCompleteLead,
  candidateHasTrustedLead,
  candidatePathsAreIndependent,
  canonicalLeadSegment,
  combineSixByTwoPanelCanonicals,
  combineStackedPanelCanonicals,
  deterministicCropProposals,
  evaluateQa,
  estimateEffectiveSampleRateHz,
  fuseLeadCandidates,
  fusionDisagreementPenalty,
  geometryRasterDimensions,
  largestCompatibleCandidateGroup,
  layoutConfigPathForConstraint,
  labelConfirmedRetryLayouts: LABEL_CONFIRMED_RETRY_LAYOUTS,
  mpsConfirmationAssignments,
  normalizeCanonicalPanelTiming,
  nativeCanonicalRequiresBoundarySuppression,
  openEcgConfig,
  assertProvisionalLayoutHint,
  neuralFeatureCacheDigest,
  parametersForCandidate,
  prepareCandidateInput,
  parseCanonicalCell,
  repairShortPeerSupportedGaps,
  sanitizeCanonicalForLayout,
  selectLeadSourceCandidate,
  selectReviewableConstrainedCandidate,
  selectPartialLeadCandidate,
  suppressConstrainedPanelBoundaries,
  suppressFullWidthPanelBoundaries,
  validatedCalibration,
  suppressNearFlatLeads,
  selectDigitizerDevice,
  selectSafestCandidate,
  stabilityCandidateConfig,
  stabilityRequiredForPublicationOutcome,
  suppressAnnotatedSamples,
}
