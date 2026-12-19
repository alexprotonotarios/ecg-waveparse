var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));

// packages/runtime/runner.ts
var import_node_fs12 = require("node:fs");
var import_node_path11 = __toESM(require("node:path"));
var import_node_crypto12 = require("node:crypto");

// src/lib/digitizer.ts
var import_node_child_process6 = require("node:child_process");
var import_node_crypto10 = require("node:crypto");
var import_node_fs9 = require("node:fs");
var import_node_path8 = __toESM(require("node:path"));

// src/lib/digitizer/physical-contracts.ts
var EvidenceContractError = class extends Error {
  constructor(issue, message) {
    super(message);
    this.issue = issue;
    this.code = "invalid_evidence_contract";
    this.name = "EvidenceContractError";
  }
};
function positivePhysicalValue(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}
function unitFraction(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}
function nonnegativePhysicalValue(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}
function invertibleTransform(matrix) {
  if (matrix.length !== 3 || matrix.some((row) => row.length !== 3 || !row.every(Number.isFinite))) return false;
  const normalized = matrix.map((row) => {
    const scale = Math.max(...row.map(Math.abs));
    return row.map((value) => value / scale);
  });
  const [a, b, c] = normalized;
  const determinant = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  return Number.isFinite(determinant) && Math.abs(determinant) > Number.EPSILON;
}
function sourceTimingEvidenceState(inference) {
  if (!inference) return "not_applicable";
  return inference.quantitativeCalibrationConfirmed === true ? "verified" : "unresolved";
}

// src/lib/digitizer/calibration-settings.ts
var fail = () => {
  throw new EvidenceContractError("invalid_calibration_reconciliation", "Printed calibration evidence is malformed or disagrees with its physical-unit decision.");
};
function record(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail();
  return value;
}
var finite = (value) => typeof value === "number" && Number.isFinite(value);
function validateSpeedResolution(calibration, values) {
  const resolution = record(calibration.speedResolution);
  const previous = record(resolution.previousInference);
  const rows = calibration.rowPixelsPerMmX;
  const evidence = record(calibration.horizontalScaleEvidence);
  const gain = calibration.gainMmPerMv;
  if (resolution.version !== 1 || resolution.method !== "printed-speed-with-row-grid-v1" || calibration.method !== resolution.method || previous.method !== "grid-period-plus-rectangular-pulse-v1" || previous.paperSpeedMmPerSecond !== 25 || previous.assumedPulseDurationSeconds !== 0.2 || resolution.printedSpeedMmPerSecond !== 50 || calibration.paperSpeedMmPerSecond !== 50 || calibration.detected !== true || calibration.gridScaleDetected !== true || calibration.gridScaleAmbiguous !== false || calibration.gridScaleMmX !== 1 || calibration.gridScaleMmY !== 1 || values.speed.size !== 1 || !values.speed.has(50) || !finite(gain) || ![5, 10, 20].includes(gain) || values.gain.size !== 1 || !values.gain.has(gain) || !finite(calibration.confidence) || calibration.confidence < 0.35 || calibration.confidence > 1 || !Array.isArray(rows) || ![6, 12].includes(rows.length) || !rows.every((v) => finite(v) && v >= 1 && v <= 40)) fail();
  const ordered = rows.slice().sort((a, b) => a - b);
  const center = (ordered[Math.floor((ordered.length - 1) / 2)] + ordered[Math.floor(ordered.length / 2)]) / 2;
  const spread2 = (ordered.at(-1) - ordered[0]) / center;
  const x = calibration.pixelsPerMmX, y = calibration.pixelsPerMmY, prior = evidence.priorPixelsPerMmX;
  const gx = calibration.gridSpacingXPixels, gy = calibration.gridSpacingYPixels;
  const measuredGain = calibration.measuredGainMmPerMv, width = calibration.pulseWidthMm;
  if (evidence.version !== 1 || evidence.method !== "consistent-row-grid-median-v1" || evidence.rowCount !== ordered.length || !finite(evidence.relativeRange) || Math.abs(evidence.relativeRange - spread2) > 1e-9 || spread2 > 0.02 || !finite(prior) || prior <= 0 || Math.abs(center - prior) / Math.max(center, prior) > 0.15 || !finite(x) || Math.abs(x - center) > 1e-9 || !finite(y) || y <= 0 || Math.abs(x - y) / Math.max(x, y) > 0.05 || !finite(gx) || Math.abs(gx - x) / x > 0.05 || !finite(gy) || Math.abs(gy - y) / y > 0.05 || !finite(measuredGain) || Math.abs(measuredGain - Number(gain)) / Number(gain) > 0.1 || !finite(width) || width < 4.5 || width > 5.5 || !finite(resolution.derivedPulseDurationSeconds) || Math.abs(resolution.derivedPulseDurationSeconds - width / 50) > 1e-12) fail();
}
function validatePrintedCalibration(calibration) {
  if (calibration.printedSettings === void 0 && calibration.reconciliation === void 0 && calibration.speedResolution === void 0 && calibration.method !== "printed-speed-with-row-grid-v1") return;
  const printed = record(calibration.printedSettings), reconciliation = record(calibration.reconciliation);
  const size2 = record(printed.sourceSize), values = record(printed.values);
  if (printed.version !== 1 || printed.method !== "local-setting-token-ocr-v1" || printed.coordinateSpace !== "original" || printed.confidenceMinimum !== 0.85 || !finite(size2.width) || !Number.isInteger(size2.width) || size2.width <= 0 || !finite(size2.height) || !Number.isInteger(size2.height) || size2.height <= 0 || printed.sourceSha256 !== void 0 && (typeof printed.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(printed.sourceSha256)) || !Array.isArray(printed.observations)) fail();
  const derived = { speed: /* @__PURE__ */ new Set(), gain: /* @__PURE__ */ new Set() };
  for (const raw of printed.observations) {
    const observation = record(raw), box = record(observation.sourceBox);
    if (observation.kind !== "speed" && observation.kind !== "gain" || !finite(observation.value) || !unitFraction(observation.confidence) || observation.confidence < 0.85 || observation.units !== (observation.kind === "speed" ? "mm/s" : "mm/mV") || ![box.left, box.top, box.right, box.bottom].every(finite) || Number(box.left) < 0 || Number(box.top) < 0 || Number(box.right) > Number(size2.width) || Number(box.bottom) > Number(size2.height) || Number(box.right) <= Number(box.left) || Number(box.bottom) <= Number(box.top)) fail();
    derived[observation.kind].add(observation.value);
  }
  for (const kind of ["speed", "gain"]) {
    if (!Array.isArray(values[kind]) || !values[kind].every(finite) || JSON.stringify(values[kind]) !== JSON.stringify([...derived[kind]].sort((a, b) => a - b))) fail();
  }
  const conflict = derived.speed.size > 1 || derived.gain.size > 1;
  const printedState = conflict ? "conflict" : derived.speed.size || derived.gain.size ? "recognized" : "unresolved";
  if (printed.state !== printedState) fail();
  const resolvedSpeed = calibration.speedResolution !== void 0;
  if (resolvedSpeed) validateSpeedResolution(calibration, derived);
  else if (calibration.method === "printed-speed-with-row-grid-v1") fail();
  const reasons = conflict ? ["conflicting-printed-settings"] : [];
  const unsupported = [...derived.speed].some((v) => ![25, 50].includes(v)) || [...derived.gain].some((v) => ![5, 10, 20].includes(v));
  if (unsupported) reasons.push("unsupported-printed-setting");
  const compared = [];
  if (calibration.detected === true) for (const [kind, key] of [["speed", "paperSpeedMmPerSecond"], ["gain", "gainMmPerMv"]]) {
    if (derived[kind].size === 1) {
      compared.push(kind);
      const value = [...derived[kind]][0], inferred = Number(calibration[key]);
      if (!Number.isFinite(inferred) || Math.abs(value - inferred) > 0.01 * Math.max(Math.abs(value), Math.abs(inferred))) reasons.push(`printed-${kind}-disagrees-with-pulse-grid`);
    }
  }
  const state = unsupported ? "unsupported" : reasons.length ? "conflict" : compared.length === 2 ? "corroborated_inference" : compared.length ? "partially_corroborated" : "unresolved";
  const assumptions = record(reconciliation.pulseAssumptions);
  if (reconciliation.version !== (resolvedSpeed ? 2 : 1) || reconciliation.state !== state || reconciliation.quantitativeBlocked !== Boolean(reasons.length) || JSON.stringify(reconciliation.reasons) !== JSON.stringify(reasons) || JSON.stringify(reconciliation.compared) !== JSON.stringify(compared) || assumptions.durationSeconds !== (resolvedSpeed ? null : 0.2) || assumptions.amplitudeMv !== 1 || reconciliation.acquisitionSampleRateHz !== null) fail();
}
function calibrationIsUsable(calibration) {
  return calibration?.detected === true && (calibration.confidence ?? 0) >= 0.35 && [25, 50].includes(calibration.paperSpeedMmPerSecond ?? 0) && [5, 10, 20].includes(calibration.gainMmPerMv ?? 0);
}
function calibrationPublicationBlock(calibration) {
  if (calibration?.reconciliation?.quantitativeBlocked) {
    return calibration.reconciliation.state === "unsupported" ? "unsupported_calibration" : "calibration_conflict";
  }
  if (!calibrationIsUsable(calibration) && (calibration?.printedSettings?.values.gain.some((value) => value !== 10) || calibration?.printedSettings?.values.speed.some((value) => value !== 25) || calibration?.detected && (calibration.gainMmPerMv !== 10 || calibration.paperSpeedMmPerSecond !== 25))) {
    return "unsupported_calibration";
  }
  return void 0;
}
function bindPrintedCalibrationSource(printed, source) {
  if (printed?.sourceSha256 !== source.sha256) {
    throw new EvidenceContractError("calibration_source_identity_mismatch", "Printed-setting evidence does not identify the admitted source.");
  }
  if (printed.sourceSize.width !== source.width || printed.sourceSize.height !== source.height) {
    throw new EvidenceContractError("calibration_source_coordinate_mismatch", "Printed-setting coordinates do not match the admitted source raster.");
  }
}

// src/lib/digitizer/candidate-preparation.ts
var fail2 = () => {
  throw new EvidenceContractError("invalid_candidate_preparation", "Candidate preparation does not match its observed image and transform.");
};
var hash = (v) => typeof v === "string" && /^[a-f0-9]{64}$/.test(v);
var size = (v) => Array.isArray(v) && v.length === 2 && v.every((n) => Number.isSafeInteger(n) && n > 0);
function parseCandidatePreparation(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail2();
  const r = value;
  if (r.version !== 1 || r.method !== "observed-candidate-preparation-v1" || r.coordinateConvention !== "pixel_edges" || !["copy", "png"].includes(String(r.mode)) || r.inputPreserved !== true || r.photometricFilterWeightsExported !== false || r.waveformResamplingPerformed !== false || ![r.inputSha256, r.preparedSha256, r.inputRasterRgbSha256, r.preparedRasterRgbSha256].every(hash) || !size(r.inputSizeWh) || !size(r.croppedSizeWh) || !size(r.preparedSizeWh) || !Number.isSafeInteger(r.requestedMaxDimension) || Number(r.requestedMaxDimension) < 0) return fail2();
  const crop = r.cropBox;
  if (crop !== null && (!Array.isArray(crop) || crop.length !== 4 || !crop.every(Number.isSafeInteger) || !(0 <= crop[0] && crop[0] < crop[2] && crop[2] <= r.inputSizeWh[0] && 0 <= crop[1] && crop[1] < crop[3] && crop[3] <= r.inputSizeWh[1]))) return fail2();
  const [left, top, right, bottom] = crop ?? [0, 0, ...r.inputSizeWh];
  const croppedSize = r.croppedSizeWh;
  if (r.croppedSizeWh[0] !== right - left || r.croppedSizeWh[1] !== bottom - top) return fail2();
  const resized = Number(r.requestedMaxDimension) > Math.max(...r.croppedSizeWh);
  if (r.resampling !== (resized ? "pillow_lanczos" : "none") || !resized && r.preparedSizeWh.some((n, i) => n !== croppedSize[i])) return fail2();
  if (resized) {
    const scale = Number(r.requestedMaxDimension) / Math.max(...r.croppedSizeWh);
    for (let i = 0; i < 2; i += 1) {
      const raw = r.croppedSizeWh[i] * scale, lower = Math.floor(raw);
      const rounded = raw - lower === 0.5 ? lower % 2 === 0 ? lower : lower + 1 : Math.round(raw);
      if (r.preparedSizeWh[i] !== Math.max(1, rounded)) return fail2();
    }
  }
  if (r.mode === "copy" && (crop !== null || r.requestedMaxDimension !== 0 || r.inputSha256 !== r.preparedSha256 || r.inputRasterRgbSha256 !== r.preparedRasterRgbSha256)) return fail2();
  const sx = r.preparedSizeWh[0] / r.croppedSizeWh[0], sy = r.preparedSizeWh[1] / r.croppedSizeWh[1];
  const matrix = [[sx, 0, -sx * left], [0, sy, -sy * top], [0, 0, 1]];
  if (!Array.isArray(r.inputToPreparedEdges) || r.inputToPreparedEdges.length !== 3 || r.inputToPreparedEdges.some((row, i) => !Array.isArray(row) || row.length !== 3 || row.some((n, j) => n !== matrix[i][j]))) return fail2();
  return value;
}
function candidatePreparationMatchesRequest(receipt, target, crop) {
  return receipt.requestedMaxDimension === (target ?? 0) && JSON.stringify(receipt.cropBox) === JSON.stringify(crop ? [crop.left, crop.top, crop.right, crop.bottom] : null);
}
function canCaptureDecoderCoordinates(candidate) {
  return candidate.vectorizer === "dynamic-path" && candidate.layoutConstraint === "standard_3x4_with_r1" && !candidate.cropBox;
}

// src/lib/digitizer/geometry-evidence.ts
function hasConfirmedSourceGrid(geometry) {
  return geometry.sourceLabelGrid?.method === "source-value-grid-below-trace-v1" && geometry.layoutHint === "standard_3x4_with_r1" && geometry.semanticLeadEvidence?.passed === true && geometry.rhythmLeadValidation?.semanticIdentityConfirmed === true;
}
function shouldUseSourceGridNativeMode(geometry, inputVariant, usePreparedEvidence, upscaleToMaxDimension) {
  return hasConfirmedSourceGrid(geometry) && geometry.coordinateSpace === "working" && inputVariant === "original" && !usePreparedEvidence && !upscaleToMaxDimension;
}
function shouldInspectUnmaskedSourceGeometry(current) {
  return current.semanticLeadEvidence?.passed !== true || current.layoutHint === "standard_3x4_with_r1" && (current.detectedInputVariant === "annotation-masked" || !hasConfirmedSourceGrid(current));
}
function preferUnmaskedSourceGeometry(current, source) {
  return shouldInspectUnmaskedSourceGeometry(current) && hasConfirmedSourceGrid(source) && current.image?.width === source.image?.width && current.image?.height === source.image?.height && source.image !== void 0 && source.coordinateSpace === "working";
}
function preserveCalibratedSourceGeometry(source, corrected) {
  return source.detectedInputVariant === "original" && shouldUseSourceGridNativeMode(source, "original", false) && calibrationIsUsable(source.calibration) && !calibrationPublicationBlock(source.calibration) && corrected.detectedInputVariant === "geometry-corrected" && corrected.coordinateSpace === "geometry-corrected";
}
var identity = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
function composeTransforms(after, before) {
  return after.map((row) => before[0].map((_, column) => row.reduce((sum, value, i) => sum + value * before[i][column], 0)));
}
function inverseTransform(m) {
  if (!invertibleTransform(m)) throw new EvidenceContractError("singular_transform", "Source mapping is not invertible.");
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const adjugate = [[e * i - f * h, c * h - b * i, b * f - c * e], [f * g - d * i, a * i - c * g, c * d - a * f], [d * h - e * g, b * g - a * h, a * e - b * d]];
  const determinant = a * adjugate[0][0] + b * adjugate[1][0] + c * adjugate[2][0];
  const inverse = adjugate.map((row) => row.map((value) => value / determinant));
  if (!Number.isFinite(determinant) || determinant === 0 || !inverse.flat().every(Number.isFinite)) {
    throw new EvidenceContractError("unrepresentable_inverse_transform", "Source mapping cannot be inverted with finite numerical precision.");
  }
  return inverse;
}
function transformPoint(matrix, point) {
  const denominator = matrix[2][0] * point.x + matrix[2][1] * point.y + matrix[2][2];
  if (!Number.isFinite(denominator) || Math.abs(denominator) < 1e-12) throw new EvidenceContractError("point_at_projective_infinity", "Source point is outside a valid projective mapping.");
  const mapped = {
    x: (matrix[0][0] * point.x + matrix[0][1] * point.y + matrix[0][2]) / denominator,
    y: (matrix[1][0] * point.x + matrix[1][1] * point.y + matrix[1][2]) / denominator
  };
  if (![mapped.x, mapped.y].every(Number.isFinite)) throw new EvidenceContractError("invalid_mapped_point", "Source mapping returned nonfinite coordinates.");
  return mapped;
}
function sourceTransformChain(preprocessing, parameters, preparation) {
  const source = preprocessing.source;
  const working = preprocessing.workingImage ?? source;
  const corrected = ["geometry-corrected", "artifact-preprocessed"].includes(parameters?.inputVariant ?? "") && preprocessing.geometryCorrection?.applied === true;
  const correction = corrected ? preprocessing.geometryCorrection : void 0;
  const crop = parameters?.cropBox;
  const observed = preparation ? parseCandidatePreparation(preparation) : void 0;
  const inputSize = [correction?.outputWidth ?? working.width, correction?.outputHeight ?? working.height];
  if (observed && (observed.inputSizeWh.some((v, i) => v !== inputSize[i]) || JSON.stringify(observed.cropBox) !== JSON.stringify(crop ? [crop.left, crop.top, crop.right, crop.bottom] : null))) {
    throw new EvidenceContractError("candidate_preparation_frame_mismatch", "Observed candidate preparation does not match the source frame.");
  }
  const steps = [
    { from: "original", to: "working", matrix: [[working.width / source.width, 0, 0], [0, working.height / source.height, 0], [0, 0, 1]] },
    { from: "working", to: "corrected", matrix: correction?.transform ?? identity() },
    { from: "corrected", to: "candidate", matrix: observed?.inputToPreparedEdges ?? [[1, 0, -(crop?.left ?? 0)], [0, 1, -(crop?.top ?? 0)], [0, 0, 1]] }
  ];
  const originalToCandidate = steps.reduce((matrix, step) => composeTransforms(step.matrix, matrix), identity());
  return {
    version: 1,
    convention: "pixel_edges",
    sourceSha256: preprocessing.sourceSha256,
    sourceSize: { width: source.width, height: source.height },
    candidateSize: {
      width: observed?.preparedSizeWh[0] ?? (crop ? crop.right - crop.left : correction?.outputWidth ?? working.width),
      height: observed?.preparedSizeWh[1] ?? (crop ? crop.bottom - crop.top : correction?.outputHeight ?? working.height)
    },
    ...observed ? { preparation: observed } : {},
    steps,
    originalToCandidate,
    candidateToOriginal: inverseTransform(originalToCandidate),
    waveformResamplingPerformed: false
  };
}
function segmentSourceRegion(preprocessing, geometry, row, panel, panelCount, rhythm, sourceTimingRange) {
  const centers = geometry.rowCenters;
  if (!geometry.image || !centers?.length || geometry.compoundPanels || row < 0 || panel < 0 || panel >= panelCount) {
    return { state: "unresolved", reason: "No unambiguous rectangular source layout band is available for this segment." };
  }
  const index = rhythm ? centers.length - 1 : row;
  if (index >= centers.length) return { state: "unresolved", reason: "Source row is absent from the layout evidence." };
  const chain = sourceTransformChain(preprocessing, { inputVariant: geometry.coordinateSpace === "geometry-corrected" ? "geometry-corrected" : "original" });
  const width = geometry.image.width, height = geometry.image.height;
  if (width !== chain.candidateSize.width || height !== chain.candidateSize.height) return { state: "unresolved", reason: "Layout dimensions do not match the retained transform frame." };
  const top = index ? (centers[index - 1] + centers[index]) / 2 : 0;
  const bottom = index + 1 < centers.length ? (centers[index] + centers[index + 1]) / 2 : height;
  if (sourceTimingRange && (sourceTimingRange.length !== 2 || !sourceTimingRange.every(Number.isFinite) || sourceTimingRange[0] < 0 || sourceTimingRange[1] > width || sourceTimingRange[1] <= sourceTimingRange[0])) {
    return { state: "unresolved", reason: "Source timing bounds are outside the retained image frame." };
  }
  const left = sourceTimingRange?.[0] ?? (rhythm ? 0 : panel * width / panelCount);
  const right = sourceTimingRange?.[1] ?? (rhythm ? width : (panel + 1) * width / panelCount);
  const polygon = [{ x: left, y: top }, { x: right, y: top }, { x: right, y: bottom }, { x: left, y: bottom }].map((point) => transformPoint(chain.candidateToOriginal, point));
  return {
    state: "inferred",
    coordinateSpace: "original",
    polygon,
    bounds: {
      left: Math.max(0, Math.min(...polygon.map((p) => p.x))),
      top: Math.max(0, Math.min(...polygon.map((p) => p.y))),
      right: Math.min(preprocessing.source.width, Math.max(...polygon.map((p) => p.x))),
      bottom: Math.min(preprocessing.source.height, Math.max(...polygon.map((p) => p.y)))
    },
    method: sourceTimingRange ? "source-timing-band-inverse-source-transform-v1" : "layout-band-inverse-source-transform-v1",
    traceSupportVerified: false
  };
}
function calibrationEvidence(calibration) {
  const detected = calibration?.detected === true;
  return {
    version: 1,
    physicalUnitsState: detected && !calibration?.reconciliation?.quantitativeBlocked ? "inferred" : "unresolved",
    speed: { value: calibration?.paperSpeedMmPerSecond ?? null, state: detected ? "inferred" : "unresolved", method: detected ? calibration?.speedResolution?.method ?? "rectangular-pulse-assuming-200-ms" : "not-detected" },
    ...calibration?.speedResolution ? { speedResolution: calibration.speedResolution } : {},
    gain: { value: calibration?.gainMmPerMv ?? null, state: detected ? "inferred" : "unresolved", method: detected ? "rectangular-pulse-assuming-1-mV" : "not-detected" },
    printedSettings: calibration?.printedSettings ?? { state: "unresolved", reason: "Printed settings were not retained in this historical report." },
    reconciliation: calibration?.reconciliation ?? { state: "unresolved", reason: "No printed-setting reconciliation was recorded." },
    grid: {
      pixelsPerMmX: calibration?.pixelsPerMmX ?? null,
      pixelsPerMmY: calibration?.pixelsPerMmY ?? null,
      ambiguous: calibration?.gridScaleAmbiguous ?? null
    },
    acquisitionSampleRateHz: null,
    requiresSourceReview: true
  };
}

// src/lib/digitizer/source-rhythm-assignment.ts
var SOURCE_RHYTHM_ASSIGNMENT_METHOD = "source-confirmed-decoder-rhythm-assignment-v1";
function canUseSourceRhythmAssignment(candidate, geometry) {
  return canCaptureDecoderCoordinates(candidate) && ["original", "annotation-masked", "preprocessed"].includes(candidate.inputVariant ?? "original") && geometry?.layoutHint === "standard_3x4_with_r1" && geometry.coordinateSpace === "working" && geometry.detectedInputVariant === "original" && geometry.sourceLabelGrid?.method === "source-value-grid-below-trace-v1" && geometry.leadLabelValidation?.semanticIdentityConfirmed === true && geometry.rhythmLeadValidation?.passed === true && geometry.rhythmLeadValidation.semanticIdentityConfirmed === true && geometry.rhythmLeadValidation.lead === "II";
}
function validateSourceRhythmAssignment(value, expected) {
  const r = value;
  if (!r || r.version !== 1 || r.method !== SOURCE_RHYTHM_ASSIGNMENT_METHOD || !["applied", "refused"].includes(r.state) || r.physicalTimingVerified !== false || r.sourceInkVerified !== false || Object.entries(expected).some(([key, hash9]) => !/^[a-f0-9]{64}$/.test(hash9) || r[key] !== hash9) || (r.state === "applied" ? r.reason !== null || r.lead !== "II" || r.canonicalIndex !== 1 || r.rhythmRow !== 3 || r.canonicalAssignmentPolicyChanged !== true : !r.reason || r.canonicalAssignmentPolicyChanged !== false)) {
    throw new EvidenceContractError("source_rhythm_assignment_mismatch", "Rhythm assignment does not match this source and candidate.");
  }
}

// src/lib/digitizer/lineage.ts
function directContributor(candidateId, sourceCanonicalStartSample, sampleCount) {
  return { candidateId, sourceCanonicalStartSample, sourceSampleCount: sampleCount, alignment: { referenceLength: sampleCount, timeScale: 1, shiftSamples: 0, subtractOffsetUv: 0 } };
}
function intervalLineage(values, direct, replacements = []) {
  const result = [];
  let previousIdentity = "";
  values.forEach((value, index) => {
    const replacement = replacements.find((span) => index >= span.startSample && index < span.endSample);
    const operation = Number.isFinite(value) ? replacement?.operation ?? "selected_samples" : "missing";
    const contributors = operation === "missing" ? [] : replacement?.contributors ?? [direct];
    const identity2 = JSON.stringify([operation, contributors]);
    if (result.length && identity2 === previousIdentity) result[result.length - 1].endSample = index + 1;
    else result.push({ startSample: index, endSample: index + 1, operation, contributors });
    previousIdentity = identity2;
  });
  validateIntervalLineage(result, values.length);
  return result;
}
function validateIntervalLineage(lineage, sampleCount) {
  const fail10 = () => {
    throw new EvidenceContractError("invalid_interval_lineage", "Lineage must exhaustively map available samples to bounded source intervals.");
  };
  if (!Array.isArray(lineage) || !Number.isSafeInteger(sampleCount) || sampleCount < 1) return fail10();
  let next = 0;
  for (const span of lineage) {
    if (!span || !Number.isSafeInteger(span.startSample) || !Number.isSafeInteger(span.endSample) || span.startSample !== next || span.endSample <= next || span.endSample > sampleCount || !["selected_samples", "aligned_peer_median", "missing"].includes(span.operation) || !Array.isArray(span.contributors) || (span.operation === "missing" ? span.contributors.length !== 0 : span.contributors.length === 0)) return fail10();
    const ids = /* @__PURE__ */ new Set();
    for (const contributor of span.contributors) {
      if (!contributor || typeof contributor !== "object") return fail10();
      const alignment = contributor.alignment;
      if (typeof contributor.candidateId !== "string" || !contributor.candidateId || ids.has(contributor.candidateId) || !Number.isSafeInteger(contributor.sourceCanonicalStartSample) || contributor.sourceCanonicalStartSample < 0 || !Number.isSafeInteger(contributor.sourceSampleCount) || contributor.sourceSampleCount < 1 || !alignment || !Number.isSafeInteger(alignment.referenceLength) || alignment.referenceLength !== sampleCount || !Number.isFinite(alignment.timeScale) || alignment.timeScale <= 0 || !Number.isFinite(alignment.shiftSamples) || !Number.isFinite(alignment.subtractOffsetUv)) return fail10();
      ids.add(contributor.candidateId);
      const center = (alignment.referenceLength - 1) / 2;
      const first = center + (span.startSample - center) * alignment.timeScale + alignment.shiftSamples;
      const last = center + (span.endSample - 1 - center) * alignment.timeScale + alignment.shiftSamples;
      if (Math.floor(first) < 0 || Math.ceil(last) >= contributor.sourceSampleCount) return fail10();
    }
    next = span.endSample;
  }
  if (next !== sampleCount) return fail10();
}

// src/lib/digitizer/candidate-ancestry.ts
var import_node_crypto = require("node:crypto");

// config/waveparse-runtime.json
var waveparse_runtime_default = {
  schemaVersion: 1,
  runtimeId: "waveparse-0.7.0-mit",
  node: "22.22.2",
  python: "3.12.9",
  cleanroomModels: [
    {
      path: "cleanroom/v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-fp16.pt",
      bytes: 119216546,
      sha256: "ceb036828bf6a8499b409a0fe289b4c81e28bec2f268e31041a0b20e36b3b180",
      url: "https://github.com/alexprotonotarios/ecg-waveparse/releases/download/v0.6.0/waveparse-grid-rectifier-v5-fp16.pt",
      license: "MIT"
    },
    {
      path: "cleanroom/v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v101-fp16.pt",
      bytes: 10559383,
      sha256: "a7e8ca1c4c97424f6a789a35de96e79bb71c4afb669e57724427b54f6e99949d",
      url: "https://github.com/alexprotonotarios/ecg-waveparse/releases/download/v0.6.0/waveparse-grid-aligner-v101-fp16.pt",
      license: "MIT"
    },
    {
      path: "cleanroom/v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v72-convnext-base-fp16.pt",
      bytes: 214930610,
      sha256: "1e7590f9503b2330780b09341510ec483985e0d891bee6badf2f513aef7ca09a",
      url: "https://github.com/alexprotonotarios/ecg-waveparse/releases/download/v0.7.0/waveparse-gridformer-v72-convnext-base-fp16.pt",
      license: "MIT"
    }
  ],
  optionalModels: [
    {
      quality: "flagship",
      path: "cleanroom/v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v72-swinv2-base-fp16.pt",
      bytes: 214451299,
      sha256: "6045acb8e38bf307de5c802aae0c56e07e75c32d11ec09baece894b79b5c6804",
      url: "https://github.com/alexprotonotarios/ecg-waveparse/releases/download/v0.7.0/waveparse-gridformer-v72-swinv2-base-fp16.pt",
      license: "MIT"
    }
  ],
  ocrModels: [
    {
      path: "rapidocr/models/PP-OCRv6_det_small.onnx",
      bytes: 9929594,
      sha256: "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"
    },
    {
      path: "rapidocr/models/PP-OCRv6_rec_small.onnx",
      bytes: 21234383,
      sha256: "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"
    },
    {
      path: "rapidocr/models/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
      bytes: 585532,
      sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"
    }
  ],
  bootstrapSha256: "c808dd8d2565eba55a10b2e09429ab02b5057668dee5e22cae33cfa69d8d4773",
  platforms: {
    "darwin-arm64": {
      requirements: "requirements-runtime-macos-arm64.txt",
      requirementsSha256: "b910bd9a0a8a946a6ca0e2a014b53f7472ee278652aa05220888bf72d454694c"
    },
    "linux-x64": {
      requirements: "requirements-runtime-linux-x64.txt",
      requirementsSha256: "44381c90d19c629538fe0e5e71a88a9778aaf5b811b3e29f1bb3bb5416235f44"
    }
  }
};

// src/lib/digitizer/candidate-capabilities.ts
function candidateKind(candidate) {
  if (candidate.kind) return candidate.kind;
  if (candidate.vectorizer === "native-grid-path") return "native-grid";
  if (candidate.cropBox) return "crop-proposal";
  if (candidate.layoutConstraint) return "geometry-constrained";
  if (candidate.inputVariant === "preprocessed") return "adaptive-preprocessed";
  return "source-model";
}
function candidateCapabilities(candidate) {
  if (candidate.capabilities) return candidate.capabilities;
  const kind = candidateKind(candidate);
  const nativeGrid = candidate.vectorizer === "native-grid-path";
  const derived = kind === "panel-composite" || kind === "peer-gap-repair" || kind === "lead-fusion";
  const preprocessed = candidate.inputVariant === "preprocessed" || candidate.inputVariant === "geometry-corrected" || candidate.inputVariant === "artifact-preprocessed";
  return {
    derived,
    nativeGrid,
    preprocessed,
    geometryConstrained: Boolean(candidate.layoutConstraint),
    sourcePixelEvidence: nativeGrid || candidate.vectorizer === "dynamic-path" && candidate.darkInkEnhancement === true,
    selectionEligible: candidate.selectionEligible !== false
  };
}
function isBaselineSourceModelCandidate(candidate) {
  return candidateKind(candidate) === "source-model" && candidate.inputVariant === "original" && candidate.vectorizer === "probability-centroid" && candidate.resampleSize === 1500 && candidate.labelThresh === void 0 && !candidate.layoutConstraint && !candidate.cropBox;
}

// src/lib/digitizer/candidate-ancestry.ts
var hash2 = (value) => (0, import_node_crypto.createHash)("sha256").update(JSON.stringify(value)).digest("hex");
var legacyRuntime = waveparse_runtime_default;
function candidateAncestry(candidate, preprocessing, calibration) {
  const parameters = candidate.parameters;
  const derived = candidateCapabilities(parameters).derived;
  const native = parameters.vectorizer === "native-grid-path";
  return {
    version: 1,
    backendFamily: derived ? "derived" : native ? "native-grid" : "open-ecg-model",
    sourceSha256: preprocessing.sourceSha256,
    engineCommit: native || derived ? null : legacyRuntime.engineCommit ?? null,
    engineModelHashes: native || derived ? [] : (legacyRuntime.models ?? []).map((model) => model.sha256),
    preprocessingIdentity: hash2({
      inputVariant: parameters.inputVariant ?? "original",
      workingImage: preprocessing.workingImage,
      annotationMask: preprocessing.annotationMask,
      preparedImage: preprocessing.preparedImage,
      cropBox: parameters.cropBox
    }),
    geometryIdentity: hash2(preprocessing.geometryCorrection ?? null),
    calibrationIdentity: hash2(calibration ?? null),
    labelRecognitionMethod: parameters.semanticLeadIdentityMethod ?? "not-recorded",
    labelModelIndependence: "not-established",
    parentCandidateIds: [...new Set(Object.values(candidate.leadSources ?? {}).flatMap((value) => value.split("+")))].sort(),
    featureCacheShared: candidate.featureCacheHit ?? false,
    independenceClaim: "not-established; compare shared models, preprocessing, geometry and calibration"
  };
}

// src/lib/digitizer/source-rhythm-contract.ts
var fail3 = () => {
  throw new EvidenceContractError("invalid_source_rhythm_continuity", "Steep rhythm transitions require complete source-stroke evidence and their original QA measurements.");
};
function object(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail3();
  return value;
}
function numeric(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return fail3();
  return value;
}
function integer(value, low, high) {
  const result = numeric(value);
  if (!Number.isSafeInteger(result) || result < low || result > high) return fail3();
  return result;
}
function numbers(value, count) {
  if (!Array.isArray(value) || value.length !== count) return fail3();
  return value.map(numeric);
}
function equal(a, b) {
  return a.length === b.length && a.every((value, i) => value === b[i]);
}
function hash3(value) {
  return typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
}
function validateSourceRhythmContinuity(fidelity, timing, size2) {
  const proof = object(fidelity.sourceRhythmContinuity);
  const interval = numbers(timing.rhythmRange, 2);
  const metric = object(object(fidelity.leadMetrics).II);
  const refinement = object(fidelity.sourceRhythmRefinement);
  if (!["source-label-separator-local-grid-supported-ink-v2", "source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(String(fidelity.method)) || proof.version !== 1 || proof.method !== "complete-connected-source-rhythm-strokes-v1" || !hash3(proof.decodedRasterSha256) || proof.decodedRasterSha256 !== timing.decodedRasterSha256 || !equal(numbers(proof.imageSize, 2), size2) || !equal(numbers(proof.sourceInterval, 2), interval) || proof.evidenceEncoding !== "float32-le-row-major-v1" || proof.pathEncoding !== "int32-le-y-by-source-column-v1" || !["evidenceSha256", "columnsSha256", "sourcePathSha256", "validitySha256", "recordedValiditySha256"].every((k) => hash3(proof[k])) || ["sourcePathChanged", "sourceEvidenceChanged", "sourceTimingChanged", "validityChanged", "truthUsed"].some((k) => proof[k] !== false) || proof.gapsRecovered !== 0 || proof.columnsSha256 !== refinement.columnsSha256 || proof.sourcePathSha256 !== refinement.refinedPathSha256) fail3();
  const width = interval[1] - interval[0];
  const retained = integer(proof.retainedRecordedColumns, 1, width);
  const pairs = integer(proof.measuredPairCount, Math.max(0, 2 * retained - width - 1), retained - 1);
  if (retained !== refinement.refinedValidColumns) fail3();
  if (numeric(metric.coverage) !== retained / width) fail3();
  if (!Array.isArray(timing.rowGridMeasurements) || timing.rowGridMeasurements.length !== 4) fail3();
  const centers = timing.rowGridMeasurements.map((row) => numeric(object(row).rowCenter));
  if (centers.some((y, i) => y < 0 || y >= size2[1] || i > 0 && y <= centers[i - 1])) fail3();
  const spacings = centers.slice(1).map((y, i) => y - centers[i]).sort((a, b) => a - b);
  const spacing = numeric(proof.rowSpacingPixels);
  if (spacing <= 0 || spacing !== spacings[1]) fail3();
  const raw = numeric(proof.rawMaximumJumpPixels), bound = spacing * 0.35;
  if (raw < 0 || raw !== metric.maxNativeJumpPixels || proof.originalMaximumAllowedJumpPixels !== bound) fail3();
  const originalPassed = raw <= bound;
  if (proof.originalMaximumJumpPassed !== originalPassed) fail3();
  if (fidelity.sourceGridConversion !== void 0) {
    const conversion = object(fidelity.sourceGridConversion);
    if (conversion.state === "applied" && ["columnsSha256", "sourcePathSha256", "validitySha256"].some((k) => proof[k] !== conversion[k])) fail3();
  }
  const count = integer(proof.overLimitMeasuredPairCount, 0, pairs);
  if (!Array.isArray(proof.overLimitTransitions) || proof.overLimitTransitions.length !== count || count === 0 !== originalPassed) fail3();
  let previousColumn = -1;
  const transitions = proof.overLimitTransitions.map((rawTransition) => {
    const transition = object(rawTransition);
    if (!Array.isArray(transition.sourcePixels) || transition.sourcePixels.length !== 2) fail3();
    const [from, to] = transition.sourcePixels.map((p) => numbers(p, 2));
    const [x0, y0] = from, [x1, y1] = to;
    for (const [x, y] of [from, to]) {
      integer(x, interval[0], interval[1] - 1);
      integer(y, 0, size2[1] - 1);
    }
    const displacement = Math.abs(y1 - y0), eligible = x1 === x0 + 1;
    if (x0 <= previousColumn || x1 <= x0 || displacement <= bound || displacement > raw || transition.displacementPixels !== displacement || transition.eligible !== eligible || !equal(numbers(transition.sourceInterval, 2), interval) || transition.evidenceThreshold !== 0.24 || transition.horizontalMarginPixels !== 3 || transition.endpointRadiusPixels !== 1 || transition.pathOrValidityChanged !== false) fail3();
    previousColumn = x0;
    if (!eligible) {
      if (transition.certified !== false || ["bounds", "verticalSupportFraction", "sharedComponentCount", "completeConnectedComponentCount", "binarySha256", "certifiedComponentSha256"].some((k) => transition[k] !== void 0)) fail3();
      return transition;
    }
    const bounds = [Math.max(interval[0], x0 - 3), Math.min(y0, y1), Math.min(interval[1], x1 + 4), Math.max(y0, y1) + 1];
    if (!equal(numbers(transition.bounds, 4), bounds) || !hash3(transition.binarySha256)) fail3();
    const pixels = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
    const shared = integer(transition.sharedComponentCount, 0, pixels);
    const complete = integer(transition.completeConnectedComponentCount, 0, shared);
    const support = numeric(transition.verticalSupportFraction);
    if (support < 0 || support > 1 || transition.certified !== (complete === 1)) fail3();
    if (complete === 1) {
      if (support !== 1 || !hash3(transition.certifiedComponentSha256)) fail3();
    } else if (transition.certifiedComponentSha256 !== void 0) fail3();
    return transition;
  });
  if (count > 0 && Math.max(...transitions.map((t) => numeric(t.displacementPixels))) !== raw) fail3();
  const allCertified = count > 0 && transitions.every((t) => t.certified === true);
  const p10 = numeric(metric.evidenceP10), home = numeric(metric.homeRowFraction);
  const p95 = numeric(metric.p95NativeJumpPixels);
  if (p10 < 0 || p10 > 1 || home < 0 || home > 1 || p95 < 0 || p95 > raw) fail3();
  const otherPassed = retained / width >= 0.9 && p10 >= 0.45 && home >= 0.95 && p95 <= spacing * 0.2;
  const passed = otherPassed && (originalPassed || allCertified);
  if (proof.allOverLimitMeasuredPairsCertified !== allCertified || proof.otherRhythmChecksPassed !== otherPassed || proof.legacyRhythmTracePassed !== (otherPassed && originalPassed) || proof.rhythmTracePassed !== passed || fidelity.rhythmTracePassed !== passed || fidelity.passed === true && !passed) fail3();
}

// src/lib/digitizer/source-separator-contract.ts
var import_node_util = require("node:util");
var nativeMethods = ["source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"];
var fail4 = () => {
  throw new EvidenceContractError("invalid_source_grid_evidence", "Separator publication gaps require matching source marks, unchanged paths and complete validity evidence.");
};
function object2(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail4();
  return value;
}
function numbers2(value, length) {
  if (!Array.isArray(value) || value.length !== length || value.some((x) => typeof x !== "number" || !Number.isFinite(x))) return fail4();
  return value;
}
function integer2(value, low, high) {
  if (!Number.isSafeInteger(value) || Number(value) < low || Number(value) > high) return fail4();
  return Number(value);
}
function hash4(value) {
  return typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
}
function validateSourceSeparatorPublication(fidelity, timing, ink, size2) {
  if (fidelity.sourceSeparatorPublication === void 0 && !nativeMethods.includes(String(fidelity.method))) return;
  const proof = object2(fidelity.sourceSeparatorPublication);
  if (!nativeMethods.includes(String(fidelity.method)) || proof.version !== 1 || proof.method !== "observed-separator-column-publication-gaps-v1" || proof.decodedRasterSha256 !== timing.decodedRasterSha256 || !(0, import_node_util.isDeepStrictEqual)(numbers2(proof.imageSize, 2), size2) || proof.sourceTimingVersion !== timing.version || proof.sourceTimingMethod !== timing.method || proof.horizontalMarginPixels !== 1 || proof.verticalExtent !== "adjacent-source-row-midpoints" || proof.publicationValidityOnly !== true || proof.oldConnectedSourceValidityAppliedFirst !== true || proof.separateRhythmRowUnchanged !== true || proof.oldGapsRecovered !== 0 || ["sourceSupportChanged", "sourceImageChanged", "sourceEvidenceChanged", "sourcePathChanged", "timeCoordinatesChanged", "truthUsed"].some((k) => proof[k] !== false) || !["sourceSupportSha256", "sourceSupportOutsideMaskSha256", "publicationMaskSha256"].every((k) => hash4(proof[k]))) fail4();
  if ((timing.version === 4 || timing.version === 5) && proof.sourceSupportSha256 !== ink.sourceSupportSha256) fail4();
  const centers = numbers2(proof.rowCenters, 4);
  const measurements = timing.rowGridMeasurements;
  if (centers.some((y, i) => y < 0 || y >= size2[1] || y !== measurements[i].rowCenter || i > 0 && y <= centers[i - 1])) fail4();
  const rowBounds = [0, ...centers.slice(0, 3).map((y, i) => Math.ceil((y + centers[i + 1]) / 2)), size2[1]];
  if (!(0, import_node_util.isDeepStrictEqual)(numbers2(proof.rowBounds, 5), rowBounds) || !Array.isArray(proof.sourceSeparators) || proof.sourceSeparators.length !== 9) fail4();
  const family = timing.version === 5;
  const marks = family ? timing.sourceSeparatorFamilies : timing.sourceSeparators;
  const exclusions = ink.exclusionBoxes;
  let pixels = 0;
  const bands = proof.sourceSeparators.map((value, i) => {
    const entry = object2(value), row = Math.floor(i / 3);
    const mark = marks[i], exclusion = exclusions[i + 13];
    const bounds = numbers2(exclusion.bounds, 4), observed = numbers2(family ? object2(mark.parentComponent).bounds : mark.bounds, 4);
    const band = [bounds[0], rowBounds[row], bounds[2], rowBounds[row + 1]];
    if (entry.row !== row || entry.column !== i % 3 + 1 || !(0, import_node_util.isDeepStrictEqual)(entry.observedMark, mark) || !(0, import_node_util.isDeepStrictEqual)(entry.existingExclusion, exclusion) || !(0, import_node_util.isDeepStrictEqual)(numbers2(entry.publicationBounds, 4), band) || bounds[1] < rowBounds[row] || bounds[3] > rowBounds[row + 1] || observed[1] < rowBounds[row] || observed[3] > rowBounds[row + 1] || !family && mark.centerX !== (observed[0] + observed[2] - 1) / 2 || i % 3 > 0 && bounds[0] < numbers2(exclusions[i + 12].bounds, 4)[2]) fail4();
    pixels += (band[2] - band[0]) * (band[3] - band[1]);
    return band;
  });
  if (proof.maskPixelCount !== pixels) fail4();
  const excluded = integer2(proof.newlyExcludedSupportedPixelCount, 0, pixels);
  if (excluded === 0 !== (proof.sourceSupportSha256 === proof.sourceSupportOutsideMaskSha256)) fail4();
  const paths = object2(proof.paths), transitions = object2(object2(fidelity.sourceTransitionEvidence).paths);
  const rows = { I: 0, aVR: 0, V1: 0, V4: 0, II: 1, aVL: 1, V2: 1, V5: 1, III: 2, aVF: 2, V3: 2, V6: 2, "rhythm II": 3 };
  if (Object.keys(paths).length !== 13 || Object.keys(rows).some((name) => !Object.hasOwn(paths, name))) fail4();
  for (const [name, row] of Object.entries(rows)) {
    const path12 = object2(paths[name]), transition = object2(transitions[name]);
    const count = integer2(path12.sourceColumnCount, 1, size2[0]);
    const prior = integer2(path12.priorValidColumnCount, 0, count);
    const published = integer2(path12.publishedValidColumnCount, 0, prior);
    if (path12.row !== row || path12.priorValidityRule !== transition.method || path12.pathEncoding !== "int32-le-y-by-source-column-v1" || path12.validityEncoding !== "uint8-by-source-column-v1" || path12.oldGapsRecovered !== 0 || path12.sourcePathChanged !== false || path12.truthUsed !== false || !["columnsSha256", "sourcePathSha256", "priorValiditySha256", "publishedValiditySha256"].every((k) => hash4(path12[k])) || !Array.isArray(path12.removedSourcePixels) || path12.removedSourcePixels.length !== prior - published || prior === published !== (path12.priorValiditySha256 === path12.publishedValiditySha256)) fail4();
    let previous = -1;
    for (const pixel of path12.removedSourcePixels) {
      const [x, y] = numbers2(pixel, 2);
      integer2(x, 0, size2[0] - 1);
      integer2(y, rowBounds[row], rowBounds[row + 1] - 1);
      if (x <= previous || row === 3 || !bands.slice(row * 3, row * 3 + 3).some((b) => x >= b[0] && x < b[2]) || transition.removedSourceColumns.includes(x)) fail4();
      previous = x;
    }
    if (row === 3) {
      const rhythm = object2(fidelity.sourceRhythmContinuity);
      if (prior !== published || path12.columnsSha256 !== rhythm.columnsSha256 || path12.sourcePathSha256 !== rhythm.sourcePathSha256 || path12.publishedValiditySha256 !== rhythm.validitySha256) fail4();
    }
  }
}

// src/lib/digitizer/source-family-timing-contract.ts
var import_node_util3 = require("node:util");

// src/lib/digitizer/source-joint-timing-contract.ts
var import_node_util2 = require("node:util");
var import_node_crypto2 = require("node:crypto");
var fail5 = () => {
  throw new EvidenceContractError("invalid_source_grid_evidence", "Joint source timing must retain unique observed geometry and each row's physical mapping.");
};
var object3 = (v) => {
  if (!v || typeof v !== "object" || Array.isArray(v)) return fail5();
  return v;
};
var list = (v, n) => {
  if (!Array.isArray(v) || v.length !== n) return fail5();
  return v;
};
var number = (v) => {
  if (typeof v !== "number" || !Number.isFinite(v)) return fail5();
  return v;
};
var numbers3 = (v, n) => list(v, n).map(number);
var same = (a, b) => {
  if (!(0, import_node_util2.isDeepStrictEqual)(a, b)) fail5();
};
var close = (a, b) => {
  if (Math.abs(number(a) - b) > 1e-9) fail5();
};
var hash5 = (v) => typeof v === "string" && /^[a-f0-9]{64}$/.test(v);
var median = (a) => {
  const s = [...a].sort((a2, b) => a2 - b);
  return (s[Math.floor((s.length - 1) / 2)] + s[Math.floor(s.length / 2)]) / 2;
};
var spread = (a) => Math.max(...a) - Math.min(...a);
var mean = (a) => a.reduce((a2, b) => a2 + b, 0) / a.length;
var roundEven = (x) => {
  const low = Math.floor(x);
  return x - low === 0.5 ? low + low % 2 : Math.round(x);
};
var int = (v, lo, hi) => {
  const n = number(v);
  if (!Number.isSafeInteger(n) || n < lo || n > hi) fail5();
  return n;
};
var supported = (v, minimum) => {
  const n = number(v);
  if (n < minimum || n > 1) fail5();
  return n;
};
var JOINT_PROOF_ENCODING = "typed-json-finite-f64be-v1";
function jointGeometryProofHash(value) {
  function tagged(v) {
    if (v === null) return ["null"];
    if (typeof v === "boolean") return ["bool", v];
    if (typeof v === "number") {
      if (!Number.isFinite(v) || Number.isInteger(v) && !Number.isSafeInteger(v)) return fail5();
      const bytes = Buffer.alloc(8);
      bytes.writeDoubleBE(v === 0 ? 0 : v);
      return ["number", bytes.toString("hex")];
    }
    if (typeof v === "string") return ["string", v];
    if (Array.isArray(v)) return ["array", v.map(tagged)];
    if (v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype) {
      const record2 = v;
      const keys = Object.keys(record2).sort((a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
      return ["object", keys.map((key) => [key, tagged(record2[key])])];
    }
    return fail5();
  }
  return (0, import_node_crypto2.createHash)("sha256").update(JOINT_PROOF_ENCODING + "\0" + JSON.stringify(tagged(value))).digest("hex");
}
function validateJointSourceTiming(timing, size2, bounds) {
  validateObservedJointTiming(timing, size2, bounds, false);
}
function validateFamilyVariantTiming(timing, size2, bounds) {
  validateObservedJointTiming(timing, size2, bounds, true);
}
function validateObservedJointTiming(timing, size2, bounds, family) {
  if (timing.version !== 4 || timing.method !== "source-joint-corresponding-grid-row-timing-v4" || timing.nativeExtractionReady !== true || timing.rounding !== "nearest-integer-ties-to-even-v1" || timing.coordinateSpace !== "original-source" || timing.panelRanges !== void 0 || timing.separatorWindowConsensus !== void 0 || !hash5(timing.geometryProofSha256) || timing.rhythmOrigin !== "observed-rhythm-pulse-falling-stroke-right-edge-v1" || timing.gridConsistencyMethod !== "four-row-corresponding-quarter-grid-v1") fail5();
  const joint = object3(timing.jointGeometry), context = object3(timing.sourceGridContext);
  if (timing.geometryProofEncoding !== void 0 && (timing.geometryProofEncoding !== JOINT_PROOF_ENCODING || timing.geometryProofSha256 !== jointGeometryProofHash(joint))) fail5();
  const rows = numbers3(context.rowCenters, 4), xf = numbers3(context.xFit, 3), font = number(context.fontHeight);
  if (font <= 0 || font > 256 || rows[0] < 0 || rows[3] >= size2[1] || rows.some((y, i) => i > 0 && y <= rows[i - 1])) fail5();
  const cal = object3(timing.physicalCalibration), speed = number(timing.paperSpeedMmPerSecond);
  const ppmX = number(cal.pixelsPerMmX), ppmY = number(cal.pixelsPerMmY), amplitude = ppmY * number(cal.gainMmPerMv);
  const scale = number(cal.gridScaleMmX ?? cal.gridScaleMm), pulseStart = number(cal.pulseStartX), pulseEnd = number(cal.pulseEndX);
  if (![1, 5].includes(scale) || pulseStart <= 0 || pulseStart >= pulseEnd || pulseEnd > size2[0] || cal.gridScaleAmbiguous === true) fail5();
  if (joint.version !== 1 || joint.method !== "joint-source-rectangle-pulse-geometry-proposal-v1" || joint.state !== "joint_geometry_supported" || joint.solutionCount !== 1 || joint.nativeExtractionReady !== false || joint.truthUsed !== false || joint.decodedRasterSha256 !== timing.decodedRasterSha256) fail5();
  same(joint.imageSize, size2);
  same(joint.rowGridMeasurements, timing.rowGridMeasurements);
  const rowGrid = list(timing.rowGridMeasurements, 4).map(object3);
  const scales = rowGrid.map((m, i) => {
    if (m.rowCenter !== rows[i] || m.periodMm !== scale) fail5();
    supported(m.confidence, 0.18);
    const s = number(m.periodPixels) / scale;
    if (s < 1 || s > 40) fail5();
    return s;
  });
  const ppm = median(scales), tolerance = Math.max(2, ppm * 0.25);
  close(timing.gridPixelsPerMmX, ppm);
  if (spread(scales) / ppm > 0.02 || Math.abs(ppm - ppmX) / ppm > 0.15) fail5();
  const regions = list(joint.regions, 13).map(object3);
  const components = regions.map((region, index) => {
    const pulse = index < 4, row = pulse ? index : Math.floor((index - 4) / 3), col = pulse ? 0 : (index - 4) % 3 + 1;
    const cx = xf[0] + xf[1] * row + xf[2] * col, cy = rows[row];
    const expected = pulse ? [Math.max(0, roundEven(pulseStart - 2 * ppmX)), Math.max(0, roundEven(cy - 1.5 * amplitude)), Math.min(size2[0], roundEven(pulseEnd + 2 * ppmX) + 1), Math.min(size2[1], roundEven(cy + 0.75 * amplitude) + 1)] : [Math.max(0, roundEven(cx - font)), Math.max(0, roundEven(cy - 2 * font)), Math.min(size2[0], roundEven(cx + font) + 1), Math.min(size2[1], roundEven(cy + 2 * font) + 1)];
    const regionBox = bounds(region.bounds);
    same(regionBox, expected);
    if (region.kind !== (pulse ? "pulse" : "separator") || region.row !== row || region.column !== col || region.minimumLength !== Math.max(3, roundEven(pulse ? amplitude * 0.45 : font * 0.8)) || !Array.isArray(region.components) || region.components.length > 64) fail5();
    const entries = region.components.map(object3), ids = /* @__PURE__ */ new Set();
    for (const comp of entries) {
      const id = int(comp.id, 1, Number.MAX_SAFE_INTEGER), box = bounds(comp.bounds);
      if (ids.has(id) || box[0] < regionBox[0] || box[1] < regionBox[1] || box[2] > regionBox[2] || box[3] > regionBox[3]) fail5();
      ids.add(id);
      if (comp.width !== box[2] - box[0] || comp.height !== box[3] - box[1] || Number(comp.height) < Number(region.minimumLength)) fail5();
      int(comp.pixels, Number(region.minimumLength), Number(comp.width) * Number(comp.height));
      same(comp.midpoint, [(box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2]);
    }
    return entries;
  });
  const pulses = list(joint.pulseChoices, 4).map((v, row) => {
    const pulse = object3(list(v, 1)[0]), left = object3(pulse.rising), right = object3(pulse.falling);
    if (!components[row].some((c) => (0, import_node_util2.isDeepStrictEqual)(c, left)) || !components[row].some((c) => (0, import_node_util2.isDeepStrictEqual)(c, right)) || left.id === right.id || pulse.row !== row) fail5();
    const a = bounds(left.bounds), b = bounds(right.bounds), lx = numbers3(left.midpoint, 2)[0], rx = numbers3(right.midpoint, 2)[0];
    const width = rx - lx, height = Math.min(a[3], b[3]) - Math.max(a[1], b[1]) - Math.max(number(left.width), number(right.width));
    const tol = Math.max(3, 2 * Math.max(number(left.width), number(right.width)), 0.15 * height);
    if (width <= 0 || height <= 0 || Math.max(number(left.width), number(right.width)) > Math.max(5, roundEven(scales[row] * 0.7)) || Math.abs(width - scales[row] * speed * 0.2) / (scales[row] * speed * 0.2) > 0.15 || Math.abs(height - amplitude) / amplitude > 0.15 || Math.abs(a[1] - b[1]) > tol || Math.abs(a[3] - b[3]) > tol || pulse.endX !== b[2] || pulse.baselineY !== Math.min(a[3], b[3]) - 1) fail5();
    close(pulse.widthPixels, width);
    close(pulse.heightPixels, height);
    supported(pulse.plateauSupport, 0.45);
    if (components[row].some((c) => c.id !== left.id && c.id !== right.id && number(numbers3(c.midpoint, 2)[0]) > lx && number(numbers3(c.midpoint, 2)[0]) < rx && bounds(c.bounds)[1] <= Math.max(a[1], b[1]) + tol && bounds(c.bounds)[3] >= Math.min(a[3], b[3]) - tol)) fail5();
    return pulse;
  });
  if (Math.min(...pulses.map((p) => Math.abs(number(p.endX) - pulseEnd))) > tolerance) fail5();
  const choices = list(joint.separatorChoices, 9).map((v, index) => {
    if (!Array.isArray(v) || v.length < 1 || v.length > 4) fail5();
    const seen = /* @__PURE__ */ new Set();
    return v.map((value) => {
      const mark = object3(value), id = int(mark.componentId, 1, Number.MAX_SAFE_INTEGER);
      const decomposition = family && mark.strokeDecomposition !== void 0 ? object3(mark.strokeDecomposition) : void 0;
      const parent = decomposition ? object3(decomposition.parentComponent) : void 0;
      const component = components[index + 4].find((c) => c.id === (parent ? parent.id : id)) ?? fail5();
      if (seen.has(id)) fail5();
      seen.add(id);
      const core = bounds(mark.bounds), footprint = bounds(mark.observedBounds), minimum = Math.max(3, roundEven(font * 0.08)), maximum = Math.max(4, roundEven(font * 0.3));
      if (parent) {
        same(parent, component);
        const parentBox = bounds(parent.bounds);
        if (footprint[0] < parentBox[0] || footprint[1] < parentBox[1] || footprint[2] > parentBox[2] || footprint[3] > parentBox[3]) fail5();
      } else same(footprint, component.bounds);
      if (mark.row !== Math.floor(index / 3) || mark.column !== index % 3 + 1 || core[0] < footprint[0] || core[2] > footprint[2] || core[1] !== footprint[1] || core[3] !== footprint[3] || number(component.width) < minimum || number(component.width) > maximum || core[2] - core[0] < minimum || core[2] - core[0] > maximum) fail5();
      const center = (core[0] + core[2] - 1) / 2, observed = (footprint[0] + footprint[2] - 1) / 2;
      if (Math.abs(center - observed) > 1 || mark.centerX !== center || mark.centerY !== (core[1] + core[3] - 1) / 2 || mark.height !== core[3] - core[1]) fail5();
      same(mark.centerIntervalPixels, [Math.min(center, observed), Math.max(center, observed)]);
      supported(mark.minimumBlackColumnSupport, 0.8);
      return mark;
    });
  });
  const count = choices.reduce((n, c) => n * c.length, 1);
  if (count > 4096 || joint.candidateCombinations !== count) fail5();
  const { rowChoices, solutions } = solveJointGeometry(choices, scales, ppm, pulses, rows, ppmY, speed);
  same(joint.rowProposalCounts, rowChoices.map((c) => c.length));
  if (solutions.length !== 1) fail5();
  const selected2 = object3(joint.selected), solution = solutions[0], selectedRows = list(selected2.rows, 3).map(object3);
  for (const key of ["rhythmOriginPrediction", "rowOriginShear", "originShearResidual"]) close(selected2[key], solution[key]);
  selectedRows.forEach((row, i) => {
    same(row.separators, solution.rows[i].separators);
    numbers3(row.rowBoundaries, 5).forEach((x, j) => close(x, solution.rows[i].rowBoundaries[j]));
    for (const key of ["width", "horizontalResidual", "slope", "intercept", "verticalResidual"]) close(row[key], solution.rows[i][key]);
  });
  same(timing.sourceSeparators, solution.rows.flatMap((r) => r.separators));
  validateLocalTiming(timing, size2, bounds, rows, scale, speed, solution.rows, pulses, scales);
}
function solveJointGeometry(choices, scales, ppm, pulses, rows, ppmY, speed) {
  const tolerance = Math.max(2, ppm * 0.25);
  const rowChoices = [];
  for (let row = 0; row < 3; row++) {
    const valid = [];
    for (const first of choices[row * 3]) for (const second of choices[row * 3 + 1]) for (const third of choices[row * 3 + 2]) {
      const marks = [first, second, third], heights = marks.map((m) => number(m.height)), xs = marks.map((m) => number(m.centerX)), ys = marks.map((m) => number(m.centerY));
      if (spread(heights) > Math.max(2, roundEven(median(heights) * 0.05))) continue;
      const [a, b, c] = xs.map((x) => 2 * x), edges = Array.from({ length: 5 }, (_, j) => (2 * (4 * a + b - 2 * c) + 3 * j * (c - a)) / 12);
      const width = (c - a) / 4, residual = Math.abs(a - 2 * b + c) / 6, expected = scales[row] * speed * 2.5;
      if (residual > Math.max(1, ppm * 0.25) || Math.abs(width - expected) / expected > 0.03 || Math.abs(edges[0] - number(pulses[row].endX)) > tolerance) continue;
      const slope = (ys[2] - ys[0]) / (xs[2] - xs[0]), intercept = mean(ys) - slope * mean(xs), vertical = Math.max(...ys.map((y, i) => Math.abs(y - intercept - slope * xs[i])));
      if (!Number.isFinite(slope) || Math.abs(slope) > 0.05 || vertical > Math.max(1, ppm * 0.25) || Math.abs(intercept + slope * numbers3(object3(pulses[row].falling).midpoint, 2)[0] - number(pulses[row].baselineY)) > ppmY) continue;
      valid.push({ separators: marks, rowBoundaries: edges, width, horizontalResidual: residual, slope, intercept, verticalResidual: vertical });
    }
    rowChoices.push(valid);
  }
  const solutions = [];
  for (const a of rowChoices[0]) for (const b of rowChoices[1]) for (const c of rowChoices[2]) {
    const group = [a, b, c], heights = group.flatMap((r) => r.separators.map((m) => number(m.height)));
    if (spread(heights) > Math.max(2, roundEven(median(heights) * 0.05)) || Array.from({ length: 5 }, (_, i) => spread(group.map((r) => r.rowBoundaries[i]))).some((d) => d > ppm) || spread(group.map((r) => r.slope)) * median(group.map((r) => r.width)) > 2) continue;
    const origins = group.map((r) => r.rowBoundaries[0]), shear = (origins[2] - origins[0]) / (rows[2] - rows[0]), intercept = mean(origins) - shear * mean(rows.slice(0, 3)), predicted = intercept + shear * rows[3];
    const residual = Math.max(...origins.map((x, i) => Math.abs(x - intercept - shear * rows[i])));
    if (residual > Math.max(1, ppm * 0.25) || Math.abs(predicted - number(pulses[3].endX)) > tolerance) continue;
    solutions.push({ rows: group, rhythmOriginPrediction: predicted, rowOriginShear: shear, originShearResidual: residual });
  }
  return { rowChoices, solutions };
}
function validateLocalTiming(timing, size2, bounds, rows, scale, speed, solution, pulses, globalScales) {
  const primary = list(timing.primaryQuarterMeasurements, 3).map((v) => list(v, 4).map(object3)), rhythm = list(timing.rhythmQuarterMeasurements, 4).map(object3);
  const physical = list(timing.rowPhysicalBoundariesX, 3).map((v) => numbers3(v, 5)), rhythmPhysical = numbers3(timing.rhythmPhysicalBoundariesX, 5);
  const primaryRanges = list(timing.rowPanelRanges, 3).map((v) => list(v, 4).map((r) => numbers3(r, 2))), rhythmRanges = list(timing.rhythmPanelRanges, 4).map((v) => numbers3(v, 2));
  const radius = Math.max(8, roundEven(median(rows.slice(1).map((v, i) => v - rows[i])) * 0.07)), nominal = globalScales[3] * speed * 2.5, origin = number(pulses[3].endX);
  const rowBounds = [0, ...rows.slice(0, 3).map((v, i) => Math.ceil((v + rows[i + 1]) / 2)), size2[1]];
  let rhythmEnd = origin;
  close(rhythmPhysical[0], origin);
  for (let row = 0; row < 4; row++) {
    const sourceEdges = row < 3 ? solution[row].rowBoundaries : Array.from({ length: 5 }, (_, c) => origin + c * nominal), observations = row < 3 ? primary[row] : rhythm;
    for (let column = 0; column < 4; column++) {
      const m = observations[column], box = bounds(m.bounds), ppm = number(m.periodPixels) / scale;
      same(box, [roundEven(sourceEdges[column]), Math.max(0, roundEven(rows[row]) - radius), roundEven(sourceEdges[column + 1]), Math.min(size2[1], roundEven(rows[row]) + radius + 1)]);
      if (m.row !== row || m.column !== column || m.periodMm !== scale || ppm < 1 || ppm > 40 || !hash5(m.profileSha256)) fail5();
      close(m.pixelsPerMm, ppm);
      supported(m.confidence, 0.18);
      const width = ppm * speed * 2.5, expected = sourceEdges[column + 1] - sourceEdges[column];
      if (Math.abs(width - expected) / expected > 0.03) fail5();
      if (row < 3) {
        close(physical[row][column], sourceEdges[column]);
        if (column === 3) {
          close(m.nominalEndX, sourceEdges[4]);
          close(m.physicalEndX, sourceEdges[3] + width);
          close(physical[row][4], sourceEdges[3] + width);
        }
      } else {
        close(m.physicalStartX, rhythmEnd);
        rhythmEnd += width;
        close(m.physicalEndX, rhythmEnd);
        close(rhythmPhysical[column + 1], rhythmEnd);
      }
    }
    const edges = row < 3 ? physical[row] : rhythmPhysical, ranges = row < 3 ? primaryRanges[row] : rhythmRanges;
    if (edges[0] < 0 || edges[4] > size2[0] || edges.some((v, i) => i > 0 && v <= edges[i - 1])) fail5();
    ranges.forEach((range, col) => {
      same(range, [roundEven(edges[col]), roundEven(edges[col + 1])]);
      if (range[1] <= range[0]) fail5();
    });
    if (row < 3) same(list(timing.rowRecordedRanges, 3)[row], [ranges[0][0], ranges[3][1]]);
  }
  same(timing.rhythmRange, [rhythmRanges[0][0], rhythmRanges[3][1]]);
  same(timing.finalPanelMeasurements, primary.map((r) => r[3]));
  list(timing.correspondingColumnConsistency, 4).map(object3).forEach((entry, col) => {
    const scales = [...primary.map((row) => number(row[col].pixelsPerMm)), number(rhythm[col].pixelsPerMm)], relative = spread(scales) / median(scales);
    if (entry.column !== col || entry.maximumRelativeSpread !== 0.02 || relative > 0.02) fail5();
    same(entry.rowPixelsPerMm, scales);
    close(entry.relativeSpread, relative);
  });
  list(timing.sourcePulseEdges, 4).map(object3).forEach((edge, row) => {
    const full = bounds(edge.observedBounds), core = bounds(edge.bounds), falling = bounds(object3(pulses[row].falling).bounds), margin = roundEven((full[3] - full[1]) * 0.2);
    same(full, falling);
    if (edge.row !== row || edge.sourceEndX !== full[2] || core[0] < full[0] || core[2] > full[2] || core[1] !== full[1] + margin || core[3] !== full[3] - margin || core[2] - core[0] > Math.max(3, roundEven(number(object3(timing.physicalCalibration).pixelsPerMmX) * 0.7)) || full[1] < rowBounds[row] || full[3] > rowBounds[row + 1] || edge.centerX !== (core[0] + core[2] - 1) / 2) fail5();
    supported(edge.minimumBlackColumnSupport, 0.65);
  });
  const inkRadius = Math.max(3, roundEven(median(rows.slice(1).map((v, i) => v - rows[i])) * 0.12));
  list(timing.sourceInkSupport, 16).map(object3).forEach((m, index) => {
    const row = Math.floor(index / 4), col = index % 4, range = row < 3 ? primaryRanges[row][col] : rhythmRanges[col];
    if (m.row !== row || m.column !== col) fail5();
    supported(m.fraction, 0.2);
    same(bounds(m.bounds), [range[0], Math.max(0, roundEven(rows[row]) - inkRadius), range[1], Math.min(size2[1], roundEven(rows[row]) + inkRadius + 1)]);
  });
}

// src/lib/digitizer/source-family-timing-contract.ts
var fail6 = () => {
  throw new EvidenceContractError("invalid_source_grid_evidence", "Endpoint-family timing requires every source member, universal geometry and full parent exclusions.");
};
var object4 = (value) => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail6();
  return value;
};
var array = (value, minimum, maximum = minimum) => {
  if (!Array.isArray(value) || value.length < minimum || value.length > maximum) return fail6();
  return value;
};
var number2 = (value) => {
  if (typeof value !== "number" || !Number.isFinite(value)) return fail6();
  return value;
};
var integer3 = (value, minimum, maximum) => {
  const n = number2(value);
  if (!Number.isSafeInteger(n) || n < minimum || n > maximum) fail6();
  return n;
};
var numbers4 = (value, length) => array(value, length).map(number2);
var same2 = (a, b) => {
  if (!(0, import_node_util3.isDeepStrictEqual)(a, b)) fail6();
};
var median2 = (values) => {
  const a = [...values].sort((a2, b) => a2 - b);
  return (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) / 2;
};
var roundEven2 = (x) => {
  const low = Math.floor(x);
  return x - low === 0.5 ? low + low % 2 : Math.round(x);
};
var heightSupported = (values) => Math.max(...values) - Math.min(...values) <= Math.max(2, roundEven2(median2(values) * 0.05));
var contains = (outer, inner) => inner[0] >= outer[0] && inner[1] >= outer[1] && inner[2] <= outer[2] && inner[3] <= outer[3];
var unique = (values) => new Set(values.map(jointGeometryProofHash)).size === values.length;
function product(groups) {
  return groups.reduce((rows, group) => rows.flatMap((row) => group.map((item) => [...row, item])), [[]]);
}
function validateFamilySourceTiming(timing, size2, bounds) {
  const joint = object4(timing.jointGeometry);
  if (timing.version !== 5 || timing.method !== "source-endpoint-family-corresponding-grid-row-timing-v5" || timing.sourceSeparators !== void 0 || timing.panelRanges !== void 0 || timing.separatorWindowConsensus !== void 0 || timing.allVariantPhysicalTimingExact !== true || timing.geometryProofEncoding !== JOINT_PROOF_ENCODING || timing.geometryProofSha256 !== jointGeometryProofHash(joint) || joint.method !== "source-horizontal-stroke-endpoint-families-v1" || joint.state !== "joint_geometry_supported" || joint.geometryKind !== "endpoint_family" || joint.diagnosticOnly !== true || joint.nativeExtractionReady !== false || joint.truthUsed !== false || joint.allHorizontalBoundariesExact !== true || joint.parentInkMustRemainExcluded !== true || joint.admittedFamilySolutions !== 1 || joint.decodedRasterSha256 !== timing.decodedRasterSha256 || joint.originalRejectedMethod !== "joint-source-rectangle-pulse-geometry-proposal-v1") fail6();
  same2(joint.imageSize, size2);
  const { familyProofSha256, ...unsigned } = joint;
  if (familyProofSha256 !== jointGeometryProofHash(unsigned)) fail6();
  const groups = array(joint.familyChoices, 9).map((window, index) => array(window, 1, 4).map((value) => {
    const family = object4(value), parent = object4(family.parentComponent), parentBox = bounds(parent.bounds);
    const core = numbers4(family.horizontalCore, 2), observed = numbers4(family.horizontalObserved, 2);
    const interval = numbers4(family.centerIntervalPixels, 2), members2 = array(family.members, 1, 4096).map(object4);
    if (family.row !== Math.floor(index / 3) || family.column !== index % 3 + 1 || !unique(members2.map((m) => [m.bounds, m.observedBounds]))) fail6();
    integer3(parent.id, 1, Number.MAX_SAFE_INTEGER);
    for (const member of members2) {
      const box = bounds(member.bounds), footprint = bounds(member.observedBounds);
      const decomposition = member.strokeDecomposition === void 0 ? void 0 : object4(member.strokeDecomposition);
      same2(decomposition ? decomposition.parentComponent : { id: member.componentId, bounds: member.observedBounds }, parent);
      same2([box[0], box[2]], core);
      same2([footprint[0], footprint[2]], observed);
      same2(member.centerIntervalPixels, interval);
      if (member.row !== family.row || member.column !== family.column || !contains(parentBox, footprint) || !contains(footprint, box) || box[1] !== footprint[1] || box[3] !== footprint[3] || member.centerX !== (box[0] + box[2] - 1) / 2 || member.centerY !== (box[1] + box[3] - 1) / 2 || member.height !== box[3] - box[1] || number2(member.minimumBlackColumnSupport) < 0.8 || number2(member.minimumBlackColumnSupport) > 1) fail6();
      const centers = [(core[0] + core[1] - 1) / 2, (observed[0] + observed[1] - 1) / 2].sort((a, b) => a - b);
      same2(interval, centers);
      if (interval[1] - interval[0] > 1) fail6();
    }
    const rectangles = members2.map((m) => bounds(m.observedBounds));
    same2(family.memberUnionBounds, [Math.min(...rectangles.map((b) => b[0])), Math.min(...rectangles.map((b) => b[1])), Math.max(...rectangles.map((b) => b[2])), Math.max(...rectangles.map((b) => b[3]))]);
    same2(family.topRange, [Math.min(...rectangles.map((b) => b[1])), Math.max(...rectangles.map((b) => b[1]))]);
    same2(family.bottomRange, [Math.min(...rectangles.map((b) => b[3])), Math.max(...rectangles.map((b) => b[3]))]);
    return family;
  }));
  if (groups.some((window) => !unique(window.map((f) => [f.horizontalCore, f.horizontalObserved, f.centerIntervalPixels, f.parentComponent]))) || groups.reduce((n, g) => n * g.length, 1) > 4096 || groups.reduce((n, g) => n * g.reduce((sum, f) => sum + f.members.length, 0), 1) > 4096) fail6();
  const selected2 = array(joint.selectedFamilies, 9).map(object4);
  if (selected2.some((family, i) => !groups[i].some((option) => (0, import_node_util3.isDeepStrictEqual)(option, family)))) fail6();
  same2(timing.sourceSeparatorFamilies, selected2);
  const members = product(selected2.map((f) => array(f.members, 1, 4096).map(object4)));
  const variants = array(joint.variantGeometries, members.length).map(object4);
  const digests = array(timing.variantTimingDigests, members.length);
  if (timing.variantCount !== members.length) fail6();
  const first = variants[0], observations = ["regions", "rowGridMeasurements", "pulseChoices"];
  const commonKeys = [
    "state",
    "truthUsed",
    "imageSize",
    "decodedRasterSha256",
    "physicalCalibration",
    "paperSpeedMmPerSecond",
    "panelDurationSeconds",
    "rounding",
    "coordinateSpace",
    "rowPhysicalBoundariesX",
    "rowPanelRanges",
    "rowRecordedRanges",
    "rhythmPhysicalBoundariesX",
    "rhythmPanelRanges",
    "rhythmRange",
    "rhythmOrigin",
    "rhythmMapping",
    "primaryQuarterMeasurements",
    "correspondingColumnConsistency",
    "gridConsistencyMethod",
    "finalPanelMeasurements",
    "rhythmQuarterMeasurements",
    "sourcePulseEdges",
    "sourceGridContext",
    "rowGridMeasurements",
    "gridPixelsPerMmX"
  ];
  const common = Object.fromEntries(commonKeys.map((key) => [key, timing[key]]));
  variants.forEach((variant, index) => {
    observations.forEach((key) => same2(variant[key], first[key]));
    same2(variant.separatorChoices, members[index].map((m) => [m]));
    const projected = {
      ...common,
      version: 4,
      method: "source-joint-corresponding-grid-row-timing-v4",
      nativeExtractionReady: timing.nativeExtractionReady,
      jointGeometry: variant,
      geometryProofEncoding: JOINT_PROOF_ENCODING,
      geometryProofSha256: jointGeometryProofHash(variant),
      sourceSeparators: members[index]
    };
    if (digests[index] !== jointGeometryProofHash(projected)) fail6();
    validateFamilyVariantTiming({ ...projected, sourceInkSupport: timing.sourceInkSupport }, size2, bounds);
  });
  validateEndpointEvidence(joint, groups, first, bounds);
  const context = object4(timing.sourceGridContext), rows = numbers4(context.rowCenters, 4);
  const scales = array(timing.rowGridMeasurements, 4).map((v) => {
    const m = object4(v);
    return number2(m.periodPixels) / number2(m.periodMm);
  });
  const cal = object4(timing.physicalCalibration), pulses = array(first.pulseChoices, 4).map((v) => object4(array(v, 1)[0]));
  const selections = product(groups), checks = array(joint.familyChecks, selections.length).map(object4);
  const admitted = [];
  selections.forEach((selection, fi) => {
    const combinations = product(selection.map((f) => f.members));
    const failures = [];
    combinations.forEach((marks, vi) => {
      const { solutions } = solveJointGeometry(marks.map((m) => [m]), scales, median2(scales), pulses, rows, number2(cal.pixelsPerMmY), number2(timing.paperSpeedMmPerSecond));
      if (solutions.length !== 1) failures.push({ variantIndex: vi, failureReason: "joint-geometry-missing-or-ambiguous" });
    });
    same2(checks[fi], { familyCombinationIndex: fi, variantCombinations: combinations.length, allVariantsPassed: failures.length === 0, failures });
    if (!failures.length) admitted.push(selection);
  });
  if (admitted.length !== 1) fail6();
  same2(selected2, admitted[0]);
}
function validateEndpointEvidence(joint, groups, variant, bounds) {
  const receipt = object4(joint.sourceEndpointEvidence), regions = array(variant.regions, 13).map(object4);
  if (receipt.method !== "source-endpoint-witnessed-separator-decomposition-v1" || receipt.diagnosticOnly !== true || receipt.parentInkMustRemainExcluded !== true || !["separator-components-missing-or-excessive", "joint-geometry-missing-or-ambiguous"].includes(String(receipt.originalFailureReason))) fail6();
  same2(receipt.limits, { minimumReferenceMarkers: 6, minimumReferenceMarkersPerRow: 2, maximumLongRunsPerComponent: 64, maximumEndpointPairsPerComponent: 256 });
  const indices = array(receipt.referenceIndices, 6, 9).map((v) => integer3(v, 0, 8)), heights = numbers4(receipt.referenceHeights, indices.length);
  if (indices.some((v, i) => i > 0 && v <= indices[i - 1]) || [0, 1, 2].some((row) => indices.filter((i) => Math.floor(i / 3) === row).length < 2) || !heightSupported(heights)) fail6();
  indices.forEach((index, i) => {
    const family = object4(array(groups[index], 1)[0]), member = object4(array(family.members, 1)[0]);
    if (member.strokeDecomposition !== void 0 || member.height !== heights[i]) fail6();
  });
  const details = array(receipt.regions, 9 - indices.length).map(object4);
  const changed = groups.map((_, i) => i).filter((i) => !indices.includes(i));
  details.forEach((detail, di) => {
    const index = changed[di], region = regions[index + 4], candidates = array(detail.candidates, 1, 4096).map(object4);
    if (detail.row !== Math.floor(index / 3) || detail.column !== index % 3 + 1) fail6();
    const flattened = groups[index].flatMap((f) => f.members);
    same2(candidates.map(jointGeometryProofHash).sort(), flattened.map(jointGeometryProofHash).sort());
    const evidence = object4(detail.evidence), entries = array(evidence.components, 1, 64).map(object4);
    for (const entry of entries) {
      const parent = object4(entry.parentComponent), box = bounds(parent.bounds);
      if (!array(region.components, 1, 64).some((c) => (0, import_node_util3.isDeepStrictEqual)(c, parent))) fail6();
      const runs = array(entry.sourceLongRuns, 0, 64).map(object4);
      runs.forEach((run, i) => {
        const x = integer3(run.x, box[0], box[2] - 1), top = integer3(run.top, box[1], box[3] - 1), bottom = integer3(run.bottom, top + 1, box[3]);
        if (bottom - top < number2(region.minimumLength) || i > 0 && (x < number2(runs[i - 1].x) || x === runs[i - 1].x && top <= number2(runs[i - 1].bottom))) fail6();
      });
      const tops = [...new Set(runs.map((q) => number2(q.top)))].sort((a, b) => a - b), bottoms = [...new Set(runs.map((q) => number2(q.bottom)))].sort((a, b) => a - b);
      const pairs = product([tops, bottoms]).filter(([top, bottom]) => bottom > top && heightSupported([...heights, bottom - top]));
      if (pairs.length > 256) fail6();
      same2(entry.endpointPairsEnumerated, pairs);
      const items = array(entry.admittedRectangles, 0, 4096).map(object4);
      const own = candidates.filter((c) => (0, import_node_util3.isDeepStrictEqual)(object4(c.strokeDecomposition).parentComponent, parent));
      for (const member of own) {
        const proof = object4(member.strokeDecomposition), core = bounds(member.bounds), requested = numbers4(proof.requestedVerticalBounds, 2);
        if (proof.sourcePixelsAltered !== false || !pairs.some((p) => (0, import_node_util3.isDeepStrictEqual)(p, requested)) || requested[0] > core[1] || requested[1] < core[3] || !heightSupported([...heights, number2(member.height)])) fail6();
        same2(proof.parentInkExclusionBounds, box);
        const upper = runs.filter((q) => number2(q.x) >= core[0] && number2(q.x) < core[2] && q.top === core[1]);
        const lower = runs.filter((q) => number2(q.x) >= core[0] && number2(q.x) < core[2] && q.bottom === core[3]);
        if (!upper.length || !lower.length) fail6();
        same2(proof.upperEndpointWitnesses, upper);
        same2(proof.lowerEndpointWitnesses, lower);
        if (!items.some((item) => (0, import_node_util3.isDeepStrictEqual)(item.candidateBounds, core) && (0, import_node_util3.isDeepStrictEqual)(item.requestedVerticalBounds, requested))) fail6();
      }
      for (const item of items) {
        const core = bounds(item.candidateBounds), requested = numbers4(item.requestedVerticalBounds, 2);
        if (!pairs.some((p) => (0, import_node_util3.isDeepStrictEqual)(p, requested)) || !own.some((m) => (0, import_node_util3.isDeepStrictEqual)(m.bounds, core)) || requested[0] > core[1] || requested[1] < core[3]) fail6();
      }
    }
    if (candidates.some((c) => !entries.some((entry) => (0, import_node_util3.isDeepStrictEqual)(entry.parentComponent, object4(c.strokeDecomposition).parentComponent)))) fail6();
  });
}
function validateFamilyExclusion(entry, family, size2, bounds) {
  const parent = bounds(object4(family.parentComponent).bounds);
  if (entry.kind !== "observed-separator-endpoint-family-parent-footprint" || entry.allEndpointMembersRetained !== true || entry.memberCount !== array(family.members, 1, 4096).length || entry.representativeBounds !== void 0) fail6();
  same2(bounds(entry.bounds), [Math.max(0, parent[0] - 1), parent[1], Math.min(size2[0], parent[2] + 1), parent[3]]);
  same2(entry.parentBounds, parent);
  same2(entry.memberUnionBounds, family.memberUnionBounds);
  same2(entry.horizontalCore, family.horizontalCore);
  same2(entry.centerIntervalPixels, family.centerIntervalPixels);
}

// src/lib/digitizer/source-grid-contract.ts
var fail7 = () => {
  throw new EvidenceContractError("invalid_source_grid_evidence", "Source-grid timing and ink must retain matching source identities, physical support and explicit gaps.");
};
function object5(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail7();
  return value;
}
function numbers5(value, count) {
  if (!Array.isArray(value) || value.length !== count || value.some((v) => typeof v !== "number" || !Number.isFinite(v))) return fail7();
  return value;
}
function objects(value, count) {
  if (!Array.isArray(value) || value.length !== count) return fail7();
  return value.map(object5);
}
function hash6(value) {
  return typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
}
function equal2(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
function validateGridPositionMethod(grid, height, seedCount, nodeCount, observedCount) {
  const legacy = "unoccluded-major-grid-ridges-v1";
  const fractional = "unoccluded-major-grid-fractional-seed-ridges-v2";
  const chromatic = "unoccluded-binary-support-chromatic-grid-ridges-v1";
  const seedMethod = "bounded-half-height-weighted-source-profile-v1";
  const positionMethod = "positive-source-channel-range-within-unchanged-half-height-support-v1";
  if (![legacy, fractional, chromatic].includes(String(grid.method))) fail7();
  const refined = grid.method === fractional || grid.method === chromatic && grid.priorMethod === fractional;
  if (refined) {
    const seed = object5(grid.seedObservation);
    if (grid.seedObservationMethod !== seedMethod || grid.integerSpacingRefused !== true || seed.version !== 1 || seed.method !== seedMethod || seed.integerSpacingRefused !== true || seed.sourceProfileLength !== height || !hash6(seed.sourceProfileSha256)) fail7();
    const original = numbers5(seed.originalRows, seedCount), centers = numbers5(seed.refinedRows, seedCount);
    if (!Array.isArray(seed.supportBounds) || seed.supportBounds.length !== seedCount) fail7();
    const supports = seed.supportBounds.map((v) => numbers5(v, 2));
    const period = Number(grid.majorPeriodPixels);
    for (let i = 0; i < seedCount; i++) {
      const [lo, hi] = supports[i];
      if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || lo <= 0 || hi >= height || hi <= lo || hi - lo > 0.4 * period || !Number.isSafeInteger(original[i]) || original[i] < lo || original[i] >= hi || centers[i] < lo || centers[i] > hi - 1 || i > 0 && (original[i] <= original[i - 1] || centers[i] <= centers[i - 1])) fail7();
    }
    const consistent = (rows) => rows.slice(1).filter((v, i) => {
      const gap = v - rows[i], ratio = gap / period, lower = Math.floor(ratio);
      const multiple = ratio - lower === 0.5 ? lower + lower % 2 : Math.round(ratio);
      return multiple >= 1 && multiple <= 4 && Math.abs(gap - multiple * period) <= 2;
    }).length / (seedCount - 1);
    if (consistent(original) >= 0.9 || consistent(centers) < 0.9 || !equal2(numbers5(grid.seedReferenceBoundsY, 2), [centers[0], centers.at(-1)])) fail7();
  } else if (["seedObservation", "seedObservationMethod", "integerSpacingRefused"].some((k) => grid[k] !== void 0)) fail7();
  if (grid.method === chromatic) {
    const position = object5(grid.ridgePositionEvidence);
    if (![legacy, fractional].includes(String(grid.priorMethod)) || grid.priorState !== "unresolved" || grid.priorReason !== "Rows disagree with shared displacement by more than one pixel." || grid.positionMethod !== positionMethod || grid.binarySupportUnchanged !== true || position.version !== 1 || position.method !== positionMethod || position.binarySupportUnchanged !== true || position.sourceWindowWidth !== 65 || position.channelRangeMinimum !== 18 || position.brightnessMinimum !== 150 || position.weightNormalization !== "subtract-local-profile-minimum" || position.observedPositionCount !== observedCount || !equal2(numbers5(position.supportShape, 3), [seedCount, nodeCount, 2]) || ![
      "supportBoundsSha256",
      "windowBoundsSha256",
      "sourceProfilesSha256",
      "binaryPositionsSha256",
      "positionsSha256",
      "finiteMaskSha256"
    ].every((k) => hash6(position[k]))) fail7();
  } else if (["ridgePositionEvidence", "positionMethod", "binarySupportUnchanged", "priorMethod", "priorState", "priorReason"].some((k) => grid[k] !== void 0)) fail7();
}
function validateSourceGridConversion(fidelity, timing, size2) {
  const proof = object5(fidelity.sourceGridConversion);
  const interval = numbers5(proof.sourceInterval, 2), expectedInterval = numbers5(timing.rhythmRange, 2);
  if (proof.version !== 1 || proof.method !== "source-grid-rhythm-coordinate-conversion-v1" || proof.decodedRasterSha256 !== timing.decodedRasterSha256 || !equal2(numbers5(proof.imageSize, 2), size2) || !equal2(interval, expectedInterval) || ["sourcePathChanged", "sourceTimingChanged", "validityChanged", "sourceImageChanged", "extrapolationUsed", "truthUsed"].some((k) => proof[k] !== false)) fail7();
  if (proof.state === "unavailable") {
    if (typeof proof.reason !== "string" || !proof.reason.trim() || proof.reason.length > 300 || ["grid", "paperPathSha256", "mappedSourceColumns"].some((k) => proof[k] !== void 0)) fail7();
    return;
  }
  if (proof.state !== "applied" || proof.reason !== void 0 || proof.mapping !== "paper_y = source_y - displacement(source_x)" || proof.interpolation !== "piecewise-linear-no-extrapolation" || proof.pathEncoding !== "float64-le-paper-y-by-source-column-v1" || !["columnsSha256", "sourcePathSha256", "paperPathSha256", "validitySha256"].every((k) => hash6(proof[k]))) fail7();
  const width = interval[1] - interval[0];
  const integer4 = (value, minimum, maximum) => {
    if (!Number.isSafeInteger(value) || Number(value) < minimum || Number(value) > maximum) fail7();
    return Number(value);
  };
  const mapped = integer4(proof.mappedSourceColumns, 1, width);
  integer4(proof.unmappedValidOffCanvasColumns, 0, size2[0] - mapped);
  for (const key of ["originalMedianPixels", "paperMedianPixels"]) {
    if (typeof proof[key] !== "number" || !Number.isFinite(proof[key]) || Number(proof[key]) < 0 || Number(proof[key]) >= size2[1]) fail7();
  }
  if (typeof proof.sourceInverseMaximumErrorPixels !== "number" || !Number.isFinite(proof.sourceInverseMaximumErrorPixels) || proof.sourceInverseMaximumErrorPixels < 0 || proof.sourceInverseMaximumErrorPixels > 1e-12) fail7();
  if (fidelity.sourceRhythmRefinement !== void 0) {
    const refinement = object5(fidelity.sourceRhythmRefinement);
    if (proof.sourcePathSha256 !== refinement.refinedPathSha256 || proof.columnsSha256 !== refinement.columnsSha256 || mapped !== refinement.refinedValidColumns) fail7();
  }
  const grid = object5(proof.grid);
  const nodeCount = integer4(grid.nodeCount, 5, Math.ceil(width / 64) + 1);
  const seedCount = integer4(grid.seedRowCount, 8, size2[1]);
  const rowCount = integer4(grid.completeRowCount, 8, seedCount);
  const x = numbers5(grid.xNodes, nodeCount), displacement = numbers5(grid.displacementAtNodes, nodeCount);
  const reference = numbers5(grid.referenceGridY, rowCount), seedBounds = numbers5(grid.seedReferenceBoundsY, 2);
  if (grid.state !== "supported" || grid.reason !== null || grid.candidateSignalOrTruthUsed !== false || grid.maximumAllowedOccludedColumnFraction !== 0.1 || grid.supportDenominator !== "Seeds not directly observed to be dark-occluded; failed or unavailable ridge observations remain in denominator" || !positivePhysicalValue(grid.majorPeriodPixels) || Math.abs(grid.majorPeriodPixels - 5 * Number(fidelity.pixelsPerMm)) > 1e-9 || !equal2(numbers5(grid.boundsX, 2), [0, width - 1]) || x[0] !== interval[0] || x.at(-1) !== interval[1] - 1 || x.some((v, i) => !Number.isSafeInteger(v) || i > 0 && (v <= x[i - 1] || v - x[i - 1] > 64)) || reference.some((v, i) => v < 0 || v >= size2[1] || i > 0 && v <= reference[i - 1]) || !equal2(numbers5(grid.referenceBoundsY, 2), [reference[0], reference.at(-1)]) || seedBounds[0] < 0 || seedBounds[1] >= size2[1] || seedBounds[1] <= seedBounds[0] || reference.at(-1) - reference[0] < 0.75 * (seedBounds[1] - seedBounds[0])) fail7();
  const observed = numbers5(grid.observedRowsPerNode, nodeCount), eligible = numbers5(grid.eligibleRowsPerNode, nodeCount);
  for (let j = 0; j < nodeCount; j++) {
    integer4(eligible[j], rowCount, seedCount);
    integer4(observed[j], rowCount, eligible[j]);
  }
  const conditional = Math.min(...observed.map((v, i) => v / eligible[i]));
  const allSeeds = Math.min(...observed.map((v) => v / seedCount));
  if (conditional < 0.8 || grid.minimumNodeSupportFraction !== conditional || grid.minimumAllSeedSupportFraction !== allSeeds) fail7();
  validateGridPositionMethod(grid, size2[1], seedCount, nodeCount, observed.reduce((sum, v) => sum + v, 0));
  if (!Array.isArray(grid.observedGridY) || grid.observedGridY.length !== rowCount) fail7();
  const rows = grid.observedGridY.map((row) => numbers5(row, nodeCount));
  let residual = 0;
  for (let j = 0; j < nodeCount; j++) {
    const delta = rows.map((row, i) => {
      if (row[j] < 0 || row[j] >= size2[1] || row[0] !== reference[i] || i > 0 && row[j] <= rows[i - 1][j]) fail7();
      return row[j] - reference[i];
    }).sort((a, b) => a - b);
    const median4 = rowCount % 2 ? delta[Math.floor(rowCount / 2)] : (delta[rowCount / 2 - 1] + delta[rowCount / 2]) / 2;
    if (Math.abs(median4 - displacement[j]) > 1e-10 || j > 0 && Math.abs((displacement[j] - displacement[j - 1]) / (x[j] - x[j - 1])) > 0.25) fail7();
    residual = Math.max(residual, ...delta.map((v) => Math.abs(v - displacement[j])));
  }
  if (residual > 1 || typeof grid.maxRowResidualPixels !== "number" || !Number.isFinite(grid.maxRowResidualPixels) || Math.abs(grid.maxRowResidualPixels - residual) > 1e-10 || grid.endpointDisplacementPixels !== displacement.at(-1)) fail7();
}
function validateSourceGridEvidence(fidelity, expected) {
  if (fidelity.sourcePanelTiming === void 0 && fidelity.sourceInkEvidence === void 0 && fidelity.rhythmFidelityDomain === void 0 && fidelity.sourceTransitionEvidence === void 0 && fidelity.sourceRhythmRefinement === void 0 && fidelity.sourceGridConversion === void 0 && fidelity.sourceRhythmContinuity === void 0 && fidelity.sourceSeparatorPublication === void 0 && !["source-label-separator-local-grid-supported-ink-v2", "source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(String(fidelity.method)) && !expected) return;
  const timing = object5(fidelity.sourcePanelTiming), ink = object5(fidelity.sourceInkEvidence);
  const consensusTiming = timing.version === 3 && timing.method === "source-separator-window-consensus-timing-v3";
  const consensusInk = ink.version === 3 && ink.method === "neutral-source-ink-with-separator-consensus-exclusions-v4";
  const familyTiming = timing.version === 5 && timing.method === "source-endpoint-family-corresponding-grid-row-timing-v5";
  const familyInk = ink.version === 5 && ink.method === "neutral-source-ink-with-endpoint-family-parent-exclusions-v6";
  const jointTiming = familyTiming || timing.version === 4 && timing.method === "source-joint-corresponding-grid-row-timing-v4";
  const jointInk = familyInk || ink.version === 4 && ink.method === "neutral-source-ink-with-joint-full-footprint-exclusions-v5";
  const pulseExcluded = jointInk || consensusInk || ink.version === 2 && ink.method === "neutral-source-ink-with-observed-calibration-exclusions-v3";
  const identity2 = object5(timing.sourceIdentity);
  const size2 = numbers5(timing.imageSize, 2);
  if (size2.some((v) => !Number.isSafeInteger(v) || v <= 0) || !equal2(size2, numbers5(ink.imageSize, 2)) || !hash6(timing.decodedRasterSha256) || ink.decodedRasterSha256 !== timing.decodedRasterSha256 || !hash6(identity2.sourceRasterFileSha256) || !hash6(identity2.calibrationSourceSha256) || identity2.coordinateSpace !== "working" || consensusTiming !== consensusInk || jointTiming !== jointInk || familyTiming !== familyInk || jointTiming !== ["source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(String(fidelity.method)) || familyTiming !== (fidelity.method === "source-label-endpoint-family-row-grid-supported-ink-v5") || !consensusTiming && !jointTiming && (timing.version !== 2 || timing.method !== "source-separator-local-grid-timing-v2" || timing.separatorWindowConsensus !== void 0) || timing.state !== "source_supported" || timing.panelDurationSeconds !== 2.5 || timing.truthUsed !== false || timing.rhythmMapping !== (jointTiming ? "four-local-grid-quarters-shared-baseline-v2" : "four-contiguous-panels-common-baseline-v1") || !positivePhysicalValue(timing.paperSpeedMmPerSecond) || !pulseExcluded && !(ink.version === 1 && ink.method === "neutral-source-ink-with-named-token-exclusions-v2") || ink.thresholdMaximumChannelBelow !== 160 || ink.supportRadiusPixels !== 1 || ink.truthUsed !== false || ink.gapsPreserved !== true || !Number.isSafeInteger(ink.removedBlackPixels) || Number(ink.removedBlackPixels) < 0 || Number(ink.removedBlackPixels) > size2[0] * size2[1]) fail7();
  if (jointInk && !["excludedMaskSha256", "sourceSupportSha256", "sourceEvidenceSha256"].every((k) => hash6(ink[k]))) fail7();
  if (expected && (!equal2(size2, expected.imageSize) || identity2.sourceRasterFileSha256 !== expected.sourceRasterFileSha256 || identity2.calibrationSourceSha256 !== expected.calibrationSourceSha256)) fail7();
  if (ink.annotationExclusion !== void 0 || identity2.annotationMaskFileSha256 !== void 0 || expected?.annotationMaskFileSha256 !== void 0) {
    const exclusion = object5(ink.annotationExclusion);
    if (!["source-pixel-mask-before-vectorization-v1", "source-colour-seeds-before-vectorization-v2"].includes(String(exclusion.method)) || !hash6(exclusion.maskFileSha256) || !hash6(exclusion.decodedMaskSha256) || exclusion.maskFileSha256 !== identity2.annotationMaskFileSha256 || expected?.annotationMaskFileSha256 !== void 0 && exclusion.maskFileSha256 !== expected.annotationMaskFileSha256 || !equal2(size2, numbers5(exclusion.imageSize, 2)) || exclusion.coordinateSpace !== "working" || exclusion.pixelExclusionApplied !== true || exclusion.gapsPreserved !== true || !Number.isSafeInteger(exclusion.excludedPixels) || Number(exclusion.excludedPixels) < 0 || Number(exclusion.excludedPixels) > size2[0] * size2[1] || !Number.isSafeInteger(exclusion.removedBlackPixels) || Number(exclusion.removedBlackPixels) < 0 || Number(exclusion.removedBlackPixels) > Number(exclusion.excludedPixels) || Number(exclusion.removedBlackPixels) > Number(ink.removedBlackPixels)) fail7();
    if (exclusion.method === "source-colour-seeds-before-vectorization-v2" && (!Number.isSafeInteger(exclusion.inputExcludedPixels) || Number(exclusion.inputExcludedPixels) < Number(exclusion.excludedPixels) || Number(exclusion.inputExcludedPixels) > size2[0] * size2[1] || !hash6(exclusion.appliedMaskSha256) || exclusion.colourRule !== "red-blue-source-pixel-rule-v1")) fail7();
  }
  const calibration = object5(timing.physicalCalibration);
  const reconciliation = object5(calibration.reconciliation);
  if (calibration.detected !== true || !unitFraction(calibration.confidence) || calibration.confidence < 0.35 || !["pixelsPerMmX", "pixelsPerMmY", "gainMmPerMv"].every((k) => positivePhysicalValue(calibration[k])) || calibration.paperSpeedMmPerSecond !== timing.paperSpeedMmPerSecond || reconciliation.state !== "corroborated_inference" || reconciliation.quantitativeBlocked !== false || fidelity.sourcePanelTimingDetected !== true || fidelity.rhythmSourceTimingDetected !== true || object5(fidelity.leadLabelValidation).semanticIdentityConfirmed !== true || object5(fidelity.rhythmLeadValidation).semanticIdentityConfirmed !== true) fail7();
  const bounds = (raw) => {
    const box = numbers5(raw, 4);
    if (!box.every(Number.isSafeInteger) || box[0] < 0 || box[1] < 0 || box[2] <= box[0] || box[3] <= box[1] || box[2] > size2[0] || box[3] > size2[1]) fail7();
    return box;
  };
  if (jointTiming) {
    if (familyTiming) validateFamilySourceTiming(timing, size2, bounds);
    else validateJointSourceTiming(timing, size2, bounds);
    const metrics = object5(fidelity.leadMetrics);
    const leadRows = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]];
    for (const [row, names2] of leadRows.entries()) for (const [column, name] of names2.entries()) {
      const metric = object5(metrics[name]);
      const interval = name === "II" ? numbers5(timing.rhythmRange, 2) : numbers5(timing.rowPanelRanges[row][column], 2);
      if (!Number.isSafeInteger(metric.sourceStartPixel) || !Number.isSafeInteger(metric.sourceEndPixel) || Number(metric.sourceStartPixel) < interval[0] || Number(metric.sourceEndPixel) > interval[1] || Number(metric.sourceStartPixel) >= Number(metric.sourceEndPixel)) fail7();
    }
  }
  const rawRanges = jointTiming ? timing.rhythmPanelRanges : timing.panelRanges;
  if (!Array.isArray(rawRanges) || rawRanges.length !== 4) fail7();
  const ranges = rawRanges.map((v) => numbers5(v, 2));
  if (ranges.some(([a, b], i) => !Number.isSafeInteger(a) || !Number.isSafeInteger(b) || a < 0 || b <= a || b > size2[0] || i > 0 && a !== ranges[i - 1][1]) || !equal2(numbers5(timing.rhythmRange, 2), [ranges[0][0], ranges[3][1]])) fail7();
  if (fidelity.rhythmFidelityDomain !== void 0) {
    const domain = object5(fidelity.rhythmFidelityDomain);
    const interval = numbers5(domain.sourceInterval, 2);
    const rhythm = object5(object5(fidelity.leadMetrics).II);
    if (domain.method !== "source-confirmed-recorded-interval-v1" || !equal2(interval, numbers5(timing.rhythmRange, 2)) || domain.expectedColumns !== interval[1] - interval[0] || domain.missingColumnsCountAgainstCoverage !== true || !unitFraction(rhythm.coverage) || !Number.isSafeInteger(rhythm.sourceStartPixel) || !Number.isSafeInteger(rhythm.sourceEndPixel) || Number(rhythm.sourceStartPixel) < interval[0] || Number(rhythm.sourceEndPixel) > interval[1] || Number(rhythm.sourceEndPixel) <= Number(rhythm.sourceStartPixel)) fail7();
  }
  if (fidelity.sourceRhythmContinuity !== void 0 || ["source-label-separator-local-grid-supported-ink-v2", "source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(String(fidelity.method))) {
    validateSourceRhythmContinuity(fidelity, timing, size2);
  }
  if (fidelity.sourceTransitionEvidence !== void 0 || fidelity.method === "source-label-separator-local-grid-supported-ink-v3" || jointTiming) {
    validateSourceTransitions(fidelity.sourceTransitionEvidence, timing, size2, bounds);
  }
  if (fidelity.sourceGridConversion !== void 0) {
    validateSourceGridConversion(fidelity, timing, size2);
  }
  if (fidelity.sourceRhythmRefinement !== void 0) {
    const refinement = object5(fidelity.sourceRhythmRefinement);
    const interval = numbers5(refinement.sourceInterval, 2);
    const box = bounds(refinement.traceBounds);
    const count = (key, limit) => {
      const value = refinement[key];
      if (!Number.isSafeInteger(value) || Number(value) < 0 || Number(value) > limit) fail7();
      return Number(value);
    };
    if (refinement.version !== 1 || refinement.method !== "source-connected-rhythm-refinement-v1" || refinement.decodedRasterSha256 !== timing.decodedRasterSha256 || !equal2(numbers5(refinement.imageSize, 2), size2) || !equal2(interval, numbers5(timing.rhythmRange, 2)) || box[0] > interval[0] || box[2] < interval[1] || refinement.supportThreshold !== 0.24 || refinement.supportRadiusPixels !== 1 || refinement.retainedBlurMarginPixels !== 1 || refinement.transitionScale !== 2 || refinement.displacementRewardPerPixel !== 0.03 || refinement.pathEncoding !== "int32-le-y-by-source-column-v1" || !["columnsSha256", "originalPathSha256", "refinedPathSha256"].every((key) => hash6(refinement[key])) || refinement.oldGapsRecovered !== 0 || refinement.sourceEvidenceChanged !== false || refinement.primaryAnchorsChanged !== false || refinement.sourceTimingChanged !== false || refinement.truthUsed !== false) fail7();
    const pixels = (box[2] - box[0]) * (box[3] - box[1]);
    const components = count("componentCount", pixels + 1);
    if (components < 1) fail7();
    count("seededComponentCount", components - 1);
    count("removedPreferencePixels", pixels);
    count("changedRecordedColumns", interval[1] - interval[0]);
    const original = count("originalValidColumns", interval[1] - interval[0]);
    const refined = count("refinedValidColumns", original);
    const lost = numbers5(refinement.newlyLostColumns, original - refined);
    if (lost.some((value, index) => !Number.isSafeInteger(value) || value < interval[0] || value >= interval[1] || index > 0 && value <= lost[index - 1])) fail7();
  }
  const gridScale = (measurements) => {
    const rows = objects(measurements, 4);
    const scales = rows.map((m) => {
      if (!positivePhysicalValue(m.periodPixels) || ![1, 5].includes(Number(m.periodMm)) || !unitFraction(m.confidence) || m.confidence < 0.18) fail7();
      const scale2 = Number(m.periodPixels) / Number(m.periodMm);
      if (scale2 < 1 || scale2 > 40) fail7();
      return scale2;
    }).sort((a, b) => a - b);
    const median4 = (scales[1] + scales[2]) / 2;
    if ((scales[3] - scales[0]) / median4 > 0.02) fail7();
    return median4;
  };
  const scale = gridScale(timing.rowGridMeasurements);
  if (!positivePhysicalValue(timing.gridPixelsPerMmX) || Math.abs(scale - timing.gridPixelsPerMmX) > 1e-9 || Math.abs(scale - Number(calibration.pixelsPerMmX)) / scale > 0.15) fail7();
  if (!jointTiming) {
    const local = object5(timing.finalPanelLocalGrid), localScale = gridScale(local.measurements);
    if (local.method !== "four-row-local-grid-with-calibrated-speed-v1" || !positivePhysicalValue(local.pixelsPerMm) || Math.abs(localScale - local.pixelsPerMm) > 1e-9 || !positivePhysicalValue(local.physicalEndX) || Math.round(local.physicalEndX) !== ranges[3][1] || !positivePhysicalValue(local.nominalExtrapolatedEndX) || Math.abs(local.physicalEndX - local.nominalExtrapolatedEndX) / (local.nominalExtrapolatedEndX - ranges[3][0]) > 0.0301 || Math.abs(ranges[3][1] - ranges[3][0] - localScale * Number(timing.paperSpeedMmPerSecond) * 2.5) > 1) fail7();
  }
  const families = familyTiming ? objects(timing.sourceSeparatorFamilies, 9) : void 0;
  const separators = familyTiming ? [] : objects(timing.sourceSeparators, 9);
  separators.forEach((mark, i) => {
    const box = bounds(mark.bounds);
    if (mark.row !== Math.floor(i / 3) || mark.column !== 1 + i % 3 || !unitFraction(mark.minimumBlackColumnSupport) || mark.minimumBlackColumnSupport < 0.8 || !positivePhysicalValue(mark.centerX) || mark.centerX < box[0] || mark.centerX >= box[2]) fail7();
  });
  const pulses = objects(timing.sourcePulseEdges, 4);
  pulses.forEach((mark, i) => {
    const box = bounds(mark.bounds);
    if (mark.row !== i || !unitFraction(mark.minimumBlackColumnSupport) || mark.minimumBlackColumnSupport < 0.65 || !positivePhysicalValue(mark.centerX) || mark.centerX < box[0] || mark.centerX >= box[2]) fail7();
  });
  const consensusSeparators = consensusTiming ? validateSeparatorConsensus(timing, size2, bounds) : void 0;
  const pulseRowBounds = [];
  if (pulseExcluded) {
    const centers = numbers5(objects(timing.rowGridMeasurements, 4).map((m) => m.rowCenter), 4);
    if (centers[0] < 0 || centers[3] >= size2[1] || centers.some((v, i) => i > 0 && v <= centers[i - 1])) fail7();
    pulseRowBounds.push(0, ...centers.slice(0, 3).map((v, i) => Math.ceil((v + centers[i + 1]) / 2)), size2[1]);
  }
  objects(timing.sourceInkSupport, 16).forEach((m, i) => {
    if (m.row !== Math.floor(i / 4) || m.column !== i % 4 || !unitFraction(m.fraction) || m.fraction < 0.2) fail7();
  });
  const names = ["I", "aVR", "V1", "V4", "II", "aVL", "V2", "V5", "III", "aVF", "V3", "V6", "II"];
  objects(ink.exclusionBoxes, pulseExcluded ? 26 : 22).forEach((entry, i) => {
    const box = bounds(entry.bounds);
    if (i < 13) {
      const original = bounds(entry.originalVerificationCrop);
      if (entry.kind !== "verified-label-crop" || entry.lead !== names[i] || typeof entry.tightenedToObservedNamedOcrBox !== "boolean" || box[0] < original[0] || box[1] < original[1] || box[2] > original[2] || box[3] > original[3]) fail7();
      if (entry.tightenedToObservedNamedOcrBox) {
        const anchor = object5(entry.sourceAnchor);
        if (anchor.lead !== entry.lead || !unitFraction(anchor.confidence) || anchor.confidence < 0.65 || !["x", "y", "width", "height"].every((k) => typeof anchor[k] === "number" && Number.isFinite(anchor[k])) || !positivePhysicalValue(anchor.width) || !positivePhysicalValue(anchor.height)) fail7();
        const expectedBox = [
          Math.max(original[0], Math.floor(Number(anchor.x)) - 2),
          Math.max(original[1], Math.floor(Number(anchor.y) - Number(anchor.height) / 2) - 2),
          Math.min(original[2], Math.ceil(Number(anchor.x) + Number(anchor.width)) + 2),
          Math.min(original[3], Math.ceil(Number(anchor.y) + Number(anchor.height) / 2) + 2)
        ];
        if (!equal2(box, expectedBox)) fail7();
      } else if (!equal2(box, original)) fail7();
    } else if (i < 22) {
      if (families) {
        validateFamilyExclusion(entry, families[i - 13], size2, bounds);
        return;
      }
      const original = bounds(separators[i - 13].bounds);
      const group = consensusSeparators?.[i - 13];
      if (group) {
        const union = bounds(group.unionBounds);
        if (entry.kind !== "observed-separator-consensus-union" || !equal2(bounds(entry.representativeBounds), original) || entry.sourceObservationCount !== group.observations.length || !equal2(numbers5(entry.centerIntervalPixels, 2), numbers5(group.centerIntervalPixels, 2)) || !equal2(box, [Math.max(0, union[0] - 1), union[1], Math.min(size2[0], union[2] + 1), union[3]])) fail7();
      } else if (jointTiming) {
        const footprint = bounds(separators[i - 13].observedBounds);
        if (entry.kind !== "observed-separator-joint-full-footprint" || !equal2(bounds(entry.representativeBounds), original) || !equal2(bounds(entry.observedBounds), footprint) || !equal2(numbers5(entry.centerIntervalPixels, 2), numbers5(separators[i - 13].centerIntervalPixels, 2)) || !equal2(box, [Math.max(0, footprint[0] - 1), footprint[1], Math.min(size2[0], footprint[2] + 1), footprint[3]])) fail7();
      } else if (entry.kind !== "observed-separator" || !equal2(
        box,
        [Math.max(0, original[0] - 1), original[1], Math.min(size2[0], original[2] + 1), original[3]]
      )) fail7();
    } else {
      const row = i - 22, pulse = pulses[row], core = bounds(pulse.bounds);
      const original = jointTiming ? bounds(pulse.observedBounds) : core;
      if (entry.kind !== (jointTiming ? "observed-calibration-full-edge-columns" : "observed-calibration-edge-columns") || entry.row !== row || jointTiming && !equal2(bounds(entry.coreBounds), core) || !equal2(bounds(entry.observedBounds), original) || entry.observedCenterX !== pulse.centerX || pulse.centerX !== (core[0] + core[2] - 1) / 2 || entry.minimumBlackColumnSupport !== pulse.minimumBlackColumnSupport || original[1] < pulseRowBounds[row] || original[3] > pulseRowBounds[row + 1] || entry.horizontalMarginPixels !== 1 || entry.verticalExtent !== "adjacent-source-row-midpoints" || entry.reason !== "calibration-edge-is-not-waveform" || entry.originalTimeCoordinatesPreserved !== true || !equal2(box, [
        Math.max(0, original[0] - 1),
        pulseRowBounds[row],
        Math.min(size2[0], original[2] + 1),
        pulseRowBounds[row + 1]
      ])) fail7();
    }
  });
  validateSourceSeparatorPublication(fidelity, timing, ink, size2);
}
function validateSourceTransitions(value, timing, size2, bounds) {
  const receipt = object5(value), paths = object5(receipt.paths);
  const names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "rhythm II"];
  if (receipt.version !== 1 || receipt.method !== "verified-source-transition-gaps-v1" || receipt.decodedRasterSha256 !== timing.decodedRasterSha256 || !equal2(numbers5(receipt.imageSize, 2), size2) || Object.keys(paths).length !== names.length || names.some((name) => !Object.hasOwn(paths, name))) fail7();
  const rows = { I: 0, aVR: 0, V1: 0, V4: 0, II: 1, aVL: 1, V2: 1, V5: 1, III: 2, aVF: 2, V3: 2, V6: 2 };
  for (const name of names) {
    const interval = (timing.version === 4 || timing.version === 5) && name !== "rhythm II" ? numbers5(timing.rowRecordedRanges[rows[name]], 2) : numbers5(timing.rhythmRange, 2);
    const [lo, hi] = interval;
    const proof = object5(paths[name]);
    if (proof.version !== 1 || proof.method !== receipt.method || !equal2(numbers5(proof.sourceInterval, 2), interval) || proof.supportRadiusPixels !== 1 || proof.minimumDisplacementExclusivePixels !== 3 || proof.evidenceThreshold !== 0.24 || proof.minimumVerticalSupportFraction !== 0.35 || proof.horizontalMarginPixels !== 3 || proof.pathModified !== false || proof.existingGapsPreserved !== true || proof.truthUsed !== false || !Array.isArray(proof.unsupportedTransitions) || !Array.isArray(proof.removedSourceColumns)) fail7();
    const removed = /* @__PURE__ */ new Set();
    let previousColumn = -1;
    for (const raw of proof.unsupportedTransitions) {
      const transition = object5(raw);
      const from = numbers5(transition.fromSourcePixel, 2), to = numbers5(transition.toSourcePixel, 2);
      const support = transition.verticalSupportFraction, jump = Math.abs(to[1] - from[1]);
      if ([...from, ...to].some((v) => !Number.isSafeInteger(v)) || from[0] < lo || to[0] >= hi || to[0] !== from[0] + 1 || from[0] <= previousColumn || from[1] < 0 || to[1] < 0 || from[1] >= size2[1] || to[1] >= size2[1] || jump <= 3 || transition.displacementPixels !== jump || !unitFraction(support) || support >= 0.35 || !equal2(bounds(transition.evidenceWindowBounds), [
        Math.max(lo, from[0] - 3),
        Math.min(from[1], to[1]),
        Math.min(hi, to[0] + 4),
        Math.max(from[1], to[1]) + 1
      ])) fail7();
      previousColumn = from[0];
      removed.add(from[0]);
      removed.add(to[0]);
    }
    const columns = numbers5(proof.removedSourceColumns, proof.removedSourceColumns.length);
    if (!equal2(columns, [...removed].sort((a, b) => a - b))) fail7();
  }
}
function sameEvidence(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => sameEvidence(v, b[i]));
  }
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  const left = a, right = b;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((k) => Object.hasOwn(right, k) && sameEvidence(left[k], right[k]));
}
function roundSourcePixel(value) {
  const floor = Math.floor(value), fraction = value - floor;
  return fraction > 0.5 || fraction === 0.5 && floor % 2 !== 0 ? floor + 1 : floor;
}
function validateSeparatorConsensus(timing, size2, bounds) {
  const receipt = object5(timing.separatorWindowConsensus);
  const radius = Number(receipt.radiusPixels), font = Number(receipt.fontHeightPixels);
  if (receipt.version !== 1 || receipt.method !== "bounded-source-separator-window-consensus-v1" || !Number.isSafeInteger(receipt.radiusPixels) || radius < 1 || radius > 64 || !positivePhysicalValue(receipt.fontHeightPixels) || radius !== roundSourcePixel(font * 0.25) || receipt.windowRadiusFraction !== 0.25 || receipt.truthUsed !== false || receipt.selectionRule !== "minimum-absolute-offset-negative-first" || receipt.allPublishedTimingAndPulsesIdentical !== true || receipt.maximumCenterIntervalPixels !== 1) fail7();
  const offsets = numbers5(receipt.offsetsAttempted, radius * 2 + 1);
  if (offsets.some((v, i) => v !== i - radius) || !Array.isArray(receipt.successfulOffsets)) fail7();
  const successful = numbers5(receipt.successfulOffsets, receipt.successfulOffsets.length);
  if (successful.length < 2 || successful.some((v, i) => !Number.isSafeInteger(v) || v < -radius || v > radius || v === 0 || i > 0 && v <= successful[i - 1]) || !successful.some((v, i) => i > 0 && v - successful[i - 1] === 1)) fail7();
  const selected2 = [...successful].sort((a, b) => Math.abs(a) - Math.abs(b) || a - b)[0];
  if (receipt.selectedOffsetPixels !== selected2) fail7();
  const attempts = objects(receipt.attempts, offsets.length);
  attempts.forEach((attempt, i) => {
    const accepted = successful.includes(offsets[i]), counts = numbers5(attempt.windowCandidateCounts, 9);
    if (attempt.offsetPixels !== offsets[i] || counts.some((v) => v !== 0 && v !== 1) || attempt.state !== (accepted ? "source_supported" : "unresolved") || (accepted ? attempt.failureReason !== null || counts.some((v) => v !== 1) : typeof attempt.failureReason !== "string" || attempt.failureReason.length === 0)) fail7();
  });
  if (attempts[radius].failureReason !== "source-separator-missing-or-ambiguous") fail7();
  const proposals = objects(receipt.timingProposals, successful.length);
  const boundaryProposals = proposals.map((proposal, i) => {
    if (proposal.offsetPixels !== successful[i] || !sameEvidence(proposal.panelRanges, timing.panelRanges) || !sameEvidence(proposal.rhythmRange, timing.rhythmRange) || !sameEvidence(proposal.sourcePulseEdges, timing.sourcePulseEdges)) fail7();
    if (!Array.isArray(proposal.rowBoundariesX) || proposal.rowBoundariesX.length !== 3) fail7();
    const rows = proposal.rowBoundariesX.map((v) => numbers5(v, 5));
    if (successful[i] === selected2 && !sameEvidence(rows, timing.rowBoundariesX)) fail7();
    return rows;
  });
  if (!Array.isArray(receipt.rowBoundaryIntervalsPixels) || receipt.rowBoundaryIntervalsPixels.length !== 3) fail7();
  receipt.rowBoundaryIntervalsPixels.forEach((row, r) => {
    if (!Array.isArray(row) || row.length !== 5) fail7();
    row.forEach((interval, c) => {
      const values = boundaryProposals.map((p) => p[r][c]);
      if (!equal2(numbers5(interval, 2), [Math.min(...values), Math.max(...values)])) fail7();
    });
  });
  const sourceRows = numbers5(objects(timing.rowGridMeasurements, 4).map((m) => m.rowCenter), 4);
  const representatives = objects(timing.sourceSeparators, 9);
  const groups = objects(receipt.sourceSeparators, 9);
  groups.forEach((group, i) => {
    if (group.row !== Math.floor(i / 3) || group.column !== i % 3 + 1) fail7();
    const observations = objects(group.observations, successful.length);
    const rectangles = observations.map((observation, j) => {
      const box = bounds(observation.bounds), offset = successful[j], center = sourceRows[Math.floor(i / 3)];
      if (observation.offsetPixels !== offset || observation.row !== group.row || observation.column !== group.column || observation.centerX !== (box[0] + box[2] - 1) / 2 || !unitFraction(observation.minimumBlackColumnSupport) || observation.minimumBlackColumnSupport < 0.8 || box[2] - box[0] < Math.max(3, roundSourcePixel(font * 0.08)) || box[2] - box[0] > Math.max(4, roundSourcePixel(font * 0.3)) || box[1] !== Math.max(0, roundSourcePixel(center - font * 0.8) + offset) || box[3] !== Math.min(size2[1], roundSourcePixel(center + font * 0.55) + offset)) fail7();
      if (offset === selected2 && !sameEvidence(
        Object.fromEntries(Object.entries(observation).filter(([key]) => key !== "offsetPixels")),
        representatives[i]
      )) fail7();
      return box;
    });
    const centers = observations.map((m) => Number(m.centerX));
    const interval = [Math.min(...centers), Math.max(...centers)];
    const intersection = [Math.max(...rectangles.map((b) => b[0])), Math.min(...rectangles.map((b) => b[2]))];
    const union = [
      Math.min(...rectangles.map((b) => b[0])),
      Math.min(...rectangles.map((b) => b[1])),
      Math.max(...rectangles.map((b) => b[2])),
      Math.max(...rectangles.map((b) => b[3]))
    ];
    if (interval[1] - interval[0] > 1 || !equal2(numbers5(group.centerIntervalPixels, 2), interval) || intersection[1] <= intersection[0] || !equal2(numbers5(group.horizontalIntersection, 2), intersection) || !equal2(bounds(group.unionBounds), union)) fail7();
  });
  return groups;
}

// src/lib/digitizer/selection-evidence.ts
var pools = /* @__PURE__ */ new WeakMap();
var GateObservation = class {
  constructor(gates) {
    this.gates = gates;
  }
  check(gate, passed, measurements) {
    this.gates.push({ gate, passed, ...measurements ? { measurements } : {} });
    return passed;
  }
};
var PredicateObservation = class extends GateObservation {
  constructor(recorder, result) {
    super(result.gates);
    this.recorder = recorder;
    this.result = result;
  }
  peer(candidateId) {
    const result = { candidateId, gates: [], passed: false };
    this.result.peers.push(result);
    const observation = new GateObservation(result.gates);
    return {
      check: observation.check.bind(observation),
      finish: (passed) => {
        result.passed = passed;
        return passed;
      }
    };
  }
  finish(passed) {
    this.result.passed = passed;
    this.result.unevaluatedPeerCount = this.result.peerOrder.length - this.result.peers.length;
    const witness = this.result.peers.find((peer) => peer.passed);
    if (witness) this.result.witnessCandidateId = witness.candidateId;
    this.recorder.record(this.result);
    return passed;
  }
};
var SelectionEvidenceRecorder = class {
  constructor() {
    this.predicates = /* @__PURE__ */ new Map();
    this.candidates = [];
  }
  observe(pool, context) {
    pools.set(pool, { recorder: this, context });
  }
  record(value) {
    this.predicates.set(JSON.stringify([value.context, value.predicate, value.candidateId, value.lead]), value);
  }
  snapshot(publication) {
    return structuredClone({
      version: 1,
      method: "evaluated-selection-predicates-v1",
      scope: "before-stability-and-publication",
      shortCircuit: "first-failed-gate-or-first-successful-peer",
      candidates: this.candidates,
      predicates: [...this.predicates.values()],
      publication,
      ...this.fusion ? { fusion: this.fusion } : {}
    });
  }
};
function beginSelectionPredicate(pool, candidateId, lead, predicate) {
  const observed = pools.get(pool);
  if (!observed) return void 0;
  return new PredicateObservation(observed.recorder, {
    context: observed.context,
    predicate,
    candidateId,
    lead,
    peerOrder: pool.map((peer) => peer.id),
    gates: [],
    peers: [],
    passed: false,
    unevaluatedPeerCount: pool.length
  });
}

// src/lib/digitizer/source-photo-fallback.ts
var import_node_child_process = require("node:child_process");
var import_node_crypto4 = require("node:crypto");
var import_node_fs2 = require("node:fs");
var import_node_path2 = __toESM(require("node:path"));
var import_node_util4 = require("node:util");

// src/lib/digitizer/source-photo-contract.ts
var import_node_crypto3 = require("node:crypto");
var import_node_fs = require("node:fs");
var import_node_path = __toESM(require("node:path"));
var SOURCE_PHOTO_FILES = [
  "timeseries-canonical-uv.csv",
  "qualitative-review-required.csv",
  "primary-II-uv.csv",
  "segments-and-review.csv",
  "source-path-evidence.json",
  "source-context.json",
  "source-overlay.png",
  "ecg-paper.png"
];
var isHash = (v) => typeof v === "string" && /^[a-f0-9]{64}$/.test(v);
var fail8 = () => {
  throw new EvidenceContractError("invalid_source_photo_candidate", "The diagnostic photo candidate is incomplete or does not match its source and artifacts.");
};
var object6 = (v) => {
  if (!v || typeof v !== "object" || Array.isArray(v)) return fail8();
  return v;
};
function parseSourcePhotoCandidate(value, expected) {
  const v = object6(value), source = object6(v.source), files = object6(v.files);
  const available = v.state === "diagnostic_available";
  if (v.schemaVersion !== 2 || v.method !== "source-photo-waveform-v1" || v.candidateId !== "source-photo-diagnostic-v1" || !["diagnostic_available", "preferred_timing_available", "unresolved"].includes(String(v.state)) || v.complete !== true || v.requiresReview !== true || v.productionEligible !== false || v.semanticIdentityConfirmed !== false || v.quantitativeUseApproved !== false || v.clinicalMeaning !== "unclassified" || v.reviewFlagsAreQualitative !== true || v.sourceIdentityState !== (available ? "diagnostic_source_supported" : "unresolved") || v.quantitativeUncertainty !== "unavailable" || v.zeroReviewFlagDoesNotMeanSafe !== true || v.sourceGapsMayNotBeFilled !== true || v.gapFillingApplied !== false || v.absoluteStLevelsEstablished !== false || v.publicationOutcome !== (available ? "diagnostic_only" : "unresolved") || v.selectedArm !== (available ? "guarded-rays" : null) || v.selectedDiagnosticArm !== (available ? "guarded-rays" : null) || typeof v.branch !== "string" || !v.branch) return fail8();
  if (!isHash(source.sha256) || !isHash(source.originalFileSha256) || !isHash(source.decodedRasterSha256) || source.sha256 !== expected.workingSha256 || source.originalFileSha256 !== expected.originalSha256 || source.identityKind !== "encoded-source" || source.unchanged !== true || source.workingToOriginalTransformVerified !== false || !Array.isArray(source.imageSize) || source.imageSize.length !== 2 || !source.imageSize.every((n, i) => Number.isSafeInteger(n) && n >= 200 && n === expected.imageSize[i])) return fail8();
  const names = available ? [...SOURCE_PHOTO_FILES] : ["unresolved-evidence.json"];
  if (JSON.stringify(Object.keys(files).sort()) !== JSON.stringify(names.sort())) return fail8();
  let bytes = 0;
  for (const item of Object.values(files)) {
    const file = object6(item);
    if (!isHash(file.sha256) || typeof file.bytes !== "number" || !Number.isSafeInteger(file.bytes) || file.bytes <= 0 || file.bytes > 128 * 1024 ** 2) return fail8();
    bytes += file.bytes;
  }
  if (bytes > 128 * 1024 ** 2) return fail8();
  if (available && (v.units !== "uV" || v.sampleRateHz !== 500 || v.layout !== "standard_3x4_with_r1" || v.canonicalII !== "rhythm_II" || v.primaryIIPreservedSeparately !== true || v.paperPixelsPerMm !== 10 || JSON.stringify(v.overlaySourceOffsetPixels) !== "[0,44]" || JSON.stringify(v.canonicalLeadOrder) !== JSON.stringify(["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]))) return fail8();
  if (!available && (v.units !== null || v.sampleRateHz !== null || v.layout !== null || v.canonicalII !== null || v.primaryIIPreservedSeparately !== false || v.paperPixelsPerMm !== null || v.overlaySourceOffsetPixels !== null || JSON.stringify(v.canonicalLeadOrder) !== "[]")) return fail8();
  return v;
}
async function verifySourcePhotoBundle(directory, expected) {
  if (!(await import_node_fs.promises.lstat(directory)).isDirectory()) return fail8();
  const manifestPath = import_node_path.default.join(directory, "candidate.json");
  const stat = await import_node_fs.promises.lstat(manifestPath);
  if (!stat.isFile() || stat.size > 64 * 1024) return fail8();
  const manifest = await import_node_fs.promises.readFile(manifestPath);
  const candidate = parseSourcePhotoCandidate(JSON.parse(manifest.toString("utf8")), expected);
  const names = [...Object.keys(candidate.files), "candidate.json"].sort();
  if (JSON.stringify((await import_node_fs.promises.readdir(directory)).sort()) !== JSON.stringify(names)) return fail8();
  for (const [name, identity2] of Object.entries(candidate.files)) {
    const file = import_node_path.default.join(directory, name), stat2 = await import_node_fs.promises.lstat(file);
    if (!stat2.isFile() || stat2.size !== identity2.bytes) return fail8();
    if ((0, import_node_crypto3.createHash)("sha256").update(await import_node_fs.promises.readFile(file)).digest("hex") !== identity2.sha256) return fail8();
  }
  return { candidate, manifestSha256: (0, import_node_crypto3.createHash)("sha256").update(manifest).digest("hex"), names };
}
function validateSourcePhotoAttempt(v, originalSha256) {
  if (v.version !== 2 || v.method !== "source-photo-waveform-v1" || !["diagnostic_available", "preferred_timing_available", "unresolved", "failed"].includes(v.state) || !isHash(v.originalSourceSha256) || !isHash(v.workingSourceSha256) || originalSha256 && originalSha256 !== v.originalSourceSha256 || !Number.isFinite(v.runtimeMs) || v.runtimeMs < 0 || !["no_publishable_candidate", "semantic_identity_unconfirmed"].includes(v.originalPublicationReason) || v.productionEligible !== false || v.semanticIdentityConfirmed !== false || v.quantitativeUseApproved !== false || v.state !== "failed" && !isHash(v.manifestSha256)) fail8();
}

// src/lib/digitizer/source-photo-fallback.ts
var execute = (0, import_node_util4.promisify)(import_node_child_process.execFile);
function sourcePhotoFallbackEligible(failure) {
  return failure.status === "failed" && ["no_publishable_candidate", "semantic_identity_unconfirmed"].includes(failure.publicationDecision?.reasonCode ?? "");
}
async function retainSourcePhotoDiagnostic(failure, context) {
  if (!sourcePhotoFallbackEligible(failure)) return failure;
  context.signal?.throwIfAborted();
  const started = performance.now();
  const workingSourceSha256 = (0, import_node_crypto4.createHash)("sha256").update(await import_node_fs2.promises.readFile(context.workingSourcePath)).digest("hex");
  const attempt = {
    version: 2,
    method: "source-photo-waveform-v1",
    state: "failed",
    originalSourceSha256: context.sourceSha256,
    workingSourceSha256,
    runtimeMs: 0,
    originalPublicationReason: failure.publicationDecision.reasonCode,
    productionEligible: false,
    semanticIdentityConfirmed: false,
    quantitativeUseApproved: false
  };
  const directory = import_node_path2.default.join(context.runDirectory, "candidates", "source-photo-diagnostic");
  const bundle = import_node_path2.default.join(directory, "bundle");
  try {
    if ((0, import_node_crypto4.createHash)("sha256").update(await import_node_fs2.promises.readFile(context.originalSourcePath)).digest("hex") !== context.sourceSha256) {
      throw new Error("The original source changed before diagnostic extraction.");
    }
    await import_node_fs2.promises.rm(directory, { recursive: true, force: true });
    await import_node_fs2.promises.mkdir(directory, { recursive: true });
    const release = await context.acquire();
    try {
      context.signal?.throwIfAborted();
      await execute(
        context.python,
        [
          "-m",
          "ecg_pipeline.source_photo",
          "--input",
          context.workingSourcePath,
          "--output-dir",
          bundle,
          "--expected-source-sha256",
          workingSourceSha256,
          "--original-source",
          context.originalSourcePath
        ],
        { cwd: context.resourceRoot, env: context.environment, signal: context.signal, timeout: 12e4, maxBuffer: 1024 * 1024 }
      );
    } finally {
      release();
    }
    const { candidate, manifestSha256, names } = await verifySourcePhotoBundle(bundle, {
      originalSha256: context.sourceSha256,
      workingSha256: workingSourceSha256,
      imageSize: context.imageSize
    });
    const zip = import_node_path2.default.join(directory, "diagnostic-bundle.zip");
    await execute(
      context.python,
      ["-m", "zipfile", "-c", zip, ...names],
      { cwd: bundle, env: context.environment, signal: context.signal, timeout: 3e4, maxBuffer: 1024 * 1024 }
    );
    const confirmed = await verifySourcePhotoBundle(bundle, {
      originalSha256: context.sourceSha256,
      workingSha256: workingSourceSha256,
      imageSize: context.imageSize
    });
    if (confirmed.manifestSha256 !== manifestSha256) throw new Error("The diagnostic manifest changed during export.");
    await execute(
      context.python,
      ["-c", [
        "import hashlib,json,sys,zipfile",
        "from pathlib import Path",
        "folder=Path(sys.argv[1]); manifest=json.loads((folder/'candidate.json').read_text())",
        "with zipfile.ZipFile(sys.argv[2]) as archive:",
        " assert sorted(archive.namelist())==sorted([*manifest['files'],'candidate.json'])",
        " for name in archive.namelist():",
        "  data=archive.read(name); assert data==(folder/name).read_bytes()",
        "  if name!='candidate.json': assert hashlib.sha256(data).hexdigest()==manifest['files'][name]['sha256']"
      ].join("\n"), bundle, zip],
      { cwd: context.resourceRoot, env: context.environment, signal: context.signal, timeout: 3e4, maxBuffer: 1024 * 1024 }
    );
    const zipSha256 = (0, import_node_crypto4.createHash)("sha256").update(await import_node_fs2.promises.readFile(zip)).digest("hex");
    const exports2 = import_node_path2.default.join(context.runDirectory, "exports");
    await import_node_fs2.promises.mkdir(exports2, { recursive: true });
    const manifestExport = import_node_path2.default.join(exports2, "source-photo-candidate.json");
    const bundleExport = import_node_path2.default.join(exports2, "source-photo-diagnostic.zip");
    await import_node_fs2.promises.copyFile(import_node_path2.default.join(bundle, "candidate.json"), manifestExport);
    await import_node_fs2.promises.copyFile(zip, bundleExport);
    attempt.state = candidate.state;
    attempt.manifestSha256 = manifestSha256;
    attempt.runtimeMs = performance.now() - started;
    attempt.message = candidate.branch;
    const assets = {
      ...failure.assets,
      diagnosticManifest: await context.asset("Photo diagnostic manifest", manifestExport, context.sourceSha256),
      diagnosticBundle: await context.asset("Photo diagnostic review bundle", bundleExport, context.sourceSha256)
    };
    if (assets.diagnosticManifest.identity?.sha256 !== manifestSha256 || assets.diagnosticBundle.identity?.sha256 !== zipSha256) {
      throw new Error("The diagnostic bundle changed while being retained.");
    }
    if (candidate.state !== "diagnostic_available") return { ...failure, assets, sourcePhotoAttempt: attempt };
    const overlay = import_node_path2.default.join(exports2, "source-photo-overlay.png"), paper = import_node_path2.default.join(exports2, "source-photo-paper.png");
    await import_node_fs2.promises.copyFile(import_node_path2.default.join(bundle, "source-overlay.png"), overlay);
    await import_node_fs2.promises.copyFile(import_node_path2.default.join(bundle, "ecg-paper.png"), paper);
    const diagnosticAssets = {
      ...assets,
      diagnostic: await context.asset("Photo diagnostic source overlay", overlay, context.sourceSha256),
      paperRender: await context.asset("Photo diagnostic paper render", paper, context.sourceSha256)
    };
    if (diagnosticAssets.diagnostic?.identity?.sha256 !== candidate.files["source-overlay.png"].sha256 || diagnosticAssets.paperRender?.identity?.sha256 !== candidate.files["ecg-paper.png"].sha256) {
      throw new Error("The diagnostic preview changed while being retained.");
    }
    for (const key of ["canonicalCsv", "segmentsCsv", "uncertaintyCsv", "segmentMapJson"]) delete diagnosticAssets[key];
    return {
      ...failure,
      status: "partial",
      assets: diagnosticAssets,
      sourcePhotoAttempt: attempt,
      publicationDecision: { ...failure.publicationDecision, outcome: "partial", reasonCode: "diagnostic_source_photo", candidateId: candidate.candidateId },
      message: "A diagnostic trace was recovered from the photo. Compare the overlay and paper view with the original; gaps and tracing errors remain. The review bundle contains the signal and its evidence. Quantitative use is not approved.",
      layout: "standard_3x4_with_r1",
      leadCount: 12,
      layoutCost: void 0,
      sampleRateHz: void 0,
      effectiveSampleRateHz: void 0,
      paperSpeedMmPerSecond: void 0,
      gainMmPerMv: void 0,
      calibrationConfidence: void 0,
      selectedCandidateId: void 0,
      reliability: void 0,
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  } catch (error) {
    context.signal?.throwIfAborted();
    attempt.state = "failed";
    delete attempt.manifestSha256;
    attempt.runtimeMs = performance.now() - started;
    attempt.message = error instanceof Error ? error.message.slice(0, 2e3) : "Diagnostic photo extraction failed.";
    const exports2 = import_node_path2.default.join(context.runDirectory, "exports");
    await import_node_fs2.promises.mkdir(exports2, { recursive: true });
    const receipt = import_node_path2.default.join(exports2, "source-photo-attempt.json");
    await import_node_fs2.promises.writeFile(receipt, JSON.stringify(attempt, null, 2) + "\n");
    return { ...failure, sourcePhotoAttempt: attempt, assets: {
      ...failure.assets,
      diagnosticManifest: await context.asset("Photo diagnostic attempt", receipt, context.sourceSha256)
    } };
  }
}

// src/lib/digitizer/candidate-trace-recovery.ts
var import_node_child_process2 = require("node:child_process");
var import_node_crypto5 = require("node:crypto");
var import_node_fs3 = require("node:fs");
var import_node_path3 = __toESM(require("node:path"));
var import_node_util5 = require("node:util");

// config/ecg-domain.v1.json
var ecg_domain_v1_default = {
  version: 1,
  sampleRateHz: 500,
  pageDurationSeconds: 10,
  leads: ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
  layouts: {
    standard_3x4: {
      pageRows: 4,
      rows: [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    },
    standard_6x2: {
      pageRows: 6,
      rows: [["I", "V1"], ["II", "V2"], ["III", "V3"], ["aVR", "V4"], ["aVL", "V5"], ["aVF", "V6"]]
    },
    standard_12x1: {
      pageRows: 12,
      rows: [["I"], ["II"], ["III"], ["aVR"], ["aVL"], ["aVF"], ["V1"], ["V2"], ["V3"], ["V4"], ["V5"], ["V6"]]
    },
    standard_6x1_limb: {
      pageRows: 6,
      rows: [["I"], ["II"], ["III"], ["aVR"], ["aVL"], ["aVF"]]
    },
    cabrera_6x1_limb: {
      pageRows: 6,
      rows: [["aVL"], ["I"], ["aVR"], ["II"], ["aVF"], ["III"]]
    },
    precordial_6x1: {
      pageRows: 6,
      rows: [["V1"], ["V2"], ["V3"], ["V4"], ["V5"], ["V6"]]
    },
    precordial_3x2: {
      pageRows: 3,
      rows: [["V1", "V4"], ["V2", "V5"], ["V3", "V6"]]
    }
  },
  inputVariants: ["original", "annotation-masked", "preprocessed"],
  vectorizers: ["probability-centroid", "dynamic-path", "native-grid-path"],
  publicationOutcomes: ["needs_review", "partial", "failed"]
};

// src/lib/digitizer/domain.ts
var ECG_LEADS = [
  "I",
  "II",
  "III",
  "aVR",
  "aVL",
  "aVF",
  "V1",
  "V2",
  "V3",
  "V4",
  "V5",
  "V6"
];
function validateDomainDocument() {
  if (ecg_domain_v1_default.version !== 1) {
    throw new Error(`Unsupported ECG domain version: ${ecg_domain_v1_default.version}`);
  }
  if (JSON.stringify(ecg_domain_v1_default.leads) !== JSON.stringify(ECG_LEADS)) {
    throw new Error("ECG domain lead order does not match the canonical 12-lead order.");
  }
  for (const [layout, rawSpec] of Object.entries(ecg_domain_v1_default.layouts)) {
    if (!Number.isInteger(rawSpec.pageRows) || rawSpec.pageRows <= 0) {
      throw new Error(`ECG domain layout ${layout} has an invalid page row count.`);
    }
    const unknownLead = rawSpec.rows.flat().find(
      (lead) => !ECG_LEADS.includes(lead)
    );
    if (unknownLead) {
      throw new Error(`ECG domain layout ${layout} contains unknown lead ${unknownLead}.`);
    }
  }
}
validateDomainDocument();
var SAMPLE_RATE_HZ = ecg_domain_v1_default.sampleRateHz;
var PAGE_DURATION_SECONDS = ecg_domain_v1_default.pageDurationSeconds;
var ECG_LAYOUTS = Object.freeze(ecg_domain_v1_default.layouts);
var PARTIAL_LAYOUT_LEADS = Object.freeze({
  standard_6x1_limb: [
    ...new Set(ECG_LAYOUTS.standard_6x1_limb.rows.flat())
  ],
  cabrera_6x1_limb: [
    ...new Set(ECG_LAYOUTS.cabrera_6x1_limb.rows.flat())
  ],
  precordial_6x1: [...new Set(ECG_LAYOUTS.precordial_6x1.rows.flat())],
  precordial_3x2: [...new Set(ECG_LAYOUTS.precordial_3x2.rows.flat())]
});
var LAYOUT_COLUMNS = Object.freeze(
  Object.fromEntries(
    Object.entries(ECG_LAYOUTS).map(([layout, spec]) => [
      layout,
      Object.fromEntries(
        spec.rows.flatMap((row) => row.map((lead, column) => [lead, column]))
      )
    ])
  )
);

// src/lib/digitizer/candidate-trace-recovery.ts
var execute2 = (0, import_node_util5.promisify)(import_node_child_process2.execFile);
var hash7 = (bytes) => (0, import_node_crypto5.createHash)("sha256").update(bytes).digest("hex");
var isHash2 = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
var REASONS = ["no_publishable_candidate", "semantic_identity_unconfirmed", "calibration_conflict", "unsupported_calibration"];
var REVIEW_REASONS = ["source_verified", "adaptive_preprocessed", "lead_fusion", "peer_trusted", "reviewable_constrained"];
var PARTIAL_REASONS = ["supported_partial_layout", "input_quality_review_only", "unstable_neural_confirmation"];
var MAX_BYTES = 32 * 1024 ** 2;
function summarizeRecoveredCsv(bytes) {
  if (bytes.length === 0 || bytes.length > MAX_BYTES) return void 0;
  const lines = bytes.toString("utf8").trimEnd().split(/\r?\n/);
  const columns = lines.shift()?.split(",").map((value) => value.trim()) ?? [];
  if (columns.length !== ECG_LEADS.length || columns.some((value, index) => value !== ECG_LEADS[index]) || !lines.length) return void 0;
  const finiteByColumn = Object.fromEntries(columns.map((column) => [column, 0]));
  let finiteSamples = 0;
  for (const line of lines) {
    const values = line.split(",");
    if (values.length !== columns.length) return void 0;
    for (let index = 0; index < values.length; index++) {
      const cell = values[index].trim();
      if (!cell || /^nan$/i.test(cell)) continue;
      if (!Number.isFinite(Number(cell))) return void 0;
      finiteByColumn[columns[index]]++;
      finiteSamples++;
    }
  }
  if (!finiteSamples) return void 0;
  return {
    rows: lines.length,
    finiteSamples,
    finiteByColumn,
    missingByColumn: Object.fromEntries(columns.map((column) => [column, lines.length - finiteByColumn[column]])),
    tracedColumns: Object.values(finiteByColumn).filter((count) => count > 0).length
  };
}
function hasPotentialRhythmOverwrite(summary, support) {
  return /^standard_3x4_with_r[123]$/.test(summary.layout ?? "") && ECG_LEADS.some((lead) => lead !== "II" && support.finiteByColumn[lead] > support.rows / 4 + 250);
}
function diagnosticCandidatePriority(summary, support) {
  if (summary.sourceFidelity?.passed === true) return 0;
  if (summary.sourceFidelity?.passed === false) return 3;
  if (hasPotentialRhythmOverwrite(summary, support)) return 3;
  const layout = summary.layout?.replace(/_constrained$/, "").replace(/_with_r[123]$/, "");
  const expected = layout ? ECG_LAYOUTS[layout]?.rows.flat() : void 0;
  const supported2 = expected?.length && expected.every((lead) => support.finiteByColumn[lead] >= 250);
  if (supported2 && Number.isFinite(summary.layoutCost) && summary.layoutCost <= 0.75) {
    return summary.parameters.geometryConfirmedLayout === true ? 2 : 1;
  }
  return 4;
}
function validateCandidateTraceRecovery(value, sourceSha256, mode = "failed") {
  if (!value || value.version !== 1 || value.method !== "candidate-trace-recovery-v1" || value.state !== "diagnostic_available" || typeof value.candidateId !== "string" || !value.candidateId || !isHash2(value.sourceSha256) || !isHash2(value.manifestSha256) || sourceSha256 && value.sourceSha256 !== sourceSha256 || !(mode === "needs_review" ? REVIEW_REASONS : [...REASONS, ...PARTIAL_REASONS]).includes(value.originalPublicationReason) || !Number.isSafeInteger(value.finiteSamples) || value.finiteSamples <= 0 || !Number.isSafeInteger(value.tracedColumns) || value.tracedColumns < 1 || value.tracedColumns > ECG_LEADS.length || value.leadIdentityConfirmed !== false || value.calibrationVerified !== false || value.quantitativeUseApproved !== false || value.clinicalValidationUse !== false || value.gapsPreserved !== true || value.waveformChanged !== false) {
    throw new EvidenceContractError("invalid_candidate_trace_recovery", "Recovered traces require a source-bound, provisional diagnostic record with unchanged gaps.");
  }
}
async function retainCandidateTraceDiagnostic(failure, context) {
  const besideQuantitative = failure.status === "needs_review" && failure.publicationDecision?.outcome === "needs_review" && REVIEW_REASONS.includes(failure.publicationDecision.reasonCode) && Boolean(failure.assets?.canonicalCsv);
  const partialDiagnostic = failure.status === "partial" && failure.publicationDecision?.outcome === "partial" && PARTIAL_REASONS.includes(failure.publicationDecision.reasonCode);
  if (!besideQuantitative && !partialDiagnostic && (failure.status !== "failed" || !REASONS.includes(failure.publicationDecision?.reasonCode ?? ""))) return void 0;
  context.signal?.throwIfAborted();
  if (hash7(await import_node_fs3.promises.readFile(context.originalSourcePath)) !== context.sourceSha256) {
    throw new EvidenceContractError("source_integrity_mismatch", "The original source changed before trace recovery.");
  }
  const candidates = [];
  const panelRecoveryAttempts = [];
  for (const candidate of context.candidates.filter((candidate2) => candidate2.status === "completed" && candidate2.canonicalPath && candidate2.diagnosticPath)) {
    context.signal?.throwIfAborted();
    const signal = await import_node_fs3.promises.readFile(candidate.canonicalPath);
    const support = summarizeRecoveredCsv(signal);
    if (!support) continue;
    candidates.push({ candidate, signal, support, priority: diagnosticCandidatePriority(candidate.summary, support) });
    const panelCapture = candidate.panelObservationPath ?? candidate.decoderCoordinatePath;
    if (candidate.summary.layout === "standard_3x4_with_r1" && (hasPotentialRhythmOverwrite(candidate.summary, support) || candidate.summary.parameters.provisionalLayoutHint === true) && panelCapture && context.resourceRoot) {
      const captureSha256 = hash7(await import_node_fs3.promises.readFile(panelCapture));
      try {
        if (!/^[a-zA-Z0-9_-]+$/.test(candidate.id)) throw new Error("Unsafe panel recovery identifier");
        const output2 = import_node_path3.default.join(context.runDirectory, "candidates", "trace-panel-recovery", candidate.id);
        const { stdout } = await execute2(
          context.python,
          [
            "-m",
            "ecg_pipeline.panel_trace_recovery",
            "--capture",
            panelCapture,
            "--capture-sha256",
            captureSha256,
            "--source",
            context.originalSourcePath,
            "--source-sha256",
            context.sourceSha256,
            "--output",
            output2
          ],
          { cwd: context.resourceRoot, env: context.environment, signal: context.signal, timeout: 3e4, maxBuffer: 1024 * 1024 }
        );
        const receipt = JSON.parse(stdout);
        if (receipt.method !== "observed-decoder-panel-preservation-v1" || receipt.state !== "recovered" || receipt.sourceSha256 !== context.sourceSha256 || receipt.captureSha256 !== captureSha256 || receipt.canonicalExportChanged !== false || receipt.waveformChanged !== false || receipt.gapsPreserved !== true || receipt.leadIdentityConfirmed !== false || receipt.calibrationVerified !== false || receipt.quantitativeUseApproved !== false || receipt.clinicalValidationUse !== false || receipt.additionalTracesContainAllObservedDecoderRows !== true || receipt.csvPath !== import_node_path3.default.join(output2, "candidate-signal.csv") || receipt.previewPath !== import_node_path3.default.join(output2, "candidate-preview.png") || receipt.additionalTracesPath !== import_node_path3.default.join(output2, "candidate-additional-traces.csv")) {
          throw new Error("Invalid panel preservation receipt");
        }
        if (candidate.summary.parameters.provisionalLayoutHint === true && (receipt.provisionalLayoutHint !== true || !Number.isSafeInteger(receipt.observedDecoderRows) || receipt.observedDecoderRows < 4 || receipt.observedDecoderRows > 6)) {
          throw new Error("Invalid provisional observed-row receipt");
        }
        const preservedSignal = await import_node_fs3.promises.readFile(receipt.csvPath);
        const preservedSupport = summarizeRecoveredCsv(preservedSignal);
        if (!preservedSupport || hash7(preservedSignal) !== receipt.signalSha256 || hash7(await import_node_fs3.promises.readFile(receipt.previewPath)) !== receipt.previewSha256 || hash7(await import_node_fs3.promises.readFile(receipt.additionalTracesPath)) !== receipt.additionalTracesSha256 || hash7(await import_node_fs3.promises.readFile(panelCapture)) !== captureSha256 || hash7(await import_node_fs3.promises.readFile(candidate.canonicalPath)) !== hash7(signal)) {
          throw new Error("Panel preservation bytes changed");
        }
        panelRecoveryAttempts.push({ candidateId: candidate.id, ...receipt });
        const preserved = {
          ...candidate,
          id: candidate.id + "-panels",
          canonicalPath: receipt.csvPath,
          diagnosticPath: receipt.previewPath,
          additionalTracesPath: receipt.additionalTracesPath,
          panelTraceRecovery: receipt,
          summary: { ...candidate.summary, id: candidate.id + "-panels", label: candidate.summary.label + " preserved panels" }
        };
        candidates.push({
          candidate: preserved,
          signal: preservedSignal,
          support: preservedSupport,
          priority: diagnosticCandidatePriority(preserved.summary, preservedSupport)
        });
      } catch (error) {
        context.signal?.throwIfAborted();
        panelRecoveryAttempts.push({
          candidateId: candidate.id,
          method: "observed-decoder-panel-preservation-v1",
          state: "refused",
          captureSha256,
          sourceSha256: context.sourceSha256,
          reason: error instanceof Error ? error.message.slice(0, 1e3) : String(error)
        });
      }
    }
  }
  const completeObservedPanels = (item) => Boolean(item.candidate.panelTraceRecovery && item.candidate.summary.layout === "standard_3x4_with_r1" && (Number.isFinite(item.candidate.summary.layoutCost) && item.candidate.summary.layoutCost <= 0.75 || item.candidate.summary.parameters.provisionalLayoutHint === true && item.candidate.summary.parameters.selectionEligible === false && item.candidate.panelTraceRecovery.provisionalLayoutHint === true) && ECG_LEADS.every((lead) => item.support.finiteByColumn[lead] >= 250));
  candidates.sort((first, second) => Number(completeObservedPanels(second)) - Number(completeObservedPanels(first)) || first.priority - second.priority || (Number.isFinite(first.candidate.summary.layoutCost) ? first.candidate.summary.layoutCost : Number.POSITIVE_INFINITY) - (Number.isFinite(second.candidate.summary.layoutCost) ? second.candidate.summary.layoutCost : Number.POSITIVE_INFINITY) || first.candidate.rank - second.candidate.rank || first.candidate.id.localeCompare(second.candidate.id));
  for (const { candidate, signal, support, priority } of candidates) {
    context.signal?.throwIfAborted();
    const preview = await import_node_fs3.promises.readFile(candidate.diagnosticPath);
    if (!preview.length || preview.length > MAX_BYTES) continue;
    const directory = import_node_path3.default.join(context.runDirectory, "candidates", "trace-recovery");
    await import_node_fs3.promises.mkdir(directory, { recursive: true });
    const summary = Buffer.from(JSON.stringify({
      candidate: candidate.summary,
      preparation: candidate.preparation ?? null,
      panelTraceRecovery: candidate.panelTraceRecovery ?? null,
      panelRecoveryAttempts
    }, null, 2) + "\n");
    const files = { "candidate-signal.csv": signal, "candidate-preview.png": preview, "candidate-summary.json": summary };
    if (candidate.additionalTracesPath) {
      const additional = await import_node_fs3.promises.readFile(candidate.additionalTracesPath);
      if (!additional.length || additional.length > MAX_BYTES || hash7(additional) !== candidate.panelTraceRecovery?.additionalTracesSha256) {
        throw new EvidenceContractError("artifact_integrity_mismatch", "The additional rhythm trace changed before retention.");
      }
      files["candidate-additional-traces.csv"] = additional;
    }
    const manifest = Buffer.from(JSON.stringify({
      schemaVersion: 1,
      method: "candidate-trace-recovery-v1",
      state: "diagnostic_available",
      selectionMethod: "diagnostic-complete-observed-panels-v5",
      diagnosticPriority: priority,
      candidateId: candidate.id,
      originalSourceSha256: context.sourceSha256,
      originalPublicationDecision: failure.publicationDecision,
      ...support,
      leadIdentityConfirmed: false,
      calibrationVerified: false,
      quantitativeUseApproved: false,
      clinicalValidationUse: false,
      gapsPreserved: true,
      waveformChanged: false,
      quantitativeUncertainty: "unavailable",
      columnNamesAreInferred: true,
      timingAndAmplitudeAreProvisional: true,
      previewCoordinateSpace: "candidate_input",
      sourceCorrespondenceVerified: false,
      panelTraceRecovery: candidate.panelTraceRecovery ?? null,
      additionalTracesAreUnverified: Boolean(candidate.additionalTracesPath),
      instructions: "Compare the candidate preview with the untouched source. Lead labels, timing, amplitudes and morphology may be wrong. Missing samples remain gaps. This bundle is for tracing review; measurements require separately verified mapping and calibration.",
      files: Object.fromEntries(Object.entries(files).map(([name, bytes]) => [name, { sha256: hash7(bytes), bytes: bytes.length }]))
    }, null, 2) + "\n");
    for (const [name, bytes] of Object.entries({ ...files, "manifest.json": manifest })) await import_node_fs3.promises.writeFile(import_node_path3.default.join(directory, name), bytes);
    const archive = import_node_path3.default.join(directory, "review.zip");
    await execute2(
      context.python,
      ["-m", "zipfile", "-c", archive, ...Object.keys(files), "manifest.json"],
      { cwd: directory, env: context.environment, signal: context.signal, timeout: 3e4, maxBuffer: 1024 * 1024 }
    );
    await execute2(context.python, ["-c", [
      "import hashlib,json,sys,zipfile",
      "from pathlib import Path",
      "folder=Path(sys.argv[1])",
      "manifest=json.loads((folder/'manifest.json').read_text())",
      "with zipfile.ZipFile(sys.argv[2]) as archive:",
      " assert sorted(archive.namelist())==sorted([*manifest['files'],'manifest.json'])",
      " for name in archive.namelist():",
      "  data=archive.read(name); assert data==(folder/name).read_bytes()",
      "  if name!='manifest.json': assert hashlib.sha256(data).hexdigest()==manifest['files'][name]['sha256']"
    ].join("\n"), directory, archive], { cwd: directory, env: context.environment, signal: context.signal, timeout: 3e4, maxBuffer: 1024 * 1024 });
    if (hash7(await import_node_fs3.promises.readFile(context.originalSourcePath)) !== context.sourceSha256 || hash7(await import_node_fs3.promises.readFile(candidate.canonicalPath)) !== hash7(signal) || hash7(await import_node_fs3.promises.readFile(candidate.diagnosticPath)) !== hash7(preview)) {
      throw new EvidenceContractError("artifact_integrity_mismatch", "Source or candidate changed during trace recovery.");
    }
    const exports2 = import_node_path3.default.join(context.runDirectory, "exports");
    await import_node_fs3.promises.mkdir(exports2, { recursive: true });
    const manifestExport = import_node_path3.default.join(exports2, "candidate-trace-recovery.json");
    const archiveExport = import_node_path3.default.join(exports2, "candidate-trace-recovery.zip");
    const previewExport = import_node_path3.default.join(exports2, "candidate-trace-preview.png");
    const signalExport = import_node_path3.default.join(exports2, "candidate-trace-provisional.csv");
    const archiveHash = hash7(await import_node_fs3.promises.readFile(archive));
    await import_node_fs3.promises.copyFile(archive, archiveExport);
    await import_node_fs3.promises.writeFile(manifestExport, manifest);
    await import_node_fs3.promises.writeFile(previewExport, preview);
    const retainedPreview = await context.asset("Provisional recovered trace preview", previewExport, context.sourceSha256);
    const retainedManifest = await context.asset("Provisional tracing and missing-sample evidence", manifestExport, context.sourceSha256);
    const retainedBundle = await context.asset("Provisional trace CSV and review bundle", archiveExport, context.sourceSha256);
    if (retainedPreview.identity?.sha256 !== hash7(preview) || retainedManifest.identity?.sha256 !== hash7(manifest) || retainedBundle.identity?.sha256 !== archiveHash) {
      throw new EvidenceContractError("artifact_integrity_mismatch", "Recovered trace assets changed while being retained.");
    }
    const traceRecovery = {
      version: 1,
      method: "candidate-trace-recovery-v1",
      state: "diagnostic_available",
      candidateId: candidate.id,
      sourceSha256: context.sourceSha256,
      manifestSha256: hash7(manifest),
      originalPublicationReason: failure.publicationDecision.reasonCode,
      finiteSamples: support.finiteSamples,
      tracedColumns: support.tracedColumns,
      leadIdentityConfirmed: false,
      calibrationVerified: false,
      quantitativeUseApproved: false,
      clinicalValidationUse: false,
      gapsPreserved: true,
      waveformChanged: false
    };
    validateCandidateTraceRecovery(traceRecovery, context.sourceSha256, besideQuantitative ? "needs_review" : "failed");
    if (besideQuantitative) {
      await import_node_fs3.promises.writeFile(signalExport, signal);
      const retainedSignal = await context.asset("Provisional trace CSV with original gaps", signalExport, context.sourceSha256);
      if (retainedSignal.identity?.sha256 !== hash7(signal)) {
        throw new EvidenceContractError("artifact_integrity_mismatch", "The provisional CSV changed while being retained.");
      }
      return { ...failure, provisionalTrace: traceRecovery, assets: {
        ...failure.assets,
        provisionalTraceCsv: retainedSignal,
        provisionalTracePreview: retainedPreview,
        provisionalTraceManifest: retainedManifest,
        provisionalTraceBundle: retainedBundle
      } };
    }
    const assets = { ...failure.assets, diagnostic: retainedPreview, diagnosticManifest: retainedManifest, diagnosticBundle: retainedBundle };
    for (const key of ["canonicalCsv", "segmentsCsv", "uncertaintyCsv", "segmentMapJson", "coordinateEvidence", "sourceTimeEvidence", "paperRender"]) delete assets[key];
    return {
      ...failure,
      status: "partial",
      assets,
      traceRecovery,
      publicationDecision: { ...failure.publicationDecision, outcome: "partial", reasonCode: "diagnostic_candidate_trace", candidateId: candidate.id },
      message: "A provisional trace was recovered. Inspect the preview and trace CSV beside the original. Lead labels, timing, amplitudes and morphology require verification; missing samples remain gaps.",
      layout: void 0,
      leadCount: void 0,
      layoutCost: void 0,
      selectedCandidateId: void 0,
      sampleRateHz: void 0,
      effectiveSampleRateHz: void 0,
      paperSpeedMmPerSecond: void 0,
      gainMmPerMv: void 0,
      calibrationConfidence: void 0,
      reliability: void 0,
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  return void 0;
}

// src/lib/digitizer/provisional-trace-plan.ts
var FULL_LAYOUTS = /* @__PURE__ */ new Set([
  "standard_3x4",
  "standard_3x4_with_r1",
  "standard_3x4_with_r2",
  "standard_3x4_with_r3",
  "standard_6x2",
  "standard_6x2_with_r1_ignored",
  "standard_12x1",
  "cabrera_12x1"
]);
var PARTIAL_CONSTRAINTS = {
  standard_6x1_limb: "standard_6x1_limb_constrained",
  cabrera_6x1_limb: "cabrera_6x1_limb_constrained",
  precordial_6x1: "precordial_6x1_constrained"
};
function expectedProvisionalLeads(geometry) {
  const partial = PARTIAL_LAYOUT_LEADS[geometry.layoutHint ?? ""];
  const evidence = geometry.semanticLeadEvidence;
  if (partial && evidence?.passed && evidence.visibleLeads.length === partial.length && new Set(evidence.visibleLeads).size === partial.length && partial.every((lead) => evidence.visibleLeads.includes(lead))) {
    return partial;
  }
  return ECG_LEADS;
}
function buildProvisionalTracePlan(preprocessing, geometry, device) {
  const raster = preprocessing.workingImage ?? preprocessing.source;
  const preserveOrientation = Number.isFinite(raster?.width) && Number.isFinite(raster?.height) && raster.width > 0 && raster.height > raster.width;
  const defaultCandidate = {
    kind: "source-model",
    id: "trace-default",
    label: "Provisional source tracing",
    resampleSize: 1500,
    inputVariant: "original",
    vectorizer: "probability-centroid",
    device
  };
  const plan = preserveOrientation ? [
    { ...defaultCandidate, id: "trace-source-orientation", rotateOnResample: false },
    { ...defaultCandidate, rotateOnResample: true }
  ] : [defaultCandidate];
  const hint = geometry.layoutHint ?? "";
  const constraint = FULL_LAYOUTS.has(hint) ? hint : PARTIAL_CONSTRAINTS[hint];
  if (constraint && geometry.semanticLeadEvidence?.passed) {
    plan.push({
      kind: "geometry-constrained",
      id: `trace-constrained-${constraint}`,
      label: "Provisional label-guided tracing",
      resampleSize: 1500,
      layoutConstraint: constraint,
      maximumLayoutCost: 0.75,
      inputVariant: geometry.detectedInputVariant === "geometry-corrected" ? "geometry-corrected" : preprocessing.annotationMask.maskedPixels > 0 ? "annotation-masked" : "original",
      ...preserveOrientation ? { rotateOnResample: false } : {},
      vectorizer: "probability-centroid",
      device
    });
  } else if (preserveOrientation) {
    plan.push({
      ...defaultCandidate,
      id: "trace-provisional-3x4-r1",
      label: "Provisional short-panel layout hypothesis",
      rotateOnResample: false,
      layoutConstraint: "standard_3x4_with_r1",
      provisionalLayoutHint: true,
      provisionalSourceInk: true,
      selectionEligible: false
    });
  }
  const variant = preprocessing.artifactPreprocessing?.eligible ? "artifact-preprocessed" : preprocessing.annotationMask.maskedPixels > 0 ? "annotation-masked" : preprocessing.geometryCorrection?.applied ? "geometry-corrected" : preprocessing.adaptivePreprocessing?.eligible ? "preprocessed" : void 0;
  if (variant) {
    plan.push({
      kind: "adaptive-preprocessed",
      id: "trace-cleaned",
      label: "Provisional deterministic-cleanup tracing",
      resampleSize: 1500,
      inputVariant: variant,
      vectorizer: "probability-centroid",
      device,
      ...preserveOrientation ? { rotateOnResample: false } : {}
    });
  }
  return plan.slice(0, 3);
}
function hasExpectedProvisionalSupport(candidate, expected) {
  if (candidate.status !== "completed" || !candidate.canonical || !expected.length) return false;
  const { leads, rows } = candidate.canonical;
  if (!rows.length || new Set(leads).size !== leads.length || rows.some((row) => row.length !== leads.length)) return false;
  const counts = leads.map((_, index) => rows.reduce((count, row) => count + Number(Number.isFinite(row[index])), 0));
  if (!expected.every((lead) => {
    const index = leads.indexOf(lead);
    return index >= 0 && counts[index] >= 250;
  })) return false;
  const overwrite = /^standard_3x4_with_r[123]$/.test(candidate.layout ?? "") && leads.some((lead, index) => lead !== "II" && counts[index] > rows.length / 4 + 250);
  if (overwrite && (candidate.layout !== "standard_3x4_with_r1" || !candidate.panelObservationPath)) return false;
  return true;
}
async function collectProvisionalTraceCandidates(plan, execute4, expected, signal) {
  const results = [];
  for (const config of plan.slice(0, 3)) {
    signal?.throwIfAborted();
    const result = await execute4(config);
    signal?.throwIfAborted();
    results.push(result);
    if (hasExpectedProvisionalSupport(result, expected)) break;
  }
  return results;
}

// src/lib/digitizer/source-time-publication.ts
var import_node_child_process3 = require("node:child_process");
var import_node_crypto7 = require("node:crypto");
var import_node_fs4 = require("node:fs");
var import_node_path4 = __toESM(require("node:path"));
var import_node_util6 = require("node:util");

// src/lib/digitizer/segment-evidence.ts
var import_node_crypto6 = require("node:crypto");
function signalSupport(values) {
  const result = [];
  values.forEach((value, sample) => {
    const status = Number.isFinite(value) ? "returned" : "missing";
    const previous = result.at(-1);
    if (previous?.status === status) previous.endSample = sample + 1;
    else result.push({ startSample: sample, endSample: sample + 1, status });
  });
  return result;
}
function buildSegmentEvidence(input) {
  const result = {
    version: 1,
    runId: input.runId,
    sourceSha256: input.sourceSha256,
    canonicalSha256: input.canonicalSha256,
    units: "uV",
    exportSampleRateHz: SAMPLE_RATE_HZ,
    sourceAcquisitionSampleRateHz: null,
    canonicalSampleCount: input.canonicalSampleCount,
    endpointConvention: "half_open",
    calibrationReference: "provenanceJson#/digitization/calibration",
    omittedSourceSegments: (input.omittedSourceSegments ?? []).map((segment, index) => {
      const segmentId = `${segment.lead}:${segment.role}:omitted:${index}`;
      return { ...segment, segmentId, immutableId: (0, import_node_crypto6.createHash)("sha256").update(`${input.runId}:${input.sourceSha256}:${input.canonicalSha256}:${segmentId}`).digest("hex") };
    }),
    segments: input.descriptors.map((segment) => {
      const segmentId = `${segment.lead}:${segment.role}:${segment.panelIndex}`;
      return {
        ...segment,
        segmentId,
        immutableId: (0, import_node_crypto6.createHash)("sha256").update(`${input.runId}:${input.sourceSha256}:${input.canonicalSha256}:${segmentId}`).digest("hex"),
        sourceLabel: segment.sourceLabel ?? segment.lead,
        polarity: segment.polarity ?? 1,
        displayStartSeconds: segment.canonicalStartSample / SAMPLE_RATE_HZ,
        displayEndSeconds: (segment.canonicalStartSample + segment.sampleCount) / SAMPLE_RATE_HZ,
        localTimeOriginSeconds: 0,
        compactStartSample: 0,
        acquisitionTime: { state: "unresolved", startSeconds: null, simultaneousGroupId: null },
        sourceCrop: segment.sourceCrop ?? { state: "unresolved", reason: "A lead-specific crop in original-source coordinates has not been independently verified." },
        sourceMappingReference: "provenanceJson#/preprocessing"
      };
    })
  };
  return validateSegmentEvidence(result);
}
function validateSegmentEvidence(value, identities) {
  const fail10 = (issue) => {
    throw new EvidenceContractError(issue, `Invalid segment evidence: ${issue}.`);
  };
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail10("invalid_segment_map");
  const map = value;
  if (map.version !== 1 || map.units !== "uV" || map.endpointConvention !== "half_open" || typeof map.runId !== "string" || !/^[a-zA-Z0-9_-]{1,128}$/.test(map.runId) || !/^[a-f0-9]{64}$/.test(map.sourceSha256) || !/^[a-f0-9]{64}$/.test(map.canonicalSha256) || !positivePhysicalValue(map.exportSampleRateHz) || !Number.isSafeInteger(map.canonicalSampleCount) || map.canonicalSampleCount <= 0 || map.sourceAcquisitionSampleRateHz !== null || !Array.isArray(map.segments) || !map.segments.length || !Array.isArray(map.omittedSourceSegments)) return fail10("invalid_segment_header");
  if (identities && (map.sourceSha256 !== identities.sourceSha256 || map.canonicalSha256 !== identities.canonicalSha256)) return fail10("segment_artifact_identity_mismatch");
  const ids = /* @__PURE__ */ new Set();
  const leads = /* @__PURE__ */ new Set();
  for (const segment of map.segments) {
    if (!segment || !ECG_LEADS.includes(segment.lead) || ids.has(segment.segmentId) || leads.has(segment.lead) || !["panel", "rhythm"].includes(segment.role) || !["verified", "inferred", "unresolved", "not_applicable"].includes(segment.identityState) || typeof segment.identityMethod !== "string" || !segment.identityMethod || typeof segment.sourceLabel !== "string" || !segment.sourceLabel || typeof segment.candidateId !== "string" || !segment.candidateId || !["direct_candidate", "candidate_summary_only", "interval_recorded", "source_time_conversion_recorded"].includes(segment.lineageState) || ![1, -1].includes(segment.polarity)) return fail10("invalid_segment_identity");
    ids.add(segment.segmentId);
    leads.add(segment.lead);
    if (segment.segmentId !== `${segment.lead}:${segment.role}:${segment.panelIndex}` || segment.immutableId !== (0, import_node_crypto6.createHash)("sha256").update(`${map.runId}:${map.sourceSha256}:${map.canonicalSha256}:${segment.segmentId}`).digest("hex")) return fail10("invalid_immutable_segment_id");
    for (const key of ["panelIndex", "rowIndex", "canonicalStartSample", "sampleCount"]) {
      if (!Number.isSafeInteger(segment[key]) || segment[key] < 0) return fail10("invalid_segment_samples");
    }
    if (!segment.sampleCount || segment.canonicalStartSample + segment.sampleCount > map.canonicalSampleCount || segment.displayStartSeconds !== segment.canonicalStartSample / map.exportSampleRateHz || segment.displayEndSeconds !== (segment.canonicalStartSample + segment.sampleCount) / map.exportSampleRateHz || segment.compactStartSample !== 0 || segment.localTimeOriginSeconds !== 0 || segment.acquisitionTime?.state !== "unresolved" || segment.acquisitionTime.startSeconds !== null || segment.acquisitionTime.simultaneousGroupId !== null) return fail10("inconsistent_segment_timing");
    if (!Array.isArray(segment.support)) return fail10("invalid_segment_support");
    let next = 0;
    for (const span of segment.support) {
      if (!span || !Number.isSafeInteger(span.startSample) || !Number.isSafeInteger(span.endSample) || span.startSample !== next || span.endSample <= next || span.endSample > segment.sampleCount || !["returned", "missing"].includes(span.status)) return fail10("invalid_segment_support");
      next = span.endSample;
    }
    if (next !== segment.sampleCount) return fail10("incomplete_segment_support");
    if (segment.intervalLineage) validateIntervalLineage(segment.intervalLineage, segment.sampleCount);
    if (segment.lineageState === "interval_recorded" && !segment.intervalLineage) return fail10("missing_interval_lineage");
    if (segment.lineageState === "source_time_conversion_recorded") {
      const proof = segment.sourceTimeConversion;
      const pair = (value2) => Array.isArray(value2) && value2.length === 2 && value2.every(Number.isFinite);
      const containsBound = (lower, upper) => lower <= upper || lower - upper <= 8 * Number.EPSILON * Math.max(1, Math.abs(lower), Math.abs(upper));
      const mark = segment.panelIndex === 0 ? `row${segment.rowIndex}:pulse` : `row${segment.rowIndex}:separator${segment.panelIndex}`;
      if (!proof || segment.intervalLineage !== void 0 || proof.version !== 1 || proof.method !== "source_grid_time_publication_v1" || proof.evidenceAsset !== "sourceTimeEvidence" || proof.lineageFile !== "lineage.csv" || proof.sourceOriginMark !== mark || ![proof.lineageSha256, proof.coordinateSha256, proof.inputCanonicalSha256, proof.inputUncertaintySha256, proof.inputSegmentMapSha256].every((v) => typeof v === "string" && /^[a-f0-9]{64}$/.test(v)) || !pair(proof.sourceMidpointXY) || !pair(proof.originLocusPaperXmmRange) || !pair(proof.inkFootprintPaperXmmRange) || !pair(proof.geometricTimingShiftMsRange) || !Number.isFinite(proof.originPaperXmm) || !(proof.originLocusPaperXmmRange[0] <= proof.originPaperXmm && proof.originPaperXmm <= proof.originLocusPaperXmmRange[1]) || !(containsBound(proof.inkFootprintPaperXmmRange[0], proof.originLocusPaperXmmRange[0]) && containsBound(proof.originLocusPaperXmmRange[1], proof.inkFootprintPaperXmmRange[1])) || proof.geometricTimingShiftMsRange[0] !== (proof.originPaperXmm - proof.originLocusPaperXmmRange[1]) * 40 || proof.geometricTimingShiftMsRange[1] !== (proof.originPaperXmm - proof.originLocusPaperXmmRange[0]) * 40 || map.exportSampleRateHz !== 500) return fail10("invalid_source_time_lineage");
    } else if (segment.sourceTimeConversion !== void 0) return fail10("source_time_lineage_state_mismatch");
    if (!segment.sourceCrop || !["inferred", "unresolved"].includes(segment.sourceCrop.state)) return fail10("invalid_source_region");
    if (segment.sourceCrop.state === "inferred") {
      const region = segment.sourceCrop;
      if (region.coordinateSpace !== "original" || region.traceSupportVerified !== false || !Array.isArray(region.polygon) || region.polygon.length !== 4 || !region.polygon.every((point) => point && Number.isFinite(point.x) && Number.isFinite(point.y)) || !region.bounds || !Object.values(region.bounds ?? {}).every(Number.isFinite) || !(region.bounds.left >= 0 && region.bounds.top >= 0) || !(region.bounds.right > region.bounds.left && region.bounds.bottom > region.bounds.top)) return fail10("invalid_source_region");
    } else if (!segment.sourceCrop.reason) return fail10("missing_source_region_reason");
  }
  for (const [index, segment] of map.omittedSourceSegments.entries()) {
    if (!segment || !ECG_LEADS.includes(segment.lead) || !["panel", "rhythm"].includes(segment.role) || typeof segment.reason !== "string" || !segment.reason) return fail10("invalid_omitted_source_segment");
    if (segment.segmentId !== void 0 || segment.immutableId !== void 0) {
      const id = `${segment.lead}:${segment.role}:omitted:${index}`;
      if (segment.segmentId !== id || segment.immutableId !== (0, import_node_crypto6.createHash)("sha256").update(`${map.runId}:${map.sourceSha256}:${map.canonicalSha256}:${id}`).digest("hex")) return fail10("invalid_omitted_segment_identity");
    }
  }
  return map;
}

// src/lib/digitizer/source-time-publication.ts
var execute3 = (0, import_node_util6.promisify)(import_node_child_process3.execFile);
var digest = (bytes) => (0, import_node_crypto7.createHash)("sha256").update(bytes).digest("hex");
var hash8 = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
var fail9 = () => {
  throw new EvidenceContractError("source_time_publication_mismatch", "Source timing evidence does not match the selected publication.");
};
function sourceTimePublicationEligible(candidate, derived, imageSize) {
  return !derived && candidate.layout === "standard_3x4_with_r1" && candidate.parameters.vectorizer === "dynamic-path" && !candidate.parameters.cropBox && Boolean(candidate.sourceCoordinatePath) && (candidate.parameters.paperSpeedMmPerSecond ?? 25) === 25 && (candidate.parameters.gainMmPerMv ?? 10) === 10 && imageSize.every((n) => Number.isSafeInteger(n) && n >= 200) && imageSize[0] * imageSize[1] <= 12e6;
}
function parseSourceTimeManifest(value, expected) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail9();
  const m = value;
  if (m.version !== 1 || m.method !== "source_grid_time_publication_v1" || !["converted", "refused"].includes(m.state) || m.sourceLabelIdentityPromoted !== false || m.sourceInkVerified !== false || m.requiresReview !== true || m.originRangesAreGeometricNotStatistical !== true || m.waveformConverted !== (m.state === "converted") || Object.entries(expected).some(([key, value2]) => !hash8(value2) || m[key] !== value2) || !m.files || typeof m.files !== "object" || Array.isArray(m.files)) return fail9();
  const inputs = ["input-canonical.csv", "input-uncertainty.csv", "input-segments.json", "source-observation.json"];
  const outputs = ["canonical.csv", "uncertainty.csv", "uncertainty.json", "segments.json", "lineage.csv", "mapping.npz", "conversion.npz", "source-overlay.png"];
  const names = [...inputs, ...m.state === "converted" ? outputs : []].sort();
  if (JSON.stringify(Object.keys(m.files).sort()) !== JSON.stringify(names) || Object.values(m.files).some((f) => !f || !hash8(f.sha256) || !Number.isSafeInteger(f.bytes) || f.bytes < 1 || f.bytes > 128 * 1024 * 1024) || m.files["input-canonical.csv"].sha256 !== expected.inputCanonicalSha256 || m.files["input-uncertainty.csv"].sha256 !== expected.inputUncertaintySha256 || m.files["input-segments.json"].sha256 !== expected.inputSegmentMapSha256) return fail9();
  if (m.state === "converted" ? !hash8(m.outputCanonicalSha256) || m.outputCanonicalSha256 !== m.files["canonical.csv"].sha256 || m.expectedSamples !== 18750 || !Number.isSafeInteger(m.returnedSamples) || m.returnedSamples < 1 || m.returnedSamples > 18750 || !Number.isSafeInteger(m.sourcePublicationExclusions) || m.sourcePublicationExclusions < 0 : typeof m.reason !== "string" || !m.reason || m.outputCanonicalSha256 !== void 0) return fail9();
  return m;
}
async function verifySourceTimePublication(directory, identities) {
  const manifestBytes = await import_node_fs4.promises.readFile(import_node_path4.default.join(directory, "manifest.json"));
  const manifest = parseSourceTimeManifest(JSON.parse(manifestBytes.toString()), identities);
  for (const [name, identity2] of Object.entries(manifest.files)) {
    const file = import_node_path4.default.join(directory, name);
    const stat = await import_node_fs4.promises.lstat(file);
    if (!stat.isFile() || stat.isSymbolicLink() || stat.size !== identity2.bytes || digest(await import_node_fs4.promises.readFile(file)) !== identity2.sha256) return fail9();
  }
  const bundlePath = import_node_path4.default.join(directory, "evidence.zip");
  const result = { manifest, bundlePath, bundleSha256: digest(await import_node_fs4.promises.readFile(bundlePath)) };
  if (manifest.state === "refused") return result;
  const map = validateSegmentEvidence(JSON.parse(await import_node_fs4.promises.readFile(import_node_path4.default.join(directory, "segments.json"), "utf8")), {
    sourceSha256: identities.sourceSha256,
    canonicalSha256: manifest.outputCanonicalSha256
  });
  const original = validateSegmentEvidence(JSON.parse(await import_node_fs4.promises.readFile(import_node_path4.default.join(directory, "input-segments.json"), "utf8")), {
    sourceSha256: identities.sourceSha256,
    canonicalSha256: identities.inputCanonicalSha256
  });
  if (map.runId !== original.runId || map.segments.length !== 12) return fail9();
  for (const segment of map.segments) {
    const before = original.segments.find((s) => s.lead === segment.lead);
    const proof = segment.sourceTimeConversion;
    if (!before || segment.lineageState !== "source_time_conversion_recorded" || !proof || proof.lineageSha256 !== manifest.files["lineage.csv"].sha256 || proof.coordinateSha256 !== identities.coordinateSha256 || proof.inputCanonicalSha256 !== identities.inputCanonicalSha256 || proof.inputUncertaintySha256 !== identities.inputUncertaintySha256 || proof.inputSegmentMapSha256 !== identities.inputSegmentMapSha256 || ["identityState", "identityMethod", "candidateId", "sourceLabel", "polarity", "segmentId", "rowIndex", "panelIndex", "role", "canonicalStartSample", "sampleCount"].some((k) => segment[k] !== before[k])) return fail9();
  }
  const raw = JSON.parse(await import_node_fs4.promises.readFile(import_node_path4.default.join(directory, "uncertainty.json"), "utf8"));
  if (!Array.isArray(raw) || raw.length !== 18750) return fail9();
  const seen = /* @__PURE__ */ new Set();
  const num = (value) => value === "" || value === null ? NaN : typeof value === "number" && Number.isFinite(value) ? value : fail9();
  const uncertaintyRows = raw.map((row) => {
    if (!row || typeof row !== "object") return fail9();
    const segment = map.segments.find((s) => s.lead === row.lead);
    const sample = num(row.canonical_sample), local = num(row.lead_sample), time = num(row.t_s_at_500hz), value = num(row.value_uv);
    const key = `${row.lead}:${sample}`;
    if (!segment || !Number.isSafeInteger(local) || local < 0 || local >= segment.sampleCount || sample !== segment.canonicalStartSample + local || time !== local / 500 || seen.has(key) || ![0, 1].includes(Number(row.annotation_overlap)) || !["observed", "missing", "uncertain_annotation", "uncertain_candidate_disagreement", "uncertainty_unavailable"].includes(String(row.status)) || Number.isFinite(value) !== (segment.support.find((span) => local >= span.startSample && local < span.endSample)?.status === "returned")) return fail9();
    seen.add(key);
    return {
      lead: String(row.lead),
      leadSample: local,
      timeSeconds: time,
      canonicalSample: sample,
      valueUv: value,
      reviewEstimateUv: num(row.review_estimate_uv),
      status: row.status,
      annotationOverlap: row.annotation_overlap === 1,
      candidateCount: num(row.candidate_count),
      candidateSpreadUv: num(row.candidate_spread_uv)
    };
  });
  if (uncertaintyRows.filter((r) => Number.isFinite(r.valueUv)).length !== manifest.returnedSamples) return fail9();
  return {
    ...result,
    canonicalPath: import_node_path4.default.join(directory, "canonical.csv"),
    uncertaintyPath: import_node_path4.default.join(directory, "uncertainty.csv"),
    segmentPath: import_node_path4.default.join(directory, "segments.json"),
    diagnosticPath: import_node_path4.default.join(directory, "source-overlay.png"),
    segmentMap: map,
    uncertaintyRows
  };
}
async function applySourceTimePublication(context) {
  const identities = {
    sourceSha256: context.sourceSha256,
    coordinateSha256: context.coordinateSha256,
    inputCanonicalSha256: digest(await import_node_fs4.promises.readFile(context.canonicalPath)),
    inputUncertaintySha256: digest(await import_node_fs4.promises.readFile(context.uncertaintyPath)),
    inputSegmentMapSha256: digest(await import_node_fs4.promises.readFile(context.segmentPath))
  };
  await import_node_fs4.promises.rm(context.directory, { recursive: true, force: true });
  const release = await context.acquire();
  try {
    context.signal?.throwIfAborted();
    await execute3(
      context.python,
      [
        "-m",
        "ecg_pipeline.source_time",
        "--source",
        context.sourcePath,
        "--coordinates",
        context.coordinatePath,
        "--canonical",
        context.canonicalPath,
        "--uncertainty",
        context.uncertaintyPath,
        "--segments",
        context.segmentPath,
        "--output-dir",
        context.directory,
        "--expected-source-sha256",
        identities.sourceSha256,
        "--expected-coordinate-sha256",
        identities.coordinateSha256
      ],
      { cwd: context.resourceRoot, env: context.environment, signal: context.signal, timeout: 18e4, maxBuffer: 1024 * 1024 }
    );
  } finally {
    release();
  }
  return verifySourceTimePublication(context.directory, identities);
}

// src/lib/neural-digitizer.ts
var import_node_child_process4 = require("node:child_process");
var import_node_crypto8 = require("node:crypto");
var import_node_fs5 = require("node:fs");
var import_node_fs6 = require("node:fs");
var import_node_path6 = __toESM(require("node:path"));
var import_node_util7 = require("node:util");

// config/digitizer-policy.v3.json
var digitizer_policy_v3_default = {
  version: 3,
  profileId: "source-faithful-publication-v3",
  selectorCalibrationContractVersion: 3,
  evidenceBasis: "Engineering thresholds; not clinically calibrated. Inspect source, calibration, missingness and uncertainty before quantitative use.",
  rationale: {
    agreement: "Source-pixel support is not a morphology oracle. Every published complete lead requires agreement with an independent non-derived extraction path.",
    coverage: "Scorable, publishable, boundary, and review-only coverage thresholds distinguish quantitative output from explicitly incomplete review output.",
    layout: "Geometry confidence and lead-fraction limits prevent weak row or column evidence from being promoted as a complete 12-lead layout.",
    nativeTrace: "Native-grid evidence establishes source support but no longer bypasses cross-candidate morphology agreement.",
    inputScale: "Dimension thresholds choose between native extraction, deterministic upscale audit views, and model-scale inference without claiming added source resolution.",
    artifactSafety: "Annotation margins, deterministic geometry correction, background-only moire suppression, boundary masks, amplitude floors, and peer gap limits preserve missingness where artifacts could be mistaken for ECG morphology.",
    selectorCalibration: "Versioned layout and artifact-context risk priors apply only after structural gates. Incompatible parameter contracts and unsupported contexts disable the priors. Priors cannot make an unsafe candidate publishable.",
    stability: "Borderline complete MPS-backed publication decisions require a repeated inference and may escalate to CPU confirmation; an unconfirmed unstable result abstains. Explicit partial/review-only extraction is not erased by instability in a neural corroborator.",
    printedSettings: "Numeric printed speed/gain tokens with original-source coordinates corroborate pulse/grid inference. Conflicts and unsupported settings stop all quantitative candidate routes. Missing OCR evidence does not become a detected default; pulse assumptions and unknown acquisition sampling remain explicit."
  },
  thresholds: {
    disagreementThresholdUv: 75,
    alignmentRadiusSamples: 20,
    alignmentTimeScales: [
      1,
      0.99,
      1.01,
      0.98,
      1.02
    ],
    alignmentTrimFraction: 0.01,
    alignmentSearchMaxSamples: 384,
    minimumScorableLeadSamples: 20,
    minimumScorableLeadCoverage: 0.8,
    minimumPublishableLeadCoverage: 0.95,
    minimumSourceVerifiedBoundaryCoverage: 0.8,
    minimumReviewableLeadCoverage: 0.75,
    minimumReviewLayoutConfidence: 0.75,
    minimumNativeReviewLayoutConfidence: 0.3,
    minimumNativeReviewEvidenceMedian: 0.7,
    minimumNativeReviewEvidenceP10: 0.2,
    lowResolutionNativeMaxDimension: 600,
    lowResolutionNativeMedianRmseUv: 60,
    lowResolutionNativeLeadRmseUv: 75,
    lowResolutionNativeMinimumLeads: 9,
    lowResolutionNativeJumpMargin: 2,
    minimumGeometry3x4Confidence: 0.6,
    minimumGeometry6x2Confidence: 0.5,
    minimumReviewLayoutLeadFraction: 0.9,
    minimumRobustLeadAmplitudeUv: 20,
    constrainedPanelStartMaskFraction: 0.1,
    constrainedPanelEndMaskFraction: 0.03,
    minimumNativeModelInputDimension: 1500,
    annotationOutputMarginFraction: 5e-3,
    blueAnnotationOutputMarginFraction: 0.025,
    maximumPeerGapRepairSamples: 40,
    selectorCalibrationPenaltyPerUv: 100,
    minimumSelectorCalibrationCases: 5,
    publicationWarningPenaltyWeight: 0.01,
    fusionDisagreementPenaltyPerSample: 1,
    minimumQuantitativeSourceLongEdgePixels: 1500,
    minimumQuantitativeSourceShortEdgePixels: 700,
    minimumQuantitativeHighAspectShortEdgePixels: 450,
    quantitativeHighAspectRatioThreshold: 2.2,
    maximumProductionCoreCandidates: 5,
    maximumProductionNeuralCandidates: 12,
    borderlineSelectionScoreGap: 7500,
    borderlineAgreementMarginUv: 15,
    minimumMpsRepeatAgreementLeads: 12
  }
};

// src/lib/digitizer/policy.ts
function validatePolicy(thresholds) {
  if (digitizer_policy_v3_default.version !== 3 || !digitizer_policy_v3_default.profileId || !Number.isInteger(digitizer_policy_v3_default.selectorCalibrationContractVersion) || digitizer_policy_v3_default.selectorCalibrationContractVersion < 1) {
    throw new Error("Unsupported or unnamed digitizer policy profile.");
  }
  for (const [name, value] of Object.entries(thresholds)) {
    if (Array.isArray(value)) {
      if (value.length === 0 || value.some((entry) => !Number.isFinite(entry))) {
        throw new Error(`Digitizer policy ${name} must contain finite values.`);
      }
    } else if (!Number.isFinite(value)) {
      throw new Error(`Digitizer policy ${name} must be finite.`);
    }
  }
}
validatePolicy(digitizer_policy_v3_default.thresholds);
var DIGITIZER_POLICY_VERSION = digitizer_policy_v3_default.version;
var DIGITIZER_POLICY_ID = digitizer_policy_v3_default.profileId;
var DIGITIZER_POLICY_EVIDENCE_BASIS = digitizer_policy_v3_default.evidenceBasis;
var DIGITIZER_SELECTOR_CALIBRATION_CONTRACT_VERSION = digitizer_policy_v3_default.selectorCalibrationContractVersion;
var DIGITIZER_POLICY = Object.freeze(digitizer_policy_v3_default.thresholds);

// src/lib/runtime-paths.ts
var import_node_path5 = __toESM(require("node:path"));
var RESOURCE_ROOT = import_node_path5.default.resolve(
  /* turbopackIgnore: true */
  process.env.WAVEPARSE_RESOURCE_ROOT ?? process.cwd()
);
var WORKSPACE_ROOT = import_node_path5.default.resolve(
  /* turbopackIgnore: true */
  process.env.WAVEPARSE_WORKSPACE_ROOT ?? process.cwd()
);

// src/lib/neural-digitizer.ts
var execFileAsync = (0, import_node_util7.promisify)(import_node_child_process4.execFile);
function resolveNeuralPythonPath() {
  const oedDir = process.env.OPEN_ECG_DIGITIZER_DIR?.trim();
  if (oedDir) {
    const candidate = import_node_path6.default.join(oedDir, ".venv", "bin", "python");
    if ((0, import_node_fs5.existsSync)(candidate)) return candidate;
  }
  return import_node_path6.default.join(WORKSPACE_ROOT, ".external/open-ecg-digitizer/.venv/bin/python");
}
function resolveCleanroomScriptPath() {
  const packaged = import_node_path6.default.join(RESOURCE_ROOT, "scripts/digitize_cleanroom.py");
  if ((0, import_node_fs5.existsSync)(packaged)) return packaged;
  return import_node_path6.default.join(WORKSPACE_ROOT, "scripts/digitize_cleanroom.py");
}
var CleanroomRuntimeIntegrityError = class extends Error {
  constructor(message) {
    super(message);
    this.code = "runtime_unavailable";
    this.name = "CleanroomRuntimeIntegrityError";
  }
};
function resolveCleanroomWeights(quality = "fast") {
  const explicitDir = process.env.WAVEPARSE_CLEANROOM_WEIGHTS_DIR?.trim();
  const roots = explicitDir ? [explicitDir] : [
    process.env.OPEN_ECG_DIGITIZER_DIR?.trim() ? import_node_path6.default.join(process.env.OPEN_ECG_DIGITIZER_DIR.trim(), "cleanroom") : void 0,
    import_node_path6.default.join(WORKSPACE_ROOT, ".external/waveparse-cleanroom-v1"),
    "/Volumes/SeagatePort/alex/WaveParse-CleanRoom-v1"
  ].filter((x) => Boolean(x));
  const firstExisting = (root, candidates) => {
    for (const rel of candidates) {
      const p = import_node_path6.default.join(root, rel);
      if ((0, import_node_fs5.existsSync)(p)) return p;
    }
    return null;
  };
  const rectV5Names = [
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-best-fp16.pt",
    "waveparse-grid-rectifier-v5-fp16.pt"
  ];
  const alignV101Names = [
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v10-best-fp16.pt",
    "waveparse-grid-aligner-v101-fp16.pt"
  ];
  const decoderFamilies = [
    {
      primary: [
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v72-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v7-convnext-base-best-fp16.pt",
        "waveparse-gridformer-v72-convnext-base-fp16.pt"
      ],
      secondary: [
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v72-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v7-swin-v2-b-best-fp16.pt",
        "waveparse-gridformer-v72-swinv2-base-fp16.pt"
      ]
    },
    {
      primary: [
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/waveparse-gridformer-v71-convnext-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-convnext-base-zerod0/waveparse-gridformer-v7-convnext-base-best-fp16.pt",
        "waveparse-gridformer-v71-convnext-base-fp16.pt"
      ],
      secondary: [
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/waveparse-gridformer-v71-swinv2-base-fp16.pt",
        "v3/lead-decoder-gridformer-v71-swinv2-base-zerod0/waveparse-gridformer-v7-swin-v2-b-latest-fp16.pt",
        "waveparse-gridformer-v71-swinv2-base-fp16.pt"
      ]
    }
  ];
  for (const family of decoderFamilies) {
    let rect = null;
    let align = null;
    let dec = null;
    let sec = null;
    for (const r of roots) {
      if (!rect) rect = firstExisting(r, rectV5Names);
      if (!align) align = firstExisting(r, alignV101Names);
      if (!dec) dec = firstExisting(r, family.primary);
      if (!sec) sec = firstExisting(r, family.secondary);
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
              quality: "flagship"
            };
          }
          continue;
        }
        return {
          rectifier: rect,
          cropAligner: align,
          decoder: dec,
          secondaryDecoder: null,
          bilatDxMm: 2.8,
          bilatRangeMm: 0.08,
          quality: "fast"
        };
      }
    }
  }
  if (quality === "flagship") {
    return null;
  }
  const rectNames = [
    "v3/grid-rectifier-v4/waveparse-grid-rectifier-v4-fp16.pt",
    "grid-rectifier/waveparse-grid-rectifier-v4-fp16.pt",
    "waveparse-grid-rectifier-v4-fp16.pt"
  ];
  const selfAlignDecNames = [
    "v3/lead-decoder-gridformer-v6d-zerod0/waveparse-gridformer-v6d-zerod0-fp16.pt",
    "v3/lead-decoder-gridformer-v6d-zerod0/waveparse-gridformer-v6-best-fp16.pt",
    "waveparse-gridformer-v6d-zerod0-fp16.pt"
  ];
  const alignerNames = [
    "v3/self-align-v7b-puredx/waveparse-self-align-v7b-bestd0-fp16.pt",
    "waveparse-self-align-v7b-bestd0-fp16.pt"
  ];
  const decNames = [
    "v3/lead-decoder-v2e-stage2-v7b/waveparse-v2e-stage2-v7b-step2400-fp16.pt",
    "waveparse-v2e-stage2-v7b-step2400-fp16.pt"
  ];
  let rectifier = null;
  let cropAligner = null;
  let decoder = null;
  for (const r of roots) {
    const rRect = firstExisting(r, rectNames);
    const rSelfAlignDec = firstExisting(r, selfAlignDecNames);
    if ((rRect || rectifier) && rSelfAlignDec) {
      return {
        rectifier: rRect ?? rectifier,
        cropAligner: null,
        decoder: rSelfAlignDec,
        secondaryDecoder: null,
        bilatDxMm: 0,
        bilatRangeMm: 0.08,
        quality: "fast"
      };
    }
    if (!rectifier && rRect) {
      rectifier = rRect;
    }
    if (!cropAligner) {
      cropAligner = firstExisting(r, alignerNames);
    }
    if (!decoder) {
      decoder = firstExisting(r, decNames);
    }
    if (rectifier && cropAligner && decoder) {
      return {
        rectifier,
        cropAligner,
        decoder,
        secondaryDecoder: null,
        bilatDxMm: 0,
        bilatRangeMm: 0.08,
        quality: "fast"
      };
    }
  }
  return null;
}
var NEURAL_SCRIPT_PATH = import_node_path6.default.join(WORKSPACE_ROOT, "scripts/digitize_ecg.py");
var STAGE0_WEIGHT_PATH = import_node_path6.default.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/weight/stage0-last.checkpoint.pth"
);
var STAGE1_WEIGHT_PATH = import_node_path6.default.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/weight/stage1-last.checkpoint.pth"
);
var COAT_VGG_WEIGHT_PATH = import_node_path6.default.join(
  WORKSPACE_ROOT,
  ".external/heatmap-decoder-20261115-v1/assets/FINAL_01-19__21-15-59.746642_ALLDATA_FINAL_COAT512_VGG1024_GT1000_LR2en4_SEED980611_ep3_step70007_val_SNR28.006985.ckpt"
);
var STAGE2_WEIGHT_PATH = import_node_path6.default.join(
  WORKSPACE_ROOT,
  ".external/dense-grid-frontend-20261109-v1/decoder-review-v1/weight/stage2-00005810.checkpoint.pth"
);
function configuredNeuralDecoderMode(quality = "fast") {
  const raw = (process.env.WAVEPARSE_NEURAL_ENGINE ?? "auto").trim().toLowerCase();
  if (raw === "off" || raw === "false" || raw === "0" || raw === "legacy") {
    return null;
  }
  const pyPath = resolveNeuralPythonPath();
  if (!(0, import_node_fs5.existsSync)(pyPath)) {
    return null;
  }
  const cleanroomScript = resolveCleanroomScriptPath();
  const cleanroomWeights = resolveCleanroomWeights(quality);
  if (raw === "cleanroom") {
    return (0, import_node_fs5.existsSync)(cleanroomScript) && cleanroomWeights ? "cleanroom" : null;
  }
  if (raw === "auto" && (0, import_node_fs5.existsSync)(cleanroomScript) && cleanroomWeights) {
    return "cleanroom";
  }
  if (!(0, import_node_fs5.existsSync)(NEURAL_SCRIPT_PATH)) {
    return null;
  }
  if (!(0, import_node_fs5.existsSync)(STAGE0_WEIGHT_PATH) || !(0, import_node_fs5.existsSync)(STAGE1_WEIGHT_PATH)) {
    return null;
  }
  if (raw === "stage2") {
    return (0, import_node_fs5.existsSync)(STAGE2_WEIGHT_PATH) ? "stage2" : null;
  }
  if ((0, import_node_fs5.existsSync)(COAT_VGG_WEIGHT_PATH)) {
    return "coat_vgg";
  }
  if ((0, import_node_fs5.existsSync)(STAGE2_WEIGHT_PATH)) {
    return "stage2";
  }
  return null;
}
async function signedAsset(label, absolutePath, mimeType, sourceSha256) {
  const bytes = await import_node_fs6.promises.readFile(absolutePath);
  const rel = import_node_path6.default.relative(WORKSPACE_ROOT, absolutePath).split(import_node_path6.default.sep).join("/");
  return {
    label,
    path: rel,
    mimeType,
    sizeBytes: bytes.byteLength,
    identity: {
      version: 1,
      algorithm: "sha256",
      sha256: (0, import_node_crypto8.createHash)("sha256").update(bytes).digest("hex"),
      sizeBytes: bytes.byteLength,
      sourceSha256,
      recordedAt: (/* @__PURE__ */ new Date()).toISOString()
    }
  };
}
var RUNTIME_INTEGRITY_EXIT_CODE = 78;
function buildCleanroomWeightArgs(cleanroomWeights) {
  if (!cleanroomWeights) return [];
  return [
    "--quality",
    cleanroomWeights.quality,
    "--rectifier-weights",
    cleanroomWeights.rectifier,
    ...cleanroomWeights.cropAligner ? ["--crop-aligner-weights", cleanroomWeights.cropAligner] : [],
    "--decoder-weights",
    cleanroomWeights.decoder,
    ...cleanroomWeights.secondaryDecoder ? ["--secondary-decoder-weights", cleanroomWeights.secondaryDecoder] : [],
    ...cleanroomWeights.bilatDxMm > 0 ? [
      "--aligner-bilat-dx-mm",
      String(cleanroomWeights.bilatDxMm),
      "--aligner-bilat-range-mm",
      String(cleanroomWeights.bilatRangeMm)
    ] : []
  ];
}
function buildCleanroomSubprocessEnv(requestedDevice) {
  const env = {
    ...process.env,
    PYTHONPATH: [RESOURCE_ROOT, WORKSPACE_ROOT, process.env.PYTHONPATH].filter(Boolean).join(import_node_path6.default.delimiter),
    PYTORCH_ENABLE_MPS_FALLBACK: "1",
    MPLBACKEND: "Agg"
  };
  if (process.platform === "darwin" && requestedDevice === "cpu") {
    env.MallocLargeCache = "0";
  }
  return env;
}
function extractIntegrityError(stderr, code) {
  const text = typeof stderr === "string" ? stderr : "";
  const idx = text.lastIndexOf("WAVEPARSE_RUNTIME_INTEGRITY_ERROR:");
  if (idx >= 0) {
    return text.slice(idx + "WAVEPARSE_RUNTIME_INTEGRITY_ERROR:".length).trim().split("\n")[0] || "Runtime integrity verification failed.";
  }
  if (code === RUNTIME_INTEGRITY_EXIT_CODE) {
    return text.trim().slice(-2e3) || "Runtime integrity verification failed.";
  }
  return null;
}
var CleanroomWorkerSession = class {
  constructor() {
    this.child = null;
    this.configKey = null;
    this.buffer = "";
    this.stderrTail = "";
    this.pending = null;
    this.readyPromise = null;
  }
  killGroup(child, sig) {
    try {
      if (child.pid) {
        if (process.platform !== "win32") process.kill(-child.pid, sig);
        else child.kill(sig);
      }
    } catch {
    }
  }
  async ensureStarted(pyPath, scriptPath, device, cleanroomWeights) {
    const env = buildCleanroomSubprocessEnv(device);
    const key = JSON.stringify([
      pyPath,
      scriptPath,
      device,
      cleanroomWeights,
      env.WAVEPARSE_VERIFY_RUNTIME_ENV ?? "",
      env.WAVEPARSE_VERIFY_WEIGHTS_JSON ?? "",
      env.WAVEPARSE_OCR_MODELS_JSON ?? "",
      env.WAVEPARSE_EXPECTED_PYTHON ?? ""
    ]);
    if (this.child && this.child.exitCode === null && !this.child.killed && this.configKey === key) {
      if (this.readyPromise) await this.readyPromise;
      return;
    }
    await this.close();
    const args = [
      scriptPath,
      "--worker-stdio",
      "--device",
      device,
      ...buildCleanroomWeightArgs(cleanroomWeights),
      "--export-wfdb",
      "--export-json"
    ];
    const child = (0, import_node_child_process4.spawn)(pyPath, args, {
      cwd: WORKSPACE_ROOT,
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
      env
    });
    this.child = child;
    this.configKey = key;
    this.buffer = "";
    this.stderrTail = "";
    child.stderr.setEncoding("utf8").on("data", (chunk) => {
      this.stderrTail = (this.stderrTail + chunk).slice(-8192);
    });
    child.stdin.on("error", () => {
    });
    child.stdout.setEncoding("utf8").on("data", (chunk) => {
      this.buffer += chunk;
      let nl;
      while ((nl = this.buffer.indexOf("\n")) >= 0) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (!line) continue;
        try {
          const msg = JSON.parse(line);
          const waiter = this.pending;
          if (waiter) {
            this.pending = null;
            waiter.resolve(msg);
          }
        } catch (err) {
          const waiter = this.pending;
          if (waiter) {
            this.pending = null;
            waiter.reject(err instanceof Error ? err : new Error(String(err)));
          }
        }
      }
    });
    child.on("close", (code) => {
      if (this.child === child) {
        this.child = null;
        this.configKey = null;
        this.readyPromise = null;
      }
      const waiter = this.pending;
      if (waiter) {
        this.pending = null;
        const integrityMsg = extractIntegrityError(this.stderrTail, code ?? void 0);
        if (integrityMsg) {
          waiter.reject(new CleanroomRuntimeIntegrityError(integrityMsg));
        } else {
          waiter.reject(new Error(this.stderrTail.trim() || `Clean-room worker exited with code ${code}.`));
        }
      }
    });
    child.on("error", (err) => {
      if (this.child === child) {
        this.child = null;
        this.configKey = null;
        this.readyPromise = null;
      }
      const waiter = this.pending;
      if (waiter) {
        this.pending = null;
        waiter.reject(err);
      }
    });
    this.readyPromise = new Promise((resolve, reject) => {
      this.pending = {
        resolve: (msg) => {
          if (msg.type === "ready") {
            resolve();
          } else if (msg.type === "fatal" && msg.code === "runtime_unavailable") {
            reject(new CleanroomRuntimeIntegrityError(String(msg.error ?? "Runtime integrity verification failed.")));
          } else {
            reject(new Error(String(msg.error ?? `Unexpected worker startup message: ${JSON.stringify(msg)}`)));
          }
        },
        reject
      };
    });
    try {
      await this.readyPromise;
    } catch (err) {
      await this.close();
      throw err;
    }
  }
  async digitize(params) {
    if (params.signal?.aborted) {
      throw new Error("cancelled");
    }
    await this.ensureStarted(params.pyPath, params.scriptPath, params.device, params.cleanroomWeights);
    const child = this.child;
    if (!child || child.exitCode !== null) {
      throw new Error("Clean-room worker is not running.");
    }
    const reqId = (0, import_node_crypto8.randomUUID)();
    let aborted = false;
    const onAbort = () => {
      aborted = true;
      void this.forceReset();
    };
    params.signal?.addEventListener("abort", onAbort, { once: true });
    try {
      const msg = await new Promise((resolve, reject) => {
        if (params.signal?.aborted) {
          reject(new Error("cancelled"));
          return;
        }
        this.pending = { resolve, reject };
        child.stdin.write(
          JSON.stringify({
            type: "digitize",
            id: reqId,
            input: params.sourcePath,
            outDir: params.exportsDir,
            exportWfdb: true,
            exportJson: true
          }) + "\n"
        );
      });
      if (msg.type === "error") {
        throw new Error(String(msg.error ?? "Clean-room worker digitization failed."));
      }
      if (msg.type !== "ok") {
        throw new Error(`Unexpected clean-room worker response: ${JSON.stringify(msg)}`);
      }
    } catch (err) {
      if (aborted || params.signal?.aborted) {
        throw new Error("cancelled");
      }
      throw err;
    } finally {
      params.signal?.removeEventListener("abort", onAbort);
    }
  }
  async forceReset() {
    const child = this.child;
    this.child = null;
    this.configKey = null;
    this.readyPromise = null;
    const waiter = this.pending;
    if (waiter) {
      this.pending = null;
      waiter.reject(new Error("cancelled"));
    }
    if (child && child.exitCode === null) {
      this.killGroup(child, "SIGTERM");
      await new Promise((resolve) => {
        const t = setTimeout(() => {
          this.killGroup(child, "SIGKILL");
          resolve();
        }, 3e3);
        t.unref();
        child.once("close", () => {
          clearTimeout(t);
          resolve();
        });
      });
    }
  }
  async close() {
    const child = this.child;
    this.child = null;
    this.configKey = null;
    this.readyPromise = null;
    if (!child || child.exitCode !== null) return;
    try {
      child.stdin.write(JSON.stringify({ type: "shutdown" }) + "\n");
      child.stdin.end();
    } catch {
    }
    await new Promise((resolve) => {
      const t = setTimeout(() => {
        this.killGroup(child, "SIGTERM");
        const t2 = setTimeout(() => {
          this.killGroup(child, "SIGKILL");
          resolve();
        }, 2e3);
        t2.unref();
      }, 3e3);
      t.unref();
      child.once("close", () => {
        clearTimeout(t);
        resolve();
      });
    });
  }
};
async function tryNeuralDigitizeRun(run, verifiedSourceSha256, options = {}) {
  const requestedQuality = options.quality ?? "fast";
  const decoderMode = configuredNeuralDecoderMode(requestedQuality);
  if (!decoderMode || !run.assets.input) {
    return null;
  }
  const sourcePath = import_node_path6.default.resolve(WORKSPACE_ROOT, run.assets.input.path);
  const exportsDir = import_node_path6.default.join(WORKSPACE_ROOT, "storage", "runs", run.id, "exports");
  await import_node_fs6.promises.mkdir(exportsDir, { recursive: true });
  const startedAt = performance.now();
  const pyPath = resolveNeuralPythonPath();
  const cleanroomWeights = decoderMode === "cleanroom" ? resolveCleanroomWeights(requestedQuality) : null;
  const requestedDevice = process.env.ECG_DIGITIZER_DEVICE ?? "auto";
  if (decoderMode === "cleanroom" && options.workerSession) {
    try {
      await options.workerSession.digitize({
        pyPath,
        scriptPath: resolveCleanroomScriptPath(),
        device: requestedDevice,
        cleanroomWeights,
        sourcePath,
        exportsDir,
        signal: options.signal
      });
    } catch (error) {
      if (error instanceof CleanroomRuntimeIntegrityError) {
        throw error;
      }
      if (options.signal?.aborted) {
        throw error;
      }
      return null;
    }
  } else {
    const args = decoderMode === "cleanroom" ? [
      resolveCleanroomScriptPath(),
      sourcePath,
      "--out-dir",
      exportsDir,
      "--device",
      requestedDevice,
      ...buildCleanroomWeightArgs(cleanroomWeights),
      "--export-wfdb",
      "--export-json"
    ] : [
      NEURAL_SCRIPT_PATH,
      sourcePath,
      "--out-dir",
      exportsDir,
      "--decoder",
      decoderMode,
      "--layout",
      import_node_path6.default.extname(sourcePath).toLowerCase() === ".pdf" ? "auto" : "3x4",
      "--export-wfdb",
      "--export-json"
    ];
    try {
      await execFileAsync(pyPath, args, {
        cwd: WORKSPACE_ROOT,
        signal: options.signal,
        maxBuffer: 10 * 1024 * 1024,
        env: buildCleanroomSubprocessEnv(requestedDevice)
      });
    } catch (error) {
      const code = typeof error === "object" && error !== null && "code" in error ? error.code : void 0;
      const stderr = typeof error === "object" && error !== null && "stderr" in error ? String(error.stderr ?? "") : void 0;
      const integrityMsg = extractIntegrityError(stderr, code);
      if (integrityMsg) {
        throw new CleanroomRuntimeIntegrityError(integrityMsg);
      }
      if (code === 3) {
        return null;
      }
      if (options.signal?.aborted) {
        throw error;
      }
      return null;
    }
  }
  const metadataPath = import_node_path6.default.join(exportsDir, "metadata.json");
  const rawMeta = await import_node_fs6.promises.readFile(metadataPath, "utf8");
  const preprocessingDir = import_node_path6.default.join(WORKSPACE_ROOT, "storage", "runs", run.id, "preprocessing");
  await import_node_fs6.promises.mkdir(preprocessingDir, { recursive: true });
  const provenancePath = import_node_path6.default.join(preprocessingDir, "provenance.json");
  await import_node_fs6.promises.writeFile(provenancePath, rawMeta, "utf8");
  const meta = JSON.parse(rawMeta);
  if (meta.decoder?.device) {
    options.onResolvedDevice?.(meta.decoder.device);
  }
  const [sourceHeight, sourceWidth] = meta.inputShapeHW;
  const cq = meta.clinicalQuality;
  const layout = meta.layout ?? "standard_3x4_with_r1";
  const isFlagshipCleanroom = decoderMode === "cleanroom" && meta.engine !== "waveparse_vector_pdf_lossless" && (meta.quality === "flagship" || requestedQuality === "flagship" || Boolean(cleanroomWeights?.secondaryDecoder));
  const candidateId = meta.engine === "waveparse_vector_pdf_lossless" ? "waveparse-vector-pdf-lossless" : decoderMode === "cleanroom" ? isFlagshipCleanroom ? "waveparse-cleanroom-mit-flagship" : "waveparse-cleanroom-mit-v1" : decoderMode === "coat_vgg" ? "neural-densegrid-coat-vgg19" : "neural-densegrid-stage2";
  const candidateLabel = meta.engine === "waveparse_vector_pdf_lossless" ? "WaveParse Lossless Vector PDF (MIT)" : decoderMode === "cleanroom" ? isFlagshipCleanroom ? "WaveParse Clean-Room MIT (Flagship 2-Backbone Ensemble)" : "WaveParse Clean-Room MIT (Universal Any-Layout)" : decoderMode === "coat_vgg" ? "DenseGrid TPS + CoaT/VGG19 (1024px)" : "DenseGrid TPS + Stage 2 (fast)";
  const refuseAutomaticInterpretation = Boolean(
    cq.refuseAutomaticInterpretation || cq.disposition === "review_required"
  );
  const refusalReasons = Array.isArray(cq.refusalReasons) ? cq.refusalReasons.filter((r) => typeof r === "string" && r.length > 0) : [];
  const uncertaintyScore01 = typeof cq.uncertaintyScore01 === "number" && Number.isFinite(cq.uncertaintyScore01) ? cq.uncertaintyScore01 : void 0;
  const uncertaintySignals = cq.uncertaintySignals && typeof cq.uncertaintySignals === "object" && !Array.isArray(cq.uncertaintySignals) ? cq.uncertaintySignals : void 0;
  const warnings = cq.warnings.map((w) => ({
    severity: cq.disposition === "review_required" || refuseAutomaticInterpretation ? "error" : "warning",
    message: w
  }));
  const qaLeads = {};
  for (const [lead, info] of Object.entries(cq.perLead ?? {})) {
    const expected = lead === "II" ? 5e3 : 1250;
    const finiteSamples = Math.round(info.coverage * expected);
    const missingSamples = Math.max(0, expected - finiteSamples);
    qaLeads[lead] = {
      expectedSamples: expected,
      finiteSamples,
      missingSamples,
      maxGapSamples: 0,
      outsideSegmentSamples: 0
    };
  }
  const shortRmse = cq.physicsSelfChecks?.shortVsLongII.rmseUv ?? null;
  const einthovenRmse = cq.physicsSelfChecks?.einthovenIPlusIIIvsII.rmseUv ?? null;
  const gridFrac = cq.geometry?.gridFraction ?? 1;
  const physicsSummary = [
    shortRmse !== null ? `Short-vs-Long II ${shortRmse.toFixed(1)} \xB5V` : null,
    einthovenRmse !== null ? `Einthoven ${einthovenRmse.toFixed(1)} \xB5V` : null,
    cq.geometry ? `grid ${cq.geometry.gridObserved}/${cq.geometry.gridTotal}` : meta.engine
  ].filter(Boolean).join(", ");
  const qaPassed = cq.disposition !== "review_required" && !refuseAutomaticInterpretation;
  const runtimeMs = Math.round(performance.now() - startedAt);
  const [diagnostic, paperRender, canonicalCsv, segmentsCsv, uncertaintyCsv, provenanceJson] = await Promise.all([
    signedAsset(
      "Untouched-source trace overlay",
      import_node_path6.default.join(exportsDir, "source-overlay.png"),
      "image/png",
      verifiedSourceSha256
    ),
    signedAsset(
      "ECG-paper render",
      import_node_path6.default.join(exportsDir, "paper-render.png"),
      "image/png",
      verifiedSourceSha256
    ),
    signedAsset(
      "Canonical CSV",
      import_node_path6.default.join(exportsDir, "canonical-uv.csv"),
      "text/csv; charset=utf-8",
      verifiedSourceSha256
    ),
    signedAsset(
      "Compact 500 Hz CSV",
      import_node_path6.default.join(exportsDir, "segments-500hz.csv"),
      "text/csv; charset=utf-8",
      verifiedSourceSha256
    ),
    signedAsset(
      "Sample-level uncertainty",
      import_node_path6.default.join(exportsDir, "uncertainty-500hz.csv"),
      "text/csv; charset=utf-8",
      verifiedSourceSha256
    ),
    signedAsset(
      "Digitization metadata & clinical quality",
      provenancePath,
      "application/json; charset=utf-8",
      verifiedSourceSha256
    )
  ]);
  const wfdbHeaPath = import_node_path6.default.join(exportsDir, "digitized_ecg.hea");
  const wfdbDatPath = import_node_path6.default.join(exportsDir, "digitized_ecg.dat");
  const downstreamJsonPath = import_node_path6.default.join(exportsDir, "downstream-ecg.json");
  const [wfdbHeader, wfdbSignal, downstreamJson] = await Promise.all([
    (0, import_node_fs5.existsSync)(wfdbHeaPath) ? signedAsset("PhysioNet WFDB Header (.hea)", wfdbHeaPath, "text/plain; charset=utf-8", verifiedSourceSha256) : Promise.resolve(void 0),
    (0, import_node_fs5.existsSync)(wfdbDatPath) ? signedAsset("PhysioNet WFDB Signal (.dat)", wfdbDatPath, "application/octet-stream", verifiedSourceSha256) : Promise.resolve(void 0),
    (0, import_node_fs5.existsSync)(downstreamJsonPath) ? signedAsset("Downstream Medical JSON", downstreamJsonPath, "application/json; charset=utf-8", verifiedSourceSha256) : Promise.resolve(void 0)
  ]);
  const confidenceReasons = [];
  if (cq.warnings.length > 0) {
    confidenceReasons.push(...cq.warnings);
  }
  for (const reason of refusalReasons) {
    if (!confidenceReasons.includes(reason)) {
      confidenceReasons.push(reason);
    }
  }
  const paperSpeed = meta.calibration?.paperSpeedMmPerSecond ?? 25;
  const gainMmPerMv = meta.calibration?.gainMmPerMv ?? 10;
  const effectiveSampleRateHz = meta.calibration?.effectiveSampleRateHz ?? 500;
  const calibrationConfidence = Number(
    (meta.calibration?.confidence ?? gridFrac).toFixed(4)
  );
  return {
    status: "needs_review",
    publicationDecision: {
      policyId: DIGITIZER_POLICY_ID,
      policyVersion: DIGITIZER_POLICY_VERSION,
      outcome: "needs_review",
      reasonCode: cq.disposition === "usable" && !refuseAutomaticInterpretation ? "source_verified" : "reviewable_constrained",
      candidateId
    },
    message: refuseAutomaticInterpretation ? `WaveParse Neural (${candidateLabel}) flagged automatic interpretation refusal (${refusalReasons.join(", ") || cq.disposition}; ${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Source comparison is required before clinical use.` : cq.disposition === "usable" ? `WaveParse Neural (${candidateLabel}) completed locally (${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Visual verification against the source overlay is required before clinical use.` : `WaveParse Neural (${candidateLabel}) completed with ${cq.warnings.length} clinical quality warning(s) (${paperSpeed} mm/s, ${gainMmPerMv} mm/mV, ${physicsSummary}). Compare the source overlay before clinical use.`,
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
      engine: meta.engine === "waveparse_vector_pdf_lossless" ? "WaveParse-Vector-PDF-MIT" : decoderMode === "cleanroom" ? "WaveParse-CleanRoom-MIT" : "WaveParse-Neural-3x4",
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
            planningPhase: "core"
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
            ...refusalReasons.length > 0 ? { refusalReasons } : {},
            ...uncertaintyScore01 !== void 0 ? { uncertaintyScore01 } : {},
            ...uncertaintySignals ? { uncertaintySignals } : {}
          }
        }
      ]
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
      ...confidenceReasons.length > 0 ? { confidenceReasons } : {},
      refuseAutomaticInterpretation,
      ...refusalReasons.length > 0 ? { refusalReasons } : {},
      ...uncertaintyScore01 !== void 0 ? { uncertaintyScore01 } : {},
      ...uncertaintySignals ? { uncertaintySignals } : {},
      reviewRequired: true
    },
    assets: {
      ...run.assets,
      diagnostic,
      paperRender,
      canonicalCsv,
      segmentsCsv,
      uncertaintyCsv,
      ...wfdbHeader ? { wfdbHeader } : {},
      ...wfdbSignal ? { wfdbSignal } : {},
      ...downstreamJson ? { downstreamJson } : {},
      provenanceJson
    },
    updatedAt: (/* @__PURE__ */ new Date()).toISOString()
  };
}

// src/lib/digitizer.ts
var import_node_util8 = require("node:util");

// src/lib/runs.ts
var import_node_child_process5 = require("node:child_process");
var import_node_crypto9 = require("node:crypto");
var import_node_fs8 = require("node:fs");
var import_node_os = __toESM(require("node:os"));
var import_node_path7 = __toESM(require("node:path"));

// config/capture-quality.v1.json
var capture_quality_v1_default = {
  version: 1,
  profileId: "acquisition-source-quality-v1",
  evidenceBasis: "Acquisition-time targets reuse deterministic source-resolution, sharpness, glare, screen-artifact, and page-geometry evidence already used by the digitizer. They report expected fidelity and retake guidance but do not prove that visible ECG traces are unrecoverable. Camera captures use higher preferred resolution targets than archival imports because the operator can retake them.",
  thresholds: {
    minimumCameraLongEdgePixels: 2400,
    minimumCameraShortEdgePixels: 1200,
    minimumCameraHighAspectShortEdgePixels: 700,
    highAspectRatioThreshold: 2.2,
    minimumCaptureSharpnessLaplacianVariance: 200,
    maximumCapturePerspectiveStrength: 0.025,
    maximumCaptureRotationDegrees: 0.75,
    minimumDetectedPageAreaFraction: 0.55,
    clientAnalysisLongEdgePixels: 1200,
    clientMinimumSharpnessLaplacianVariance: 200,
    clientSevereBlurLaplacianVariance: 50,
    clientMinimumContrastRange: 45,
    clientSevereContrastRange: 25,
    clientMinimumInkWidthFraction: 0.55,
    clientMinimumInkHeightFraction: 0.3,
    stableReadyFrameCount: 4
  }
};

// src/lib/digitizer/capture-quality.ts
var CAPTURE_QUALITY_POLICY_ID = capture_quality_v1_default.profileId;
var CAPTURE_QUALITY_THRESHOLDS = Object.freeze(
  capture_quality_v1_default.thresholds
);
var CAPTURE_CHECK_IDS = /* @__PURE__ */ new Set([
  "resolution",
  "focus",
  "contrast",
  "framing",
  "perspective",
  "glare",
  "source"
]);
var CAPTURE_CHECK_STATUSES = /* @__PURE__ */ new Set([
  "pass",
  "warning",
  "fail"
]);
function isCaptureQualitySummary(value) {
  if (!isRecord(value)) return false;
  const source = value.source;
  const metrics = value.metrics;
  const checks = value.checks;
  if (value.version !== 1 || typeof value.policyId !== "string" || value.policyId.length === 0 || typeof value.checkedAt !== "string" || !Number.isFinite(Date.parse(value.checkedAt)) || value.captureMethod !== "camera" && value.captureMethod !== "upload" || value.outcome !== "ready" && value.outcome !== "retake" || typeof value.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.sourceSha256) || !isRecord(source) || !Number.isSafeInteger(source.width) || Number(source.width) <= 0 || !Number.isSafeInteger(source.height) || Number(source.height) <= 0 || source.format !== void 0 && typeof source.format !== "string" || !isRecord(metrics) || !captureMetricsAreValid(metrics) || !Array.isArray(checks) || checks.length === 0) {
    return false;
  }
  const validChecks = checks.every((check) => {
    if (!isRecord(check)) return false;
    return typeof check.id === "string" && CAPTURE_CHECK_IDS.has(check.id) && typeof check.label === "string" && check.label.length > 0 && typeof check.status === "string" && CAPTURE_CHECK_STATUSES.has(check.status) && typeof check.detail === "string" && check.detail.length > 0 && (check.guidance === void 0 || typeof check.guidance === "string");
  });
  if (!validChecks) return false;
  const hasFailure = checks.some(
    (check) => isRecord(check) && check.status === "fail"
  );
  return value.outcome === "retake" ? hasFailure : !hasFailure;
}
function evaluatePreprocessingCaptureQuality(report, captureMethod, checkedAt = (/* @__PURE__ */ new Date()).toISOString()) {
  const inputQuality = report.inputQuality;
  const adaptive = report.adaptivePreprocessing;
  const artifacts = report.artifactPreprocessing;
  const geometry = report.geometryCorrection;
  const longEdge = Math.max(report.source.width, report.source.height);
  const shortEdge = Math.min(report.source.width, report.source.height);
  const aspectRatio = longEdge / Math.max(shortEdge, 1);
  const cameraShortEdge = aspectRatio >= CAPTURE_QUALITY_THRESHOLDS.highAspectRatioThreshold ? CAPTURE_QUALITY_THRESHOLDS.minimumCameraHighAspectShortEdgePixels : CAPTURE_QUALITY_THRESHOLDS.minimumCameraShortEdgePixels;
  const minimumLongEdge = captureMethod === "camera" ? CAPTURE_QUALITY_THRESHOLDS.minimumCameraLongEdgePixels : inputQuality?.minimumQuantitativeLongEdgePixels ?? 1500;
  const minimumShortEdge = captureMethod === "camera" ? cameraShortEdge : effectiveUploadShortEdge(report, aspectRatio);
  const checks = [];
  checks.push(
    longEdge >= minimumLongEdge && shortEdge >= minimumShortEdge ? passing(
      "resolution",
      "Native resolution",
      `${report.source.width} \xD7 ${report.source.height} px preserves enough source detail.`
    ) : warning(
      "resolution",
      "Native resolution",
      `${report.source.width} \xD7 ${report.source.height} px is below the ${minimumLongEdge} \xD7 ${minimumShortEdge} px acquisition floor.`,
      captureMethod === "camera" ? "Move closer and retake with the rear camera at full resolution." : "Use the original scan or export rather than a screenshot or compressed copy."
    )
  );
  const sharpness = adaptive?.sharpnessLaplacianVariance;
  const focusPassed = Boolean(
    adaptive && adaptive.blurRejected !== true && (adaptive.traceDominantSmoothSource === true || sharpness === void 0 || sharpness >= CAPTURE_QUALITY_THRESHOLDS.minimumCaptureSharpnessLaplacianVariance)
  );
  checks.push(
    focusPassed ? passing(
      "focus",
      "Focus and motion",
      sharpness === void 0 ? "No supported blur warning was detected." : `Edge sharpness ${sharpness.toFixed(0)} passed the capture floor.`
    ) : warning(
      "focus",
      "Focus and motion",
      `Edge sharpness ${Number(sharpness ?? 0).toFixed(0)} indicates lost trace detail.`,
      "Clean the lens, brace the phone, tap the ECG to focus, and retake."
    )
  );
  const perspectiveStrength = geometry?.perspectiveStrength ?? 0;
  const rotationDegrees = Math.abs(geometry?.rotationDegrees ?? 0);
  const perspectivePassed = perspectiveStrength < CAPTURE_QUALITY_THRESHOLDS.maximumCapturePerspectiveStrength && rotationDegrees < CAPTURE_QUALITY_THRESHOLDS.maximumCaptureRotationDegrees;
  checks.push(
    perspectivePassed ? passing(
      "perspective",
      "Camera alignment",
      "The ECG is sufficiently square to the camera."
    ) : warning(
      "perspective",
      "Camera alignment",
      `Detected ${formatPercent(perspectiveStrength)} perspective distortion and ${rotationDegrees.toFixed(1)}\xB0 rotation.`,
      "Place the ECG flat and hold the camera directly above it with all four edges parallel to the guide."
    )
  );
  const pageArea = geometry?.pageAreaFraction;
  const framingPassed = pageArea === void 0 || geometry?.pageBoundaryCrop !== true || pageArea >= CAPTURE_QUALITY_THRESHOLDS.minimumDetectedPageAreaFraction;
  checks.push(
    framingPassed ? passing(
      "framing",
      "Page framing",
      pageArea === void 0 ? "No undersized page boundary was detected." : `The ECG occupies ${formatPercent(pageArea)} of the frame.`
    ) : warning(
      "framing",
      "Page framing",
      `The ECG occupies only ${formatPercent(pageArea ?? 0)} of the frame.`,
      "Move closer while keeping the entire ECG, labels, and calibration pulse visible."
    )
  );
  checks.push(
    artifacts?.glareLikely !== true ? passing("glare", "Lighting", "No supported glare pattern was detected.") : warning(
      "glare",
      "Lighting",
      `Glare covers ${formatPercent(artifacts.glareFraction)} of the corrected page.`,
      "Turn off flash and use diffuse light from both sides before retaking."
    )
  );
  checks.push(
    artifacts?.screenArtifactLikely !== true ? passing(
      "source",
      "Original source",
      "No screen moir\xE9 pattern was detected."
    ) : warning(
      "source",
      "Original source",
      "A screen or display moir\xE9 pattern was detected.",
      "Photograph the paper ECG or import the original image/PDF export instead of photographing a screen."
    )
  );
  if (inputQuality?.quantitativeEligible === false) {
    replaceOrAppendWarning(
      checks,
      "resolution",
      "Native source information",
      "The source is below the preferred native-information target; extraction will continue with lower-confidence fidelity reporting.",
      "For higher fidelity, retake from the original paper at full resolution without digital zoom."
    );
  }
  return {
    version: 1,
    policyId: CAPTURE_QUALITY_POLICY_ID,
    checkedAt,
    captureMethod,
    outcome: checks.some((check) => check.status === "fail") ? "retake" : "ready",
    sourceSha256: report.sourceSha256,
    source: report.source,
    metrics: {
      ...sharpness === void 0 ? {} : { sharpnessLaplacianVariance: sharpness },
      ...geometry ? {
        perspectiveStrength,
        rotationDegrees: geometry.rotationDegrees,
        ...pageArea === void 0 ? {} : { pageAreaFraction: pageArea }
      } : {},
      ...artifacts ? {
        glareFraction: artifacts.glareFraction,
        chromaMoireScore: artifacts.chromaMoireScore
      } : {}
    },
    checks
  };
}
function effectiveUploadShortEdge(report, aspectRatio) {
  const input = report.inputQuality;
  if (input?.effectiveMinimumQuantitativeShortEdgePixels !== void 0) {
    return input.effectiveMinimumQuantitativeShortEdgePixels;
  }
  return aspectRatio >= (input?.quantitativeHighAspectRatioThreshold ?? 2.2) ? input?.minimumQuantitativeHighAspectShortEdgePixels ?? 450 : input?.minimumQuantitativeShortEdgePixels ?? 700;
}
function passing(id, label, detail) {
  return { id, label, status: "pass", detail };
}
function warning(id, label, detail, guidance) {
  return { id, label, status: "warning", detail, guidance };
}
function replaceOrAppendWarning(checks, id, label, detail, guidance) {
  const index = checks.findIndex((check) => check.id === id);
  const qualityWarning = warning(id, label, detail, guidance);
  if (index === -1) checks.push(qualityWarning);
  else checks[index] = qualityWarning;
}
function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}
function captureMetricsAreValid(metrics) {
  return [
    "sharpnessLaplacianVariance",
    "perspectiveStrength",
    "rotationDegrees",
    "pageAreaFraction",
    "glareFraction",
    "chromaMoireScore"
  ].every(
    (key) => metrics[key] === void 0 || typeof metrics[key] === "number" && Number.isFinite(metrics[key])
  );
}
function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

// src/lib/digitizer/record-contracts.ts
function validateDurableRun(value) {
  const fail10 = (issue) => {
    throw new EvidenceContractError(issue, `Invalid stored run: ${issue}.`);
  };
  if (!value || typeof value !== "object" || Array.isArray(value)) return fail10("invalid_run_object");
  const run = value;
  if (typeof run.id !== "string" || typeof run.localPath !== "string" || !["reference", "upload"].includes(run.source) || !["completed", "needs_review", "partial", "queued", "running", "pending_digitizer", "timed_out", "failed"].includes(run.status) || !run.assets || typeof run.assets !== "object" || Array.isArray(run.assets)) return fail10("invalid_run_header");
  for (const key of ["sampleRateHz", "effectiveSampleRateHz", "paperSpeedMmPerSecond", "gainMmPerMv"]) {
    if (run[key] !== void 0 && !positivePhysicalValue(run[key])) return fail10(`invalid_${key}`);
  }
  if (run.calibrationConfidence !== void 0 && !unitFraction(run.calibrationConfidence)) return fail10("invalid_calibration_confidence");
  for (const key of ["leadCount", "fileSizeBytes"]) {
    if (run[key] !== void 0 && (!Number.isSafeInteger(run[key]) || run[key] < 0)) return fail10(`invalid_${key}`);
  }
  if (run.retention && (run.retention.version !== 1 && run.retention.version !== 2 || run.retention.policy !== `lean-final-evidence-v${run.retention.version}` || !Array.isArray(run.retention.removedAssets))) return fail10("invalid_retention_contract");
  if (run.reliability) {
    const reliability = run.reliability;
    for (const key of ["sourceWidth", "sourceHeight", "nominalSampleRateHz", "effectiveSampleRateHz"]) {
      if (!positivePhysicalValue(reliability[key])) return fail10(`invalid_reliability_${key}`);
    }
    for (const key of ["annotationMaskedPixels", "uncertainSampleCount", "missingSampleCount"]) {
      if (!Number.isSafeInteger(reliability[key]) || reliability[key] < 0) return fail10(`invalid_reliability_${key}`);
    }
    if (!unitFraction(reliability.annotationMaskedFraction) || reliability.morphologyReconstructed !== false || reliability.originalPreserved !== true) return fail10("invalid_reliability_evidence");
  }
  if (run.sourcePhotoAttempt) {
    validateSourcePhotoAttempt(run.sourcePhotoAttempt, run.sourceIdentity?.sha256);
    if (run.sourcePhotoAttempt.state !== "failed" && run.assets.diagnosticManifest?.identity?.sha256 !== run.sourcePhotoAttempt.manifestSha256) return fail10("source_photo_manifest_identity_mismatch");
    if (run.sourcePhotoAttempt.state === "diagnostic_available" && (run.publicationDecision?.reasonCode !== "diagnostic_source_photo" || run.publicationDecision.outcome !== "partial" || run.assets.canonicalCsv || run.assets.segmentsCsv || run.assets.uncertaintyCsv || run.assets.segmentMapJson || !run.assets.diagnosticBundle || !run.assets.diagnosticManifest || !run.assets.diagnostic || !run.assets.paperRender)) return fail10("invalid_source_photo_publication");
  }
  if (run.publicationDecision?.reasonCode === "diagnostic_source_photo" && run.sourcePhotoAttempt?.state !== "diagnostic_available") return fail10("invalid_source_photo_publication");
  if (run.traceRecovery) {
    validateCandidateTraceRecovery(run.traceRecovery, run.sourceIdentity?.sha256);
    if (!run.sourceIdentity || run.status !== "partial" || run.publicationDecision?.outcome !== "partial" || run.publicationDecision.reasonCode !== "diagnostic_candidate_trace" || run.publicationDecision.candidateId !== run.traceRecovery.candidateId || run.assets.diagnosticManifest?.identity?.sha256 !== run.traceRecovery.manifestSha256 || !run.assets.diagnostic || !run.assets.diagnosticBundle || run.assets.canonicalCsv || run.assets.segmentsCsv || run.assets.uncertaintyCsv || run.assets.segmentMapJson || run.assets.coordinateEvidence || run.assets.sourceTimeEvidence || run.assets.paperRender) return fail10("invalid_candidate_trace_publication");
  }
  if (run.publicationDecision?.reasonCode === "diagnostic_candidate_trace" && !run.traceRecovery) return fail10("invalid_candidate_trace_publication");
  if (run.provisionalTrace) {
    validateCandidateTraceRecovery(run.provisionalTrace, run.sourceIdentity?.sha256, "needs_review");
    if (!run.sourceIdentity || !["needs_review", "completed"].includes(run.status) || run.publicationDecision?.outcome !== "needs_review" || run.provisionalTrace.originalPublicationReason !== run.publicationDecision.reasonCode || run.assets.provisionalTraceManifest?.identity?.sha256 !== run.provisionalTrace.manifestSha256 || !run.assets.canonicalCsv || !run.assets.provisionalTraceCsv || !run.assets.provisionalTracePreview || !run.assets.provisionalTraceBundle || run.traceRecovery) return fail10("invalid_provisional_trace_publication");
  }
  if ([run.assets.provisionalTraceCsv, run.assets.provisionalTracePreview, run.assets.provisionalTraceManifest, run.assets.provisionalTraceBundle].some(Boolean) && !run.provisionalTrace) return fail10("invalid_provisional_trace_publication");
  return run;
}

// src/lib/digitizer/outcome-dimensions.ts
function describeOutcome(run) {
  const quantitative = Boolean(run.assets.canonicalCsv);
  const requiredEvidence = ["input", "canonicalCsv", "segmentsCsv", "uncertaintyCsv", "segmentMapJson", "provenanceJson"];
  const missingEvidence = quantitative ? requiredEvidence.filter((key) => !run.assets[key]) : [];
  return {
    version: 1,
    processingState: run.processing?.state ?? (["queued", "running", "timed_out", "failed"].includes(run.status) ? run.status : "completed"),
    reconstructionOutcome: quantitative ? "quantitative_output" : run.assets.diagnostic ? "diagnostic_only" : "no_output",
    quantitativeEligibility: quantitative && run.publicationDecision?.outcome === "needs_review" ? missingEvidence.length ? "incomplete_evidence" : "for_source_review" : "unavailable",
    reviewState: run.review?.decision ?? (quantitative || run.assets.diagnostic ? "pending" : "not_applicable"),
    missingEvidence,
    advisoryInputQuality: run.reliability?.inputQualityOutcome ?? "not_recorded",
    advisoryReasons: run.reliability?.inputQualityReasons ?? [],
    clinicalValidationUse: false
  };
}

// src/lib/digitizer/evidence-retention.ts
function quantitativeEvidenceAvailability(run) {
  const state = (key) => {
    if (run.assets[key]) return "recorded";
    if (run.retention?.removedAssets.includes(key)) return "unavailable_historical";
    return run.assets.canonicalCsv ? "not_recorded" : "not_applicable";
  };
  return { version: 1, segments: state("segmentsCsv"), uncertainty: state("uncertaintyCsv") };
}

// src/lib/digitizer/review-policy.ts
var REVIEW_CONFIRMATION_KEYS = [
  "sourceCompared",
  "leadIdentityVerified",
  "scaleAndGapsReviewed"
];
function hasAllReviewConfirmations(confirmations) {
  return REVIEW_CONFIRMATION_KEYS.every(
    (key) => confirmations?.[key] === true
  );
}
function canAcceptQuantitativeReview(run) {
  return Boolean(
    run.publicationDecision?.outcome === "needs_review" && run.assets.canonicalCsv && run.assets.segmentsCsv && (run.retention?.version !== 2 || run.assets.uncertaintyCsv && run.assets.segmentMapJson && run.assets.provenanceJson)
  );
}
function statusAfterReviewDecision(decision, publicationOutcome) {
  if (decision === "accepted") return "completed";
  return publicationOutcome ?? "needs_review";
}

// config/release-runtime.json
var release_runtime_default = {
  schemaVersion: 1,
  target: {
    platform: "darwin",
    architecture: "arm64",
    python: "3.12.9",
    node: "22.22.2",
    pnpm: "10.34.5"
  },
  python: {
    bootstrapRequirements: "requirements-runtime-bootstrap.txt",
    requirements: "requirements-runtime-macos-arm64.txt",
    distributionCount: 66,
    requireHashes: true,
    binaryOnly: true,
    buildIsolation: false,
    sourceDistributions: [
      "antlr4-python3-runtime==4.9.3"
    ]
  },
  storage: {
    directory: "storage/runs",
    minimumFreeBytes: 2e10,
    minimumRunReservationBytes: 1073741824
  },
  ocr: {
    engine: "rapidocr",
    telemetryDisabled: true,
    models: [
      {
        path: "rapidocr/models/PP-OCRv6_det_small.onnx",
        bytes: 9929594,
        sha256: "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"
      },
      {
        path: "rapidocr/models/PP-OCRv6_rec_small.onnx",
        bytes: 21234383,
        sha256: "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"
      },
      {
        path: "rapidocr/models/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        bytes: 585532,
        sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"
      }
    ]
  }
};

// src/lib/run-storage-policy.ts
var import_node_fs7 = require("node:fs");
var CONTRACT_MINIMUM_FREE_BYTES = release_runtime_default.storage.minimumFreeBytes;
var CONTRACT_MINIMUM_RUN_RESERVATION_BYTES = release_runtime_default.storage.minimumRunReservationBytes;
var RunStorageAdmissionError = class extends Error {
  constructor({
    code,
    message
  }) {
    super(message);
    this.name = "RunStorageAdmissionError";
    this.code = code;
    this.status = code === "insufficient_storage" ? 507 : 503;
  }
};
function configuredStorageMinimumFreeBytes(value = process.env.ECG_DIGITIZER_MINIMUM_FREE_BYTES) {
  if (value === void 0 || value.trim() === "") {
    return CONTRACT_MINIMUM_FREE_BYTES;
  }
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < CONTRACT_MINIMUM_FREE_BYTES) {
    throw new Error(
      `ECG_DIGITIZER_MINIMUM_FREE_BYTES must be an integer of at least ${CONTRACT_MINIMUM_FREE_BYTES}; the release safety floor cannot be lowered.`
    );
  }
  return parsed;
}
function requiredRunStorageReservationBytes(inputBytes) {
  if (!Number.isSafeInteger(inputBytes) || inputBytes < 0) {
    throw new Error("Run input size must be a non-negative safe integer.");
  }
  const scaledInputBytes = inputBytes * 16;
  if (!Number.isSafeInteger(scaledInputBytes)) {
    throw new Error("Run storage reservation exceeds the safe integer range.");
  }
  return Math.max(CONTRACT_MINIMUM_RUN_RESERVATION_BYTES, scaledInputBytes);
}
function assertRunStorageAdmission({
  availableBytes,
  activeReservedBytes,
  inputBytes,
  minimumFreeBytes = configuredStorageMinimumFreeBytes()
}) {
  if (availableBytes < BigInt(0) || activeReservedBytes < BigInt(0)) {
    throw new Error("Storage byte counts cannot be negative.");
  }
  const reservedBytes = requiredRunStorageReservationBytes(inputBytes);
  const { requiredAvailableBytes } = assertRunStorageWrite({
    availableBytes,
    writeBytes: inputBytes,
    minimumFreeBytes
  });
  return {
    minimumFreeBytes,
    reservedBytes,
    requiredAvailableBytes
  };
}
function assertRunStorageWrite({
  availableBytes,
  writeBytes,
  minimumFreeBytes = configuredStorageMinimumFreeBytes()
}) {
  if (availableBytes < BigInt(0)) {
    throw new Error("Storage byte counts cannot be negative.");
  }
  if (typeof writeBytes === "number" && !Number.isSafeInteger(writeBytes) || writeBytes < 0) {
    throw new Error("Imminent write size must be a non-negative safe byte count.");
  }
  if (!Number.isSafeInteger(minimumFreeBytes) || minimumFreeBytes < CONTRACT_MINIMUM_FREE_BYTES) {
    throw new Error(`Storage writes must preserve at least ${CONTRACT_MINIMUM_FREE_BYTES} free bytes.`);
  }
  const requiredAvailableBytes = BigInt(minimumFreeBytes) + BigInt(writeBytes);
  if (availableBytes < requiredAvailableBytes) {
    throw new RunStorageAdmissionError({
      code: "insufficient_storage",
      message: `Writing ${writeBytes} bytes needs ${requiredAvailableBytes} available bytes to preserve the ${minimumFreeBytes}-byte free-space floor; ${availableBytes} are available. The write was stopped. Preserve the checkpoint and free space before resuming.`
    });
  }
  return { minimumFreeBytes, requiredAvailableBytes };
}
async function assertRunStorageWriteAt(directory, writeBytes, minimumFreeBytes = configuredStorageMinimumFreeBytes()) {
  if (!Number.isSafeInteger(writeBytes) || writeBytes < 0) {
    throw new Error("Imminent write size must be a non-negative safe byte count.");
  }
  const stat = await import_node_fs7.promises.statfs(directory, { bigint: true });
  const blockBytes = stat.bsize;
  if (blockBytes <= BigInt(0)) throw new Error("Invalid filesystem allocation block size.");
  const allocatedBytes = (BigInt(writeBytes) + blockBytes - BigInt(1)) / blockBytes * blockBytes;
  const availableBytes = stat.bavail * blockBytes;
  return { ...assertRunStorageWrite({
    availableBytes,
    writeBytes: allocatedBytes,
    minimumFreeBytes
  }), availableBytes };
}
var runStoragePolicy = {
  minimumFreeBytes: CONTRACT_MINIMUM_FREE_BYTES,
  minimumRunReservationBytes: CONTRACT_MINIMUM_RUN_RESERVATION_BYTES,
  // Interrupted intakes recorded under the prior policy remain recoverable.
  minimumRecordedFreeBytes: 5 * 1024 ** 3
};

// src/lib/local-reference.ts
var LOCAL_REFERENCE_DIGITIZATIONS = [];

// src/lib/runs.ts
var ASSET_KEYS = [
  "input",
  "preparedInput",
  "geometryCorrectedInput",
  "artifactPreprocessedInput",
  "annotationMask",
  "diagnostic",
  "paperRender",
  "probability",
  "canonicalCsv",
  "segmentsCsv",
  "uncertaintyCsv",
  "wfdbHeader",
  "wfdbSignal",
  "downstreamJson",
  "segmentMapJson",
  "coordinateEvidence",
  "sourceTimeEvidence",
  "metadataCsv",
  "provenanceJson",
  "reviewJson",
  "diagnosticBundle",
  "diagnosticManifest",
  "provisionalTraceCsv",
  "provisionalTracePreview",
  "provisionalTraceManifest",
  "provisionalTraceBundle"
];
var RunSourceIntegrityError = class extends Error {
  constructor(message) {
    super(message);
    this.code = "source_integrity_mismatch";
    this.status = 409;
    this.name = "RunSourceIntegrityError";
  }
};
var RunArtifactIntegrityError = class extends Error {
  constructor(message) {
    super(message);
    this.code = "artifact_integrity_mismatch";
    this.status = 409;
    this.name = "RunArtifactIntegrityError";
  }
};
var STORAGE_DIR = import_node_path7.default.join(
  /* turbopackIgnore: true */
  WORKSPACE_ROOT,
  "storage",
  "runs"
);
var METADATA_FILE = "metadata.json";
var JOB_CLAIM_FILE = ".digitizer-job-claim.json";
var STORAGE_ADMISSION_CLAIM_FILE = ".storage-admission-claim.json";
var RUN_INTAKE_PREFIX = ".run-intake-";
var RUN_INTAKE_JOURNAL_FILE = ".run-intake.json";
var RUN_INTAKE_RECOVERY_FILE = ".run-intake-recovery.json";
var STORAGE_ADMISSION_STALE_MS = 10 * 60 * 1e3;
var STORAGE_ADMISSION_WAIT_MS = 5e3;
var STORAGE_ADMISSION_RETRY_MS = 25;
var MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
var MAX_DERIVED_ASSET_BYTES = 256 * 1024 * 1024;
var PINNED_FILE_READER = String.raw`
const fs = require("node:fs")
const path = require("node:path")

async function main() {
  const [fileName, expectedDirectory] = process.argv.slice(1)
  if (
    !fileName ||
    path.basename(fileName) !== fileName ||
    fileName === "." ||
    fileName === ".." ||
    !path.isAbsolute(expectedDirectory)
  ) {
    throw new Error("invalid pinned file request")
  }

  const pinnedDirectory = await fs.promises.realpath(".")
  if (pinnedDirectory !== expectedDirectory) {
    throw new Error("file directory is redirected")
  }

  const handle = await fs.promises.open(
    fileName,
    fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW
  )
  try {
    const stat = await handle.stat()
    if (!stat.isFile()) throw new Error("target is not a regular file")
    const bytes = await handle.readFile()
    if (bytes.byteLength !== stat.size) {
      throw new Error("target changed while being read")
    }
    await new Promise((resolve, reject) => {
      process.stdout.write(bytes, (error) =>
        error ? reject(error) : resolve()
      )
    })
  } finally {
    await handle.close()
  }
}

main().catch((error) => {
  process.stderr.write(error instanceof Error ? error.message : "pinned file read failed")
  process.exitCode = 74
})
`;
var runMutationGates = /* @__PURE__ */ new Map();
var storageAdmissionGate = Promise.resolve();
var KNOWN_DIGITIZATIONS = LOCAL_REFERENCE_DIGITIZATIONS;
async function createStoredRunFromBytes({
  id,
  fileName,
  bytes,
  captureQuality
}) {
  return createStoredRunFromBytesInternal({
    id,
    fileName,
    bytes,
    captureQuality
  });
}
async function createStoredRunFromBytesInternal({
  id,
  fileName,
  bytes,
  captureQuality
}, fault) {
  if (bytes.byteLength > MAX_UPLOAD_BYTES) {
    throw new Error("The ECG image is larger than the 50 MB local upload limit.");
  }
  return withStorageAdmission(async (ownerId) => {
    await import_node_fs8.promises.mkdir(STORAGE_DIR, { recursive: true, mode: 448 });
    await import_node_fs8.promises.chmod(STORAGE_DIR, 448);
    await reconcileStoredRunIntakesUnlocked();
    const storedRuns = await listStoredRuns();
    const activeReservedBytes = storedRuns.reduce(
      (total, run) => total + activeRunReservationBytes(run),
      BigInt(0)
    );
    const stat = await import_node_fs8.promises.statfs(STORAGE_DIR, { bigint: true });
    const admission = assertRunStorageAdmission({
      availableBytes: stat.bavail * stat.bsize,
      activeReservedBytes,
      inputBytes: bytes.byteLength
    });
    const runDir = runDirectory(id);
    const stagingDir = import_node_path7.default.join(
      STORAGE_DIR,
      `${RUN_INTAKE_PREFIX}${id}-${cryptoRandom()}`
    );
    try {
      await import_node_fs8.promises.access(runDir);
      throw new Error(`Run ${id} already exists; choose a new run id.`);
    } catch (error) {
      if (!isNodeError(error) || error.code !== "ENOENT") throw error;
    }
    const createdAt = (/* @__PURE__ */ new Date()).toISOString();
    const safeFileName = sanitizeFileName(fileName);
    const storage = {
      version: 1,
      admittedAt: createdAt,
      minimumFreeBytes: admission.minimumFreeBytes,
      reservedBytes: admission.reservedBytes
    };
    const sourceSha256 = (0, import_node_crypto9.createHash)("sha256").update(bytes).digest("hex");
    const sourceIdentity = {
      version: 1,
      algorithm: "sha256",
      sha256: sourceSha256,
      sizeBytes: bytes.byteLength,
      recordedAt: createdAt
    };
    if (captureQuality && (captureQuality.outcome !== "ready" || captureQuality.sourceSha256 !== sourceSha256)) {
      throw new Error(
        "The acquisition assessment is not a ready assessment for these exact source bytes."
      );
    }
    const journal = {
      version: 1,
      runId: id,
      fileName,
      safeFileName,
      fileSizeBytes: bytes.byteLength,
      sourceSha256,
      createdAt,
      storage,
      ...captureQuality ? { captureQuality } : {},
      owner: {
        ownerId,
        pid: process.pid,
        hostname: import_node_os.default.hostname()
      }
    };
    let stagingCreated = false;
    let committed = false;
    try {
      await import_node_fs8.promises.mkdir(stagingDir, { mode: 448 });
      stagingCreated = true;
      await syncDirectory(STORAGE_DIR);
      await atomicWritePrivateFile(
        import_node_path7.default.join(stagingDir, RUN_INTAKE_JOURNAL_FILE),
        `${JSON.stringify(journal, null, 2)}
`
      );
      await fault?.("journal");
      const stagedInputDir = import_node_path7.default.join(stagingDir, "input");
      const stagedInputPath = import_node_path7.default.join(stagedInputDir, safeFileName);
      await import_node_fs8.promises.mkdir(stagedInputDir, { mode: 448 });
      await atomicWritePrivateFile(stagedInputPath, bytes, true);
      await syncDirectory(stagingDir);
      await fault?.("source");
      const inputPath = relativePath(
        joinRuntimePath(runDir, "input", safeFileName)
      );
      const initialRun = createInitialStoredRun({
        id,
        fileName,
        fileSizeBytes: bytes.byteLength,
        inputPath,
        createdAt,
        sourceIdentity,
        storage,
        captureQuality,
        inputAsset: {
          label: "Uploaded ECG",
          path: normalizeRelativePath(inputPath),
          mimeType: contentTypeForPath(inputPath),
          sizeBytes: bytes.byteLength
        }
      });
      await writeRunToDirectory(initialRun, stagingDir);
      await syncDirectory(stagingDir);
      await fault?.("metadata");
      await import_node_fs8.promises.rename(stagingDir, runDir);
      committed = true;
      await syncDirectory(STORAGE_DIR);
      await fault?.("commit");
      const run = await createRunFromStoredInput({
        id,
        fileName,
        fileSizeBytes: bytes.byteLength,
        inputPath,
        sourceSha256,
        storage,
        captureQuality
      });
      await import_node_fs8.promises.rm(import_node_path7.default.join(runDir, RUN_INTAKE_JOURNAL_FILE), {
        force: true
      });
      await syncDirectory(runDir);
      return run;
    } catch (error) {
      const capacityPaused = error instanceof RunStorageAdmissionError && error.code === "insufficient_storage";
      if (stagingCreated && !committed && !capacityPaused) {
        await import_node_fs8.promises.rm(stagingDir, { recursive: true, force: true });
        await syncDirectory(STORAGE_DIR).catch(() => void 0);
      }
      throw error;
    }
  });
}
function sanitizeFileName(fileName) {
  const cleaned = fileName.replace(/[/\\?%*:|"<>]/g, "_").replace(/\s+/g, " ").trim().slice(0, 160);
  return cleaned || "ecg-upload.png";
}
function contentTypeForPath(filePath) {
  const ext = import_node_path7.default.extname(filePath).toLowerCase();
  if (ext === ".pdf") return "application/pdf";
  if (ext === ".png") return "image/png";
  if (ext === ".jpg" || ext === ".jpeg") return "image/jpeg";
  if (ext === ".webp") return "image/webp";
  if (ext === ".tif" || ext === ".tiff") return "image/tiff";
  if (ext === ".csv") return "text/csv; charset=utf-8";
  if (ext === ".json") return "application/json; charset=utf-8";
  if (ext === ".hea") return "text/plain; charset=utf-8";
  return "application/octet-stream";
}
async function reconcileStoredRunIntakes() {
  return withStorageAdmission(() => reconcileStoredRunIntakesUnlocked());
}
async function getRun(id) {
  if (id === referenceRunId()) {
    return getReferenceRun();
  }
  const stored = await readStoredRun(id);
  if (stored && !await committedIntakeJournalExists(id)) return stored;
  await reconcileStoredRunIntakes();
  return readStoredRun(id);
}
async function committedIntakeJournalExists(id) {
  try {
    await import_node_fs8.promises.access(import_node_path7.default.join(runDirectory(id), RUN_INTAKE_JOURNAL_FILE));
    return true;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return false;
    throw error;
  }
}
async function createRunFromStoredInput({
  id,
  fileName,
  fileSizeBytes,
  inputPath,
  sourceSha256,
  storage,
  captureQuality
}) {
  const now = (/* @__PURE__ */ new Date()).toISOString();
  const verifiedSource = await readVerifiedInputFile({
    id,
    inputPath,
    expectedSizeBytes: fileSizeBytes,
    expectedSha256: sourceSha256
  });
  const inputAsset = {
    label: "Uploaded ECG",
    path: normalizeRelativePath(inputPath),
    mimeType: contentTypeForPath(inputPath),
    sizeBytes: verifiedSource.bytes.byteLength
  };
  const matchedDigitization = await findKnownDigitization(
    verifiedSource.sha256
  );
  const run = createInitialStoredRun({
    id,
    fileName,
    fileSizeBytes,
    inputPath,
    createdAt: now,
    sourceIdentity: {
      version: 1,
      algorithm: "sha256",
      sha256: verifiedSource.sha256,
      sizeBytes: verifiedSource.bytes.byteLength,
      recordedAt: now
    },
    storage,
    captureQuality,
    inputAsset
  });
  if (matchedDigitization) {
    const copiedAssets = await copyKnownAssets(
      id,
      matchedDigitization,
      verifiedSource.sha256
    );
    run.status = matchedDigitization.status;
    run.message = matchedDigitization.message;
    run.layout = matchedDigitization.layout;
    run.layoutCost = matchedDigitization.layoutCost;
    run.sampleRateHz = matchedDigitization.sampleRateHz;
    run.leadCount = matchedDigitization.leadCount;
    run.assets = {
      ...run.assets,
      ...copiedAssets
    };
  }
  await writeRun(run);
  return run;
}
function createInitialStoredRun({
  id,
  fileName,
  fileSizeBytes,
  inputPath,
  createdAt,
  sourceIdentity,
  storage,
  captureQuality,
  inputAsset
}) {
  return {
    id,
    createdAt,
    updatedAt: createdAt,
    status: "pending_digitizer",
    source: "upload",
    fileName,
    fileSizeBytes,
    sourceIdentity,
    localPath: relativePath(runDirectory(id)),
    message: "Input saved locally. Configure or run Open-ECG-Digitizer to attach exports for this ECG.",
    ...storage ? { storage } : {},
    ...captureQuality ? { captureQuality } : {},
    assets: {
      input: {
        ...inputAsset,
        path: normalizeRelativePath(inputPath)
      }
    }
  };
}
async function readVerifiedRunSource(run) {
  if (run.source !== "upload") {
    throw new RunSourceIntegrityError(
      "Only locally admitted uploads have a verifiable source identity."
    );
  }
  const inputAsset = run.assets.input;
  if (!inputAsset) {
    throw new RunSourceIntegrityError(
      "The untouched source image is missing from this job."
    );
  }
  const identity2 = run.sourceIdentity;
  if (identity2) {
    if (identity2.version !== 1 || identity2.algorithm !== "sha256" || !isSha256(identity2.sha256) || !Number.isSafeInteger(identity2.sizeBytes) || identity2.sizeBytes < 0 || identity2.sizeBytes > MAX_UPLOAD_BYTES || !Number.isFinite(Date.parse(identity2.recordedAt))) {
      throw new RunSourceIntegrityError(
        "The recorded source identity is invalid."
      );
    }
    if (run.fileSizeBytes !== void 0 && run.fileSizeBytes !== identity2.sizeBytes) {
      throw new RunSourceIntegrityError(
        "The recorded source size metadata is inconsistent."
      );
    }
  }
  const legacyReliabilitySha256 = run.reliability?.sourceSha256;
  if (!identity2) {
    if (legacyReliabilitySha256 === void 0) {
      throw new RunSourceIntegrityError(
        "This legacy job has no trustworthy admitted-source hash. Upload the original ECG as a new job before viewing, reviewing, rerunning, or digitizing it."
      );
    }
    if (!isSha256(legacyReliabilitySha256)) {
      throw new RunSourceIntegrityError(
        "The legacy source identity is invalid."
      );
    }
  }
  return readVerifiedInputFile({
    id: run.id,
    inputPath: inputAsset.path,
    expectedSizeBytes: identity2?.sizeBytes ?? run.fileSizeBytes,
    expectedSha256: identity2?.sha256 ?? legacyReliabilitySha256
  });
}
var DERIVED_ASSET_DIRECTORY = {
  preparedInput: "preprocessing",
  geometryCorrectedInput: "preprocessing",
  artifactPreprocessedInput: "preprocessing",
  annotationMask: "preprocessing",
  diagnostic: "exports",
  paperRender: "exports",
  probability: "exports",
  canonicalCsv: "exports",
  segmentsCsv: "exports",
  uncertaintyCsv: "exports",
  wfdbHeader: "exports",
  wfdbSignal: "exports",
  downstreamJson: "exports",
  segmentMapJson: "exports",
  coordinateEvidence: "exports",
  sourceTimeEvidence: "exports",
  metadataCsv: "exports",
  provenanceJson: "preprocessing",
  reviewJson: "review",
  diagnosticBundle: "exports",
  diagnosticManifest: "exports",
  provisionalTraceCsv: "exports",
  provisionalTracePreview: "exports",
  provisionalTraceManifest: "exports",
  provisionalTraceBundle: "exports"
};
async function readVerifiedRunAsset(run, key) {
  if (run.source !== "upload") {
    throw new RunArtifactIntegrityError(
      "Only locally admitted uploads have persistent derived-output identities."
    );
  }
  const asset = run.assets[key];
  if (!asset) return null;
  const identity2 = asset.identity;
  if (!identity2) {
    throw new RunArtifactIntegrityError(
      "This derived output predates persistent artifact identity. Re-digitize the trusted source before viewing, downloading, rendering, or reviewing it."
    );
  }
  if (identity2.version !== 1 || identity2.algorithm !== "sha256" || !isSha256(identity2.sha256) || !isSha256(identity2.sourceSha256) || !Number.isSafeInteger(identity2.sizeBytes) || identity2.sizeBytes < 0 || identity2.sizeBytes > MAX_DERIVED_ASSET_BYTES || !Number.isFinite(Date.parse(identity2.recordedAt))) {
    throw new RunArtifactIntegrityError(
      "The recorded derived-output identity is invalid."
    );
  }
  if (asset.sizeBytes !== void 0 && asset.sizeBytes !== identity2.sizeBytes) {
    throw new RunArtifactIntegrityError(
      "The recorded derived-output size metadata is inconsistent."
    );
  }
  const verifiedSource = await readVerifiedRunSource(run);
  if (identity2.sourceSha256 !== verifiedSource.sha256) {
    throw new RunArtifactIntegrityError(
      "The derived output is not bound to this job's verified source image."
    );
  }
  const expectedRunDirectory = runDirectory(run.id);
  const expectedAssetRoot = joinRuntimePath(
    expectedRunDirectory,
    DERIVED_ASSET_DIRECTORY[key]
  );
  const absolutePath = resolveWorkspacePath(asset.path);
  const relativeToAssetRoot = import_node_path7.default.relative(expectedAssetRoot, absolutePath);
  if (!relativeToAssetRoot || relativeToAssetRoot.startsWith(`..${import_node_path7.default.sep}`) || relativeToAssetRoot === ".." || import_node_path7.default.isAbsolute(relativeToAssetRoot)) {
    throw new RunArtifactIntegrityError(
      "The derived output is not bound to this job's private artifact directory."
    );
  }
  try {
    const parentDirectory = import_node_path7.default.dirname(absolutePath);
    const rootRealPath = await import_node_fs8.promises.realpath(WORKSPACE_ROOT);
    const expectedRealParentDirectory = import_node_path7.default.join(
      rootRealPath,
      import_node_path7.default.relative(WORKSPACE_ROOT, parentDirectory)
    );
    const bytes = await readFileFromPinnedDirectory({
      directory: parentDirectory,
      fileName: import_node_path7.default.basename(absolutePath),
      expectedRealDirectory: expectedRealParentDirectory,
      maximumBytes: identity2.sizeBytes
    });
    if (bytes.byteLength !== identity2.sizeBytes) {
      throw new RunArtifactIntegrityError(
        "The derived output size no longer matches its recorded identity."
      );
    }
    const digest2 = (0, import_node_crypto9.createHash)("sha256").update(bytes).digest("hex");
    if (digest2 !== identity2.sha256) {
      throw new RunArtifactIntegrityError(
        "The derived output hash no longer matches its recorded identity."
      );
    }
    return { run, asset, identity: identity2, absolutePath, bytes };
  } catch (error) {
    if (error instanceof RunArtifactIntegrityError) throw error;
    throw new RunArtifactIntegrityError(
      "The derived output could not be safely opened and verified."
    );
  }
}
async function readVerifiedInputFile({
  id,
  inputPath,
  expectedSizeBytes,
  expectedSha256
}) {
  if (expectedSizeBytes !== void 0 && (!Number.isSafeInteger(expectedSizeBytes) || expectedSizeBytes < 0 || expectedSizeBytes > MAX_UPLOAD_BYTES)) {
    throw new RunSourceIntegrityError("The recorded source size is invalid.");
  }
  if (expectedSha256 !== void 0 && !isSha256(expectedSha256)) {
    throw new RunSourceIntegrityError("The recorded source hash is invalid.");
  }
  const expectedRunDirectory = runDirectory(id);
  const expectedInputDirectory = import_node_path7.default.join(expectedRunDirectory, "input");
  const absolutePath = resolveWorkspacePath(inputPath);
  if (import_node_path7.default.dirname(absolutePath) !== expectedInputDirectory) {
    throw new RunSourceIntegrityError(
      "The source asset is not bound to this job's private input directory."
    );
  }
  try {
    const rootRealPath = await import_node_fs8.promises.realpath(WORKSPACE_ROOT);
    const expectedRealInputDirectory = import_node_path7.default.join(
      rootRealPath,
      import_node_path7.default.relative(WORKSPACE_ROOT, expectedInputDirectory)
    );
    const bytes = await readFileFromPinnedDirectory({
      directory: expectedInputDirectory,
      fileName: import_node_path7.default.basename(absolutePath),
      expectedRealDirectory: expectedRealInputDirectory,
      maximumBytes: MAX_UPLOAD_BYTES
    });
    if (expectedSizeBytes !== void 0 && bytes.byteLength !== expectedSizeBytes) {
      throw new RunSourceIntegrityError(
        "The source image size no longer matches its admitted identity."
      );
    }
    const sourceSha256 = (0, import_node_crypto9.createHash)("sha256").update(bytes).digest("hex");
    if (expectedSha256 !== void 0 && sourceSha256 !== expectedSha256) {
      throw new RunSourceIntegrityError(
        "The source image hash no longer matches its admitted identity."
      );
    }
    return { absolutePath, bytes, sha256: sourceSha256 };
  } catch (error) {
    if (error instanceof RunSourceIntegrityError) throw error;
    throw new RunSourceIntegrityError(
      "The untouched source image could not be safely opened and verified."
    );
  }
}
function readFileFromPinnedDirectory({
  directory,
  fileName,
  expectedRealDirectory,
  maximumBytes
}) {
  return new Promise((resolve, reject) => {
    (0, import_node_child_process5.execFile)(
      process.execPath,
      ["-e", PINNED_FILE_READER, fileName, expectedRealDirectory],
      {
        cwd: (
          /* turbopackIgnore: true */
          directory
        ),
        encoding: "buffer",
        env: { NODE_ENV: process.env.NODE_ENV ?? "production" },
        maxBuffer: maximumBytes + 64 * 1024,
        timeout: 15e3,
        windowsHide: true
      },
      (error, stdout) => {
        if (error || !Buffer.isBuffer(stdout)) {
          reject(error ?? new Error("Pinned source reader returned text."));
          return;
        }
        resolve(stdout);
      }
    );
  });
}
async function saveRun(run) {
  await withRunMutation(run.id, () => writeRun(run));
}
async function appendRunReview({
  id,
  decision,
  reviewer,
  notes,
  confirmations
}) {
  return withRunMutation(
    id,
    () => appendRunReviewUnlocked({
      id,
      decision,
      reviewer,
      notes,
      confirmations
    })
  );
}
async function appendRunReviewUnlocked({
  id,
  decision,
  reviewer,
  notes,
  confirmations
}) {
  const run = await readStoredRun(id);
  if (!run) throw new Error("Run not found.");
  if (run.source !== "upload") {
    throw new Error("Reference runs cannot be reviewed from the local workspace.");
  }
  const verifiedSource = await readVerifiedRunSource(run);
  const verifiedDerivedAssets = /* @__PURE__ */ new Map();
  for (const key of ASSET_KEYS) {
    if (key === "input" || key === "reviewJson" || !run.assets[key]) continue;
    const verified = await readVerifiedRunAsset(run, key);
    if (verified) verifiedDerivedAssets.set(key, verified);
  }
  const cleanReviewer = reviewer.trim().slice(0, 120);
  const cleanNotes = notes.trim().slice(0, 4e3);
  if (!cleanReviewer) throw new Error("Reviewer name or identifier is required.");
  if (!cleanNotes) throw new Error("Review notes are required.");
  if (decision === "accepted" && !canAcceptQuantitativeReview(run)) {
    throw new Error(
      "Only a quantitative needs-review result with canonical and compact CSV assets can be accepted."
    );
  }
  if (decision === "accepted" && run.reliability?.sourceSha256 !== verifiedSource.sha256) {
    throw new Error(
      "The quantitative result is not cryptographically bound to the verified source image and cannot be accepted."
    );
  }
  if (decision === "accepted" && !hasAllReviewConfirmations(confirmations)) {
    throw new Error(
      "All source, lead-identity, and scale/gap review confirmations are required for acceptance."
    );
  }
  const acceptedConfirmations = decision === "accepted" && hasAllReviewConfirmations(confirmations) ? confirmations : void 0;
  const canonicalSha256 = verifiedDerivedAssets.get("canonicalCsv")?.identity.sha256;
  const createdAt = (/* @__PURE__ */ new Date()).toISOString();
  const event = {
    id: `review_${(0, import_node_crypto9.createHash)("sha256").update(`${id}:${createdAt}:${cleanReviewer}:${decision}`).digest("hex").slice(0, 10)}`,
    createdAt,
    decision,
    reviewer: cleanReviewer,
    notes: cleanNotes,
    selectedCandidateId: run.selectedCandidateId,
    sourceSha256: verifiedSource.sha256,
    canonicalSha256,
    evidenceSha256: Object.fromEntries(
      [...verifiedDerivedAssets].map(([key, asset]) => [key, asset.identity.sha256])
    ),
    ...acceptedConfirmations ? { confirmations: acceptedConfirmations } : {}
  };
  const reviewDir = import_node_path7.default.join(runDirectory(id), "review");
  const reviewPath = import_node_path7.default.join(reviewDir, "review_audit.json");
  let events = [];
  try {
    const verifiedReview = await readVerifiedRunAsset(run, "reviewJson");
    if (!verifiedReview) {
      await import_node_fs8.promises.access(reviewPath);
      throw new RunArtifactIntegrityError(
        "An existing review audit trail has no persistent artifact identity. Preserve it for forensics and re-digitize the trusted source before recording another review."
      );
    }
    const existing = JSON.parse(verifiedReview.bytes.toString("utf8"));
    if (Array.isArray(existing.events)) events = existing.events;
  } catch (error) {
    if (!isNodeError(error) || error.code !== "ENOENT") throw error;
  }
  events.push(event);
  await import_node_fs8.promises.mkdir(reviewDir, { recursive: true, mode: 448 });
  await import_node_fs8.promises.chmod(reviewDir, 448);
  await atomicWritePrivateFile(
    reviewPath,
    `${JSON.stringify({ version: 1, runId: id, events }, null, 2)}
`
  );
  run.review = {
    decision,
    reviewer: cleanReviewer,
    notes: cleanNotes,
    updatedAt: createdAt,
    eventCount: events.length,
    ...acceptedConfirmations ? { confirmations: acceptedConfirmations } : {}
  };
  run.assets.reviewJson = await assetFromRelativePath(
    "Review audit trail",
    relativePath(reviewPath),
    void 0,
    verifiedSource.sha256
  );
  run.status = statusAfterReviewDecision(
    decision,
    run.publicationDecision?.outcome
  );
  run.message = decision === "accepted" ? `Accepted after visual review by ${cleanReviewer}.` : `Rejected during visual review by ${cleanReviewer}; correction or re-digitization is required.`;
  run.updatedAt = createdAt;
  await writeRun(run);
  return run;
}
async function withStorageAdmission(operation) {
  const previous = storageAdmissionGate;
  let releaseGate = () => void 0;
  const gate = new Promise((resolve) => {
    releaseGate = resolve;
  });
  const chain = previous.catch(() => void 0).then(() => gate);
  storageAdmissionGate = chain;
  await previous.catch(() => void 0);
  const ownerId = `storage-${process.pid}-${cryptoRandom()}`;
  let claimed = false;
  try {
    claimed = await waitForStorageAdmissionClaim(ownerId);
    if (!claimed) {
      throw new RunStorageAdmissionError({
        code: "storage_admission_busy",
        message: "Another process is admitting an ECG run. Retry after that storage transaction completes; no run was admitted."
      });
    }
    return await operation(ownerId);
  } finally {
    try {
      if (claimed) await releaseStorageAdmissionClaim(ownerId);
    } finally {
      releaseGate();
      if (storageAdmissionGate === chain) {
        storageAdmissionGate = Promise.resolve();
      }
    }
  }
}
async function waitForStorageAdmissionClaim(ownerId) {
  const deadline = Date.now() + STORAGE_ADMISSION_WAIT_MS;
  do {
    if (await tryClaimStorageAdmission(ownerId)) return true;
    if (Date.now() >= deadline) return false;
    await new Promise(
      (resolve) => setTimeout(resolve, STORAGE_ADMISSION_RETRY_MS)
    );
  } while (true);
}
async function tryClaimStorageAdmission(ownerId, now = Date.now(), storageDir = STORAGE_DIR) {
  await import_node_fs8.promises.mkdir(storageDir, { recursive: true, mode: 448 });
  const claimPath = import_node_path7.default.join(storageDir, STORAGE_ADMISSION_CLAIM_FILE);
  const claim = {
    version: 1,
    ownerId,
    pid: process.pid,
    hostname: import_node_os.default.hostname(),
    claimedAt: new Date(now).toISOString()
  };
  const createClaim = async () => {
    try {
      const contents = `${JSON.stringify(claim, null, 2)}
`;
      await assertRunStorageWriteAt(storageDir, Buffer.byteLength(contents));
      await import_node_fs8.promises.writeFile(claimPath, contents, {
        encoding: "utf8",
        flag: "wx",
        mode: 384
      });
      return true;
    } catch (error) {
      if (isNodeError(error) && error.code === "EEXIST") return false;
      throw error;
    }
  };
  if (await createClaim()) return true;
  let existingSource = null;
  let existing = null;
  let modifiedAt = now;
  try {
    const [source, stat] = await Promise.all([
      import_node_fs8.promises.readFile(claimPath, "utf8"),
      import_node_fs8.promises.stat(claimPath)
    ]);
    existingSource = source;
    existing = parseStorageAdmissionClaim(source);
    modifiedAt = stat.mtimeMs;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return createClaim();
    throw error;
  }
  const sameHost = existing?.hostname === import_node_os.default.hostname();
  const ownerAlive = sameHost && typeof existing?.pid === "number" ? processIsAlive(existing.pid) : true;
  if (ownerAlive && now - modifiedAt < STORAGE_ADMISSION_STALE_MS) {
    return false;
  }
  try {
    const source = await import_node_fs8.promises.readFile(claimPath, "utf8");
    if (source !== existingSource) return false;
    await import_node_fs8.promises.unlink(claimPath);
  } catch (error) {
    if (!isNodeError(error) || error.code !== "ENOENT") throw error;
  }
  return createClaim();
}
async function releaseStorageAdmissionClaim(ownerId, storageDir = STORAGE_DIR) {
  const claimPath = import_node_path7.default.join(storageDir, STORAGE_ADMISSION_CLAIM_FILE);
  try {
    const source = await import_node_fs8.promises.readFile(claimPath, "utf8");
    const claim = parseStorageAdmissionClaim(source);
    if (!claim || claim.ownerId !== ownerId) {
      throw new Error("The storage admission claim changed ownership.");
    }
    await import_node_fs8.promises.unlink(claimPath);
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return;
    throw error;
  }
}
function activeRunReservationBytes(run) {
  const mayProduceMoreArtifacts = run.status === "queued" || run.status === "running" || run.status === "pending_digitizer" && run.storage !== void 0 && run.processing?.state !== "blocked";
  if (!mayProduceMoreArtifacts) return BigInt(0);
  const minimum = requiredRunStorageReservationBytes(run.fileSizeBytes ?? 0);
  const recorded = run.storage?.reservedBytes;
  return BigInt(
    Number.isSafeInteger(recorded) && recorded > 0 ? Math.max(minimum, recorded) : minimum
  );
}
async function reconcileStoredRunIntakesUnlocked(storageDir = STORAGE_DIR, now = Date.now()) {
  await import_node_fs8.promises.mkdir(storageDir, { recursive: true, mode: 448 });
  const entries = await import_node_fs8.promises.readdir(storageDir, { withFileTypes: true });
  const report = { recovered: 0, failed: 0, deferred: 0 };
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const staged = parseRunIntakeDirectoryName(entry.name);
    const result = staged ? await recoverStagedRunIntake({
      storageDir,
      stagingDirectory: joinRuntimePath(storageDir, entry.name),
      staged,
      now
    }) : isSafeRunId(entry.name) ? await recoverCommittedRunIntake({
      directory: joinRuntimePath(storageDir, entry.name),
      runId: entry.name,
      now
    }) : null;
    if (!result) continue;
    report[result] += 1;
  }
  return report;
}
async function recoverStagedRunIntake({
  storageDir,
  stagingDirectory,
  staged,
  now
}) {
  const stat = await import_node_fs8.promises.stat(stagingDirectory);
  const recordedJournal = await readRunIntakeJournal(stagingDirectory);
  if (intakeRecoveryDeferred(recordedJournal, stat.mtimeMs, now)) {
    return "deferred";
  }
  const journal = recordedJournal?.runId === staged.runId ? recordedJournal : null;
  let finalRunId = staged.runId;
  const collision = await pathExists(joinRuntimePath(storageDir, finalRunId));
  if (collision) {
    finalRunId = await availableIntakeRecoveryRunId(
      storageDir,
      finalRunId,
      staged.token
    );
  }
  const recoveredAt = new Date(now).toISOString();
  let sourceValid = false;
  if (journal && !collision) {
    const stagedInput = joinRuntimePath(
      stagingDirectory,
      "input",
      journal.safeFileName
    );
    try {
      const sourceStat = await import_node_fs8.promises.lstat(stagedInput);
      sourceValid = sourceStat.isFile() && sourceStat.size === journal.fileSizeBytes && await sha256(stagedInput) === journal.sourceSha256;
    } catch (error) {
      if (!isNodeError(error) || error.code !== "ENOENT") throw error;
    }
  }
  const run = recoveredIntakeRun({
    id: finalRunId,
    journal,
    sourceValid,
    collision,
    recoveredAt,
    fallbackCreatedAt: stat.mtime.toISOString(),
    storageDir
  });
  await writeRunToDirectory(run, stagingDirectory);
  const finalDirectory = joinRuntimePath(storageDir, finalRunId);
  await syncDirectory(stagingDirectory);
  await import_node_fs8.promises.rename(stagingDirectory, finalDirectory);
  await syncDirectory(storageDir);
  await archiveRunIntakeJournal(finalDirectory, sourceValid);
  return sourceValid ? "recovered" : "failed";
}
async function recoverCommittedRunIntake({
  directory,
  runId,
  now
}) {
  const journalPath = joinRuntimePath(directory, RUN_INTAKE_JOURNAL_FILE);
  let journalStat;
  try {
    journalStat = await import_node_fs8.promises.stat(journalPath);
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return null;
    throw error;
  }
  const recordedJournal = await readRunIntakeJournal(directory);
  if (intakeRecoveryDeferred(recordedJournal, journalStat.mtimeMs, now)) {
    return "deferred";
  }
  const journal = recordedJournal?.runId === runId ? recordedJournal : null;
  let sourceValid = false;
  if (journal) {
    const inputPath = joinRuntimePath(
      directory,
      "input",
      journal.safeFileName
    );
    try {
      const sourceStat = await import_node_fs8.promises.lstat(inputPath);
      sourceValid = sourceStat.isFile() && sourceStat.size === journal.fileSizeBytes && await sha256(inputPath) === journal.sourceSha256;
    } catch (error) {
      if (!isNodeError(error) || error.code !== "ENOENT") throw error;
    }
  }
  const recoveredAt = new Date(now).toISOString();
  const run = recoveredIntakeRun({
    id: runId,
    journal,
    sourceValid,
    collision: false,
    recoveredAt,
    fallbackCreatedAt: journalStat.mtime.toISOString(),
    storageDir: import_node_path7.default.dirname(directory)
  });
  await writeRunToDirectory(run, directory);
  await archiveRunIntakeJournal(directory, sourceValid);
  return sourceValid ? "recovered" : "failed";
}
async function archiveRunIntakeJournal(directory, sourceValid) {
  const journalPath = joinRuntimePath(directory, RUN_INTAKE_JOURNAL_FILE);
  if (sourceValid) {
    await import_node_fs8.promises.rm(journalPath, { force: true });
  } else {
    try {
      await import_node_fs8.promises.rename(
        journalPath,
        joinRuntimePath(directory, RUN_INTAKE_RECOVERY_FILE)
      );
    } catch (error) {
      if (!isNodeError(error) || error.code !== "ENOENT") throw error;
    }
  }
  await syncDirectory(directory);
}
function intakeRecoveryDeferred(journal, modifiedAt, now) {
  if (!journal) return now - modifiedAt < STORAGE_ADMISSION_STALE_MS;
  const sameHost = journal.owner.hostname === import_node_os.default.hostname();
  const ownerAlive = sameHost ? processIsAlive(journal.owner.pid) : true;
  return ownerAlive && now - modifiedAt < STORAGE_ADMISSION_STALE_MS;
}
function recoveredIntakeRun({
  id,
  journal,
  sourceValid,
  collision,
  recoveredAt,
  fallbackCreatedAt,
  storageDir
}) {
  const createdAt = journal?.createdAt ?? fallbackCreatedAt;
  const inputPath = journal ? relativePath(
    joinRuntimePath(storageDir, id, "input", journal.safeFileName)
  ) : void 0;
  const message = sourceValid ? "Recovered a durably stored ECG source after an interrupted intake. Review the source and run it again; automatic processing was not resumed." : collision ? "Recovered an interrupted intake as a separate failed record because its intended run id already exists. No source from this record is eligible for digitization." : "Recovered an interrupted intake, but the untouched source was missing or failed its recorded size/hash check. Partial files were retained for forensic review and are not eligible for digitization.";
  return {
    id,
    createdAt,
    updatedAt: recoveredAt,
    status: sourceValid ? "pending_digitizer" : "failed",
    source: "upload",
    fileName: journal?.fileName ?? "Interrupted ECG intake",
    ...journal ? { fileSizeBytes: journal.fileSizeBytes } : {},
    ...sourceValid && journal ? {
      sourceIdentity: {
        version: 1,
        algorithm: "sha256",
        sha256: journal.sourceSha256,
        sizeBytes: journal.fileSizeBytes,
        recordedAt: journal.createdAt
      }
    } : {},
    localPath: relativePath(joinRuntimePath(storageDir, id)),
    message,
    ...journal ? { storage: journal.storage } : {},
    ...journal?.captureQuality ? { captureQuality: journal.captureQuality } : {},
    processing: {
      version: 1,
      state: sourceValid ? "blocked" : "failed",
      attempt: 0,
      recoveryCount: 1,
      queuedAt: createdAt,
      timeoutMs: 30 * 60 * 1e3,
      recoveredAt,
      finishedAt: recoveredAt,
      failureCode: sourceValid ? "intake_interrupted" : "intake_corrupt"
    },
    assets: sourceValid && inputPath && journal ? {
      input: {
        label: "Uploaded ECG",
        path: inputPath,
        mimeType: contentTypeForPath(inputPath),
        sizeBytes: journal.fileSizeBytes
      }
    } : {}
  };
}
async function availableIntakeRecoveryRunId(storageDir, intendedRunId, token) {
  const base = intendedRunId.slice(0, 180);
  for (let attempt = 0; attempt < 1e3; attempt += 1) {
    const suffix = attempt === 0 ? "" : `_${attempt}`;
    const candidate = `${base}_intake_${token}${suffix}`;
    if (!await pathExists(joinRuntimePath(storageDir, candidate))) return candidate;
  }
  throw new Error(
    `Unable to allocate a distinct recovery record for interrupted intake ${intendedRunId}.`
  );
}
async function pathExists(target) {
  try {
    await import_node_fs8.promises.access(target);
    return true;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return false;
    throw error;
  }
}
function joinRuntimePath(base, ...segments) {
  return import_node_path7.default.join(
    /* turbopackIgnore: true */
    base,
    ...segments
  );
}
function parseRunIntakeDirectoryName(name) {
  const match = name.match(
    /^\.run-intake-([A-Za-z0-9_-]+)-([a-f0-9]{8}|[a-f0-9]{16})$/
  );
  if (!match || !isSafeRunId(match[1])) return null;
  return { runId: match[1], token: match[2] };
}
async function readRunIntakeJournal(stagingDirectory) {
  try {
    const source = await import_node_fs8.promises.readFile(
      joinRuntimePath(stagingDirectory, RUN_INTAKE_JOURNAL_FILE),
      "utf8"
    );
    return parseRunIntakeJournal(source);
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return null;
    throw error;
  }
}
function parseRunIntakeJournal(source) {
  try {
    const journal = JSON.parse(source);
    const storage = journal.storage;
    const owner = journal.owner;
    if (journal.version !== 1 || typeof journal.runId !== "string" || !isSafeRunId(journal.runId) || typeof journal.fileName !== "string" || journal.fileName.length === 0 || typeof journal.safeFileName !== "string" || journal.safeFileName !== sanitizeFileName(journal.fileName) || !Number.isSafeInteger(journal.fileSizeBytes) || journal.fileSizeBytes < 0 || journal.fileSizeBytes > MAX_UPLOAD_BYTES || typeof journal.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(journal.sourceSha256) || typeof journal.createdAt !== "string" || !Number.isFinite(Date.parse(journal.createdAt)) || !storage || storage.version !== 1 || typeof storage.admittedAt !== "string" || !Number.isFinite(Date.parse(storage.admittedAt)) || !Number.isSafeInteger(storage.minimumFreeBytes) || storage.minimumFreeBytes < runStoragePolicy.minimumRecordedFreeBytes || !Number.isSafeInteger(storage.reservedBytes) || storage.reservedBytes < requiredRunStorageReservationBytes(journal.fileSizeBytes) || !owner || typeof owner.ownerId !== "string" || owner.ownerId.length === 0 || !Number.isSafeInteger(owner.pid) || owner.pid <= 0 || typeof owner.hostname !== "string" || owner.hostname.length === 0 || journal.captureQuality !== void 0 && (!isCaptureQualitySummary(journal.captureQuality) || journal.captureQuality.outcome !== "ready" || journal.captureQuality.sourceSha256 !== journal.sourceSha256)) {
      return null;
    }
    return journal;
  } catch {
    return null;
  }
}
async function tryClaimStoredRunProcessing({
  id,
  ownerId,
  staleAfterMs,
  now = Date.now()
}) {
  const claimPath = import_node_path7.default.join(runDirectory(id), JOB_CLAIM_FILE);
  const claim = {
    version: 1,
    ownerId,
    pid: process.pid,
    hostname: import_node_os.default.hostname(),
    claimedAt: new Date(now).toISOString()
  };
  await import_node_fs8.promises.mkdir(runDirectory(id), { recursive: true });
  const createClaim = async () => {
    try {
      const contents = `${JSON.stringify(claim, null, 2)}
`;
      await assertRunStorageWriteAt(import_node_path7.default.dirname(claimPath), Buffer.byteLength(contents));
      await import_node_fs8.promises.writeFile(
        claimPath,
        contents,
        { encoding: "utf8", flag: "wx" }
      );
      return true;
    } catch (error) {
      if (isNodeError(error) && error.code === "EEXIST") return false;
      throw error;
    }
  };
  if (await createClaim()) return true;
  let existingSource = null;
  let existing = null;
  let modifiedAt = now;
  try {
    const [source, stat] = await Promise.all([
      import_node_fs8.promises.readFile(claimPath, "utf8"),
      import_node_fs8.promises.stat(claimPath)
    ]);
    existingSource = source;
    existing = parseStoredRunProcessingClaim(source);
    modifiedAt = stat.mtimeMs;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") {
      return createClaim();
    }
    throw error;
  }
  const sameHost = existing?.hostname === import_node_os.default.hostname();
  const ownerAlive = sameHost && typeof existing?.pid === "number" ? processIsAlive(existing.pid) : true;
  const stale = !ownerAlive || now - modifiedAt >= staleAfterMs;
  if (!stale) return false;
  try {
    const source = await import_node_fs8.promises.readFile(claimPath, "utf8");
    if (source !== existingSource) return false;
    await import_node_fs8.promises.unlink(claimPath);
  } catch (error) {
    if (!isNodeError(error) || error.code !== "ENOENT") throw error;
  }
  return createClaim();
}
async function releaseStoredRunProcessingClaim(id, ownerId) {
  const claimPath = import_node_path7.default.join(runDirectory(id), JOB_CLAIM_FILE);
  try {
    const source = await import_node_fs8.promises.readFile(claimPath, "utf8");
    const claim = parseStoredRunProcessingClaim(source);
    if (!claim || claim.ownerId !== ownerId) return false;
    await import_node_fs8.promises.unlink(claimPath);
    return true;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") return false;
    throw error;
  }
}
async function listStoredRuns() {
  try {
    const entries = await import_node_fs8.promises.readdir(STORAGE_DIR, { withFileTypes: true });
    const runs = await Promise.all(
      entries.filter((entry) => entry.isDirectory()).map((entry) => readStoredRun(entry.name))
    );
    return runs.filter((run) => Boolean(run));
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") {
      return [];
    }
    throw error;
  }
}
async function readStoredRun(id) {
  if (!isSafeRunId(id)) {
    return null;
  }
  try {
    const file = await import_node_fs8.promises.readFile(import_node_path7.default.join(runDirectory(id), METADATA_FILE), "utf8");
    const run = validateDurableRun(JSON.parse(file));
    return { ...run, quantitativeEvidence: quantitativeEvidenceAvailability(run), outcomeDimensions: describeOutcome(run) };
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") {
      return null;
    }
    throw error;
  }
}
async function writeRun(run) {
  const dir = runDirectory(run.id);
  await writeRunToDirectory(run, dir);
}
async function writeRunToDirectory(run, dir) {
  validateDurableRun(run);
  const target = import_node_path7.default.join(dir, METADATA_FILE);
  await import_node_fs8.promises.mkdir(dir, { recursive: true, mode: 448 });
  await import_node_fs8.promises.chmod(dir, 448);
  await atomicWritePrivateFile(
    target,
    `${JSON.stringify(run, null, 2)}
`
  );
  if (isTerminalStoredRun(run)) {
    await enforcePrivateRunPermissions(dir);
  }
}
async function atomicWritePrivateFile(target, contents, refuseExisting = false, fault) {
  const directory = import_node_path7.default.dirname(target);
  const temporary = import_node_path7.default.join(
    directory,
    `.${import_node_path7.default.basename(target)}.${process.pid}.${cryptoRandom()}.tmp`
  );
  let handle;
  let temporaryCreated = false;
  try {
    if (refuseExisting) {
      try {
        await import_node_fs8.promises.access(target);
        throw new Error(`Refusing to replace existing run file: ${relativePath(target)}`);
      } catch (error) {
        if (!isNodeError(error) || error.code !== "ENOENT") throw error;
      }
    }
    await assertRunStorageWriteAt(directory, Buffer.byteLength(contents));
    handle = await import_node_fs8.promises.open(temporary, "wx", 384);
    temporaryCreated = true;
    await fault?.("opened");
    await assertRunStorageWriteAt(directory, Buffer.byteLength(contents));
    if (typeof contents === "string") {
      await handle.writeFile(contents, "utf8");
    } else {
      await handle.writeFile(contents);
    }
    await fault?.("written");
    await handle.sync();
    await fault?.("synced");
    await handle.close();
    handle = void 0;
    await import_node_fs8.promises.rename(temporary, target);
    temporaryCreated = false;
    await fault?.("renamed");
    await import_node_fs8.promises.chmod(target, 384);
    await syncDirectory(directory);
    await fault?.("directory_synced");
  } catch (error) {
    await handle?.close().catch(() => void 0);
    if (temporaryCreated) {
      await import_node_fs8.promises.rm(temporary, { force: true }).catch(() => void 0);
    }
    throw error;
  }
}
async function syncDirectory(directory) {
  const handle = await import_node_fs8.promises.open(directory, "r");
  try {
    await handle.sync();
  } finally {
    await handle.close();
  }
}
function isTerminalStoredRun(run) {
  return run.status === "completed" || run.status === "needs_review" || run.status === "partial" || run.status === "failed" || run.status === "timed_out" || run.status === "pending_digitizer" && run.processing?.state === "blocked";
}
async function enforcePrivateRunPermissions(directory) {
  const entries = await import_node_fs8.promises.readdir(directory, { withFileTypes: true });
  await import_node_fs8.promises.chmod(directory, 448);
  for (const entry of entries) {
    const entryPath = import_node_path7.default.join(directory, entry.name);
    if (entry.isDirectory()) {
      await enforcePrivateRunPermissions(entryPath);
    } else if (entry.isFile()) {
      await import_node_fs8.promises.chmod(entryPath, 384);
    }
  }
}
async function withRunMutation(id, mutation) {
  const previous = runMutationGates.get(id) ?? Promise.resolve();
  let release = () => void 0;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const chain = previous.catch(() => void 0).then(() => gate);
  runMutationGates.set(id, chain);
  await previous.catch(() => void 0);
  try {
    return await mutation();
  } finally {
    release();
    if (runMutationGates.get(id) === chain) runMutationGates.delete(id);
  }
}
async function getReferenceRun() {
  const KNOWN_TRACE_FOCUSED = KNOWN_DIGITIZATIONS[0];
  if (!KNOWN_TRACE_FOCUSED) return null;
  const inputPath = KNOWN_TRACE_FOCUSED.sourcePath;
  const paperPath = KNOWN_TRACE_FOCUSED.assets.paperRender;
  const canonicalPath = KNOWN_TRACE_FOCUSED.assets.canonicalCsv;
  if (!paperPath || !canonicalPath) {
    return null;
  }
  try {
    const canonicalStat = await import_node_fs8.promises.stat(resolveWorkspacePath(canonicalPath));
    const inputStat = await import_node_fs8.promises.stat(resolveWorkspacePath(inputPath));
    const sourceSha256 = await sha256(resolveWorkspacePath(inputPath));
    return {
      id: referenceRunId(),
      createdAt: canonicalStat.mtime.toISOString(),
      updatedAt: canonicalStat.mtime.toISOString(),
      status: "completed",
      source: "reference",
      fileName: import_node_path7.default.basename(inputPath),
      fileSizeBytes: inputStat.size,
      localPath: "output/open-ecg-digitizer",
      message: "Existing verified Open-ECG-Digitizer result from this workspace.",
      layout: KNOWN_TRACE_FOCUSED.layout,
      layoutCost: KNOWN_TRACE_FOCUSED.layoutCost,
      sampleRateHz: KNOWN_TRACE_FOCUSED.sampleRateHz,
      leadCount: KNOWN_TRACE_FOCUSED.leadCount,
      assets: {
        input: await assetFromRelativePath("Source ECG", inputPath),
        diagnostic: await assetFromRelativePath(
          "Diagnostic overlay",
          KNOWN_TRACE_FOCUSED.assets.diagnostic,
          void 0,
          sourceSha256
        ),
        paperRender: await assetFromRelativePath(
          "ECG-paper render",
          KNOWN_TRACE_FOCUSED.assets.paperRender,
          void 0,
          sourceSha256
        ),
        probability: await assetFromRelativePath(
          "Signal probability",
          KNOWN_TRACE_FOCUSED.assets.probability,
          void 0,
          sourceSha256
        ),
        canonicalCsv: await assetFromRelativePath(
          "Canonical CSV",
          KNOWN_TRACE_FOCUSED.assets.canonicalCsv,
          void 0,
          sourceSha256
        ),
        segmentsCsv: await assetFromRelativePath(
          "Compact 500 Hz CSV",
          KNOWN_TRACE_FOCUSED.assets.segmentsCsv,
          void 0,
          sourceSha256
        ),
        metadataCsv: await assetFromRelativePath(
          "Digitizer metadata",
          KNOWN_TRACE_FOCUSED.assets.metadataCsv,
          void 0,
          sourceSha256
        )
      }
    };
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") {
      return null;
    }
    throw error;
  }
}
async function findKnownDigitization(inputDigest) {
  for (const known of KNOWN_DIGITIZATIONS) {
    try {
      const knownDigest = await sha256(resolveWorkspacePath(known.sourcePath));
      if (knownDigest === inputDigest) {
        return known;
      }
    } catch (error) {
      if (isNodeError(error) && error.code === "ENOENT") {
        continue;
      }
      throw error;
    }
  }
  return null;
}
async function copyKnownAssets(runId, digitization, sourceSha256) {
  const exportsDir = import_node_path7.default.join(runDirectory(runId), "exports");
  await import_node_fs8.promises.mkdir(exportsDir, { recursive: true, mode: 448 });
  await import_node_fs8.promises.chmod(exportsDir, 448);
  const copiedAssets = {};
  for (const [key, sourcePath] of Object.entries(digitization.assets)) {
    if (!sourcePath) continue;
    const sourceAbsolutePath = resolveWorkspacePath(sourcePath);
    const fileName = import_node_path7.default.basename(sourcePath);
    const destinationPath = import_node_path7.default.join(
      /* turbopackIgnore: true */
      exportsDir,
      fileName
    );
    await assertRunStorageWriteAt(exportsDir, (await import_node_fs8.promises.stat(sourceAbsolutePath)).size);
    await import_node_fs8.promises.copyFile(sourceAbsolutePath, destinationPath);
    await import_node_fs8.promises.chmod(destinationPath, 384);
    copiedAssets[key] = await assetFromRelativePath(
      assetLabel(key),
      relativePath(destinationPath),
      void 0,
      sourceSha256
    );
  }
  return copiedAssets;
}
async function assetFromRelativePath(label, relativeFilePath, mimeType, sourceSha256) {
  if (!relativeFilePath) {
    return void 0;
  }
  const absolutePath = resolveWorkspacePath(relativeFilePath);
  const bytes = await import_node_fs8.promises.readFile(absolutePath);
  const recordedAt = (/* @__PURE__ */ new Date()).toISOString();
  return {
    label,
    path: normalizeRelativePath(relativeFilePath),
    mimeType: mimeType ?? contentTypeForPath(absolutePath),
    sizeBytes: bytes.byteLength,
    ...sourceSha256 ? {
      identity: {
        version: 1,
        algorithm: "sha256",
        sha256: (0, import_node_crypto9.createHash)("sha256").update(bytes).digest("hex"),
        sizeBytes: bytes.byteLength,
        sourceSha256,
        recordedAt
      }
    } : {}
  };
}
function assetLabel(key) {
  const labels = {
    input: "Uploaded ECG",
    preparedInput: "Annotation-suppressed input",
    geometryCorrectedInput: "Geometry-corrected input",
    artifactPreprocessedInput: "Artifact-specialist input",
    annotationMask: "Detected annotation mask",
    diagnostic: "Diagnostic overlay",
    paperRender: "ECG-paper render",
    probability: "Signal probability",
    canonicalCsv: "Canonical CSV",
    segmentsCsv: "Compact 500 Hz CSV",
    uncertaintyCsv: "Per-sample uncertainty CSV",
    wfdbHeader: "PhysioNet WFDB Header (.hea)",
    wfdbSignal: "PhysioNet WFDB Signal (.dat)",
    downstreamJson: "Downstream Medical JSON",
    segmentMapJson: "Segment identity and timing evidence",
    coordinateEvidence: "Decoder coordinate evidence",
    sourceTimeEvidence: "Source timing and sample lineage",
    metadataCsv: "Digitizer metadata",
    provenanceJson: "Digitization provenance",
    reviewJson: "Review audit trail",
    diagnosticBundle: "Photo diagnostic review bundle",
    diagnosticManifest: "Photo diagnostic manifest",
    provisionalTraceCsv: "Provisional trace CSV",
    provisionalTracePreview: "Provisional trace preview",
    provisionalTraceManifest: "Provisional trace evidence",
    provisionalTraceBundle: "Provisional trace review bundle"
  };
  return labels[key];
}
function referenceRunId() {
  return "reference_trace_focused_1500";
}
function runDirectory(id) {
  if (!isSafeRunId(id)) {
    throw new Error("Invalid run id");
  }
  return import_node_path7.default.join(
    /* turbopackIgnore: true */
    STORAGE_DIR,
    id
  );
}
function resolveWorkspacePath(relativeFilePath) {
  const absolutePath = import_node_path7.default.resolve(
    /*turbopackIgnore: true*/
    WORKSPACE_ROOT,
    relativeFilePath
  );
  if (absolutePath !== WORKSPACE_ROOT && !absolutePath.startsWith(`${WORKSPACE_ROOT}${import_node_path7.default.sep}`)) {
    throw new Error("Path escapes workspace");
  }
  return absolutePath;
}
function relativePath(absolutePath) {
  return normalizeRelativePath(import_node_path7.default.relative(WORKSPACE_ROOT, absolutePath));
}
function normalizeRelativePath(filePath) {
  return filePath.split(import_node_path7.default.sep).join("/");
}
function isSafeRunId(id) {
  return /^[a-zA-Z0-9_-]+$/.test(id);
}
function cryptoRandom() {
  return (0, import_node_crypto9.randomBytes)(8).toString("hex");
}
function isSha256(value) {
  return /^[a-f0-9]{64}$/.test(value);
}
async function sha256(filePath) {
  const file = await import_node_fs8.promises.readFile(filePath);
  return (0, import_node_crypto9.createHash)("sha256").update(file).digest("hex");
}
function isNodeError(error) {
  return error instanceof Error && "code" in error;
}
function processIsAlive(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return isNodeError(error) && error.code === "EPERM";
  }
}
function parseStoredRunProcessingClaim(source) {
  try {
    const claim = JSON.parse(source);
    if (claim.version !== 1 || typeof claim.ownerId !== "string" || claim.ownerId.length === 0 || !Number.isSafeInteger(claim.pid) || claim.pid <= 0 || typeof claim.hostname !== "string" || claim.hostname.length === 0 || typeof claim.claimedAt !== "string" || !Number.isFinite(Date.parse(claim.claimedAt))) {
      return null;
    }
    return claim;
  } catch {
    return null;
  }
}
function parseStorageAdmissionClaim(source) {
  try {
    const claim = JSON.parse(source);
    if (claim.version !== 1 || typeof claim.ownerId !== "string" || claim.ownerId.length === 0 || !Number.isSafeInteger(claim.pid) || claim.pid <= 0 || typeof claim.hostname !== "string" || claim.hostname.length === 0 || typeof claim.claimedAt !== "string" || !Number.isFinite(Date.parse(claim.claimedAt))) {
      return null;
    }
    return claim;
  } catch {
    return null;
  }
}

// src/lib/digitizer/candidate-plan.ts
var MODEL_SCALE_CENTROID_DIMENSION = 2200;
function analyzeCandidatePlanningContext(preprocessing, geometry) {
  const adaptivePreprocessingEligible = preprocessing.adaptivePreprocessing?.eligible === true;
  const artifactPreprocessingEligible = preprocessing.artifactPreprocessing?.eligible === true;
  const sourceMaxDimension = Math.max(
    preprocessing.source.width,
    preprocessing.source.height
  );
  const constrainedInputVariant = geometry.detectedInputVariant === "geometry-corrected" ? "geometry-corrected" : preprocessing.annotationMask.maskedPixels > 0 ? "annotation-masked" : "original";
  const nativeGridLayout = selectNativeGridLayout(geometry);
  const nativeGridRequiresOriginalRaster = nativeGridLayout === "row_local_compound_12lead" || nativeGridLayout === "row_local_labeled_6x2" || nativeGridLayout === "standard_12x1" || geometry.detectedInputVariant === "original" && shouldUseSourceGridNativeMode(geometry, "original", false);
  return {
    adaptivePreprocessingEligible,
    artifactPreprocessingEligible,
    geometryCorrectionApplied: preprocessing.geometryCorrection?.applied === true,
    screenArtifactLikely: preprocessing.artifactPreprocessing?.screenArtifactLikely === true,
    sourceMaxDimension,
    ...sourceMaxDimension <= DIGITIZER_POLICY.lowResolutionNativeMaxDimension ? { lowResolutionNativeUpscaleTarget: 1200 } : {},
    plainThreeByFourLayout: geometry.layoutHint === "standard_3x4" && geometry.semanticLeadEvidence?.passed === true && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumGeometry3x4Confidence,
    plainSixByTwoLayout: geometry.layoutHint === "standard_6x2" && (geometry.semanticLeadEvidence?.passed === true || nativeGridLayout === "standard_6x2") && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumGeometry6x2Confidence,
    constrainedInputVariant,
    ...nativeGridLayout ? { nativeGridLayout } : {},
    nativeGridInputVariant: geometry.detectedInputVariant === "geometry-corrected" ? "geometry-corrected" : nativeGridRequiresOriginalRaster ? "original" : constrainedInputVariant
  };
}
function buildPrimaryCandidatePlan({
  context,
  geometry,
  exhaustiveMode,
  device,
  annotationMasked
}) {
  const plan = [];
  const semanticLeadIdentity = semanticLeadIdentityParameters(geometry);
  const geometryCorrectedTwelveRow = Boolean(
    context.nativeGridLayout === "standard_12x1" && context.geometryCorrectionApplied && context.constrainedInputVariant === "geometry-corrected"
  );
  const shouldRunModel = true;
  if (shouldRunModel) {
    plan.push({
      kind: "source-model",
      id: "default",
      label: "Default extraction",
      resampleSize: 1500,
      inputVariant: "original",
      vectorizer: "probability-centroid",
      device
    });
  }
  if (context.plainThreeByFourLayout && shouldRunModel) {
    plan.push(
      {
        kind: "geometry-constrained",
        id: "geometry-standard-3x4-centroid-1500",
        label: "Label-confirmed 3 \xD7 4 centroid extraction",
        resampleSize: 1500,
        layoutConstraint: "standard_3x4",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "probability-centroid",
        device
      },
      {
        kind: "geometry-constrained",
        id: "geometry-standard-3x4-path-2200",
        label: "Label-confirmed 3 \xD7 4 source-ink extraction",
        resampleSize: 2200,
        upscaleToMaxDimension: 2200,
        darkInkEnhancement: true,
        layoutConstraint: "standard_3x4",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "dynamic-path",
        device,
        planningPhase: "core",
        scheduleReason: "3 \xD7 4 label-grid corroboration"
      }
    );
  }
  if (context.plainSixByTwoLayout && shouldRunModel) {
    plan.push(
      {
        kind: "geometry-constrained",
        id: "geometry-standard-6x2-centroid-1500",
        label: "Geometry-confirmed 6 \xD7 2 centroid extraction",
        resampleSize: 1500,
        upscaleToMaxDimension: 1500,
        layoutConstraint: "standard_6x2",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "probability-centroid",
        device
      },
      {
        kind: "geometry-constrained",
        id: "geometry-standard-6x2-path-2200",
        label: "Geometry-confirmed 6 \xD7 2 source-ink extraction",
        resampleSize: 2200,
        upscaleToMaxDimension: 2200,
        darkInkEnhancement: true,
        layoutConstraint: "standard_6x2",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "dynamic-path",
        device,
        planningPhase: "core",
        scheduleReason: "6 \xD7 2 constrained path corroboration"
      }
    );
  }
  if (context.nativeGridLayout === "standard_6x2_with_r1_ignored" && shouldRunModel) {
    plan.push({
      kind: "geometry-constrained",
      id: "geometry-standard-6x2-rhythm-centroid-2200",
      label: "Geometry-confirmed 6 x 2 + rhythm centroid extraction",
      resampleSize: 2200,
      upscaleToMaxDimension: 2200,
      layoutConstraint: "standard_6x2_with_r1_ignored",
      geometryConfirmedLayout: true,
      geometryLayoutConfidence: geometry.confidence,
      ...semanticLeadIdentity,
      inputVariant: context.constrainedInputVariant,
      vectorizer: "probability-centroid",
      device,
      planningPhase: "core",
      scheduleReason: "6 x 2 + rhythm corrected-layout corroboration"
    });
  }
  if (context.nativeGridLayout === "standard_12x1" && shouldRunModel) {
    plan.push(
      {
        kind: "geometry-constrained",
        id: "geometry-standard-12x1-centroid-2200",
        label: "Label-anchored 12 \xD7 1 centroid extraction",
        resampleSize: 2200,
        upscaleToMaxDimension: 2200,
        layoutConstraint: "standard_12x1",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "probability-centroid",
        device
      },
      {
        kind: "geometry-constrained",
        id: "geometry-standard-12x1-path-2200",
        label: "Label-anchored 12 \xD7 1 source-ink extraction",
        resampleSize: 2200,
        upscaleToMaxDimension: 2200,
        darkInkEnhancement: true,
        layoutConstraint: "standard_12x1",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...semanticLeadIdentity,
        inputVariant: context.constrainedInputVariant,
        vectorizer: "dynamic-path",
        device,
        planningPhase: "core",
        scheduleReason: "12 \xD7 1 constrained path corroboration"
      }
    );
  }
  if (shouldRunModel && (exhaustiveMode || annotationMasked)) {
    plan.push({
      kind: "source-model",
      id: "annotation-masked",
      label: "Annotation-suppressed extraction",
      resampleSize: 1500,
      inputVariant: "annotation-masked",
      vectorizer: "probability-centroid",
      device
    });
  }
  if (shouldRunModel && !geometryCorrectedTwelveRow) {
    plan.push({
      kind: "source-model",
      id: "ink-path-2200",
      label: "Source-ink fidelity extraction",
      resampleSize: 2200,
      upscaleToMaxDimension: 2200,
      darkInkEnhancement: true,
      inputVariant: annotationMasked ? "annotation-masked" : "original",
      vectorizer: "dynamic-path",
      device,
      planningPhase: "core",
      scheduleReason: "source-ink morphology corroboration"
    });
  }
  if ((exhaustiveMode || context.adaptivePreprocessingEligible || context.geometryCorrectionApplied) && !geometryCorrectedTwelveRow) {
    const geometryRecoveryLayout = context.geometryCorrectionApplied && (context.nativeGridLayout === "standard_3x4" || context.nativeGridLayout === "standard_6x2" || context.nativeGridLayout === "standard_6x2_with_r1_ignored") ? context.nativeGridLayout : void 0;
    plan.push({
      kind: "adaptive-preprocessed",
      id: "preprocessed-path-2200",
      label: "Adaptive colour/grid path extraction",
      resampleSize: 2200,
      ...context.plainThreeByFourLayout || geometryRecoveryLayout ? {
        layoutConstraint: geometryRecoveryLayout ?? "standard_3x4",
        geometryConfirmedLayout: true,
        geometryLayoutConfidence: geometry.confidence,
        ...!context.plainThreeByFourLayout && geometryRecoveryLayout ? { upscaleToMaxDimension: 2200 } : {}
      } : { upscaleToMaxDimension: 2200 },
      adaptivePreprocessingEligible: context.adaptivePreprocessingEligible,
      inputVariant: "preprocessed",
      vectorizer: "dynamic-path",
      device
    });
  }
  if (context.artifactPreprocessingEligible) {
    const specialistLabel = context.screenArtifactLikely ? "Screen/moire corrected" : context.geometryCorrectionApplied ? "Perspective-corrected" : "Glare/background corrected";
    plan.push({
      kind: "adaptive-preprocessed",
      id: "artifact-preprocessed-centroid-2200",
      label: `${specialistLabel} centroid extraction`,
      resampleSize: 2200,
      upscaleToMaxDimension: 2200,
      artifactPreprocessingEligible: true,
      inputVariant: "artifact-preprocessed",
      vectorizer: "probability-centroid",
      device,
      planningPhase: "core",
      scheduleReason: context.screenArtifactLikely ? "screen/moire corrected core corroboration" : "geometry/background corrected core corroboration"
    });
    if (!geometryCorrectedTwelveRow) {
      plan.push({
        kind: "adaptive-preprocessed",
        id: "artifact-preprocessed-path-2200",
        label: `${specialistLabel} source-ink extraction`,
        resampleSize: 2200,
        upscaleToMaxDimension: 2200,
        darkInkEnhancement: true,
        artifactPreprocessingEligible: true,
        inputVariant: "artifact-preprocessed",
        vectorizer: "dynamic-path",
        device,
        planningPhase: "recovery",
        scheduleReason: context.screenArtifactLikely ? "screen/moire corrected path recovery" : "geometry/background corrected path recovery"
      });
    }
  }
  if ((exhaustiveMode || context.sourceMaxDimension >= DIGITIZER_POLICY.minimumNativeModelInputDimension) && !geometryCorrectedTwelveRow) {
    plan.push(
      {
        kind: "source-model",
        id: "morphology-2200",
        label: "High-resolution path extraction",
        resampleSize: 2200,
        inputVariant: annotationMasked ? "annotation-masked" : "original",
        vectorizer: "dynamic-path",
        device
      },
      {
        kind: "source-model",
        id: "centroid-2200",
        label: "High-resolution centroid extraction",
        resampleSize: 2200,
        inputVariant: annotationMasked ? "annotation-masked" : "original",
        vectorizer: "probability-centroid",
        device
      }
    );
  }
  if (exhaustiveMode || context.sourceMaxDimension < MODEL_SCALE_CENTROID_DIMENSION && !geometryCorrectedTwelveRow) {
    plan.push({
      kind: "source-model",
      id: "upscaled-centroid-2200",
      label: "Model-scale centroid extraction",
      resampleSize: MODEL_SCALE_CENTROID_DIMENSION,
      upscaleToMaxDimension: MODEL_SCALE_CENTROID_DIMENSION,
      inputVariant: annotationMasked ? "annotation-masked" : "original",
      vectorizer: "probability-centroid",
      device
    });
  }
  if (exhaustiveMode) {
    plan.push(
      {
        kind: "source-model",
        id: "path-1500",
        label: "Ablation: standard-resolution path extraction",
        resampleSize: 1500,
        inputVariant: annotationMasked ? "annotation-masked" : "original",
        vectorizer: "dynamic-path",
        device
      },
      {
        kind: "source-model",
        id: "label-thresh-002",
        label: "Ablation: 0.02 signal threshold",
        resampleSize: 1500,
        labelThresh: 0.02,
        inputVariant: "original",
        vectorizer: "probability-centroid",
        device
      },
      {
        kind: "source-model",
        id: "label-thresh-001",
        label: "Ablation: 0.01 signal threshold",
        resampleSize: 1500,
        labelThresh: 0.01,
        inputVariant: "original",
        vectorizer: "probability-centroid",
        device
      }
    );
  }
  if (!semanticLeadIdentity.semanticLeadIdentityConfirmed) return plan;
  return plan.map((candidate) => ({
    ...candidate,
    ...semanticLeadIdentity
  }));
}
function semanticLeadIdentityParameters(geometry) {
  if (geometry.semanticLeadEvidence?.passed !== true) return {};
  const recognition = [
    geometry.leadLabelValidation?.semanticRecognition,
    geometry.limbLabelValidation?.semanticRecognition,
    geometry.precordialLabelValidation?.semanticRecognition
  ].find(
    (report) => report?.passed === true && report.semanticIdentityConfirmed === true && (report.order === "standard" || report.order === "cabrera")
  );
  if (!recognition) return {};
  return {
    semanticLeadIdentityConfirmed: true,
    semanticLeadIdentityMethod: recognition.method,
    semanticLeadIdentityOrder: recognition.order,
    semanticLeadIdentityLayout: geometry.layoutHint ?? void 0
  };
}
function candidatePlanningPhase(candidate) {
  if (candidate.planningPhase) return candidate.planningPhase;
  if (candidate.id === "path-1500" || candidate.id === "label-thresh-002" || candidate.id === "label-thresh-001") {
    return "exhaustive";
  }
  if (candidate.id.includes("path-2200") || candidate.id === "morphology-2200" || candidate.inputVariant === "preprocessed" || candidate.inputVariant === "artifact-preprocessed") {
    return "recovery";
  }
  return "core";
}
function candidateScheduleReason(candidate, context) {
  if (candidate.scheduleReason) return candidate.scheduleReason;
  if (candidatePlanningPhase(candidate) === "exhaustive") {
    return "exhaustive candidate search";
  }
  if (candidate.inputVariant === "artifact-preprocessed") {
    return context.screenArtifactLikely ? "screen/moire artifact specialist" : context.geometryCorrectionApplied ? "page geometry correction specialist" : "glare/background specialist";
  }
  if (candidate.layoutConstraint === "standard_12x1") {
    return "12 \xD7 1 label-anchored specialist";
  }
  if (candidate.layoutConstraint?.includes("6x2")) {
    return "6 \xD7 2 geometry specialist";
  }
  if (candidate.inputVariant === "annotation-masked") {
    return "annotation-safe corroboration";
  }
  if (candidatePlanningPhase(candidate) === "core") {
    return "bounded independent morphology corroboration";
  }
  return "expanded recovery after insufficient core agreement";
}
function selectNativeGridLayout(geometry) {
  if (geometry.layoutHint === "standard_3x4" && geometry.semanticLeadEvidence?.passed === true && geometry.leadLabelValidation?.passed === true && geometry.leadLabelValidation.order === "standard" && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumGeometry3x4Confidence) {
    return "standard_3x4";
  }
  if (geometry.layoutHint === "standard_3x4" && geometry.rowCenters?.length === 3 && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumGeometry3x4Confidence) {
    return "standard_3x4";
  }
  if (geometry.compoundPanels?.method === "separate-grid-panels-plus-label-geometry-v1" && geometry.compoundPanels.first.rowCenters?.length === 6 && geometry.compoundPanels.second.rowCenters?.length === 6) {
    return "row_local_compound_12lead";
  }
  if (geometry.layoutHint === "standard_6x2" && geometry.method === "paired-standard-limb-and-v-label-geometry-v1" && geometry.semanticLeadEvidence?.passed === true) {
    return "row_local_labeled_6x2";
  }
  if (geometry.layoutHint === "standard_6x2" && geometry.method === "paired-standard-limb-and-v-label-geometry-v1" && geometry.precordialLabelValidation?.passed === true && geometry.rowCenters?.length === 6 && (geometry.confidence ?? 0) >= 0.8) {
    return "standard_6x2";
  }
  if (geometry.layoutHint === "standard_6x2" && geometry.rowCenters?.length === 6 && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumReviewLayoutConfidence) {
    return "standard_6x2";
  }
  if (geometry.layoutHint === "standard_6x2_with_r1_ignored" && geometry.precordialLabelValidation?.passed === true && geometry.rowCenters?.length === 7 && (geometry.confidence ?? 0) >= 0.8) {
    return "standard_6x2_with_r1_ignored";
  }
  if (geometry.semanticLeadEvidence?.passed === true && (geometry.layoutHint === "standard_6x2_with_r1_ignored" || geometry.layoutHint === "standard_3x4_with_r1" || geometry.layoutHint === "standard_6x2" || geometry.layoutHint === "standard_12x1")) {
    return geometry.layoutHint;
  }
  if (geometry.layoutHint === "standard_12x1" && geometry.rowCenters?.length === 12 && (geometry.confidence ?? 0) >= DIGITIZER_POLICY.minimumReviewLayoutConfidence) {
    return "standard_12x1";
  }
  if (geometry.compoundPanels && geometry.semanticLeadEvidence?.passed === true && geometry.compoundPanels.confidence >= 0.08 && geometry.compoundPanels.first.rowCenters?.length === 6 && geometry.compoundPanels.second.rowCenters?.length === 6) {
    return "row_local_compound_12lead";
  }
  return void 0;
}

// src/lib/digitizer/contracts.ts
function object7(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new EvidenceContractError("invalid_object", `${label} must be a JSON object.`);
  }
  return value;
}
function finite2(value) {
  return typeof value === "number" && Number.isFinite(value);
}
function positiveInteger(value) {
  return finite2(value) && Number.isInteger(value) && Number(value) > 0;
}
function finiteArray(value) {
  return Array.isArray(value) && value.every(finite2);
}
function finiteMatrix3x3(value) {
  return Array.isArray(value) && value.length === 3 && value.every((row) => Array.isArray(row) && row.length === 3 && row.every(finite2));
}
function parseJsonObject(text, label) {
  let value;
  try {
    value = JSON.parse(text);
  } catch {
    throw new EvidenceContractError("malformed_json", `${label} returned malformed JSON.`);
  }
  return object7(value, label);
}
function parsePreprocessingReport(text) {
  const value = parseJsonObject(text, "Input preparation");
  const source = object7(value.source, "Input preparation source");
  const annotationMask = object7(
    value.annotationMask,
    "Input preparation annotation mask"
  );
  const evidenceMaps = object7(
    value.evidenceMaps,
    "Input preparation evidence maps"
  );
  const adaptive = object7(
    value.adaptivePreprocessing,
    "Input preparation adaptive classification"
  );
  if (value.version !== 5 && value.version !== 6 && value.version !== 7 || typeof value.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.sourceSha256) || !positiveInteger(source.width) || !positiveInteger(source.height) || !Array.isArray(annotationMask.components) || typeof evidenceMaps.method !== "string" || !finite2(evidenceMaps.backgroundKernelPixels) || typeof adaptive.method !== "string" || typeof adaptive.eligible !== "boolean" || !Array.isArray(adaptive.reasons) || !adaptive.reasons.every((reason) => typeof reason === "string")) {
    throw new EvidenceContractError("invalid_preprocessing_provenance", "Input preparation returned invalid provenance metadata.");
  }
  if (value.version === 7) {
    const workingImage = object7(
      value.workingImage,
      "Input preparation working image"
    );
    const inputQuality = object7(
      value.inputQuality,
      "Input preparation quality gate"
    );
    const qualityOutcome = String(inputQuality.outcome);
    const scaleX = Number(workingImage.scaleX);
    const scaleY = Number(workingImage.scaleY);
    const expectedScaleX = Number(workingImage.width) / Number(source.width);
    const expectedScaleY = Number(workingImage.height) / Number(source.height);
    const sourceLongEdge = Math.max(Number(source.width), Number(source.height));
    const sourceShortEdge = Math.min(Number(source.width), Number(source.height));
    if (!positiveInteger(workingImage.width) || !positiveInteger(workingImage.height) || !finite2(workingImage.scaleX) || !finite2(workingImage.scaleY) || scaleX <= 0 || scaleY <= 0 || Math.abs(scaleX - expectedScaleX) > 1e-6 || Math.abs(scaleY - expectedScaleY) > 1e-6 || typeof workingImage.method !== "string" || !positiveInteger(workingImage.maxLongEdgePixels) || Math.max(Number(workingImage.width), Number(workingImage.height)) > Number(workingImage.maxLongEdgePixels) || !["acceptable", "review", "insufficient"].includes(
      qualityOutcome
    ) || typeof inputQuality.quantitativeEligible !== "boolean" || qualityOutcome === "insufficient" === Boolean(inputQuality.quantitativeEligible) || !finite2(inputQuality.originalLongEdgePixels) || !finite2(inputQuality.originalShortEdgePixels) || Number(inputQuality.originalLongEdgePixels) !== sourceLongEdge || Number(inputQuality.originalShortEdgePixels) !== sourceShortEdge || !finite2(inputQuality.minimumQuantitativeLongEdgePixels) || !finite2(inputQuality.minimumQuantitativeShortEdgePixels) || !finite2(inputQuality.workingScale) || Number(inputQuality.workingScale) <= 0 || Math.abs(Number(inputQuality.workingScale) - Math.min(scaleX, scaleY)) > 1e-6 || !Array.isArray(inputQuality.reasons) || !inputQuality.reasons.every((reason) => typeof reason === "string")) {
      throw new EvidenceContractError("invalid_input_quality", "Input preparation returned invalid quality metadata.");
    }
  }
  if (value.geometryCorrection !== void 0) {
    const geometry = object7(
      value.geometryCorrection,
      "Input preparation geometry correction"
    );
    if (typeof geometry.applied !== "boolean" || typeof geometry.method !== "string" || !unitFraction(geometry.confidence) || !positiveInteger(geometry.outputWidth) || !positiveInteger(geometry.outputHeight) || !finiteMatrix3x3(geometry.transform) || !invertibleTransform(geometry.transform) || geometry.morphologyReconstructed !== false) {
      throw new EvidenceContractError("invalid_transform", "Input preparation returned invalid geometry metadata.");
    }
  }
  if (value.artifactPreprocessing !== void 0) {
    const artifact = object7(
      value.artifactPreprocessing,
      "Input preparation artifact classification"
    );
    if (typeof artifact.eligible !== "boolean" || typeof artifact.screenArtifactLikely !== "boolean" || typeof artifact.glareLikely !== "boolean" || !Array.isArray(artifact.reasons)) {
      throw new EvidenceContractError("invalid_artifact_metadata", "Input preparation returned invalid artifact metadata.");
    }
  }
  const width = Number(source.width);
  const height = Number(source.height);
  if (!Number.isSafeInteger(annotationMask.maskedPixels) || Number(annotationMask.maskedPixels) < 0 || Number(annotationMask.maskedPixels) > width * height || !unitFraction(annotationMask.maskedFraction) || Math.abs(Number(annotationMask.maskedFraction) - Number(annotationMask.maskedPixels) / (width * height)) > 1e-6 + 1 / (width * height)) {
    throw new EvidenceContractError("invalid_mask_counts", "Input preparation returned inconsistent annotation counts.");
  }
  for (const raw of annotationMask.components) {
    const component = object7(raw, "Annotation component");
    validateCropBox({ left: component.x0, top: component.y0, right: component.x1, bottom: component.y1 }, "Annotation component", { width, height });
    if (!Number.isSafeInteger(component.pixels) || Number(component.pixels) < 0 || Number(component.pixels) > (Number(component.x1) - Number(component.x0)) * (Number(component.y1) - Number(component.y0)) || !unitFraction(component.fillFraction) || !["red", "blue"].includes(String(component.dominantColor))) {
      throw new EvidenceContractError("invalid_annotation_component", "Input preparation returned invalid annotation component evidence.");
    }
  }
  return value;
}
function validateCropBox(value, label, image) {
  const crop = object7(value, label);
  if (![crop.left, crop.top, crop.right, crop.bottom].every(finite2) || Number(crop.left) < 0 || Number(crop.top) < 0 || Number(crop.right) <= Number(crop.left) || Number(crop.bottom) <= Number(crop.top) || image && (Number(crop.right) > image.width || Number(crop.bottom) > image.height)) {
    throw new EvidenceContractError("invalid_crop", `${label} contains invalid coordinates.`);
  }
}
function stringArray(value) {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}
function validateSemanticRecognition(value, label) {
  const report = object7(value, label);
  const expectedLabels = report.expectedLabels;
  const recognizedLabels = report.recognizedLabels;
  if (typeof report.passed !== "boolean" || typeof report.semanticIdentityConfirmed !== "boolean" || report.passed !== report.semanticIdentityConfirmed || typeof report.method !== "string" || report.method.length === 0 || !finite2(report.confidence) || Number(report.confidence) < 0 || Number(report.confidence) > 1 || !stringArray(report.failureReasons) || report.expectedLabels !== void 0 && !stringArray(report.expectedLabels) || report.recognizedLabels !== void 0 && !stringArray(report.recognizedLabels)) {
    throw new EvidenceContractError("invalid_semantic_recognition", "Layout detector returned invalid semantic-recognition metadata.");
  }
  if (report.passed === true && (report.order !== "standard" || Number(report.confidence) <= 0 || !Array.isArray(expectedLabels) || !Array.isArray(recognizedLabels) || expectedLabels.length !== recognizedLabels.length || expectedLabels.some(
    (lead, index) => lead !== recognizedLabels[index]
  ) || report.failureReasons.length !== 0)) {
    throw new EvidenceContractError("incomplete_semantic_proof", "Layout detector returned incomplete semantic-recognition proof.");
  }
}
function validateLabelRecognition(value, label) {
  if (value === void 0) return;
  const validation = object7(value, label);
  if (validation.semanticRecognition !== void 0) {
    validateSemanticRecognition(
      validation.semanticRecognition,
      `${label} semantic recognition`
    );
  }
  if (validation.semanticIdentityConfirmed === true && validation.semanticRecognition === void 0) {
    throw new EvidenceContractError("unsubstantiated_semantic_flag", "Layout detector returned an unsubstantiated semantic-identity flag.");
  }
}
function parseLayoutGeometryReport(text) {
  const value = parseJsonObject(text, "Layout detector");
  if (value.version !== void 0 && value.version !== 1) throw new EvidenceContractError("unsupported_layout_version", "Layout detector returned an unsupported report version.");
  const image = value.image === void 0 ? void 0 : object7(value.image, "Layout image");
  if (image && (!positiveInteger(image.width) || !positiveInteger(image.height))) throw new EvidenceContractError("invalid_image_dimensions", "Layout detector returned invalid image dimensions.");
  if (value.rowCenters !== void 0 && !finiteArray(value.rowCenters)) {
    throw new EvidenceContractError("invalid_row_centers", "Layout detector returned invalid row centers.");
  }
  if (value.rowCenters && value.rowCenters.some((y) => y < 0 || image && y >= image.height)) {
    throw new EvidenceContractError("invalid_row_centers", "Layout detector returned invalid row centers.");
  }
  if (value.confidence !== void 0 && !unitFraction(value.confidence)) {
    throw new EvidenceContractError("invalid_confidence", "Layout detector returned invalid confidence.");
  }
  if (value.sourceLabelGrid !== void 0) {
    const grid = object7(value.sourceLabelGrid, "Source-label grid");
    const invalid = () => {
      throw new EvidenceContractError("invalid_source_label_grid", "Source-label evidence must match its image frame, ordered crops and supported grid.");
    };
    if (!image || value.layoutHint !== "standard_3x4_with_r1" || grid.version !== 1 || grid.method !== "source-value-grid-below-trace-v1" || grid.maskMethod !== "maximum-channel-below-160-v1" || !finiteArray(grid.imageSize) || grid.imageSize.length !== 2 || grid.imageSize[0] !== image.width || grid.imageSize[1] !== image.height || !positivePhysicalValue(grid.rowSpacing) || grid.rowSpacing <= 0.09 * image.height || grid.rowSpacing >= 0.3 * image.height || !positivePhysicalValue(grid.columnSpacing) || grid.columnSpacing <= 0.12 * image.width || grid.columnSpacing >= 0.3 * image.width || !positivePhysicalValue(grid.fontHeight) || grid.fontHeight <= 0.02 * grid.rowSpacing || grid.fontHeight >= 0.18 * grid.rowSpacing || !finiteArray(grid.xFit) || grid.xFit.length !== 3 || !finiteArray(grid.yFit) || grid.yFit.length !== 3 || !finiteArray(grid.labelRowCenters) || grid.labelRowCenters.length !== 4 || grid.labelRowCenters.some((y, i, rows) => y < 0 || y >= image.height || i > 0 && y <= rows[i - 1]) || !nonnegativePhysicalValue(grid.maximumXResidual) || !nonnegativePhysicalValue(grid.maximumYResidual) || !Array.isArray(grid.slots) || grid.slots.length !== 12 || !Array.isArray(grid.anchors) || grid.anchors.length < 6 || grid.anchors.length > 9) invalid();
    const names = ["I", "aVR", "V1", "V4", "II", "aVL", "V2", "V5", "III", "aVF", "V3", "V6"];
    const checkSlot = (raw, lead, row, column) => {
      const slot = object7(raw, "Source-label crop");
      if (slot.lead !== lead || slot.row !== row || slot.column !== column || !finiteArray(slot.box) || slot.box.length !== 4 || !slot.box.every(Number.isInteger)) invalid();
      const [left, top, right, bottom] = slot.box;
      validateCropBox({ left, top, right, bottom }, "Source-label crop", image);
    };
    grid.slots.forEach((slot, i) => checkSlot(slot, names[i], Math.floor(i / 4), i % 4));
    checkSlot(grid.rhythmSlot, "II", 3, 0);
    const anchors = grid.anchors;
    const allowed = names.filter((_, i) => i % 4 !== 0);
    if (new Set(anchors.map((anchor) => anchor.lead)).size !== anchors.length) invalid();
    for (const anchor of anchors) {
      if (!allowed.includes(String(anchor.lead)) || !unitFraction(anchor.confidence) || Number(anchor.confidence) < 0.65 || !nonnegativePhysicalValue(anchor.x) || !nonnegativePhysicalValue(anchor.y) || !positivePhysicalValue(anchor.width) || !positivePhysicalValue(anchor.height) || Number(anchor.x) + Number(anchor.width) > image.width || Number(anchor.y) >= image.height) invalid();
    }
    validateLocalLabelRecognition(grid, image);
    validateTiledLabelRecognition(grid, image);
  }
  validateLabelRecognition(
    value.leadLabelValidation,
    "Lead-label validation"
  );
  validateLabelRecognition(
    value.precordialLabelValidation,
    "Precordial-label validation"
  );
  validateLabelRecognition(
    value.limbLabelValidation,
    "Limb-label validation"
  );
  validateLabelRecognition(
    value.rhythmLeadValidation,
    "Rhythm-lead validation"
  );
  if (value.contentBox) validateCropBox(value.contentBox, "Layout content box", image);
  if (value.compoundPanels) {
    const panels = object7(value.compoundPanels, "Compound panels");
    if (!["side_by_side", "stacked"].includes(String(panels.orientation)) || !unitFraction(panels.confidence)) {
      throw new EvidenceContractError("invalid_compound_panels", "Layout detector returned invalid compound-panel metadata.");
    }
    validateCropBox(panels.first, "First compound panel", image);
    validateCropBox(panels.second, "Second compound panel", image);
  }
  let calibrationState = "unresolved";
  if (value.calibration !== void 0) {
    const calibration = object7(value.calibration, "Calibration");
    if (typeof calibration.detected !== "boolean" || typeof calibration.method !== "string" || !calibration.method || !unitFraction(calibration.confidence)) {
      throw new EvidenceContractError("invalid_calibration", "Layout detector returned invalid calibration evidence.");
    }
    for (const key of ["gridScaleMm", "gridScaleMmX", "gridScaleMmY", "gridSpacingXPixels", "gridSpacingYPixels", "paperSpeedMmPerSecond", "gainMmPerMv", "pixelsPerMmX", "pixelsPerMmY"]) {
      if (calibration[key] !== void 0 && calibration[key] !== null && !positivePhysicalValue(calibration[key])) {
        throw new EvidenceContractError("invalid_physical_scale", `Calibration ${key} must be finite and positive.`);
      }
    }
    if (calibration.rowPixelsPerMmX !== void 0 && (!Array.isArray(calibration.rowPixelsPerMmX) || !calibration.rowPixelsPerMmX.every(positivePhysicalValue))) {
      throw new EvidenceContractError("invalid_row_scales", "Calibration row scales must be finite and positive.");
    }
    if (calibration.horizontalScaleEvidence !== void 0) {
      const evidence = object7(calibration.horizontalScaleEvidence, "Horizontal scale evidence");
      const rows = calibration.rowPixelsPerMmX?.slice().sort((a, b) => a - b) ?? [];
      const center = rows.length ? (rows[Math.floor((rows.length - 1) / 2)] + rows[Math.floor(rows.length / 2)]) / 2 : NaN;
      const spread2 = rows.length ? (rows.at(-1) - rows[0]) / center : NaN;
      if (evidence.version !== 1 || evidence.method !== "consistent-row-grid-median-v1" || !positivePhysicalValue(evidence.priorPixelsPerMmX) || ![6, 12].includes(rows.length) || rows.some((value2) => value2 < 1 || value2 > 40) || evidence.rowCount !== rows.length || !nonnegativePhysicalValue(evidence.relativeRange) || Math.abs(Number(evidence.relativeRange) - spread2) > 1e-9 || spread2 > 0.02 || Math.abs(Number(calibration.pixelsPerMmX) - center) > 1e-9 || Math.abs(center - Number(evidence.priorPixelsPerMmX)) / Math.max(center, Number(evidence.priorPixelsPerMmX)) > 0.15 || calibration.detected !== true || Number(calibration.confidence) < 0.35 || ![1, 5].includes(Number(calibration.gridScaleMmX ?? calibration.gridScaleMm))) {
        throw new EvidenceContractError("invalid_horizontal_scale_evidence", "Horizontal scale must follow its consistent, calibrated row-grid evidence.");
      }
    }
    if (calibration.detected) {
      if (!["pixelsPerMmX", "pixelsPerMmY", "paperSpeedMmPerSecond", "gainMmPerMv"].every((key) => positivePhysicalValue(calibration[key])) || Number(calibration.confidence) <= 0 || calibration.gridScaleAmbiguous === true) {
        throw new EvidenceContractError("unsubstantiated_calibration", "Detected calibration lacks positive scales or has unresolved grid ambiguity.");
      }
      calibrationState = "inferred";
    } else if (calibration.gridScaleDetected === true) calibrationState = "inferred";
    validatePrintedCalibration(calibration);
    if (calibration.reconciliation && calibration.reconciliation.quantitativeBlocked) calibrationState = "unresolved";
  }
  value.evidenceStatus = { calibration: calibrationState, coordinateBounds: image ? "verified" : "unresolved" };
  return value;
}
function parseNativeExtractionReport(text, expectedLayout, expectedSourceIdentity) {
  const value = parseJsonObject(text, "Native grid extraction");
  const fidelity = object7(value.sourceFidelity, "Native source fidelity");
  if (value.layout !== expectedLayout || value.version !== void 0 && value.version !== 1 || !nonnegativePhysicalValue(value.layoutCost) || !positivePhysicalValue(value.effectiveSampleRateHz) || typeof fidelity.passed !== "boolean" || typeof fidelity.method !== "string" || !fidelity.leadMetrics || typeof fidelity.leadMetrics !== "object" || Array.isArray(fidelity.leadMetrics)) {
    throw new EvidenceContractError("invalid_native_fidelity", "Native grid extraction returned invalid fidelity metadata.");
  }
  if (!positivePhysicalValue(fidelity.pixelsPerMm)) throw new EvidenceContractError("invalid_physical_scale", "Native pixelsPerMm must be finite and positive.");
  validateSourceGridEvidence(fidelity, expectedSourceIdentity);
  if (fidelity.sourceTimingInference !== void 0 && fidelity.sourceTimingInference !== null) {
    const timing = object7(fidelity.sourceTimingInference, "Native source timing");
    if (timing.quantitativeCalibrationConfirmed !== void 0 && typeof timing.quantitativeCalibrationConfirmed !== "boolean") {
      throw new EvidenceContractError("invalid_timing_confirmation", "Source timing confirmation must be explicit boolean evidence.");
    }
    if (timing.quantitativeCalibrationConfirmed === true && (!positivePhysicalValue(timing.calibrationPixelsPerMmX) || !positivePhysicalValue(timing.calibrationPixelsPerMmY) || !unitFraction(timing.calibrationConfidence) || timing.calibrationConfidence <= 0 || typeof timing.quantitativeCalibrationMethod !== "string" || !timing.quantitativeCalibrationMethod)) {
      throw new EvidenceContractError("unsubstantiated_timing_confirmation", "Source timing confirmation lacks calibration evidence.");
    }
  }
  for (const key of ["layoutConfidence", "evidenceMedian", "evidenceP10", "minimumCoverage"]) {
    if (!unitFraction(fidelity[key])) throw new EvidenceContractError("invalid_fidelity_fraction", `Native ${key} must be in [0, 1].`);
  }
  const leads = object7(fidelity.leadMetrics, "Native lead metrics");
  if (!Object.keys(leads).length) throw new EvidenceContractError("missing_lead_metrics", "Native source fidelity has no lead metrics.");
  for (const [lead, raw] of Object.entries(leads)) {
    if (!ECG_LEADS.includes(lead)) throw new EvidenceContractError("invalid_lead_id", `Native source fidelity has an unknown lead: ${lead}.`);
    const metrics = object7(raw, `Native ${lead}`);
    for (const key of ["evidenceMedian", "evidenceP10", "coverage"]) {
      if (!unitFraction(metrics[key])) throw new EvidenceContractError("invalid_lead_metric", `Native ${lead} ${key} must be in [0, 1].`);
    }
    for (const key of ["maxNativeJumpPixels", "p95NativeJumpPixels", "sourceStartPixel", "sourceEndPixel"]) {
      if (!nonnegativePhysicalValue(metrics[key])) throw new EvidenceContractError("invalid_lead_metric", `Native ${lead} ${key} must be finite and nonnegative.`);
    }
    if (Number(metrics.sourceEndPixel) <= Number(metrics.sourceStartPixel) || Number(metrics.p95NativeJumpPixels) > Number(metrics.maxNativeJumpPixels)) {
      throw new EvidenceContractError("inconsistent_lead_metrics", `Native ${lead} has inconsistent source support or jump metrics.`);
    }
    for (const [key, count] of Object.entries(metrics)) {
      if (key.endsWith("Count") && (!Number.isSafeInteger(count) || Number(count) < 0)) throw new EvidenceContractError("invalid_metric_count", `Native ${lead} ${key} must be a nonnegative integer.`);
    }
  }
  return value;
}
function invalidLocalLabels() {
  throw new EvidenceContractError("invalid_source_label_grid", "Local source labels must retain their observed crop coordinates and strict grid evidence.");
}
function labelObject(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return invalidLocalLabels();
  return value;
}
function labelNumbers(value, count) {
  if (!Array.isArray(value) || value.length !== count || value.some((x) => typeof x !== "number" || !Number.isFinite(x))) return invalidLocalLabels();
  return value;
}
function labelArray(value) {
  if (!Array.isArray(value)) return invalidLocalLabels();
  return value;
}
function labelHash(value) {
  return typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
}
function labelEqual(a, b) {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}
function roundLabelPixel(x) {
  const floor = Math.floor(x), fraction = x - floor;
  return fraction > 0.5 || fraction === 0.5 && floor % 2 !== 0 ? floor + 1 : floor;
}
var labelNames = ["I", "aVR", "V1", "V4", "II", "aVL", "V2", "V5", "III", "aVF", "V3", "V6"];
function checkedLabelToken(value, width, height) {
  const token = labelObject(value);
  const [x, y, w, h] = labelNumbers([token.x, token.y, token.width, token.height], 4);
  if (!labelNames.includes(String(token.lead)) || !unitFraction(token.confidence) || token.confidence < 0.65 || !(0 <= x && x < x + w && x + w <= width && 0 <= y - h / 2 && y - h / 2 < y + h / 2 && y + h / 2 <= height)) return invalidLocalLabels();
  return token;
}
function sameLabelToken(a, b) {
  return a.lead === b.lead && a.confidence === b.confidence && a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;
}
function validateTiledLabelRecognition(grid, image) {
  if (grid.tiledRecognition === void 0) return;
  const proof = labelObject(grid.tiledRecognition);
  if (grid.localRecognition !== void 0 || proof.version !== 1 || proof.method !== "fixed-half-page-source-tiles-image-only-ocr-v1" || !labelHash(proof.sourceRasterSha256) || typeof proof.originalFailureReason !== "string" || !proof.originalFailureReason || proof.expectedNamesProvidedToRecognizer !== false || proof.strictGridRequired !== true || proof.truthUsed !== false) invalidLocalLabels();
  const observations = labelArray(proof.originalAnchors).map((t) => checkedLabelToken(t, image.width, image.height));
  const crops = labelArray(proof.crops);
  if (crops.length !== 9) invalidLocalLabels();
  crops.forEach((raw, i) => {
    const crop = labelObject(raw), row = Math.floor(i / 3), column = i % 3;
    const bounds = labelNumbers(crop.bounds, 4), [left, top, right, bottom] = bounds;
    const expected = [column * image.width / 4, row * image.height / 4, (column + 2) * image.width / 4, (row + 2) * image.height / 4].map(roundLabelPixel);
    if (crop.tileRow !== row || crop.tileColumn !== column || !labelEqual(bounds, expected) || !labelHash(crop.rasterSha256) || !(0 <= left && left < right && right <= image.width && 0 <= top && top < bottom && bottom <= image.height)) invalidLocalLabels();
    const local = labelArray(crop.localTokens).map((t) => checkedLabelToken(t, right - left, bottom - top));
    const translated = labelArray(crop.sourceTokens).map((t) => checkedLabelToken(t, image.width, image.height));
    if (local.length !== translated.length || local.some((t, i2) => !sameLabelToken({ ...t, x: t.x + left, y: t.y + top }, translated[i2]))) invalidLocalLabels();
    observations.push(...translated);
  });
  const selected2 = /* @__PURE__ */ new Map();
  for (const token of observations) {
    if (labelNames.indexOf(token.lead) % 4 === 0) continue;
    const prior = selected2.get(token.lead);
    if (prior && (Math.abs(token.x - prior.x) > image.width * 0.025 || Math.abs(token.y - prior.y) > image.height * 0.025)) invalidLocalLabels();
    if (!prior || token.confidence > prior.confidence) selected2.set(token.lead, token);
  }
  const anchors = [...selected2.values()], finalAnchors = labelArray(grid.anchors).map((t) => checkedLabelToken(t, image.width, image.height));
  const rowCounts = [0, 0, 0], columns = /* @__PURE__ */ new Set();
  for (const token of anchors) {
    const i = labelNames.indexOf(token.lead);
    rowCounts[Math.floor(i / 4)]++;
    columns.add(i % 4);
  }
  if (anchors.length < 6 || rowCounts.some((n) => n < 2) || columns.size !== 3 || finalAnchors.length !== anchors.length || anchors.some((t, i) => !sameLabelToken(t, finalAnchors[i]))) invalidLocalLabels();
  const x = labelNumbers(grid.xFit, 3), y = labelNumbers(grid.yFit, 3);
  const [spacing, columnSpacing, font, maxX, maxY] = labelNumbers([grid.rowSpacing, grid.columnSpacing, grid.fontHeight, grid.maximumXResidual, grid.maximumYResidual], 5);
  const predicted = (fit, row, column) => fit[0] + row * fit[1] + column * fit[2];
  const residual = (fit, key) => Math.max(...anchors.map((t) => {
    const i = labelNames.indexOf(t.lead);
    return Math.abs(predicted(fit, Math.floor(i / 4), i % 4) - t[key]);
  }));
  const heights = anchors.map((t) => t.height).sort((a, b) => a - b);
  if (spacing !== y[1] || columnSpacing !== x[2] || Math.abs(x[1]) >= columnSpacing * 0.06 || Math.abs(y[2]) >= spacing * 0.06 || maxX >= columnSpacing * 0.04 || maxY >= Math.max(font * 0.6, spacing * 0.04) || Math.abs(residual(x, "x") - maxX) > 1e-8 || Math.abs(residual(y, "y") - maxY) > 1e-8 || font !== (heights[Math.floor((heights.length - 1) / 2)] + heights[Math.floor(heights.length / 2)]) / 2) invalidLocalLabels();
  const slots = labelArray(grid.slots);
  if (slots.length !== 12) invalidLocalLabels();
  slots.forEach((raw, i) => {
    const px = predicted(x, Math.floor(i / 4), i % 4), py = predicted(y, Math.floor(i / 4), i % 4);
    if (!labelEqual(labelNumbers(labelObject(raw).box, 4), [px - font * 0.65, py - font * 0.6, px + font * 3.4, py + font * 0.6].map(roundLabelPixel))) invalidLocalLabels();
  });
  const rhythm = observations.filter((t) => t.lead === "II" && Math.abs(t.x - predicted(x, 3, 0)) < columnSpacing * 0.12 && Math.abs(t.y - predicted(y, 3, 0)) < spacing * 0.25);
  if (!rhythm.length) invalidLocalLabels();
  const anchor = rhythm.reduce((a, b) => b.confidence > a.confidence ? b : a);
  const rows = labelNumbers(grid.labelRowCenters, 4);
  if (rhythm.some((t) => Math.abs(t.y - anchor.y) > font) || rows[3] !== anchor.y || rows.slice(0, 3).some((v, i) => Math.abs(v - predicted(y, i, 1.5)) > 1e-8) || !labelEqual(
    labelNumbers(labelObject(grid.rhythmSlot).box, 4),
    [anchor.x - font * 0.65, anchor.y - font * 0.6, anchor.x + font * 3.4, anchor.y + font * 0.6].map(roundLabelPixel)
  )) invalidLocalLabels();
}
function validateLocalLabelRecognition(grid, image) {
  if (grid.localRecognition === void 0) return;
  const proof = labelObject(grid.localRecognition), fit = labelObject(proof.proposalFit);
  if (proof.version !== 1 || proof.method !== "sparse-source-proposal-image-only-local-ocr-v1" || !labelHash(proof.sourceRasterSha256) || typeof proof.originalFailureReason !== "string" || !proof.originalFailureReason || proof.expectedNamesProvidedToRecognizer !== false || proof.strictGridRequired !== true || proof.truthUsed !== false) invalidLocalLabels();
  const original = labelArray(proof.originalAnchors).map((t) => checkedLabelToken(t, image.width, image.height));
  const selected2 = /* @__PURE__ */ new Map();
  for (const token of original) {
    if (labelNames.indexOf(token.lead) % 4 === 0) continue;
    const prior = selected2.get(token.lead);
    if (prior && (Math.abs(token.x - prior.x) > image.width * 0.025 || Math.abs(token.y - prior.y) > image.height * 0.025)) invalidLocalLabels();
    if (!prior || token.confidence > prior.confidence) selected2.set(token.lead, token);
  }
  const anchors = [...selected2.values()], rowCounts = [0, 0, 0], columns = /* @__PURE__ */ new Set();
  for (const token of anchors) {
    const i = labelNames.indexOf(token.lead);
    rowCounts[Math.floor(i / 4)]++;
    columns.add(i % 4);
  }
  if (anchors.length < 6 || rowCounts.some((n) => n < 1) || columns.size < 2 || fit.rank !== 3 || !labelEqual(labelNumbers(fit.rowCounts, 3), rowCounts) || !labelEqual(labelNumbers(fit.columnsObserved, columns.size), [...columns].sort())) invalidLocalLabels();
  const x = labelNumbers(fit.xFit, 3), y = labelNumbers(fit.yFit, 3);
  const [spacing, columnSpacing, font, maxX, maxY] = labelNumbers([fit.rowSpacing, fit.columnSpacing, fit.fontHeight, fit.maximumXResidual, fit.maximumYResidual], 5);
  const check = labelObject(fit.numericChecks);
  const checks = {
    rowSpacing: 0.09 * image.height < spacing && spacing < 0.3 * image.height,
    columnSpacing: 0.12 * image.width < columnSpacing && columnSpacing < 0.3 * image.width,
    horizontalSkew: Math.abs(x[1]) < columnSpacing * 0.06,
    verticalSkew: Math.abs(y[2]) < spacing * 0.06,
    horizontalResidual: 0 <= maxX && maxX < columnSpacing * 0.04,
    verticalResidual: 0 <= maxY && maxY < Math.max(font * 0.6, spacing * 0.04),
    fontHeight: 0.02 * spacing < font && font < 0.18 * spacing
  };
  if (spacing !== y[1] || columnSpacing !== x[2] || Object.entries(checks).some(([k, v]) => !v || check[k] !== true)) invalidLocalLabels();
  const predicted = (fit2, row, column) => fit2[0] + row * fit2[1] + column * fit2[2];
  const residual = (fit2, key) => Math.max(...anchors.map((a) => {
    const i = labelNames.indexOf(a.lead);
    return Math.abs(predicted(fit2, Math.floor(i / 4), i % 4) - a[key]);
  }));
  if (Math.abs(residual(x, "x") - maxX) > 1e-8 || Math.abs(residual(y, "y") - maxY) > 1e-8) invalidLocalLabels();
  const heights = anchors.map((a) => a.height).sort((a, b) => a - b);
  if (font !== (heights[Math.floor((heights.length - 1) / 2)] + heights[Math.floor(heights.length / 2)]) / 2) invalidLocalLabels();
  const crops = labelArray(proof.crops), observations = [...original];
  if (crops.length !== 13) invalidLocalLabels();
  crops.forEach((raw, i) => {
    const crop = labelObject(raw), row = i === 12 ? 3 : Math.floor(i / 4), column = i === 12 ? 0 : i % 4;
    const box = labelNumbers(crop.bounds, 4), [left, top, right, bottom] = box;
    const px = predicted(x, row, column), py = predicted(y, row, column);
    const expected = [px - font * 0.65, py - font * 0.6, px + font * 3.4, py + font * 0.6].map(roundLabelPixel);
    if (crop.row !== row || crop.column !== column || crop.role !== (i === 12 ? "rhythm" : "panel") || !labelHash(crop.rasterSha256) || !labelEqual(box, expected) || !(0 <= left && left < right && right <= image.width && 0 <= top && top < bottom && bottom <= image.height)) invalidLocalLabels();
    const local = labelArray(crop.localTokens).map((t) => checkedLabelToken(t, right - left, bottom - top));
    const translated = labelArray(crop.sourceTokens).map((t) => checkedLabelToken(t, image.width, image.height));
    if (local.length !== translated.length || local.some((t, i2) => !sameLabelToken({ ...t, x: t.x + left, y: t.y + top }, translated[i2]))) invalidLocalLabels();
    observations.push(...translated);
  });
  const finalAnchors = labelArray(grid.anchors).map((t) => checkedLabelToken(t, image.width, image.height));
  for (const token of finalAnchors) {
    if (!observations.some((observed) => sameLabelToken(token, observed))) invalidLocalLabels();
  }
  const finalX = labelNumbers(grid.xFit, 3), finalY = labelNumbers(grid.yFit, 3);
  const [finalColumns, finalSpacing, finalFont] = labelNumbers([grid.columnSpacing, grid.rowSpacing, grid.fontHeight], 3);
  const rhythm = observations.filter((t) => t.lead === "II" && Math.abs(t.x - predicted(finalX, 3, 0)) < finalColumns * 0.12 && Math.abs(t.y - predicted(finalY, 3, 0)) < finalSpacing * 0.25);
  if (!rhythm.length) invalidLocalLabels();
  const anchor = rhythm.reduce((a, b) => b.confidence > a.confidence ? b : a);
  if (rhythm.some((t) => Math.abs(t.y - anchor.y) > finalFont) || !labelEqual(
    labelNumbers(labelObject(grid.rhythmSlot).box, 4),
    [anchor.x - finalFont * 0.65, anchor.y - finalFont * 0.6, anchor.x + finalFont * 3.4, anchor.y + finalFont * 0.6].map(roundLabelPixel)
  )) invalidLocalLabels();
}

// config/candidate-selector-calibration.v2.json
var candidate_selector_calibration_v2_default = {
  contextSelection: {
    standard_12x1: {
      annotation: {
        contextPriorMeanRmseUv: 83.045,
        enabled: false,
        layoutPriorMeanRmseUv: 83.045,
        meanImprovementUv: 0,
        validationCaseCount: 1
      },
      "degraded-raster": {
        contextPriorMeanRmseUv: 149.814,
        enabled: false,
        layoutPriorMeanRmseUv: 149.814,
        meanImprovementUv: 0,
        validationCaseCount: 3
      },
      geometry: {
        contextPriorMeanRmseUv: 116.821,
        enabled: false,
        layoutPriorMeanRmseUv: 99.307,
        meanImprovementUv: -17.514,
        validationCaseCount: 2
      }
    },
    standard_3x4: {
      annotation: {
        contextPriorMeanRmseUv: 24.811,
        enabled: false,
        layoutPriorMeanRmseUv: 24.493,
        meanImprovementUv: -0.319,
        validationCaseCount: 1
      },
      blur: {
        contextPriorMeanRmseUv: 43.401,
        enabled: false,
        layoutPriorMeanRmseUv: 50.904,
        meanImprovementUv: 7.503,
        validationCaseCount: 1
      },
      clean: {
        contextPriorMeanRmseUv: 242.695,
        enabled: false,
        layoutPriorMeanRmseUv: 115.377,
        meanImprovementUv: -127.318,
        validationCaseCount: 2
      },
      "degraded-raster": {
        contextPriorMeanRmseUv: 111.064,
        enabled: false,
        layoutPriorMeanRmseUv: 111.064,
        meanImprovementUv: 0,
        validationCaseCount: 3
      },
      geometry: {
        contextPriorMeanRmseUv: 44.11,
        enabled: false,
        layoutPriorMeanRmseUv: 71.01,
        meanImprovementUv: 26.9,
        validationCaseCount: 3
      }
    },
    standard_6x2: {
      blur: {
        contextPriorMeanRmseUv: 292.82,
        enabled: false,
        layoutPriorMeanRmseUv: 293.002,
        meanImprovementUv: 0.183,
        validationCaseCount: 3
      },
      clean: {
        contextPriorMeanRmseUv: 95.902,
        enabled: false,
        layoutPriorMeanRmseUv: 107.437,
        meanImprovementUv: 11.535,
        validationCaseCount: 1
      },
      geometry: {
        contextPriorMeanRmseUv: 131.695,
        enabled: false,
        layoutPriorMeanRmseUv: 130.736,
        meanImprovementUv: -0.959,
        validationCaseCount: 2
      }
    }
  },
  layouts: {
    standard_12x1: {
      candidates: {
        "annotation-masked": {
          caseCount: 1,
          medianRmseUv: 276.566,
          p75RmseUv: 276.566,
          riskRmseUv: 174.037,
          shrunkRmseUv: 151.953
        },
        "artifact-preprocessed-centroid-2200": {
          caseCount: 4,
          medianRmseUv: 176.576,
          p75RmseUv: 229.609,
          riskRmseUv: 169.666,
          shrunkRmseUv: 149.051
        },
        "centroid-2200": {
          caseCount: 1,
          medianRmseUv: 91.1,
          p75RmseUv: 91.1,
          riskRmseUv: 143.126,
          shrunkRmseUv: 121.042
        },
        "crop-lower-panel-path-2200": {
          caseCount: 1,
          medianRmseUv: 864.704,
          p75RmseUv: 864.704,
          riskRmseUv: 272.06,
          shrunkRmseUv: 249.976
        },
        "crop-upper-panel-centroid-1500": {
          caseCount: 1,
          medianRmseUv: 200.671,
          p75RmseUv: 200.671,
          riskRmseUv: 161.388,
          shrunkRmseUv: 139.304
        },
        default: {
          caseCount: 1,
          medianRmseUv: 276.566,
          p75RmseUv: 276.566,
          riskRmseUv: 174.037,
          shrunkRmseUv: 151.953
        },
        "geometry-standard-12x1-centroid-2200": {
          caseCount: 5,
          medianRmseUv: 46.658,
          p75RmseUv: 121.575,
          riskRmseUv: 109.459,
          shrunkRmseUv: 86.844
        },
        "geometry-standard-12x1-path-2200": {
          caseCount: 1,
          medianRmseUv: 32.489,
          p75RmseUv: 32.489,
          riskRmseUv: 133.358,
          shrunkRmseUv: 111.273
        },
        "ink-path-2200": {
          caseCount: 1,
          medianRmseUv: 32.489,
          p75RmseUv: 32.489,
          riskRmseUv: 133.358,
          shrunkRmseUv: 111.273
        },
        "label-thresh-001": {
          caseCount: 4,
          medianRmseUv: 106.011,
          p75RmseUv: 126.711,
          riskRmseUv: 134.711,
          shrunkRmseUv: 117.688
        },
        "label-thresh-002": {
          caseCount: 3,
          medianRmseUv: 130.574,
          p75RmseUv: 205.354,
          riskRmseUv: 151.933,
          shrunkRmseUv: 128.359
        },
        "label-thresh-005": {
          caseCount: 2,
          medianRmseUv: 240.936,
          p75RmseUv: 248.838,
          riskRmseUv: 179.069,
          shrunkRmseUv: 159.575
        },
        "morphology-2200": {
          caseCount: 1,
          medianRmseUv: 135.758,
          p75RmseUv: 135.758,
          riskRmseUv: 150.569,
          shrunkRmseUv: 128.485
        },
        "path-1500": {
          caseCount: 1,
          medianRmseUv: 526.648,
          p75RmseUv: 526.648,
          riskRmseUv: 215.718,
          shrunkRmseUv: 193.633
        },
        "preprocessed-native-grid-path": {
          caseCount: 4,
          medianRmseUv: 106.698,
          p75RmseUv: 136.265,
          riskRmseUv: 136.002,
          shrunkRmseUv: 117.993
        },
        "preprocessed-path-2200": {
          caseCount: 2,
          medianRmseUv: 117.415,
          p75RmseUv: 204.405,
          riskRmseUv: 149.426,
          shrunkRmseUv: 124.283
        },
        "twelve-row-native-grid-path": {
          caseCount: 5,
          medianRmseUv: 75.983,
          p75RmseUv: 127.03,
          riskRmseUv: 121.138,
          shrunkRmseUv: 101.507
        },
        "upscaled-centroid-2200": {
          caseCount: 1,
          medianRmseUv: 207.404,
          p75RmseUv: 207.404,
          riskRmseUv: 162.51,
          shrunkRmseUv: 140.426
        }
      },
      contexts: {
        annotation: {
          candidates: {
            "geometry-standard-12x1-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 121.575,
              p75RmseUv: 121.575,
              riskRmseUv: 128.045,
              shrunkRmseUv: 126.121
            },
            "label-thresh-001": {
              caseCount: 1,
              medianRmseUv: 72.362,
              p75RmseUv: 72.362,
              riskRmseUv: 119.843,
              shrunkRmseUv: 117.919
            },
            "label-thresh-002": {
              caseCount: 1,
              medianRmseUv: 205.354,
              p75RmseUv: 205.354,
              riskRmseUv: 142.008,
              shrunkRmseUv: 140.084
            },
            "preprocessed-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 136.265,
              p75RmseUv: 136.265,
              riskRmseUv: 130.493,
              shrunkRmseUv: 128.569
            },
            "twelve-row-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 127.03,
              p75RmseUv: 127.03,
              riskRmseUv: 128.954,
              shrunkRmseUv: 127.03
            }
          },
          families: {
            "geometry-constrained:probability-centroid:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 121.575,
              p75RmseUv: 121.575,
              riskRmseUv: 128.045,
              shrunkRmseUv: 126.121
            },
            "native-grid:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 127.03,
              p75RmseUv: 127.03,
              riskRmseUv: 128.954,
              shrunkRmseUv: 127.03
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 136.265,
              p75RmseUv: 136.265,
              riskRmseUv: 130.493,
              shrunkRmseUv: 128.569
            },
            "source-model:probability-centroid:original": {
              caseCount: 2,
              medianRmseUv: 138.858,
              p75RmseUv: 205.354,
              riskRmseUv: 136.808,
              shrunkRmseUv: 130.41
            }
          },
          referenceMedianRmseUv: 127.03,
          referenceRiskRmseUv: 129.339,
          scoreableCandidateCount: 5,
          selection: {
            contextPriorMeanRmseUv: 83.045,
            enabled: false,
            layoutPriorMeanRmseUv: 83.045,
            meanImprovementUv: 0,
            validationCaseCount: 1
          }
        },
        blur: {
          candidates: {
            "crop-upper-panel-centroid-1500": {
              caseCount: 1,
              medianRmseUv: 200.671,
              p75RmseUv: 200.671,
              riskRmseUv: 272.791,
              shrunkRmseUv: 206.282
            },
            "path-1500": {
              caseCount: 1,
              medianRmseUv: 526.648,
              p75RmseUv: 526.648,
              riskRmseUv: 327.121,
              shrunkRmseUv: 260.611
            },
            "upscaled-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 207.404,
              p75RmseUv: 207.404,
              riskRmseUv: 273.913,
              shrunkRmseUv: 207.404
            }
          },
          families: {
            "crop-proposal:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 200.671,
              p75RmseUv: 200.671,
              riskRmseUv: 272.791,
              shrunkRmseUv: 206.282
            },
            "source-model:dynamic-path:original": {
              caseCount: 1,
              medianRmseUv: 526.648,
              p75RmseUv: 526.648,
              riskRmseUv: 327.121,
              shrunkRmseUv: 260.611
            },
            "source-model:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 207.404,
              p75RmseUv: 207.404,
              riskRmseUv: 273.913,
              shrunkRmseUv: 207.404
            }
          },
          referenceMedianRmseUv: 207.404,
          referenceRiskRmseUv: 287.215,
          scoreableCandidateCount: 3
        },
        clean: {
          candidates: {
            "geometry-standard-12x1-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 36.201,
              p75RmseUv: 36.201,
              riskRmseUv: 50.037,
              shrunkRmseUv: 50.027
            },
            "preprocessed-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 52.838,
              p75RmseUv: 52.838,
              riskRmseUv: 52.809,
              shrunkRmseUv: 52.8
            },
            "preprocessed-path-2200": {
              caseCount: 1,
              medianRmseUv: 204.405,
              p75RmseUv: 204.405,
              riskRmseUv: 78.071,
              shrunkRmseUv: 78.061
            },
            "twelve-row-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 52.746,
              p75RmseUv: 52.746,
              riskRmseUv: 52.794,
              shrunkRmseUv: 52.784
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 204.405,
              p75RmseUv: 204.405,
              riskRmseUv: 78.071,
              shrunkRmseUv: 78.061
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 36.201,
              p75RmseUv: 36.201,
              riskRmseUv: 50.037,
              shrunkRmseUv: 50.027
            },
            "native-grid:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 52.746,
              p75RmseUv: 52.746,
              riskRmseUv: 52.794,
              shrunkRmseUv: 52.784
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 52.838,
              p75RmseUv: 52.838,
              riskRmseUv: 52.809,
              shrunkRmseUv: 52.8
            }
          },
          referenceMedianRmseUv: 52.792,
          referenceRiskRmseUv: 52.804,
          scoreableCandidateCount: 4
        },
        "degraded-raster": {
          candidates: {
            "geometry-standard-12x1-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 29.369,
              p75RmseUv: 29.369,
              riskRmseUv: 41.269,
              shrunkRmseUv: 31.969
            },
            "geometry-standard-12x1-path-2200": {
              caseCount: 1,
              medianRmseUv: 32.489,
              p75RmseUv: 32.489,
              riskRmseUv: 41.789,
              shrunkRmseUv: 32.489
            },
            "ink-path-2200": {
              caseCount: 1,
              medianRmseUv: 32.489,
              p75RmseUv: 32.489,
              riskRmseUv: 41.789,
              shrunkRmseUv: 32.489
            },
            "morphology-2200": {
              caseCount: 1,
              medianRmseUv: 135.758,
              p75RmseUv: 135.758,
              riskRmseUv: 59.001,
              shrunkRmseUv: 49.7
            },
            "preprocessed-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 77.13,
              p75RmseUv: 77.13,
              riskRmseUv: 49.229,
              shrunkRmseUv: 39.929
            },
            "preprocessed-path-2200": {
              caseCount: 1,
              medianRmseUv: 30.425,
              p75RmseUv: 30.425,
              riskRmseUv: 41.445,
              shrunkRmseUv: 32.145
            },
            "twelve-row-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 75.983,
              p75RmseUv: 75.983,
              riskRmseUv: 49.038,
              shrunkRmseUv: 39.738
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 30.425,
              p75RmseUv: 30.425,
              riskRmseUv: 41.445,
              shrunkRmseUv: 32.145
            },
            "geometry-constrained:dynamic-path:original": {
              caseCount: 1,
              medianRmseUv: 32.489,
              p75RmseUv: 32.489,
              riskRmseUv: 41.789,
              shrunkRmseUv: 32.489
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 29.369,
              p75RmseUv: 29.369,
              riskRmseUv: 41.269,
              shrunkRmseUv: 31.969
            },
            "native-grid:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 75.983,
              p75RmseUv: 75.983,
              riskRmseUv: 49.038,
              shrunkRmseUv: 39.738
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 77.13,
              p75RmseUv: 77.13,
              riskRmseUv: 49.229,
              shrunkRmseUv: 39.929
            },
            "source-model:dynamic-path:original": {
              caseCount: 2,
              medianRmseUv: 84.123,
              p75RmseUv: 135.758,
              riskRmseUv: 58.901,
              shrunkRmseUv: 47.242
            }
          },
          referenceMedianRmseUv: 32.489,
          referenceRiskRmseUv: 43.649,
          scoreableCandidateCount: 7,
          selection: {
            contextPriorMeanRmseUv: 149.814,
            enabled: false,
            layoutPriorMeanRmseUv: 149.814,
            meanImprovementUv: 0,
            validationCaseCount: 3
          }
        },
        geometry: {
          candidates: {
            "annotation-masked": {
              caseCount: 1,
              medianRmseUv: 276.566,
              p75RmseUv: 276.566,
              riskRmseUv: 219.11,
              shrunkRmseUv: 204.292
            },
            "artifact-preprocessed-centroid-2200": {
              caseCount: 4,
              medianRmseUv: 176.576,
              p75RmseUv: 229.609,
              riskRmseUv: 199.714,
              shrunkRmseUv: 183.944
            },
            "centroid-2200": {
              caseCount: 1,
              medianRmseUv: 91.1,
              p75RmseUv: 91.1,
              riskRmseUv: 188.199,
              shrunkRmseUv: 173.381
            },
            "crop-lower-panel-path-2200": {
              caseCount: 1,
              medianRmseUv: 864.704,
              p75RmseUv: 864.704,
              riskRmseUv: 317.133,
              shrunkRmseUv: 302.315
            },
            default: {
              caseCount: 1,
              medianRmseUv: 276.566,
              p75RmseUv: 276.566,
              riskRmseUv: 219.11,
              shrunkRmseUv: 204.292
            },
            "geometry-standard-12x1-centroid-2200": {
              caseCount: 2,
              medianRmseUv: 98.362,
              p75RmseUv: 150.066,
              riskRmseUv: 180.096,
              shrunkRmseUv: 163.702
            },
            "label-thresh-001": {
              caseCount: 3,
              medianRmseUv: 126.711,
              p75RmseUv: 330.906,
              riskRmseUv: 196.421,
              shrunkRmseUv: 166.165
            },
            "label-thresh-002": {
              caseCount: 2,
              medianRmseUv: 113.828,
              p75RmseUv: 130.574,
              riskRmseUv: 182.017,
              shrunkRmseUv: 168.121
            },
            "label-thresh-005": {
              caseCount: 2,
              medianRmseUv: 240.936,
              p75RmseUv: 248.838,
              riskRmseUv: 217.702,
              shrunkRmseUv: 204.437
            },
            "preprocessed-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 475.621,
              p75RmseUv: 475.621,
              riskRmseUv: 252.286,
              shrunkRmseUv: 237.468
            },
            "twelve-row-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 164.916,
              p75RmseUv: 255.153,
              riskRmseUv: 201.863,
              shrunkRmseUv: 182.717
            }
          },
          families: {
            "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
              caseCount: 4,
              medianRmseUv: 176.576,
              p75RmseUv: 229.609,
              riskRmseUv: 199.714,
              shrunkRmseUv: 183.944
            },
            "crop-proposal:dynamic-path:geometry-corrected": {
              caseCount: 1,
              medianRmseUv: 864.704,
              p75RmseUv: 864.704,
              riskRmseUv: 317.133,
              shrunkRmseUv: 302.315
            },
            "geometry-constrained:probability-centroid:geometry-corrected": {
              caseCount: 2,
              medianRmseUv: 98.362,
              p75RmseUv: 150.066,
              riskRmseUv: 180.096,
              shrunkRmseUv: 163.702
            },
            "native-grid:native-grid-path:geometry-corrected": {
              caseCount: 2,
              medianRmseUv: 164.916,
              p75RmseUv: 255.153,
              riskRmseUv: 201.863,
              shrunkRmseUv: 182.717
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 475.621,
              p75RmseUv: 475.621,
              riskRmseUv: 252.286,
              shrunkRmseUv: 237.468
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 276.566,
              p75RmseUv: 276.566,
              riskRmseUv: 219.11,
              shrunkRmseUv: 204.292
            },
            "source-model:probability-centroid:original": {
              caseCount: 9,
              medianRmseUv: 130.574,
              p75RmseUv: 248.838,
              riskRmseUv: 177.097,
              shrunkRmseUv: 151.74
            }
          },
          referenceMedianRmseUv: 189.838,
          referenceRiskRmseUv: 207.618,
          scoreableCandidateCount: 20,
          selection: {
            contextPriorMeanRmseUv: 116.821,
            enabled: false,
            layoutPriorMeanRmseUv: 99.307,
            meanImprovementUv: -17.514,
            validationCaseCount: 2
          }
        }
      },
      families: {
        "adaptive-preprocessed:dynamic-path:preprocessed": {
          caseCount: 2,
          medianRmseUv: 117.415,
          p75RmseUv: 204.405,
          riskRmseUv: 149.426,
          shrunkRmseUv: 124.283
        },
        "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
          caseCount: 4,
          medianRmseUv: 176.576,
          p75RmseUv: 229.609,
          riskRmseUv: 169.666,
          shrunkRmseUv: 149.051
        },
        "crop-proposal:dynamic-path:geometry-corrected": {
          caseCount: 1,
          medianRmseUv: 864.704,
          p75RmseUv: 864.704,
          riskRmseUv: 272.06,
          shrunkRmseUv: 249.976
        },
        "crop-proposal:probability-centroid:original": {
          caseCount: 1,
          medianRmseUv: 200.671,
          p75RmseUv: 200.671,
          riskRmseUv: 161.388,
          shrunkRmseUv: 139.304
        },
        "geometry-constrained:dynamic-path:original": {
          caseCount: 1,
          medianRmseUv: 32.489,
          p75RmseUv: 32.489,
          riskRmseUv: 133.358,
          shrunkRmseUv: 111.273
        },
        "geometry-constrained:probability-centroid:annotation-masked": {
          caseCount: 1,
          medianRmseUv: 121.575,
          p75RmseUv: 121.575,
          riskRmseUv: 148.205,
          shrunkRmseUv: 126.121
        },
        "geometry-constrained:probability-centroid:geometry-corrected": {
          caseCount: 2,
          medianRmseUv: 98.362,
          p75RmseUv: 150.066,
          riskRmseUv: 141.462,
          shrunkRmseUv: 118.839
        },
        "geometry-constrained:probability-centroid:original": {
          caseCount: 2,
          medianRmseUv: 32.785,
          p75RmseUv: 36.201,
          riskRmseUv: 119.277,
          shrunkRmseUv: 100.103
        },
        "native-grid:native-grid-path:geometry-corrected": {
          caseCount: 2,
          medianRmseUv: 164.916,
          p75RmseUv: 255.153,
          riskRmseUv: 163.23,
          shrunkRmseUv: 137.855
        },
        "native-grid:native-grid-path:original": {
          caseCount: 3,
          medianRmseUv: 75.983,
          p75RmseUv: 127.03,
          riskRmseUv: 129.237,
          shrunkRmseUv: 107.888
        },
        "native-grid:native-grid-path:preprocessed": {
          caseCount: 4,
          medianRmseUv: 106.698,
          p75RmseUv: 136.265,
          riskRmseUv: 136.002,
          shrunkRmseUv: 117.993
        },
        "source-model:dynamic-path:original": {
          caseCount: 3,
          medianRmseUv: 135.758,
          p75RmseUv: 526.648,
          riskRmseUv: 183.512,
          shrunkRmseUv: 130.303
        },
        "source-model:probability-centroid:annotation-masked": {
          caseCount: 1,
          medianRmseUv: 276.566,
          p75RmseUv: 276.566,
          riskRmseUv: 174.037,
          shrunkRmseUv: 151.953
        },
        "source-model:probability-centroid:original": {
          caseCount: 12,
          medianRmseUv: 167.964,
          p75RmseUv: 233.035,
          riskRmseUv: 175.202,
          shrunkRmseUv: 155.925
        }
      },
      referenceMedianRmseUv: 127.03,
      referenceRiskRmseUv: 153.532,
      scoreableCandidateCount: 39
    },
    standard_3x4: {
      candidates: {
        "annotation-masked": {
          caseCount: 21,
          medianRmseUv: 88.084,
          p75RmseUv: 205.616,
          riskRmseUv: 118.859,
          shrunkRmseUv: 90.351
        },
        "artifact-preprocessed-centroid-2200": {
          caseCount: 7,
          medianRmseUv: 46.483,
          p75RmseUv: 71.227,
          riskRmseUv: 82.683,
          shrunkRmseUv: 68.728
        },
        "artifact-preprocessed-path-2200": {
          caseCount: 4,
          medianRmseUv: 94.389,
          p75RmseUv: 138.642,
          riskRmseUv: 116.147,
          shrunkRmseUv: 97.434
        },
        "centroid-2200": {
          caseCount: 17,
          medianRmseUv: 86.803,
          p75RmseUv: 162.925,
          riskRmseUv: 110.122,
          shrunkRmseUv: 89.773
        },
        default: {
          caseCount: 21,
          medianRmseUv: 88.084,
          p75RmseUv: 199.197,
          riskRmseUv: 117.563,
          shrunkRmseUv: 90.351
        },
        "geometry-standard-3x4-centroid-1500": {
          caseCount: 8,
          medianRmseUv: 47.703,
          p75RmseUv: 65.446,
          riskRmseUv: 80.048,
          shrunkRmseUv: 67.767
        },
        "geometry-standard-3x4-path-2200": {
          caseCount: 5,
          medianRmseUv: 211.52,
          p75RmseUv: 234.587,
          riskRmseUv: 170.994,
          shrunkRmseUv: 155.695
        },
        "ink-path-2200": {
          caseCount: 18,
          medianRmseUv: 140.069,
          p75RmseUv: 234.587,
          riskRmseUv: 155.221,
          shrunkRmseUv: 131.33
        },
        "label-thresh-001": {
          caseCount: 24,
          medianRmseUv: 67.237,
          p75RmseUv: 126.904,
          riskRmseUv: 89.49,
          shrunkRmseUv: 72.863
        },
        "label-thresh-002": {
          caseCount: 24,
          medianRmseUv: 61.306,
          p75RmseUv: 148.693,
          riskRmseUv: 90.316,
          shrunkRmseUv: 67.955
        },
        "label-thresh-005": {
          caseCount: 23,
          medianRmseUv: 60.386,
          p75RmseUv: 198.883,
          riskRmseUv: 100.312,
          shrunkRmseUv: 67.437
        },
        "lead-fusion": {
          caseCount: 1,
          medianRmseUv: 24.935,
          p75RmseUv: 24.935,
          riskRmseUv: 108.074,
          shrunkRmseUv: 87.381
        },
        "morphology-2200": {
          caseCount: 19,
          medianRmseUv: 139.3,
          p75RmseUv: 294.337,
          riskRmseUv: 166.943,
          shrunkRmseUv: 131.086
        },
        "path-1500": {
          caseCount: 17,
          medianRmseUv: 233.962,
          p75RmseUv: 294.337,
          riskRmseUv: 220.794,
          shrunkRmseUv: 203.487
        },
        "peer-gap-repair": {
          caseCount: 3,
          medianRmseUv: 51.897,
          p75RmseUv: 195.322,
          riskRmseUv: 110.846,
          shrunkRmseUv: 81.88
        },
        "preprocessed-native-grid-path": {
          caseCount: 18,
          medianRmseUv: 173.934,
          p75RmseUv: 219.582,
          riskRmseUv: 172.162,
          shrunkRmseUv: 157.833
        },
        "preprocessed-path-2200": {
          caseCount: 17,
          medianRmseUv: 53.202,
          p75RmseUv: 143.707,
          riskRmseUv: 86.936,
          shrunkRmseUv: 63.809
        },
        "three-by-four-native-grid-path": {
          caseCount: 14,
          medianRmseUv: 189.005,
          p75RmseUv: 251.245,
          riskRmseUv: 183.548,
          shrunkRmseUv: 165.548
        },
        "three-by-four-rhythm-native-grid-path": {
          caseCount: 7,
          medianRmseUv: 155.282,
          p75RmseUv: 179.982,
          riskRmseUv: 146.143,
          shrunkRmseUv: 132.194
        },
        "upscaled-centroid-2200": {
          caseCount: 10,
          medianRmseUv: 50.475,
          p75RmseUv: 63.424,
          riskRmseUv: 77.376,
          shrunkRmseUv: 66.94
        }
      },
      contexts: {
        annotation: {
          candidates: {
            "annotation-masked": {
              caseCount: 4,
              medianRmseUv: 56.868,
              p75RmseUv: 65.446,
              riskRmseUv: 94.929,
              shrunkRmseUv: 78.485
            },
            "centroid-2200": {
              caseCount: 1,
              medianRmseUv: 50.358,
              p75RmseUv: 50.358,
              riskRmseUv: 111.445,
              shrunkRmseUv: 88.208
            },
            default: {
              caseCount: 4,
              medianRmseUv: 57.802,
              p75RmseUv: 65.309,
              riskRmseUv: 95.225,
              shrunkRmseUv: 78.9
            },
            "geometry-standard-3x4-centroid-1500": {
              caseCount: 3,
              medianRmseUv: 48.29,
              p75RmseUv: 65.446,
              riskRmseUv: 97.006,
              shrunkRmseUv: 77.97
            },
            "geometry-standard-3x4-path-2200": {
              caseCount: 2,
              medianRmseUv: 283.123,
              p75RmseUv: 331.66,
              riskRmseUv: 172.69,
              shrunkRmseUv: 149.305
            },
            "ink-path-2200": {
              caseCount: 2,
              medianRmseUv: 283.123,
              p75RmseUv: 331.66,
              riskRmseUv: 172.69,
              shrunkRmseUv: 149.305
            },
            "label-thresh-001": {
              caseCount: 4,
              medianRmseUv: 59.334,
              p75RmseUv: 62.887,
              riskRmseUv: 95.467,
              shrunkRmseUv: 79.581
            },
            "label-thresh-002": {
              caseCount: 4,
              medianRmseUv: 59.086,
              p75RmseUv: 63.286,
              riskRmseUv: 95.428,
              shrunkRmseUv: 79.47
            },
            "label-thresh-005": {
              caseCount: 4,
              medianRmseUv: 56.175,
              p75RmseUv: 60.386,
              riskRmseUv: 94.136,
              shrunkRmseUv: 78.177
            },
            "morphology-2200": {
              caseCount: 1,
              medianRmseUv: 239.909,
              p75RmseUv: 239.909,
              riskRmseUv: 143.037,
              shrunkRmseUv: 119.8
            },
            "path-1500": {
              caseCount: 1,
              medianRmseUv: 239.909,
              p75RmseUv: 239.909,
              riskRmseUv: 143.037,
              shrunkRmseUv: 119.8
            },
            "peer-gap-repair": {
              caseCount: 2,
              medianRmseUv: 120.968,
              p75RmseUv: 195.322,
              riskRmseUv: 128.204,
              shrunkRmseUv: 102.975
            },
            "preprocessed-native-grid-path": {
              caseCount: 4,
              medianRmseUv: 162.483,
              p75RmseUv: 219.532,
              riskRmseUv: 147.255,
              shrunkRmseUv: 125.425
            },
            "preprocessed-path-2200": {
              caseCount: 3,
              medianRmseUv: 143.707,
              p75RmseUv: 270.786,
              riskRmseUv: 143.093,
              shrunkRmseUv: 113.751
            },
            "three-by-four-native-grid-path": {
              caseCount: 3,
              medianRmseUv: 104.483,
              p75RmseUv: 277.822,
              riskRmseUv: 132.721,
              shrunkRmseUv: 99.042
            },
            "three-by-four-rhythm-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 219.651,
              p75RmseUv: 219.651,
              riskRmseUv: 139.661,
              shrunkRmseUv: 116.424
            },
            "upscaled-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 43.465,
              p75RmseUv: 43.465,
              riskRmseUv: 110.296,
              shrunkRmseUv: 87.059
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 3,
              medianRmseUv: 143.707,
              p75RmseUv: 270.786,
              riskRmseUv: 143.093,
              shrunkRmseUv: 113.751
            },
            "geometry-constrained:dynamic-path:annotation-masked": {
              caseCount: 2,
              medianRmseUv: 283.123,
              p75RmseUv: 331.66,
              riskRmseUv: 172.69,
              shrunkRmseUv: 149.305
            },
            "geometry-constrained:probability-centroid:annotation-masked": {
              caseCount: 3,
              medianRmseUv: 48.29,
              p75RmseUv: 65.446,
              riskRmseUv: 97.006,
              shrunkRmseUv: 77.97
            },
            "native-grid:native-grid-path:annotation-masked": {
              caseCount: 4,
              medianRmseUv: 162.067,
              p75RmseUv: 219.651,
              riskRmseUv: 147.129,
              shrunkRmseUv: 125.24
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 4,
              medianRmseUv: 162.483,
              p75RmseUv: 219.532,
              riskRmseUv: 147.255,
              shrunkRmseUv: 125.425
            },
            "peer-gap-repair:probability-centroid:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 46.614,
              p75RmseUv: 46.614,
              riskRmseUv: 110.821,
              shrunkRmseUv: 87.584
            },
            "peer-gap-repair:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 195.322,
              p75RmseUv: 195.322,
              riskRmseUv: 135.606,
              shrunkRmseUv: 112.369
            },
            "source-model:dynamic-path:annotation-masked": {
              caseCount: 4,
              medianRmseUv: 239.909,
              p75RmseUv: 239.909,
              riskRmseUv: 175.328,
              shrunkRmseUv: 159.836
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 6,
              medianRmseUv: 49.324,
              p75RmseUv: 65.446,
              riskRmseUv: 85.313,
              shrunkRmseUv: 70.439
            },
            "source-model:probability-centroid:original": {
              caseCount: 16,
              medianRmseUv: 58.083,
              p75RmseUv: 65.309,
              riskRmseUv: 75.074,
              shrunkRmseUv: 67.058
            }
          },
          referenceMedianRmseUv: 95.778,
          referenceRiskRmseUv: 123.662,
          scoreableCandidateCount: 44,
          selection: {
            contextPriorMeanRmseUv: 24.811,
            enabled: false,
            layoutPriorMeanRmseUv: 24.493,
            meanImprovementUv: -0.319,
            validationCaseCount: 1
          }
        },
        blur: {
          candidates: {
            "centroid-2200": {
              caseCount: 1,
              medianRmseUv: 90.435,
              p75RmseUv: 90.435,
              riskRmseUv: 78.381,
              shrunkRmseUv: 76.29
            },
            "ink-path-2200": {
              caseCount: 1,
              medianRmseUv: 59.198,
              p75RmseUv: 59.198,
              riskRmseUv: 73.175,
              shrunkRmseUv: 71.083
            },
            "morphology-2200": {
              caseCount: 1,
              medianRmseUv: 83.498,
              p75RmseUv: 83.498,
              riskRmseUv: 77.225,
              shrunkRmseUv: 75.133
            },
            "upscaled-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 63.424,
              p75RmseUv: 63.424,
              riskRmseUv: 73.879,
              shrunkRmseUv: 71.788
            }
          },
          families: {
            "source-model:dynamic-path:original": {
              caseCount: 2,
              medianRmseUv: 71.348,
              p75RmseUv: 83.498,
              riskRmseUv: 75.517,
              shrunkRmseUv: 72.857
            },
            "source-model:probability-centroid:original": {
              caseCount: 2,
              medianRmseUv: 76.929,
              p75RmseUv: 90.435,
              riskRmseUv: 77.209,
              shrunkRmseUv: 74.452
            }
          },
          referenceMedianRmseUv: 73.461,
          referenceRiskRmseUv: 75.97,
          scoreableCandidateCount: 4,
          selection: {
            contextPriorMeanRmseUv: 43.401,
            enabled: false,
            layoutPriorMeanRmseUv: 50.904,
            meanImprovementUv: 7.503,
            validationCaseCount: 1
          }
        },
        clean: {
          candidates: {
            "annotation-masked": {
              caseCount: 2,
              medianRmseUv: 121.844,
              p75RmseUv: 220.472,
              riskRmseUv: 200.258,
              shrunkRmseUv: 192.177
            },
            "centroid-2200": {
              caseCount: 1,
              medianRmseUv: 404.236,
              p75RmseUv: 404.236,
              riskRmseUv: 252.174,
              shrunkRmseUv: 250.965
            },
            default: {
              caseCount: 2,
              medianRmseUv: 121.844,
              p75RmseUv: 220.472,
              riskRmseUv: 200.258,
              shrunkRmseUv: 192.177
            },
            "geometry-standard-3x4-centroid-1500": {
              caseCount: 2,
              medianRmseUv: 121.844,
              p75RmseUv: 220.472,
              riskRmseUv: 200.258,
              shrunkRmseUv: 192.177
            },
            "geometry-standard-3x4-path-2200": {
              caseCount: 1,
              medianRmseUv: 21.02,
              p75RmseUv: 21.02,
              riskRmseUv: 188.304,
              shrunkRmseUv: 187.095
            },
            "ink-path-2200": {
              caseCount: 2,
              medianRmseUv: 185.201,
              p75RmseUv: 349.381,
              riskRmseUv: 223.043,
              shrunkRmseUv: 210.279
            },
            "label-thresh-001": {
              caseCount: 3,
              medianRmseUv: 220.405,
              p75RmseUv: 362.432,
              riskRmseUv: 234.568,
              shrunkRmseUv: 220.346
            },
            "label-thresh-002": {
              caseCount: 3,
              medianRmseUv: 223.511,
              p75RmseUv: 379.948,
              riskRmseUv: 237.083,
              shrunkRmseUv: 221.51
            },
            "label-thresh-005": {
              caseCount: 3,
              medianRmseUv: 220.972,
              p75RmseUv: 373.041,
              riskRmseUv: 235.722,
              shrunkRmseUv: 220.559
            },
            "morphology-2200": {
              caseCount: 3,
              medianRmseUv: 226.115,
              p75RmseUv: 715.104,
              riskRmseUv: 269.237,
              shrunkRmseUv: 222.487
            },
            "path-1500": {
              caseCount: 3,
              medianRmseUv: 226.115,
              p75RmseUv: 384.906,
              riskRmseUv: 238.281,
              shrunkRmseUv: 222.487
            },
            "preprocessed-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 161.739,
              p75RmseUv: 219.582,
              riskRmseUv: 208.744,
              shrunkRmseUv: 203.576
            },
            "preprocessed-path-2200": {
              caseCount: 1,
              medianRmseUv: 22.864,
              p75RmseUv: 22.864,
              riskRmseUv: 188.612,
              shrunkRmseUv: 187.403
            },
            "three-by-four-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 162.17,
              p75RmseUv: 220.31,
              riskRmseUv: 208.888,
              shrunkRmseUv: 203.699
            },
            "upscaled-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 140.015,
              p75RmseUv: 140.015,
              riskRmseUv: 208.137,
              shrunkRmseUv: 206.928
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 22.864,
              p75RmseUv: 22.864,
              riskRmseUv: 188.612,
              shrunkRmseUv: 187.403
            },
            "geometry-constrained:dynamic-path:original": {
              caseCount: 1,
              medianRmseUv: 21.02,
              p75RmseUv: 21.02,
              riskRmseUv: 188.304,
              shrunkRmseUv: 187.095
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 2,
              medianRmseUv: 121.844,
              p75RmseUv: 220.472,
              riskRmseUv: 200.258,
              shrunkRmseUv: 192.177
            },
            "native-grid:native-grid-path:original": {
              caseCount: 2,
              medianRmseUv: 162.17,
              p75RmseUv: 220.31,
              riskRmseUv: 208.888,
              shrunkRmseUv: 203.699
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 2,
              medianRmseUv: 161.739,
              p75RmseUv: 219.582,
              riskRmseUv: 208.744,
              shrunkRmseUv: 203.576
            },
            "source-model:dynamic-path:original": {
              caseCount: 8,
              medianRmseUv: 226.115,
              p75RmseUv: 349.381,
              riskRmseUv: 243.404,
              shrunkRmseUv: 223.882
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 2,
              medianRmseUv: 121.844,
              p75RmseUv: 220.472,
              riskRmseUv: 200.258,
              shrunkRmseUv: 192.177
            },
            "source-model:probability-centroid:original": {
              caseCount: 13,
              medianRmseUv: 220.472,
              p75RmseUv: 362.432,
              riskRmseUv: 246.462,
              shrunkRmseUv: 220.427
            }
          },
          referenceMedianRmseUv: 220.31,
          referenceRiskRmseUv: 221.761,
          scoreableCandidateCount: 31,
          selection: {
            contextPriorMeanRmseUv: 242.695,
            enabled: false,
            layoutPriorMeanRmseUv: 115.377,
            meanImprovementUv: -127.318,
            validationCaseCount: 2
          }
        },
        "degraded-raster": {
          candidates: {
            "annotation-masked": {
              caseCount: 10,
              medianRmseUv: 106.44,
              p75RmseUv: 205.616,
              riskRmseUv: 126.112,
              shrunkRmseUv: 101.291
            },
            "centroid-2200": {
              caseCount: 8,
              medianRmseUv: 96.279,
              p75RmseUv: 184.843,
              riskRmseUv: 117.438,
              shrunkRmseUv: 94.246
            },
            default: {
              caseCount: 10,
              medianRmseUv: 106.44,
              p75RmseUv: 205.616,
              riskRmseUv: 126.112,
              shrunkRmseUv: 101.291
            },
            "geometry-standard-3x4-centroid-1500": {
              caseCount: 3,
              medianRmseUv: 47.115,
              p75RmseUv: 126.076,
              riskRmseUv: 97.488,
              shrunkRmseUv: 74.539
            },
            "geometry-standard-3x4-path-2200": {
              caseCount: 2,
              medianRmseUv: 122.071,
              p75RmseUv: 211.52,
              riskRmseUv: 124.029,
              shrunkRmseUv: 99.873
            },
            "ink-path-2200": {
              caseCount: 7,
              medianRmseUv: 142.624,
              p75RmseUv: 211.52,
              riskRmseUv: 141.523,
              shrunkRmseUv: 121.111
            },
            "label-thresh-001": {
              caseCount: 10,
              medianRmseUv: 66.851,
              p75RmseUv: 106.269,
              riskRmseUv: 89.76,
              shrunkRmseUv: 74.899
            },
            "label-thresh-002": {
              caseCount: 10,
              medianRmseUv: 58.51,
              p75RmseUv: 126.567,
              riskRmseUv: 88.972,
              shrunkRmseUv: 69.338
            },
            "label-thresh-005": {
              caseCount: 9,
              medianRmseUv: 59.387,
              p75RmseUv: 188.944,
              riskRmseUv: 100.381,
              shrunkRmseUv: 70.675
            },
            "lead-fusion": {
              caseCount: 1,
              medianRmseUv: 24.935,
              p75RmseUv: 24.935,
              riskRmseUv: 100.712,
              shrunkRmseUv: 79.984
            },
            "morphology-2200": {
              caseCount: 8,
              medianRmseUv: 195.027,
              p75RmseUv: 294.337,
              riskRmseUv: 179.86,
              shrunkRmseUv: 155.014
            },
            "path-1500": {
              caseCount: 8,
              medianRmseUv: 253.783,
              p75RmseUv: 294.337,
              riskRmseUv: 206.978,
              shrunkRmseUv: 191.172
            },
            "peer-gap-repair": {
              caseCount: 1,
              medianRmseUv: 51.897,
              p75RmseUv: 51.897,
              riskRmseUv: 105.206,
              shrunkRmseUv: 84.477
            },
            "preprocessed-native-grid-path": {
              caseCount: 10,
              medianRmseUv: 161.415,
              p75RmseUv: 191.197,
              riskRmseUv: 151.196,
              shrunkRmseUv: 137.941
            },
            "preprocessed-path-2200": {
              caseCount: 7,
              medianRmseUv: 127.684,
              p75RmseUv: 189.483,
              riskRmseUv: 131.773,
              shrunkRmseUv: 112.396
            },
            "three-by-four-native-grid-path": {
              caseCount: 6,
              medianRmseUv: 165.077,
              p75RmseUv: 251.245,
              riskRmseUv: 154.459,
              shrunkRmseUv: 131.402
            },
            "three-by-four-rhythm-native-grid-path": {
              caseCount: 4,
              medianRmseUv: 161.132,
              p75RmseUv: 166.981,
              riskRmseUv: 136.635,
              shrunkRmseUv: 122.166
            },
            "upscaled-centroid-2200": {
              caseCount: 7,
              medianRmseUv: 49.251,
              p75RmseUv: 53.146,
              riskRmseUv: 77.576,
              shrunkRmseUv: 66.644
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 7,
              medianRmseUv: 127.684,
              p75RmseUv: 189.483,
              riskRmseUv: 131.773,
              shrunkRmseUv: 112.396
            },
            "geometry-constrained:dynamic-path:original": {
              caseCount: 2,
              medianRmseUv: 122.071,
              p75RmseUv: 211.52,
              riskRmseUv: 124.029,
              shrunkRmseUv: 99.873
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 3,
              medianRmseUv: 47.115,
              p75RmseUv: 126.076,
              riskRmseUv: 97.488,
              shrunkRmseUv: 74.539
            },
            "lead-fusion:dynamic-path:original": {
              caseCount: 1,
              medianRmseUv: 24.935,
              p75RmseUv: 24.935,
              riskRmseUv: 100.712,
              shrunkRmseUv: 79.984
            },
            "native-grid:native-grid-path:original": {
              caseCount: 10,
              medianRmseUv: 161.132,
              p75RmseUv: 190.491,
              riskRmseUv: 150.937,
              shrunkRmseUv: 137.752
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 10,
              medianRmseUv: 161.415,
              p75RmseUv: 191.197,
              riskRmseUv: 151.196,
              shrunkRmseUv: 137.941
            },
            "peer-gap-repair:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 51.897,
              p75RmseUv: 51.897,
              riskRmseUv: 105.206,
              shrunkRmseUv: 84.477
            },
            "source-model:dynamic-path:original": {
              caseCount: 23,
              medianRmseUv: 194.62,
              p75RmseUv: 294.337,
              riskRmseUv: 201.035,
              shrunkRmseUv: 176.115
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 10,
              medianRmseUv: 106.44,
              p75RmseUv: 205.616,
              riskRmseUv: 126.112,
              shrunkRmseUv: 101.291
            },
            "source-model:probability-centroid:original": {
              caseCount: 54,
              medianRmseUv: 59.356,
              p75RmseUv: 126.904,
              riskRmseUv: 79.601,
              shrunkRmseUv: 62.038
            }
          },
          referenceMedianRmseUv: 90.993,
          referenceRiskRmseUv: 115.868,
          scoreableCandidateCount: 121,
          selection: {
            contextPriorMeanRmseUv: 111.064,
            enabled: false,
            layoutPriorMeanRmseUv: 111.064,
            meanImprovementUv: 0,
            validationCaseCount: 3
          }
        },
        geometry: {
          candidates: {
            "annotation-masked": {
              caseCount: 5,
              medianRmseUv: 162.925,
              p75RmseUv: 199.197,
              riskRmseUv: 140.393,
              shrunkRmseUv: 125.644
            },
            "artifact-preprocessed-centroid-2200": {
              caseCount: 7,
              medianRmseUv: 46.483,
              p75RmseUv: 71.227,
              riskRmseUv: 76.054,
              shrunkRmseUv: 63.933
            },
            "artifact-preprocessed-path-2200": {
              caseCount: 4,
              medianRmseUv: 94.389,
              p75RmseUv: 138.642,
              riskRmseUv: 107.309,
              shrunkRmseUv: 91.042
            },
            "centroid-2200": {
              caseCount: 6,
              medianRmseUv: 72.81,
              p75RmseUv: 104.337,
              riskRmseUv: 93.465,
              shrunkRmseUv: 79.88
            },
            default: {
              caseCount: 5,
              medianRmseUv: 162.925,
              p75RmseUv: 199.197,
              riskRmseUv: 140.393,
              shrunkRmseUv: 125.644
            },
            "ink-path-2200": {
              caseCount: 6,
              medianRmseUv: 95.417,
              p75RmseUv: 188.266,
              riskRmseUv: 114.159,
              shrunkRmseUv: 92.211
            },
            "label-thresh-001": {
              caseCount: 7,
              medianRmseUv: 71.587,
              p75RmseUv: 151.788,
              riskRmseUv: 98.786,
              shrunkRmseUv: 78.577
            },
            "label-thresh-002": {
              caseCount: 7,
              medianRmseUv: 86.567,
              p75RmseUv: 148.693,
              riskRmseUv: 104.888,
              shrunkRmseUv: 87.316
            },
            "label-thresh-005": {
              caseCount: 7,
              medianRmseUv: 111.922,
              p75RmseUv: 198.883,
              riskRmseUv: 123.3,
              shrunkRmseUv: 102.106
            },
            "morphology-2200": {
              caseCount: 6,
              medianRmseUv: 124.497,
              p75RmseUv: 170.085,
              riskRmseUv: 123.576,
              shrunkRmseUv: 108.073
            },
            "path-1500": {
              caseCount: 5,
              medianRmseUv: 170.085,
              p75RmseUv: 265.366,
              riskRmseUv: 151.35,
              shrunkRmseUv: 129.224
            },
            "preprocessed-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 255.588,
              p75RmseUv: 316.461,
              riskRmseUv: 155.083,
              shrunkRmseUv: 136.142
            },
            "preprocessed-path-2200": {
              caseCount: 6,
              medianRmseUv: 44.073,
              p75RmseUv: 53.202,
              riskRmseUv: 74.737,
              shrunkRmseUv: 64.205
            },
            "three-by-four-native-grid-path": {
              caseCount: 3,
              medianRmseUv: 238.225,
              p75RmseUv: 353.096,
              riskRmseUv: 168.1,
              shrunkRmseUv: 144.562
            },
            "three-by-four-rhythm-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 129.466,
              p75RmseUv: 138.702,
              riskRmseUv: 115.36,
              shrunkRmseUv: 100.107
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:artifact-preprocessed": {
              caseCount: 4,
              medianRmseUv: 94.389,
              p75RmseUv: 138.642,
              riskRmseUv: 107.309,
              shrunkRmseUv: 91.042
            },
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 6,
              medianRmseUv: 44.073,
              p75RmseUv: 53.202,
              riskRmseUv: 74.737,
              shrunkRmseUv: 64.205
            },
            "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
              caseCount: 7,
              medianRmseUv: 46.483,
              p75RmseUv: 71.227,
              riskRmseUv: 76.054,
              shrunkRmseUv: 63.933
            },
            "native-grid:native-grid-path:geometry-corrected": {
              caseCount: 4,
              medianRmseUv: 188.464,
              p75RmseUv: 238.225,
              riskRmseUv: 149.732,
              shrunkRmseUv: 132.852
            },
            "native-grid:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 187.519,
              p75RmseUv: 187.519,
              riskRmseUv: 121.915,
              shrunkRmseUv: 104.889
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 2,
              medianRmseUv: 255.588,
              p75RmseUv: 316.461,
              riskRmseUv: 155.083,
              shrunkRmseUv: 136.142
            },
            "source-model:dynamic-path:original": {
              caseCount: 17,
              medianRmseUv: 137.514,
              p75RmseUv: 188.266,
              riskRmseUv: 140.791,
              shrunkRmseUv: 126.344
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 5,
              medianRmseUv: 162.925,
              p75RmseUv: 199.197,
              riskRmseUv: 140.393,
              shrunkRmseUv: 125.644
            },
            "source-model:probability-centroid:original": {
              caseCount: 32,
              medianRmseUv: 87.326,
              p75RmseUv: 151.788,
              riskRmseUv: 104.165,
              shrunkRmseUv: 87.466
            }
          },
          referenceMedianRmseUv: 88.363,
          referenceRiskRmseUv: 108.794,
          scoreableCandidateCount: 78,
          selection: {
            contextPriorMeanRmseUv: 44.11,
            enabled: false,
            layoutPriorMeanRmseUv: 71.01,
            meanImprovementUv: 26.9,
            validationCaseCount: 3
          }
        }
      },
      families: {
        "adaptive-preprocessed:dynamic-path:artifact-preprocessed": {
          caseCount: 4,
          medianRmseUv: 94.389,
          p75RmseUv: 138.642,
          riskRmseUv: 116.147,
          shrunkRmseUv: 97.434
        },
        "adaptive-preprocessed:dynamic-path:preprocessed": {
          caseCount: 17,
          medianRmseUv: 53.202,
          p75RmseUv: 143.707,
          riskRmseUv: 86.936,
          shrunkRmseUv: 63.809
        },
        "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
          caseCount: 7,
          medianRmseUv: 46.483,
          p75RmseUv: 71.227,
          riskRmseUv: 82.683,
          shrunkRmseUv: 68.728
        },
        "geometry-constrained:dynamic-path:annotation-masked": {
          caseCount: 2,
          medianRmseUv: 283.123,
          p75RmseUv: 331.66,
          riskRmseUv: 173.432,
          shrunkRmseUv: 152.228
        },
        "geometry-constrained:dynamic-path:original": {
          caseCount: 3,
          medianRmseUv: 32.623,
          p75RmseUv: 211.52,
          riskRmseUv: 106.944,
          shrunkRmseUv: 74.652
        },
        "geometry-constrained:probability-centroid:annotation-masked": {
          caseCount: 3,
          medianRmseUv: 48.29,
          p75RmseUv: 65.446,
          riskRmseUv: 97.656,
          shrunkRmseUv: 80.528
        },
        "geometry-constrained:probability-centroid:original": {
          caseCount: 5,
          medianRmseUv: 47.115,
          p75RmseUv: 126.076,
          riskRmseUv: 95.779,
          shrunkRmseUv: 73.493
        },
        "lead-fusion:dynamic-path:original": {
          caseCount: 1,
          medianRmseUv: 24.935,
          p75RmseUv: 24.935,
          riskRmseUv: 108.074,
          shrunkRmseUv: 87.381
        },
        "native-grid:native-grid-path:annotation-masked": {
          caseCount: 4,
          medianRmseUv: 162.067,
          p75RmseUv: 219.651,
          riskRmseUv: 147.707,
          shrunkRmseUv: 127.513
        },
        "native-grid:native-grid-path:geometry-corrected": {
          caseCount: 4,
          medianRmseUv: 188.464,
          p75RmseUv: 238.225,
          riskRmseUv: 158.57,
          shrunkRmseUv: 139.245
        },
        "native-grid:native-grid-path:original": {
          caseCount: 13,
          medianRmseUv: 166.981,
          p75RmseUv: 190.491,
          riskRmseUv: 159.482,
          shrunkRmseUv: 148.339
        },
        "native-grid:native-grid-path:preprocessed": {
          caseCount: 18,
          medianRmseUv: 173.934,
          p75RmseUv: 219.582,
          riskRmseUv: 172.162,
          shrunkRmseUv: 157.833
        },
        "peer-gap-repair:probability-centroid:annotation-masked": {
          caseCount: 1,
          medianRmseUv: 46.614,
          p75RmseUv: 46.614,
          riskRmseUv: 111.687,
          shrunkRmseUv: 90.994
        },
        "peer-gap-repair:probability-centroid:original": {
          caseCount: 2,
          medianRmseUv: 123.609,
          p75RmseUv: 195.322,
          riskRmseUv: 129.512,
          shrunkRmseUv: 106.653
        },
        "source-model:dynamic-path:annotation-masked": {
          caseCount: 4,
          medianRmseUv: 239.909,
          p75RmseUv: 239.909,
          riskRmseUv: 175.905,
          shrunkRmseUv: 162.11
        },
        "source-model:dynamic-path:original": {
          caseCount: 50,
          medianRmseUv: 140.962,
          p75RmseUv: 289.357,
          riskRmseUv: 173.21,
          shrunkRmseUv: 137.227
        },
        "source-model:probability-centroid:annotation-masked": {
          caseCount: 23,
          medianRmseUv: 86.803,
          p75RmseUv: 205.616,
          riskRmseUv: 117.97,
          shrunkRmseUv: 89.137
        },
        "source-model:probability-centroid:original": {
          caseCount: 117,
          medianRmseUv: 69.394,
          p75RmseUv: 181.922,
          riskRmseUv: 98.64,
          shrunkRmseUv: 70.643
        }
      },
      referenceMedianRmseUv: 99.87,
      referenceRiskRmseUv: 124.702,
      scoreableCandidateCount: 278
    },
    standard_6x2: {
      candidates: {
        "annotation-masked": {
          caseCount: 10,
          medianRmseUv: 76.298,
          p75RmseUv: 162.946,
          riskRmseUv: 100.592,
          shrunkRmseUv: 72.952
        },
        "artifact-preprocessed-centroid-2200": {
          caseCount: 2,
          medianRmseUv: 35.312,
          p75RmseUv: 39.337,
          riskRmseUv: 85.989,
          shrunkRmseUv: 57.418
        },
        "artifact-preprocessed-path-2200": {
          caseCount: 4,
          medianRmseUv: 35.849,
          p75RmseUv: 37.419,
          riskRmseUv: 74.917,
          shrunkRmseUv: 52.744
        },
        "centroid-2200": {
          caseCount: 5,
          medianRmseUv: 78.154,
          p75RmseUv: 200.473,
          riskRmseUv: 107.295,
          shrunkRmseUv: 72.207
        },
        default: {
          caseCount: 10,
          medianRmseUv: 76.298,
          p75RmseUv: 162.946,
          riskRmseUv: 100.592,
          shrunkRmseUv: 72.952
        },
        "geometry-standard-6x2-centroid-1500": {
          caseCount: 7,
          medianRmseUv: 47.307,
          p75RmseUv: 94.498,
          riskRmseUv: 78.585,
          shrunkRmseUv: 55.204
        },
        "geometry-standard-6x2-path-2200": {
          caseCount: 7,
          medianRmseUv: 37.889,
          p75RmseUv: 43.657,
          riskRmseUv: 67.05,
          shrunkRmseUv: 49.71
        },
        "geometry-standard-6x2-rhythm-centroid-2200": {
          caseCount: 12,
          medianRmseUv: 40.191,
          p75RmseUv: 50.21,
          riskRmseUv: 61.272,
          shrunkRmseUv: 47.858
        },
        "ink-path-2200": {
          caseCount: 8,
          medianRmseUv: 36.268,
          p75RmseUv: 39.288,
          riskRmseUv: 63.498,
          shrunkRmseUv: 47.804
        },
        "label-thresh-001": {
          caseCount: 11,
          medianRmseUv: 63.45,
          p75RmseUv: 153.092,
          riskRmseUv: 92.109,
          shrunkRmseUv: 64.328
        },
        "label-thresh-002": {
          caseCount: 11,
          medianRmseUv: 100.269,
          p75RmseUv: 160.53,
          riskRmseUv: 112.372,
          shrunkRmseUv: 89.641
        },
        "label-thresh-005": {
          caseCount: 11,
          medianRmseUv: 95.443,
          p75RmseUv: 162.578,
          riskRmseUv: 110.236,
          shrunkRmseUv: 86.324
        },
        "labeled-six-by-two-row-local-native-grid-path": {
          caseCount: 7,
          medianRmseUv: 85.69,
          p75RmseUv: 149.375,
          riskRmseUv: 103.38,
          shrunkRmseUv: 77.594
        },
        "lead-fusion": {
          caseCount: 5,
          medianRmseUv: 47.768,
          p75RmseUv: 49.908,
          riskRmseUv: 77.08,
          shrunkRmseUv: 57.014
        },
        "morphology-2200": {
          caseCount: 10,
          medianRmseUv: 38.041,
          p75RmseUv: 239.73,
          riskRmseUv: 94.261,
          shrunkRmseUv: 47.447
        },
        "path-1500": {
          caseCount: 9,
          medianRmseUv: 143.737,
          p75RmseUv: 249.741,
          riskRmseUv: 147.245,
          shrunkRmseUv: 116.067
        },
        "peer-gap-repair": {
          caseCount: 3,
          medianRmseUv: 50.204,
          p75RmseUv: 88.53,
          riskRmseUv: 88.58,
          shrunkRmseUv: 60.239
        },
        "preprocessed-native-grid-path": {
          caseCount: 22,
          medianRmseUv: 90.005,
          p75RmseUv: 219.918,
          riskRmseUv: 119.404,
          shrunkRmseUv: 85.607
        },
        "preprocessed-path-2200": {
          caseCount: 7,
          medianRmseUv: 34.195,
          p75RmseUv: 36.684,
          riskRmseUv: 64.417,
          shrunkRmseUv: 47.556
        },
        "six-by-two-native-grid-path": {
          caseCount: 4,
          medianRmseUv: 215.965,
          p75RmseUv: 230.419,
          riskRmseUv: 156.4,
          shrunkRmseUv: 132.796
        },
        "six-by-two-rhythm-composite-path-local-ink-24-1500": {
          caseCount: 13,
          medianRmseUv: 391.608,
          p75RmseUv: 511.677,
          riskRmseUv: 333.912,
          shrunkRmseUv: 301.234
        },
        "six-by-two-rhythm-composite-path-local-ink-40-1500": {
          caseCount: 13,
          medianRmseUv: 402.487,
          p75RmseUv: 511.808,
          riskRmseUv: 339.828,
          shrunkRmseUv: 309.091
        },
        "six-by-two-rhythm-native-grid-path": {
          caseCount: 12,
          medianRmseUv: 61.485,
          p75RmseUv: 94.078,
          riskRmseUv: 80.287,
          shrunkRmseUv: 62.89
        },
        "upscaled-centroid-2200": {
          caseCount: 2,
          medianRmseUv: 238.48,
          p75RmseUv: 427.373,
          riskRmseUv: 157.242,
          shrunkRmseUv: 115.466
        }
      },
      contexts: {
        annotation: {
          candidates: {
            "annotation-masked": {
              caseCount: 1,
              medianRmseUv: 32.428,
              p75RmseUv: 32.428,
              riskRmseUv: 118.746,
              shrunkRmseUv: 55.083
            },
            "centroid-2200": {
              caseCount: 1,
              medianRmseUv: 382.686,
              p75RmseUv: 382.686,
              riskRmseUv: 177.123,
              shrunkRmseUv: 113.459
            },
            default: {
              caseCount: 1,
              medianRmseUv: 33.17,
              p75RmseUv: 33.17,
              riskRmseUv: 118.87,
              shrunkRmseUv: 55.207
            },
            "geometry-standard-6x2-centroid-1500": {
              caseCount: 1,
              medianRmseUv: 32.428,
              p75RmseUv: 32.428,
              riskRmseUv: 118.746,
              shrunkRmseUv: 55.083
            },
            "geometry-standard-6x2-path-2200": {
              caseCount: 2,
              medianRmseUv: 34.59,
              p75RmseUv: 34.688,
              riskRmseUv: 107.04,
              shrunkRmseUv: 52.464
            },
            "geometry-standard-6x2-rhythm-centroid-2200": {
              caseCount: 3,
              medianRmseUv: 54.547,
              p75RmseUv: 336.641,
              riskRmseUv: 131.908,
              shrunkRmseUv: 57.714
            },
            "ink-path-2200": {
              caseCount: 2,
              medianRmseUv: 34.59,
              p75RmseUv: 34.688,
              riskRmseUv: 107.04,
              shrunkRmseUv: 52.464
            },
            "label-thresh-001": {
              caseCount: 3,
              medianRmseUv: 62.631,
              p75RmseUv: 381.921,
              riskRmseUv: 138.426,
              shrunkRmseUv: 60.745
            },
            "label-thresh-002": {
              caseCount: 2,
              medianRmseUv: 96.513,
              p75RmseUv: 158.95,
              riskRmseUv: 129.185,
              shrunkRmseUv: 70.157
            },
            "label-thresh-005": {
              caseCount: 2,
              medianRmseUv: 96.906,
              p75RmseUv: 160.589,
              riskRmseUv: 129.386,
              shrunkRmseUv: 70.269
            },
            "labeled-six-by-two-row-local-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 50.17,
              p75RmseUv: 58.316,
              riskRmseUv: 112.066,
              shrunkRmseUv: 56.916
            },
            "morphology-2200": {
              caseCount: 3,
              medianRmseUv: 37.55,
              p75RmseUv: 674.291,
              riskRmseUv: 158.782,
              shrunkRmseUv: 51.34
            },
            "path-1500": {
              caseCount: 2,
              medianRmseUv: 353.07,
              p75RmseUv: 673.416,
              riskRmseUv: 220.909,
              shrunkRmseUv: 143.458
            },
            "peer-gap-repair": {
              caseCount: 1,
              medianRmseUv: 34.47,
              p75RmseUv: 34.47,
              riskRmseUv: 119.087,
              shrunkRmseUv: 55.423
            },
            "preprocessed-native-grid-path": {
              caseCount: 5,
              medianRmseUv: 60.924,
              p75RmseUv: 94.613,
              riskRmseUv: 102.678,
              shrunkRmseUv: 60.269
            },
            "preprocessed-path-2200": {
              caseCount: 2,
              medianRmseUv: 34.402,
              p75RmseUv: 35.215,
              riskRmseUv: 107.037,
              shrunkRmseUv: 52.41
            },
            "six-by-two-rhythm-composite-path-local-ink-24-1500": {
              caseCount: 4,
              medianRmseUv: 533.991,
              p75RmseUv: 579.588,
              riskRmseUv: 317.957,
              shrunkRmseUv: 270.448
            },
            "six-by-two-rhythm-composite-path-local-ink-40-1500": {
              caseCount: 4,
              medianRmseUv: 536.298,
              p75RmseUv: 579.383,
              riskRmseUv: 318.703,
              shrunkRmseUv: 271.473
            },
            "six-by-two-rhythm-native-grid-path": {
              caseCount: 3,
              medianRmseUv: 94.078,
              p75RmseUv: 266.732,
              riskRmseUv: 136.472,
              shrunkRmseUv: 72.538
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 2,
              medianRmseUv: 34.402,
              p75RmseUv: 35.215,
              riskRmseUv: 107.037,
              shrunkRmseUv: 52.41
            },
            "geometry-constrained:dynamic-path:annotation-masked": {
              caseCount: 2,
              medianRmseUv: 34.59,
              p75RmseUv: 34.688,
              riskRmseUv: 107.04,
              shrunkRmseUv: 52.464
            },
            "geometry-constrained:probability-centroid:annotation-masked": {
              caseCount: 4,
              medianRmseUv: 45.292,
              p75RmseUv: 54.547,
              riskRmseUv: 96.719,
              shrunkRmseUv: 53.249
            },
            "native-grid:native-grid-path:annotation-masked": {
              caseCount: 3,
              medianRmseUv: 94.078,
              p75RmseUv: 266.732,
              riskRmseUv: 136.472,
              shrunkRmseUv: 72.538
            },
            "native-grid:native-grid-path:original": {
              caseCount: 2,
              medianRmseUv: 50.17,
              p75RmseUv: 58.316,
              riskRmseUv: 112.066,
              shrunkRmseUv: 56.916
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 5,
              medianRmseUv: 60.924,
              p75RmseUv: 94.613,
              riskRmseUv: 102.678,
              shrunkRmseUv: 60.269
            },
            "panel-composite:dynamic-path:annotation-masked": {
              caseCount: 8,
              medianRmseUv: 536.298,
              p75RmseUv: 579.588,
              riskRmseUv: 389.001,
              shrunkRmseUv: 352.958
            },
            "peer-gap-repair:dynamic-path:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 34.47,
              p75RmseUv: 34.47,
              riskRmseUv: 119.087,
              shrunkRmseUv: 55.423
            },
            "source-model:dynamic-path:annotation-masked": {
              caseCount: 7,
              medianRmseUv: 34.688,
              p75RmseUv: 673.416,
              riskRmseUv: 170.053,
              shrunkRmseUv: 45.074
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 2,
              medianRmseUv: 207.557,
              p75RmseUv: 382.686,
              riskRmseUv: 168.961,
              shrunkRmseUv: 101.883
            },
            "source-model:probability-centroid:original": {
              caseCount: 8,
              medianRmseUv: 48.353,
              p75RmseUv: 158.95,
              riskRmseUv: 99.082,
              shrunkRmseUv: 52.684
            }
          },
          referenceMedianRmseUv: 59.614,
          referenceRiskRmseUv: 136.01,
          scoreableCandidateCount: 44
        },
        blur: {
          candidates: {
            "annotation-masked": {
              caseCount: 1,
              medianRmseUv: 126.794,
              p75RmseUv: 126.794,
              riskRmseUv: 135.858,
              shrunkRmseUv: 118.125
            },
            default: {
              caseCount: 1,
              medianRmseUv: 126.794,
              p75RmseUv: 126.794,
              riskRmseUv: 135.858,
              shrunkRmseUv: 118.125
            },
            "geometry-standard-6x2-centroid-1500": {
              caseCount: 1,
              medianRmseUv: 126.794,
              p75RmseUv: 126.794,
              riskRmseUv: 135.858,
              shrunkRmseUv: 118.125
            },
            "geometry-standard-6x2-path-2200": {
              caseCount: 2,
              medianRmseUv: 43.549,
              p75RmseUv: 47.811,
              riskRmseUv: 111.084,
              shrunkRmseUv: 95.579
            },
            "geometry-standard-6x2-rhythm-centroid-2200": {
              caseCount: 1,
              medianRmseUv: 50.21,
              p75RmseUv: 50.21,
              riskRmseUv: 123.094,
              shrunkRmseUv: 105.361
            },
            "ink-path-2200": {
              caseCount: 1,
              medianRmseUv: 39.288,
              p75RmseUv: 39.288,
              riskRmseUv: 121.274,
              shrunkRmseUv: 103.541
            },
            "label-thresh-001": {
              caseCount: 1,
              medianRmseUv: 101.433,
              p75RmseUv: 101.433,
              riskRmseUv: 131.632,
              shrunkRmseUv: 113.898
            },
            "label-thresh-002": {
              caseCount: 1,
              medianRmseUv: 110.29,
              p75RmseUv: 110.29,
              riskRmseUv: 133.108,
              shrunkRmseUv: 115.375
            },
            "label-thresh-005": {
              caseCount: 1,
              medianRmseUv: 116.391,
              p75RmseUv: 116.391,
              riskRmseUv: 134.125,
              shrunkRmseUv: 116.391
            },
            "lead-fusion": {
              caseCount: 1,
              medianRmseUv: 47.768,
              p75RmseUv: 47.768,
              riskRmseUv: 122.687,
              shrunkRmseUv: 104.954
            },
            "morphology-2200": {
              caseCount: 2,
              medianRmseUv: 172.308,
              p75RmseUv: 275.215,
              riskRmseUv: 154.918,
              shrunkRmseUv: 132.368
            },
            "path-1500": {
              caseCount: 1,
              medianRmseUv: 143.737,
              p75RmseUv: 143.737,
              riskRmseUv: 138.682,
              shrunkRmseUv: 120.949
            },
            "peer-gap-repair": {
              caseCount: 1,
              medianRmseUv: 50.204,
              p75RmseUv: 50.204,
              riskRmseUv: 123.093,
              shrunkRmseUv: 105.36
            },
            "preprocessed-native-grid-path": {
              caseCount: 3,
              medianRmseUv: 197.732,
              p75RmseUv: 234.441,
              riskRmseUv: 163.635,
              shrunkRmseUv: 146.894
            },
            "six-by-two-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 221.704,
              p75RmseUv: 241.896,
              riskRmseUv: 163.123,
              shrunkRmseUv: 146.481
            },
            "six-by-two-rhythm-composite-path-local-ink-24-1500": {
              caseCount: 1,
              medianRmseUv: 426.172,
              p75RmseUv: 426.172,
              riskRmseUv: 185.755,
              shrunkRmseUv: 168.022
            },
            "six-by-two-rhythm-composite-path-local-ink-40-1500": {
              caseCount: 1,
              medianRmseUv: 426.145,
              p75RmseUv: 426.145,
              riskRmseUv: 185.75,
              shrunkRmseUv: 168.017
            },
            "six-by-two-rhythm-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 65.198,
              p75RmseUv: 65.198,
              riskRmseUv: 125.592,
              shrunkRmseUv: 107.859
            }
          },
          families: {
            "geometry-constrained:dynamic-path:original": {
              caseCount: 2,
              medianRmseUv: 43.549,
              p75RmseUv: 47.811,
              riskRmseUv: 111.084,
              shrunkRmseUv: 95.579
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 2,
              medianRmseUv: 88.502,
              p75RmseUv: 126.794,
              riskRmseUv: 126.358,
              shrunkRmseUv: 108.423
            },
            "lead-fusion:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 47.768,
              p75RmseUv: 47.768,
              riskRmseUv: 122.687,
              shrunkRmseUv: 104.954
            },
            "native-grid:native-grid-path:original": {
              caseCount: 3,
              medianRmseUv: 201.511,
              p75RmseUv: 241.896,
              riskRmseUv: 165.397,
              shrunkRmseUv: 148.311
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 3,
              medianRmseUv: 197.732,
              p75RmseUv: 234.441,
              riskRmseUv: 163.635,
              shrunkRmseUv: 146.894
            },
            "panel-composite:dynamic-path:original": {
              caseCount: 2,
              medianRmseUv: 426.159,
              p75RmseUv: 426.172,
              riskRmseUv: 220.097,
              shrunkRmseUv: 204.896
            },
            "peer-gap-repair:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 50.204,
              p75RmseUv: 50.204,
              riskRmseUv: 123.093,
              shrunkRmseUv: 105.36
            },
            "source-model:dynamic-path:original": {
              caseCount: 4,
              medianRmseUv: 106.568,
              p75RmseUv: 143.737,
              riskRmseUv: 127.978,
              shrunkRmseUv: 112.026
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 126.794,
              p75RmseUv: 126.794,
              riskRmseUv: 135.858,
              shrunkRmseUv: 118.125
            },
            "source-model:probability-centroid:original": {
              caseCount: 4,
              medianRmseUv: 113.341,
              p75RmseUv: 116.391,
              riskRmseUv: 127.197,
              shrunkRmseUv: 115.036
            }
          },
          referenceMedianRmseUv: 116.391,
          referenceRiskRmseUv: 137.671,
          scoreableCandidateCount: 23,
          selection: {
            contextPriorMeanRmseUv: 292.82,
            enabled: false,
            layoutPriorMeanRmseUv: 293.002,
            meanImprovementUv: 0.183,
            validationCaseCount: 3
          }
        },
        clean: {
          candidates: {
            "annotation-masked": {
              caseCount: 1,
              medianRmseUv: 58.097,
              p75RmseUv: 58.097,
              riskRmseUv: 77.214,
              shrunkRmseUv: 58.097
            },
            default: {
              caseCount: 1,
              medianRmseUv: 58.097,
              p75RmseUv: 58.097,
              riskRmseUv: 77.214,
              shrunkRmseUv: 58.097
            },
            "geometry-standard-6x2-centroid-1500": {
              caseCount: 1,
              medianRmseUv: 58.097,
              p75RmseUv: 58.097,
              riskRmseUv: 77.214,
              shrunkRmseUv: 58.097
            },
            "geometry-standard-6x2-rhythm-centroid-2200": {
              caseCount: 4,
              medianRmseUv: 33.884,
              p75RmseUv: 37.463,
              riskRmseUv: 60.478,
              shrunkRmseUv: 47.336
            },
            "label-thresh-001": {
              caseCount: 1,
              medianRmseUv: 63.45,
              p75RmseUv: 63.45,
              riskRmseUv: 78.106,
              shrunkRmseUv: 58.989
            },
            "label-thresh-002": {
              caseCount: 1,
              medianRmseUv: 62.767,
              p75RmseUv: 62.767,
              riskRmseUv: 77.992,
              shrunkRmseUv: 58.875
            },
            "label-thresh-005": {
              caseCount: 1,
              medianRmseUv: 59.973,
              p75RmseUv: 59.973,
              riskRmseUv: 77.526,
              shrunkRmseUv: 58.409
            },
            "labeled-six-by-two-row-local-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 112.904,
              p75RmseUv: 149.375,
              riskRmseUv: 92.747,
              shrunkRmseUv: 73.756
            },
            "lead-fusion": {
              caseCount: 3,
              medianRmseUv: 36.8,
              p75RmseUv: 49.908,
              riskRmseUv: 65.677,
              shrunkRmseUv: 50.111
            },
            "preprocessed-native-grid-path": {
              caseCount: 6,
              medianRmseUv: 46.128,
              p75RmseUv: 78.044,
              riskRmseUv: 66.348,
              shrunkRmseUv: 51.568
            },
            "six-by-two-rhythm-composite-path-local-ink-24-1500": {
              caseCount: 4,
              medianRmseUv: 280.441,
              p75RmseUv: 318.441,
              riskRmseUv: 173.883,
              shrunkRmseUv: 156.916
            },
            "six-by-two-rhythm-composite-path-local-ink-40-1500": {
              caseCount: 4,
              medianRmseUv: 282.673,
              p75RmseUv: 323.594,
              riskRmseUv: 175.2,
              shrunkRmseUv: 157.909
            },
            "six-by-two-rhythm-native-grid-path": {
              caseCount: 4,
              medianRmseUv: 40.461,
              p75RmseUv: 40.983,
              riskRmseUv: 63.061,
              shrunkRmseUv: 50.259
            }
          },
          families: {
            "geometry-constrained:probability-centroid:original": {
              caseCount: 5,
              medianRmseUv: 37.463,
              p75RmseUv: 42.919,
              riskRmseUv: 59.932,
              shrunkRmseUv: 47.78
            },
            "lead-fusion:probability-centroid:original": {
              caseCount: 3,
              medianRmseUv: 36.8,
              p75RmseUv: 49.908,
              riskRmseUv: 65.677,
              shrunkRmseUv: 50.111
            },
            "native-grid:native-grid-path:original": {
              caseCount: 6,
              medianRmseUv: 45.247,
              p75RmseUv: 76.432,
              riskRmseUv: 65.768,
              shrunkRmseUv: 51.088
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 6,
              medianRmseUv: 46.128,
              p75RmseUv: 78.044,
              riskRmseUv: 66.348,
              shrunkRmseUv: 51.568
            },
            "panel-composite:dynamic-path:original": {
              caseCount: 8,
              medianRmseUv: 280.441,
              p75RmseUv: 323.594,
              riskRmseUv: 210.386,
              shrunkRmseUv: 194.924
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 1,
              medianRmseUv: 58.097,
              p75RmseUv: 58.097,
              riskRmseUv: 77.214,
              shrunkRmseUv: 58.097
            },
            "source-model:probability-centroid:original": {
              caseCount: 4,
              medianRmseUv: 61.37,
              p75RmseUv: 62.767,
              riskRmseUv: 72.451,
              shrunkRmseUv: 59.551
            }
          },
          referenceMedianRmseUv: 58.097,
          referenceRiskRmseUv: 81.037,
          scoreableCandidateCount: 33,
          selection: {
            contextPriorMeanRmseUv: 95.902,
            enabled: false,
            layoutPriorMeanRmseUv: 107.437,
            meanImprovementUv: 11.535,
            validationCaseCount: 1
          }
        },
        "degraded-raster": {
          candidates: {
            "annotation-masked": {
              caseCount: 3,
              medianRmseUv: 238.096,
              p75RmseUv: 557.038,
              riskRmseUv: 258.924,
              shrunkRmseUv: 214.582
            },
            "centroid-2200": {
              caseCount: 2,
              medianRmseUv: 139.313,
              p75RmseUv: 200.473,
              riskRmseUv: 203.872,
              shrunkRmseUv: 182.999
            },
            default: {
              caseCount: 3,
              medianRmseUv: 238.096,
              p75RmseUv: 557.038,
              riskRmseUv: 258.924,
              shrunkRmseUv: 214.582
            },
            "geometry-standard-6x2-centroid-1500": {
              caseCount: 1,
              medianRmseUv: 94.498,
              p75RmseUv: 94.498,
              riskRmseUv: 202.066,
              shrunkRmseUv: 182.81
            },
            "geometry-standard-6x2-rhythm-centroid-2200": {
              caseCount: 2,
              medianRmseUv: 77.522,
              p75RmseUv: 109.727,
              riskRmseUv: 184.149,
              shrunkRmseUv: 165.344
            },
            "ink-path-2200": {
              caseCount: 1,
              medianRmseUv: 134.708,
              p75RmseUv: 134.708,
              riskRmseUv: 208.767,
              shrunkRmseUv: 189.512
            },
            "label-thresh-001": {
              caseCount: 2,
              medianRmseUv: 136.402,
              p75RmseUv: 173.487,
              riskRmseUv: 201.32,
              shrunkRmseUv: 182.167
            },
            "label-thresh-002": {
              caseCount: 3,
              medianRmseUv: 218.629,
              p75RmseUv: 654.68,
              riskRmseUv: 262.603,
              shrunkRmseUv: 207.282
            },
            "label-thresh-005": {
              caseCount: 3,
              medianRmseUv: 224.647,
              p75RmseUv: 664.745,
              riskRmseUv: 265.239,
              shrunkRmseUv: 209.538
            },
            "labeled-six-by-two-row-local-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 140.718,
              p75RmseUv: 195.746,
              riskRmseUv: 203.835,
              shrunkRmseUv: 183.4
            },
            "morphology-2200": {
              caseCount: 1,
              medianRmseUv: 239.73,
              p75RmseUv: 239.73,
              riskRmseUv: 226.271,
              shrunkRmseUv: 207.016
            },
            "path-1500": {
              caseCount: 2,
              medianRmseUv: 525.575,
              p75RmseUv: 801.408,
              riskRmseUv: 329.566,
              shrunkRmseUv: 293.359
            },
            "peer-gap-repair": {
              caseCount: 1,
              medianRmseUv: 88.53,
              p75RmseUv: 88.53,
              riskRmseUv: 201.071,
              shrunkRmseUv: 181.816
            },
            "preprocessed-native-grid-path": {
              caseCount: 4,
              medianRmseUv: 145.008,
              p75RmseUv: 204.62,
              riskRmseUv: 195.282,
              shrunkRmseUv: 175.822
            },
            "preprocessed-path-2200": {
              caseCount: 1,
              medianRmseUv: 102.962,
              p75RmseUv: 102.962,
              riskRmseUv: 203.476,
              shrunkRmseUv: 184.221
            },
            "six-by-two-rhythm-composite-path-local-ink-24-1500": {
              caseCount: 2,
              medianRmseUv: 334.736,
              p75RmseUv: 376.561,
              riskRmseUv: 258.326,
              shrunkRmseUv: 238.834
            },
            "six-by-two-rhythm-composite-path-local-ink-40-1500": {
              caseCount: 2,
              medianRmseUv: 336.053,
              p75RmseUv: 379.208,
              riskRmseUv: 258.797,
              shrunkRmseUv: 239.21
            },
            "six-by-two-rhythm-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 135.119,
              p75RmseUv: 221.066,
              riskRmseUv: 204.444,
              shrunkRmseUv: 181.8
            },
            "upscaled-centroid-2200": {
              caseCount: 2,
              medianRmseUv: 238.48,
              p75RmseUv: 427.373,
              riskRmseUv: 241.329,
              shrunkRmseUv: 211.332
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 1,
              medianRmseUv: 102.962,
              p75RmseUv: 102.962,
              riskRmseUv: 203.476,
              shrunkRmseUv: 184.221
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 3,
              medianRmseUv: 94.498,
              p75RmseUv: 109.727,
              riskRmseUv: 176.601,
              shrunkRmseUv: 160.732
            },
            "native-grid:native-grid-path:original": {
              caseCount: 4,
              medianRmseUv: 140.718,
              p75RmseUv: 195.746,
              riskRmseUv: 192.866,
              shrunkRmseUv: 173.915
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 4,
              medianRmseUv: 145.008,
              p75RmseUv: 204.62,
              riskRmseUv: 195.282,
              shrunkRmseUv: 175.822
            },
            "panel-composite:dynamic-path:original": {
              caseCount: 4,
              medianRmseUv: 334.736,
              p75RmseUv: 376.561,
              riskRmseUv: 277.629,
              shrunkRmseUv: 260.145
            },
            "peer-gap-repair:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 88.53,
              p75RmseUv: 88.53,
              riskRmseUv: 201.071,
              shrunkRmseUv: 181.816
            },
            "source-model:dynamic-path:original": {
              caseCount: 4,
              medianRmseUv: 244.735,
              p75RmseUv: 249.741,
              riskRmseUv: 233.538,
              shrunkRmseUv: 220.145
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 3,
              medianRmseUv: 238.096,
              p75RmseUv: 557.038,
              riskRmseUv: 258.924,
              shrunkRmseUv: 214.582
            },
            "source-model:probability-centroid:original": {
              caseCount: 15,
              medianRmseUv: 200.473,
              p75RmseUv: 427.373,
              riskRmseUv: 248.793,
              shrunkRmseUv: 200.473
            }
          },
          referenceMedianRmseUv: 200.473,
          referenceRiskRmseUv: 223.579,
          scoreableCandidateCount: 39
        },
        geometry: {
          candidates: {
            "annotation-masked": {
              caseCount: 4,
              medianRmseUv: 39.526,
              p75RmseUv: 41.758,
              riskRmseUv: 55.255,
              shrunkRmseUv: 39.137
            },
            "artifact-preprocessed-centroid-2200": {
              caseCount: 2,
              medianRmseUv: 35.312,
              p75RmseUv: 39.337,
              riskRmseUv: 58.513,
              shrunkRmseUv: 37.821
            },
            "artifact-preprocessed-path-2200": {
              caseCount: 4,
              medianRmseUv: 35.849,
              p75RmseUv: 37.419,
              riskRmseUv: 53.547,
              shrunkRmseUv: 37.502
            },
            "centroid-2200": {
              caseCount: 2,
              medianRmseUv: 34.347,
              p75RmseUv: 39.089,
              riskRmseUv: 58.289,
              shrunkRmseUv: 37.545
            },
            default: {
              caseCount: 4,
              medianRmseUv: 39.526,
              p75RmseUv: 41.758,
              riskRmseUv: 55.255,
              shrunkRmseUv: 39.137
            },
            "geometry-standard-6x2-centroid-1500": {
              caseCount: 3,
              medianRmseUv: 38.561,
              p75RmseUv: 47.307,
              riskRmseUv: 57.4,
              shrunkRmseUv: 38.726
            },
            "geometry-standard-6x2-path-2200": {
              caseCount: 3,
              medianRmseUv: 37.889,
              p75RmseUv: 43.657,
              riskRmseUv: 56.869,
              shrunkRmseUv: 38.474
            },
            "geometry-standard-6x2-rhythm-centroid-2200": {
              caseCount: 2,
              medianRmseUv: 29.849,
              p75RmseUv: 30.604,
              riskRmseUv: 56.719,
              shrunkRmseUv: 36.26
            },
            "ink-path-2200": {
              caseCount: 4,
              medianRmseUv: 35.025,
              p75RmseUv: 37.849,
              riskRmseUv: 53.32,
              shrunkRmseUv: 37.136
            },
            "label-thresh-001": {
              caseCount: 4,
              medianRmseUv: 41.023,
              p75RmseUv: 44.116,
              riskRmseUv: 56.016,
              shrunkRmseUv: 39.802
            },
            "label-thresh-002": {
              caseCount: 4,
              medianRmseUv: 40.916,
              p75RmseUv: 44.097,
              riskRmseUv: 55.978,
              shrunkRmseUv: 39.754
            },
            "label-thresh-005": {
              caseCount: 4,
              medianRmseUv: 40.028,
              p75RmseUv: 42.557,
              riskRmseUv: 55.511,
              shrunkRmseUv: 39.36
            },
            "labeled-six-by-two-row-local-native-grid-path": {
              caseCount: 1,
              medianRmseUv: 142.598,
              p75RmseUv: 142.598,
              riskRmseUv: 79.926,
              shrunkRmseUv: 56.12
            },
            "lead-fusion": {
              caseCount: 1,
              medianRmseUv: 66.26,
              p75RmseUv: 66.26,
              riskRmseUv: 67.203,
              shrunkRmseUv: 43.397
            },
            "morphology-2200": {
              caseCount: 4,
              medianRmseUv: 31.874,
              p75RmseUv: 32.034,
              riskRmseUv: 51.624,
              shrunkRmseUv: 35.736
            },
            "path-1500": {
              caseCount: 4,
              medianRmseUv: 42.029,
              p75RmseUv: 43.979,
              riskRmseUv: 56.336,
              shrunkRmseUv: 40.249
            },
            "preprocessed-native-grid-path": {
              caseCount: 4,
              medianRmseUv: 242.087,
              p75RmseUv: 252.337,
              riskRmseUv: 146.173,
              shrunkRmseUv: 129.164
            },
            "preprocessed-path-2200": {
              caseCount: 4,
              medianRmseUv: 32.44,
              p75RmseUv: 34.195,
              riskRmseUv: 52.053,
              shrunkRmseUv: 35.987
            },
            "six-by-two-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 183.441,
              p75RmseUv: 230.419,
              riskRmseUv: 103.904,
              shrunkRmseUv: 80.144
            },
            "six-by-two-rhythm-composite-path-local-ink-24-1500": {
              caseCount: 2,
              medianRmseUv: 543.586,
              p75RmseUv: 575.495,
              riskRmseUv: 205.726,
              shrunkRmseUv: 183.042
            },
            "six-by-two-rhythm-composite-path-local-ink-40-1500": {
              caseCount: 2,
              medianRmseUv: 544.932,
              p75RmseUv: 578.057,
              riskRmseUv: 206.198,
              shrunkRmseUv: 183.427
            },
            "six-by-two-rhythm-native-grid-path": {
              caseCount: 2,
              medianRmseUv: 171.79,
              p75RmseUv: 281.37,
              riskRmseUv: 105.047,
              shrunkRmseUv: 76.815
            }
          },
          families: {
            "adaptive-preprocessed:dynamic-path:artifact-preprocessed": {
              caseCount: 4,
              medianRmseUv: 35.849,
              p75RmseUv: 37.419,
              riskRmseUv: 53.547,
              shrunkRmseUv: 37.502
            },
            "adaptive-preprocessed:dynamic-path:preprocessed": {
              caseCount: 4,
              medianRmseUv: 32.44,
              p75RmseUv: 34.195,
              riskRmseUv: 52.053,
              shrunkRmseUv: 35.987
            },
            "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
              caseCount: 2,
              medianRmseUv: 35.312,
              p75RmseUv: 39.337,
              riskRmseUv: 58.513,
              shrunkRmseUv: 37.821
            },
            "geometry-constrained:dynamic-path:geometry-corrected": {
              caseCount: 2,
              medianRmseUv: 33.955,
              p75RmseUv: 37.889,
              riskRmseUv: 58.119,
              shrunkRmseUv: 37.433
            },
            "geometry-constrained:dynamic-path:original": {
              caseCount: 1,
              medianRmseUv: 43.657,
              p75RmseUv: 43.657,
              riskRmseUv: 63.436,
              shrunkRmseUv: 39.63
            },
            "geometry-constrained:probability-centroid:geometry-corrected": {
              caseCount: 4,
              medianRmseUv: 32.946,
              p75RmseUv: 35.288,
              riskRmseUv: 52.343,
              shrunkRmseUv: 36.212
            },
            "geometry-constrained:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 47.307,
              p75RmseUv: 47.307,
              riskRmseUv: 64.044,
              shrunkRmseUv: 40.239
            },
            "lead-fusion:probability-centroid:original": {
              caseCount: 1,
              medianRmseUv: 66.26,
              p75RmseUv: 66.26,
              riskRmseUv: 67.203,
              shrunkRmseUv: 43.397
            },
            "native-grid:native-grid-path:geometry-corrected": {
              caseCount: 4,
              medianRmseUv: 139.53,
              p75RmseUv: 142.598,
              riskRmseUv: 99.794,
              shrunkRmseUv: 83.583
            },
            "native-grid:native-grid-path:original": {
              caseCount: 1,
              medianRmseUv: 230.419,
              p75RmseUv: 230.419,
              riskRmseUv: 94.563,
              shrunkRmseUv: 70.757
            },
            "native-grid:native-grid-path:preprocessed": {
              caseCount: 4,
              medianRmseUv: 242.087,
              p75RmseUv: 252.337,
              riskRmseUv: 146.173,
              shrunkRmseUv: 129.164
            },
            "panel-composite:dynamic-path:geometry-corrected": {
              caseCount: 4,
              medianRmseUv: 543.651,
              p75RmseUv: 575.495,
              riskRmseUv: 282.601,
              shrunkRmseUv: 263.192
            },
            "source-model:dynamic-path:original": {
              caseCount: 12,
              medianRmseUv: 35.025,
              p75RmseUv: 40.078,
              riskRmseUv: 45.436,
              shrunkRmseUv: 36.142
            },
            "source-model:probability-centroid:annotation-masked": {
              caseCount: 4,
              medianRmseUv: 39.526,
              p75RmseUv: 41.758,
              riskRmseUv: 55.255,
              shrunkRmseUv: 39.137
            },
            "source-model:probability-centroid:original": {
              caseCount: 18,
              medianRmseUv: 38.51,
              p75RmseUv: 44.116,
              riskRmseUv: 45.885,
              shrunkRmseUv: 38.578
            }
          },
          referenceMedianRmseUv: 38.825,
          referenceRiskRmseUv: 67.392,
          scoreableCandidateCount: 66,
          selection: {
            contextPriorMeanRmseUv: 131.695,
            enabled: false,
            layoutPriorMeanRmseUv: 130.736,
            meanImprovementUv: -0.959,
            validationCaseCount: 2
          }
        }
      },
      families: {
        "adaptive-preprocessed:dynamic-path:artifact-preprocessed": {
          caseCount: 4,
          medianRmseUv: 35.849,
          p75RmseUv: 37.419,
          riskRmseUv: 74.917,
          shrunkRmseUv: 52.744
        },
        "adaptive-preprocessed:dynamic-path:preprocessed": {
          caseCount: 7,
          medianRmseUv: 34.195,
          p75RmseUv: 36.684,
          riskRmseUv: 64.417,
          shrunkRmseUv: 47.556
        },
        "adaptive-preprocessed:probability-centroid:artifact-preprocessed": {
          caseCount: 2,
          medianRmseUv: 35.312,
          p75RmseUv: 39.337,
          riskRmseUv: 85.989,
          shrunkRmseUv: 57.418
        },
        "geometry-constrained:dynamic-path:annotation-masked": {
          caseCount: 2,
          medianRmseUv: 34.59,
          p75RmseUv: 34.688,
          riskRmseUv: 85.502,
          shrunkRmseUv: 57.212
        },
        "geometry-constrained:dynamic-path:geometry-corrected": {
          caseCount: 2,
          medianRmseUv: 33.955,
          p75RmseUv: 37.889,
          riskRmseUv: 85.594,
          shrunkRmseUv: 57.03
        },
        "geometry-constrained:dynamic-path:original": {
          caseCount: 3,
          medianRmseUv: 43.657,
          p75RmseUv: 47.811,
          riskRmseUv: 82.921,
          shrunkRmseUv: 57.784
        },
        "geometry-constrained:probability-centroid:annotation-masked": {
          caseCount: 4,
          medianRmseUv: 45.292,
          p75RmseUv: 54.547,
          riskRmseUv: 79.967,
          shrunkRmseUv: 56.941
        },
        "geometry-constrained:probability-centroid:geometry-corrected": {
          caseCount: 4,
          medianRmseUv: 32.946,
          p75RmseUv: 35.288,
          riskRmseUv: 73.712,
          shrunkRmseUv: 51.454
        },
        "geometry-constrained:probability-centroid:original": {
          caseCount: 11,
          medianRmseUv: 47.307,
          p75RmseUv: 94.498,
          riskRmseUv: 73.715,
          shrunkRmseUv: 53.23
        },
        "lead-fusion:probability-centroid:original": {
          caseCount: 5,
          medianRmseUv: 47.768,
          p75RmseUv: 49.908,
          riskRmseUv: 77.08,
          shrunkRmseUv: 57.014
        },
        "native-grid:native-grid-path:annotation-masked": {
          caseCount: 3,
          medianRmseUv: 94.078,
          p75RmseUv: 266.732,
          riskRmseUv: 117.626,
          shrunkRmseUv: 76.692
        },
        "native-grid:native-grid-path:geometry-corrected": {
          caseCount: 4,
          medianRmseUv: 139.53,
          p75RmseUv: 142.598,
          riskRmseUv: 121.164,
          shrunkRmseUv: 98.825
        },
        "native-grid:native-grid-path:original": {
          caseCount: 16,
          medianRmseUv: 70.815,
          p75RmseUv: 195.746,
          riskRmseUv: 102.955,
          shrunkRmseUv: 69.731
        },
        "native-grid:native-grid-path:preprocessed": {
          caseCount: 22,
          medianRmseUv: 90.005,
          p75RmseUv: 219.918,
          riskRmseUv: 119.404,
          shrunkRmseUv: 85.607
        },
        "panel-composite:dynamic-path:annotation-masked": {
          caseCount: 8,
          medianRmseUv: 536.298,
          p75RmseUv: 579.588,
          riskRmseUv: 377.403,
          shrunkRmseUv: 355.514
        },
        "panel-composite:dynamic-path:geometry-corrected": {
          caseCount: 4,
          medianRmseUv: 543.651,
          p75RmseUv: 575.495,
          riskRmseUv: 303.97,
          shrunkRmseUv: 278.434
        },
        "panel-composite:dynamic-path:original": {
          caseCount: 14,
          medianRmseUv: 321.017,
          p75RmseUv: 391.608,
          riskRmseUv: 277.4,
          shrunkRmseUv: 253.976
        },
        "peer-gap-repair:dynamic-path:annotation-masked": {
          caseCount: 1,
          medianRmseUv: 34.47,
          p75RmseUv: 34.47,
          riskRmseUv: 93.959,
          shrunkRmseUv: 60.962
        },
        "peer-gap-repair:native-grid-path:original": {
          caseCount: 1,
          medianRmseUv: 88.53,
          p75RmseUv: 88.53,
          riskRmseUv: 102.969,
          shrunkRmseUv: 69.972
        },
        "peer-gap-repair:probability-centroid:original": {
          caseCount: 1,
          medianRmseUv: 50.204,
          p75RmseUv: 50.204,
          riskRmseUv: 96.581,
          shrunkRmseUv: 63.584
        },
        "source-model:dynamic-path:annotation-masked": {
          caseCount: 7,
          medianRmseUv: 34.688,
          p75RmseUv: 673.416,
          riskRmseUv: 157.49,
          shrunkRmseUv: 47.843
        },
        "source-model:dynamic-path:original": {
          caseCount: 20,
          medianRmseUv: 42.029,
          p75RmseUv: 170.079,
          riskRmseUv: 80.404,
          shrunkRmseUv: 46.875
        },
        "source-model:probability-centroid:annotation-masked": {
          caseCount: 11,
          medianRmseUv: 94.498,
          p75RmseUv: 238.096,
          riskRmseUv: 122.729,
          shrunkRmseUv: 85.674
        },
        "source-model:probability-centroid:original": {
          caseCount: 49,
          medianRmseUv: 78.154,
          p75RmseUv: 160.589,
          riskRmseUv: 99.419,
          shrunkRmseUv: 77.052
        }
      },
      referenceMedianRmseUv: 66.26,
      referenceRiskRmseUv: 105.857,
      scoreableCandidateCount: 205
    }
  },
  profileId: "paired-truth-layout-artifact-risk-priors-v2",
  training: {
    pipelineContractVersion: 3,
    pipelineCommit: "6e3910827c617fc0034195eb5c15fa8061c5d6f3-dirty",
    heldoutUsed: false
  },
  version: 2
};

// src/lib/ecg-layouts.ts
var SUPPORTED_ECG_LAYOUTS = [
  "standard_3x4",
  "standard_6x2",
  "standard_12x1"
];
function normalizeSupportedEcgLayout(layout) {
  if (layout === "cabrera_12x1" || layout?.startsWith("cabrera_12x1_")) {
    return "standard_12x1";
  }
  return SUPPORTED_ECG_LAYOUTS.find(
    (candidate) => layout === candidate || layout?.startsWith(`${candidate}_`)
  );
}

// config/selector-parameter-contract.v1.json
var selector_parameter_contract_v1_default = {
  version: 1,
  keys: ["kind", "vectorizer", "inputVariant", "resampleSize", "labelThresh", "darkInkEnhancement", "darkInkSupportRadius", "upscaleToMaxDimension", "layoutConstraint", "selectionEligible", "capabilities"]
};

// src/lib/digitizer/selector-feature-identity.ts
function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)]));
  return value;
}
function selectorParameterSignature(parameters) {
  const fields = parameters;
  return JSON.stringify(canonical(Object.fromEntries(selector_parameter_contract_v1_default.keys.map((key) => [key, fields[key] ?? null]))));
}
function profileParameterCompatibility(profile, layout, candidate) {
  const gain = candidate.gainMmPerMv;
  if (gain !== void 0 && gain !== 10) return "incompatible";
  if (!profile) return "historical_unverified";
  if (profile.parameterContractVersion !== selector_parameter_contract_v1_default.version || JSON.stringify(profile.parameterKeys) !== JSON.stringify(selector_parameter_contract_v1_default.keys)) return "incompatible";
  const expected = selectorParameterSignature(candidate);
  const compatible = profile.parameterSignatures[`${layout}/${candidate.id}`]?.some((signature) => {
    try {
      return JSON.stringify(canonical(JSON.parse(signature))) === expected;
    } catch {
      return false;
    }
  });
  return compatible ? "compatible" : "incompatible";
}

// src/lib/digitizer/selector-calibration.ts
var layouts = candidate_selector_calibration_v2_default.layouts;
function selectorCalibrationEvidence(layout, candidate, preprocessing) {
  const calibrationContractVersion = candidate_selector_calibration_v2_default.training.pipelineContractVersion;
  const calibrationContractCompatible = calibrationContractVersion === DIGITIZER_SELECTOR_CALIBRATION_CONTRACT_VERSION;
  const normalizedLayout = normalizeSupportedEcgLayout(layout);
  const identity2 = candidate_selector_calibration_v2_default.training.reproducibility;
  const parameterCompatibility = profileParameterCompatibility(identity2, normalizedLayout, candidate);
  const calibration = normalizedLayout ? layouts[normalizedLayout] : void 0;
  const artifactContext = preprocessing ? selectorArtifactContext(preprocessing) : void 0;
  const contextCalibration = artifactContext ? calibration?.contexts?.[artifactContext] : void 0;
  if (!calibrationContractCompatible || !normalizedLayout || !calibration || parameterCompatibility === "incompatible") {
    return {
      parameterCompatibility,
      profileId: candidate_selector_calibration_v2_default.profileId,
      ...normalizedLayout ? { layout: normalizedLayout } : {},
      ...artifactContext ? { artifactContext } : {},
      ...artifactContext ? {
        contextSelectionEnabled: contextCalibration?.selection?.enabled === true
      } : {},
      source: "unavailable",
      priorRmseUv: 0,
      bestLayoutPriorRmseUv: 0,
      penalty: 0,
      trainingCaseCount: 0,
      trainingPipelineCommit: candidate_selector_calibration_v2_default.training.pipelineCommit,
      calibrationContractVersion,
      requiredCalibrationContractVersion: DIGITIZER_SELECTOR_CALIBRATION_CONTRACT_VERSION,
      priorsApplied: false,
      heldoutUsed: candidate_selector_calibration_v2_default.training.heldoutUsed,
      artifactContextSupported: Boolean(contextCalibration),
      exactCandidateCalibrated: false,
      calibrationConfidence: "uncalibrated",
      outOfDomainReasons: [
        ...parameterCompatibility === "incompatible" ? ["candidate-parameter-contract-mismatch"] : [],
        ...!calibrationContractCompatible ? ["pipeline-calibration-contract-mismatch"] : [],
        ...!normalizedLayout || !calibration ? ["layout-not-present-in-calibration-profile"] : [],
        ...artifactContext && !contextCalibration ? [`artifact-context-${artifactContext}-not-calibrated`] : []
      ]
    };
  }
  const family = candidateFamily(candidate);
  const contextCandidateEntry = contextCalibration?.candidates[candidate.id];
  const contextFamilyEntry = contextCalibration?.families[family];
  const contextSelectionEnabled = contextCalibration?.selection?.enabled === true;
  const useContext = Boolean(
    contextSelectionEnabled && (contextCandidateEntry ?? contextFamilyEntry)
  );
  const activeCalibration = useContext ? contextCalibration : calibration;
  const candidateEntry = useContext ? contextCandidateEntry : calibration.candidates[candidate.id];
  const familyEntry = useContext ? contextFamilyEntry : calibration.families[family];
  const entry = candidateEntry ?? familyEntry;
  const source = useContext ? candidateEntry ? "context-candidate" : "context-family" : candidateEntry ? "candidate" : familyEntry ? "family" : "layout-reference";
  const priorRmseUv = entry?.riskRmseUv ?? activeCalibration.referenceRiskRmseUv;
  const adequatelySupportedCandidatePriors = Object.values(
    activeCalibration.candidates
  ).filter(
    (candidatePrior) => candidatePrior.caseCount >= DIGITIZER_POLICY.minimumSelectorCalibrationCases
  );
  const bestLayoutPriorRmseUv = Math.min(
    activeCalibration.referenceRiskRmseUv,
    ...adequatelySupportedCandidatePriors.map(
      (candidatePrior) => candidatePrior.riskRmseUv
    )
  );
  const trainingCaseCount = entry?.caseCount ?? 0;
  const outOfDomainReasons = [];
  if (artifactContext && !contextCalibration) {
    outOfDomainReasons.push(`artifact-context-${artifactContext}-not-calibrated`);
  } else if (artifactContext && contextSelectionEnabled && !contextCandidateEntry && !contextFamilyEntry) {
    outOfDomainReasons.push("artifact-context-candidate-family-not-calibrated");
  }
  if (!entry) outOfDomainReasons.push("candidate-family-not-calibrated");
  if (entry && trainingCaseCount < DIGITIZER_POLICY.minimumSelectorCalibrationCases) {
    outOfDomainReasons.push("calibration-bucket-too-small");
  }
  const basePenalty = Math.round(
    Math.max(0, priorRmseUv - bestLayoutPriorRmseUv) * DIGITIZER_POLICY.selectorCalibrationPenaltyPerUv
  );
  const priorsApplied = outOfDomainReasons.length === 0;
  const penalty = priorsApplied ? basePenalty : 0;
  const calibrationConfidence = outOfDomainReasons.length > 0 ? "uncalibrated" : useContext ? "validation-activated-context" : "layout-only";
  return {
    parameterCompatibility,
    profileId: candidate_selector_calibration_v2_default.profileId,
    layout: normalizedLayout,
    ...artifactContext ? { artifactContext } : {},
    ...artifactContext ? { contextSelectionEnabled } : {},
    source,
    priorRmseUv,
    bestLayoutPriorRmseUv,
    penalty,
    trainingCaseCount,
    trainingPipelineCommit: candidate_selector_calibration_v2_default.training.pipelineCommit,
    calibrationContractVersion,
    requiredCalibrationContractVersion: DIGITIZER_SELECTOR_CALIBRATION_CONTRACT_VERSION,
    priorsApplied,
    heldoutUsed: candidate_selector_calibration_v2_default.training.heldoutUsed,
    artifactContextSupported: Boolean(contextCalibration),
    exactCandidateCalibrated: Boolean(
      useContext ? contextCandidateEntry : calibration.candidates[candidate.id]
    ),
    calibrationConfidence,
    outOfDomainReasons
  };
}
function selectorArtifactContext(preprocessing) {
  const artifact = preprocessing.artifactPreprocessing;
  const adaptive = preprocessing.adaptivePreprocessing;
  if (artifact?.screenArtifactLikely) return "screen";
  if (preprocessing.geometryCorrection?.applied) return "geometry";
  if (adaptive?.lowResolution) return "low-resolution";
  if (preprocessing.annotationMask.maskedPixels > 0) return "annotation";
  if (adaptive?.belowSharpnessFloor) return "blur";
  if (adaptive?.foregroundGridDegraded) return "degraded-raster";
  return "clean";
}
function candidateFamily(candidate) {
  return [
    candidateKind(candidate),
    candidate.vectorizer,
    candidate.inputVariant
  ].join(":");
}
var SELECTOR_CALIBRATION_PROFILE_ID = candidate_selector_calibration_v2_default.profileId;
var SELECTOR_CALIBRATION_TRAINING = candidate_selector_calibration_v2_default.training;

// src/lib/digitizer/publication-policy.ts
function resolvePublicationDecision({
  sourceTimingVerified,
  sourceVerified,
  adaptivePreprocessed,
  fused,
  safest,
  reviewableConstrained,
  supportedPartial,
  rankCandidate
}) {
  if (sourceTimingVerified !== void 0) {
    return selected("needs_review", "source_verified", sourceTimingVerified);
  }
  const completeCandidates = [];
  if (sourceVerified !== void 0) {
    completeCandidates.push({
      candidate: sourceVerified,
      reasonCode: "source_verified"
    });
  }
  if (adaptivePreprocessed !== void 0) {
    completeCandidates.push({
      candidate: adaptivePreprocessed,
      reasonCode: "adaptive_preprocessed"
    });
  }
  if (fused !== void 0) {
    completeCandidates.push({ candidate: fused, reasonCode: "lead_fusion" });
  }
  if (safest !== void 0) {
    completeCandidates.push({ candidate: safest, reasonCode: "peer_trusted" });
  }
  if (rankCandidate) {
    completeCandidates.sort(
      (first, second) => rankCandidate(first.candidate) - rankCandidate(second.candidate)
    );
  }
  const complete = completeCandidates[0];
  if (complete) {
    return selected("needs_review", complete.reasonCode, complete.candidate);
  }
  if (reviewableConstrained) {
    return selected(
      "needs_review",
      "reviewable_constrained",
      reviewableConstrained
    );
  }
  if (supportedPartial) {
    return {
      ...selected("partial", "supported_partial_layout", supportedPartial),
      partialLeadSelection: true
    };
  }
  return {
    outcome: "failed",
    reasonCode: "no_publishable_candidate",
    partialLeadSelection: false
  };
}
function selected(outcome, reasonCode, candidate) {
  return { outcome, reasonCode, candidate, partialLeadSelection: false };
}
function retainReviewableOutputWithAdvisoryQuality(decision, _inputQualityOutcome) {
  void _inputQualityOutcome;
  return decision;
}

// src/lib/digitizer.ts
var execFileAsync2 = (0, import_node_util8.promisify)(import_node_child_process6.execFile);
var DISAGREEMENT_THRESHOLD_UV = DIGITIZER_POLICY.disagreementThresholdUv;
var ALIGNMENT_RADIUS_SAMPLES = DIGITIZER_POLICY.alignmentRadiusSamples;
var ALIGNMENT_TIME_SCALES = DIGITIZER_POLICY.alignmentTimeScales;
var ALIGNMENT_TRIM_FRACTION = DIGITIZER_POLICY.alignmentTrimFraction;
var ALIGNMENT_SEARCH_MAX_SAMPLES = DIGITIZER_POLICY.alignmentSearchMaxSamples;
var MIN_SCORABLE_LEAD_SAMPLES = DIGITIZER_POLICY.minimumScorableLeadSamples;
var MIN_SCORABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumScorableLeadCoverage;
var MIN_PUBLISHABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumPublishableLeadCoverage;
var MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE = DIGITIZER_POLICY.minimumSourceVerifiedBoundaryCoverage;
var MIN_REVIEWABLE_LEAD_COVERAGE = DIGITIZER_POLICY.minimumReviewableLeadCoverage;
var MIN_REVIEW_LAYOUT_CONFIDENCE = DIGITIZER_POLICY.minimumReviewLayoutConfidence;
var MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE = DIGITIZER_POLICY.minimumNativeReviewLayoutConfidence;
var MIN_NATIVE_REVIEW_EVIDENCE_MEDIAN = DIGITIZER_POLICY.minimumNativeReviewEvidenceMedian;
var MIN_NATIVE_REVIEW_EVIDENCE_P10 = DIGITIZER_POLICY.minimumNativeReviewEvidenceP10;
var LOW_RESOLUTION_NATIVE_CORROBORATION_MAX_DIMENSION = DIGITIZER_POLICY.lowResolutionNativeMaxDimension;
var LOW_RESOLUTION_NATIVE_CORROBORATION_MEDIAN_RMSE_UV = DIGITIZER_POLICY.lowResolutionNativeMedianRmseUv;
var LOW_RESOLUTION_NATIVE_CORROBORATION_LEAD_RMSE_UV = DIGITIZER_POLICY.lowResolutionNativeLeadRmseUv;
var LOW_RESOLUTION_NATIVE_CORROBORATION_MINIMUM_LEADS = DIGITIZER_POLICY.lowResolutionNativeMinimumLeads;
var LOW_RESOLUTION_NATIVE_CORROBORATION_JUMP_MARGIN = DIGITIZER_POLICY.lowResolutionNativeJumpMargin;
var MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE = DIGITIZER_POLICY.minimumGeometry3x4Confidence;
var MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE = DIGITIZER_POLICY.minimumGeometry6x2Confidence;
var MIN_REVIEW_LAYOUT_LEAD_FRACTION = DIGITIZER_POLICY.minimumReviewLayoutLeadFraction;
var MIN_ROBUST_LEAD_AMPLITUDE_UV = DIGITIZER_POLICY.minimumRobustLeadAmplitudeUv;
var CONSTRAINED_PANEL_START_MASK_FRACTION = DIGITIZER_POLICY.constrainedPanelStartMaskFraction;
var CONSTRAINED_PANEL_END_MASK_FRACTION = DIGITIZER_POLICY.constrainedPanelEndMaskFraction;
var MIN_NATIVE_MODEL_INPUT_DIMENSION = DIGITIZER_POLICY.minimumNativeModelInputDimension;
var ANNOTATION_OUTPUT_MARGIN_FRACTION = DIGITIZER_POLICY.annotationOutputMarginFraction;
var BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION = DIGITIZER_POLICY.blueAnnotationOutputMarginFraction;
var LEAD_FUSION_CANDIDATE_ID = "lead-fusion";
var PEER_GAP_REPAIR_CANDIDATE_ID = "peer-gap-repair";
var MAX_PEER_GAP_REPAIR_SAMPLES = DIGITIZER_POLICY.maximumPeerGapRepairSamples;
var SIX_BY_TWO_RHYTHM_COMPOSITE_PREFIX = "six-by-two-rhythm-composite";
var LABEL_CONFIRMED_RETRY_LAYOUTS = [
  "standard_3x4_with_r1",
  "standard_3x4_with_r2",
  "standard_3x4_with_r3",
  "cabrera_12x1",
  "standard_6x1_limb_constrained",
  "cabrera_6x1_limb_constrained",
  "precordial_6x1_constrained"
];
var PAPER_RENDERER_PATH = import_node_path8.default.join(RESOURCE_ROOT, "output", "render_digitized_paper.py");
var INPUT_PREPARER_PATH = import_node_path8.default.join(RESOURCE_ROOT, "scripts", "prepare_ecg_input.py");
var LAYOUT_DETECTOR_PATH = import_node_path8.default.join(RESOURCE_ROOT, "scripts", "detect_ecg_layout.py");
var NATIVE_GRID_DIGITIZER_PATH = import_node_path8.default.join(
  /*turbopackIgnore: true*/
  RESOURCE_ROOT,
  "ecg_pipeline",
  "native_grid_digitizer.py"
);
var RELIABLE_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layouts_reliable.yml"
);
var STANDARD_3X4_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_3x4.yml"
);
var STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_3x4_with_r1.yml"
);
var STANDARD_6X2_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_6x2.yml"
);
var STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_6x2_with_r1_ignored.yml"
);
var STANDARD_12X1_LAYOUT_CONFIG_PATH = import_node_path8.default.join(
  RESOURCE_ROOT,
  "ecg_pipeline",
  "lead_layout_standard_12x1.yml"
);
var DIRECT_DIGITIZER_EXTENSIONS = [".png", ".jpg", ".jpeg"];
var CONVERTIBLE_DIGITIZER_EXTENSIONS = [".webp", ".tif", ".tiff"];
var NEURAL_INFERENCE_CONCURRENCY = parseBoundedInteger(
  process.env.ECG_DIGITIZER_NEURAL_CONCURRENCY,
  1,
  1,
  8
);
var NATIVE_EXTRACTION_CONCURRENCY = parseBoundedInteger(
  process.env.ECG_DIGITIZER_NATIVE_CONCURRENCY,
  1,
  1,
  4
);
var PREPROCESSING_PERMITS = parseBoundedInteger(
  process.env.ECG_DIGITIZER_PREPROCESSING_PERMITS,
  3,
  1,
  8
);
var PREPROCESSING_ATTEMPTS = [3200, 2400];
var PREPROCESSING_TIMEOUT_MS = 18e4;
var LAYOUT_DETECTION_TIMEOUT_MS = 18e4;
var SOURCE_LABEL_GRID_NATIVE_TIMEOUT_MS = 18e4;
var AsyncSemaphore = class {
  constructor(limit) {
    this.limit = limit;
    this.active = 0;
    this.waiting = [];
  }
  acquire(requestedWeight = 1) {
    const weight = Math.max(1, Math.min(this.limit, requestedWeight));
    if (this.waiting.length === 0 && this.active + weight <= this.limit) {
      this.active += weight;
      return Promise.resolve(this.releaseFunction(weight));
    }
    return new Promise((resolve) => this.waiting.push({ weight, resolve }));
  }
  releaseFunction(weight) {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.active -= weight;
      while (this.waiting.length > 0) {
        const next = this.waiting[0];
        if (this.active + next.weight > this.limit) break;
        this.waiting.shift();
        this.active += next.weight;
        next.resolve(this.releaseFunction(next.weight));
      }
    };
  }
};
var neuralInferenceSemaphore = new AsyncSemaphore(
  NEURAL_INFERENCE_CONCURRENCY
);
var nativeExtractionSemaphore = new AsyncSemaphore(
  NATIVE_EXTRACTION_CONCURRENCY
);
var preprocessingSemaphore = new AsyncSemaphore(PREPROCESSING_PERMITS);
function parseBoundedInteger(value, fallback, minimum, maximum) {
  const parsed = value ? Number.parseInt(value, 10) : fallback;
  return Number.isSafeInteger(parsed) && parsed >= minimum && parsed <= maximum ? parsed : fallback;
}
var LEAD_ALIGNMENT_RMSE_CACHE = /* @__PURE__ */ new WeakMap();
function subprocessEnvironment(device, hostPlatform = process.platform) {
  const environment = { ...process.env };
  delete environment.CUES_ECG_DIGITIZER_WORKER_SECRET;
  environment.MPLBACKEND = "Agg";
  environment.MPLCONFIGDIR ||= import_node_path8.default.join(WORKSPACE_ROOT, ".cache", "matplotlib");
  environment.PYTHONPATH = [RESOURCE_ROOT, environment.PYTHONPATH].filter(Boolean).join(import_node_path8.default.delimiter);
  if (hostPlatform === "darwin" && device === "cpu") {
    environment.MallocLargeCache = "0";
  }
  return environment;
}
async function digitizeRun(run, options = {}) {
  const inputAsset = run.assets.input;
  if (!inputAsset) {
    return {
      status: "failed",
      message: "No uploaded ECG file was found for this run.",
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  let verifiedSourceSha256;
  try {
    const verifiedSource = await readVerifiedRunSource(run);
    verifiedSourceSha256 = verifiedSource.sha256;
  } catch (error) {
    return {
      status: "failed",
      message: error instanceof Error ? `Source integrity verification failed: ${error.message}` : "Source integrity verification failed.",
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  const cleanroomOnly = process.env.WAVEPARSE_CLEANROOM_ONLY === "1";
  if (cleanroomOnly && (options.candidateMode === "trace" || options.candidateMode === "exhaustive")) {
    return {
      status: "failed",
      message: "Legacy provisional trace mode was removed in WaveParse v0.5.0+ with the Open-ECG-Digitizer fallback; use default production mode.",
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  if (options.candidateMode !== "trace" && options.candidateMode !== "exhaustive") {
    const neuralStarted = performance.now();
    const neuralResult = await tryNeuralDigitizeRun(run, verifiedSourceSha256, {
      signal: options.signal,
      quality: options.quality,
      workerSession: options.workerSession,
      onResolvedDevice: options.onResolvedDevice
    });
    if (neuralResult) {
      options.onStage?.("neural_3x4_digitizer", performance.now() - neuralStarted);
      return neuralResult;
    }
    if (cleanroomOnly) {
      return {
        status: "failed",
        message: "WaveParse clean-room MIT digitization did not produce a usable result; source image preserved.",
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
    }
  }
  const availabilityMessage = await checkDigitizerAvailable();
  if (availabilityMessage) {
    return {
      status: "pending_digitizer",
      message: availabilityMessage,
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  let device;
  try {
    device = await resolveDigitizerDevice();
  } catch (error) {
    return {
      status: "failed",
      message: error instanceof Error ? `Digitizer compute device configuration failed: ${error.message}` : "Digitizer compute device configuration failed.",
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  let prepared;
  const preparationStarted = performance.now();
  try {
    prepared = await prepareRunInput(run, inputAsset, options.signal);
    if (prepared.report.sourceSha256 !== verifiedSourceSha256) {
      throw new Error(
        "The source image changed after admission and before deterministic preparation completed."
      );
    }
  } catch (error) {
    return {
      status: "failed",
      message: error instanceof Error ? `Deterministic input preparation failed: ${error.message}` : "Deterministic input preparation failed.",
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  options.onStage?.("preprocessing", performance.now() - preparationStarted);
  const exhaustiveMode = options.candidateMode === "exhaustive";
  const layoutStarted = performance.now();
  const geometry = await detectLayoutGeometry(prepared, options.signal);
  options.onStage?.("ocr_and_layout", performance.now() - layoutStarted);
  if (options.candidateMode === "trace") {
    const started = performance.now();
    const candidates2 = await collectProvisionalTraceCandidates(
      buildProvisionalTracePlan(prepared.report, geometry, device),
      (config) => runCandidate(run, prepared, config, options.signal, geometry, true),
      expectedProvisionalLeads(geometry),
      options.signal
    );
    options.onStage?.("provisional_trace_search", performance.now() - started);
    const failure = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed",
        reasonCode: "semantic_identity_unconfirmed"
      },
      message: "Provisional tracing requires source comparison before measurements.",
      digitizer: { engine: "Open-ECG-Digitizer", candidates: candidates2.map(publicCandidate) },
      assets: { ...run.assets, ...await preprocessingRunAssets(prepared) },
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    return await retainFailedRunPhotoDiagnostic(run, prepared, failure, options, candidates2) ?? failure;
  }
  const planning = analyzeCandidatePlanningContext(prepared.report, geometry);
  const calibrationBlock = calibrationPublicationBlock(geometry.calibration);
  const {
    adaptivePreprocessingEligible,
    lowResolutionNativeUpscaleTarget,
    constrainedInputVariant,
    nativeGridLayout,
    nativeGridInputVariant
  } = planning;
  const [
    nativeGridCandidate,
    preprocessedNativeGridCandidate,
    upscaledPreprocessedNativeGridCandidate
  ] = nativeGridLayout ? await Promise.all([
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
    exhaustiveMode || adaptivePreprocessingEligible ? runNativeGridCandidate(
      run,
      prepared,
      geometry,
      "preprocessed",
      nativeGridLayout,
      true,
      adaptivePreprocessingEligible,
      options.signal
    ) : Promise.resolve(void 0),
    adaptivePreprocessingEligible && lowResolutionNativeUpscaleTarget ? runNativeGridCandidate(
      run,
      prepared,
      geometry,
      "preprocessed",
      nativeGridLayout,
      true,
      adaptivePreprocessingEligible,
      options.signal,
      lowResolutionNativeUpscaleTarget
    ) : Promise.resolve(void 0)
  ]) : [void 0, void 0, void 0];
  const nativeGridCandidates = [
    nativeGridCandidate,
    preprocessedNativeGridCandidate,
    upscaledPreprocessedNativeGridCandidate
  ].filter((candidate) => Boolean(candidate));
  const nativeGridStructurallyComplete = nativeGridCandidates.some(
    (candidate) => candidate.sourceFidelity?.passed && ECG_LEADS.every((lead) => candidateHasPublishableLead(candidate, lead))
  );
  const candidates = [...nativeGridCandidates];
  const sourceCalibration = validatedCalibration(geometry);
  let productionNeuralCandidateCount = 0;
  const runProductionCandidate = async (candidate) => {
    if (!exhaustiveMode && productionNeuralCandidateCount >= DIGITIZER_POLICY.maximumProductionNeuralCandidates) {
      return void 0;
    }
    productionNeuralCandidateCount += 1;
    return runCandidate(
      run,
      prepared,
      {
        ...candidate,
        ...sourceCalibration && sourceCalibration.gainMmPerMv !== 10 ? { gainMmPerMv: sourceCalibration.gainMmPerMv } : {},
        planningPhase: candidate.planningPhase ?? (exhaustiveMode ? "exhaustive" : "recovery"),
        scheduleReason: candidate.scheduleReason ?? (exhaustiveMode ? "exhaustive candidate" : "dynamic specialist recovery within the production budget")
      },
      options.signal,
      geometry
    );
  };
  const primaryPlan = buildPrimaryCandidatePlan({
    context: planning,
    geometry,
    exhaustiveMode,
    device,
    annotationMasked: prepared.report.annotationMask.maskedPixels > 0
  });
  const corePlan = primaryPlan.filter((candidate) => candidatePlanningPhase(candidate) === "core").slice(0, DIGITIZER_POLICY.maximumProductionCoreCandidates);
  const expandedPlan = primaryPlan.filter(
    (candidate) => candidatePlanningPhase(candidate) !== "core"
  );
  for (const candidate of corePlan) {
    const result2 = await runProductionCandidate({
      ...candidate,
      planningPhase: candidatePlanningPhase(candidate),
      scheduleReason: candidateScheduleReason(candidate, planning)
    });
    if (result2) candidates.push(result2);
  }
  const coreAgreementReached = hasIndependentCompleteAgreement(candidates);
  if (exhaustiveMode || !coreAgreementReached) {
    for (const candidate of expandedPlan) {
      const result2 = await runProductionCandidate({
        ...candidate,
        planningPhase: candidatePlanningPhase(candidate),
        scheduleReason: candidateScheduleReason(candidate, planning)
      });
      if (result2) candidates.push(result2);
    }
  }
  const defaultCandidate = candidates.find(
    (candidate) => isBaselineSourceModelCandidate(candidate.parameters)
  );
  if (exhaustiveMode || !nativeGridStructurallyComplete && defaultCandidate?.status === "completed" && !defaultCandidate.qa?.passed) {
    const thresholdRetry = await runProductionCandidate({
      kind: "source-model",
      id: "label-thresh-005",
      label: "Retry: lower signal threshold",
      resampleSize: 1500,
      labelThresh: 0.05,
      inputVariant: "original",
      vectorizer: "probability-centroid",
      device
    });
    if (thresholdRetry) candidates.push(thresholdRetry);
  }
  if (!exhaustiveMode) {
    for (const layoutConstraint of LABEL_CONFIRMED_RETRY_LAYOUTS) {
      const hint = candidates.filter(
        (candidate) => candidate.status === "completed" && normalizeQaLayout(candidate.layout) === normalizeQaLayout(layoutConstraint) && Number.isFinite(candidate.layoutCost) && (candidate.layoutCost ?? Number.POSITIVE_INFINITY) <= 0.75
      ).sort(
        (a, b) => (a.layoutCost ?? Number.POSITIVE_INFINITY) - (b.layoutCost ?? Number.POSITIVE_INFINITY) || a.score - b.score
      )[0];
      if (!hint) continue;
      const inputVariant = hint.parameters.inputVariant === "preprocessed" && hint.parameters.adaptivePreprocessingEligible !== true ? constrainedInputVariant : hint.parameters.inputVariant ?? constrainedInputVariant;
      for (const retry of [
        {
          suffix: "centroid-1500",
          resampleSize: 1500,
          vectorizer: "probability-centroid"
        },
        {
          suffix: "path-2200",
          resampleSize: 2200,
          vectorizer: "dynamic-path"
        }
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
          ...inputVariant === "preprocessed" ? {
            adaptivePreprocessingEligible: hint.parameters.adaptivePreprocessingEligible
          } : {},
          inputVariant,
          vectorizer: retry.vectorizer,
          device
        });
        if (layoutRetry) candidates.push(layoutRetry);
      }
    }
  }
  if (exhaustiveMode || !candidates.some(candidateHasAllScorableLeads)) {
    if (geometry.layoutHint === "standard_6x2_with_r1_ignored") {
      if (exhaustiveMode || !nativeGridCandidate?.sourceFidelity?.passed) {
        const cropBoxes = sixByTwoPanelCropBoxes(prepared.report, geometry);
        const fallbackGroups = [
          {
            suffix: "path-local-ink-24-1500",
            vectorizer: "dynamic-path",
            darkInkEnhancement: true,
            darkInkSupportRadius: 24,
            labelThresh: void 0
          },
          {
            suffix: "path-local-ink-40-1500",
            vectorizer: "dynamic-path",
            darkInkEnhancement: true,
            darkInkSupportRadius: 40,
            labelThresh: 0.02
          }
        ];
        for (const fallback of fallbackGroups) {
          const left = await runProductionCandidate({
            kind: "panel-component",
            id: `six-by-two-rhythm-limb-${fallback.suffix}`,
            label: "6 \xD7 2 + rhythm left-panel extraction",
            resampleSize: 1500,
            upscaleToMaxDimension: 1500,
            darkInkEnhancement: fallback.darkInkEnhancement,
            darkInkSupportRadius: fallback.darkInkSupportRadius,
            ...fallback.labelThresh !== void 0 ? { labelThresh: fallback.labelThresh } : {},
            layoutConstraint: "standard_6x1_limb_constrained",
            maximumLayoutCost: 1,
            cropBox: cropBoxes.left,
            inputVariant: constrainedInputVariant,
            vectorizer: fallback.vectorizer,
            device
          });
          const right = await runProductionCandidate({
            kind: "panel-component",
            id: `six-by-two-rhythm-precordial-${fallback.suffix}`,
            label: "6 \xD7 2 + rhythm right-panel extraction",
            resampleSize: 1500,
            upscaleToMaxDimension: 1500,
            darkInkEnhancement: fallback.darkInkEnhancement,
            darkInkSupportRadius: fallback.darkInkSupportRadius,
            ...fallback.labelThresh !== void 0 ? { labelThresh: fallback.labelThresh } : {},
            layoutConstraint: "precordial_6x1_constrained",
            maximumLayoutCost: 1,
            cropBox: cropBoxes.right,
            inputVariant: constrainedInputVariant,
            vectorizer: fallback.vectorizer,
            device
          });
          if (!left || !right) break;
          candidates.push(left, right);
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
              signal: options.signal
            })
          );
        }
      }
    }
  }
  if (!exhaustiveMode && !candidates.some(candidateHasAllScorableLeads) && geometry.compoundPanels && geometry.compoundPanels.confidence >= 0.08) {
    const panels = geometry.compoundPanels;
    for (const limbConvention of ["standard", "cabrera"]) {
      const limbConstraint = limbConvention === "cabrera" ? "cabrera_6x1_limb_constrained" : "standard_6x1_limb_constrained";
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
        device
      });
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
        device
      });
      if (!limb || !precordial) break;
      candidates.push(limb, precordial);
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
          targetLayout: panels.orientation === "stacked" ? "standard_12x1" : "standard_6x2",
          label: `${limbConvention === "cabrera" ? "Cabrera" : "Standard"} limb/precordial panel composite`
        })
      );
    }
  }
  if (!candidates.some(candidateHasAllScorableLeads)) {
    for (const proposal of deterministicCropProposals(prepared.report, geometry)) {
      for (const variant of [
        {
          suffix: "centroid-1500",
          label: "centroid",
          resampleSize: 1500,
          vectorizer: "probability-centroid",
          darkInkEnhancement: false
        },
        {
          suffix: "path-2200",
          label: "source-ink path",
          resampleSize: 2200,
          vectorizer: "dynamic-path",
          darkInkEnhancement: true
        }
      ]) {
        const cropCandidate = await runProductionCandidate({
          kind: "crop-proposal",
          id: `crop-${proposal.id}-${variant.suffix}`,
          label: `${proposal.label} ${variant.label} extraction`,
          resampleSize: variant.resampleSize,
          upscaleToMaxDimension: variant.resampleSize,
          ...variant.darkInkEnhancement ? { darkInkEnhancement: true } : {},
          cropBox: proposal.cropBox,
          selectionEligible: proposal.selectionEligible,
          inputVariant: constrainedInputVariant,
          vectorizer: variant.vectorizer,
          device
        });
        if (cropCandidate) candidates.push(cropCandidate);
      }
    }
  }
  const completedCandidates = candidates.filter(
    (candidate) => candidate.status === "completed" && candidate.canonicalPath
  );
  if (calibrationBlock) {
    const failure = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed",
        reasonCode: calibrationBlock
      },
      message: "The ECG speed or gain is unresolved. Recovered traces require calibration review before measurements.",
      digitizer: { engine: "Open-ECG-Digitizer", candidates: candidates.map(publicCandidate), evidence: buildPipelineEvidence({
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
        reasonCode: calibrationBlock,
        stability: notRequiredStabilityEvidence()
      }) },
      assets: { ...run.assets, ...await preprocessingRunAssets(prepared) },
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates);
  }
  if (completedCandidates.length === 0) {
    const preprocessingAssets2 = await preprocessingRunAssets(prepared);
    const evidence2 = buildPipelineEvidence({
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
      stability: notRequiredStabilityEvidence()
    });
    const failure = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: "failed",
        reasonCode: "no_publishable_candidate"
      },
      message: "Open-ECG-Digitizer did not produce a usable canonical CSV.",
      digitizer: {
        engine: "Open-ECG-Digitizer",
        candidates: candidates.map(publicCandidate),
        evidence: evidence2
      },
      assets: {
        ...run.assets,
        ...preprocessingAssets2
      },
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates);
  }
  const selectionRecorder = new SelectionEvidenceRecorder();
  selectionRecorder.candidates.push(...candidates.filter((candidate) => candidate.status !== "completed").map((candidate) => ({ candidateId: candidate.id, status: candidate.status, eligible: false, reason: "not-completed" })));
  const selectionCandidates = completedCandidates.filter((candidate) => {
    const ineligible = candidateSelectionIneligibility(candidate);
    const eligible = ineligible === void 0 || hasLowResolutionNativeTraceCorroboration(candidate, completedCandidates, prepared.report);
    selectionRecorder.candidates.push({
      candidateId: candidate.id,
      status: candidate.status,
      eligible,
      reason: ineligible === void 0 ? "ordinary-eligibility" : eligible ? "low-resolution-native-corroboration" : ineligible
    });
    return eligible;
  });
  selectionRecorder.observe(selectionCandidates, "publication-selection");
  applyCandidateDisagreementScores(selectionCandidates);
  const gapRepairCandidate = await buildPeerGapRepairCandidate(
    run,
    selectionCandidates,
    prepared.report
  );
  if (gapRepairCandidate) {
    candidates.push(gapRepairCandidate);
    completedCandidates.push(gapRepairCandidate);
    selectionCandidates.push(gapRepairCandidate);
    selectionRecorder.candidates.push({
      candidateId: gapRepairCandidate.id,
      status: gapRepairCandidate.status,
      eligible: true,
      reason: "constructed-peer-gap-repair"
    });
    applyCandidateDisagreementScores(selectionCandidates);
  }
  const fusedCandidate = await buildLeadFusionCandidate(
    run,
    selectionCandidates,
    prepared.report,
    selectionRecorder
  );
  if (fusedCandidate) {
    candidates.push(fusedCandidate);
    completedCandidates.push(fusedCandidate);
    selectionCandidates.push(fusedCandidate);
    selectionRecorder.candidates.push({
      candidateId: fusedCandidate.id,
      status: fusedCandidate.status,
      eligible: true,
      reason: "constructed-lead-fusion"
    });
  }
  const sourceVerifiedCandidate = selectionCandidates.filter(
    (candidate) => candidate.sourceFidelity?.passed && ECG_LEADS.every(
      (lead) => candidateHasTrustedLead(candidate, selectionCandidates, lead)
    )
  ).sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  )[0];
  const sourceTimingVerifiedCandidate = selectionCandidates.filter((candidate) => candidateHasTrustedSourceGridTiming(candidate, selectionCandidates)).sort((a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id))[0];
  const adaptivePreprocessedCandidate = selectAdaptivePreprocessedCandidate(selectionCandidates);
  const publishableFusedCandidate = fusedCandidate && candidateHasAllScorableLeads(fusedCandidate) ? fusedCandidate : void 0;
  const hasPrimarySelection = Boolean(
    sourceVerifiedCandidate || adaptivePreprocessedCandidate || publishableFusedCandidate
  );
  const safestCandidate = selectSafestCandidate(
    selectionCandidates,
    prepared.report
  );
  const reviewableCandidate = hasPrimarySelection || safestCandidate ? void 0 : selectReviewableConstrainedCandidate(selectionCandidates);
  const partialCandidate = hasPrimarySelection || safestCandidate || reviewableCandidate ? void 0 : selectPartialLeadCandidate(selectionCandidates);
  const decision = retainReviewableOutputWithAdvisoryQuality(
    resolvePublicationDecision({
      sourceTimingVerified: sourceTimingVerifiedCandidate,
      sourceVerified: sourceVerifiedCandidate,
      adaptivePreprocessed: adaptivePreprocessedCandidate,
      fused: publishableFusedCandidate,
      safest: safestCandidate,
      reviewableConstrained: reviewableCandidate,
      supportedPartial: partialCandidate,
      rankCandidate: candidatePublicationRank
    }),
    prepared.report.inputQuality?.outcome
  );
  const selectionDiagnostics = selectionRecorder.snapshot({
    outcome: decision.outcome,
    reasonCode: decision.reasonCode,
    ...decision.outcome === "failed" ? {} : { candidateId: decision.candidate.id }
  });
  if (decision.outcome === "failed") {
    const semanticIdentityUnconfirmed = Boolean(
      decision.reasonCode === "no_publishable_candidate" && selectionCandidates.some(candidateHasAllScorableLeads) && !selectionCandidates.some(candidateHasExplicitSemanticLayoutEvidence)
    );
    const failureReasonCode = semanticIdentityUnconfirmed ? "semantic_identity_unconfirmed" : decision.reasonCode;
    const preprocessingAssets2 = await preprocessingRunAssets(prepared);
    const evidence2 = buildPipelineEvidence({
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
      selectionDiagnostics
    });
    const failure = {
      status: "failed",
      publicationDecision: {
        policyId: DIGITIZER_POLICY_ID,
        policyVersion: DIGITIZER_POLICY_VERSION,
        outcome: decision.outcome,
        reasonCode: failureReasonCode
      },
      message: semanticIdentityUnconfirmed ? "Open-ECG-Digitizer recovered candidate traces, but no value-aware label recognizer confirmed the printed lead names and order. No quantitative CSV was published." : "Open-ECG-Digitizer produced candidate CSVs, but no candidate satisfied the per-lead publication requirements for coverage, gap safety, and cross-candidate agreement. No digitized output was published.",
      digitizer: {
        engine: "Open-ECG-Digitizer",
        candidates: candidates.map(publicCandidate),
        evidence: evidence2
      },
      assets: {
        ...run.assets,
        ...preprocessingAssets2
      },
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    return retainFailedRunPhotoDiagnostic(run, prepared, failure, options, completedCandidates);
  }
  const selected2 = decision.candidate;
  const stabilityResult = await confirmBorderlineMpsSelection({
    run,
    prepared,
    geometry,
    selected: selected2,
    selectionCandidates,
    decisionOutcome: decision.outcome,
    decisionReasonCode: decision.reasonCode,
    exhaustiveMode,
    signal: options.signal
  });
  candidates.push(...stabilityResult.candidates);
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
    selected: selected2,
    reasonCode: stabilityResult.confirmed ? decision.reasonCode : "unstable_neural_confirmation",
    stability: stabilityResult.evidence,
    selectionDiagnostics
  });
  const publicationReasonCode = stabilityResult.confirmed ? decision.reasonCode : "unstable_neural_confirmation";
  const exportStarted = performance.now();
  const published = await publishSelectedCandidate(
    run,
    selected2,
    candidates,
    prepared,
    geometry,
    evidence,
    decision.outcome === "needs_review",
    publicationReasonCode,
    options.signal
  );
  const preprocessingAssets = await preprocessingRunAssets(prepared);
  options.onStage?.("export_and_provenance", performance.now() - exportStarted);
  const publicCandidates = candidates.map((candidate) => ({
    ...publicCandidate(candidate),
    selected: candidate.id === selected2.id
  }));
  const result = {
    status: decision.outcome,
    publicationDecision: {
      policyId: DIGITIZER_POLICY_ID,
      policyVersion: DIGITIZER_POLICY_VERSION,
      outcome: decision.outcome,
      reasonCode: publicationReasonCode,
      candidateId: selected2.id
    },
    message: !stabilityResult.confirmed && decision.outcome === "needs_review" ? `The ECG Digitizer retained all 12 expected trace positions as a lower-confidence quantitative output. Repeat neural confirmation was not fully stable; compare the overlay and uncertainty file with the source before use.` : decision.outcome === "partial" ? decision.reasonCode === "input_quality_review_only" ? `The ECG Digitizer produced a diagnostic review view for the ${selected2.layout ?? "ECG"} layout, but the source has a detected screen or glare artifact. No quantitative CSV was published.` : decision.partialLeadSelection ? `The ECG Digitizer recognized a ${selected2.layout ?? "partial-lead"} source and produced a diagnostic review view. Because the expected 12 leads are not present, no quantitative CSV was published.` : selected2.sourceFidelity?.passed ? `The ECG Digitizer recognized the ${selected2.layout ?? "ECG"} layout and produced a source-verified diagnostic review view. This result did not satisfy the quantitative publication threshold, so no CSV was published.` : `The ECG Digitizer recognized the ${selected2.layout ?? "ECG"} layout and produced a label-corroborated diagnostic review view. This result did not satisfy the quantitative publication threshold, so no CSV was published.` : selected2.qa?.passed ? `The ECG Digitizer completed locally. Selected ${selected2.label}; visual review is required.` : `The ECG Digitizer completed locally, but QA flagged ${selected2.qa?.warnings.length ?? 0} issue(s).`,
    layout: selected2.layout,
    layoutCost: selected2.layoutCost,
    ...decision.outcome === "needs_review" ? {
      sampleRateHz: SAMPLE_RATE_HZ,
      effectiveSampleRateHz: selected2.effectiveSampleRateHz
    } : {},
    ...validatedCalibration(geometry) ? {
      paperSpeedMmPerSecond: validatedCalibration(geometry)?.paperSpeedMmPerSecond,
      gainMmPerMv: validatedCalibration(geometry)?.gainMmPerMv,
      calibrationConfidence: validatedCalibration(geometry)?.confidence
    } : {},
    leadCount: decision.outcome === "needs_review" ? ECG_LEADS.length : expectedLayoutLeads(selected2.layout).length,
    selectedCandidateId: selected2.id,
    digitizer: {
      engine: "Open-ECG-Digitizer",
      selectedCandidateId: selected2.id,
      candidates: publicCandidates,
      evidence
    },
    assets: {
      ...decision.outcome === "needs_review" ? run.assets : assetsWithoutQuantitativeOutputs(run.assets),
      ...preprocessingAssets,
      ...published.assets
    },
    reliability: published.reliability,
    updatedAt: (/* @__PURE__ */ new Date()).toISOString()
  };
  return await retainRunCandidateTrace(run, prepared, result, options, completedCandidates) ?? result;
}
async function retainRunCandidateTrace(run, prepared, failure, options, candidates) {
  const started = performance.now();
  const recovered = await retainCandidateTraceDiagnostic(failure, {
    candidates: candidates.map((candidate) => ({
      id: candidate.id,
      status: candidate.status,
      canonicalPath: candidate.canonicalPath,
      diagnosticPath: candidate.diagnosticPath,
      decoderCoordinatePath: candidate.decoderCoordinatePath,
      panelObservationPath: candidate.panelObservationPath,
      rank: candidatePublicationRank(candidate),
      summary: publicCandidate(candidate),
      preparation: candidate.inputPreparation
    })),
    originalSourcePath: prepared.sourcePath,
    sourceSha256: prepared.report.sourceSha256,
    runDirectory: runDirectory2(run.id),
    python: openEcgPythonPath(),
    environment: subprocessEnvironment("cpu"),
    resourceRoot: RESOURCE_ROOT,
    signal: options.signal,
    asset: assetFromAbsolutePath
  });
  if (recovered) {
    options.onStage?.("candidate_trace_recovery", performance.now() - started);
  }
  return recovered;
}
async function retainFailedRunPhotoDiagnostic(run, prepared, failure, options, candidates = []) {
  const recovered = await retainRunCandidateTrace(run, prepared, failure, options, candidates);
  if (recovered) return recovered;
  const started = performance.now();
  const result = await retainSourcePhotoDiagnostic(failure, {
    workingSourcePath: prepared.workingSourcePath,
    originalSourcePath: prepared.sourcePath,
    imageSize: [
      prepared.report.workingImage?.width ?? prepared.report.source.width,
      prepared.report.workingImage?.height ?? prepared.report.source.height
    ],
    sourceSha256: prepared.report.sourceSha256,
    runDirectory: runDirectory2(run.id),
    python: openEcgPythonPath(),
    resourceRoot: RESOURCE_ROOT,
    environment: subprocessEnvironment("cpu"),
    signal: options.signal,
    acquire: () => nativeExtractionSemaphore.acquire(),
    asset: assetFromAbsolutePath
  });
  options.onStage?.("source_photo_diagnostic", performance.now() - started);
  return result;
}
function assetsWithoutQuantitativeOutputs(assets) {
  const reviewAssets = { ...assets };
  delete reviewAssets.canonicalCsv;
  delete reviewAssets.segmentsCsv;
  delete reviewAssets.uncertaintyCsv;
  delete reviewAssets.segmentMapJson;
  delete reviewAssets.coordinateEvidence;
  delete reviewAssets.sourceTimeEvidence;
  delete reviewAssets.paperRender;
  return reviewAssets;
}
async function checkDigitizerAvailable() {
  const openEcgDir = openEcgDirPath();
  const pythonPath = openEcgPythonPath();
  const requiredPaths = [
    openEcgDir,
    pythonPath,
    import_node_path8.default.join(openEcgDir, "weights", "unet_weights_07072025.pt"),
    import_node_path8.default.join(openEcgDir, "weights", "lead_name_unet_weights_07072025.pt"),
    RELIABLE_LAYOUT_CONFIG_PATH,
    STANDARD_3X4_LAYOUT_CONFIG_PATH,
    STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH,
    STANDARD_6X2_LAYOUT_CONFIG_PATH,
    STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH,
    STANDARD_12X1_LAYOUT_CONFIG_PATH
  ];
  for (const requiredPath of requiredPaths) {
    try {
      await import_node_fs9.promises.access(requiredPath);
    } catch {
      return "Input saved locally. Open-ECG-Digitizer is not set up under .external/open-ecg-digitizer, so automatic extraction was skipped.";
    }
  }
  return null;
}
async function runCandidate(run, prepared, candidate, signal, geometry, provisionalOperation = false) {
  assertProvisionalLayoutHint(candidate, provisionalOperation);
  const startedAt = performance.now();
  const inputPath = candidateInputPath(prepared, candidate.inputVariant);
  const candidateDir = import_node_path8.default.join(
    /* turbopackIgnore: true */
    runDirectory2(run.id),
    "candidates",
    candidate.id
  );
  const candidateInputDir = import_node_path8.default.join(
    /* turbopackIgnore: true */
    runDirectory2(run.id),
    "candidate-inputs",
    candidate.id
  );
  const configPath = import_node_path8.default.join(candidateDir, "open_ecg_config.yml");
  const localPath = relativePath2(candidateDir);
  try {
    await import_node_fs9.promises.mkdir(candidateDir, { recursive: true });
    const preparedInput = await prepareCandidateInput(
      inputPath,
      candidateInputDir,
      signal,
      candidate.upscaleToMaxDimension,
      candidate.cropBox
    );
    const featureCachePath = await neuralFeatureCachePath(
      run,
      preparedInput.inputPath,
      candidate.resampleSize,
      candidate.device,
      candidate.rotateOnResample
    );
    const featureCacheHit = await pathExists2(featureCachePath);
    const decoderCoordinatePath = canCaptureDecoderCoordinates(candidate) ? import_node_path8.default.join(candidateDir, "decoder-coordinates.npz") : void 0;
    const panelObservationPath = candidate.vectorizer === "probability-centroid" && !candidate.cropBox ? import_node_path8.default.join(candidateDir, "decoder-panels.npz") : void 0;
    let sourceRhythmContextPath;
    let expectedRhythmIdentity;
    if (canUseSourceRhythmAssignment(candidate, geometry)) {
      const workingSourceSha256 = (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(prepared.workingSourcePath)).digest("hex");
      sourceRhythmContextPath = import_node_path8.default.join(candidateInputDir, "source-rhythm-context.json");
      const context = JSON.stringify({
        version: 1,
        method: SOURCE_RHYTHM_ASSIGNMENT_METHOD,
        originalSource: { path: prepared.sourcePath, sha256: prepared.report.sourceSha256 },
        workingSource: { path: prepared.workingSourcePath, sha256: workingSourceSha256 },
        preparedInput: { path: preparedInput.inputPath, sha256: preparedInput.preparation.preparedSha256 },
        geometry,
        preparation: preparedInput.preparation,
        workingToCandidateEdges: preparedInput.preparation.inputToPreparedEdges
      }, null, 2) + "\n";
      await import_node_fs9.promises.writeFile(sourceRhythmContextPath, context, "utf8");
      expectedRhythmIdentity = {
        contextSha256: (0, import_node_crypto10.createHash)("sha256").update(context).digest("hex"),
        sourceSha256: prepared.report.sourceSha256,
        workingSourceSha256,
        preparedInputSha256: preparedInput.preparation.preparedSha256
      };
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
      sourceRhythmContextPath
    });
    await import_node_fs9.promises.writeFile(configPath, configText, "utf8");
    const releaseNeuralInference = await neuralInferenceSemaphore.acquire();
    try {
      await execFileAsync2(
        openEcgPythonPath(),
        ["-m", "src.digitize", "--config", configPath],
        {
          cwd: openEcgDirPath(),
          env: subprocessEnvironment(candidate.device),
          maxBuffer: 32 * 1024 * 1024,
          signal,
          timeout: 18e4
        }
      );
    } finally {
      releaseNeuralInference();
    }
    await import_node_fs9.promises.writeFile(configPath, configText, "utf8");
    await import_node_fs9.promises.writeFile(import_node_path8.default.join(candidateDir, "input-preparation.json"), JSON.stringify(preparedInput.preparation, null, 2) + "\n", "utf8");
    if (sourceRhythmContextPath) {
      await import_node_fs9.promises.copyFile(sourceRhythmContextPath, import_node_path8.default.join(candidateDir, "source-rhythm-context.json"));
    }
    const canonicalPath = import_node_path8.default.join(
      /* turbopackIgnore: true */
      candidateDir,
      `${preparedInput.stem}_timeseries_canonical.csv`
    );
    const diagnosticPath = import_node_path8.default.join(
      /* turbopackIgnore: true */
      candidateDir,
      `${preparedInput.stem}.png`
    );
    const metadataPath = import_node_path8.default.join(
      /* turbopackIgnore: true */
      candidateDir,
      "digitization_metadata.csv"
    );
    const rawCanonical = await readCanonicalCsv(canonicalPath);
    if (decoderCoordinatePath && !await pathExists2(decoderCoordinatePath)) {
      throw new Error("The requested decoder-coordinate capture was not produced.");
    }
    let sourceCoordinatePath;
    let sourceCoordinateEvidence;
    if (decoderCoordinatePath) {
      const chain = sourceTransformChain(prepared.report, candidate, preparedInput.preparation);
      const transformPath = import_node_path8.default.join(candidateDir, "source-transform.json");
      await import_node_fs9.promises.writeFile(transformPath, JSON.stringify(chain, null, 2) + "\n", "utf8");
      sourceCoordinatePath = import_node_path8.default.join(candidateDir, "decoder-source-coordinates.npz");
      const { stdout } = await executePipelineModule("decoder_correspondence", [
        "--capture",
        decoderCoordinatePath,
        "--transform",
        transformPath,
        "--canonical",
        canonicalPath,
        "--prepared-input",
        preparedInput.inputPath,
        "--original-source",
        prepared.sourcePath,
        "--output",
        sourceCoordinatePath
      ], signal);
      const evidence = JSON.parse(stdout);
      if (evidence.version !== 1 || evidence.method !== "observed-decoder-preparation-correspondence-v1" || evidence.coordinateScope !== "original_source_raster" || evidence.preparationCorrespondenceVerified !== true || evidence.physicalTimingVerified !== false || evidence.waveformChanged !== false || evidence.sourceInkVerified !== false || evidence.productionSelectionLineageTransported !== false || evidence.sourceSha256 !== prepared.report.sourceSha256 || evidence.captureSha256 !== (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(decoderCoordinatePath)).digest("hex") || evidence.sha256 !== (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(sourceCoordinatePath)).digest("hex") || evidence.rawCanonicalSha256 !== (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(canonicalPath)).digest("hex")) {
        throw new EvidenceContractError("decoder_correspondence_identity_mismatch", "Decoder correspondence does not match this source and candidate.");
      }
      sourceCoordinateEvidence = evidence;
      if (expectedRhythmIdentity) validateSourceRhythmAssignment(evidence.sourceRhythmAssignment, expectedRhythmIdentity);
      else if (evidence.sourceRhythmAssignment !== void 0) {
        throw new EvidenceContractError("unexpected_source_rhythm_assignment", "An unrequested rhythm assignment was reported.");
      }
    }
    const metadata = await readDigitizerMetadata(metadataPath);
    const minimumGeometryConfidence = candidate.layoutConstraint === "standard_6x2" || candidate.layoutConstraint === "standard_6x2_with_r1_ignored" ? MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE : MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE;
    const geometryConfirmedLayoutFallback = Boolean(
      candidate.geometryConfirmedLayout && normalizeSupportedEcgLayout(candidate.layoutConstraint) && (candidate.geometryLayoutConfidence ?? 0) >= minimumGeometryConfidence && (!metadata.layout || metadata.layout === "Unknown layout")
    );
    if (candidate.layoutConstraint && (!geometryConfirmedLayoutFallback && !candidate.provisionalLayoutHint && !Number.isFinite(metadata.layoutCost) || candidate.maximumLayoutCost !== void 0 && (metadata.layoutCost ?? Number.POSITIVE_INFINITY) > candidate.maximumLayoutCost)) {
      throw new Error(
        `The constrained ${candidate.layoutConstraint} layout did not have sufficient lead-label evidence.`
      );
    }
    const effectiveLayout = geometryConfirmedLayoutFallback || candidate.provisionalLayoutHint ? candidate.layoutConstraint : metadata.layout;
    const effectiveLayoutCost = candidate.provisionalLayoutHint ? 1 : geometryConfirmedLayoutFallback ? 1 - (candidate.geometryLayoutConfidence ?? 0) : metadata.layoutCost;
    const timingNormalization = normalizeCanonicalPanelTiming(
      rawCanonical,
      effectiveLayout
    );
    const canonical2 = timingNormalization.canonical;
    if (timingNormalization.corrections.length > 0) {
      const rawCanonicalPath = import_node_path8.default.join(
        candidateDir,
        `${preparedInput.stem}_timeseries_canonical_raw.csv`
      );
      await import_node_fs9.promises.copyFile(canonicalPath, rawCanonicalPath);
      await writeCanonicalCsv(canonical2, canonicalPath);
    }
    const qa = evaluateQa(canonical2, effectiveLayout);
    const effectiveSampleRateHz = estimateEffectiveSampleRateHz(
      prepared.report,
      candidate.resampleSize
    );
    const scoreBreakdown = scoreCandidate(
      qa,
      effectiveLayout,
      effectiveLayoutCost,
      candidate,
      prepared.report
    );
    const score = Object.values(scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    );
    qa.score = score;
    qa.scoreBreakdown = scoreBreakdown;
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
      canonical: canonical2,
      score,
      scoreBreakdown,
      featureCacheHit,
      inputPreparation: preparedInput.preparation,
      decoderCoordinatePath,
      panelObservationPath: panelObservationPath && await pathExists2(panelObservationPath) ? panelObservationPath : void 0,
      sourceCoordinatePath,
      sourceCoordinateEvidence
    };
  } catch (error) {
    return {
      id: candidate.id,
      label: candidate.label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(candidate),
      runtimeMs: performance.now() - startedAt,
      message: error instanceof Error ? error.message : "Digitizer output could not be inspected.",
      score: Number.POSITIVE_INFINITY
    };
  }
}
function candidateInputPath(prepared, inputVariant) {
  if (inputVariant === "annotation-masked") return prepared.preparedPath;
  if (inputVariant === "preprocessed") return prepared.enhancedPath;
  if (inputVariant === "geometry-corrected") {
    return prepared.geometryCorrectedPath;
  }
  if (inputVariant === "artifact-preprocessed") {
    return prepared.artifactPreprocessedPath;
  }
  return prepared.workingSourcePath;
}
async function runNativeGridCandidate(run, prepared, geometry, inputVariant, layoutConstraint, usePreparedEvidence = false, adaptivePreprocessingEligible = false, signal, upscaleToMaxDimension) {
  const baseId = usePreparedEvidence ? "preprocessed-native-grid-path" : layoutConstraint === "standard_3x4" ? "three-by-four-native-grid-path" : layoutConstraint === "standard_3x4_with_r1" ? "three-by-four-rhythm-native-grid-path" : layoutConstraint === "standard_12x1" ? "twelve-row-native-grid-path" : layoutConstraint === "row_local_compound_12lead" ? "compound-row-local-native-grid-path" : layoutConstraint === "row_local_labeled_6x2" ? "labeled-six-by-two-row-local-native-grid-path" : layoutConstraint === "standard_6x2" ? "six-by-two-native-grid-path" : "six-by-two-rhythm-native-grid-path";
  const id = upscaleToMaxDimension ? `${baseId}-upscaled-${upscaleToMaxDimension}` : baseId;
  const label = usePreparedEvidence ? upscaleToMaxDimension ? `Colour/grid preprocessed native extraction (${upscaleToMaxDimension}px deterministic scale)` : "Colour/grid preprocessed native extraction" : "Native grid-aware deterministic extraction";
  const publishedLayoutConstraint = layoutConstraint === "row_local_compound_12lead" ? "standard_6x2" : layoutConstraint === "row_local_labeled_6x2" ? "standard_6x2" : layoutConstraint;
  const candidateDir = import_node_path8.default.join(
    /* turbopackIgnore: true */
    runDirectory2(run.id),
    "candidates",
    id
  );
  const localPath = relativePath2(candidateDir);
  const startedAt = performance.now();
  const sourceCalibration = validatedCalibration(geometry);
  const parameters = {
    kind: "native-grid",
    id,
    label,
    ...sourceCalibration && sourceCalibration.gainMmPerMv !== 10 ? { gainMmPerMv: sourceCalibration.gainMmPerMv } : {},
    resampleSize: prepared.report.workingImage?.width ?? prepared.report.source.width,
    ...upscaleToMaxDimension ? { upscaleToMaxDimension } : {},
    layoutConstraint,
    ...normalizeQaLayout(publishedLayoutConstraint) === normalizeQaLayout(geometry.layoutHint ?? void 0) && (geometry.confidence ?? 0) >= MIN_REVIEW_LAYOUT_CONFIDENCE ? {
      geometryConfirmedLayout: true,
      geometryLayoutConfidence: geometry.confidence
    } : {},
    ...semanticLeadIdentityParameters(geometry),
    ...usePreparedEvidence ? { adaptivePreprocessingEligible } : {},
    inputVariant,
    vectorizer: "native-grid-path",
    device: "cpu",
    planningPhase: "core",
    scheduleReason: "deterministic native grid and source-pixel extraction"
  };
  try {
    await import_node_fs9.promises.rm(candidateDir, { force: true, recursive: true });
    await import_node_fs9.promises.mkdir(candidateDir, { recursive: true });
    const extractionPath = usePreparedEvidence ? prepared.preparedPath : candidateInputPath(prepared, inputVariant);
    const fidelitySourcePath = inputVariant === "geometry-corrected" ? prepared.geometryCorrectedPath : prepared.workingSourcePath;
    const sourceGridMode = layoutConstraint === "standard_3x4_with_r1" && shouldUseSourceGridNativeMode(geometry, inputVariant, usePreparedEvidence, upscaleToMaxDimension);
    const expectedSourceIdentity = sourceGridMode ? {
      sourceRasterFileSha256: (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(fidelitySourcePath)).digest("hex"),
      calibrationSourceSha256: prepared.report.sourceSha256,
      annotationMaskFileSha256: (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(prepared.exclusionMaskPath)).digest("hex"),
      imageSize: geometry.sourceLabelGrid.imageSize
    } : void 0;
    const commandArguments = [
      NATIVE_GRID_DIGITIZER_PATH,
      "--input",
      extractionPath,
      "--source",
      fidelitySourcePath,
      "--output-dir",
      candidateDir,
      "--expected-layout",
      publishedLayoutConstraint
    ];
    if (sourceGridMode) {
      commandArguments.push(
        "--source-label-grid",
        "--calibration-source",
        prepared.sourcePath,
        "--source-annotation-mask",
        prepared.exclusionMaskPath
      );
    }
    if (usePreparedEvidence) {
      commandArguments.push("--evidence", prepared.traceProbabilityPath);
    }
    if (upscaleToMaxDimension) {
      commandArguments.push(
        "--upscale-max-dimension",
        String(upscaleToMaxDimension)
      );
    }
    if (layoutConstraint === "standard_6x2_with_r1_ignored" && geometry.rhythmLeadValidation?.passed === true && geometry.rhythmLeadValidation.semanticIdentityConfirmed === true && geometry.rhythmLeadValidation.lead === "II") {
      commandArguments.push("--verified-rhythm-lead", "II");
    }
    const releaseNativeExtraction = await nativeExtractionSemaphore.acquire();
    let stdout;
    try {
      const result2 = await execFileAsync2(
        openEcgPythonPath(),
        commandArguments,
        {
          cwd: RESOURCE_ROOT,
          env: subprocessEnvironment(),
          maxBuffer: 4 * 1024 * 1024,
          signal,
          timeout: sourceGridMode ? SOURCE_LABEL_GRID_NATIVE_TIMEOUT_MS : 6e4
        }
      );
      stdout = result2.stdout;
    } finally {
      releaseNativeExtraction();
    }
    const result = parseNativeExtractionReport(
      stdout.trim(),
      publishedLayoutConstraint,
      expectedSourceIdentity
    );
    const sourceFidelity = prepared.report.workingImage ? {
      ...result.sourceFidelity,
      boundedSourceRaster: {
        method: prepared.report.workingImage.method,
        originalWidth: prepared.report.source.width,
        originalHeight: prepared.report.source.height,
        workingWidth: prepared.report.workingImage.width,
        workingHeight: prepared.report.workingImage.height,
        scaleX: prepared.report.workingImage.scaleX,
        scaleY: prepared.report.workingImage.scaleY,
        morphologyReconstructed: false
      }
    } : result.sourceFidelity;
    const canonicalPath = import_node_path8.default.join(
      candidateDir,
      "native_grid_timeseries_canonical.csv"
    );
    const diagnosticPath = import_node_path8.default.join(candidateDir, "native_grid_overlay.png");
    const metadataPath = import_node_path8.default.join(
      /* turbopackIgnore: true */
      candidateDir,
      "digitization_metadata.csv"
    );
    const sourceFidelityPath = import_node_path8.default.join(candidateDir, "source_fidelity.json");
    const extractedCanonical = await readCanonicalCsv(canonicalPath);
    const canonical2 = nativeCanonicalRequiresBoundarySuppression(
      publishedLayoutConstraint,
      sourceFidelity
    ) ? suppressConstrainedPanelBoundaries(extractedCanonical) : extractedCanonical;
    if (canonical2 !== extractedCanonical) {
      await import_node_fs9.promises.copyFile(
        canonicalPath,
        import_node_path8.default.join(candidateDir, "native_grid_timeseries_canonical_raw.csv")
      );
      await writeCanonicalCsv(canonical2, canonicalPath);
    }
    const qa = evaluateQa(
      canonical2,
      result.layout,
      candidateHasSourceGridTiming({ layout: result.layout, parameters, sourceFidelity })
    );
    const scoreBreakdown = scoreCandidate(
      qa,
      result.layout,
      result.layoutCost,
      parameters,
      prepared.report
    );
    const score = Object.values(scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    );
    qa.score = score;
    qa.scoreBreakdown = scoreBreakdown;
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
      canonical: canonical2,
      score,
      scoreBreakdown
    };
  } catch (error) {
    return {
      id,
      label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(parameters),
      runtimeMs: performance.now() - startedAt,
      message: error instanceof Error ? boundedSubprocessFailureDetail(error) : "Native grid extraction could not be inspected.",
      score: Number.POSITIVE_INFINITY
    };
  }
}
function nativeCanonicalRequiresBoundarySuppression(layout, sourceFidelity) {
  return layout === "standard_6x2" && sourceFidelity.sourcePanelTimingDetected !== true;
}
async function prepareRunInput(run, inputAsset, signal) {
  const sourcePath = resolveWorkspacePath2(inputAsset.path);
  const preprocessingDir = import_node_path8.default.join(
    /* turbopackIgnore: true */
    runDirectory2(run.id),
    "preprocessing"
  );
  const workingSourcePath = import_node_path8.default.join(preprocessingDir, "working_source.png");
  const preparedPath = import_node_path8.default.join(preprocessingDir, "annotation_suppressed.png");
  const maskPath = import_node_path8.default.join(preprocessingDir, "annotation_mask.png");
  const enhancedPath = import_node_path8.default.join(preprocessingDir, "enhanced.png");
  const backgroundPath = import_node_path8.default.join(
    preprocessingDir,
    "background_flattened.png"
  );
  const traceProbabilityPath = import_node_path8.default.join(
    preprocessingDir,
    "trace_probability.png"
  );
  const gridProbabilityPath = import_node_path8.default.join(
    preprocessingDir,
    "grid_probability.png"
  );
  const exclusionMaskPath = import_node_path8.default.join(
    preprocessingDir,
    "exclusion_mask.png"
  );
  const geometryCorrectedPath = import_node_path8.default.join(
    preprocessingDir,
    "geometry_corrected.png"
  );
  const artifactPreprocessedPath = import_node_path8.default.join(
    preprocessingDir,
    "artifact_preprocessed.png"
  );
  const reportPath = import_node_path8.default.join(preprocessingDir, "provenance.json");
  const { stdout: inspectionStdout } = await execFileAsync2(
    openEcgPythonPath(),
    [INPUT_PREPARER_PATH, "--input", sourcePath, "--inspect"],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 1024 * 1024,
      signal,
      timeout: 15e3
    }
  );
  const inspection = JSON.parse(inspectionStdout);
  if (!Number.isFinite(inspection.width) || !Number.isFinite(inspection.height) || !Number.isFinite(inspection.pixelCount)) {
    throw new Error("The source image metadata probe returned invalid dimensions.");
  }
  const sourceMegapixels = (inspection.pixelCount ?? 0) / 1e6;
  const preprocessingWeight = sourceMegapixels >= 25 ? 3 : sourceMegapixels >= 12 ? 2 : 1;
  const release = await preprocessingSemaphore.acquire(preprocessingWeight);
  const attempts = [];
  let report;
  try {
    for (const maxWorkingLongEdgePixels of PREPROCESSING_ATTEMPTS) {
      await import_node_fs9.promises.rm(preprocessingDir, { force: true, recursive: true });
      await import_node_fs9.promises.mkdir(preprocessingDir, { recursive: true });
      const startedAt = performance.now();
      try {
        await execFileAsync2(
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
            reportPath
          ],
          {
            cwd: RESOURCE_ROOT,
            env: subprocessEnvironment(),
            maxBuffer: 4 * 1024 * 1024,
            signal,
            timeout: PREPROCESSING_TIMEOUT_MS
          }
        );
        attempts.push({
          maxWorkingLongEdgePixels,
          runtimeMs: Math.round(performance.now() - startedAt),
          succeeded: true
        });
        report = parsePreprocessingReport(
          await import_node_fs9.promises.readFile(reportPath, "utf8")
        );
        break;
      } catch (error) {
        const detail = preprocessingFailureDetail(error);
        attempts.push({
          maxWorkingLongEdgePixels,
          runtimeMs: Math.round(performance.now() - startedAt),
          succeeded: false,
          error: detail
        });
        if (signal?.aborted) throw error;
      }
    }
    if (!report) {
      const failurePath = import_node_path8.default.join(
        preprocessingDir,
        "preprocessing_failure.json"
      );
      await import_node_fs9.promises.writeFile(
        failurePath,
        `${JSON.stringify(
          {
            version: 1,
            sourceMegapixels,
            preprocessingWeight,
            attempts
          },
          null,
          2
        )}
`,
        "utf8"
      );
      throw new Error(
        `resource-bounded preprocessing failed after ${attempts.length} attempt(s): ${attempts.at(-1)?.error ?? "unknown error"}`
      );
    }
    report.execution = {
      attempts,
      preprocessingPermits: preprocessingWeight,
      sourceMegapixels
    };
    await import_node_fs9.promises.writeFile(
      reportPath,
      `${JSON.stringify(report, null, 2)}
`,
      "utf8"
    );
  } finally {
    release();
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
    report
  };
}
function preprocessingFailureDetail(error) {
  if (!error || typeof error !== "object") {
    return String(error);
  }
  const record2 = error;
  const stderr = typeof record2.stderr === "string" ? record2.stderr.trim().slice(-2e3) : "";
  return [
    typeof record2.message === "string" ? record2.message : "subprocess failed",
    record2.code !== void 0 ? `code=${String(record2.code)}` : "",
    record2.signal !== void 0 ? `signal=${String(record2.signal)}` : "",
    stderr ? `stderr=${stderr}` : ""
  ].filter(Boolean).join("; ");
}
function boundedSubprocessFailureDetail(error) {
  if (!error || typeof error !== "object") return String(error).slice(0, 2e3);
  const record2 = error;
  return [
    record2.code !== void 0 ? `code=${String(record2.code)}` : "",
    record2.signal !== void 0 ? `signal=${String(record2.signal)}` : "",
    record2.killed !== void 0 ? `killed=${String(record2.killed)}` : "",
    typeof record2.message === "string" ? record2.message.split("\n", 1)[0].slice(0, 500) : "subprocess failed",
    typeof record2.stderr === "string" && record2.stderr.trim() ? `stderr=${record2.stderr.trim().slice(-1200)}` : ""
  ].filter(Boolean).join("; ").slice(0, 2e3);
}
async function detectLayoutGeometry(prepared, signal) {
  let workingGeometry = {
    ...await detectLayoutGeometryAtPath(prepared.preparedPath, signal, prepared.sourcePath, prepared.report.sourceSha256, prepared.report.source),
    detectedInputVariant: prepared.report.annotationMask.maskedPixels > 0 ? "annotation-masked" : "original",
    coordinateSpace: "working"
  };
  if (shouldInspectUnmaskedSourceGeometry(workingGeometry) && prepared.report.annotationMask.maskedPixels > 0) {
    const sourceGeometry = {
      ...await detectLayoutGeometryAtPath(prepared.workingSourcePath, signal, prepared.sourcePath, prepared.report.sourceSha256, prepared.report.source),
      detectedInputVariant: "original",
      coordinateSpace: "working"
    };
    if (preferUnmaskedSourceGeometry(workingGeometry, sourceGeometry)) workingGeometry = sourceGeometry;
  }
  if (prepared.report.geometryCorrection?.applied !== true) {
    return workingGeometry;
  }
  const correctedGeometry = {
    ...await detectLayoutGeometryAtPath(
      prepared.geometryCorrectedPath,
      signal,
      prepared.sourcePath,
      prepared.report.sourceSha256,
      prepared.report.source
    ),
    detectedInputVariant: "geometry-corrected",
    coordinateSpace: "geometry-corrected"
  };
  if (preserveCalibratedSourceGeometry(workingGeometry, correctedGeometry)) return workingGeometry;
  const sourceConfidence = workingGeometry.confidence ?? 0;
  const correctedConfidence = correctedGeometry.confidence ?? 0;
  const correctedIsUsable = Boolean(
    correctedGeometry.layoutHint && correctedConfidence >= 0.2 && (workingGeometry.layoutHint === void 0 || workingGeometry.layoutHint === null || correctedGeometry.layoutHint === workingGeometry.layoutHint || correctedConfidence >= sourceConfidence + 0.2) && correctedConfidence + 0.15 >= sourceConfidence
  );
  return correctedIsUsable ? correctedGeometry : workingGeometry;
}
async function detectLayoutGeometryAtPath(inputPath, signal, calibrationSourcePath, sourceSha256, sourceSize) {
  try {
    const { stdout } = await execFileAsync2(
      openEcgPythonPath(),
      [
        LAYOUT_DETECTOR_PATH,
        "--input",
        inputPath,
        ...calibrationSourcePath ? ["--calibration-source", calibrationSourcePath] : []
      ],
      {
        cwd: RESOURCE_ROOT,
        env: subprocessEnvironment(),
        maxBuffer: 1024 * 1024,
        signal,
        timeout: LAYOUT_DETECTION_TIMEOUT_MS
      }
    );
    const geometry = parseLayoutGeometryReport(stdout);
    if (sourceSha256 && sourceSize) {
      bindPrintedCalibrationSource(geometry.calibration?.printedSettings, { sha256: sourceSha256, ...sourceSize });
    }
    return attachSemanticLeadEvidence(geometry);
  } catch (error) {
    if (error instanceof EvidenceContractError) throw error;
    return {
      detectionFailure: {
        method: "layout-detector-subprocess-v1",
        message: boundedSubprocessFailureDetail(error)
      }
    };
  }
}
function attachSemanticLeadEvidence(geometry) {
  const expectedLeads = expectedLayoutLeads(geometry.layoutHint ?? void 0);
  const normalizedLayout = normalizeQaLayout(geometry.layoutHint ?? void 0);
  const expectedOrder = normalizedLayout?.startsWith("cabrera") ? "cabrera" : "standard";
  const semanticRecognitionConfirmed = (validation) => {
    const recognition = validation?.semanticRecognition;
    return Boolean(
      validation?.passed === true && validation.order === expectedOrder && validation.semanticIdentityConfirmed === true && recognition?.passed === true && recognition.semanticIdentityConfirmed === true && recognition.order === expectedOrder && recognition.method === validation.method && recognition.confidence > 0 && recognition.failureReasons.length === 0 && recognition.expectedLabels?.length === expectedLeads.length && recognition.expectedLabels.every(
        (lead, index) => lead === expectedLeads[index]
      ) && recognition.recognizedLabels?.length === expectedLeads.length && recognition.recognizedLabels.every(
        (lead, index) => lead === expectedLeads[index]
      )
    );
  };
  const labelValidated = Boolean(
    semanticRecognitionConfirmed(geometry.leadLabelValidation)
  );
  const pairedLimbLabels = Boolean(
    semanticRecognitionConfirmed(geometry.limbLabelValidation)
  );
  const pairedPanelLabels = semanticRecognitionConfirmed(geometry.precordialLabelValidation) && pairedLimbLabels;
  const passed = Boolean(
    expectedLeads.length > 0 && (labelValidated || pairedPanelLabels)
  );
  const reasons = passed ? [
    labelValidated ? "explicit-lead-label-sequence" : "paired-limb-and-precordial-labels"
  ] : [
    expectedLeads.length === 0 ? "unsupported-or-unknown-layout" : "lead-label-values-and-order-not-confirmed"
  ];
  return {
    ...geometry,
    semanticLeadEvidence: {
      passed,
      confidence: passed ? geometry.confidence ?? 0 : 0,
      method: "pre-extraction-lead-label-and-layout-gate-v1",
      visibleLeads: passed ? expectedLeads : [],
      reasons
    }
  };
}
function validatedCalibration(geometry) {
  const calibration = geometry.calibration;
  if (!calibrationIsUsable(calibration)) {
    return void 0;
  }
  return calibration;
}
function sixByTwoPanelCropBoxes(preprocessing, geometry) {
  const { width, height } = geometryRasterDimensions(preprocessing, geometry);
  const centers = geometry.rowCenters ?? [];
  const primaryBottom = centers.length >= 7 ? clamp(
    Math.round((centers[5] + centers[6]) / 2),
    1,
    height
  ) : Math.round(height * 0.84);
  const overlap = Math.max(4, Math.round(width * 0.025));
  const split = Math.round(width / 2);
  return {
    left: {
      left: 0,
      top: 0,
      right: Math.min(width, split + overlap),
      bottom: primaryBottom
    },
    right: {
      left: Math.max(0, split - overlap),
      top: 0,
      right: width,
      bottom: primaryBottom
    }
  };
}
function deterministicCropProposals(preprocessing, geometry) {
  const { width, height } = geometryRasterDimensions(preprocessing, geometry);
  const proposals = [];
  const content = validCropBox(geometry.contentBox, width, height);
  const contentAreaFraction = content ? (content.right - content.left) * (content.bottom - content.top) / (width * height) : 1;
  if (content && (geometry.contentConfidence ?? 0) >= 0.5 && contentAreaFraction <= 0.92) {
    proposals.push({
      id: "content",
      label: "Grid/content-cropped",
      cropBox: content,
      selectionEligible: true
    });
  }
  const base = content ?? { left: 0, top: 0, right: width, bottom: height };
  const baseWidth = base.right - base.left;
  const baseHeight = base.bottom - base.top;
  const aspectRatio = baseWidth / Math.max(baseHeight, 1);
  if (aspectRatio < 1.35 && baseHeight >= 480) {
    const overlap = Math.max(8, Math.round(baseHeight * 0.04));
    const middle = Math.round((base.top + base.bottom) / 2);
    proposals.push(
      {
        id: "upper-panel",
        label: "Upper composite panel",
        cropBox: {
          left: base.left,
          top: base.top,
          right: base.right,
          bottom: Math.min(base.bottom, middle + overlap)
        },
        selectionEligible: false
      },
      {
        id: "lower-panel",
        label: "Lower composite panel",
        cropBox: {
          left: base.left,
          top: Math.max(base.top, middle - overlap),
          right: base.right,
          bottom: base.bottom
        },
        selectionEligible: false
      }
    );
  } else if (aspectRatio > 3.2 && baseWidth >= 900) {
    const overlap = Math.max(8, Math.round(baseWidth * 0.025));
    const middle = Math.round((base.left + base.right) / 2);
    proposals.push(
      {
        id: "left-panel",
        label: "Left composite panel",
        cropBox: {
          left: base.left,
          top: base.top,
          right: Math.min(base.right, middle + overlap),
          bottom: base.bottom
        },
        selectionEligible: false
      },
      {
        id: "right-panel",
        label: "Right composite panel",
        cropBox: {
          left: Math.max(base.left, middle - overlap),
          top: base.top,
          right: base.right,
          bottom: base.bottom
        },
        selectionEligible: false
      }
    );
  }
  const unique2 = /* @__PURE__ */ new Map();
  for (const proposal of proposals) {
    const crop = validCropBox(proposal.cropBox, width, height);
    if (!crop) continue;
    const key = `${crop.left}:${crop.top}:${crop.right}:${crop.bottom}`;
    unique2.set(key, { ...proposal, cropBox: crop });
  }
  return [...unique2.values()];
}
function geometryRasterDimensions(preprocessing, geometry) {
  if (geometry.coordinateSpace === "geometry-corrected") {
    return {
      width: preprocessing.geometryCorrection?.outputWidth ?? preprocessing.workingImage?.width ?? preprocessing.source.width,
      height: preprocessing.geometryCorrection?.outputHeight ?? preprocessing.workingImage?.height ?? preprocessing.source.height
    };
  }
  return {
    width: preprocessing.workingImage?.width ?? preprocessing.source.width,
    height: preprocessing.workingImage?.height ?? preprocessing.source.height
  };
}
function validCropBox(cropBox, width, height) {
  if (!cropBox) return void 0;
  const crop = {
    left: clamp(Math.round(cropBox.left), 0, width - 1),
    top: clamp(Math.round(cropBox.top), 0, height - 1),
    right: clamp(Math.round(cropBox.right), 1, width),
    bottom: clamp(Math.round(cropBox.bottom), 1, height)
  };
  if (crop.right - crop.left < 320 || crop.bottom - crop.top < 160 || crop.right <= crop.left || crop.bottom <= crop.top) {
    return void 0;
  }
  return crop;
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
  label: suppliedLabel
}) {
  const id = `${SIX_BY_TWO_RHYTHM_COMPOSITE_PREFIX}-${suffix}`;
  const label = suppliedLabel ?? "6 \xD7 2 + rhythm panel-composite extraction";
  const compositeOrientation = orientation ?? "side_by_side";
  const candidateDir = import_node_path8.default.join(runDirectory2(run.id), "candidates", id);
  const localPath = relativePath2(candidateDir);
  const startedAt = performance.now();
  const leftInputVariant = left.parameters.inputVariant ?? "original";
  const rightInputVariant = right.parameters.inputVariant ?? "original";
  const compositeInputVariant = leftInputVariant === rightInputVariant ? leftInputVariant : [leftInputVariant, rightInputVariant].every(
    isAnnotationSafeInputVariant
  ) ? "annotation-masked" : "original";
  const parameters = {
    kind: "panel-composite",
    id,
    label,
    resampleSize: 1500,
    upscaleToMaxDimension: 1500,
    ...darkInkEnhancement ? { darkInkEnhancement: true } : {},
    ...darkInkSupportRadius ? { darkInkSupportRadius } : {},
    ...labelThresh !== void 0 ? { labelThresh } : {},
    layoutConstraint: targetLayout,
    inputVariant: compositeInputVariant,
    vectorizer,
    device
  };
  if (left.status !== "completed" || right.status !== "completed" || !left.canonical || !right.canonical || !left.diagnosticPath || !right.diagnosticPath || !left.parameters.layoutConstraint || left.layout !== left.parameters.layoutConstraint || !right.parameters.layoutConstraint || right.layout !== right.parameters.layoutConstraint) {
    return {
      id,
      label,
      localPath,
      status: "failed",
      parameters: parametersForCandidate(parameters),
      runtimeMs: performance.now() - startedAt,
      message: "The paired limb and precordial panel extractions did not both satisfy constrained layout evidence.",
      score: Number.POSITIVE_INFINITY
    };
  }
  const layout = targetLayout;
  const canonical2 = compositeOrientation === "stacked" ? suppressFullWidthPanelBoundaries(
    combineStackedPanelCanonicals(left.canonical, right.canonical)
  ) : suppressConstrainedPanelBoundaries(
    combineSixByTwoPanelCanonicals(left.canonical, right.canonical)
  );
  const qa = evaluateQa(canonical2, layout);
  const layoutCosts = [left.layoutCost, right.layoutCost].filter(
    (cost) => Number.isFinite(cost)
  );
  const layoutCost = layoutCosts.length > 0 ? Math.max(...layoutCosts) : void 0;
  const scoreBreakdown = scoreCandidate(
    qa,
    layout,
    layoutCost,
    parameters,
    prepared.report
  );
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  );
  qa.score = score;
  qa.scoreBreakdown = scoreBreakdown;
  const canonicalPath = import_node_path8.default.join(
    candidateDir,
    "panel_composite_timeseries_canonical.csv"
  );
  const diagnosticPath = import_node_path8.default.join(candidateDir, "panel_composite.png");
  const metadataPath = import_node_path8.default.join(candidateDir, "digitization_metadata.csv");
  await import_node_fs9.promises.rm(candidateDir, { force: true, recursive: true });
  await import_node_fs9.promises.mkdir(candidateDir, { recursive: true });
  await writeCanonicalCsv(canonical2, canonicalPath);
  await stitchDiagnosticOverlays(
    left.diagnosticPath,
    right.diagnosticPath,
    diagnosticPath,
    compositeOrientation,
    signal
  );
  await import_node_fs9.promises.writeFile(
    metadataPath,
    [
      "file_path,matching_cost,is_flipped,lead_layout",
      `panel_composite,${layoutCost ?? ""},False,${layout}`,
      ""
    ].join("\n"),
    "utf8"
  );
  return {
    id,
    label,
    localPath,
    leadSources: Object.fromEntries(
      ECG_LEADS.map((lead) => [
        lead,
        LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? left.id : right.id
      ])
    ),
    intervalLineage: Object.fromEntries(ECG_LEADS.flatMap((lead) => {
      const source = LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? left : right;
      const segment = canonicalLeadSegment(canonical2, layout, lead);
      if (!source.canonical || !segment) return [];
      const sourceCount = source.canonical.rows.length, targetCount = segment.values.length;
      const contributor = { ...directContributor(source.id, 0, sourceCount), alignment: { referenceLength: targetCount, timeScale: (sourceCount - 1) / (targetCount - 1), shiftSamples: (sourceCount - targetCount) / 2, subtractOffsetUv: 0 } };
      return [[lead, intervalLineage(segment.values, contributor)]];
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
    runtimeMs: (left.runtimeMs ?? 0) + (right.runtimeMs ?? 0) + (performance.now() - startedAt),
    qa,
    canonicalPath,
    diagnosticPath,
    metadataPath,
    canonical: canonical2,
    score,
    scoreBreakdown
  };
}
async function stitchDiagnosticOverlays(firstPath, secondPath, outputPath, orientation, signal) {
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
    "    canvas.save(sys.argv[3], format='PNG')"
  ].join("\n");
  await execFileAsync2(
    openEcgPythonPath(),
    ["-c", script, firstPath, secondPath, outputPath, orientation],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 1024 * 1024,
      signal,
      timeout: 3e4
    }
  );
}
function combineSixByTwoPanelCanonicals(left, right) {
  const panelSamples = SAMPLE_RATE_HZ * PAGE_DURATION_SECONDS / 2;
  const rows = Array.from(
    { length: panelSamples * 2 },
    () => ECG_LEADS.map(() => Number.NaN)
  );
  for (const lead of ECG_LEADS) {
    const source = LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? left : right;
    const sourceIndex = source.leads.indexOf(lead);
    const targetIndex = ECG_LEADS.indexOf(lead);
    if (sourceIndex === -1 || targetIndex === -1) continue;
    const sourceValues = source.rows.map((row) => row[sourceIndex]);
    const values = resamplePanelValues(
      sourceValues,
      0,
      Math.max(0, sourceValues.length - 1),
      panelSamples
    );
    const targetStart = LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? 0 : panelSamples;
    values.forEach((value, sample) => {
      rows[targetStart + sample][targetIndex] = value;
    });
  }
  return {
    leads: [...ECG_LEADS],
    rows
  };
}
function combineStackedPanelCanonicals(limb, precordial) {
  const rows = Array.from(
    { length: SAMPLE_RATE_HZ * PAGE_DURATION_SECONDS },
    () => ECG_LEADS.map(() => Number.NaN)
  );
  for (const lead of ECG_LEADS) {
    const source = lead.startsWith("V") ? precordial : limb;
    const sourceIndex = source.leads.indexOf(lead);
    const targetIndex = ECG_LEADS.indexOf(lead);
    if (sourceIndex === -1 || targetIndex === -1) continue;
    const sourceValues = source.rows.map((row) => row[sourceIndex]);
    const values = resamplePanelValues(
      sourceValues,
      0,
      Math.max(0, sourceValues.length - 1),
      rows.length
    );
    values.forEach((value, sample) => {
      rows[sample][targetIndex] = value;
    });
  }
  return { leads: [...ECG_LEADS], rows };
}
function suppressFullWidthPanelBoundaries(canonical2) {
  const rows = canonical2.rows.map((row) => [...row]);
  const startMaskSamples = Math.ceil(
    rows.length * CONSTRAINED_PANEL_START_MASK_FRACTION
  );
  const endMaskSamples = Math.ceil(
    rows.length * CONSTRAINED_PANEL_END_MASK_FRACTION
  );
  for (const lead of ECG_LEADS) {
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    for (let sample = 0; sample < startMaskSamples; sample += 1) {
      rows[sample][leadIndex] = Number.NaN;
    }
    for (let sample = rows.length - endMaskSamples; sample < rows.length; sample += 1) {
      rows[sample][leadIndex] = Number.NaN;
    }
  }
  return { leads: [...canonical2.leads], rows };
}
function suppressConstrainedPanelBoundaries(canonical2) {
  const panelSamples = canonical2.rows.length / 2;
  const startMaskSamples = Math.ceil(
    panelSamples * CONSTRAINED_PANEL_START_MASK_FRACTION
  );
  const endMaskSamples = Math.ceil(
    panelSamples * CONSTRAINED_PANEL_END_MASK_FRACTION
  );
  const rows = canonical2.rows.map((row) => [...row]);
  for (const lead of ECG_LEADS) {
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    const panelStart = LAYOUT_COLUMNS.standard_6x2[lead] === 0 ? 0 : panelSamples;
    const panelEnd = panelStart + panelSamples;
    for (let sample = panelStart; sample < panelStart + startMaskSamples; sample += 1) {
      rows[sample][leadIndex] = Number.NaN;
    }
    for (let sample = panelEnd - endMaskSamples; sample < panelEnd; sample += 1) {
      rows[sample][leadIndex] = Number.NaN;
    }
  }
  return {
    leads: [...canonical2.leads],
    rows
  };
}
async function preprocessingRunAssets(prepared) {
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
    )
  };
}
async function prepareCandidateInput(inputPath, inputDir, signal, upscaleToMaxDimension, cropBox) {
  const extension = import_node_path8.default.extname(inputPath).toLowerCase();
  const stem = safeOutputStem(import_node_path8.default.parse(inputPath).name);
  await import_node_fs9.promises.rm(inputDir, { force: true, recursive: true });
  await import_node_fs9.promises.mkdir(inputDir, { recursive: true });
  const direct = DIRECT_DIGITIZER_EXTENSIONS.includes(extension);
  if (!direct && !CONVERTIBLE_DIGITIZER_EXTENSIONS.includes(extension)) {
    throw new Error(`Unsupported ECG image extension for digitization: ${extension}`);
  }
  const mode = upscaleToMaxDimension || cropBox || !direct ? "png" : "copy";
  const preparedInputPath = import_node_path8.default.join(inputDir, `${stem}${mode === "png" ? ".png" : extension}`);
  const preparation = await prepareCandidateRaster(inputPath, preparedInputPath, mode, signal, upscaleToMaxDimension, cropBox);
  await import_node_fs9.promises.writeFile(import_node_path8.default.join(inputDir, "preparation.json"), JSON.stringify(preparation, null, 2) + "\n", "utf8");
  return { inputDir, stem, inputPath: preparedInputPath, preparation };
}
async function neuralFeatureCachePath(run, inputPath, resampleSize, device, rotateOnResample) {
  const digest2 = neuralFeatureCacheDigest(await import_node_fs9.promises.readFile(inputPath), resampleSize, device, rotateOnResample);
  const cacheDirectory = import_node_path8.default.join(runDirectory2(run.id), "neural-cache");
  await import_node_fs9.promises.mkdir(cacheDirectory, { recursive: true });
  return import_node_path8.default.join(cacheDirectory, `${digest2}.pt`);
}
function neuralFeatureCacheDigest(input, resampleSize, device, rotateOnResample) {
  const hash9 = (0, import_node_crypto10.createHash)("sha256").update("open-ecg-segmentation-cache-v1\0").update(input).update(`\0${resampleSize}\0${device}`);
  if (rotateOnResample === false) hash9.update("\0source-orientation-v1");
  return hash9.digest("hex");
}
async function pathExists2(filePath) {
  try {
    await import_node_fs9.promises.access(filePath);
    return true;
  } catch {
    return false;
  }
}
function executePipelineModule(module2, arguments_, signal) {
  return execFileAsync2(openEcgPythonPath(), ["-m", `ecg_pipeline.${module2}`, ...arguments_], {
    cwd: RESOURCE_ROOT,
    env: subprocessEnvironment(),
    maxBuffer: 4 * 1024 * 1024,
    signal,
    timeout: 6e4
  });
}
async function prepareCandidateRaster(inputPath, outputPath, mode, signal, upscaleToMaxDimension, cropBox) {
  const { stdout } = await executePipelineModule("candidate_preparation", [
    "--input",
    inputPath,
    "--output",
    outputPath,
    "--mode",
    mode,
    "--target",
    String(upscaleToMaxDimension ?? 0),
    ...cropBox ? ["--crop", String(cropBox.left), String(cropBox.top), String(cropBox.right), String(cropBox.bottom)] : []
  ], signal);
  const receipt = parseCandidatePreparation(JSON.parse(stdout));
  const [input, prepared] = await Promise.all([import_node_fs9.promises.readFile(inputPath), import_node_fs9.promises.readFile(outputPath)]);
  if (receipt.mode !== mode || !candidatePreparationMatchesRequest(receipt, upscaleToMaxDimension, cropBox) || (0, import_node_crypto10.createHash)("sha256").update(input).digest("hex") !== receipt.inputSha256 || (0, import_node_crypto10.createHash)("sha256").update(prepared).digest("hex") !== receipt.preparedSha256) {
    throw new EvidenceContractError("candidate_preparation_identity_mismatch", "Prepared candidate image does not match its preparation receipt.");
  }
  return receipt;
}
async function publishSelectedCandidate(run, selected2, candidates, prepared, geometry, pipelineEvidence, quantitativeOutput, publicationReasonCode, signal) {
  if (!selected2.canonical || !selected2.canonicalPath || !selected2.diagnosticPath || !selected2.metadataPath) {
    throw new Error("The selected candidate is missing required output files.");
  }
  const exportsDir = import_node_path8.default.join(runDirectory2(run.id), "exports");
  await import_node_fs9.promises.rm(exportsDir, { force: true, recursive: true });
  await import_node_fs9.promises.mkdir(exportsDir, { recursive: true });
  const stem = import_node_path8.default.parse(selected2.canonicalPath).name.replace(
    /_timeseries_canonical$/,
    ""
  );
  const diagnosticPath = import_node_path8.default.join(exportsDir, `${stem}.png`);
  const canonicalPath = import_node_path8.default.join(exportsDir, `${stem}_timeseries_canonical.csv`);
  const metadataPath = import_node_path8.default.join(exportsDir, "digitization_metadata.csv");
  const segmentsPath = import_node_path8.default.join(exportsDir, `${stem}_segments_500hz.csv`);
  const uncertaintyPath = import_node_path8.default.join(exportsDir, `${stem}_uncertainty.csv`);
  const segmentMapPath = import_node_path8.default.join(exportsDir, `${stem}_segments.json`);
  const paperRenderPath = import_node_path8.default.join(exportsDir, `${stem}_paper_render.png`);
  const coordinateEvidencePath = selected2.sourceCoordinatePath && selected2.sourceCoordinateEvidence ? import_node_path8.default.join(exportsDir, "decoder-source-coordinates.npz") : void 0;
  const sanitizedCanonical = suppressNearFlatLeads(
    sanitizeCanonicalForLayout(selected2.canonical, selected2.layout),
    selected2.layout
  );
  let publishedCanonical = publishWithAnnotationEvidence(selected2, prepared.report, sanitizedCanonical);
  let uncertaintyRows = buildUncertaintyRows(
    selected2,
    candidates,
    prepared.report,
    publishedCanonical,
    { forPublication: true }
  );
  let sourceTimeEvidencePath;
  let sourceTimePublication;
  await import_node_fs9.promises.copyFile(selected2.diagnosticPath, diagnosticPath);
  await writePublishedDigitizerMetadata(selected2, metadataPath);
  if (quantitativeOutput) {
    if (coordinateEvidencePath && selected2.sourceCoordinatePath) {
      await import_node_fs9.promises.copyFile(selected2.sourceCoordinatePath, coordinateEvidencePath);
    }
    await writeCanonicalCsv(publishedCanonical, canonicalPath);
    await writeCompactSegmentsCsv(canonicalPath, segmentsPath, selected2.layout);
    await writeUncertaintyCsv(uncertaintyRows, uncertaintyPath);
    const descriptors = buildSelectedSegmentDescriptors(selected2, candidates, prepared.report, geometry, publishedCanonical);
    const segmentMap = buildSegmentEvidence({
      runId: run.id,
      sourceSha256: prepared.report.sourceSha256,
      canonicalSha256: (0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(canonicalPath)).digest("hex"),
      canonicalSampleCount: publishedCanonical.rows.length,
      descriptors,
      omittedSourceSegments: selected2.layout?.includes("with_r1") ? [{ lead: "II", role: selected2.layout.includes("ignored") ? "rhythm" : "panel", reason: "Separate repeated source segment is not represented by this canonical lead column." }] : []
    });
    await import_node_fs9.promises.writeFile(segmentMapPath, JSON.stringify(segmentMap, null, 2) + "\n", "utf8");
    if (selected2.sourceCoordinatePath && selected2.sourceCoordinateEvidence && sourceTimePublicationEligible(
      selected2,
      isDerivedCandidate(selected2),
      [prepared.report.source.width, prepared.report.source.height]
    )) {
      const converted = await applySourceTimePublication({
        sourcePath: prepared.sourcePath,
        sourceSha256: prepared.report.sourceSha256,
        coordinatePath: selected2.sourceCoordinatePath,
        coordinateSha256: selected2.sourceCoordinateEvidence.sha256,
        canonicalPath,
        uncertaintyPath,
        segmentPath: segmentMapPath,
        directory: import_node_path8.default.join(runDirectory2(run.id), "candidates", "source-time-publication"),
        python: openEcgPythonPath(),
        resourceRoot: RESOURCE_ROOT,
        environment: subprocessEnvironment("cpu"),
        signal,
        acquire: () => nativeExtractionSemaphore.acquire()
      });
      sourceTimeEvidencePath = import_node_path8.default.join(exportsDir, "source-time-evidence.zip");
      await import_node_fs9.promises.copyFile(converted.bundlePath, sourceTimeEvidencePath);
      if ((0, import_node_crypto10.createHash)("sha256").update(await import_node_fs9.promises.readFile(sourceTimeEvidencePath)).digest("hex") !== converted.bundleSha256) {
        throw new EvidenceContractError("source_time_retention_mismatch", "Source timing evidence changed during retention.");
      }
      sourceTimePublication = { ...converted.manifest, evidenceFile: "exports/source-time-evidence.zip", evidenceSha256: converted.bundleSha256 };
      if (converted.manifest.state === "converted") {
        publishedCanonical = await readCanonicalCsv(converted.canonicalPath);
        uncertaintyRows = converted.uncertaintyRows;
        sourceTimePublication.selectionQa = selected2.qa;
        selected2.qa = evaluateQa(publishedCanonical, selected2.layout, true);
        await import_node_fs9.promises.copyFile(converted.canonicalPath, canonicalPath);
        await import_node_fs9.promises.copyFile(converted.uncertaintyPath, uncertaintyPath);
        await import_node_fs9.promises.copyFile(converted.segmentPath, segmentMapPath);
        await import_node_fs9.promises.copyFile(converted.diagnosticPath, diagnosticPath);
        await writeCompactSegmentsCsv(canonicalPath, segmentsPath, selected2.layout);
      }
    }
    await renderPaperFromSegmentsCsv({
      csvPath: segmentsPath,
      outputPath: paperRenderPath,
      uncertaintyPath,
      layout: selected2.layout,
      effectiveSampleRateHz: selected2.effectiveSampleRateHz,
      paperSpeedMmPerSecond: validatedCalibration(geometry)?.paperSpeedMmPerSecond,
      gainMmPerMv: validatedCalibration(geometry)?.gainMmPerMv,
      signal
    });
  }
  updateQaWithUncertainty(selected2, uncertaintyRows);
  const reliability = reliabilitySummary(selected2, uncertaintyRows, prepared.report, publicationReasonCode);
  if (sourceTimePublication?.state === "converted") {
    reliability.confidence = "lower";
    reliability.confidenceReasons = [...reliability.confidenceReasons ?? [], "Time coordinates use source-grid observations. Compare the remapped source overlay and timing evidence with the original; source trace and lead identities still require review."];
  }
  await writeDigitizationProvenance({
    path: prepared.reportPath,
    preprocessing: prepared.report,
    selected: selected2,
    candidates,
    reliability,
    calibration: geometry.calibration,
    pipelineEvidence,
    coordinateEvidenceFile: quantitativeOutput && coordinateEvidencePath ? "exports/decoder-source-coordinates.npz" : void 0,
    sourceTimePublication
  });
  return {
    assets: {
      diagnostic: await assetFromAbsolutePath(
        diagnosticAssetLabel(selected2),
        diagnosticPath,
        prepared.report.sourceSha256
      ),
      ...quantitativeOutput ? {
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
        ...coordinateEvidencePath ? { coordinateEvidence: await assetFromAbsolutePath("Decoder coordinate evidence", coordinateEvidencePath, prepared.report.sourceSha256) } : {},
        ...sourceTimeEvidencePath ? { sourceTimeEvidence: await assetFromAbsolutePath("Source timing and sample lineage", sourceTimeEvidencePath, prepared.report.sourceSha256) } : {}
      } : {},
      metadataCsv: await assetFromAbsolutePath(
        "Digitizer metadata",
        metadataPath,
        prepared.report.sourceSha256
      )
    },
    reliability
  };
}
function buildSelectedSegmentDescriptors(selected2, candidates, preprocessing, geometry, publishedCanonical) {
  const descriptors = [];
  const sourceSupportedRhythm = candidateHasSourceGridTiming(selected2);
  const timing = sourceSupportedRhythm ? selected2.sourceFidelity?.sourcePanelTiming : void 0;
  const normalizedLayout = normalizeQaLayout(selected2.layout);
  const rows = normalizedLayout ? ECG_LAYOUTS[normalizedLayout]?.rows : void 0;
  if (!rows) throw new Error("Cannot export quantitative segment evidence for an unsupported layout.");
  for (const lead of expectedLayoutLeads(selected2.layout)) {
    const segment = canonicalLeadSegment(publishedCanonical, selected2.layout, lead, true);
    if (!segment) continue;
    const role = lead === "II" && segment.values.length === publishedCanonical.rows.length && rows[0].length > 1 ? "rhythm" : "panel";
    const rowIndex = role === "rhythm" ? 3 : rows.findIndex((row) => row.includes(lead));
    const panelIndex = role === "rhythm" ? 0 : rows[rowIndex]?.indexOf(lead) ?? -1;
    const sourceId = selected2.leadSources?.[lead] ?? selected2.id;
    const identity2 = role === "rhythm" && !sourceSupportedRhythm ? { state: "inferred", method: "full-width-candidate-rhythm-requires-source-review" } : exportedLeadIdentity(selected2, candidates, lead);
    let recordedLineage = selected2.intervalLineage?.[lead];
    if (recordedLineage) {
      try {
        validateIntervalLineage(recordedLineage, segment.values.length);
      } catch {
        recordedLineage = void 0;
      }
    }
    const hasIntervalLineage = Boolean(recordedLineage) || !isDerivedCandidate(selected2);
    descriptors.push({
      lead,
      panelIndex,
      rowIndex,
      canonicalStartSample: segment.start,
      sampleCount: segment.values.length,
      role,
      identityState: identity2.state,
      identityMethod: identity2.method,
      candidateId: sourceId,
      lineageState: hasIntervalLineage ? "interval_recorded" : "candidate_summary_only",
      ...hasIntervalLineage ? {
        intervalLineage: intervalLineage(segment.values, directContributor(sourceId, segment.start, segment.values.length), recordedLineage)
      } : {},
      sourceCrop: segmentSourceRegion(preprocessing, geometry, rowIndex, panelIndex, rows[0].length, role === "rhythm", role === "rhythm" ? timing?.rhythmRange : timing?.version === 4 || timing?.version === 5 ? timing.rowPanelRanges[rowIndex]?.[panelIndex] : timing?.panelRanges[panelIndex]),
      ...lead === "aVR" && (selected2.parameters.semanticLeadIdentityOrder === "cabrera" || selected2.layout?.startsWith("cabrera")) ? { sourceLabel: "-aVR", polarity: -1 } : {},
      support: signalSupport(segment.values)
    });
  }
  return descriptors;
}
function sanitizeCanonicalForLayout(canonical2, layout) {
  const rows = canonical2.rows.map((row) => [...row]);
  const expectedLeads = new Set(expectedLayoutLeads(layout));
  const normalizedLayout = normalizeQaLayout(layout);
  const layoutColumns = normalizedLayout ? LAYOUT_COLUMNS[normalizedLayout] : void 0;
  if (!layoutColumns || expectedLeads.size === 0) {
    return { leads: [...canonical2.leads], rows };
  }
  const columnCount = Math.max(...Object.values(layoutColumns)) + 1;
  const segmentSamples = Math.floor(rows.length / columnCount);
  for (const lead of ECG_LEADS) {
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    if (!expectedLeads.has(lead)) {
      for (const row of rows) row[leadIndex] = Number.NaN;
      continue;
    }
    if (lead === "II" && layout?.toLowerCase().includes("with_r1")) {
      continue;
    }
    const column = layoutColumns[lead];
    const start = column * segmentSamples;
    const end = column === columnCount - 1 ? rows.length : start + segmentSamples;
    for (let sample = 0; sample < rows.length; sample += 1) {
      if (sample < start || sample >= end) {
        rows[sample][leadIndex] = Number.NaN;
      }
    }
  }
  return { leads: [...canonical2.leads], rows };
}
function suppressNearFlatLeads(canonical2, layout) {
  const rows = canonical2.rows.map((row) => [...row]);
  const normalizedLayout = normalizeQaLayout(layout);
  const layoutColumns = normalizedLayout ? LAYOUT_COLUMNS[normalizedLayout] : void 0;
  if (!layoutColumns) return { leads: [...canonical2.leads], rows };
  const columnCount = Math.max(...Object.values(layoutColumns)) + 1;
  const segmentSamples = Math.floor(rows.length / columnCount);
  for (const lead of expectedLayoutLeads(layout)) {
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    const fullWidthRhythm = lead === "II" && Boolean(layout?.toLowerCase().includes("with_r1"));
    const column = layoutColumns[lead];
    const start = fullWidthRhythm ? 0 : column * segmentSamples;
    const end = fullWidthRhythm ? rows.length : column === columnCount - 1 ? rows.length : start + segmentSamples;
    const finiteValues = rows.slice(start, end).map((row) => row[leadIndex]).filter(Number.isFinite).sort((a, b) => a - b);
    if (finiteValues.length < MIN_SCORABLE_LEAD_SAMPLES) continue;
    const robustAmplitudeUv = percentile(finiteValues, 0.99) - percentile(finiteValues, 0.01);
    if (robustAmplitudeUv >= MIN_ROBUST_LEAD_AMPLITUDE_UV) continue;
    for (const row of rows) row[leadIndex] = Number.NaN;
  }
  return { leads: [...canonical2.leads], rows };
}
async function renderPaperFromSegmentsCsv({
  csvPath,
  outputPath,
  uncertaintyPath,
  layout,
  effectiveSampleRateHz,
  paperSpeedMmPerSecond,
  gainMmPerMv,
  signal
}) {
  await execFileAsync2(
    openEcgPythonPath(),
    [
      PAPER_RENDERER_PATH,
      "--csv",
      csvPath,
      "--output",
      outputPath,
      ...uncertaintyPath ? [
        "--uncertainty",
        uncertaintyPath
      ] : [],
      "--layout",
      layout ?? "standard_6x2",
      "--title",
      "",
      ...effectiveSampleRateHz ? [
        "--effective-sample-rate",
        String(effectiveSampleRateHz)
      ] : [],
      ...paperSpeedMmPerSecond ? ["--paper-speed", String(paperSpeedMmPerSecond)] : [],
      ...gainMmPerMv ? ["--gain", String(gainMmPerMv)] : []
    ],
    {
      cwd: RESOURCE_ROOT,
      env: subprocessEnvironment(),
      maxBuffer: 4 * 1024 * 1024,
      signal,
      timeout: 6e4
    }
  );
}
function applyCandidateDisagreementScores(candidates) {
  for (const candidate of candidates) {
    if (!candidate.canonical || !candidate.scoreBreakdown) continue;
    const disagreements = [];
    for (const peer of candidates) {
      if (peer.id === candidate.id || !peer.canonical || candidateCropKey(peer) !== candidateCropKey(candidate) || normalizeQaLayout(peer.layout) !== normalizeQaLayout(candidate.layout)) {
        continue;
      }
      for (const lead of ECG_LEADS) {
        const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead);
        if (Number.isFinite(rmseUv)) {
          disagreements.push(rmseUv);
        }
      }
    }
    const typicalDisagreementUv = median3(disagreements);
    const penalty = Number.isFinite(typicalDisagreementUv) ? Math.round(typicalDisagreementUv * 25) : 0;
    candidate.scoreBreakdown.candidateDisagreementPenalty = penalty;
    candidate.score = Object.values(candidate.scoreBreakdown).reduce(
      (total, value) => total + value,
      0
    );
    if (candidate.qa) {
      candidate.qa.score = candidate.score;
      candidate.qa.scoreBreakdown = candidate.scoreBreakdown;
    }
  }
}
async function buildPeerGapRepairCandidate(run, candidates, preprocessing) {
  const compatible = largestCompatibleCandidateGroup(
    candidates.filter((candidate) => !isDerivedCandidate(candidate))
  );
  const reference = compatible.filter(
    (candidate) => candidate.canonical && candidate.canonicalPath && candidate.diagnosticPath && candidate.metadataPath && isConservativeCandidate(candidate) && Boolean(normalizeSupportedEcgLayout(candidate.layout)) && ECG_LEADS.every(
      (lead) => candidateHasSemanticLeadIdentity(candidate, compatible, lead)
    ) && ECG_LEADS.every((lead) => candidateHasScorableLead(candidate, lead))
  ).sort(
    (a, b) => candidateMissingSamples(a) - candidateMissingSamples(b) || candidateErrorCount(a) - candidateErrorCount(b) || a.score - b.score
  )[0];
  if (!reference?.canonical || !reference.canonicalPath || !reference.diagnosticPath || !reference.metadataPath || !reference.layout) {
    return void 0;
  }
  const canonical2 = {
    leads: [...reference.canonical.leads],
    rows: reference.canonical.rows.map((row) => [...row])
  };
  const leadSources = {};
  const leadLineage = {};
  let repairedSamples = 0;
  for (const lead of ECG_LEADS) {
    const referenceSegment = canonicalLeadSegment(
      reference.canonical,
      reference.layout,
      lead
    );
    const outputSegment = canonicalLeadSegment(canonical2, reference.layout, lead);
    const leadIndex = canonical2.leads.indexOf(lead);
    if (!referenceSegment || !outputSegment || leadIndex === -1) continue;
    const alignedPeers = compatible.flatMap((peer) => {
      if (peer.id === reference.id || isDerivedCandidate(peer) || !candidateHasQuantitativeTimingEvidence(peer) || !peer.canonical || !isConservativeCandidate(peer) || normalizeQaLayout(peer.layout) !== normalizeQaLayout(reference.layout) || !candidateHasScorableLead(peer, lead) || !candidateHasSemanticLeadIdentity(peer, compatible, lead)) {
        return [];
      }
      const peerSegment = canonicalLeadSegment(peer.canonical, peer.layout, lead);
      if (!peerSegment) return [];
      const alignment = alignSeries(referenceSegment.values, peerSegment.values);
      if (!Number.isFinite(alignment.rmseUv) || alignment.rmseUv > DISAGREEMENT_THRESHOLD_UV) {
        return [];
      }
      return [
        {
          id: peer.id,
          values: alignment.values,
          sourceVerified: peer.sourceFidelity?.passed === true,
          contributor: {
            candidateId: peer.id,
            sourceCanonicalStartSample: peerSegment.start,
            sourceSampleCount: peerSegment.values.length,
            alignment: { referenceLength: referenceSegment.values.length, timeScale: alignment.timeScale, shiftSamples: alignment.shift, subtractOffsetUv: alignment.offsetUv }
          }
        }
      ];
    });
    const repaired = repairShortPeerSupportedGaps(
      referenceSegment.values,
      alignedPeers
    );
    repaired.values.forEach((value, index) => {
      canonical2.rows[outputSegment.start + index][leadIndex] = value;
    });
    repairedSamples += repaired.repairedSamples;
    leadLineage[lead] = intervalLineage(
      repaired.values,
      directContributor(reference.id, referenceSegment.start, referenceSegment.values.length),
      repaired.intervals.map((span) => ({ ...span, operation: "aligned_peer_median", contributors: span.candidateIds.map((id) => alignedPeers.find((peer) => peer.id === id).contributor) }))
    );
    leadSources[lead] = repaired.supportingCandidateIds.length > 0 ? `${reference.id}+${repaired.supportingCandidateIds.join("+")}` : reference.id;
  }
  if (repairedSamples === 0) return void 0;
  const qa = evaluateQa(canonical2, reference.layout);
  const config = {
    kind: "peer-gap-repair",
    id: PEER_GAP_REPAIR_CANDIDATE_ID,
    label: "Peer-supported short-gap repair",
    resampleSize: reference.parameters.resampleSize,
    inputVariant: reference.parameters.inputVariant ?? "original",
    vectorizer: reference.parameters.vectorizer ?? "probability-centroid",
    device: reference.parameters.device ?? "cpu",
    ...reference.parameters.cropBox ? { cropBox: reference.parameters.cropBox } : {},
    planningPhase: "recovery",
    scheduleReason: "derived short-gap repair supported by agreeing peers"
  };
  const scoreBreakdown = scoreCandidate(
    qa,
    reference.layout,
    reference.layoutCost,
    config,
    preprocessing
  );
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  );
  qa.score = score;
  qa.scoreBreakdown = scoreBreakdown;
  const candidateDir = import_node_path8.default.join(
    runDirectory2(run.id),
    "candidates",
    PEER_GAP_REPAIR_CANDIDATE_ID
  );
  const canonicalPath = import_node_path8.default.join(
    candidateDir,
    "peer_gap_repair_timeseries_canonical.csv"
  );
  const diagnosticPath = import_node_path8.default.join(candidateDir, "peer_gap_repair.png");
  const metadataPath = import_node_path8.default.join(candidateDir, "digitization_metadata.csv");
  await import_node_fs9.promises.rm(candidateDir, { force: true, recursive: true });
  await import_node_fs9.promises.mkdir(candidateDir, { recursive: true });
  await writeCanonicalCsv(canonical2, canonicalPath);
  await import_node_fs9.promises.copyFile(reference.diagnosticPath, diagnosticPath);
  await import_node_fs9.promises.copyFile(reference.metadataPath, metadataPath);
  return {
    id: PEER_GAP_REPAIR_CANDIDATE_ID,
    label: config.label,
    localPath: relativePath2(candidateDir),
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
    canonical: canonical2,
    score,
    scoreBreakdown
  };
}
function repairShortPeerSupportedGaps(reference, peers) {
  const values = [...reference];
  const supportingCandidateIds = /* @__PURE__ */ new Set();
  const intervals = [];
  let repairedSamples = 0;
  const gaps = contiguousGaps(reference.map(Number.isFinite)).filter(
    (gap) => gap.start > 0 && gap.end < reference.length && gap.length <= MAX_PEER_GAP_REPAIR_SAMPLES
  );
  for (const gap of gaps) {
    const supporters = peers.filter((peer) => {
      const supportsGap = peer.values.slice(gap.start, gap.end).every(Number.isFinite);
      if (!supportsGap) return false;
      const left = peer.values[gap.start - 1];
      const right = peer.values[gap.end];
      return Number.isFinite(left) && Number.isFinite(right) && Math.abs(left - reference[gap.start - 1]) <= DISAGREEMENT_THRESHOLD_UV && Math.abs(right - reference[gap.end]) <= DISAGREEMENT_THRESHOLD_UV;
    });
    if (!supporters.some((peer) => peer.sourceVerified) && supporters.length < 2) {
      continue;
    }
    const replacements = [];
    let supported2 = true;
    for (let index = gap.start; index < gap.end; index += 1) {
      const sampleValues = supporters.map((peer) => peer.values[index]).filter(Number.isFinite);
      const minimum = Math.min(...sampleValues);
      const maximum = Math.max(...sampleValues);
      if (sampleValues.length === 0 || maximum - minimum > DISAGREEMENT_THRESHOLD_UV) {
        supported2 = false;
        break;
      }
      replacements.push(median3(sampleValues));
    }
    if (!supported2) continue;
    replacements.forEach((value, offset) => {
      values[gap.start + offset] = value;
    });
    repairedSamples += gap.length;
    intervals.push({ startSample: gap.start, endSample: gap.end, candidateIds: supporters.map((peer) => peer.id).sort() });
    supporters.forEach((peer) => supportingCandidateIds.add(peer.id));
  }
  return {
    values,
    repairedSamples,
    supportingCandidateIds: [...supportingCandidateIds].sort(),
    intervals
  };
}
function isDerivedCandidate(candidate) {
  return candidateCapabilities(candidate.parameters).derived;
}
async function buildLeadFusionCandidate(run, candidates, preprocessing, recorder) {
  const compatible = largestCompatibleCandidateGroup(candidates);
  recorder?.observe(compatible, "fusion-compatible-pool");
  if (compatible.length === 0) return void 0;
  const reference = [...compatible].sort((a, b) => {
    const scorableDelta = candidateScorableLeadCount(b) - candidateScorableLeadCount(a);
    return scorableDelta || a.score - b.score;
  })[0];
  if (!reference.canonical || !reference.layout || !reference.diagnosticPath || !reference.metadataPath) {
    return void 0;
  }
  const leadSources = {};
  const leadCorroborators = {};
  const fullWidthRhythmLeads = /* @__PURE__ */ new Set();
  for (const lead of ECG_LEADS) {
    const trustedCandidates = compatible.filter(
      (candidate) => candidateHasTrustedLead(candidate, compatible, lead)
    );
    const fullWidthRhythmCandidates = trustedCandidates.filter(
      (candidate) => candidateHasCorroboratedFullWidthRhythmLead(
        candidate,
        compatible,
        lead
      )
    );
    const source = selectLeadSourceCandidate(
      fullWidthRhythmCandidates.length > 0 ? fullWidthRhythmCandidates : trustedCandidates,
      preprocessing,
      reference.layout,
      lead
    );
    if (!source) return void 0;
    leadSources[lead] = source;
    if (fullWidthRhythmCandidates.some((candidate) => candidate.id === source.id)) {
      fullWidthRhythmLeads.add(lead);
    }
    leadCorroborators[lead] = trustedCandidates.map((candidate) => candidate.id).sort();
  }
  const canonical2 = fuseLeadCandidates(
    reference.canonical,
    reference.layout,
    leadSources,
    fullWidthRhythmLeads
  );
  if (recorder) {
    recorder.fusion = {
      referenceCandidateId: reference.id,
      diagnostic: { kind: "copied-reference-candidate", candidateId: reference.id, representsFinalFusion: false },
      leads: ECG_LEADS.flatMap((lead) => {
        const source = leadSources[lead];
        const fullWidthRhythm = fullWidthRhythmLeads.has(lead);
        const segment = source.canonical && canonicalLeadSegment(source.canonical, source.layout, lead, fullWidthRhythm);
        return segment ? [{
          lead,
          sourceCandidateId: source.id,
          fullWidthRhythm,
          sourceStartSample: segment.start,
          sourceSampleCount: segment.values.length
        }] : [];
      })
    };
  }
  const qa = evaluateQa(canonical2, reference.layout);
  const sourceCandidates = [...new Set(Object.values(leadSources))];
  const device = sourceCandidates.find((candidate) => candidate.parameters.device)?.parameters.device ?? "cpu";
  const sourceInputVariants = [
    ...new Set(
      sourceCandidates.map(
        (candidate) => candidate.parameters.inputVariant ?? "original"
      )
    )
  ];
  const inputVariant = sourceInputVariants.length === 1 ? sourceInputVariants[0] : sourceInputVariants.every(isAnnotationSafeInputVariant) ? "annotation-masked" : "original";
  const vectorizer = sourceCandidates.every(
    (candidate) => candidate.parameters.vectorizer === "dynamic-path"
  ) ? "dynamic-path" : "probability-centroid";
  const resampleSize = Math.max(
    ...sourceCandidates.map((candidate) => candidate.parameters.resampleSize)
  );
  const fusionConfig = {
    kind: "lead-fusion",
    id: LEAD_FUSION_CANDIDATE_ID,
    label: "Per-lead consensus extraction",
    resampleSize,
    inputVariant,
    vectorizer,
    device,
    ...reference.parameters.cropBox ? { cropBox: reference.parameters.cropBox } : {},
    planningPhase: "recovery",
    scheduleReason: "per-lead fusion of independently trusted candidates"
  };
  const scoreBreakdown = scoreCandidate(
    qa,
    reference.layout,
    reference.layoutCost,
    fusionConfig,
    preprocessing
  );
  const score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  );
  qa.score = score;
  qa.scoreBreakdown = scoreBreakdown;
  const candidateDir = import_node_path8.default.join(
    runDirectory2(run.id),
    "candidates",
    LEAD_FUSION_CANDIDATE_ID
  );
  const canonicalPath = import_node_path8.default.join(
    candidateDir,
    "lead_fusion_timeseries_canonical.csv"
  );
  const diagnosticPath = import_node_path8.default.join(candidateDir, "lead_fusion.png");
  const metadataPath = import_node_path8.default.join(candidateDir, "digitization_metadata.csv");
  await import_node_fs9.promises.rm(candidateDir, { force: true, recursive: true });
  await import_node_fs9.promises.mkdir(candidateDir, { recursive: true });
  await writeCanonicalCsv(canonical2, canonicalPath);
  await import_node_fs9.promises.copyFile(reference.diagnosticPath, diagnosticPath);
  await import_node_fs9.promises.copyFile(reference.metadataPath, metadataPath);
  const fusedResult = {
    id: LEAD_FUSION_CANDIDATE_ID,
    label: fusionConfig.label,
    localPath: relativePath2(candidateDir),
    leadSources: Object.fromEntries(
      ECG_LEADS.map((lead) => [lead, leadSources[lead].id])
    ),
    leadCorroborators,
    intervalLineage: Object.fromEntries(ECG_LEADS.flatMap((lead) => {
      const source = leadSources[lead];
      const sourceSegment = source.canonical && canonicalLeadSegment(source.canonical, source.layout, lead);
      const outputSegment = canonicalLeadSegment(canonical2, reference.layout, lead);
      if (!sourceSegment || !outputSegment) return [];
      const contributor = directContributor(source.id, sourceSegment.start, sourceSegment.values.length);
      contributor.alignment.referenceLength = outputSegment.values.length;
      return [[lead, intervalLineage(outputSegment.values, contributor)]];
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
    canonical: canonical2,
    score,
    scoreBreakdown
  };
  const disagreementPenalty = fusionDisagreementPenalty(
    buildUncertaintyRows(
      fusedResult,
      [...candidates, fusedResult],
      preprocessing
    )
  );
  scoreBreakdown.candidateDisagreementPenalty += disagreementPenalty;
  fusedResult.score = Object.values(scoreBreakdown).reduce(
    (total, value) => total + value,
    0
  );
  qa.score = fusedResult.score;
  return fusedResult;
}
function fusionDisagreementPenalty(rows) {
  const disagreementSamples = rows.filter(
    (row) => row.status.includes("disagreement")
  ).length;
  return disagreementSamples * DIGITIZER_POLICY.fusionDisagreementPenaltyPerSample;
}
function largestCompatibleCandidateGroup(candidates) {
  const groups = /* @__PURE__ */ new Map();
  for (const candidate of candidates) {
    if (!candidate.canonical) continue;
    const layout = normalizeQaLayout(candidate.layout);
    if (!layout) continue;
    const key = `${layout}:${candidate.canonical.rows.length}:${candidateCropKey(candidate)}`;
    const group = groups.get(key) ?? [];
    group.push(candidate);
    groups.set(key, group);
  }
  return [...groups.values()].sort((a, b) => {
    const leadDelta = Math.max(...b.map(candidateScorableLeadCount)) - Math.max(...a.map(candidateScorableLeadCount));
    const layoutCostDelta = minimumFiniteLayoutCost(a) - minimumFiniteLayoutCost(b);
    return leadDelta || layoutCostDelta || b.length - a.length;
  })[0] ?? [];
}
function minimumFiniteLayoutCost(candidates) {
  const costs = candidates.map((candidate) => candidate.layoutCost).filter((cost) => Number.isFinite(cost));
  return costs.length > 0 ? Math.min(...costs) : Number.POSITIVE_INFINITY;
}
function candidateScorableLeadCount(candidate) {
  return ECG_LEADS.filter((lead) => candidateHasScorableLead(candidate, lead)).length;
}
function candidateHasScorableLead(candidate, lead) {
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = leadQa?.expectedSamples ?? 0;
  const hasNearFlatError = (candidate.qa?.warnings ?? []).some(
    (warning2) => warning2.lead === lead && warning2.severity === "error" && warning2.message.includes("near-flat")
  );
  return expectedSamples > 0 && (leadQa?.finiteSamples ?? 0) >= minimumScorableLeadSamples(expectedSamples) && !hasNearFlatError;
}
function candidateHasStructurallyCompleteLead(candidate, lead) {
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = leadQa?.expectedSamples ?? 0;
  const minimumSamples = Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_PUBLISHABLE_LEAD_COVERAGE)
    )
  );
  const hasBlockingLeadError = (candidate.qa?.warnings ?? []).some(
    (warning2) => warning2.lead === lead && warning2.severity === "error"
  );
  return expectedSamples > 0 && (leadQa?.finiteSamples ?? 0) >= minimumSamples && !hasBlockingLeadError;
}
function candidateHasSourceVerifiedBoundaryLead(candidate, lead) {
  if (!candidate.canonical || candidate.sourceFidelity?.passed !== true || !candidateHasValidatedBoundaryLayout(candidate)) {
    return false;
  }
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = leadQa?.expectedSamples ?? 0;
  const minimumSamples = Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE)
    )
  );
  const segment = canonicalLeadSegment(
    candidate.canonical,
    candidate.layout,
    lead
  );
  const hasBlockingLeadError = (candidate.qa?.warnings ?? []).some(
    (warning2) => warning2.lead === lead && warning2.severity === "error"
  );
  const fidelityLead = candidate.sourceFidelity.leadMetrics[lead];
  if (!segment || expectedSamples <= 0 || (leadQa?.finiteSamples ?? 0) < minimumSamples || (leadQa?.outsideSegmentSamples ?? 0) > 0 || hasBlockingLeadError || candidate.sourceFidelity.minimumCoverage < MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE || (candidate.sourceFidelity.unsafeExcursionCount ?? 0) > 0 || (fidelityLead?.unsafeExcursionCount ?? 0) > 0) {
    return false;
  }
  const finite3 = segment.values.map(Number.isFinite);
  const firstFinite = finite3.indexOf(true);
  const lastFinite = finite3.lastIndexOf(true);
  return firstFinite >= 0 && finite3.slice(firstFinite, lastFinite + 1).every((sampleIsFinite) => sampleIsFinite);
}
function candidateHasValidatedBoundaryLayout(candidate) {
  const fidelity = candidate.sourceFidelity;
  if (!fidelity) return false;
  if (fidelity.method === "row-local-compound-label-and-algebra-v1") {
    return fidelity.leadOrderValidation?.passed === true && fidelity.precordialLabelValidation?.passed === true;
  }
  if (fidelity.method === "row-local-twelve-lead-unverified-v2" || fidelity.method === "row-local-labeled-six-by-two-algebra-validated-v1") {
    return fidelity.leadOrderValidation?.passed === true && (fidelity.method !== "row-local-labeled-six-by-two-algebra-validated-v1" || fidelity.precordialLabelValidation?.passed === true);
  }
  if (fidelity.method === "row-local-sequential-label-validated-v2" || fidelity.method === "row-local-sequential-label-validated-v3") {
    return fidelity.leadOrderValidation?.passed === true && fidelity.leadLabelValidation?.passed === true;
  }
  if (fidelity.method === "row-local-calibration-anchored-six-by-two-v1") {
    return fidelity.layoutConfidence >= 0.8;
  }
  if (fidelity.method === "rhythm-anchored-label-validated-three-by-four-v1") {
    return Boolean(
      fidelity.leadLabelValidation?.passed === true && fidelity.leadLabelValidation.order === "standard" && (fidelity.rhythmAnchorCount ?? 0) >= 3 && fidelity.rhythmTracePassed === true && fidelity.layoutConfidence >= 0.35
    );
  }
  return Boolean(
    candidate.layout?.includes("with_r1") && (fidelity.rhythmAnchorCount ?? 0) >= 3 && fidelity.rhythmTracePassed === true && fidelity.layoutConfidence >= 0.75
  );
}
function candidateHasPublishableLead(candidate, lead) {
  return candidateHasStructurallyCompleteLead(candidate, lead) || candidateHasSourceVerifiedBoundaryLead(candidate, lead);
}
function candidateHasExplicitSemanticLayoutEvidence(candidate) {
  const layout = normalizeQaLayout(candidate.layout);
  if (!layout || expectedLayoutLeads(layout).length === 0) {
    return false;
  }
  const expectedOrder = layout.startsWith("cabrera") ? "cabrera" : "standard";
  const proofLayout = normalizeQaLayout(
    candidate.parameters.semanticLeadIdentityLayout
  );
  if (candidate.parameters.semanticLeadIdentityConfirmed === true && candidate.parameters.semanticLeadIdentityOrder === expectedOrder && Boolean(candidate.parameters.semanticLeadIdentityMethod) && (!proofLayout || proofLayout === layout)) {
    return true;
  }
  const fidelity = candidate.sourceFidelity;
  if (!fidelity) return false;
  if (layout === "standard_6x1_limb" || layout === "cabrera_6x1_limb") {
    return Boolean(
      fidelity.leadOrderValidation?.passed === true && fidelity.leadOrderValidation.selectedOrder === expectedOrder
    );
  }
  return false;
}
function exportedLeadIdentity(candidate, candidates, lead) {
  const inferred = {
    state: "inferred",
    method: "candidate-and-layout-evidence-requires-source-review"
  };
  if (candidateKind(candidate.parameters) !== "lead-fusion") {
    return {
      state: candidateHasExplicitSemanticLayoutEvidence(candidate) ? "verified" : "inferred",
      method: candidate.parameters.semanticLeadIdentityMethod ?? inferred.method
    };
  }
  const sourceId = candidate.leadSources?.[lead];
  const sources = candidates.filter((source2) => source2.id === sourceId);
  const source = sources[0];
  const layout = normalizeQaLayout(candidate.layout);
  if (!layout || candidate.layout?.includes("with_r1") || !candidate.canonical || sources.length !== 1 || source.id === candidate.id || source.status !== "completed" || isDerivedCandidate(source) || !source.canonical || normalizeQaLayout(source.layout) !== layout || source.layout?.includes("with_r1") || candidateCropKey(source) !== candidateCropKey(candidate) || !candidateHasExplicitSemanticLayoutEvidence(source)) return inferred;
  const output2 = canonicalLeadSegment(candidate.canonical, candidate.layout, lead);
  const input = canonicalLeadSegment(source.canonical, source.layout, lead);
  const lineage = candidate.intervalLineage?.[lead];
  if (!output2 || !input || !lineage || output2.start !== input.start || output2.values.length !== input.values.length || candidate.canonical.rows.length !== source.canonical.rows.length) return inferred;
  try {
    validateIntervalLineage(lineage, output2.values.length);
  } catch {
    return inferred;
  }
  let observed = 0;
  for (const span of lineage) {
    if (span.operation === "missing") {
      if (output2.values.slice(span.startSample, span.endSample).some(Number.isFinite)) return inferred;
      continue;
    }
    if (span.operation !== "selected_samples" || span.contributors.length !== 1) return inferred;
    const contributor = span.contributors[0];
    const alignment = contributor.alignment;
    if (contributor.candidateId !== source.id || contributor.sourceCanonicalStartSample !== input.start || contributor.sourceSampleCount !== input.values.length || alignment.timeScale !== 1 || alignment.shiftSamples !== 0 || alignment.subtractOffsetUv !== 0) return inferred;
    for (let index = span.startSample; index < span.endSample; index += 1) {
      if (!Number.isFinite(output2.values[index]) || output2.values[index] !== input.values[index]) return inferred;
      observed += 1;
    }
  }
  if (!observed) return inferred;
  return {
    state: "verified",
    method: `direct-copy-interval-lineage-v1:${source.parameters.semanticLeadIdentityMethod ?? "source-lead-order-validation"}`
  };
}
function candidateHasProvisionalLayoutLeadIdentity(candidate) {
  const layout = normalizeQaLayout(candidate.layout);
  const constrainedLayout = normalizeQaLayout(
    candidate.parameters.layoutConstraint
  );
  const fidelity = candidate.sourceFidelity;
  return Boolean(
    layout && !candidateHasExplicitSemanticLayoutEvidence(candidate) && expectedLayoutLeads(layout).length === ECG_LEADS.length && constrainedLayout === layout && candidate.parameters.vectorizer === "native-grid-path" && candidate.parameters.geometryConfirmedLayout === true && (candidate.parameters.geometryLayoutConfidence ?? 0) >= MIN_REVIEW_LAYOUT_CONFIDENCE && fidelity && fidelity.layoutConfidence >= MIN_REVIEW_LAYOUT_CONFIDENCE
  );
}
function candidateHasSemanticLeadIdentity(candidate, peers, lead) {
  if (!expectedLayoutLeads(candidate.layout).includes(lead)) return false;
  if (candidateHasExplicitSemanticLayoutEvidence(candidate)) return true;
  if (candidateHasProvisionalLayoutLeadIdentity(candidate)) return true;
  if (candidateInheritsProvisionalGeometryLeadIdentity(candidate, peers)) {
    return true;
  }
  if (!candidate.canonical) return false;
  return peers.some((anchor) => {
    if (anchor.id === candidate.id || !anchor.canonical || !candidateHasExplicitSemanticLayoutEvidence(anchor) || candidateCropKey(anchor) !== candidateCropKey(candidate) || normalizeQaLayout(anchor.layout) !== normalizeQaLayout(candidate.layout)) {
      return false;
    }
    return candidateLeadAlignmentRmse(candidate, anchor, lead) <= DISAGREEMENT_THRESHOLD_UV;
  });
}
function candidateInheritsProvisionalGeometryLeadIdentity(candidate, peers) {
  if (!candidate.canonical || candidate.parameters.inputVariant !== "geometry-corrected" && candidate.parameters.inputVariant !== "artifact-preprocessed" && candidate.parameters.inputVariant !== "preprocessed") {
    return false;
  }
  return peers.some(
    (anchor) => anchor.id !== candidate.id && anchor.parameters.inputVariant === "geometry-corrected" && candidateHasProvisionalLayoutLeadIdentity(anchor) && candidateCropKey(anchor) === candidateCropKey(candidate) && normalizeQaLayout(anchor.layout) === normalizeQaLayout(candidate.layout)
  );
}
function candidateHasSourceGridTiming(candidate) {
  const fidelity = candidate.sourceFidelity;
  if (candidate.layout !== "standard_3x4_with_r1" || candidate.parameters.inputVariant !== "original" || candidate.parameters.cropBox || !candidateCapabilities(candidate.parameters).nativeGrid || fidelity?.passed !== true || !["source-label-separator-local-grid-supported-ink-v1", "source-label-separator-local-grid-supported-ink-v2", "source-label-separator-local-grid-supported-ink-v3", "source-label-joint-row-grid-supported-ink-v4", "source-label-endpoint-family-row-grid-supported-ink-v5"].includes(fidelity.method) || !fidelity.sourcePanelTiming || !fidelity.sourceInkEvidence) return false;
  try {
    validateSourceGridEvidence({ ...fidelity });
    return true;
  } catch {
    return false;
  }
}
function candidateHasTrustedSourceGridTiming(candidate, peers) {
  const observation = beginSelectionPredicate(peers, candidate.id, "all", "source-grid-trust");
  const gate = (name, passed2) => observation?.check(name, passed2) ?? passed2;
  const passed = gate("source-grid-timing", candidateHasSourceGridTiming(candidate)) && ECG_LEADS.every((lead) => gate("trusted-lead:" + lead, candidateHasTrustedLead(candidate, peers, lead))) && gate("full-rhythm-corroboration", candidateHasCorroboratedFullWidthRhythmLead(candidate, peers, "II"));
  return observation?.finish(passed) ?? passed;
}
function diagnosticAssetLabel(candidate) {
  return candidateKind(candidate.parameters) === "lead-fusion" ? "Reference candidate diagnostic (before fusion)" : "Diagnostic overlay";
}
function candidateHasPixelAnnotationExclusion(candidate) {
  return candidateHasSourceGridTiming(candidate) && candidate.sourceFidelity?.sourceInkEvidence?.annotationExclusion?.pixelExclusionApplied === true;
}
function publishWithAnnotationEvidence(candidate, preprocessing, canonical2) {
  return candidateHasPixelAnnotationExclusion(candidate) ? canonical2 : suppressAnnotatedSamples(
    canonical2,
    preprocessing,
    candidate.layout,
    candidate.panelTimingCorrections,
    candidate.parameters
  );
}
function candidateHasTrustedLead(candidate, peers, lead) {
  const observation = beginSelectionPredicate(peers, candidate.id, lead, "lead-trust");
  const gate = (name, passed, measurements) => observation?.check(name, passed, measurements) ?? passed;
  const finish = (passed) => observation?.finish(passed) ?? passed;
  const capabilities = candidateCapabilities(candidate.parameters);
  if (!gate("canonical-present", Boolean(candidate.canonical)) || !gate("quantitative-timing", candidateHasQuantitativeTimingEvidence(candidate)) || !gate("native-fidelity", !capabilities.nativeGrid || candidate.sourceFidelity?.passed === true) || !gate("publishable-lead", candidateHasPublishableLead(candidate, lead), {
    expectedSamples: candidate.qa?.leads[lead]?.expectedSamples ?? null,
    finiteSamples: candidate.qa?.leads[lead]?.finiteSamples ?? null,
    outsideSegmentSamples: candidate.qa?.leads[lead]?.outsideSegmentSamples ?? null
  }) || !gate("semantic-identity", candidateHasSemanticLeadIdentity(candidate, peers, lead))) return finish(false);
  const reference = canonicalLeadSegment(candidate.canonical, candidate.layout, lead);
  if (!gate("canonical-panel", Boolean(reference))) return finish(false);
  const permissive = typeof candidate.parameters.labelThresh === "number" && candidate.parameters.labelThresh < 0.1;
  return finish(peers.some((peer) => {
    const peerObservation = observation?.peer(peer.id);
    const peerGate = (name, passed2) => peerObservation?.check(name, passed2) ?? passed2;
    const peerFinish = (passed2) => peerObservation?.finish(passed2) ?? passed2;
    const peerCapabilities = candidateCapabilities(peer.parameters);
    const peerPermissive = typeof peer.parameters.labelThresh === "number" && peer.parameters.labelThresh < 0.1;
    if (!peerGate("different-candidate", peer.id !== candidate.id) || !peerGate("direct-candidate", !isDerivedCandidate(peer)) || !peerGate("quantitative-timing", candidateHasQuantitativeTimingEvidence(peer)) || !peerGate("independent-path", candidatePathsAreIndependent(candidate, peer)) || !peerGate("native-fidelity", !peerCapabilities.nativeGrid || peer.sourceFidelity?.passed === true) || !peerGate("canonical-present", Boolean(peer.canonical)) || !peerGate("same-crop", candidateCropKey(peer) === candidateCropKey(candidate)) || !peerGate("compatible-layout", normalizeQaLayout(peer.layout) === normalizeQaLayout(candidate.layout)) || !peerGate("not-both-permissive", !(permissive && peerPermissive)) || !peerGate("structurally-complete-lead", candidateHasStructurallyCompleteLead(peer, lead)) || !peerGate("semantic-identity", candidateHasSemanticLeadIdentity(peer, peers, lead))) return peerFinish(false);
    const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead);
    const passed = rmseUv <= DISAGREEMENT_THRESHOLD_UV;
    peerObservation?.check("panel-alignment", passed, {
      rmseUv: Number.isFinite(rmseUv) ? rmseUv : null,
      maximumRmseUv: DISAGREEMENT_THRESHOLD_UV
    });
    return peerFinish(passed);
  }));
}
function candidateHasQuantitativeTimingEvidence(candidate) {
  return sourceTimingEvidenceState(candidate.sourceFidelity?.sourceTimingInference) !== "unresolved";
}
function candidatePathsAreIndependent(candidate, peer) {
  const candidateCapabilitiesSummary = candidateCapabilities(
    candidate.parameters
  );
  const peerCapabilitiesSummary = candidateCapabilities(peer.parameters);
  return candidateCapabilitiesSummary.nativeGrid !== peerCapabilitiesSummary.nativeGrid;
}
function candidateHasAllTrustedLeads(candidate, peers) {
  return ECG_LEADS.every(
    (lead) => candidateHasTrustedLead(candidate, peers, lead)
  );
}
function hasIndependentCompleteAgreement(candidates) {
  const completed = candidates.filter(
    (candidate) => candidate.status === "completed" && candidateEligibleForSelection(candidate) && !isDerivedCandidate(candidate)
  );
  return completed.some(
    (candidate) => candidateHasAllTrustedLeads(candidate, completed)
  );
}
function notRequiredStabilityEvidence() {
  return {
    required: false,
    reasons: [],
    outcome: "not-required",
    repeatCandidateIds: [],
    cpuCandidateIds: [],
    repeatAgreementLeadCount: ECG_LEADS.length,
    confirmedLeadCount: ECG_LEADS.length
  };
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
  selected: selected2,
  reasonCode,
  stability,
  selectionDiagnostics
}) {
  const executedIds = new Set(candidates.map((candidate) => candidate.id));
  const escalationReasons = [
    "complete publication requires independent morphology corroboration"
  ];
  if (nativeGridCandidates.length === 0) {
    escalationReasons.push("no deterministic native candidate was available");
  } else if (!nativeGridStructurallyComplete) {
    escalationReasons.push(
      "deterministic native candidates were not structurally publishable"
    );
  }
  if (planning.artifactPreprocessingEligible) {
    escalationReasons.push("artifact-specific deterministic preprocessing was eligible");
  }
  if (planning.geometryCorrectionApplied) {
    escalationReasons.push("page geometry correction was applied");
  }
  const rankedAlternatives = selected2 ? selectionCandidates.filter(
    (candidate) => candidate.id !== selected2.id && Number.isFinite(candidate.score)
  ).sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  ) : [];
  const strongestAlternative = rankedAlternatives[0];
  const neuralCandidates = candidates.filter(
    (candidate) => candidate.parameters.vectorizer !== "native-grid-path" && candidate.featureCacheHit !== void 0
  );
  const selectedCalibration = selected2 ? selectorCalibrationEvidence(
    selected2.layout,
    {
      ...selected2.parameters,
      id: selected2.id,
      kind: selected2.parameters.kind,
      capabilities: selected2.parameters.capabilities,
      inputVariant: selected2.parameters.inputVariant ?? "original",
      vectorizer: selected2.parameters.vectorizer ?? "probability-centroid"
    },
    preprocessing
  ) : void 0;
  return {
    version: 1,
    ...selectionDiagnostics ? { selectionDiagnostics } : {},
    selectorCalibrationProfileId: SELECTOR_CALIBRATION_PROFILE_ID,
    // Retain the source-bound physical decision even when publication stops
    // before any candidate or quantitative provenance can be produced.
    ...geometry.calibration ? { physicalCalibration: geometry.calibration } : {},
    ...geometry.sourceLabelGrid ? { sourceLabelGeometry: {
      sourceSha256: preprocessing.sourceSha256,
      coordinateSpace: geometry.coordinateSpace ?? "working",
      grid: geometry.sourceLabelGrid
    } } : {},
    neuralEscalated: primaryPlan.some(
      (candidate) => candidatePlanningPhase(candidate) === "core" && executedIds.has(candidate.id)
    ),
    escalationReasons,
    coreAgreementReached,
    recoveryExpanded,
    candidatePlan: primaryPlan.map((candidate) => ({
      candidateId: candidate.id,
      phase: candidatePlanningPhase(candidate),
      reason: candidateScheduleReason(candidate, planning),
      executed: executedIds.has(candidate.id)
    })),
    ...selected2 && reasonCode ? {
      selection: {
        selectedCandidateId: selected2.id,
        ...strongestAlternative ? { strongestAlternativeId: strongestAlternative.id } : {},
        selectedSource: isDerivedCandidate(selected2) ? "fused" : selected2.parameters.vectorizer === "native-grid-path" ? "native" : "neural",
        reasonCode,
        calibration: {
          source: selectedCalibration?.source ?? "unavailable",
          ...selectedCalibration?.artifactContext ? { artifactContext: selectedCalibration.artifactContext } : {},
          confidence: selectedCalibration?.calibrationConfidence ?? "uncalibrated",
          trainingCaseCount: selectedCalibration?.trainingCaseCount ?? 0,
          trainingPipelineCommit: selectedCalibration?.trainingPipelineCommit ?? "unknown",
          calibrationContractVersion: selectedCalibration?.calibrationContractVersion ?? 0,
          requiredCalibrationContractVersion: selectedCalibration?.requiredCalibrationContractVersion ?? 0,
          priorsApplied: selectedCalibration?.priorsApplied ?? false,
          heldoutUsed: selectedCalibration?.heldoutUsed ?? false,
          exactCandidateCalibrated: selectedCalibration?.exactCandidateCalibrated ?? false,
          outOfDomainReasons: selectedCalibration?.outOfDomainReasons ?? [
            "selector-calibration-unavailable"
          ]
        },
        semanticLeadIdentity: {
          passed: expectedLayoutLeads(selected2.layout).every(
            (lead) => candidateHasSemanticLeadIdentity(
              selected2,
              selectionCandidates,
              lead
            )
          ),
          explicitlyAnchored: expectedLayoutLeads(selected2.layout).length > 0 && expectedLayoutLeads(selected2.layout).every(
            (lead) => exportedLeadIdentity(selected2, selectionCandidates, lead).state === "verified"
          ),
          inferredFromLayout: candidateHasProvisionalLayoutLeadIdentity(selected2),
          requiresManualVerification: candidateHasProvisionalLayoutLeadIdentity(selected2),
          expectedLeads: expectedLayoutLeads(selected2.layout),
          sourceCandidateIds: selected2.leadCorroborators ? [
            ...new Set(
              Object.values(selected2.leadCorroborators).flat()
            )
          ].sort() : selected2.leadSources ? [
            ...new Set(
              Object.values(selected2.leadSources).flatMap(
                (source) => source.split("+")
              )
            )
          ].sort() : [selected2.id]
        },
        quantitativeOutputEligible: [
          "source_verified",
          "adaptive_preprocessed",
          "lead_fusion",
          "peer_trusted",
          "reviewable_constrained",
          "unstable_neural_confirmation"
        ].includes(reasonCode),
        ...strongestAlternative && Number.isFinite(selected2.score) ? {
          scoreGap: Math.abs(
            candidatePublicationRank(strongestAlternative) - candidatePublicationRank(selected2)
          )
        } : {}
      }
    } : {},
    stability,
    layoutDetection: {
      outcome: geometry.layoutHint ? "detected" : geometry.detectionFailure ? "failed" : "not-detected",
      ...geometry.detectedInputVariant ? { inputVariant: geometry.detectedInputVariant } : {},
      ...geometry.coordinateSpace ? { coordinateSpace: geometry.coordinateSpace } : {},
      ...geometry.layoutHint ? { layoutHint: geometry.layoutHint } : {},
      ...Number.isFinite(geometry.confidence) ? { confidence: geometry.confidence } : {},
      ...geometry.detectionFailure ? { failure: geometry.detectionFailure } : {},
      ...(() => {
        const recognition = geometry.leadLabelValidation?.semanticRecognition ?? geometry.limbLabelValidation?.semanticRecognition ?? geometry.precordialLabelValidation?.semanticRecognition;
        return recognition ? {
          semanticRecognition: {
            passed: recognition.passed,
            method: recognition.method,
            confidence: recognition.confidence,
            recognizedLabels: recognition.recognizedLabels ?? [],
            failureReasons: recognition.failureReasons,
            ...recognition.engine ? { engine: recognition.engine } : {}
          }
        } : {};
      })()
    },
    neuralFeatureCache: {
      hits: neuralCandidates.filter((candidate) => candidate.featureCacheHit).length,
      misses: neuralCandidates.filter(
        (candidate) => candidate.featureCacheHit === false
      ).length
    }
  };
}
async function confirmBorderlineMpsSelection({
  run,
  prepared,
  geometry,
  selected: selected2,
  selectionCandidates,
  decisionOutcome,
  decisionReasonCode,
  exhaustiveMode,
  signal
}) {
  if (exhaustiveMode || !selected2.canonical || !stabilityRequiredForPublicationOutcome(decisionOutcome)) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence()
    };
  }
  const assignments = mpsConfirmationAssignments(
    selected2,
    selectionCandidates
  );
  if (assignments.size === 0) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence()
    };
  }
  const rankedAlternatives = selectionCandidates.filter(
    (candidate) => candidate.id !== selected2.id && candidate.status === "completed" && Number.isFinite(candidate.score)
  ).sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  );
  const scoreGap = rankedAlternatives.length > 0 && Number.isFinite(selected2.score) ? Math.abs(
    candidatePublicationRank(rankedAlternatives[0]) - candidatePublicationRank(selected2)
  ) : Infinity;
  const assignedAgreementRmse = [...assignments.entries()].flatMap(
    ([candidate, leads]) => leads.map((lead) => candidateLeadAlignmentRmse(selected2, candidate, lead))
  );
  const typicalAgreementRmse = median3(
    assignedAgreementRmse.filter(Number.isFinite)
  );
  const reasons = [];
  if (decisionReasonCode === "source_verified") {
    reasons.push("source-verified publication depends on neural corroboration");
  }
  if (scoreGap <= DIGITIZER_POLICY.borderlineSelectionScoreGap) {
    reasons.push(`top candidate score gap was ${Math.round(scoreGap)}`);
  }
  if (Number.isFinite(typicalAgreementRmse) && typicalAgreementRmse >= DISAGREEMENT_THRESHOLD_UV - DIGITIZER_POLICY.borderlineAgreementMarginUv) {
    reasons.push(
      `typical corroboration error was ${typicalAgreementRmse.toFixed(1)} \xB5V`
    );
  }
  if (reasons.length === 0) {
    return {
      confirmed: true,
      candidates: [],
      evidence: notRequiredStabilityEvidence()
    };
  }
  const repeatedCandidates = [];
  const repeatConfirmedLeads = /* @__PURE__ */ new Set();
  const deterministicLeadCount = ECG_LEADS.length - new Set(
    [...assignments.values()].flat()
  ).size;
  for (const [source, leads] of assignments) {
    const repeat = await runCandidate(
      run,
      prepared,
      stabilityCandidateConfig(source, "mps-repeat", "mps"),
      signal,
      geometry
    );
    repeatedCandidates.push(repeat);
    if (!repeat.canonical) continue;
    for (const lead of leads) {
      if (candidateLeadAlignmentRmse(selected2, repeat, lead) <= DISAGREEMENT_THRESHOLD_UV) {
        repeatConfirmedLeads.add(lead);
      }
    }
  }
  const repeatAgreementLeadCount = deterministicLeadCount + repeatConfirmedLeads.size;
  if (repeatAgreementLeadCount >= DIGITIZER_POLICY.minimumMpsRepeatAgreementLeads) {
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
        confirmedLeadCount: repeatAgreementLeadCount
      }
    };
  }
  const cpuCandidates = [];
  const cpuConfirmedLeads = new Set(repeatConfirmedLeads);
  for (const [source, leads] of assignments) {
    const unresolvedLeads = leads.filter(
      (lead) => !repeatConfirmedLeads.has(lead)
    );
    if (unresolvedLeads.length === 0) continue;
    const cpu = await runCandidate(
      run,
      prepared,
      stabilityCandidateConfig(source, "cpu-confirmation", "cpu"),
      signal,
      geometry
    );
    cpuCandidates.push(cpu);
    if (!cpu.canonical) continue;
    for (const lead of unresolvedLeads) {
      if (candidateLeadAlignmentRmse(selected2, cpu, lead) <= DISAGREEMENT_THRESHOLD_UV) {
        cpuConfirmedLeads.add(lead);
      }
    }
  }
  const confirmedLeadCount = deterministicLeadCount + cpuConfirmedLeads.size;
  const confirmed = confirmedLeadCount >= DIGITIZER_POLICY.minimumMpsRepeatAgreementLeads;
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
      confirmedLeadCount
    }
  };
}
function stabilityRequiredForPublicationOutcome(outcome) {
  return outcome === "needs_review";
}
function mpsConfirmationAssignments(selected2, candidates) {
  const eligibleMpsCandidates = candidates.filter(
    (candidate) => candidate.status === "completed" && candidate.parameters.device === "mps" && candidate.parameters.vectorizer !== "native-grid-path" && !isDerivedCandidate(candidate) && isConservativeCandidate(candidate) && candidate.canonical && candidateEligibleForSelection(candidate) && candidateCropKey(candidate) === candidateCropKey(selected2) && normalizeQaLayout(candidate.layout) === normalizeQaLayout(selected2.layout)
  ).sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  );
  const assignments = /* @__PURE__ */ new Map();
  for (const lead of ECG_LEADS) {
    const declaredSourceId = selected2.leadSources?.[lead];
    const declaredSource = declaredSourceId ? eligibleMpsCandidates.find((candidate) => candidate.id === declaredSourceId) : void 0;
    const source = declaredSource ?? (eligibleMpsCandidates.includes(selected2) && candidateHasStructurallyCompleteLead(selected2, lead) ? selected2 : eligibleMpsCandidates.find(
      (candidate) => candidateHasStructurallyCompleteLead(candidate, lead) && candidateLeadAlignmentRmse(selected2, candidate, lead) <= DISAGREEMENT_THRESHOLD_UV
    ));
    if (!source) continue;
    const leads = assignments.get(source) ?? [];
    leads.push(lead);
    assignments.set(source, leads);
  }
  return assignments;
}
function stabilityCandidateConfig(source, suffix, device) {
  const parameters = source.parameters;
  return {
    kind: candidateKind(parameters),
    id: `stability-${safeOutputStem(source.id)}-${suffix}`,
    label: `${source.label} (${suffix.replaceAll("-", " ")})`,
    resampleSize: parameters.resampleSize,
    ...parameters.gainMmPerMv !== void 0 ? { gainMmPerMv: parameters.gainMmPerMv } : {},
    ...parameters.upscaleToMaxDimension ? { upscaleToMaxDimension: parameters.upscaleToMaxDimension } : {},
    ...parameters.darkInkEnhancement ? { darkInkEnhancement: true } : {},
    ...parameters.darkInkSupportRadius ? { darkInkSupportRadius: parameters.darkInkSupportRadius } : {},
    ...typeof parameters.labelThresh === "number" ? { labelThresh: parameters.labelThresh } : {},
    ...parameters.layoutConstraint ? { layoutConstraint: parameters.layoutConstraint } : {},
    ...parameters.geometryConfirmedLayout ? { geometryConfirmedLayout: true } : {},
    ...typeof parameters.geometryLayoutConfidence === "number" ? { geometryLayoutConfidence: parameters.geometryLayoutConfidence } : {},
    ...parameters.semanticLeadIdentityConfirmed ? { semanticLeadIdentityConfirmed: true } : {},
    ...parameters.semanticLeadIdentityMethod ? { semanticLeadIdentityMethod: parameters.semanticLeadIdentityMethod } : {},
    ...parameters.semanticLeadIdentityOrder ? { semanticLeadIdentityOrder: parameters.semanticLeadIdentityOrder } : {},
    ...parameters.semanticLeadIdentityLayout ? { semanticLeadIdentityLayout: parameters.semanticLeadIdentityLayout } : {},
    ...typeof parameters.adaptivePreprocessingEligible === "boolean" ? {
      adaptivePreprocessingEligible: parameters.adaptivePreprocessingEligible
    } : {},
    ...typeof parameters.artifactPreprocessingEligible === "boolean" ? {
      artifactPreprocessingEligible: parameters.artifactPreprocessingEligible
    } : {},
    ...typeof parameters.maximumLayoutCost === "number" ? { maximumLayoutCost: parameters.maximumLayoutCost } : {},
    ...parameters.cropBox ? { cropBox: parameters.cropBox } : {},
    selectionEligible: false,
    inputVariant: parameters.inputVariant ?? "original",
    vectorizer: parameters.vectorizer ?? "probability-centroid",
    device,
    planningPhase: "recovery",
    scheduleReason: "borderline neural stability confirmation"
  };
}
function selectLeadSourceCandidate(candidates, preprocessing, layout, lead) {
  let pool = candidates.filter(
    (candidate) => candidate.canonical && normalizeQaLayout(candidate.layout) === normalizeQaLayout(layout) && candidateHasScorableLead(candidate, lead)
  );
  if (pool.length === 0) return void 0;
  if (preprocessing.annotationMask.maskedPixels > 0) {
    const annotationSafe = pool.filter(
      (candidate) => isAnnotationSafeInputVariant(
        candidate.parameters.inputVariant
      )
    );
    if (annotationSafe.length > 0) pool = annotationSafe;
  }
  const conservative = pool.filter(
    (candidate) => candidate.parameters.labelThresh === void 0 || candidate.parameters.labelThresh >= 0.1
  );
  if (conservative.length > 0) pool = conservative;
  const structurallyComplete = pool.filter(
    (candidate) => candidateHasStructurallyCompleteLead(candidate, lead)
  );
  if (structurallyComplete.length > 0) pool = structurallyComplete;
  const topologyResolved = pool.filter(
    (candidate) => !candidateHasNativeRasterColumnSamplingRisk(candidate, lead)
  );
  if (topologyResolved.length > 0) pool = topologyResolved;
  const sourceMaxDimension = Math.max(
    preprocessing.source.width,
    preprocessing.source.height
  );
  if (sourceMaxDimension < MIN_NATIVE_MODEL_INPUT_DIMENSION) {
    const modelScaleSafe = pool.filter(
      (candidate) => (candidate.parameters.upscaleToMaxDimension ?? 0) >= MIN_NATIVE_MODEL_INPUT_DIMENSION
    );
    if (modelScaleSafe.length > 0) pool = modelScaleSafe;
  }
  const nativeCentroidAvailable = pool.some(
    (candidate) => !candidate.parameters.upscaleToMaxDimension && candidate.parameters.vectorizer !== "dynamic-path"
  );
  const maximumResampleSize = Math.max(
    ...pool.map((candidate) => candidate.parameters.resampleSize)
  );
  const consensusScores = new Map(
    pool.map((candidate) => [
      candidate.id,
      leadConsensusSelectionScore(
        candidate,
        pool,
        lead,
        nativeCentroidAvailable,
        maximumResampleSize
      )
    ])
  );
  return [...pool].sort((a, b) => {
    const scoreA = consensusScores.get(a.id) ?? Number.POSITIVE_INFINITY;
    const scoreB = consensusScores.get(b.id) ?? Number.POSITIVE_INFINITY;
    return scoreA - scoreB || a.score - b.score || a.id.localeCompare(b.id);
  })[0];
}
function candidateHasNativeRasterColumnSamplingRisk(candidate, lead) {
  const fidelity = candidate.sourceFidelity;
  const leadFidelity = fidelity?.leadMetrics[lead];
  return Boolean(
    candidateCapabilities(candidate.parameters).nativeGrid && candidate.parameters.vectorizer === "native-grid-path" && fidelity?.inkConnectedTransitionRecovery?.method === "near-continuous-vertical-source-ink-v1" && (leadFidelity?.largeJumpCount ?? 0) > 0
  );
}
function leadConsensusSelectionScore(candidate, peers, lead, nativeCentroidAvailable, maximumResampleSize) {
  if (!candidate.canonical) return Number.POSITIVE_INFINITY;
  const reference = canonicalLeadSegment(
    candidate.canonical,
    candidate.layout,
    lead
  );
  if (!reference) return Number.POSITIVE_INFINITY;
  const disagreements = peers.flatMap((peer) => {
    if (peer.id === candidate.id || !peer.canonical) return [];
    const rmseUv = candidateLeadAlignmentRmse(candidate, peer, lead);
    return Number.isFinite(rmseUv) ? [rmseUv] : [];
  });
  const consensusPenalty = disagreements.length > 0 ? median3(disagreements) : 0;
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = Math.max(leadQa?.expectedSamples ?? 0, 1);
  const missingPenalty = (leadQa?.missingSamples ?? expectedSamples) / expectedSamples * 40;
  const gapPenalty = (leadQa?.maxGapSamples ?? expectedSamples) / expectedSamples * 10;
  const upscalePenalty = nativeCentroidAvailable && candidate.parameters.upscaleToMaxDimension ? 12 : 0;
  const pathPenalty = nativeCentroidAvailable && candidate.parameters.vectorizer === "dynamic-path" ? 6 : 0;
  const resolutionPenalty = nativeCentroidAvailable && !candidate.parameters.upscaleToMaxDimension && candidate.parameters.vectorizer !== "dynamic-path" ? Math.max(
    0,
    (maximumResampleSize - candidate.parameters.resampleSize) / 100
  ) : 0;
  const sourceInkFidelityBonus = candidate.parameters.darkInkEnhancement ? -30 : 0;
  return consensusPenalty + missingPenalty + gapPenalty + upscalePenalty + pathPenalty + resolutionPenalty + sourceInkFidelityBonus;
}
function fuseLeadCandidates(reference, layout, leadSources, fullWidthRhythmLeads = /* @__PURE__ */ new Set()) {
  const rows = reference.rows.map(
    (row) => row.map(() => Number.NaN)
  );
  const fused = {
    leads: [...reference.leads],
    rows
  };
  for (const lead of ECG_LEADS) {
    const source = leadSources[lead];
    if (!source?.canonical) continue;
    const leadIndex = fused.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    if (fullWidthRhythmLeads.has(lead)) {
      const sourceLeadIndex = source.canonical.leads.indexOf(lead);
      if (sourceLeadIndex === -1) continue;
      const sampleCount2 = Math.min(rows.length, source.canonical.rows.length);
      for (let sample = 0; sample < sampleCount2; sample += 1) {
        rows[sample][leadIndex] = source.canonical.rows[sample][sourceLeadIndex];
      }
      continue;
    }
    const sourceSegment = canonicalLeadSegment(
      source.canonical,
      source.layout,
      lead
    );
    const targetSegment = canonicalLeadSegment(fused, layout, lead);
    if (!sourceSegment || !targetSegment) continue;
    const sampleCount = Math.min(
      sourceSegment.values.length,
      targetSegment.values.length
    );
    for (let sample = 0; sample < sampleCount; sample += 1) {
      rows[targetSegment.start + sample][leadIndex] = sourceSegment.values[sample];
    }
  }
  return fused;
}
function candidateHasCorroboratedFullWidthRhythmLead(candidate, peers, lead) {
  const observation = beginSelectionPredicate(peers, candidate.id, lead, "full-rhythm");
  const gate = (name, passed, measurements) => observation?.check(name, passed, measurements) ?? passed;
  const finish = (passed) => observation?.finish(passed) ?? passed;
  if (!gate("rhythm-layout", candidate.layout === "standard_3x4_with_r1") || !gate("rhythm-lead-II", lead === "II") || !gate("canonical-present", Boolean(candidate.canonical)) || !gate("trusted-panel", candidateHasTrustedLead(candidate, peers, lead))) return finish(false);
  const canonical2 = candidate.canonical;
  const leadIndex = canonical2.leads.indexOf(lead);
  if (!gate("nonempty-rhythm-column", leadIndex !== -1 && canonical2.rows.length > 0)) return finish(false);
  const values = canonical2.rows.map((row) => row[leadIndex]);
  const finiteSamples = values.filter(Number.isFinite).length;
  const minimumSamples = Math.ceil(values.length * MIN_PUBLISHABLE_LEAD_COVERAGE);
  if (!gate(
    "full-rhythm-coverage",
    finiteSamples >= minimumSamples,
    { finiteSamples, expectedSamples: values.length, minimumSamples }
  )) return finish(false);
  return finish(peers.some((peer) => {
    const peerObservation = observation?.peer(peer.id);
    const peerGate = (name, passed, measurements) => peerObservation?.check(name, passed, measurements) ?? passed;
    const peerFinish = (passed) => peerObservation?.finish(passed) ?? passed;
    if (!peerGate("different-candidate", peer.id !== candidate.id) || !peerGate("direct-candidate", !isDerivedCandidate(peer)) || !peerGate("independent-path", candidatePathsAreIndependent(candidate, peer)) || !peerGate("quantitative-timing", candidateHasQuantitativeTimingEvidence(peer)) || !peerGate("canonical-present", Boolean(peer.canonical)) || !peerGate("same-rhythm-layout", peer.layout === candidate.layout) || !peerGate("same-crop", candidateCropKey(peer) === candidateCropKey(candidate)) || !peerGate("semantic-identity", candidateHasSemanticLeadIdentity(peer, peers, lead))) return peerFinish(false);
    const capabilities = candidateCapabilities(peer.parameters);
    if (!peerGate("native-fidelity", !capabilities.nativeGrid || peer.sourceFidelity?.passed === true)) return peerFinish(false);
    const peerCanonical = peer.canonical;
    const peerLeadIndex = peerCanonical.leads.indexOf(lead);
    if (!peerGate("matching-rhythm-column", peerLeadIndex !== -1 && peerCanonical.rows.length === values.length)) return peerFinish(false);
    const peerValues = peerCanonical.rows.map((row) => row[peerLeadIndex]);
    const peerFinite = peerValues.filter(Number.isFinite).length;
    if (!peerGate(
      "full-rhythm-coverage",
      peerFinite >= minimumSamples,
      { finiteSamples: peerFinite, expectedSamples: peerValues.length, minimumSamples }
    )) return peerFinish(false);
    const rmseUv = alignSeries(values, peerValues).rmseUv;
    return peerFinish(peerGate(
      "full-rhythm-alignment",
      rmseUv <= DISAGREEMENT_THRESHOLD_UV,
      { rmseUv: Number.isFinite(rmseUv) ? rmseUv : null, maximumRmseUv: DISAGREEMENT_THRESHOLD_UV }
    ));
  }));
}
function buildUncertaintyRows(selected2, candidates, preprocessing, publishedCanonical = selected2.canonical, options = {}) {
  if (!publishedCanonical) return [];
  const sourceSupportedRhythm = candidateHasSourceGridTiming(selected2);
  const includeFullRhythm = sourceSupportedRhythm || options.forPublication === true;
  const comparableCandidates = candidates.filter(
    (candidate) => candidateEligibleForSelection(candidate) && (candidate.id === selected2.id || !isDerivedCandidate(candidate)) && candidate.canonical && candidateCropKey(candidate) === candidateCropKey(selected2) && normalizeQaLayout(candidate.layout) === normalizeQaLayout(selected2.layout) && (!selected2.sourceFidelity?.passed || candidate.sourceFidelity?.passed)
  );
  const annotationRanges = candidateHasPixelAnnotationExclusion(selected2) ? {} : annotationRangesByLead(
    preprocessing,
    selected2.layout,
    publishedCanonical.rows.length,
    selected2.panelTimingCorrections,
    selected2.parameters
  );
  const result = [];
  for (const lead of ECG_LEADS) {
    const publishedSegment = canonicalLeadSegment(
      publishedCanonical,
      selected2.layout,
      lead,
      includeFullRhythm
    );
    const reviewSegment = selected2.canonical ? canonicalLeadSegment(selected2.canonical, selected2.layout, lead, includeFullRhythm) : publishedSegment;
    if (!publishedSegment || !reviewSegment) continue;
    const alignedSeries = comparableCandidates.flatMap((candidate) => {
      if (candidate.id !== selected2.id && !candidateHasStructurallyCompleteLead(candidate, lead)) {
        return [];
      }
      if (includeFullRhythm && selected2.layout === "standard_3x4_with_r1" && lead === "II" && candidate.id !== selected2.id && !candidateHasCorroboratedFullWidthRhythmLead(candidate, candidates, lead)) return [];
      const segment = candidate.canonical ? canonicalLeadSegment(candidate.canonical, candidate.layout, lead, includeFullRhythm) : null;
      if (!segment) return [];
      if (candidate.id === selected2.id) {
        return [{ values: reviewSegment.values }];
      }
      return [{ values: alignSeries(reviewSegment.values, segment.values).values }];
    });
    publishedSegment.values.forEach((selectedValue, leadSample) => {
      const canonicalSample = publishedSegment.start + leadSample;
      const candidateValues = alignedSeries.map((series) => series.values[leadSample]).filter(Number.isFinite);
      const candidateSpreadUv = candidateValues.length > 1 ? Math.max(...candidateValues) - Math.min(...candidateValues) : 0;
      const annotationOverlap = (annotationRanges[lead] ?? []).some(
        ({ start, end }) => canonicalSample >= start && canonicalSample < end
      );
      const disagreement = candidateValues.length > 1 && candidateSpreadUv >= DISAGREEMENT_THRESHOLD_UV;
      let status = "observed";
      if (annotationOverlap && disagreement) {
        status = "uncertain_annotation_and_disagreement";
      } else if (annotationOverlap) {
        status = "uncertain_annotation";
      } else if (!Number.isFinite(selectedValue)) {
        status = "missing";
      } else if (disagreement) {
        status = "uncertain_candidate_disagreement";
      }
      result.push({
        lead,
        leadSample,
        timeSeconds: leadSample / SAMPLE_RATE_HZ,
        canonicalSample,
        valueUv: selectedValue,
        reviewEstimateUv: annotationOverlap ? reviewSegment.values[leadSample] : Number.NaN,
        status,
        annotationOverlap,
        candidateCount: candidateValues.length,
        candidateSpreadUv
      });
    });
  }
  return result;
}
function updateQaWithUncertainty(selected2, uncertaintyRows) {
  if (!selected2.qa) return;
  let uncertainTotal = 0;
  for (const lead of ECG_LEADS) {
    const rows = uncertaintyRows.filter((row) => row.lead === lead);
    const spreads = rows.map((row) => row.candidateSpreadUv).filter(Number.isFinite).sort((a, b) => a - b);
    const uncertainSamples = rows.filter(
      (row) => row.status.startsWith("uncertain_") || row.status === "uncertainty_unavailable"
    ).length;
    uncertainTotal += uncertainSamples;
    const leadQa = selected2.qa.leads[lead];
    if (!leadQa) continue;
    leadQa.candidateSpreadUvP95 = percentile(spreads, 0.95);
    leadQa.candidateSpreadUvMax = spreads.at(-1) ?? 0;
    leadQa.uncertainSamples = uncertainSamples;
    if (uncertainSamples > 0) {
      selected2.qa.warnings.push({
        lead,
        severity: "warning",
        message: rows.some((row) => row.status === "uncertainty_unavailable") ? `${lead} has ${uncertainSamples} sample(s) flagged for annotation overlap, candidate disagreement or unavailable quantitative uncertainty.` : `${lead} has ${uncertainSamples} sample(s) flagged for annotation overlap or candidate disagreement.`
      });
    }
  }
  if (uncertainTotal > 0) {
    selected2.qa.summary = `${selected2.qa.summary} ${uncertainTotal} sample(s) carry explicit uncertainty flags.`;
  }
}
function reliabilitySummary(selected2, uncertaintyRows, preprocessing, publicationReasonCode) {
  const inputQualityOutcome = preprocessing.inputQuality?.outcome;
  const confidenceReasons = [];
  if (publicationReasonCode === "reviewable_constrained") {
    confidenceReasons.push(
      "All 12 expected trace positions were recoverable, but the result did not meet the strongest independent-agreement or source-verification threshold."
    );
  }
  if (publicationReasonCode === "unstable_neural_confirmation") {
    confidenceReasons.push(
      "Repeated neural extraction was not fully stable; the recoverable result was retained for source comparison."
    );
  }
  if (!candidateHasExplicitSemanticLayoutEvidence(selected2) && candidateHasProvisionalLayoutLeadIdentity(selected2)) {
    confidenceReasons.push(
      "Printed lead labels were not fully confirmed by OCR. Lead identities are provisionally assigned from the detected standard layout; verify every label against the source before acceptance."
    );
  }
  if (inputQualityOutcome && inputQualityOutcome !== "acceptable") {
    confidenceReasons.push(
      "The source is below one or more preferred acquisition-fidelity targets; effective resolution and uncertainty should be reviewed."
    );
  }
  if (selected2.sourceFidelity && !selected2.sourceFidelity.passed) {
    confidenceReasons.push(
      "Direct pixel-to-trace source verification did not pass for the selected candidate."
    );
  }
  if (selected2.qa && !selected2.qa.passed) {
    confidenceReasons.push(
      `Lead-level QA reported ${selected2.qa.warnings.length} warning(s).`
    );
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
    effectiveSampleRateHz: selected2.effectiveSampleRateHz ?? SAMPLE_RATE_HZ,
    uncertainSampleCount: uncertaintyRows.filter(
      (row) => row.status.startsWith("uncertain_") || row.status === "uncertainty_unavailable"
    ).length,
    missingSampleCount: uncertaintyRows.filter(
      (row) => !Number.isFinite(row.valueUv)
    ).length,
    confidence: confidenceReasons.length > 0 ? "lower" : "standard",
    confidenceReasons,
    ...inputQualityOutcome ? { inputQualityOutcome } : {},
    inputQualityReasons: preprocessing.inputQuality?.reasons ?? [],
    reviewRequired: true
  };
}
async function writeUncertaintyCsv(uncertaintyRows, outputPath) {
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
      "candidate_spread_uv"
    ].join(",")
  ];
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
        row.candidateSpreadUv
      ].join(",")
    );
  }
  await import_node_fs9.promises.writeFile(outputPath, `${lines.join("\n")}
`, "utf8");
}
async function writeDigitizationProvenance({
  path: outputPath,
  preprocessing,
  selected: selected2,
  candidates,
  reliability,
  calibration,
  pipelineEvidence,
  coordinateEvidenceFile,
  sourceTimePublication
}) {
  const provenance = {
    version: 5,
    generatedAt: (/* @__PURE__ */ new Date()).toISOString(),
    input: {
      sourceSha256: preprocessing.sourceSha256,
      width: preprocessing.source.width,
      height: preprocessing.source.height,
      format: preprocessing.source.format,
      originalPreserved: true
    },
    preprocessing: {
      workingImage: preprocessing.workingImage ? {
        ...preprocessing.workingImage,
        file: "preprocessing/working_source.png",
        morphologyReconstructed: false
      } : void 0,
      inputQuality: preprocessing.inputQuality,
      execution: preprocessing.execution,
      annotationMask: preprocessing.annotationMask,
      preparedImage: preprocessing.preparedImage,
      evidenceMaps: preprocessing.evidenceMaps ? {
        ...preprocessing.evidenceMaps,
        files: {
          enhanced: "preprocessing/enhanced.png",
          backgroundFlattened: "preprocessing/background_flattened.png",
          traceProbability: "preprocessing/trace_probability.png",
          gridProbability: "preprocessing/grid_probability.png",
          exclusionMask: "preprocessing/exclusion_mask.png"
        }
      } : void 0,
      adaptivePreprocessing: preprocessing.adaptivePreprocessing,
      geometryCorrection: preprocessing.geometryCorrection,
      artifactPreprocessing: preprocessing.artifactPreprocessing
    },
    digitization: {
      engine: "Open-ECG-Digitizer",
      nominalSampleRateHz: SAMPLE_RATE_HZ,
      publicationPolicy: {
        id: DIGITIZER_POLICY_ID,
        version: DIGITIZER_POLICY_VERSION,
        evidenceBasis: DIGITIZER_POLICY_EVIDENCE_BASIS
      },
      pipelineEvidence,
      selectorCalibrationProfileId: SELECTOR_CALIBRATION_PROFILE_ID,
      selectorCalibrationTraining: SELECTOR_CALIBRATION_TRAINING,
      selectedCandidateId: selected2.id,
      selectedLayout: selected2.layout,
      selectedLayoutCost: selected2.layoutCost,
      selectedEffectiveSampleRateHz: selected2.effectiveSampleRateHz,
      selectedComputeDevice: selected2.parameters.device,
      ...sourceTimePublication ? { sourceTimePublication } : {},
      ...selected2.sourceCoordinateEvidence ? { decoderCorrespondence: {
        ...selected2.sourceCoordinateEvidence,
        file: coordinateEvidenceFile ?? null,
        scope: "raw selected decoder before publication exclusions and any time conversion"
      } } : {},
      sourceTransforms: candidates.filter((candidate) => candidate.status === "completed" && !isDerivedCandidate(candidate)).map((candidate) => ({
        candidateId: candidate.id,
        ...sourceTransformChain(preprocessing, candidate.parameters, candidate.inputPreparation),
        decoderResampling: {
          targetLongEdgePixels: candidate.parameters.resampleSize ?? null,
          note: "The transform ends at the candidate input raster; decoder-internal resampling is separate."
        }
      })),
      physicalEvidence: calibrationEvidence(calibration),
      calibration: calibration ?? {
        method: "not-detected",
        detected: false,
        confidence: 0
      },
      panelTimingNormalization: {
        method: "layout-column affine expansion from shared dense lead support",
        corrections: selected2.panelTimingCorrections ?? [],
        rawCandidateCsvPreserved: (selected2.panelTimingCorrections?.length ?? 0) > 0
      },
      selectionPolicy: {
        minimumFiniteSamplesPerLead: MIN_SCORABLE_LEAD_SAMPLES,
        minimumFiniteCoveragePerLead: MIN_SCORABLE_LEAD_COVERAGE,
        minimumPublishableCoveragePerLead: MIN_PUBLISHABLE_LEAD_COVERAGE,
        minimumSourceVerifiedBoundaryCoveragePerLead: MIN_SOURCE_VERIFIED_BOUNDARY_COVERAGE,
        minimumReviewOnlyCoveragePerLead: MIN_REVIEWABLE_LEAD_COVERAGE,
        minimumNativeGridLayoutConfidenceForReviewOnly: MIN_REVIEW_LAYOUT_CONFIDENCE,
        minimumGeometryConstrained3x4Confidence: MIN_GEOMETRY_CONSTRAINED_3X4_CONFIDENCE,
        minimumGeometryConstrained6x2Confidence: MIN_GEOMETRY_CONSTRAINED_6X2_CONFIDENCE,
        minimumNativeGridReviewableLeadFractionForReviewOnly: MIN_REVIEW_LAYOUT_LEAD_FRACTION,
        requireCandidateAgreementWithinUv: DISAGREEMENT_THRESHOLD_UV,
        candidateAlignmentTimeScales: ALIGNMENT_TIME_SCALES,
        candidateAlignmentTrimFraction: ALIGNMENT_TRIM_FRACTION,
        candidateAlignmentSearchMaximumSamples: ALIGNMENT_SEARCH_MAX_SAMPLES,
        maximumPeerSupportedGapRepairSamples: MAX_PEER_GAP_REPAIR_SAMPLES,
        peerGapRepairRequires: "Two aligned conservative peers, or one source-pixel-verified peer, with boundary and per-sample agreement.",
        rejectLeadScopedQaErrorsForPublishableOutput: true,
        allowSourceVerifiedBoundaryLimitedPublication: true,
        sourceVerifiedBoundaryLimitedPublicationRequires: "Contiguous source-backed samples, no internal gap, no outside-panel samples, no lead QA error, and no unsafe excursion.",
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
        lowResolutionNativeCorroborationRequires: "Review-only retention requires agreement between the untouched and prepared native traces; a deterministic upscaled trace is retained as a third audit view, and effective sampling remains capped to source resolution.",
        annotationReviewVisualization: "Dashed selected-candidate estimate in shaded annotation intervals; excluded from quantitative signal CSVs.",
        annotationOutputMarginFraction: {
          default: ANNOTATION_OUTPUT_MARGIN_FRACTION,
          blue: BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION
        },
        constrainedPanelBoundaryMaskFraction: {
          start: CONSTRAINED_PANEL_START_MASK_FRACTION,
          end: CONSTRAINED_PANEL_END_MASK_FRACTION
        },
        minimumRobustLeadAmplitudeUv: MIN_ROBUST_LEAD_AMPLITUDE_UV
      },
      candidates: candidates.map((candidate) => ({
        ...publicCandidate(candidate),
        ancestry: candidateAncestry(candidate, preprocessing, calibration),
        selected: candidate.id === selected2.id
      }))
    },
    uncertainty: {
      candidateAlignmentRadiusSamples: ALIGNMENT_RADIUS_SAMPLES,
      disagreementThresholdUv: DISAGREEMENT_THRESHOLD_UV,
      annotationMapping: candidateHasPixelAnnotationExclusion(selected2) ? "Exact annotation mask pixels were excluded in the verified working-source frame before native vectorization and source-support checks; excluded waveform samples remain explicit gaps. Mask identities and counts are retained in sourceInkEvidence.annotationExclusion." : "Source-coordinate annotation boxes were transformed into the selected working/corrected/cropped candidate raster before mapping to the nearest supported lead panel with a horizontal safety margin.",
      ...reliability
    }
  };
  await import_node_fs9.promises.writeFile(
    outputPath,
    `${JSON.stringify(provenance, finiteJsonNumber, 2)}
`,
    "utf8"
  );
}
function annotationRangesByLead(preprocessing, layout, canonicalLength, timingCorrections = [], candidateParameters) {
  const normalizedLayout = normalizeQaLayout(layout);
  const layoutRows = normalizedLayout ? ECG_LAYOUTS[normalizedLayout] : void 0;
  const ranges = {};
  if (!layoutRows) return ranges;
  const columnCount = Math.max(...layoutRows.rows.map((row) => row.length));
  const annotationFrame = annotationCandidateFrame(
    preprocessing,
    candidateParameters
  );
  for (const sourceComponent of preprocessing.annotationMask.components) {
    const component = annotationFrame.map(sourceComponent);
    if (!component) continue;
    const marginFraction = component.dominantColor === "blue" ? BLUE_ANNOTATION_OUTPUT_MARGIN_FRACTION : ANNOTATION_OUTPUT_MARGIN_FRACTION;
    const horizontalMargin = Math.max(
      6,
      Math.round(annotationFrame.width * marginFraction)
    );
    const centerX = (component.x0 + component.x1) / 2;
    const centerY = (component.y0 + component.y1) / 2;
    const column = clamp(
      Math.floor(centerX / annotationFrame.width * columnCount),
      0,
      columnCount - 1
    );
    const row = layoutRows.rows.reduce(
      (best, _entry, index) => {
        const rowCenter = (index + 0.5) / layoutRows.pageRows * annotationFrame.height;
        const distance = Math.abs(centerY - rowCenter);
        return distance < best.distance ? { index, distance } : best;
      },
      { index: 0, distance: Number.POSITIVE_INFINITY }
    ).index;
    const lead = layoutRows.rows[row]?.[column];
    if (!lead) continue;
    let start = clamp(
      Math.floor(
        (component.x0 - horizontalMargin) / annotationFrame.width * canonicalLength
      ),
      0,
      canonicalLength
    );
    let end = clamp(
      Math.ceil(
        (component.x1 + horizontalMargin) / annotationFrame.width * canonicalLength
      ),
      0,
      canonicalLength
    );
    const correction = timingCorrections.find(
      (candidate) => candidate.column === column
    );
    if (correction) {
      const segmentSamples = Math.floor(canonicalLength / columnCount);
      const segmentStart = column * segmentSamples;
      const segmentEnd = column === columnCount - 1 ? canonicalLength : segmentStart + segmentSamples;
      start = clamp(
        Math.floor(
          segmentStart + (start - segmentStart - correction.sourceStart) * correction.scale
        ),
        segmentStart,
        segmentEnd
      );
      end = clamp(
        Math.ceil(
          segmentStart + (end - segmentStart - correction.sourceStart) * correction.scale
        ),
        segmentStart,
        segmentEnd
      );
    }
    ;
    (ranges[lead] ??= []).push({ start, end });
  }
  return ranges;
}
function annotationCandidateFrame(preprocessing, candidateParameters) {
  const chain = sourceTransformChain(preprocessing, { inputVariant: candidateParameters?.inputVariant });
  const baseWidth = chain.candidateSize.width;
  const baseHeight = chain.candidateSize.height;
  const crop = candidateParameters?.cropBox;
  const width = crop ? crop.right - crop.left : baseWidth;
  const height = crop ? crop.bottom - crop.top : baseHeight;
  const mapPoint = (x, y) => transformPoint(chain.originalToCandidate, { x, y });
  return {
    width: Math.max(1, width),
    height: Math.max(1, height),
    map(component) {
      const corners = [
        mapPoint(component.x0, component.y0),
        mapPoint(component.x1, component.y0),
        mapPoint(component.x1, component.y1),
        mapPoint(component.x0, component.y1)
      ];
      const xValues = corners.map((point) => point.x - (crop?.left ?? 0));
      const yValues = corners.map((point) => point.y - (crop?.top ?? 0));
      const x0 = Math.max(0, Math.min(...xValues));
      const y0 = Math.max(0, Math.min(...yValues));
      const x1 = Math.min(width, Math.max(...xValues));
      const y1 = Math.min(height, Math.max(...yValues));
      if (x1 <= x0 || y1 <= y0) return null;
      return { ...component, x0, y0, x1, y1 };
    }
  };
}
function suppressAnnotatedSamples(canonical2, preprocessing, layout, timingCorrections = [], candidateParameters) {
  const rows = canonical2.rows.map((row) => [...row]);
  const ranges = annotationRangesByLead(
    preprocessing,
    layout,
    canonical2.rows.length,
    timingCorrections,
    candidateParameters
  );
  for (const [lead, leadRanges] of Object.entries(ranges)) {
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) continue;
    for (const { start, end } of leadRanges) {
      for (let sample = start; sample < end; sample += 1) {
        if (rows[sample]) rows[sample][leadIndex] = Number.NaN;
      }
    }
  }
  return {
    leads: [...canonical2.leads],
    rows
  };
}
function canonicalLeadSegment(canonical2, layout, lead, sourceSupportedRhythm = false) {
  const leadIndex = canonical2.leads.indexOf(lead);
  if (leadIndex === -1) return null;
  const normalizedLayout = normalizeQaLayout(layout);
  const layoutColumns = normalizedLayout ? LAYOUT_COLUMNS[normalizedLayout] : void 0;
  if (!layoutColumns || !(lead in layoutColumns)) return null;
  if (sourceSupportedRhythm && layout === "standard_3x4_with_r1" && lead === "II") {
    return { start: 0, end: canonical2.rows.length, values: canonical2.rows.map((row) => row[leadIndex]) };
  }
  const columnCount = Math.max(...Object.values(layoutColumns)) + 1;
  const segmentSamples = Math.floor(canonical2.rows.length / columnCount);
  const column = layoutColumns[lead] ?? 0;
  const start = column * segmentSamples;
  const end = column === columnCount - 1 ? canonical2.rows.length : start + segmentSamples;
  return {
    start,
    end,
    values: canonical2.rows.slice(start, end).map((row) => row[leadIndex])
  };
}
function normalizeCanonicalPanelTiming(canonical2, layout) {
  const normalizedLayout = normalizeQaLayout(layout);
  const layoutColumns = normalizedLayout ? LAYOUT_COLUMNS[normalizedLayout] : void 0;
  if (!layoutColumns) return { canonical: canonical2, corrections: [] };
  const columnCount = Math.max(...Object.values(layoutColumns)) + 1;
  if (columnCount <= 1) return { canonical: canonical2, corrections: [] };
  const segmentSamples = Math.floor(canonical2.rows.length / columnCount);
  if (segmentSamples < 2) return { canonical: canonical2, corrections: [] };
  const rows = canonical2.rows.map((row) => [...row]);
  const corrections = [];
  for (let column = 0; column < columnCount; column += 1) {
    const segmentStart = column * segmentSamples;
    const segmentEnd = column === columnCount - 1 ? canonical2.rows.length : segmentStart + segmentSamples;
    const targetSamples = segmentEnd - segmentStart;
    const supports = Object.entries(layoutColumns).filter(([, leadColumn]) => leadColumn === column).flatMap(([lead]) => {
      const leadIndex = canonical2.leads.indexOf(lead);
      if (leadIndex === -1) return [];
      const values = canonical2.rows.slice(segmentStart, segmentEnd).map((row) => row[leadIndex]);
      const finiteIndices = values.flatMap(
        (value, index) => Number.isFinite(value) ? [index] : []
      );
      if (finiteIndices.length === 0) return [];
      const first = finiteIndices[0];
      const last = finiteIndices.at(-1) ?? first;
      const span = last - first + 1;
      return [{
        lead,
        leadIndex,
        values,
        first,
        last,
        span,
        density: finiteIndices.length / span
      }];
    });
    const references = supports.filter(
      (support) => support.span >= targetSamples * 0.9 && support.density >= 0.9
    );
    if (references.length < 2) continue;
    const sourceStart = Math.min(...references.map((support) => support.first));
    const sourceEnd = Math.max(...references.map((support) => support.last));
    const sourceIntervals = sourceEnd - sourceStart;
    const targetIntervals = targetSamples - 1;
    if (sourceIntervals <= 0) continue;
    const scale = targetIntervals / sourceIntervals;
    const boundaryTolerance = Math.ceil(targetSamples * 0.05);
    const startSpread = Math.max(...references.map((support) => support.first)) - sourceStart;
    const endSpread = sourceEnd - Math.min(...references.map((support) => support.last));
    if (scale < 1.005 || scale > 1.2 || startSpread > boundaryTolerance || endSpread > boundaryTolerance) {
      continue;
    }
    for (const support of supports) {
      const normalizedValues = resamplePanelValues(
        support.values,
        sourceStart,
        sourceEnd,
        targetSamples
      );
      normalizedValues.forEach((value, index) => {
        rows[segmentStart + index][support.leadIndex] = value;
      });
    }
    corrections.push({
      column,
      sourceStart,
      sourceEnd,
      scale,
      referenceLeads: references.map((support) => support.lead)
    });
  }
  return {
    canonical: {
      leads: [...canonical2.leads],
      rows
    },
    corrections
  };
}
function resamplePanelValues(values, sourceStart, sourceEnd, targetSamples) {
  const output2 = Array.from({ length: targetSamples }, () => Number.NaN);
  if (targetSamples < 2 || sourceEnd <= sourceStart) return output2;
  const scale = (targetSamples - 1) / (sourceEnd - sourceStart);
  let runStart = null;
  for (let index = 0; index <= values.length; index += 1) {
    const finite3 = index < values.length && Number.isFinite(values[index]);
    if (finite3 && runStart === null) runStart = index;
    if (finite3 || runStart === null) continue;
    const runEnd = index - 1;
    if (runStart === runEnd) {
      const targetIndex = Math.round((runStart - sourceStart) * scale);
      if (targetIndex >= 0 && targetIndex < targetSamples) {
        output2[targetIndex] = values[runStart];
      }
      runStart = null;
      continue;
    }
    const targetStart = Math.max(
      0,
      Math.ceil((runStart - sourceStart) * scale - 1e-9)
    );
    const targetEnd = Math.min(
      targetSamples - 1,
      Math.floor((runEnd - sourceStart) * scale + 1e-9)
    );
    for (let targetIndex = targetStart; targetIndex <= targetEnd; targetIndex += 1) {
      const sourceIndex = sourceStart + targetIndex / scale;
      const lower = Math.max(runStart, Math.floor(sourceIndex));
      const upper = Math.min(runEnd, Math.ceil(sourceIndex));
      if (lower === upper) {
        output2[targetIndex] = values[lower];
      } else {
        const weight = sourceIndex - lower;
        output2[targetIndex] = values[lower] * (1 - weight) + values[upper] * weight;
      }
    }
    runStart = null;
  }
  return output2;
}
function alignSeries(reference, comparison) {
  let best = {
    shift: 0,
    timeScale: 1,
    offsetUv: 0,
    rmseUv: Number.POSITIVE_INFINITY
  };
  const searchStride = Math.max(
    1,
    Math.ceil(reference.length / ALIGNMENT_SEARCH_MAX_SAMPLES)
  );
  for (const timeScale of ALIGNMENT_TIME_SCALES) {
    for (let shift = -ALIGNMENT_RADIUS_SAMPLES; shift <= ALIGNMENT_RADIUS_SAMPLES; shift += 1) {
      const metrics = alignmentMetrics(
        reference,
        comparison,
        timeScale,
        shift,
        searchStride
      );
      if (metrics && metrics.rmseUv < best.rmseUv) {
        best = { shift, timeScale, ...metrics };
      }
    }
  }
  const fullMetrics = alignmentMetrics(
    reference,
    comparison,
    best.timeScale,
    best.shift,
    1
  );
  if (fullMetrics) {
    best = { ...best, ...fullMetrics };
  }
  const values = reference.map((_, index) => {
    const value = sampleAffineSeries(
      comparison,
      index,
      reference.length,
      best.timeScale,
      best.shift
    );
    return Number.isFinite(value) ? value - best.offsetUv : Number.NaN;
  });
  return { ...best, values };
}
function candidateLeadAlignmentRmse(first, second, lead) {
  const [referenceCandidate, comparisonCandidate] = first.id.localeCompare(second.id) <= 0 ? [first, second] : [second, first];
  let comparisonCache = LEAD_ALIGNMENT_RMSE_CACHE.get(referenceCandidate);
  if (!comparisonCache) {
    comparisonCache = /* @__PURE__ */ new WeakMap();
    LEAD_ALIGNMENT_RMSE_CACHE.set(referenceCandidate, comparisonCache);
  }
  let leadCache = comparisonCache.get(comparisonCandidate);
  if (!leadCache) {
    leadCache = /* @__PURE__ */ new Map();
    comparisonCache.set(comparisonCandidate, leadCache);
  }
  const cached = leadCache.get(lead);
  if (cached !== void 0) return cached;
  const reference = referenceCandidate.canonical ? canonicalLeadSegment(
    referenceCandidate.canonical,
    referenceCandidate.layout,
    lead
  ) : null;
  const comparison = comparisonCandidate.canonical ? canonicalLeadSegment(
    comparisonCandidate.canonical,
    comparisonCandidate.layout,
    lead
  ) : null;
  const rmseUv = reference && comparison ? alignSeries(reference.values, comparison.values).rmseUv : Number.POSITIVE_INFINITY;
  leadCache.set(lead, rmseUv);
  return rmseUv;
}
function alignmentMetrics(reference, comparison, timeScale, shift, stride) {
  const differences = [];
  let inspectedSamples = 0;
  for (let index = 0; index < reference.length; index += stride) {
    inspectedSamples += 1;
    const a = reference[index];
    const b = sampleAffineSeries(
      comparison,
      index,
      reference.length,
      timeScale,
      shift
    );
    if (Number.isFinite(a) && Number.isFinite(b)) {
      differences.push(b - a);
    }
  }
  if (differences.length < Math.min(inspectedSamples, Math.max(20, Math.ceil(inspectedSamples * 0.6)))) {
    return void 0;
  }
  const offsetUv = median3(differences);
  const residuals = differences.map((difference) => difference - offsetUv).sort((a, b) => Math.abs(a) - Math.abs(b));
  const retainedCount = Math.max(
    1,
    Math.ceil(residuals.length * (1 - ALIGNMENT_TRIM_FRACTION))
  );
  let squaredError = 0;
  for (let index = 0; index < retainedCount; index += 1) {
    squaredError += residuals[index] ** 2;
  }
  return {
    offsetUv,
    rmseUv: Math.sqrt(squaredError / retainedCount)
  };
}
function sampleAffineSeries(values, referenceIndex, referenceLength, timeScale, shift) {
  const referenceCenter = (referenceLength - 1) / 2;
  const comparisonIndex = referenceCenter + (referenceIndex - referenceCenter) * timeScale + shift;
  const lower = Math.floor(comparisonIndex);
  const upper = Math.ceil(comparisonIndex);
  if (lower < 0 || upper >= values.length) return Number.NaN;
  const lowerValue = values[lower];
  const upperValue = values[upper];
  if (!Number.isFinite(lowerValue) || !Number.isFinite(upperValue)) {
    return Number.NaN;
  }
  if (lower === upper) return lowerValue;
  const weight = comparisonIndex - lower;
  return lowerValue * (1 - weight) + upperValue * weight;
}
function median3(values) {
  const finite3 = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (finite3.length === 0) return Number.NaN;
  const midpoint = Math.floor(finite3.length / 2);
  return finite3.length % 2 === 0 ? (finite3[midpoint - 1] + finite3[midpoint]) / 2 : finite3[midpoint];
}
function percentile(sortedValues, fraction) {
  if (sortedValues.length === 0) return 0;
  const index = Math.min(
    sortedValues.length - 1,
    Math.max(0, Math.ceil(sortedValues.length * fraction) - 1)
  );
  return sortedValues[index];
}
function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}
function finiteJsonNumber(_key, value) {
  return typeof value === "number" && !Number.isFinite(value) ? null : value;
}
function evaluateQa(canonical2, layout, sourceSupportedRhythm = false) {
  const warnings = [];
  const leads = {};
  const qaLayout = normalizeQaLayout(layout);
  const layoutColumns = qaLayout ? LAYOUT_COLUMNS[qaLayout] : void 0;
  const configuredColumnCount = qaLayout ? Math.max(...Object.values(layoutColumns ?? { only: 0 })) + 1 : 0;
  const columnCount = configuredColumnCount || 1;
  const segmentSamples = Math.floor(canonical2.rows.length / columnCount);
  if (!layoutColumns) {
    warnings.push({
      severity: "warning",
      message: layout ? `Lead QA does not know the ${layout} layout.` : "Lead QA could not read the detected layout."
    });
  }
  for (const lead of ECG_LEADS) {
    if (layoutColumns && !(lead in layoutColumns)) {
      leads[lead] = {
        expectedSamples: 0,
        finiteSamples: 0,
        missingSamples: 0,
        maxGapSamples: 0,
        outsideSegmentSamples: 0
      };
      continue;
    }
    const leadIndex = canonical2.leads.indexOf(lead);
    if (leadIndex === -1) {
      leads[lead] = {
        finiteSamples: 0,
        missingSamples: segmentSamples,
        maxGapSamples: segmentSamples,
        outsideSegmentSamples: 0
      };
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} is missing from the canonical CSV.`
      });
      continue;
    }
    const expectedColumn = layoutColumns?.[lead] ?? 0;
    const fullRhythm = sourceSupportedRhythm && layout === "standard_3x4_with_r1" && lead === "II";
    const start = fullRhythm ? 0 : expectedColumn * segmentSamples;
    const end = fullRhythm || expectedColumn === columnCount - 1 ? canonical2.rows.length : start + segmentSamples;
    const values = canonical2.rows.map((row) => row[leadIndex]);
    const finite3 = values.map((value) => Number.isFinite(value));
    const segmentFinite = finite3.slice(start, end);
    const finiteSamples = segmentFinite.filter(Boolean).length;
    const expectedSamples = end - start;
    const missingSamples = expectedSamples - finiteSamples;
    const finiteSegmentValues = values.slice(start, end).filter(Number.isFinite).sort((a, b) => a - b);
    const robustAmplitudeUv = finiteSegmentValues.length > 0 ? percentile(finiteSegmentValues, 0.99) - percentile(finiteSegmentValues, 0.01) : 0;
    const isFullWidthRhythmLead = lead === "II" && Boolean(layout?.toLowerCase().includes("with_r1"));
    const outsideSegmentSamples = layoutColumns && !isFullWidthRhythmLead ? finite3.filter((value, index) => value && (index < start || index >= end)).length : 0;
    const gaps = contiguousGaps(segmentFinite);
    const maxGapSamples = gaps.reduce((max, gap) => Math.max(max, gap.length), 0);
    leads[lead] = {
      expectedSamples,
      finiteSamples,
      missingSamples,
      maxGapSamples,
      outsideSegmentSamples
    };
    if (missingSamples > 0) {
      warnings.push({
        lead,
        severity: "warning",
        message: `${lead} has ${missingSamples} missing sample(s) in its expected panel.`
      });
    }
    const minimumScorableSamples = minimumScorableLeadSamples(expectedSamples);
    if (finiteSamples < minimumScorableSamples) {
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} has only ${finiteSamples} of ${expectedSamples} expected samples; at least ${minimumScorableSamples} (${Math.round(MIN_SCORABLE_LEAD_COVERAGE * 100)}%) are required for selection.`
      });
    }
    if (finiteSamples >= minimumScorableSamples && robustAmplitudeUv < MIN_ROBUST_LEAD_AMPLITUDE_UV) {
      warnings.push({
        lead,
        severity: "error",
        message: `${lead} is near-flat (${robustAmplitudeUv.toFixed(1)} \xB5V robust amplitude); finite placeholder samples are not treated as an observed ECG trace.`
      });
    }
    const longGaps = gaps.filter((gap) => gap.length >= 10);
    for (const gap of longGaps.slice(0, 2)) {
      const isPanelTransition = gap.start < expectedSamples * 0.15 || gap.end > expectedSamples * 0.85;
      warnings.push({
        lead,
        severity: isPanelTransition ? "warning" : "error",
        message: `${lead} has a ${gap.length}-sample ${isPanelTransition ? "panel-transition" : "internal"} gap near sample ${start + gap.start}.`
      });
    }
    if (outsideSegmentSamples > 0) {
      warnings.push({
        lead,
        severity: "warning",
        message: `${lead} has ${outsideSegmentSamples} finite sample(s) outside its expected segment.`
      });
    }
  }
  const passed = warnings.every((warning2) => warning2.severity !== "error");
  const errorCount = warnings.filter((warning2) => warning2.severity === "error").length;
  const warningCount = warnings.length - errorCount;
  return {
    passed,
    summary: passed ? warningCount > 0 ? `Lead QA found no internal-gap errors; ${warningCount} coverage warning(s) still require review.` : "Lead QA passed with complete expected segments." : `${errorCount} lead QA error(s) need visual review.`,
    warnings,
    leads
  };
}
function normalizeQaLayout(layout) {
  return normalizeSupportedEcgLayout(layout) ?? Object.keys(PARTIAL_LAYOUT_LEADS).find(
    (candidate) => layout === candidate || layout?.startsWith(`${candidate}_`)
  ) ?? layout;
}
function scoreCandidate(qa, layout, layoutCost, candidate, preprocessing) {
  const errorCount = qa.warnings.filter((warning2) => warning2.severity === "error").length;
  const warningCount = qa.warnings.length - errorCount;
  const missingSamples = Object.values(qa.leads).reduce(
    (total, lead) => total + lead.missingSamples,
    0
  );
  const maxGap = Object.values(qa.leads).reduce(
    (max, lead) => Math.max(max, lead.maxGapSamples),
    0
  );
  return {
    errorPenalty: errorCount * 1e5,
    warningPenalty: warningCount * 1e4,
    missingPenalty: missingSamples * 10,
    gapPenalty: maxGap,
    layoutPenalty: (layoutCost ?? 1) * 100,
    annotationRiskPenalty: preprocessing.annotationMask.maskedPixels > 0 && candidate.inputVariant === "original" ? 25e3 : 0,
    permissiveThresholdPenalty: typeof candidate.labelThresh === "number" && candidate.labelThresh < 0.1 ? 25e4 : 0,
    candidateDisagreementPenalty: 0,
    layoutCalibrationPenalty: selectorCalibrationEvidence(
      layout,
      candidate,
      preprocessing
    ).penalty
  };
}
function candidatePublicationRank(candidate) {
  const warningPenalty = candidate.scoreBreakdown?.warningPenalty ?? 0;
  return candidate.score - warningPenalty + warningPenalty * DIGITIZER_POLICY.publicationWarningPenaltyWeight;
}
function selectSafestCandidate(completed, preprocessing) {
  const scorable = completed.filter(
    (candidate) => candidateHasAllTrustedLeads(candidate, completed)
  );
  if (scorable.length === 0) return void 0;
  const conservative = scorable.filter(
    (candidate) => candidate.parameters.labelThresh === void 0 || candidate.parameters.labelThresh >= 0.1
  );
  const pool = conservative.length > 0 ? conservative : scorable;
  const totalExpectedSamples = Math.max(
    ...pool.map(
      (candidate) => Object.values(candidate.qa?.leads ?? {}).reduce(
        (total, lead) => total + (lead.expectedSamples ?? 0),
        0
      )
    ),
    1
  );
  const minimumMissing = Math.min(
    ...pool.map((candidate) => candidateMissingSamples(candidate))
  );
  const minimumErrors = Math.min(
    ...pool.map((candidate) => candidateErrorCount(candidate))
  );
  const conservativeCoverageFailed = minimumMissing > totalExpectedSamples * 0.05;
  const viablePool = conservativeCoverageFailed ? scorable : pool.filter(
    (candidate) => candidateErrorCount(candidate) <= minimumErrors + 1 && candidateMissingSamples(candidate) <= minimumMissing + Math.max(25, totalExpectedSamples * 0.01)
  );
  const annotationSafe = preprocessing.annotationMask.maskedPixels > 0 ? viablePool.filter(
    (candidate) => isAnnotationSafeInputVariant(
      candidate.parameters.inputVariant
    )
  ) : [];
  const finalPool = annotationSafe.length > 0 ? annotationSafe : viablePool.length > 0 ? viablePool : pool;
  return [...finalPool].sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  )[0];
}
function isAnnotationSafeInputVariant(inputVariant) {
  return inputVariant === "annotation-masked" || inputVariant === "preprocessed" || inputVariant === "geometry-corrected" || inputVariant === "artifact-preprocessed";
}
function nativeCandidateHasUnverifiedPanelTiming(candidate) {
  const layout = normalizeQaLayout(candidate.layout);
  return candidateCapabilities(candidate.parameters).nativeGrid && (layout === "standard_3x4" || layout === "standard_12x1") && candidate.sourceFidelity?.sourcePanelTimingDetected !== true && candidate.sourceFidelity?.rowLocalSourceTimingDetected !== true;
}
function candidateSelectionIneligibility(candidate) {
  const capabilities = candidateCapabilities(candidate.parameters);
  if (!capabilities.selectionEligible) return "capability-ineligible";
  if (nativeCandidateHasUnverifiedPanelTiming(candidate)) return "native-panel-timing-unverified";
  if (candidate.parameters.inputVariant === "preprocessed" && candidate.parameters.adaptivePreprocessingEligible !== true && candidate.parameters.geometryConfirmedLayout !== true) return "preprocessing-unconfirmed";
  if (candidate.parameters.inputVariant === "artifact-preprocessed" && candidate.parameters.artifactPreprocessingEligible !== true) return "artifact-preprocessing-unconfirmed";
  if (capabilities.nativeGrid && capabilities.preprocessed && candidate.sourceFidelity?.passed !== true) {
    return "preprocessed-native-fidelity-failed";
  }
  return void 0;
}
function candidateEligibleForSelection(candidate) {
  return candidateSelectionIneligibility(candidate) === void 0;
}
function hasLowResolutionNativeTraceCorroboration(candidate, completed, preprocessing) {
  const sourceMaxDimension = Math.max(
    preprocessing.source.width,
    preprocessing.source.height
  );
  const fidelity = candidate.sourceFidelity;
  const capabilities = candidateCapabilities(candidate.parameters);
  if (nativeCandidateHasUnverifiedPanelTiming(candidate) || sourceMaxDimension > LOW_RESOLUTION_NATIVE_CORROBORATION_MAX_DIMENSION || !capabilities.nativeGrid || !capabilities.preprocessed || candidate.parameters.inputVariant !== "preprocessed" || candidate.parameters.adaptivePreprocessingEligible !== true || candidate.parameters.vectorizer !== "native-grid-path" || fidelity?.passed !== false || !candidate.canonical || !normalizeSupportedEcgLayout(candidate.layout) || fidelity.layoutConfidence < MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE || fidelity.minimumCoverage < MIN_REVIEWABLE_LEAD_COVERAGE || (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) > (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) + LOW_RESOLUTION_NATIVE_CORROBORATION_JUMP_MARGIN || !ECG_LEADS.every((lead) => candidateHasReviewableLead(candidate, lead))) {
    return false;
  }
  const matchingPeers = completed.filter((peer) => {
    const peerFidelity = peer.sourceFidelity;
    if (peer.id === candidate.id || nativeCandidateHasUnverifiedPanelTiming(peer) || peer.parameters.vectorizer !== "native-grid-path" || !peer.canonical || normalizeQaLayout(peer.layout) !== normalizeQaLayout(candidate.layout) || candidateCropKey(peer) !== candidateCropKey(candidate) || !peerFidelity || peerFidelity.layoutConfidence < MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE || peerFidelity.minimumCoverage < MIN_REVIEWABLE_LEAD_COVERAGE || (peerFidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) > (peerFidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) || !ECG_LEADS.every((lead) => candidateHasReviewableLead(peer, lead))) {
      return false;
    }
    const leadRmse = ECG_LEADS.map(
      (lead) => candidateLeadAlignmentRmse(candidate, peer, lead)
    );
    if (!leadRmse.every(Number.isFinite)) return false;
    return Boolean(
      median3(leadRmse) <= LOW_RESOLUTION_NATIVE_CORROBORATION_MEDIAN_RMSE_UV && leadRmse.filter(
        (rmseUv) => rmseUv <= LOW_RESOLUTION_NATIVE_CORROBORATION_LEAD_RMSE_UV
      ).length >= LOW_RESOLUTION_NATIVE_CORROBORATION_MINIMUM_LEADS
    );
  });
  return matchingPeers.some(
    (peer) => peer.parameters.inputVariant !== "preprocessed"
  );
}
function selectAdaptivePreprocessedCandidate(completed) {
  return completed.filter(
    (candidate) => candidateKind(candidate.parameters) === "adaptive-preprocessed" && candidate.parameters.vectorizer === "dynamic-path" && candidate.parameters.adaptivePreprocessingEligible === true && candidate.qa?.passed === true && ECG_LEADS.every(
      (lead) => candidateHasStructurallyCompleteLead(candidate, lead)
    ) && candidateHasAllTrustedLeads(candidate, completed)
  ).sort(
    (a, b) => candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  )[0];
}
function selectReviewableConstrainedCandidate(completed) {
  const reviewable = completed.filter(
    (candidate) => Boolean(normalizeSupportedEcgLayout(candidate.layout)) && ECG_LEADS.every(
      (lead) => candidateHasMinimumCoverage(candidate, lead, MIN_REVIEWABLE_LEAD_COVERAGE) && candidateHasSemanticLeadIdentity(candidate, completed, lead)
    )
  );
  const corroborated = reviewable.filter(
    (candidate) => candidate.sourceFidelity?.passed || hasSupportedReviewLayoutConstraint(candidate) || hasNativeGridLayoutCorroboration(candidate, completed) || hasConservativeLayoutPeer(candidate, completed)
  );
  const conservative = corroborated.filter(isConservativeCandidate);
  if (conservative.length === 0) return void 0;
  const peerCorroborated = new Set(
    conservative.filter(
      (candidate) => hasCompleteConservativeLayoutPeer(candidate, completed)
    ).map((candidate) => candidate.id)
  );
  const columnSamplingRisk = new Set(
    conservative.filter(
      (candidate) => ECG_LEADS.some(
        (lead) => candidateHasNativeRasterColumnSamplingRisk(candidate, lead)
      )
    ).map((candidate) => candidate.id)
  );
  const strictSourceTiming = new Set(
    conservative.filter(
      (candidate) => candidate.parameters.vectorizer === "native-grid-path" && candidate.qa?.passed === true && candidate.sourceFidelity?.passed === true && candidate.sourceFidelity.sourcePanelTimingDetected === true && candidate.sourceFidelity.method === "rhythm-anchored-connected-multievidence-native-path-v6"
    ).map((candidate) => candidate.id)
  );
  return [...conservative].sort(
    (a, b) => candidateScorableLeadCount(b) - candidateScorableLeadCount(a) || Number(columnSamplingRisk.has(a.id)) - Number(columnSamplingRisk.has(b.id)) || candidateStructurallyCompleteLeadCount(b) - candidateStructurallyCompleteLeadCount(a) || Number(strictSourceTiming.has(b.id)) - Number(strictSourceTiming.has(a.id)) || Number(peerCorroborated.has(b.id)) - Number(peerCorroborated.has(a.id)) || candidatePublicationRank(a) - candidatePublicationRank(b) || a.id.localeCompare(b.id)
  )[0];
}
function selectPartialLeadCandidate(completed) {
  const reviewable = completed.filter((candidate) => {
    const expectedLeads = expectedLayoutLeads(candidate.layout);
    return isSupportedPartialLayout(candidate.layout) && expectedLeads.length >= 3 && expectedLeads.every(
      (lead) => candidateHasMinimumCoverage(
        candidate,
        lead,
        MIN_REVIEWABLE_LEAD_COVERAGE
      ) && candidateHasSemanticLeadIdentity(candidate, completed, lead)
    );
  });
  const corroborated = reviewable.filter(
    (candidate) => candidate.sourceFidelity?.passed || hasConservativeLayoutPeer(candidate, completed)
  );
  const conservative = corroborated.filter(isConservativeCandidate);
  if (conservative.length === 0) return void 0;
  const peerCorroborated = new Set(
    conservative.filter(
      (candidate) => hasCompleteConservativeLayoutPeer(candidate, completed)
    ).map((candidate) => candidate.id)
  );
  return [...conservative].sort(
    (a, b) => expectedLayoutLeads(b.layout).length - expectedLayoutLeads(a.layout).length || Number(peerCorroborated.has(b.id)) - Number(peerCorroborated.has(a.id)) || candidateExpectedLeadCoverage(b) - candidateExpectedLeadCoverage(a) || a.score - b.score || a.id.localeCompare(b.id)
  )[0];
}
function isConservativeCandidate(candidate) {
  return candidate.parameters.labelThresh === void 0 || candidate.parameters.labelThresh >= 0.1;
}
function hasConservativeLayoutPeer(candidate, completed) {
  if (!isConservativeCandidate(candidate) || !candidate.canonical) return false;
  const layout = normalizeQaLayout(candidate.layout);
  if (!layout || !LAYOUT_COLUMNS[layout]) return false;
  const expectedLeads = expectedLayoutLeads(candidate.layout);
  if (expectedLeads.length === 0) return false;
  return completed.some(
    (peer) => {
      if (peer.id === candidate.id || isDerivedCandidate(peer) || !isConservativeCandidate(peer) || !peer.canonical || candidateCropKey(peer) !== candidateCropKey(candidate) || normalizeQaLayout(peer.layout) !== layout || !expectedLeads.every(
        (lead) => candidateHasMinimumCoverage(
          peer,
          lead,
          MIN_REVIEWABLE_LEAD_COVERAGE
        )
      )) {
        return false;
      }
      return expectedLeads.every(
        (lead) => candidateLeadAlignmentRmse(candidate, peer, lead) <= DISAGREEMENT_THRESHOLD_UV
      );
    }
  );
}
function hasCompleteConservativeLayoutPeer(candidate, completed) {
  const expectedLeads = expectedLayoutLeads(candidate.layout);
  return expectedLeads.length > 0 && expectedLeads.every(
    (lead) => candidateHasStructurallyCompleteLead(candidate, lead)
  ) && hasConservativeLayoutPeer(candidate, completed);
}
function candidateCropKey(candidate) {
  const crop = candidate.parameters.cropBox;
  return crop ? `${crop.left}:${crop.top}:${crop.right}:${crop.bottom}` : "full-source";
}
function expectedLayoutLeads(layout) {
  const normalized = normalizeQaLayout(layout);
  if (!normalized) return [];
  if (PARTIAL_LAYOUT_LEADS[normalized]) {
    return [...PARTIAL_LAYOUT_LEADS[normalized]];
  }
  return normalizeSupportedEcgLayout(layout) ? [...ECG_LEADS] : [];
}
function isSupportedPartialLayout(layout) {
  const normalized = normalizeQaLayout(layout);
  return Boolean(normalized && PARTIAL_LAYOUT_LEADS[normalized]);
}
function candidateExpectedLeadCoverage(candidate) {
  const coverages = expectedLayoutLeads(candidate.layout).map((lead) => {
    const qa = candidate.qa?.leads[lead];
    return qa?.expectedSamples ? qa.finiteSamples / qa.expectedSamples : 0;
  });
  return coverages.length > 0 ? Math.min(...coverages) : 0;
}
function candidateHasMinimumCoverage(candidate, lead, fraction) {
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = leadQa?.expectedSamples ?? 0;
  return expectedSamples > 0 && (leadQa?.finiteSamples ?? 0) >= Math.ceil(expectedSamples * fraction);
}
function candidateStructurallyCompleteLeadCount(candidate) {
  return expectedLayoutLeads(candidate.layout).filter(
    (lead) => candidateHasStructurallyCompleteLead(candidate, lead)
  ).length;
}
function hasSupportedReviewLayoutConstraint(candidate) {
  const constraint = candidate.parameters.layoutConstraint;
  const layoutMatchesConstraint = (constraint === "standard_6x2" || constraint === "standard_6x2_with_r1_ignored" || constraint === "standard_3x4" || constraint === "standard_3x4_with_r1" || constraint === "standard_3x4_with_r2" || constraint === "standard_3x4_with_r3" || constraint === "cabrera_12x1" || constraint === "standard_12x1") && candidate.layout === constraint;
  if (!layoutMatchesConstraint) return false;
  const fidelity = candidate.sourceFidelity;
  if (candidate.parameters.vectorizer === "native-grid-path" && fidelity && !fidelity.passed) {
    if ((fidelity.method === "row-local-sequential-label-validated-v2" || fidelity.method === "row-local-sequential-label-validated-v3") && fidelity.leadLabelValidation?.passed === true && fidelity.leadLabelValidation.order === "standard" && fidelity.leadOrderValidation?.passed === true && fidelity.leadOrderValidation.selectedOrder === "standard") {
      const leadMetrics = Object.values(fidelity.leadMetrics);
      const weakLeads = leadMetrics.filter(
        (lead) => lead.evidenceMedian < 0.5
      );
      const strongLeads = leadMetrics.filter(
        (lead) => lead.evidenceMedian >= 0.5
      );
      return fidelity.layoutConfidence >= 0.8 && fidelity.evidenceMedian >= 0.9 && fidelity.minimumCoverage >= 0.85 && (fidelity.minimumHomeRowFraction ?? 0) >= 0.75 && (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <= (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) && weakLeads.length === 1 && weakLeads[0].evidenceMedian >= 0.1 && (weakLeads[0].homeRowFraction ?? 0) >= 0.9 && weakLeads[0].p95NativeJumpPixels <= 10 && (weakLeads[0].unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <= 1 && strongLeads.length === ECG_LEADS.length - 1 && strongLeads.every(
        (lead) => lead.evidenceMedian >= 0.9 && lead.evidenceP10 >= 0.6 && (lead.homeRowFraction ?? 1) >= 0.8
      );
    }
    if (candidate.layout === "standard_3x4_with_r1" && fidelity.method.startsWith("rhythm-anchored-connected-") && candidate.qa?.passed === true && fidelity.layoutConfidence >= 0.9 && fidelity.evidenceMedian >= 0.95 && fidelity.minimumCoverage >= 0.9 && (fidelity.minimumHomeRowFraction ?? 0) >= 0.95 && (fidelity.rhythmAnchorCount ?? 0) >= 6 && fidelity.rhythmTracePassed === true && (fidelity.unsafeExcursionCount ?? 0) === 0 && (fidelity.unsupportedLargeJumpCount ?? Number.POSITIVE_INFINITY) <= (fidelity.maximumUnsupportedLargeJumps ?? Number.NEGATIVE_INFINITY) && Object.values(fidelity.leadMetrics).every(
      (lead) => lead.evidenceMedian >= 0.95 && (lead.homeRowFraction ?? 0) >= 0.95 && (lead.unsafeExcursionCount ?? 0) === 0
    )) {
      return true;
    }
    return fidelity.layoutConfidence >= MIN_NATIVE_REVIEW_LAYOUT_CONFIDENCE && fidelity.evidenceMedian >= MIN_NATIVE_REVIEW_EVIDENCE_MEDIAN && fidelity.evidenceP10 >= MIN_NATIVE_REVIEW_EVIDENCE_P10 && fidelity.minimumCoverage >= MIN_REVIEWABLE_LEAD_COVERAGE && (fidelity.minimumHomeRowFraction ?? 1) >= 0.55;
  }
  return true;
}
function hasNativeGridLayoutCorroboration(candidate, completed) {
  if (!candidate.layout || !normalizeSupportedEcgLayout(candidate.layout)) {
    return false;
  }
  const minimumReviewableLeads = Math.ceil(
    ECG_LEADS.length * MIN_REVIEW_LAYOUT_LEAD_FRACTION
  );
  return completed.some((peer) => {
    const sourceFidelity = peer.sourceFidelity;
    return peer.id !== candidate.id && peer.parameters.vectorizer === "native-grid-path" && peer.parameters.layoutConstraint === peer.layout && peer.layout === candidate.layout && Boolean(sourceFidelity) && (sourceFidelity?.layoutConfidence ?? 0) >= MIN_REVIEW_LAYOUT_CONFIDENCE && ECG_LEADS.filter((lead) => candidateHasReviewableLead(peer, lead)).length >= minimumReviewableLeads;
  });
}
function candidateHasReviewableLead(candidate, lead) {
  const leadQa = candidate.qa?.leads[lead];
  const expectedSamples = leadQa?.expectedSamples ?? 0;
  return expectedSamples > 0 && (leadQa?.finiteSamples ?? 0) >= Math.ceil(expectedSamples * MIN_REVIEWABLE_LEAD_COVERAGE) && (leadQa?.outsideSegmentSamples ?? 0) === 0;
}
function candidateHasAllScorableLeads(candidate) {
  return ECG_LEADS.every((lead) => candidateHasScorableLead(candidate, lead));
}
function minimumScorableLeadSamples(expectedSamples) {
  return Math.min(
    expectedSamples,
    Math.max(
      MIN_SCORABLE_LEAD_SAMPLES,
      Math.ceil(expectedSamples * MIN_SCORABLE_LEAD_COVERAGE)
    )
  );
}
function candidateMissingSamples(candidate) {
  return Object.values(candidate.qa?.leads ?? {}).reduce(
    (total, lead) => total + lead.missingSamples,
    0
  );
}
function candidateErrorCount(candidate) {
  return candidate.qa?.warnings.filter((warning2) => warning2.severity === "error").length ?? Number.POSITIVE_INFINITY;
}
function estimateEffectiveSampleRateHz(preprocessing, resampleSize) {
  const { width, height } = preprocessing.source;
  const landscapeWidth = Math.min(Math.max(width, height), resampleSize);
  return Math.min(
    SAMPLE_RATE_HZ,
    landscapeWidth / PAGE_DURATION_SECONDS
  );
}
function contiguousGaps(values) {
  const gaps = [];
  let start = null;
  values.forEach((finite3, index) => {
    if (!finite3 && start === null) {
      start = index;
    }
    if ((finite3 || index === values.length - 1) && start !== null) {
      const end = finite3 ? index : index + 1;
      gaps.push({ start, end, length: end - start });
      start = null;
    }
  });
  return gaps;
}
async function readCanonicalCsv(filePath) {
  const text = await import_node_fs9.promises.readFile(filePath, "utf8");
  const lines = text.trim().split(/\r?\n/);
  const leads = lines[0]?.split(",") ?? [];
  if (leads.length === 0) {
    throw new Error("Canonical CSV has no header.");
  }
  const rows = lines.slice(1).map(
    (line) => line.split(",").map((cell) => {
      return parseCanonicalCell(cell);
    })
  );
  return { leads, rows };
}
function parseCanonicalCell(cell) {
  if (cell.trim() === "") return Number.NaN;
  const value = Number(cell);
  return Number.isFinite(value) ? value : Number.NaN;
}
async function writeCanonicalCsv(canonical2, outputPath) {
  const lines = [canonical2.leads.join(",")];
  for (const row of canonical2.rows) {
    lines.push(
      row.map((value) => Number.isFinite(value) ? String(value) : "").join(",")
    );
  }
  await import_node_fs9.promises.writeFile(outputPath, `${lines.join("\n")}
`, "utf8");
}
async function readDigitizerMetadata(filePath) {
  const text = await import_node_fs9.promises.readFile(filePath, "utf8");
  const [headerLine, dataLine] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",");
  const data = dataLine.split(",");
  const record2 = Object.fromEntries(headers.map((header, index) => [header, data[index]]));
  const layoutCost = Number(record2.matching_cost);
  return {
    layout: record2.lead_layout || void 0,
    layoutCost: Number.isFinite(layoutCost) ? layoutCost : void 0
  };
}
async function writePublishedDigitizerMetadata(selected2, outputPath) {
  if (!selected2.metadataPath) {
    throw new Error("The selected candidate is missing digitizer metadata.");
  }
  if (!selected2.parameters.geometryConfirmedLayout || !selected2.layout) {
    await import_node_fs9.promises.copyFile(selected2.metadataPath, outputPath);
    return;
  }
  const text = await import_node_fs9.promises.readFile(selected2.metadataPath, "utf8");
  const [headerLine, dataLine] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",");
  const data = dataLine.split(",");
  const layoutIndex = headers.indexOf("lead_layout");
  const costIndex = headers.indexOf("matching_cost");
  if (layoutIndex === -1 || costIndex === -1) {
    throw new Error("Digitizer metadata is missing layout fields.");
  }
  data[layoutIndex] = selected2.layout;
  data[costIndex] = String(selected2.layoutCost ?? 1);
  await import_node_fs9.promises.writeFile(
    outputPath,
    `${headers.join(",")}
${data.join(",")}
`,
    "utf8"
  );
}
async function writeCompactSegmentsCsv(canonicalPath, outputPath, layout) {
  const canonical2 = await readCanonicalCsv(canonicalPath);
  const compactColumns = ECG_LEADS.map((lead) => {
    if (lead === "II" && layout?.toLowerCase().includes("with_r1")) {
      const leadIndex = canonical2.leads.indexOf(lead);
      if (leadIndex !== -1) {
        const fullWidth = canonical2.rows.map((row) => row[leadIndex]);
        const normalizedLayout = normalizeQaLayout(layout);
        const layoutColumns = normalizedLayout ? LAYOUT_COLUMNS[normalizedLayout] : void 0;
        const columnCount = layoutColumns ? Math.max(...Object.values(layoutColumns)) + 1 : 1;
        const segmentSamples = Math.floor(
          canonical2.rows.length / columnCount
        );
        if (fullWidth.slice(segmentSamples).some((value) => Number.isFinite(value))) {
          return fullWidth;
        }
      }
    }
    const segment = canonicalLeadSegment(canonical2, layout, lead);
    if (segment) return segment.values;
    const index = canonical2.leads.indexOf(lead);
    if (index === -1) return [];
    return canonical2.rows.map((row) => row[index]);
  });
  const maxRows = compactColumns.reduce(
    (max, column) => Math.max(max, column.length),
    0
  );
  const rows = [`sample,t_s_at_500hz,${ECG_LEADS.join(",")}`];
  for (let sample = 0; sample < maxRows; sample += 1) {
    const values = compactColumns.map(
      (column) => Number.isFinite(column[sample]) ? String(column[sample]) : ""
    );
    rows.push(`${sample},${sample / SAMPLE_RATE_HZ},${values.join(",")}`);
  }
  await import_node_fs9.promises.writeFile(outputPath, `${rows.join("\n")}
`, "utf8");
}
function assertProvisionalLayoutHint(candidate, provisionalOperation) {
  if (candidate.provisionalSourceInk && (!candidate.provisionalLayoutHint || candidate.darkInkEnhancement)) {
    throw new EvidenceContractError("invalid_provisional_source_ink", "Source contrast tracing requires the explicit provisional layout fallback.");
  }
  if (!candidate.provisionalLayoutHint) return;
  if (!provisionalOperation || candidate.layoutConstraint !== "standard_3x4_with_r1" || candidate.selectionEligible !== false || candidate.rotateOnResample !== false || candidate.vectorizer !== "probability-centroid" || candidate.resampleSize !== 1500 || candidate.cropBox || candidate.geometryConfirmedLayout || candidate.semanticLeadIdentityConfirmed) {
    throw new EvidenceContractError("invalid_provisional_layout_hint", "An unverified layout hypothesis requires an explicit provisional trace operation.");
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
  sourceRhythmContextPath
}) {
  if (gainMmPerMv !== void 0 && ![5, 10, 20].includes(gainMmPerMv)) {
    throw new EvidenceContractError("unsupported_neural_gain", "Neural extraction requires a supported physical gain.");
  }
  if (provisionalSourceInk && (!provisionalLayoutHint || layoutConstraint !== "standard_3x4_with_r1" || vectorizer !== "probability-centroid" || resampleSize !== 1500 || rotateOnResample !== false || darkInkEnhancement)) {
    throw new EvidenceContractError("invalid_provisional_source_ink", "Source contrast tracing requires the explicit provisional r1 fallback.");
  }
  const signalExtractorKwargs = provisionalSourceInk ? `
          label_thresh: ${labelThresh ?? 0.1}
          threshold_line_in_mask: 0.95` : typeof labelThresh === "number" ? `
          label_thresh: ${labelThresh}` : " {}";
  const isConstrainedSixRowPanel = layoutConstraint?.includes("_6x1_") ?? false;
  const signalExtractorClass = isConstrainedSixRowPanel ? vectorizer === "dynamic-path" ? "ecg_pipeline.fixed_row_signal_extractor.FixedRowPathSignalExtractor" : "ecg_pipeline.fixed_row_signal_extractor.FixedRowCentroidSignalExtractor" : vectorizer === "dynamic-path" ? "ecg_pipeline.reliable_signal_extractor.ReliableSignalExtractor" : "src.model.signal_extractor.SignalExtractor";
  const inferenceWrapperClass = "ecg_pipeline.fidelity_inference_wrapper.FidelityInferenceWrapper";
  const fidelityKwargs = darkInkEnhancement ? isConstrainedSixRowPanel ? `
    dark_ink_threshold: 0.35
    dark_ink_strength: 0.75
    dark_ink_support_radius: ${darkInkSupportRadius ?? 128}` : `
    dark_ink_strength: 0.5
    dark_ink_support_radius: ${darkInkSupportRadius ?? 48}` : `
    dark_ink_strength: 0.0`;
  const forcedLayoutKwarg = (darkInkEnhancement || provisionalLayoutHint) && layoutConstraint ? `
    forced_layout_substring: ${JSON.stringify(layoutConstraint)}` : "";
  const provisionalSourceInkKwarg = provisionalSourceInk ? "\n    provisional_source_ink: true" : "";
  const leadLabelThresholdKwarg = darkInkEnhancement && isConstrainedSixRowPanel ? "\n    lead_label_threshold: 0.5" : "";
  const featureCacheKwarg = featureCachePath ? `
    feature_cache_path: ${JSON.stringify(featureCachePath)}` : "";
  if (decoderCoordinatePath && !canCaptureDecoderCoordinates({ vectorizer, layoutConstraint })) {
    throw new EvidenceContractError("unsupported_decoder_capture", "Coordinate capture requires a supported full-page dynamic-path layout.");
  }
  const coordinateKwarg = decoderCoordinatePath ? `
    decoder_coordinate_path: ${JSON.stringify(decoderCoordinatePath)}` : "";
  if (panelObservationPath && (vectorizer !== "probability-centroid" || decoderCoordinatePath)) {
    throw new EvidenceContractError("unsupported_numeric_panel_observation", "Numeric panel observation is separate from coordinate capture.");
  }
  const panelObservationKwarg = panelObservationPath ? `
    decoder_panel_observation_path: ${JSON.stringify(panelObservationPath)}` : "";
  if (sourceRhythmContextPath && !decoderCoordinatePath) {
    throw new EvidenceContractError("missing_rhythm_coordinate_capture", "Source rhythm assignment requires coordinate capture.");
  }
  const rhythmKwarg = sourceRhythmContextPath ? `
    source_rhythm_context_path: ${JSON.stringify(sourceRhythmContextPath)}` : "";
  const gainKwarg = gainMmPerMv !== void 0 && gainMmPerMv !== 10 ? `
    gain_mm_per_mv: ${gainMmPerMv}` : "";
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
  layout_should_include_substring: ${layoutConstraint ? JSON.stringify(layoutConstraint) : "null"}
  clear_output_dir_if_exists: true
`;
}
function layoutConfigPathForConstraint(layoutConstraint) {
  if (!layoutConstraint) return "src/config/lead_layouts_all.yml";
  if (layoutConstraint === "standard_3x4") {
    return STANDARD_3X4_LAYOUT_CONFIG_PATH;
  }
  if (layoutConstraint === "standard_3x4_with_r1") {
    return STANDARD_3X4_WITH_R1_LAYOUT_CONFIG_PATH;
  }
  if (layoutConstraint === "standard_6x2") {
    return STANDARD_6X2_LAYOUT_CONFIG_PATH;
  }
  if (layoutConstraint === "standard_6x2_with_r1_ignored") {
    return STANDARD_6X2_WITH_R1_IGNORED_LAYOUT_CONFIG_PATH;
  }
  if (layoutConstraint === "standard_12x1") {
    return STANDARD_12X1_LAYOUT_CONFIG_PATH;
  }
  return RELIABLE_LAYOUT_CONFIG_PATH;
}
function parametersForCandidate(candidate) {
  return {
    kind: candidateKind(candidate),
    capabilities: candidateCapabilities(candidate),
    resampleSize: candidate.resampleSize,
    ...candidate.rotateOnResample !== void 0 ? { rotateOnResample: candidate.rotateOnResample } : {},
    ...candidate.provisionalLayoutHint ? { provisionalLayoutHint: true } : {},
    ...candidate.provisionalSourceInk ? { provisionalSourceInk: true } : {},
    ...candidate.gainMmPerMv !== void 0 ? { gainMmPerMv: candidate.gainMmPerMv } : {},
    ...candidate.upscaleToMaxDimension ? { upscaleToMaxDimension: candidate.upscaleToMaxDimension } : {},
    ...candidate.darkInkEnhancement ? { darkInkEnhancement: true } : {},
    ...candidate.darkInkSupportRadius ? { darkInkSupportRadius: candidate.darkInkSupportRadius } : {},
    ...typeof candidate.labelThresh === "number" ? { labelThresh: candidate.labelThresh } : {},
    ...candidate.layoutConstraint ? { layoutConstraint: candidate.layoutConstraint } : {},
    ...candidate.geometryConfirmedLayout ? { geometryConfirmedLayout: true } : {},
    ...typeof candidate.geometryLayoutConfidence === "number" ? { geometryLayoutConfidence: candidate.geometryLayoutConfidence } : {},
    ...candidate.semanticLeadIdentityConfirmed ? { semanticLeadIdentityConfirmed: true } : {},
    ...candidate.semanticLeadIdentityMethod ? { semanticLeadIdentityMethod: candidate.semanticLeadIdentityMethod } : {},
    ...candidate.semanticLeadIdentityOrder ? { semanticLeadIdentityOrder: candidate.semanticLeadIdentityOrder } : {},
    ...candidate.semanticLeadIdentityLayout ? { semanticLeadIdentityLayout: candidate.semanticLeadIdentityLayout } : {},
    ...typeof candidate.adaptivePreprocessingEligible === "boolean" ? {
      adaptivePreprocessingEligible: candidate.adaptivePreprocessingEligible
    } : {},
    ...typeof candidate.artifactPreprocessingEligible === "boolean" ? {
      artifactPreprocessingEligible: candidate.artifactPreprocessingEligible
    } : {},
    ...typeof candidate.maximumLayoutCost === "number" ? { maximumLayoutCost: candidate.maximumLayoutCost } : {},
    ...candidate.cropBox ? { cropBox: candidate.cropBox } : {},
    ...typeof candidate.selectionEligible === "boolean" ? { selectionEligible: candidate.selectionEligible } : {},
    inputVariant: candidate.inputVariant,
    vectorizer: candidate.vectorizer,
    device: candidate.device,
    ...candidate.planningPhase ? { planningPhase: candidate.planningPhase } : {},
    ...candidate.scheduleReason ? { scheduleReason: candidate.scheduleReason } : {}
  };
}
function selectDigitizerDevice(configuredValue, mpsAvailable) {
  const preference = configuredValue?.trim().toLowerCase() || "auto";
  if (!["auto", "cpu", "mps"].includes(preference)) {
    throw new Error(
      "ECG_DIGITIZER_DEVICE must be one of auto, cpu, or mps."
    );
  }
  if (preference === "cpu") return "cpu";
  if (preference === "mps" && !mpsAvailable) {
    throw new Error(
      "ECG_DIGITIZER_DEVICE=mps was requested, but this PyTorch runtime does not expose an available MPS backend."
    );
  }
  return mpsAvailable ? "mps" : "cpu";
}
async function resolveDigitizerDevice() {
  const configuredValue = process.env.ECG_DIGITIZER_DEVICE;
  const preference = configuredValue?.trim().toLowerCase() || "auto";
  if (preference === "cpu") return "cpu";
  if (!["auto", "mps"].includes(preference)) {
    return selectDigitizerDevice(configuredValue, false);
  }
  try {
    const { stdout } = await execFileAsync2(
      openEcgPythonPath(),
      [
        "-c",
        "import torch; print('1' if torch.backends.mps.is_available() else '0')"
      ],
      {
        cwd: openEcgDirPath(),
        env: subprocessEnvironment(),
        maxBuffer: 1024 * 1024,
        timeout: 15e3
      }
    );
    return selectDigitizerDevice(configuredValue, stdout.trim() === "1");
  } catch (error) {
    if (preference === "mps") {
      throw new Error(
        `MPS availability probe failed: ${error instanceof Error ? error.message : "unknown error"}`
      );
    }
    return "cpu";
  }
}
function safeOutputStem(stem) {
  return stem.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "ecg-upload";
}
function openEcgDirPath() {
  return import_node_path8.default.resolve(
    /* turbopackIgnore: true */
    RESOURCE_ROOT,
    process.env.OPEN_ECG_DIGITIZER_DIR ?? [".external", "open-ecg-digitizer"].join(import_node_path8.default.sep)
  );
}
function openEcgPythonPath() {
  return import_node_path8.default.join(openEcgDirPath(), ".venv", "bin", "python");
}
function publicCandidate(candidate) {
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
    message: candidate.message
  };
}
async function assetFromAbsolutePath(label, absolutePath, sourceSha256) {
  const bytes = await import_node_fs9.promises.readFile(absolutePath);
  return {
    label,
    path: relativePath2(absolutePath),
    mimeType: contentTypeForPath2(absolutePath),
    sizeBytes: bytes.byteLength,
    identity: {
      version: 1,
      algorithm: "sha256",
      sha256: (0, import_node_crypto10.createHash)("sha256").update(bytes).digest("hex"),
      sizeBytes: bytes.byteLength,
      sourceSha256,
      recordedAt: (/* @__PURE__ */ new Date()).toISOString()
    }
  };
}
function contentTypeForPath2(filePath) {
  const ext = import_node_path8.default.extname(filePath).toLowerCase();
  if (ext === ".png") return "image/png";
  if (ext === ".jpg" || ext === ".jpeg") return "image/jpeg";
  if (ext === ".webp") return "image/webp";
  if (ext === ".tif" || ext === ".tiff") return "image/tiff";
  if (ext === ".csv") return "text/csv; charset=utf-8";
  if (ext === ".zip") return "application/zip";
  if (ext === ".json") return "application/json; charset=utf-8";
  return "application/octet-stream";
}
function runDirectory2(id) {
  if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
    throw new Error("Invalid run id");
  }
  return import_node_path8.default.join(
    /* turbopackIgnore: true */
    WORKSPACE_ROOT,
    "storage",
    "runs",
    id
  );
}
function resolveWorkspacePath2(relativeFilePath) {
  const absolutePath = import_node_path8.default.resolve(
    /* turbopackIgnore: true */
    WORKSPACE_ROOT,
    relativeFilePath
  );
  if (absolutePath !== WORKSPACE_ROOT && !absolutePath.startsWith(`${WORKSPACE_ROOT}${import_node_path8.default.sep}`)) {
    throw new Error("Path escapes workspace");
  }
  return absolutePath;
}
function relativePath2(absolutePath) {
  return import_node_path8.default.relative(WORKSPACE_ROOT, absolutePath).split(import_node_path8.default.sep).join("/");
}

// src/lib/digitizer/capture-preflight.ts
var import_node_child_process7 = require("node:child_process");
var import_node_crypto11 = require("node:crypto");
var import_node_fs10 = require("node:fs");
var import_node_os2 = __toESM(require("node:os"));
var import_node_path9 = __toESM(require("node:path"));
var import_node_util9 = require("node:util");
var execFileAsync3 = (0, import_node_util9.promisify)(import_node_child_process7.execFile);
var INPUT_PREPARER_PATH2 = import_node_path9.default.join(
  RESOURCE_ROOT,
  "scripts",
  "prepare_ecg_input.py"
);
var PREFLIGHT_TIMEOUT_MS = 9e4;
var CaptureInputInvalidError = class extends Error {
  constructor(issue) {
    super(`The source image cannot be admitted: ${issue}.`);
    this.issue = issue;
    this.code = "invalid_input";
    this.name = "CaptureInputInvalidError";
  }
};
function sourceInputFailure(error) {
  const stderr = typeof error?.stderr === "string" ? error.stderr : "";
  const match = stderr.match(/invalid_input: (unsupported_raster_format|source_dimensions_exceed_budget|multiple_frames_require_explicit_selection)/);
  if (match) return new CaptureInputInvalidError(match[1]);
  if (/PIL\.(?:UnidentifiedImageError|Image\.DecompressionBombError)/.test(stderr)) return new CaptureInputInvalidError("malformed_or_oversized_raster");
  return void 0;
}
var CapturePreflightUnavailableError = class extends Error {
  constructor(message) {
    super(message);
    this.code = "capture_preflight_unavailable";
    this.name = "CapturePreflightUnavailableError";
  }
};
async function preflightCaptureBytes({
  fileName,
  bytes,
  captureMethod
}) {
  if (import_node_path9.default.extname(fileName).toLowerCase() === ".pdf") {
    const header = bytes.subarray(0, 8).toString("ascii");
    if (!header.startsWith("%PDF-")) {
      throw new CaptureInputInvalidError("malformed_pdf");
    }
    return {
      version: 1,
      policyId: CAPTURE_QUALITY_POLICY_ID,
      checkedAt: (/* @__PURE__ */ new Date()).toISOString(),
      captureMethod,
      outcome: "ready",
      sourceSha256: (0, import_node_crypto11.createHash)("sha256").update(bytes).digest("hex"),
      source: {
        width: 3300,
        height: 2550,
        format: "PDF"
      },
      metrics: {},
      checks: [
        {
          id: "source",
          label: "PDF ECG document",
          status: "pass",
          detail: "PDF verified. WaveParse uses lossless vector extraction when available or 300-DPI raster digitization."
        }
      ]
    };
  }
  const temporaryDirectory = await import_node_fs10.promises.mkdtemp(
    import_node_path9.default.join(import_node_os2.default.tmpdir(), "ecg-capture-preflight-")
  );
  const extension = safeImageExtension(fileName);
  const inputPath = import_node_path9.default.join(
    /* turbopackIgnore: true */
    temporaryDirectory,
    `source${extension}`
  );
  const reportPath = import_node_path9.default.join(
    /* turbopackIgnore: true */
    temporaryDirectory,
    "capture-quality.json"
  );
  try {
    await import_node_fs10.promises.writeFile(inputPath, bytes, { mode: 384 });
    try {
      await execFileAsync3(
        openEcgPythonPath2(),
        [
          INPUT_PREPARER_PATH2,
          "--input",
          inputPath,
          "--report-only",
          "--report",
          reportPath
        ],
        {
          cwd: RESOURCE_ROOT,
          env: {
            ...process.env,
            PYTHONUNBUFFERED: "1"
          },
          maxBuffer: 4 * 1024 * 1024,
          timeout: PREFLIGHT_TIMEOUT_MS
        }
      );
    } catch (error) {
      const invalid = sourceInputFailure(error);
      if (invalid) throw invalid;
      throw new CapturePreflightUnavailableError(
        `Capture quality verification could not run: ${failureMessage(error)}`
      );
    }
    const report = parsePreprocessingReport(
      await import_node_fs10.promises.readFile(reportPath, "utf8")
    );
    return evaluatePreprocessingCaptureQuality(report, captureMethod);
  } finally {
    await import_node_fs10.promises.rm(temporaryDirectory, { recursive: true, force: true });
  }
}
function openEcgPythonPath2() {
  const openEcgDirectory = import_node_path9.default.resolve(
    /* turbopackIgnore: true */
    RESOURCE_ROOT,
    process.env.OPEN_ECG_DIGITIZER_DIR ?? [".external", "open-ecg-digitizer"].join(import_node_path9.default.sep)
  );
  return import_node_path9.default.join(openEcgDirectory, ".venv", "bin", "python");
}
function safeImageExtension(fileName) {
  const extension = import_node_path9.default.extname(fileName).toLowerCase();
  return [".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"].includes(
    extension
  ) ? extension : ".png";
}
function failureMessage(error) {
  if (error instanceof Error) return error.message;
  return "the deterministic image analyser was unavailable";
}

// config/waveparse-release.json
var waveparse_release_default = {
  name: "ecg-waveparse",
  version: "0.7.0",
  schemaVersion: 1,
  protocolVersion: 1,
  node: "22.22.2",
  python: "3.12.9",
  platforms: ["darwin-arm64", "linux-x64"]
};

// packages/runtime/runtime-location.ts
var import_node_fs11 = require("node:fs");
var import_node_os3 = __toESM(require("node:os"));
var import_node_path10 = __toESM(require("node:path"));
function runtimeDirectory(resourceRoot) {
  const manifest = JSON.parse((0, import_node_fs11.readFileSync)(import_node_path10.default.join(resourceRoot, "config/waveparse-runtime.json"), "utf8"));
  const base = process.platform === "darwin" ? import_node_path10.default.join(import_node_os3.default.homedir(), "Library/Caches") : process.env.XDG_CACHE_HOME || import_node_path10.default.join(import_node_os3.default.homedir(), ".cache");
  return import_node_path10.default.join(base, "ecg-waveparse", manifest.runtimeId, `${process.platform}-${process.arch}`);
}

// src/lib/digitizer/interpreter-evidence.ts
function interpreterEvidence(run, assets, segmentMap) {
  const original = assets.input;
  if (!original || !run.sourceIdentity || original.identity && original.identity.sha256 !== run.sourceIdentity.sha256) {
    throw new EvidenceContractError("missing_original_identity", "Interpreter evidence requires the verified original source.");
  }
  const canonicalSha256 = assets.canonicalCsv?.identity?.sha256 ?? null;
  const map = segmentMap === void 0 ? void 0 : validateSegmentEvidence(segmentMap, { sourceSha256: run.sourceIdentity.sha256, canonicalSha256: canonicalSha256 ?? "" });
  const complete = Boolean(canonicalSha256 && map && assets.segmentsCsv && assets.uncertaintyCsv && assets.provenanceJson);
  const limitations = [
    "Human source review is required for any research measurement.",
    "Panel position does not establish acquisition simultaneity; export sampling does not establish acquisition sampling.",
    "Source-region bands are inferred navigation aids; calibrated trace support must be checked against the original.",
    "Missing or ambiguous intervals remain unavailable; a downstream model cannot supply observed samples."
  ];
  if (!complete) limitations.push("The complete quantitative evidence bundle is unavailable; inspect the original image directly.");
  const keys = ["canonicalCsv", "segmentsCsv", "uncertaintyCsv", "segmentMapJson", "provenanceJson", "diagnostic", "paperRender", "reviewJson"];
  const boundOriginal = { ...original, identity: original.identity ?? {
    version: 1,
    algorithm: "sha256",
    sha256: run.sourceIdentity.sha256,
    sizeBytes: run.sourceIdentity.sizeBytes,
    sourceSha256: run.sourceIdentity.sha256,
    recordedAt: run.sourceIdentity.recordedAt
  } };
  return {
    version: 1,
    runId: run.id,
    sourceSha256: run.sourceIdentity.sha256,
    original: boundOriginal,
    reconstruction: {
      state: complete ? "available_for_source_review" : "unavailable",
      canonicalSha256,
      assets: Object.fromEntries(keys.flatMap((key) => assets[key] ? [[key, assets[key]]] : []))
    },
    segments: map?.segments ?? [],
    omittedSourceSegments: map?.omittedSourceSegments ?? [],
    review: run.review ?? null,
    limitations,
    sourceInspectionAvailable: true,
    generatedSamplesPermitted: false,
    networkTransmission: "not_performed",
    clinicalValidationUse: false
  };
}

// packages/runtime/runner.ts
var MINIMUM_FREE_BYTES = 2e10;
var sessionMode = process.argv.includes("--session");
var shutdownController = new AbortController();
var activeRequestController = null;
var activeId;
var payloadVerified = false;
var cachedRuntimeHash = "";
var cachedManifest = null;
var output = (value) => process.stdout.write(JSON.stringify(value) + "\n");
console.log = (...args) => console.error(...args);
var abortAll = () => {
  shutdownController.abort(new Error("cancelled"));
  activeRequestController?.abort(new Error("cancelled"));
};
process.on("SIGTERM", abortAll);
process.on("SIGINT", abortAll);
var RequestError = class extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
};
function textField(request, key) {
  const value = request[key];
  if (typeof value !== "string" || !value.trim()) throw new RequestError("invalid_request", `${key} must be a non-empty string.`);
  return value;
}
function hostTarget() {
  const sys = process.platform === "darwin" ? "darwin" : process.platform === "linux" ? "linux" : "unsupported";
  const arch = process.arch === "arm64" ? "arm64" : process.arch === "x64" ? "x64" : process.arch;
  return `${sys}-${arch}`;
}
async function assertFreeDiskSpace(directory) {
  let probe = directory;
  while (true) {
    try {
      const stat = await import_node_fs12.promises.statfs(probe);
      const freeBytes = Number(stat.bavail) * Number(stat.bsize);
      if (Number.isFinite(freeBytes) && freeBytes < MINIMUM_FREE_BYTES) {
        throw new RequestError(
          "runtime_unavailable",
          `Storage write paused: ${freeBytes} bytes available; preserve at least ${MINIMUM_FREE_BYTES} free bytes.`
        );
      }
      return;
    } catch (error) {
      if (error instanceof RequestError) throw error;
      const parent = import_node_path11.default.dirname(probe);
      if (parent === probe) return;
      probe = parent;
    }
  }
}
async function verifiedResult(run, fallbackMeta) {
  if (!run) return null;
  await readVerifiedRunSource(run);
  const assets = {};
  for (const [key, asset] of Object.entries(run.assets)) {
    if (!asset) continue;
    if (key !== "input") await readVerifiedRunAsset(run, key);
    assets[key] = { ...asset, absolutePath: import_node_path11.default.resolve(WORKSPACE_ROOT, asset.path) };
  }
  if (run.assets.segmentMapJson) {
    const verified = await readVerifiedRunAsset(run, "segmentMapJson");
    if (!run.sourceIdentity || !run.assets.canonicalCsv?.identity || !verified) throw new RequestError("invalid_evidence_contract", "Segment map lacks its source or signal identity.");
    validateSegmentEvidence(JSON.parse(verified.bytes.toString("utf8")), { sourceSha256: run.sourceIdentity.sha256, canonicalSha256: run.assets.canonicalCsv.identity.sha256 });
  }
  let waveparse = { version: waveparse_release_default.version, ...fallbackMeta };
  try {
    waveparse = JSON.parse(await import_node_fs12.promises.readFile(import_node_path11.default.join(WORKSPACE_ROOT, run.localPath, "waveparse.json"), "utf8"));
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  return { schemaVersion: waveparse_release_default.schemaVersion, ...run, waveparse, assets };
}
function modelsForQuality(manifest, quality) {
  const cleanroomModels = manifest.cleanroomModels ?? [];
  if (cleanroomModels.length === 0) {
    throw new RequestError("runtime_unavailable", "Runtime manifest contains no clean-room MIT models.");
  }
  if (quality === "fast") return cleanroomModels;
  const optionalModels = (manifest.optionalModels ?? []).filter(
    (m) => m.quality === "flagship" || (m.qualities ?? []).includes("flagship")
  );
  if (optionalModels.length === 0) {
    throw new RequestError("runtime_unavailable", "Runtime manifest contains no optional flagship MIT models.");
  }
  return [...cleanroomModels, ...optionalModels];
}
async function checkRuntimeFast(runtimeDir, requestedDevice, requestedQuality) {
  await assertFreeDiskSpace(runtimeDir);
  if (!payloadVerified) {
    const payload = JSON.parse(await import_node_fs12.promises.readFile(import_node_path11.default.join(RESOURCE_ROOT, "payload-manifest.json"), "utf8"));
    for (const [relative, expected] of Object.entries(payload.files)) {
      const file = import_node_path11.default.resolve(RESOURCE_ROOT, relative);
      if (!file.startsWith(RESOURCE_ROOT + import_node_path11.default.sep) || (0, import_node_crypto12.createHash)("sha256").update(await import_node_fs12.promises.readFile(file)).digest("hex") !== expected) {
        throw new RequestError("runtime_unavailable", `Packaged resource integrity mismatch: ${relative}`);
      }
    }
    const manifestBytes = await import_node_fs12.promises.readFile(import_node_path11.default.join(RESOURCE_ROOT, "config", "waveparse-runtime.json"));
    cachedRuntimeHash = (0, import_node_crypto12.createHash)("sha256").update(manifestBytes).digest("hex");
    cachedManifest = JSON.parse(manifestBytes.toString("utf8"));
    payloadVerified = true;
  }
  const manifest = cachedManifest;
  const runtimeHash = cachedRuntimeHash;
  const target = hostTarget();
  if (process.version !== "v" + manifest.node) {
    throw new RequestError("runtime_unavailable", `Node.js ${manifest.node} required; found ${process.version}.`);
  }
  const platformEntry = manifest.platforms[target];
  if (!platformEntry) {
    throw new RequestError("runtime_unavailable", `Unsupported runtime target ${target}; supported: ${Object.keys(manifest.platforms).join(", ")}.`);
  }
  if (requestedDevice === "mps" && target !== "darwin-arm64") {
    throw new RequestError("runtime_unavailable", "The requested device is unsupported.");
  }
  const setupHint = `Run ecg-waveparse setup${requestedQuality === "flagship" ? " --quality flagship" : ""}, then doctor.`;
  let receipt;
  try {
    receipt = JSON.parse(await import_node_fs12.promises.readFile(import_node_path11.default.join(runtimeDir, "installed.json"), "utf8"));
  } catch {
    throw new RequestError("runtime_unavailable", `${setupHint} Runtime receipt missing at ${runtimeDir}.`);
  }
  if (receipt.manifestSha256 !== runtimeHash || receipt.target !== target) {
    throw new RequestError("runtime_unavailable", `${setupHint} Installed runtime belongs to a different manifest or platform.`);
  }
  const reqPath = import_node_path11.default.join(RESOURCE_ROOT, platformEntry.requirements);
  const reqHash = (0, import_node_crypto12.createHash)("sha256").update(await import_node_fs12.promises.readFile(reqPath)).digest("hex");
  if (reqHash !== platformEntry.requirementsSha256) {
    throw new RequestError("runtime_unavailable", "Packaged requirements lock was modified.");
  }
  const engineDir = import_node_path11.default.join(runtimeDir, "engine");
  const python = import_node_path11.default.join(engineDir, ".venv", "bin", "python");
  try {
    const pyStat = await import_node_fs12.promises.stat(python);
    if (!pyStat.isFile()) throw new Error("not a file");
  } catch {
    throw new RequestError("runtime_unavailable", `${setupHint} Runtime Python missing at ${python}.`);
  }
  const requiredModels = modelsForQuality(manifest, requestedQuality);
  const optionalPaths = new Set((manifest.optionalModels ?? []).map((m) => m.path));
  const verifyWeightsMap = {};
  for (const model of requiredModels) {
    const file = import_node_path11.default.join(engineDir, model.path);
    let st;
    try {
      st = await import_node_fs12.promises.lstat(file);
    } catch {
      st = null;
    }
    if (!st || st.isSymbolicLink() || !st.isFile() || st.size !== model.bytes) {
      if (optionalPaths.has(model.path)) {
        throw new RequestError(
          "runtime_unavailable",
          `Optional flagship MIT model missing or invalid: ${model.path}. Run 'ecg-waveparse setup --quality flagship' to install it.`
        );
      }
      throw new RequestError("runtime_unavailable", `${setupHint} Clean-room MIT model missing or invalid: ${model.path}`);
    }
    verifyWeightsMap[await import_node_fs12.promises.realpath(file)] = model.sha256;
  }
  process.env.WAVEPARSE_VERIFY_RUNTIME_ENV = "1";
  process.env.WAVEPARSE_EXPECTED_PYTHON = manifest.python;
  process.env.WAVEPARSE_VERIFY_WEIGHTS_JSON = JSON.stringify(verifyWeightsMap);
  process.env.WAVEPARSE_OCR_MODELS_JSON = JSON.stringify(manifest.ocrModels ?? []);
  return { runtimeHash };
}
async function recoverInterruptedRun(current) {
  if (current?.processing?.state !== "running" || !current.processing.ownerId?.startsWith("waveparse-")) return current;
  const owner = `recovery-${process.pid}-${(0, import_node_crypto12.randomUUID)()}`;
  if (!await tryClaimStoredRunProcessing({ id: current.id, ownerId: owner, staleAfterMs: Number.MAX_SAFE_INTEGER })) return current;
  try {
    const latest = await getRun(current.id);
    if (!latest || latest.processing?.state !== "running") return latest;
    await readVerifiedRunSource(latest);
    latest.status = "failed";
    latest.message = "The local runner exited before completion; source preserved.";
    latest.updatedAt = (/* @__PURE__ */ new Date()).toISOString();
    latest.assets = { input: latest.assets.input };
    latest.processing = { ...latest.processing, state: "failed", failureCode: "worker_failure", finishedAt: latest.updatedAt };
    await saveRun(latest);
    return latest;
  } finally {
    await releaseStoredRunProcessingClaim(current.id, owner);
  }
}
async function handleRequest(request, controller, workerSession) {
  activeId = void 0;
  const stageDurationsMs = {};
  if (!request || Array.isArray(request) || request.protocolVersion !== waveparse_release_default.protocolVersion) {
    throw new RequestError("invalid_request", "Unsupported protocol version.");
  }
  const operation = textField(request, "operation");
  if (operation === "shutdown") {
    if (workerSession) await workerSession.close();
    return { closed: true };
  }
  if (import_node_path11.default.resolve(textField(request, "workspaceDir")) !== WORKSPACE_ROOT) throw new RequestError("invalid_request", "Workspace mismatch.");
  if (WORKSPACE_ROOT === RESOURCE_ROOT || WORKSPACE_ROOT.startsWith(RESOURCE_ROOT + import_node_path11.default.sep)) throw new RequestError("invalid_request", "Run storage must be outside the installed package.");
  const fallbackMeta = { runtimeManifestSha256: cachedRuntimeHash, device: "auto", mode: "production", quality: "fast" };
  if (operation === "get" || operation === "review" || operation === "evidence") {
    const id = textField(request, "runId");
    if (!/^run_[a-zA-Z0-9_-]+$/.test(id)) throw new RequestError("invalid_request", "Invalid WaveParse run ID.");
    const current = await recoverInterruptedRun(await getRun(id));
    if (operation === "get") return verifiedResult(current, fallbackMeta);
    if (operation === "evidence") {
      const verified = await verifiedResult(current, fallbackMeta);
      if (!current || !verified) return null;
      const map = current.assets.segmentMapJson ? await readVerifiedRunAsset(current, "segmentMapJson") : void 0;
      return interpreterEvidence(current, verified.assets, map ? JSON.parse(map.bytes.toString("utf8")) : void 0);
    }
    if (!current) throw new RequestError("not_found", "Run not found.");
    if (current.processing?.state === "running") throw new RequestError("run_busy", "Cannot review a running job.");
    if (request.decision !== "accepted" && request.decision !== "rejected") throw new RequestError("invalid_request", "decision must be accepted or rejected.");
    const owner2 = `review-${process.pid}-${(0, import_node_crypto12.randomUUID)()}`;
    if (!await tryClaimStoredRunProcessing({ id, ownerId: owner2, staleAfterMs: 12e4, now: Date.now() })) throw new RequestError("run_busy", "Another process is using this run.");
    try {
      const reviewed = await appendRunReview({ id, decision: request.decision, reviewer: textField(request, "reviewer"), notes: textField(request, "notes"), confirmations: request.confirmations });
      return verifiedResult(reviewed, fallbackMeta);
    } finally {
      await releaseStoredRunProcessingClaim(id, owner2);
    }
  }
  if (operation !== "digitize") throw new RequestError("invalid_request", "Unknown operation.");
  const timeoutMs = request.timeoutMs ?? 18e5;
  if (!Number.isSafeInteger(timeoutMs) || Number(timeoutMs) < 6e4 || Number(timeoutMs) > 72e5) throw new RequestError("invalid_request", "timeoutMs must be between 60000 and 7200000.");
  const requestedDeviceRaw = request.device === void 0 ? "auto" : String(request.device);
  if (requestedDeviceRaw !== "auto" && requestedDeviceRaw !== "cpu" && requestedDeviceRaw !== "mps") {
    throw new RequestError("invalid_request", "device must be auto, cpu, or mps.");
  }
  const requestedDevice = requestedDeviceRaw;
  if (request.mode !== void 0 && request.mode !== "production" && request.mode !== "trace") {
    throw new RequestError("invalid_request", "mode must be production or trace.");
  }
  const mode = request.mode === "trace" ? "trace" : "production";
  if (request.quality !== void 0 && request.quality !== "fast" && request.quality !== "flagship") {
    throw new RequestError("invalid_request", "quality must be fast or flagship.");
  }
  const quality = request.quality === "flagship" ? "flagship" : "fast";
  const runtimeDir = request.runtimeDir ? import_node_path11.default.resolve(textField(request, "runtimeDir")) : runtimeDirectory(RESOURCE_ROOT);
  process.env.OPEN_ECG_DIGITIZER_DIR = import_node_path11.default.join(runtimeDir, "engine");
  process.env.WAVEPARSE_CLEANROOM_WEIGHTS_DIR = import_node_path11.default.join(runtimeDir, "engine", "cleanroom");
  process.env.WAVEPARSE_NEURAL_ENGINE = "cleanroom";
  process.env.WAVEPARSE_CLEANROOM_ONLY = "1";
  process.env.ECG_DIGITIZER_DEVICE = requestedDevice;
  let stageStarted = performance.now();
  const { runtimeHash } = await checkRuntimeFast(runtimeDir, requestedDevice, quality);
  stageDurationsMs.runtime_verification = performance.now() - stageStarted;
  const source = import_node_path11.default.resolve(textField(request, "inputPath"));
  if (![".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".pdf"].includes(import_node_path11.default.extname(source).toLowerCase())) throw new RequestError("invalid_input", "Unsupported ECG file format. Supported: PNG, JPEG, WebP, TIFF, PDF.");
  const sourceStat = await import_node_fs12.promises.stat(source);
  if (!sourceStat.isFile() || sourceStat.size === 0 || sourceStat.size > 50 * 1024 * 1024) throw new RequestError("invalid_input", "Input must be a non-empty ECG image or PDF file no larger than 50 MB.");
  const bytes = await import_node_fs12.promises.readFile(source);
  stageStarted = performance.now();
  const captureQuality = await preflightCaptureBytes({ fileName: import_node_path11.default.basename(source), bytes, captureMethod: "upload" });
  stageDurationsMs.capture_preflight = performance.now() - stageStarted;
  controller.signal.throwIfAborted();
  stageStarted = performance.now();
  let run = await createStoredRunFromBytes({ id: `run_${(0, import_node_crypto12.randomUUID)().replaceAll("-", "")}`, fileName: import_node_path11.default.basename(source), bytes, captureQuality });
  stageDurationsMs.source_admission = performance.now() - stageStarted;
  activeId = run.id;
  const owner = `waveparse-${process.pid}-${(0, import_node_crypto12.randomUUID)()}`;
  if (!await tryClaimStoredRunProcessing({ id: run.id, ownerId: owner, staleAfterMs: Number(timeoutMs) + 6e4, now: Date.now() })) throw new RequestError("run_busy", "Another process is using this run.");
  const startedAt = (/* @__PURE__ */ new Date()).toISOString();
  run.processing = { version: 1, state: "running", attempt: 1, recoveryCount: 0, queuedAt: startedAt, startedAt, heartbeatAt: startedAt, deadlineAt: new Date(Date.now() + Number(timeoutMs)).toISOString(), timeoutMs: Number(timeoutMs), ownerId: owner };
  run.status = "running";
  await saveRun(run);
  let resolvedDevice = requestedDevice;
  const waveparseMetaPath = import_node_path11.default.join(WORKSPACE_ROOT, run.localPath, "waveparse.json");
  await import_node_fs12.promises.writeFile(waveparseMetaPath, JSON.stringify({ version: waveparse_release_default.version, runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality }), { mode: 384 });
  output({ type: "started", runId: run.id });
  let timedOut = false;
  let integrityError = null;
  const deadline = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error("timeout"));
  }, Number(timeoutMs));
  const heartbeat = setInterval(() => {
    const now = /* @__PURE__ */ new Date();
    void import_node_fs12.promises.utimes(import_node_path11.default.join(WORKSPACE_ROOT, run.localPath), now, now).catch(() => void 0);
  }, 5e3);
  try {
    stageStarted = performance.now();
    const patch = await digitizeRun(run, {
      candidateMode: mode,
      quality,
      signal: controller.signal,
      workerSession,
      onResolvedDevice: (dev) => {
        resolvedDevice = dev;
      },
      onStage: (stage, duration) => {
        stageDurationsMs[stage] = duration;
      }
    });
    if (!controller.signal.aborted) run = { ...run, ...patch, assets: { ...run.assets, ...patch.assets } };
  } catch (error) {
    if (error instanceof CleanroomRuntimeIntegrityError) {
      integrityError = error;
    }
    run.status = "failed";
    run.message = error.message;
  } finally {
    stageDurationsMs.engine_total = performance.now() - stageStarted;
    run.executionProfile = {
      version: 1,
      stageDurationsMs,
      runnerMaxRssBytes: process.resourceUsage().maxRSS * 1024,
      scope: "Runner RSS excludes subprocesses; candidate times include loading, inference and vectorization. Use the process-tree profiler for sampled combined memory."
    };
    clearTimeout(deadline);
    clearInterval(heartbeat);
    if (controller.signal.aborted) {
      run.status = timedOut ? "timed_out" : "failed";
      run.message = timedOut ? "Digitization timed out; source preserved." : "Digitization cancelled; source preserved.";
      run.assets = { input: run.assets.input };
    }
    if (run.status === "running" || run.status === "pending_digitizer") {
      run.status = "failed";
      run.message = "Engine did not produce a terminal result.";
    }
    run.updatedAt = (/* @__PURE__ */ new Date()).toISOString();
    const policyAbstention = run.status === "failed" && run.publicationDecision?.outcome === "failed";
    run.processing = { ...run.processing, state: run.status === "timed_out" ? "timed_out" : run.status === "failed" ? "failed" : "completed", finishedAt: run.updatedAt, ...run.status === "failed" && !policyAbstention ? { failureCode: "worker_failure" } : {}, ...timedOut ? { failureCode: "job_timeout" } : {} };
    try {
      await import_node_fs12.promises.writeFile(waveparseMetaPath, JSON.stringify({ version: waveparse_release_default.version, runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality }), { mode: 384 });
      await saveRun(run);
    } finally {
      await releaseStoredRunProcessingClaim(run.id, owner);
    }
  }
  if (integrityError) {
    throw new RequestError(
      "runtime_unavailable",
      `Run ecg-waveparse setup${quality === "flagship" ? " --quality flagship" : ""}, then doctor. ${integrityError.message}`
    );
  }
  if (controller.signal.aborted && !timedOut) throw new RequestError("cancelled", "Digitization cancelled; admitted source preserved.");
  return verifiedResult(run, { runtimeManifestSha256: runtimeHash, device: resolvedDevice, requestedDevice, mode, quality });
}
async function runSingleShot() {
  let input = "";
  for await (const chunk of process.stdin) {
    input += chunk;
    if (input.length > 64 * 1024) throw new RequestError("invalid_request", "Request is too large.");
  }
  const request = JSON.parse(input);
  const controller = new AbortController();
  activeRequestController = controller;
  if (shutdownController.signal.aborted) controller.abort(new Error("cancelled"));
  const result = await handleRequest(request, controller, void 0);
  output({ type: "result", result });
}
async function runSession() {
  const workerSession = new CleanroomWorkerSession();
  let buffer = "";
  try {
    process.stdin.setEncoding("utf8");
    for await (const chunk of process.stdin) {
      buffer += String(chunk);
      if (buffer.length > 256 * 1024) {
        output({ type: "error", error: { code: "invalid_request", message: "Request is too large." } });
        break;
      }
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) continue;
        const controller = new AbortController();
        activeRequestController = controller;
        if (shutdownController.signal.aborted) controller.abort(new Error("cancelled"));
        try {
          const request = JSON.parse(line);
          const result = await handleRequest(request, controller, workerSession);
          output({ type: "result", result });
          if (request?.operation === "shutdown") return;
        } catch (error) {
          const err = error;
          output({
            type: "error",
            error: {
              code: controller.signal.aborted ? "cancelled" : err.code ?? "execution_error",
              message: err.message ?? String(error),
              ...activeId ? { runId: activeId } : {}
            }
          });
          if (shutdownController.signal.aborted) return;
        } finally {
          activeRequestController = null;
        }
      }
    }
  } finally {
    await workerSession.close();
  }
}
if (sessionMode) {
  runSession().catch((error) => {
    output({ type: "error", error: { code: "execution_error", message: error.message ?? String(error) } });
    process.exitCode = 1;
  });
} else {
  runSingleShot().catch((error) => {
    const err = error;
    output({ type: "error", error: { code: activeRequestController?.signal.aborted ? "cancelled" : err.code ?? "execution_error", message: err.message ?? String(error), ...activeId ? { runId: activeId } : {} } });
    process.exitCode = 1;
  });
}
