# API contract v1

| Capability | JavaScript / TypeScript | Python |
| --- | --- | --- |
| Configure | `new Digitizer({workspaceDir, runtimeDir?, keepWarm?})` | `Digitizer(workspace_dir=..., runtime_dir=None, keep_warm=False)` |
| Warm session | `keepWarm: true` + `await close()` | `with Digitizer(...) as d:` / `async with Digitizer(...) as d:` / `close()` / `await aclose()` |
| Digitize | `await digitize(inputPath, {device?, quality?, mode?, timeoutMs?, signal?, onProgress?})` | `digitize(input_path, device="auto", quality="fast", mode="production", timeout_ms=1800000)` |
| Async Python | — | `await digitize_async(...)` |
| Read | `await getRun(runId)` | `get_run(run_id)` / `await get_run_async(run_id)` |
| Interpreter evidence | `await getEvidence(runId)` | `get_evidence(run_id)` / `await get_evidence_async(run_id)` |
| Review | `await review(runId, {decision, reviewer, notes, confirmations?})` | `review(run_id, decision=..., reviewer=..., notes=..., confirmations=None)` / async equivalent |

Inputs: local PNG/JPEG/WebP/single-frame TIFF/PDF paths, at most 50 MB, 80 million
decoded pixels and 32,768 pixels on either edge. Source decoding and capture
preflight run before admission. Unsupported devices, quality presets, protocol
versions and timeout bounds are rejected. Result JSON keeps the engine's fields,
with schema version, WaveParse provenance and absolute artifact paths added.
TypeScript declarations describe the existing engine metadata; Python TypedDict
describes common result fields and leaves detailed evolving QA/provenance maps
extensible.

The `device` option defaults to `"auto"`, selecting Apple Silicon MPS on
`darwin-arm64` when available and CPU on `linux-x64`. Pass `"cpu"` or `"mps"`
to override explicitly; unsupported device strings (such as `"cuda"`) are
rejected with `invalid_request`. The returned `waveparse.device` records the
actual resolved compute device (`"mps"` or `"cpu"`), and
`waveparse.requestedDevice` records the requested setting.

The default `production` mode runs the MIT clean-room 3-stage digitization stack
(or lossless vector PDF extraction) with corroborated calibration,
reference-free physics checks, and fail-closed automatic-interpretation refusal
gating. The `quality` option selects `"fast"` (default: `RectV5 +
GridAlignerV10.1 + GFv7.2 ConvNeXt-Base`, `~344.7 MB`) or `"flagship"` (opt-in
dual-backbone ensemble adding `GFv7.2 SwinV2-Base`, `+214.5 MB`, installed via
`ecg-waveparse setup --quality flagship`). Requesting `"flagship"` without the
optional checkpoint installed fails closed with `runtime_unavailable`. The
returned `waveparse.quality` records the preset used.

When digitizing multiple ECGs in one process, use a persistent warm session
(`with Digitizer(...) as d:` or `async with Digitizer(...) as d:` in Python, or
`new Digitizer({ workspaceDir, keepWarm: true })` followed by `await d.close()`
in JavaScript/TypeScript). A warm session keeps one isolated runner and verified
clean-room model worker loaded in memory across sequential calls, recycling
automatically if `quality`, `device`, or `runtimeDir` changes or a call is
cancelled, and tearing down the entire worker process group cleanly on exit.

Each completed clean-room result also records fail-closed clinical QA fields on
both `reliability` and `digitizer.candidates[0].qa`:

- `refuseAutomaticInterpretation` (`boolean`): `true` when severe geometry,
  low-resolution, unverified-fallback, physics-consistency, confidence, or
  cross-backbone disagreement signals advise against automated downstream ECG
  interpretation without human source review.
- `refusalReasons` (`string[]`, optional): machine-readable refusal triggers
  (e.g., `extreme_3d_crumple_deformation`, `unverified_fallback_layout_with_degradation`,
  `low_trace_confidence`, `physics_self_check_failure`, `high_ensemble_disagreement`).
- `uncertaintyScore01` (`number`, optional): continuous calibrated `[0, 1]`
  uncertainty score derived from reference-free geometry, confidence, physics,
  and ensemble disagreement signals.
- `uncertaintySignals` (`Record<string, unknown>`, optional): raw reference-free
  diagnostic metrics feeding the refusal gate and uncertainty score.

The legacy `mode="trace"` option (`{ mode:
"trace" }` in JavaScript, `--mode trace` in the CLI) relied on the removed
`Open-ECG-Digitizer` fallback and fails closed with `status: "failed"` starting
in `v0.5.0`. The returned `waveparse.mode` records the requested operation;
historical runs may omit it. No population availability or clinical validation
claim follows from the choice of mode or quality preset.

The private subprocess protocol uses one versioned JSON request on stdin and
newline-delimited events on stdout: `started`, followed by `result` or `error`.
Other diagnostics go to stderr. This is an internal transport, not a network API.
The public API owns serialization and process cleanup.

Stable client errors include `invalid_request`, `invalid_input`, `not_found`,
`runtime_unavailable`, `run_busy`, `cancelled`, `protocol_error`, and `runner_failed`.
Existing engine integrity/storage errors retain their code when available; unknown
exceptions use `execution_error`. An error may identify an already-admitted run.
Timeout is a persisted `timed_out` result; extraction abstention is a `failed` result.

`invalid_evidence_contract` identifies invalid physical or durable evidence.
Its internal `issue` distinguishes rates, crops, transforms, counts, timing and
artifact/segment identity. Intentional CSV missingness is an empty cell, never
a zero-valued reconstruction.

Review uses `decision: "accepted"` or `"rejected"` in JavaScript, and
`decision="accepted"` or `"rejected"` in Python. Both require nonempty reviewer
and notes. Acceptance also requires an eligible quantitative output
cryptographically bound to its source and all three `confirmations` fields:

| Field | What the reviewer confirms |
| --- | --- |
| `sourceCompared` | The output was compared with the original image. |
| `leadIdentityVerified` | Lead identities were checked against the source. |
| `scaleAndGapsReviewed` | Calibration, scale and missing signal were reviewed. |

These keys are camelCase in both the JavaScript object and the Python dictionary.
Each must be `true` (`True` in Python) for acceptance; set it only after that
review has taken place. Rejection does not require acceptance confirmations.
`getRun` checks available artifact integrity. Completion and review do not
delete stored artifacts or remove their paths from the returned result.

Retention policy `lean-final-evidence-v2` permanently keeps the compact signal,
per-sample uncertainty and `segmentMapJson`, together with source, canonical
signal, overlay, provenance and audit. Acceptance or rejection changes review
state without changing samples or removing uncertainty. Review events record
the hashes of every derived artifact actually reviewed. Transient candidate
images, tensors and alternate runs remain stored until an explicit retention
review. Storage reduction requires separately reviewed archival with verified
copies before approved local removal. Retained storage depends on exported
sample and uncertainty counts.

`quantitativeEvidence` distinguishes recorded, unavailable historical,
not-recorded and not-applicable evidence. Older runs remain readable under
their original contract; deleted uncertainty is never reconstructed from a
review decision. New v2 acceptances require the complete permanent bundle.

`outcomeDimensions` separates processing state, reconstruction outcome,
quantitative eligibility, human review and advisory input-quality findings.
`for_source_review` means the evidence is available to inspect. It is not an
independent fidelity pass or clinical validation. A legacy quantitative result
with missing permanent evidence reports `incomplete_evidence`. Blur and
resolution warnings do not override missing identity, units or timing evidence.

When extraction recovers a candidate but lead identity, calibration or fidelity
does not support quantitative publication, `traceRecovery` describes a
`diagnostic_candidate_trace` result with status `partial`. Its `diagnostic`
preview and `diagnosticBundle` remain available after completion and review. The bundle
contains the unchanged candidate CSV, preview, candidate summary and a manifest
with artifact hashes and missing-sample counts. Column names, timing and
amplitudes are provisional; compare the tracing with the original image.
These results have no quantitative canonical/segment exports and cannot be
accepted for measurements through `review`. Gaps remain gaps. An unreadable
source or an extraction with no recoverable samples still has an explicit
no-trace result.

A reviewable quantitative run can also retain `provisionalTrace` with separately
named `provisionalTraceCsv`, `provisionalTracePreview`, `provisionalTraceManifest`
and `provisionalTraceBundle` assets. These preserve the raw candidate samples
before measurement confidence masking, with unchanged gaps and source hashes.
The original `canonicalCsv`, uncertainty, publication decision and quantitative
review requirements are unchanged. The provisional candidate may differ from
the measurement candidate; its manifest records its own identity. Provisional
samples have unverified lead identity and scale and cannot substitute for the
qualified CSV in measurements. Both sets of evidence remain available after
completion and review acceptance or rejection.

For a supported four-row decoder capture, the provisional bundle can preserve
the twelve short panels before rhythm assignment overwrites a lead column.
Its manifest records `panelTraceRecovery`, and `candidate-additional-traces.csv`
retains all four observed decoder rows, including the separate rhythm waveform.
The short panels and additional rows keep their original gaps. Their column
identities and scales remain unverified; the qualified canonical CSV is unchanged.
Centroid candidates can retain a numeric-only observation of these panels before
rhythm assignment. This observation exports no source-coordinate proof. Complete
observed short panels take precedence for provisional tracing over competing
fallback geometries; actual source comparison remains required.
The explicit unverified portrait r1 fallback may add deterministic local source
contrast near model trace support, with grid suppression, when an original-decoder
preflight finds incomplete numeric panel coverage. Complete coverage retains the
original probability and decoder membership. The preflight restores the decoder
random state; its routing evidence accompanies the numeric panel observation.
Its parameters record `provisionalSourceInk`; samples retain gaps and unverified
identity and scale. Numeric coverage does not confirm source-following fidelity.

`segmentMapJson` binds each exported lead segment to source/signal/run hashes,
printed panel position, local sample indices and half-open support. Internal
gaps and panel boundaries are retained. Export sampling at 500 Hz is not an
acquisition-rate claim. Acquisition time/simultaneity remains unresolved. Source
regions may be inferred from layout bands and inverse transforms for navigation;
they are not exact verified trace-support masks. Unsupported regions remain
unresolved. Repeated source strips not exported
by a canonical column are listed as omissions, and Cabrera polarity conversion
is explicit. A paper render is for inspection; quantitative measurements use
the CSV and source evidence.

The interpreter evidence bundle binds original source, run, canonical signal,
segments and their artifact identities. Quantitative reconstruction requires
the canonical and compact CSVs, uncertainty, segment map and provenance. An
abstention still returns its verified original image for local inspection.
`generatedSamplesPermitted` is false and `networkTransmission` is `not_performed`.
The original input may be bound by the run-level source hash without a duplicate
input-asset identity; mismatched present identities are rejected.

`validateMeasurementReference` is an internal contract helper for integrations:
run/source/canonical/immutable-segment IDs must match, and the half-open requested
sample interval must be returned, within bounds and gap-free. A valid reference
still requires calibration and uncertainty review. The helper does not measure,
diagnose, fill gaps or approve an ECG. No external interpreter service is called.

`executionProfile` provides named stage durations and runner RSS with scope
limitations. Candidate `runtimeMs` includes model loading and extraction;
process-tree RSS and working-disk samples are separate profiler evidence.
