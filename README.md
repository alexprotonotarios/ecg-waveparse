# ECG WaveParse

Convert scanned ECGs, photographed paper ECGs, or PDFs into calibrated 12-lead
signals, a diagnostic overlay on the original image, and a clean ECG-paper
render. WaveParse runs locally via a CLI or a Python / JavaScript / TypeScript
API with no cloud upload during digitization.

- **Pure MIT-licensed neural stack (`v0.6.0`):**
  - **Default Fast Solo (`--quality fast`, `~344.7 MB` / `328.7 MiB` fp16):**
    3-stage clean-room pipeline — `WaveParseGridRectifierV5` (`119.2 MB`,
    `ConvNeXt-Small` full-page 3D grid rectifier), `WaveParseGridAlignerV10.1`
    (`10.6 MB`, dual-pass full-page sub-5-mm pinch-roller & raster-beat
    aligner), and `WaveParseGridFormerV7.1 ConvNeXt-Base` (`214.9 MB`,
    full-row lead decoder).
  - **Optional Flagship Ensemble (`--quality flagship`, `+214.5 MB` / `533.3 MiB`
    total fp16):** Adds `WaveParseGridFormerV7.1 SwinV2-Base` (`214.5 MB`) for
    dual-backbone (`0.60 ConvNeXt-Base + 0.40 SwinV2-Base`) waveform decoding
    and cross-backbone disagreement uncertainty gating.
  - Trained exclusively on open-license `CC0-1.0` / `CC-BY-4.0` data (`347,450`
    open ECG waveforms, calibrated synthetic paper renders, and `CC-BY-4.0`
    real ECG images used solely for self-supervised equivariance; zero
    `CC BY-ND`, `CC BY-SA`, or non-commercial datasets).
- **Multi-layout and native PDF support:** Routes planar and curved `3×4+1r`,
  `3×4+3r`, `6×2`, `Cabrera 6×2` (with automatic `-aVR` polarity inversion), and
  `12×1` pages, and extracts traces losslessly from native vector PDFs.
- **Clinical-fidelity safeguards & fail-closed refusal:** Corroborated physical
  speed/gain calibration (`25 mm/s`, `10 mm/mV`), Beer-Lambert ink-witness gap
  checks (occluded or missing segments stay missing rather than being
  fabricated), localized tall-QRS vertical rescue (`> 3.0 mV`), pre-projection
  Einthoven & short-vs-long lead II physics checks, calibrated `[0, 1]`
  uncertainty scoring (`uncertaintyScore01`), and an explicit fail-closed
  `refuseAutomaticInterpretation` gate with structured `refusalReasons`.
- **Standard local exports:** Untouched source copy, canonical 500 Hz 12-lead
  CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` +
  `.dat`), structured JSON (`downstream-ecg.json`), source overlay PNG, clean
  ECG-paper render PNG, and provenance metadata.

## Accuracy and evaluation (`v0.6.0` / `v0.6.1`)

`v0.6.1` adds strictly zero-accuracy-sacrifice inference speedups (~15–17%
faster end-to-end on Apple Silicon MPS via native `F.grid_sample` inference
warps, cached tall-QRS 1D refinement rescue, shared 2-backbone crops/NCC/ink-OD,
skipped training-only auxiliary heads, branchless Pass-2 warps without GPU→CPU
syncs, and concurrent deterministic macOS OCR) while reusing the exact same
frozen `v0.6.0` MIT model weights and runtime environment (`waveparse-0.6.0-mit`;
no model re-download required when upgrading from `v0.6.0`).

`v0.6.0` upgraded the entire MIT clean-room stack from `v0.5.0`'s 2-stage
`RectV4 + GFv6d` pipeline to the 3-stage `RectV5 + GridAlignerV10.1 + GFv7.1`
architecture (with opt-in `--quality flagship` dual-backbone decoding and
fail-closed automatic-interpretation refusal fields), raising strict real-sheet
accuracy from `13/40` (`15.36 µV`) to `19/40` (`13.29 µV` solo / `13.41 µV`
flagship; `−48%` failed morphological features, `180 → 93`).

### Real physical ECG development set (`n = 40`: `20` scans, `20` phone photos)

Evaluated across the same `40` real hospital ECGs (`20` flatbed scans + `20`
mobile photographs; `40/40` completed, `0` failures, `5,285` assessed
morphological features, zero training overlap with WaveParse):

| Model | Weight licence & size | Supported layouts | Strict pass (`/40`) | Strict leads (`/480`) | All-12 pass (`/40`) | Feature pass | Median RMSE: all (`scans` / `photos`) | Mean RMSE | Median `r` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WaveParse `v0.6.0` (`fast`, default)** | MIT · `~344.7 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `19/40` (`8/20` / `11/20`) | `431/480` (`213` / `218`) | `39/40` (`19/20` / `20/20`) | `98.24%` (`5,192/5,285`) | `13.29 µV` (`15.18` / `10.72`) | `13.50 µV` | `0.9932` |
| **WaveParse `v0.6.0` (`flagship`, 2-backbone)** | MIT · `~559.2 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `19/40` (`8/20` / `11/20`) | `430/480` (`214` / `216`) | `39/40` (`19/20` / `20/20`) | `98.16%` (`5,188/5,285`) | `13.41 µV` (`15.22` / `10.72`) | `13.46 µV` | `0.9934` |
| WaveParse `v0.5.0` (previous release) | MIT · `~178.5 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `13/40` (`5/20` / `8/20`) | `394/480` (`190` / `204`) | `39/40` (`19/20` / `20/20`) | `96.59%` (`5,105/5,285`) | `15.36 µV` (`17.59` / `12.92`) | `15.92 µV` | `0.9915` |
| *External ref:* `CoaT+VGG19` (`Hengck23+Dang`)¹ | Non-MIT / unverified · `~1.19 GB` | `3×4+1r` only | `21/40` (`9/20` / `12/20`) | `448/480` (`225` / `223`) | `39/40` (`19/20` / `20/20`) | `98.66%` (`5,214/5,285`) | `11.96 µV` (`12.74` / `10.32`) | `12.08 µV` | `0.9944` |

- ¹ **External research ceiling only — not bundled in or used to train WaveParse.**
  Combines publicly shared Kaggle PhysioNet ECG digitization competition
  checkpoints (Hengck23 dense-grid front-end + Stage-2 vertical overflow
  fallback paired with Dang et al.'s `CoaT-Lite-Medium + VGG19` decoder) whose
  redistribution licence and exact training-data provenance are unverified.
- **Definitions:** *All-12 pass* requires all 12 leads on a sheet to meet
  lead-level RMSE, correlation, and coverage thresholds simultaneously. *Strict
  pass* additionally requires every assessed morphological feature across all 12
  leads to pass RMSE, amplitude, polarity, and coverage thresholds
  simultaneously (`v0.6.0 fast`: `93/5,285` failed features, `0` coverage-only
  failures; overlapping reason counts: `81` RMSE, `8` missing/wrong polarity,
  `5` amplitude).
- **Paired trade-off vs `CoaT+VGG19`:** WaveParse `v0.6.0` is `~3.4×` smaller
  (`fast`) / `~2.1×` smaller (`flagship`), MIT-licensed on open `CC0` /
  `CC-BY-4.0` data, handles non-`3×4` and curved layouts, and strictly passes
  `4/40` ECGs where `CoaT+VGG19` fails. On elastic `0.5 s` pure morphology,
  `v0.6.0 flagship` scores `8.57 µV` median / `9.51 µV` mean vs. `CoaT+VGG19`'s
  `8.90 µV` / `9.63 µV`, and on fixed-shift smartphone photos (`n = 20`),
  `v0.6.0 flagship` achieves `12.30 µV` vs. `12.89 µV`. On standard flatbed
  `3×4+1r` sheets, `CoaT+VGG19` remains ahead by `2` strict cases overall and
  `1.33 µV` median RMSE (`fast`: cross-lead timing RMS all / scans / photos:
  `0.564` / `0.597` / `0.511` vs. `0.459` / `0.450` / `0.469` samples at
  500 Hz; paired feature-fail `p = 0.239` and margin-excess `p = 0.443` are not
  statistically distinguishable).
- **Caveat:** This `n = 40` cohort (Emory hospital ECGs) is an internal
  development and regression evaluation set—never trained on, but used to guide
  model iteration. It is **not** a blinded prospective clinical study and does
  not replace visual verification against the source ECG.

### External multi-capture evaluation (`n = 36` stratified real & degraded ECGs)

Evaluated strictly read-only (`v0.6.0 flagship`, zero training overlap) across
a stratified 36-case multi-layout cohort spanning iPhone photos, digital
renders, flatbed scans, monitor photos, crumpled paper photos, and `8×`
downscaled low-resolution sheets (`6` cases per capture family):

| Subset / capture family (`n`) | Completed (`0%` crash) | Exact layout | Wide-lag (`±500` samp) median RMSE | Median PCC | Median SNR | Tight-lag (`±40` samp) median RMSE | Selective-QA accepted (`refuse=false`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All stratified cases (`36`)** | `36/36` | `34/36` | `21.49 µV` (`mean 39.84`) | `0.9924` | `+17.70 dB` | `55.44 µV` | `18/36` (`15.91 µV`, PCC `0.9960`, `100%` pass) |
| iPhone photographs (`6`) | `6/6` | `6/6` | `10.18 µV` | `0.9960` | `+20.84 dB` | `10.18 µV` | `6/6` (`100%` pass) |
| Digital renders (`6`) | `6/6` | `6/6` | `17.93 µV` | `0.9945` | `+19.77 dB` | `58.22 µV` | `4/6` (`100%` pass) |
| Flatbed scans (`6`) | `6/6` | `6/6` | `19.85 µV` | `0.9945` | `+19.80 dB` | `22.73 µV` | `3/6` (`100%` pass) |
| Screen photographs (`6`) | `6/6` | `6/6` | `21.49 µV` | `0.9950` | `+19.90 dB` | `64.12 µV` | `3/6` (`100%` pass) |
| Crumpled paper photos (`6`) | `6/6` | `6/6` | `56.33 µV` | `0.9372` | `+9.05 dB` | `113.96 µV` | `1/6` (`100%` pass) |
| `8×` downscaled low-res (`6`) | `6/6` | `4/6` | `57.65 µV` | `0.9720` | `+11.57 dB` | `237.47 µV` | `1/6` (`100%` pass) |

Every degraded or severe-distortion failure in this stratified set was flagged
by the `refuseAutomaticInterpretation` gate: all `18/18` (`100%`) unrefused
outputs achieved `< 100 µV` RMSE, `PCC > 0.91`, and `SNR > 12.5 dB` under
wide-lag alignment (`median 15.91 µV`, `PCC 0.9960`).

### Synthetic 7-layout evaluation (WaveParse `v0.6.0`)

Median waveform agreement across planar and curved 3D synthetic renders covering
layouts outside the standard `3×4+1r` grid (`CoaT+VGG19` is hardcoded to
`3×4+1r` and does not run on these layouts; `7/7` layouts detected accurately):

| Layout | Surface | `v0.6.0 fast` median RMSE (`r` / SNR) | `v0.6.0 flagship` median RMSE (`r` / SNR) |
| --- | --- | ---: | ---: |
| `standard 6×2` | Planar | `12.37 µV` (`0.9948` / `19.38 dB`) | `11.67 µV` (`0.9955` / `20.02 dB`) |
| `standard 6×2` | Curved 3D | `12.03 µV` (`0.9950` / `19.53 dB`) | `11.17 µV` (`0.9957` / `20.17 dB`) |
| `Cabrera 6×2` | Planar | `12.19 µV` (`0.9951` / `19.48 dB`) | `11.45 µV` (`0.9958` / `20.05 dB`) |
| `Cabrera 6×2` | Curved 3D | `11.94 µV` (`0.9951` / `19.67 dB`) | `11.05 µV` (`0.9957` / `20.24 dB`) |
| `standard 3×4+3r` | Planar | `11.73 µV` (`0.9949` / `19.50 dB`) | `10.93 µV` (`0.9957` / `20.16 dB`) |
| `standard 3×4+3r` | Curved 3D | `11.85 µV` (`0.9954` / `19.66 dB`) | `11.14 µV` (`0.9960` / `20.15 dB`) |
| `standard 12×1` | Planar | `12.05 µV` (`0.9949` / `19.62 dB`) | `11.36 µV` (`0.9954` / `19.97 dB`) |

## Requirements

- CPython **3.12.9** and Node.js **22.22.2** (both are required).
- Apple Silicon macOS (`darwin-arm64`) or Linux x86-64 (`linux-x64`) with
  glibc 2.28 or newer (`v0.6.1` packages and real local inference were verified
  on Apple Silicon macOS; Linux x86-64 uses the unchanged `v0.6.0` locked
  dependencies and model weights verified live in `v0.6.0`).
- At least **20 GB of free disk space** (preserved during setup and runtime writes).
- Internet access for initial runtime setup (downloads the pinned Python
  environment, the `~344.7 MB` default MIT clean-room weights—or `~559.2 MB`
  with `--quality flagship`—and Apache-2.0 RapidOCR models with SHA-256
  verification). Digitization runs locally.

On Debian/Ubuntu, install `libgl1` and `libglib2.0-0`. CPU is the default;
Apple Silicon users can request `--device mps`. Windows, Linux ARM and CUDA
are not currently supported.

## Install and run

Download the wheel or npm archive from the
[GitHub releases page](https://github.com/alexprotonotarios/ecg-waveparse/releases).
Choose either installation method. Each package includes the shared runner;
you do not need to install both packages.

Release downloads contain the code from their release tag. To use the code in
your current Git checkout, follow [Build from source](#build-from-source).

Python, in a virtual environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./ecg_waveparse-0.6.1-py3-none-any.whl
python -m ecg_waveparse setup
python -m ecg_waveparse doctor --workspace-dir ./ecg-results
python -m ecg_waveparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

To also install and run the optional 2-backbone flagship ensemble (`+214.5 MB`,
`ConvNeXt-Base + SwinV2-Base` with cross-backbone disagreement QA):

```sh
python -m ecg_waveparse setup --quality flagship
python -m ecg_waveparse doctor --quality flagship --workspace-dir ./ecg-results
python -m ecg_waveparse digitize --input ./ECG.png --workspace-dir ./ecg-results --quality flagship
```

JavaScript / TypeScript, from your application directory:

```sh
npm install ./ecg-waveparse-0.6.1.tgz
npx --no-install ecg-waveparse setup --python /path/to/python3.12
npx --no-install ecg-waveparse doctor --python /path/to/python3.12 --workspace-dir ./ecg-results
npx --no-install ecg-waveparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

Replace `/path/to/python3.12` with your CPython 3.12.9 executable. The installed
runtime uses its own environment. `setup` explicitly downloads the pinned
engine, model weights and dependencies and verifies their hashes. It can take
several minutes. Running `setup --quality flagship` against an existing `fast`
runtime incrementally downloads only the optional `SwinV2-Base` checkpoint.
Subsequent `doctor` and digitization calls do not download models.

The runtime defaults to a versioned directory under `~/Library/Caches/ecg-waveparse`
on macOS or `${XDG_CACHE_HOME:-~/.cache}/ecg-waveparse` on Linux. To store it
elsewhere, pass the same `--runtime-dir /absolute/path` to setup, doctor and
digitize. A workspace contains private source images and extracted signals;
choose a directory you control.

## Use the API

Python:

```python
from ecg_waveparse import Digitizer

digitizer = Digitizer(workspace_dir="./ecg-results")
result = digitizer.digitize("./ECG.png")  # or quality="flagship"
print(
    result["status"],
    result["reliability"]["refuseAutomaticInterpretation"],
    result["reliability"].get("uncertaintyScore01"),
    result["assets"],
)
```

JavaScript / TypeScript:

```js
import { Digitizer } from "ecg-waveparse";

const digitizer = new Digitizer({ workspaceDir: "./ecg-results" });
const result = await digitizer.digitize("./ECG.png", { quality: "fast" }); // or "flagship"
console.log(
  result.status,
  result.reliability?.refuseAutomaticInterpretation,
  result.reliability?.uncertaintyScore01,
  result.assets,
);
```

See [the API reference](docs/API.md) for asynchronous Python calls, quality
presets, fail-closed clinical refusal fields, progress, cancellation, retained
evidence and recording a human review.

## Inputs and outputs

Inputs are PNG, JPEG, WebP, single-frame TIFF, or PDF (native vector PDFs or scanned PDFs) files up to 50 MB, 80 million
decoded pixels and 32,768 pixels on either edge. Supported layouts include `3x4+1r`, `3x4+3r`, `6x2`, `Cabrera 6x2` (with automatic `-aVR` polarity inversion), and `12x1`. Use the original scan, PDF, or photograph
where possible, with the full sheet, readable labels and visible calibration.

A returned quantitative result includes the untouched source, canonical
12-lead CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` +
`.dat`), structured downstream JSON (`downstream-ecg.json`), source
overlay, ECG-paper render, and metadata with file identities, calibration,
reference-free clinical physics checks, calibrated uncertainty score, and
`refuseAutomaticInterpretation` flags.
Unavailable samples remain missing; a 500 Hz export does not imply that the
image contained 500 Hz of information. The paper render uses 25 mm/s and
10 mm/mV and is baseline-centred for inspection.

Check `status` and `reliability.refuseAutomaticInterpretation` before using an output:

| Status | Meaning |
| --- | --- |
| `needs_review` | A result is available for comparison with the original image (also check `reliability.refuseAutomaticInterpretation` and `reliability.refusalReasons`). |
| `partial` | Incomplete diagnostic output; not an eligible full quantitative result. |
| `failed` | Extraction was refused or failed; inspect the recorded reason. |
| `timed_out` | Processing exceeded its time limit; the admitted source is preserved. |

WaveParse does not diagnose ECGs. Compare the source and overlay, lead identity,
scale, gaps and uncertainty before quantitative use. Use the CSV and source
evidence for measurements; a plausible paper render alone does not establish
fidelity. Human acceptance or rejection preserves the extracted samples and
their uncertainty.

## Troubleshooting

- **Runtime unavailable:** run `setup` (or `setup --quality flagship` if using
  the 2-backbone ensemble), then `doctor` with the same runtime path and
  quality flag. Verify the exact Node and Python versions above.
- **Runtime integrity error:** preserve the existing directory and set up a new
  runtime directory. Do not replace a model or dependency manually.
- **No quantitative CSV:** inspect the result's status and reason. Check source
  quality, lead labels and calibration; a refused extraction is a valid outcome.
- **Timeout or high memory use:** run one image at a time. The default timeout is
  30 minutes; `--timeout-ms` accepts 60,000–7,200,000. High-resolution images can
  require substantial memory and CPU time.

## Build from source

Use the source archive from the same release, or clone this repository. In the
checkout, with the required Node and Python versions:

```sh
corepack pnpm install --frozen-lockfile
python3.12 -m venv .build-venv
. .build-venv/bin/activate
python -m pip install -r requirements-waveparse-build.txt
corepack pnpm waveparse:build
python -m build --no-isolation packages/python --outdir dist
```

The `dist` directory contains the npm archive, Python wheel and source archives.
For example, install the newly built wheel from the checkout root into the active
virtual environment:

```sh
python -m pip install ./dist/ecg_waveparse-0.6.1-py3-none-any.whl
```

For a separate JavaScript application, install the archive at
`/absolute/path/to/checkout/dist/ecg-waveparse-0.6.1.tgz`. Then run the setup,
doctor and digitize commands in [Install and run](#install-and-run).
Building packages does not download the inference models. To verify the built packages, run
`WAVEPARSE_PYTHON=python corepack pnpm waveparse:verify`.

Build and package checks run locally. This repository does not include GitHub
Actions workflows; run these checks before submitting source changes.

## Licence

All distributed ECG WaveParse code and its clean-room `v0.6.0` neural model
weights (`WaveParseGridRectifierV5`, `WaveParseGridAlignerV10.1`,
`WaveParseGridFormerV7.1 ConvNeXt-Base`, and optional
`WaveParseGridFormerV7.1 SwinV2-Base`, trained exclusively on `CC0-1.0` /
`CC-BY-4.0` data) are **MIT-licensed** (see [LICENSE](LICENSE)). Runtime
setup separately installs locked third-party Python dependencies (including
`RapidOCR` `3.9.2` and its three SHA-256-pinned ONNX OCR models under
**Apache-2.0**) and downloads the MIT model weights with SHA-256 verification.
No `CC BY-SA` or `CC BY-ND` components or weights are bundled, downloaded, or
required. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset
attributions, backbone notices, and the removal record for earlier releases.
