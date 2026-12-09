# ECG WaveParse

Convert scanned ECGs, photographed paper ECGs, or PDFs into calibrated 12-lead
signals, a diagnostic overlay on the original image, and a clean ECG-paper
render. WaveParse runs locally via a CLI or a Python / JavaScript / TypeScript
API with no cloud upload during digitization.

- **MIT-licensed neural stack (`~178.5 MB` fp16):** A 2-stage clean-room pipeline
  (`WaveParseGridRectifierV4`, `49.1 MB`, plus self-aligning
  `WaveParseGridFormerV6`, `129.4 MB`) trained exclusively on open-license
  `CC0-1.0` / `CC-BY-4.0` data (`347,450` ECG waveforms, synthetic calibrated
  paper renders, and `2,370` `CC-BY-4.0` real ECG images used solely for
  self-supervised shift-equivariance; no `CC BY-ND` or non-commercial datasets).
- **Multi-layout and native PDF support:** Routes planar and curved `3×4+1r`,
  `3×4+3r`, `6×2`, `Cabrera 6×2` (with automatic `-aVR` polarity inversion), and
  `12×1` pages, and extracts traces losslessly from native vector PDFs.
- **Clinical-fidelity safeguards:** Corroborated physical speed/gain calibration
  (`25 mm/s`, `10 mm/mV`), Beer-Lambert ink-witness gap checks (occluded or
  missing segments stay missing rather than being fabricated), localized
  tall-QRS vertical rescue (`> 3.0 mV`), and pre-projection Einthoven
  consistency checks.
- **Standard local exports:** Untouched source copy, canonical 500 Hz 12-lead
  CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` +
  `.dat`), structured JSON (`downstream-ecg.json`), source overlay PNG, clean
  ECG-paper render PNG, and provenance metadata.

## Accuracy and evaluation (`v0.5.0`)

`v0.5.0` ships the exact same MIT neural weights as `v0.4.0` while removing the
legacy `Open-ECG-Digitizer` (`CC BY-SA 4.0`) fallback and adapted extension
modules from the repository, packages, and runtime setup.

### Real physical ECG development set (`n = 40`: `20` scans, `20` phone photos)

Evaluated across the same `40` real hospital ECGs (`20` flatbed scans + `20`
mobile photographs; `40/40` completed, `0` failures, `5,285` assessed
morphological features, zero training overlap with WaveParse):

| Model | Weight licence & size | Supported layouts | Strict pass (`/40`) | Strict leads (`/480`) | All-12 pass (`/40`) | Feature pass | Median RMSE: all (`scans` / `photos`) | Mean RMSE | Median `r` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WaveParse `v0.5.0`** | MIT · `~178.5 MB` (`CC0` / `CC-BY-4.0` data) | Universal (planar & curved) | `13/40` (`5/20` / `8/20`) | `394/480` (`190` / `204`) | `39/40` (`19/20` / `20/20`) | `96.6%` (`5,105/5,285`) | `15.36 µV` (`17.59` / `12.92`) | `15.92 µV` | `0.9915` |
| *External ref:* `CoaT+VGG19` (`Hengck23+Dang`)¹ | Non-MIT / unverified · `~1.19 GB` | `3×4+1r` only | `21/40` (`9/20` / `12/20`) | `448/480` (`225` / `223`) | `39/40` (`19/20` / `20/20`) | `98.7%` (`5,214/5,285`) | `11.96 µV` (`12.74` / `10.32`) | `12.08 µV` | `0.9944` |

- ¹ **External research ceiling only — not bundled in or used to train WaveParse.**
  Combines publicly shared Kaggle PhysioNet ECG digitization competition
  checkpoints (Hengck23 dense-grid front-end + Stage-2 vertical overflow
  fallback paired with Dang et al.'s `CoaT-Lite-Medium + VGG19` decoder) whose
  redistribution licence and exact training-data provenance are unverified.
- **Definitions:** *All-12 pass* requires all 12 leads on a sheet to meet
  lead-level RMSE, correlation, and coverage thresholds simultaneously. *Strict
  pass* additionally requires every assessed morphological feature across all 12
  leads to pass RMSE, amplitude, polarity, and coverage thresholds
  simultaneously (`v0.5.0`: `180/5,285` failed features with `0` coverage-only
  failures; overlapping reason counts: `165` RMSE, `10` missing/wrong polarity,
  `7` amplitude).
- **Paired trade-off:** WaveParse `v0.5.0` is `~6.7×` smaller, MIT-licensed on
  open `CC0` / `CC-BY-4.0` data, handles non-`3×4` and curved layouts, and
  strictly passes `3/40` ECGs where `CoaT+VGG19` fails. On standard `3×4+1r`
  sheets, `CoaT+VGG19` remains ahead by `8` strict cases and `3.40 µV` median
  RMSE (`40/40` lower paired case mean RMSE; cross-lead timing RMS all / scans /
  photos: `0.459` / `0.450` / `0.469` vs. `0.696` / `0.719` / `0.659` samples at
  500 Hz).
- **Caveat:** This `n = 40` cohort (Emory hospital ECGs) is an internal
  development and regression evaluation set—never trained on, but used to guide
  model iteration. It is **not** a blinded prospective clinical study and does
  not replace visual verification against the source ECG.

### Synthetic 7-layout evaluation (WaveParse `v0.5.0`)

Median waveform agreement across planar and curved 3D synthetic renders covering
layouts outside the standard `3×4+1r` grid (`CoaT+VGG19` is hardcoded to
`3×4+1r` and does not run on these layouts):

| Layout | Surface | Median RMSE | Median `r` | Median SNR |
| --- | --- | ---: | ---: | ---: |
| `standard 6×2` | Planar | `11.28 µV` | `0.9956` | `20.45 dB` |
| `standard 6×2` | Curved 3D | `11.56 µV` | `0.9957` | `20.51 dB` |
| `Cabrera 6×2` | Planar | `11.38 µV` | `0.9955` | `20.38 dB` |
| `Cabrera 6×2` | Curved 3D | `11.53 µV` | `0.9958` | `20.54 dB` |
| `standard 3×4+3r` | Planar | `10.99 µV` | `0.9954` | `20.23 dB` |
| `standard 3×4+3r` | Curved 3D | `11.47 µV` | `0.9950` | `19.93 dB` |
| `standard 12×1` | Planar | `11.22 µV` | `0.9954` | `20.34 dB` |

## Requirements

- CPython **3.12.9** and Node.js **22.22.2** (both are required).
- Apple Silicon macOS or Linux x86-64 with glibc 2.28 or newer (`v0.5.0` was
  verified locally on Apple Silicon macOS; Linux x86-64 uses a SHA-256-pinned
  lockfile and was not executed locally).
- At least **20 GB of free disk space** (preserved during setup and runtime writes).
- Internet access for initial runtime setup (downloads the pinned Python
  environment, the `~178.5 MB` MIT clean-room model weights, and Apache-2.0
  RapidOCR models with SHA-256 verification). Digitization runs locally.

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
python -m pip install ./ecg_waveparse-0.5.0-py3-none-any.whl
python -m ecg_waveparse setup
python -m ecg_waveparse doctor --workspace-dir ./ecg-results
python -m ecg_waveparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

JavaScript / TypeScript, from your application directory:

```sh
npm install ./ecg-waveparse-0.5.0.tgz
npx --no-install ecg-waveparse setup --python /path/to/python3.12
npx --no-install ecg-waveparse doctor --python /path/to/python3.12 --workspace-dir ./ecg-results
npx --no-install ecg-waveparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

Replace `/path/to/python3.12` with your CPython 3.12.9 executable. The installed
runtime uses its own environment. `setup` explicitly downloads the pinned
engine, model weights and dependencies and verifies their hashes. It can take
several minutes. Subsequent `doctor` and digitization calls do not download them.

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
result = digitizer.digitize("./ECG.png")
print(result["status"], result["assets"])
```

JavaScript / TypeScript:

```js
import { Digitizer } from "ecg-waveparse";

const digitizer = new Digitizer({ workspaceDir: "./ecg-results" });
const result = await digitizer.digitize("./ECG.png");
console.log(result.status, result.assets);
```

See [the API reference](docs/API.md) for asynchronous Python calls, progress,
cancellation, retained evidence and recording a human review.

## Inputs and outputs

Inputs are PNG, JPEG, WebP, single-frame TIFF, or PDF (native vector PDFs or scanned PDFs) files up to 50 MB, 80 million
decoded pixels and 32,768 pixels on either edge. Supported layouts include `3x4+1r`, `3x4+3r`, `6x2`, `Cabrera 6x2` (with automatic `-aVR` polarity inversion), and `12x1`. Use the original scan, PDF, or photograph
where possible, with the full sheet, readable labels and visible calibration.

A returned quantitative result includes the untouched source, canonical
12-lead CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` + `.dat`), structured downstream JSON (`downstream-ecg.json`), source
overlay, ECG-paper render, and metadata with file identities, calibration, and reference-free clinical physics checks.
Unavailable samples remain missing; a 500 Hz export does not imply that the
image contained 500 Hz of information. The paper render uses 25 mm/s and
10 mm/mV and is baseline-centred for inspection.

Check `status` before using an output:

| Status | Meaning |
| --- | --- |
| `needs_review` | A result is available for comparison with the original image. |
| `partial` | Incomplete diagnostic output; not an eligible full quantitative result. |
| `failed` | Extraction was refused or failed; inspect the recorded reason. |
| `timed_out` | Processing exceeded its time limit; the admitted source is preserved. |

WaveParse does not diagnose ECGs. Compare the source and overlay, lead identity,
scale, gaps and uncertainty before quantitative use. Use the CSV and source
evidence for measurements; a plausible paper render alone does not establish
fidelity. Human acceptance or rejection preserves the extracted samples and
their uncertainty.

## Troubleshooting

- **Runtime unavailable:** run `setup`, then `doctor` with the same runtime path.
  Verify the exact Node and Python versions above.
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
python -m pip install ./dist/ecg_waveparse-0.5.0-py3-none-any.whl
```

For a separate JavaScript application, install the archive at
`/absolute/path/to/checkout/dist/ecg-waveparse-0.5.0.tgz`. Then run the setup,
doctor and digitize commands in [Install and run](#install-and-run).
Building packages does not download the inference models. To verify the built packages, run
`WAVEPARSE_PYTHON=python corepack pnpm waveparse:verify`.

Build and package checks run locally. This repository does not include GitHub
Actions workflows; run these checks before submitting source changes.

## Licence

All distributed ECG WaveParse code and its clean-room `v0.5.0` neural model
weights (`WaveParseGridRectifierV4` and `WaveParseGridFormerV6`, trained
exclusively on `CC0-1.0` / `CC-BY-4.0` data) are **MIT-licensed** (see
[LICENSE](LICENSE)). Runtime setup separately installs locked third-party
Python dependencies (including `RapidOCR` `3.9.2` and its three SHA-256-pinned
ONNX OCR models under **Apache-2.0**) and downloads the two MIT model weights
with SHA-256 verification. No `CC BY-SA` or `CC BY-ND` components or weights are
bundled, downloaded, or required. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset attributions,
backbone notices, and the removal record for earlier releases.
