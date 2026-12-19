# ECG WaveParse

Convert scanned ECGs, photographed paper ECGs, or PDFs into calibrated 12-lead
signals, a diagnostic overlay on the original image, and a clean ECG-paper
render. WaveParse runs locally via a CLI or a Python / JavaScript / TypeScript
API with no cloud upload during digitization.

- **Pure MIT-licensed neural stack (`v0.7.0`):**
  - **Default Fast Solo (`--quality fast`, `~344.7 MB` / `328.7 MiB` fp16):**
    3-stage clean-room pipeline — `WaveParseGridRectifierV5` (`119.2 MB`,
    `ConvNeXt-Small` full-page 3D grid rectifier), `WaveParseGridAlignerV10.1`
    (`10.6 MB`, dual-pass full-page sub-5-mm pinch-roller & raster-beat
    aligner), and **`WaveParseGridFormerV7.2 ConvNeXt-Base`** (`214.9 MB`,
    full-row lead decoder).
  - **Optional Flagship Ensemble (`--quality flagship`, `+214.5 MB` / `533.3 MiB`
    total fp16):** Adds **`WaveParseGridFormerV7.2 SwinV2-Base`** (`214.5 MB`)
    for dual-backbone (`0.60 ConvNeXt-Base + 0.40 SwinV2-Base`) waveform
    decoding and cross-backbone disagreement uncertainty gating.
  - Trained exclusively on open-license `CC0-1.0` / `CC-BY-4.0` data (`347,450`
    open ECG waveforms, calibrated synthetic paper renders, and `CC-BY-4.0`
    real ECG images used solely for self-supervised equivariance; zero
    `CC BY-ND`, `CC BY-SA`, or non-commercial datasets).
- **Fast local execution with zero accuracy sacrifice (`v0.7.0`):**
  - **Automatic device selection (`--device auto`, default):** Automatically
    uses Apple Silicon MPS on `darwin-arm64` when available and CPU on
    `linux-x64` (explicit `--device cpu` or `--device mps` overrides are still
    supported).
  - **Single-read cryptographic integrity verification:** Single-shot calls
    verify the exact `.pt` checkpoint bytes as they load in-process alongside
    in-process RapidOCR ONNX SHA-256 verification, eliminating redundant
    subprocess doctor probes and ~560 MB double-reads on every call while
    preserving strict fail-closed integrity.
  - **Persistent warm `Digitizer` sessions:** Use `with Digitizer(...) as d:`
    (or `async with` in Python) or `new Digitizer({ ..., keepWarm: true })`
    with `await d.close()` in JavaScript/TypeScript to keep models and OCR
    loaded across consecutive ECGs.
  - **Bit-exact PyTorch inference optimizations:** Direct
    `F.scaled_dot_product_attention`, divider-free Black-K NCC skipping, shared
    2-backbone Pass-1 quadrature & incremental cache release, native MPS
    `F.grid_sample` inference warps, cached tall-QRS 1D refinement rescue, and
    concurrent deterministic macOS OCR.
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

## Accuracy and evaluation (`v0.7.0`)

`v0.7.0` upgrades both lead-decoder checkpoints from `GFv7.1` to
**`WaveParseGridFormerV7.2`** (drop-in post-`V10.1` residual-shape, flatbed
quietness, steep QRS-flank sharpness, procedural 2D crumple, and low-resolution
polish), while reusing the exact frozen `v0.6.0` `WaveParseGridRectifierV5` and
`WaveParseGridAlignerV10.1` checkpoints (`runtimeId: waveparse-0.7.0-mit`).
On real hospital ECGs, default `fast` solo improves from `19/40` (`431/480`,
`13.29 µV`, `93` failed features) to **`20/40` (`437/480`, `12.96 µV`, `80`
failed features — paired `32W/8L`, `p = 0.0001`; feature failures `8W/0L`,
`p = 0.0078`)**, tying `CoaT+VGG19` on smartphone photos (`12/20`), while
`flagship` 2-backbone ties `CoaT+VGG19` on flatbed scans (`9/20`), beats
`CoaT+VGG19` on per-lead timing RMS (`0.304` vs. `0.310` samples at 500 Hz),
and drives every planar and curved non-`3×4` layout under `11 µV` (`10.35–10.97 µV`).

### Real physical ECG development set (`n = 40`: `20` scans, `20` phone photos)

Evaluated across the same `40` real hospital ECGs (`20` flatbed scans + `20`
mobile photographs; `40/40` completed, `0` failures, `5,285` assessed
morphological features, zero training overlap with WaveParse):

| Model | Weight licence & size | Supported layouts | Strict pass (`/40`) | Strict leads (`/480`) | All-12 pass (`/40`) | Feature pass | Median RMSE: all (`scans` / `photos`) | Mean RMSE | Median `r` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WaveParse `v0.7.0` (`fast`, default)** | MIT · `~344.7 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `20/40` (`8/20` / `12/20`) | `437/480` (`216` / `221`) | `39/40` (`19/20` / `20/20`) | `98.49%` (`5,205/5,285`) | `12.96 µV` (`14.91` / `10.59`) | `13.33 µV` | `0.9933` |
| **WaveParse `v0.7.0` (`flagship`, 2-backbone)** | MIT · `~559.2 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `20/40` (`9/20` / `11/20`) | `435/480` (`217` / `218`) | `39/40` (`19/20` / `20/20`) | `98.32%` (`5,196/5,285`) | `13.16 µV` (`15.19` / `10.62`) | `13.38 µV` | `0.9935` |
| WaveParse `v0.6.0` / `v0.6.1` (`fast`) | MIT · `~344.7 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `19/40` (`8/20` / `11/20`) | `431/480` (`213` / `218`) | `39/40` (`19/20` / `20/20`) | `98.24%` (`5,192/5,285`) | `13.29 µV` (`15.18` / `10.72`) | `13.50 µV` | `0.9932` |
| WaveParse `v0.5.0` (earlier release) | MIT · `~178.5 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `13/40` (`5/20` / `8/20`) | `394/480` (`190` / `204`) | `39/40` (`19/20` / `20/20`) | `96.59%` (`5,105/5,285`) | `15.36 µV` (`17.59` / `12.92`) | `15.92 µV` | `0.9915` |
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
  simultaneously (`v0.7.0 fast`: `80/5,285` failed features, `0` coverage-only
  failures; overlapping reason counts: `69` RMSE, `8` missing/wrong polarity,
  `3` amplitude).
- **Paired trade-off vs `CoaT+VGG19`:** WaveParse `v0.7.0` is `~3.4×` smaller
  (`fast`) / `~2.1×` smaller (`flagship`), MIT-licensed on open `CC0` /
  `CC-BY-4.0` data, handles non-`3×4` and curved layouts, ties `CoaT+VGG19` on
  smartphone photos (`12/20` in `fast`) and flatbed scans (`9/20` in
  `flagship`), strictly passes `5/40` ECGs where `CoaT+VGG19` fails, and beats
  `CoaT+VGG19` on per-lead timing RMS (`0.304` vs. `0.310` samples at 500 Hz in
  `flagship`). On standard `3×4+1r` sheets overall, `CoaT+VGG19` remains ahead
  by `1` strict case and `1.00 µV` median RMSE (`fast` paired feature-fail
  `p = 0.526`, margin-excess `p = 0.459` are not statistically distinguishable).
- **Caveat:** This `n = 40` cohort (Emory hospital ECGs) is an internal
  development and regression evaluation set—never trained on, but used to guide
  model iteration. It is **not** a blinded prospective clinical study and does
  not replace visual verification against the source ECG.

### External multi-capture evaluation (`n = 420` stratified real & degraded ECGs)

Evaluated strictly read-only (`v0.7.0 flagship`, zero training overlap,
Linux RapidOCR-only) across a balanced 420-case multi-layout cohort (`70` cases
per capture family, `63.6%` of the public 660-case multi-capture dataset)
spanning flatbed scans, iPhone photographs, digital renders, monitor photos,
crumpled paper photos, and `8×` downscaled low-resolution sheets:

| Subset / capture family (`n`) | Completed (`fail %`) | Exact layout | Wide-lag (`±500` samp) median RMSE | Median PCC | Median SNR | Tight-lag (`±40` samp) median RMSE | Selective-QA accepted (`refuse=false`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All stratified cases (`420`)** | `415/420` (`1.2%`) | `386/420` | `30.24 µV` (`mean 65.59`) | `0.9873` | `+15.59 dB` | `96.89 µV` | `149/420` (`13.37 µV`, PCC `0.9966`, `94.6%` pass) |
| Flatbed scans (`70`) | `70/70` (`0.0%`) | `69/70` | `14.93 µV` | `0.9963` | `+20.88 dB` | `20.52 µV` | `43/70` (`13.37 µV`, PCC `0.9967`, `97.7%` pass) |
| iPhone photographs (`70`) | `69/70` (`1.4%`) | `66/70` | `14.96 µV` | `0.9958` | `+20.75 dB` | `34.58 µV` | `38/70` (`12.73 µV`, PCC `0.9970`, `97.4%` pass) |
| Digital renders (`70`) | `69/70` (`1.4%`) | `68/70` | `21.57 µV` | `0.9918` | `+17.83 dB` | `58.58 µV` | `27/70` (`10.60 µV`, PCC `0.9975`, `100.0%` pass) |
| Screen photographs (`70`) | `70/70` (`0.0%`) | `65/70` | `25.24 µV` | `0.9916` | `+17.55 dB` | `110.04 µV` | `31/70` (`16.22 µV`, PCC `0.9953`, `90.3%` pass) |
| `8×` downscaled low-res (`70`) | `67/70` (`4.3%`) | `56/70` | `43.24 µV` | `0.9748` | `+12.58 dB` | `173.23 µV` | `3/70` (`24.07 µV`, PCC `0.9854`, `66.7%` pass) |
| Crumpled paper photos (`70`) | `70/70` (`0.0%`) | `62/70` | `67.09 µV` | `0.9354` | `+8.84 dB` | `163.25 µV` | `7/70` (`36.47 µV`, PCC `0.9762`, `71.4%` pass) |

On paired 100-case multi-capture evaluation against `v0.6.0 flagship`, `v0.7.0`
reduced `8×` low-res median RMSE by `−10.52 µV` (`58.32 → 47.80 µV`), crumpled
paper median RMSE by `−5.41 µV` (`71.75 → 66.34 µV`), overall mean RMSE by
`−4.28 µV` (`68.77 → 64.49 µV`), and lifted overall pass rate (`< 100 µV` RMSE,
`PCC > 0.91`, `SNR > 12.5 dB`) by `+4.0 pp` (`61.0% → 65.0%`).

### Synthetic 7-layout evaluation (WaveParse `v0.7.0`)

Median waveform agreement across planar and curved 3D synthetic renders covering
layouts outside the standard `3×4+1r` grid (`CoaT+VGG19` is hardcoded to
`3×4+1r` and does not run on these layouts; `7/7` layouts detected accurately):

| Layout | Surface | `v0.7.0 fast` median RMSE (`r` / SNR) | `v0.7.0 flagship` median RMSE (`r` / SNR) |
| --- | --- | ---: | ---: |
| `standard 6×2` | Planar | `11.31 µV` (`0.9957` / `20.39 dB`) | `10.97 µV` (`0.9961` / `20.83 dB`) |
| `standard 6×2` | Curved 3D | `11.49 µV` (`0.9956` / `20.19 dB`) | `10.86 µV` (`0.9962` / `20.75 dB`) |
| `Cabrera 6×2` | Planar | `11.02 µV` (`0.9958` / `20.31 dB`) | `10.73 µV` (`0.9962` / `20.74 dB`) |
| `Cabrera 6×2` | Curved 3D | `11.11 µV` (`0.9955` / `20.15 dB`) | `10.49 µV` (`0.9960` / `20.71 dB`) |
| `standard 3×4+3r` | Planar | `10.76 µV` (`0.9954` / `20.16 dB`) | `10.35 µV` (`0.9961` / `20.71 dB`) |
| `standard 3×4+3r` | Curved 3D | `11.44 µV` (`0.9953` / `19.83 dB`) | `10.68 µV` (`0.9957` / `20.34 dB`) |
| `standard 12×1` | Planar | `10.90 µV` (`0.9958` / `20.63 dB`) | `10.60 µV` (`0.9960` / `20.80 dB`) |

## Requirements

- CPython **3.12.9** and Node.js **22.22.2** (both are required).
- Apple Silicon macOS (`darwin-arm64`) or Linux x86-64 (`linux-x64`) with
  glibc 2.28 or newer.
- At least **20 GB of free disk space** (preserved during setup and runtime writes).
- Internet access for initial runtime setup (downloads the pinned Python
  environment, the `~344.7 MB` default MIT clean-room weights—or `~559.2 MB`
  with `--quality flagship`—and Apache-2.0 RapidOCR models with SHA-256
  verification). Digitization runs locally.

On Debian/Ubuntu, install `libgl1` and `libglib2.0-0`. `--device auto` is the
default (automatically selects Apple Silicon MPS on `darwin-arm64` when
available, and CPU on `linux-x64`; pass `--device cpu` or `--device mps` to
override). Windows, Linux ARM and packaged CUDA runtimes are not currently
supported.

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
python -m pip install ./ecg_waveparse-0.7.0-py3-none-any.whl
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
npm install ./ecg-waveparse-0.7.0.tgz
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

Python (use `with Digitizer(...) as digitizer:` to keep models warm across
multiple ECGs):

```python
from ecg_waveparse import Digitizer

with Digitizer(workspace_dir="./ecg-results") as digitizer:
    result = digitizer.digitize("./ECG.png")  # device="auto", quality="fast" (or "flagship")
    print(
        result["status"],
        result["waveparse"]["device"],
        result["reliability"]["refuseAutomaticInterpretation"],
        result["reliability"].get("uncertaintyScore01"),
        result["assets"],
    )
```

JavaScript / TypeScript (pass `keepWarm: true` and call `await digitizer.close()`
when digitizing multiple ECGs):

```js
import { Digitizer } from "ecg-waveparse";

const digitizer = new Digitizer({ workspaceDir: "./ecg-results", keepWarm: true });
try {
  const result = await digitizer.digitize("./ECG.png", { quality: "fast" }); // or "flagship"
  console.log(
    result.status,
    result.waveparse.device,
    result.reliability?.refuseAutomaticInterpretation,
    result.reliability?.uncertaintyScore01,
    result.assets,
  );
} finally {
  await digitizer.close();
}
```

See [the API reference](docs/API.md) for asynchronous Python calls, persistent
warm sessions, quality presets, fail-closed clinical refusal fields, progress,
cancellation, retained evidence and recording a human review.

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
python -m pip install ./dist/ecg_waveparse-0.7.0-py3-none-any.whl
```

For a separate JavaScript application, install the archive at
`/absolute/path/to/checkout/dist/ecg-waveparse-0.7.0.tgz`. Then run the setup,
doctor and digitize commands in [Install and run](#install-and-run).
Building packages does not download the inference models. To verify the built packages, run
`WAVEPARSE_PYTHON=python corepack pnpm waveparse:verify`.

Build and package checks run locally. This repository does not include GitHub
Actions workflows; run these checks before submitting source changes.

## Licence

All distributed ECG WaveParse code and its clean-room `v0.7.0` neural model
weights (`WaveParseGridRectifierV5`, `WaveParseGridAlignerV10.1`,
`WaveParseGridFormerV7.2 ConvNeXt-Base`, and optional
`WaveParseGridFormerV7.2 SwinV2-Base`, trained exclusively on `CC0-1.0` /
`CC-BY-4.0` data) are **MIT-licensed** (see [LICENSE](LICENSE)). Runtime
setup separately installs locked third-party Python dependencies (including
`RapidOCR` `3.9.2` and its three SHA-256-pinned ONNX OCR models under
**Apache-2.0**) and downloads the MIT model weights with SHA-256 verification.
No `CC BY-SA` or `CC BY-ND` components or weights are bundled, downloaded, or
required. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset
attributions, backbone notices, and the removal record for earlier releases.
