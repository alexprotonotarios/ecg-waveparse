# Third-party notices

ECGParse code and its clean-room `v0.8.0` neural model weights
(`ECGParseGridRectifierV5`, `ECGParseGridAlignerV10.1`,
`ECGParseGridFormerV7.2 ConvNeXt-Base`, and optional
`ECGParseGridFormerV7.2 SwinV2-Base`) are MIT-licensed (see
[LICENSE](LICENSE)). Releases `v0.1.0`–`v0.7.0` were published under the earlier
package name `ecg-waveparse`; `v0.8.0` renames the project to `ECGParse`
(`ecgparse`) using the identical frozen pure-MIT weights. Third-party dependencies, pretraining backbones, OCR
models, and open training datasets retain their own licences and attribution
terms summarized below.

| Material | Origin / licence / attribution |
| --- | --- |
| ECGParse package, CLI, Python/JS/TS interfaces, runtime setup, orchestration, preprocessing, calibration, gap checks, layout routing, vector PDF extractor, WFDB/JSON export, and paper renderer | Independently authored ECGParse software; **MIT** (`Copyright (c) 2026 Alexandros Protonotarios`). |
| Clean-room ECGParse `v0.8.0` neural model weights (`ecgparse-grid-rectifier-v5-fp16.pt`, `ecgparse-grid-aligner-v101-fp16.pt`, `ecgparse-gridformer-v72-convnext-base-fp16.pt`, and optional `ecgparse-gridformer-v72-swinv2-base-fp16.pt`) | Independently authored ECGParse architectures and fp16 weights; **MIT** (`d0Fraction = 0.0`, `emoryOverlap = 0`). Downloaded separately from this project's GitHub Releases with SHA-256 verification. All four checkpoints are trained strictly on open-license `data_v2`: `347,450` ECG waveform recordings from SPHDB (`CC0-1.0`, `25,339`), PhysioNet `ecg-arrhythmia` 1.0.0 (`CC-BY-4.0`, `40,760`), CPSC 2018 + Extra (`CC-BY-4.0`, `9,994`), CODE-15% (`CC-BY-4.0`, `270,150`, `500 µV/unit`), and SaMi-Trop (`CC-BY-4.0`, `1,207`, `500 µV/unit`); calibrated synthetic paper renders using AmbientCG PBR textures (`CC0-1.0`, `49` textures) and `OFL-1.1` fonts rendered strictly to training pixels (neither bundled); closed-loop MIT `ECGParseGridRectifierV5` and `ECGParseGridAlignerV10.1` residual warp fields; and `3,212` (`3,062` train / `150` val) `CC-BY-4.0` PubMed Central Open Access real ECG images used solely for self-supervised shift-equivariance regularization (not bundled). |
| Encoder pretraining backbones (`torchvision`) | `ConvNeXt-Small` (`ECGParseGridRectifierV5`), `ConvNeXt-Base` (`ECGParseGridFormerV7.2 ConvNeXt-Base`), and `SwinV2-Base` (optional `ECGParseGridFormerV7.2 SwinV2-Base`) ImageNet-1K pretrained encoders from `torchvision` (**BSD-3-Clause**). `ECGParseGridAlignerV10.1` uses a custom scratch-trained GroupNorm architecture with no pretrained third-party backbone. |
| RapidOCR `3.9.2` and pinned ONNX OCR models | Installed into the isolated local runtime environment from the locked requirements file. RapidOCR `3.9.2` is **Apache-2.0**. Its upstream [model licence notice](https://github.com/RapidAI/RapidOCR/blob/4a3070f304467e6d426e78a82afea5cb1181f305/python/MODEL_LICENSES.md) covers all three SHA-256-verified OCR models (`PP-OCRv6_det_small.onnx`, `PP-OCRv6_rec_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`) under **Apache-2.0**, with Baidu / PaddleOCR attribution. Retain those notices if redistributing the OCR models. |
| Locked Python runtime dependencies | Installed separately into the isolated local runtime `.venv` during explicit `ecgparse setup` (not bundled in the npm tarball, Python wheel, or source archive). Original licence and copyright notices remain inside the installed virtual environment. |

## Removed historical components

- **Legacy `Open-ECG-Digitizer` fallback (removed in `v0.5.0`):** Earlier
  releases (`v0.1.0`–`v0.4.0`) downloaded `Ahus-AIM/Open-ECG-Digitizer`
  (commit `97a15087d4abcda843da8c58ee74b1d8f47e6f9a`, `CC BY-SA 4.0`) during
  `setup` and bundled adapted layout/extension modules as a fallback. Starting
  in `v0.5.0`, those files and downloads have been completely removed from the
  ECGParse source distribution, packages, and runtime setup. Historical
  citation for readers referencing earlier versions: Stenhede E, Bjørnstad AM,
  Ranjbar A, *Digitizing Paper ECGs at Scale: An Open-Source Algorithm for
  Clinical Research*, npj Digital Medicine (2026),
  https://doi.org/10.1038/s41746-025-02327-1.
- **Retracted `v0.3.0` weights (removed 2026-12-07):** `v0.3.0`'s
  `ECGParseDualCostVolAlignerV7b` (`bestd0`) and `ECGParseLeadDecoderV2`
  Stage-2 `V2e` (`step2400`) weights were permanently deleted from GitHub on
  2026-12-07 because they included `physionet/ecg-image-database` v2 (`D0`,
  `CC BY-ND 4.0`). Neither dataset nor weight file is shipped, downloaded, or
  required by `v0.8.0`.
