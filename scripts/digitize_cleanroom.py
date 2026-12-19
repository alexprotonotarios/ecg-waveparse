"""Standalone 100% MIT WaveParse Clean-Room ECG Digitizer CLI.

Handles ANY clinical 12-lead ECG input without third-party neural repositories or Kaggle checkpoints:
  1. Native digital vector PDFs -> Pure-Python lossless path extractor (< 0.1 s, ~5 uV RMSE).
  2. Scanned PDFs, flatbed scans, curved/rotated phone photos in ANY layout
     (3x4+1r, 3x4+3r, 6x2, Cabrera 6x2, 12x1) -> WaveParseGridRectifierV5 + GridAlignerV10.1 + GridFormerV7.2 (MIT).

Writes:
  - canonical-uv.csv, segments-500hz.csv, confidence.csv, uncertainty-500hz.csv
  - digitized_ecg.hea + digitized_ecg.dat (PhysioNet WFDB Format-16)
  - downstream-ecg.json (self-contained structured medical JSON)
  - source-overlay.png (untouched source + digitized trace overlay)
  - paper-render.png (clean synthetic ECG paper in any requested layout)
  - metadata.json (calibration, clinical physics self-checks, uncertainty summary)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecg_pipeline.cleanroom.io_utils import (
    DigitizationOutput,
    compute_cleanroom_clinical_quality,
    render_source_overlay,
    write_compact_segments_csv,
    write_leads_csv,
    write_waveparse_uncertainty_csv,
)
from ecg_pipeline.cleanroom.pipeline import (
    PUBLIC_MIT_V07_BILAT_DX_MM,
    PUBLIC_MIT_V07_BILAT_RANGE_MM,
    WaveParseCleanRoomDigitizer,
    resolve_public_mit_weights,
)
from ecg_pipeline.downstream_export import (
    render_any_layout_paper,
    write_downstream_json,
    write_wfdb_record,
)
from ecg_pipeline.pdf_extractor import (
    extract_ecg_from_vector_pdf,
    rasterize_pdf_to_rgb,
)

RUNTIME_INTEGRITY_EXIT_CODE = 78


class RuntimeIntegrityError(RuntimeError):
    """Fail-closed runtime environment or model checksum violation."""


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_runtime_integrity_env(requested_device: str) -> None:
    """In-process runtime integrity verification invoked by packaged runner fast-preflight.

    Verifies exact CPython version, non-interactive matplotlib backend, MPS availability when
    explicitly requested, and SHA-256 of pinned RapidOCR ONNX models. Clean-room .pt weights
    are SHA-256-verified on the exact read bytes inside `_load_cleanroom_checkpoint`.
    """
    if os.environ.get("WAVEPARSE_VERIFY_RUNTIME_ENV") != "1":
        return

    expected_py = os.environ.get("WAVEPARSE_EXPECTED_PYTHON", "").strip()
    if expected_py:
        if platform.python_implementation() != "CPython":
            raise RuntimeIntegrityError("CPython is required.")
        if platform.python_version() != expected_py:
            raise RuntimeIntegrityError(
                f"CPython {expected_py} required; found {platform.python_version()}."
            )

    if "matplotlib.backends._macosx" in sys.modules:
        raise RuntimeIntegrityError("GUI plotting backend loaded in local runtime.")

    if requested_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeIntegrityError("MPS is unavailable.")

    ocr_raw = os.environ.get("WAVEPARSE_OCR_MODELS_JSON", "").strip()
    if ocr_raw:
        try:
            ocr_models = json.loads(ocr_raw)
        except Exception as exc:
            raise RuntimeIntegrityError(f"Invalid WAVEPARSE_OCR_MODELS_JSON: {exc}") from exc
        if not isinstance(ocr_models, list):
            raise RuntimeIntegrityError("WAVEPARSE_OCR_MODELS_JSON must be a JSON array.")
        try:
            import onnxruntime as ort
            ort.disable_telemetry_events()
        except Exception:
            pass
        try:
            import rapidocr
        except Exception as exc:
            raise RuntimeIntegrityError(f"RapidOCR unavailable: {exc}") from exc
        rapidocr_root = Path(rapidocr.__file__).parent
        for model in ocr_models:
            rel = str(model.get("path", "")).removeprefix("rapidocr/")
            expected_hash = str(model.get("sha256", ""))
            file = rapidocr_root / rel
            if not file.is_file() or file.is_symlink() or _sha256_file(file) != expected_hash:
                raise RuntimeIntegrityError(f"OCR model integrity mismatch: {model.get('path')}")


def _build_digitizer(args: argparse.Namespace) -> WaveParseCleanRoomDigitizer:
    explicit_any = any(
        (args.rectifier_weights, args.decoder_weights, args.secondary_decoder_weights, args.crop_aligner_weights)
    )
    resolved_quality = args.quality
    if resolved_quality is None and not explicit_any:
        try:
            resolve_public_mit_weights("fast")
            resolved_quality = "fast"
        except FileNotFoundError:
            resolved_quality = None

    dec_flip = None if args.decoder_flip_tta == "auto" else (args.decoder_flip_tta == "true")
    sec_flip = None if args.secondary_decoder_flip_tta == "auto" else (args.secondary_decoder_flip_tta == "true")
    align_path = Path(args.crop_aligner_weights) if args.crop_aligner_weights else None
    bilat_dx = args.aligner_bilat_dx_mm
    if bilat_dx is None:
        if resolved_quality in ("fast", "flagship") or (
            align_path is not None and ("v10" in align_path.name.lower() or "v9" in align_path.name.lower())
        ):
            bilat_dx = PUBLIC_MIT_V07_BILAT_DX_MM
        else:
            bilat_dx = 0.0

    try:
        return WaveParseCleanRoomDigitizer(
            rectifier_weights=Path(args.rectifier_weights) if args.rectifier_weights else None,
            decoder_weights=Path(args.decoder_weights) if args.decoder_weights else None,
            secondary_decoder_weights=Path(args.secondary_decoder_weights) if args.secondary_decoder_weights else None,
            crop_aligner_weights=align_path,
            fullrow_timing_weights=Path(args.fullrow_timing_weights) if args.fullrow_timing_weights else None,
            aligner_bilat_dx_mm=float(bilat_dx),
            aligner_bilat_range_mm=float(args.aligner_bilat_range_mm),
            decoder_use_flip_tta=dec_flip,
            secondary_decoder_use_flip_tta=sec_flip,
            quality=resolved_quality,
            device=args.device,
        )
    except RuntimeError as exc:
        msg = str(exc)
        if any(
            marker in msg
            for marker in (
                "integrity mismatch",
                "Unregistered clean-room MIT model",
                "symlink refused",
                "WAVEPARSE_VERIFY_WEIGHTS_JSON",
            )
        ):
            raise RuntimeIntegrityError(msg) from exc
        raise


def _digitize_single(
    in_path: Path,
    out_dir: Path,
    *,
    get_digitizer: Callable[[], WaveParseCleanRoomDigitizer],
    render_layout: str = "3x4_r1",
    paper_speed_mm_s: float | None = None,
    gain_mm_mv: float | None = None,
    export_wfdb: bool = False,
    export_json: bool = False,
) -> dict[str, Any]:
    in_path = in_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Path 1: Native lossless vector PDF (< 0.1 s, ~5 uV RMSE, zero neural inference needed!)
    if in_path.suffix.lower() == ".pdf":
        vec = extract_ecg_from_vector_pdf(in_path)
        if vec is not None:
            vec_dig = DigitizationOutput(
                leads_uv=vec.leads_uv,
                short_ii_uv=vec.short_ii_uv,
                confidence=vec.confidence,
                orig_xy_by_segment={},
                elapsed_seconds=time.monotonic() - t0,
                metadata={"decoder": "waveparse_vector_pdf_lossless", "license": "MIT", "device": "cpu"},
            )
            write_leads_csv(out_dir / "canonical-uv.csv", vec.leads_uv, sample_rate_hz=vec.sample_rate_hz)
            write_leads_csv(out_dir / "confidence.csv", vec.confidence, sample_rate_hz=vec.sample_rate_hz)
            write_compact_segments_csv(vec_dig, out_dir / "segments-500hz.csv", sample_rate_hz=vec.sample_rate_hz)
            unc_stats = write_waveparse_uncertainty_csv(vec_dig, out_dir / "uncertainty-500hz.csv", sample_rate_hz=vec.sample_rate_hz)
            render_any_layout_paper(
                vec.leads_uv,
                out_dir / "paper-render.png",
                layout=render_layout,
                sample_rate_hz=vec.sample_rate_hz,
                paper_speed_mm_s=vec.paper_speed_mm_s,
                gain_mm_mv=vec.gain_mm_mv,
                short_ii_uv=vec.short_ii_uv,
                title=f"{in_path.name} (WaveParse Lossless Vector PDF -> {render_layout})",
            )
            try:
                pdf_rgb = rasterize_pdf_to_rgb(in_path, dpi=150)
                cv2.imwrite(str(out_dir / "source-overlay.png"), cv2.cvtColor(pdf_rgb, cv2.COLOR_RGB2BGR))
                src_hw = [int(pdf_rgb.shape[0]), int(pdf_rgb.shape[1])]
            except Exception:
                shutil.copy2(out_dir / "paper-render.png", out_dir / "source-overlay.png")
                src_hw = [2550, 3300]

            cq = compute_cleanroom_clinical_quality(
                vec_dig, layout=vec.layout, was_dewarped=False, phase_pixels=0, sample_rate_hz=vec.sample_rate_hz
            )
            cal_dict = {
                "paperSpeedMmPerSecond": vec.paper_speed_mm_s,
                "gainMmPerMv": vec.gain_mm_mv,
                "effectiveSampleRateHz": vec.sample_rate_hz,
                "calibrationSource": "vector_pdf_native",
                "confidence": 1.0,
                "conflict": False,
                "warnings": [],
            }
            if export_wfdb:
                write_wfdb_record(vec.leads_uv, out_dir, record_name="digitized_ecg", sample_rate_hz=vec.sample_rate_hz)
            if export_json:
                write_downstream_json(
                    vec.leads_uv,
                    vec.confidence,
                    out_dir / "downstream-ecg.json",
                    sample_rate_hz=vec.sample_rate_hz,
                    source_layout=vec.layout,
                    engine="WaveParse-Vector-PDF-MIT",
                    calibration=cal_dict,
                    clinical_quality=cq,
                    short_ii_uv=vec.short_ii_uv,
                )
            meta = {
                "engine": "waveparse_vector_pdf_lossless",
                "license": "MIT",
                "layout": vec.layout,
                "inputImage": str(in_path),
                "inputShapeHW": src_hw,
                "calibration": cal_dict,
                "decoder": vec_dig.metadata,
                "clinicalQuality": cq,
                "uncertaintySummary": unc_stats,
                "totalSeconds": round(time.monotonic() - t0, 3),
            }
            (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            return meta

        # Scanned raster PDF -> render at 300 DPI for neural clean-room pipeline
        rgb = rasterize_pdf_to_rgb(in_path, dpi=300)
    else:
        bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read ECG image: {in_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Path 2: 100% MIT Clean-Room Neural Pipeline (any layout, flatbed or curved phone photo)
    cr = get_digitizer()
    rect_r, det, dig = cr.digitize(
        rgb,
        paper_speed_mm_s=paper_speed_mm_s,
        gain_mm_mv=gain_mm_mv,
        auto_calibrate=True,
    )
    speed = float(dig.metadata.get("paperSpeedMmPerSecond", 25.0))
    gain = float(dig.metadata.get("gainMmPerMv", 10.0))
    eff_fs = float(dig.metadata.get("effectiveSampleRateHz", 500.0 * (speed / 25.0)))

    write_leads_csv(out_dir / "canonical-uv.csv", dig.leads_uv, sample_rate_hz=eff_fs)
    write_leads_csv(out_dir / "confidence.csv", dig.confidence, sample_rate_hz=eff_fs)
    write_compact_segments_csv(dig, out_dir / "segments-500hz.csv", sample_rate_hz=eff_fs)
    unc_stats = write_waveparse_uncertainty_csv(dig, out_dir / "uncertainty-500hz.csv", sample_rate_hz=eff_fs)
    render_source_overlay(rgb, dig, out_dir / "source-overlay.png")
    render_any_layout_paper(
        dig.leads_uv,
        out_dir / "paper-render.png",
        layout=render_layout,
        sample_rate_hz=eff_fs,
        paper_speed_mm_s=speed,
        gain_mm_mv=gain,
        short_ii_uv=dig.short_ii_uv,
        title=f"{in_path.name} (WaveParse Clean-Room MIT {det.layout_name} -> {render_layout})",
    )
    cal_dict = dict(dig.metadata.get("calibration") or {})
    cal_dict.setdefault("paperSpeedMmPerSecond", speed)
    cal_dict.setdefault("gainMmPerMv", gain)
    cal_dict.setdefault("effectiveSampleRateHz", eff_fs)
    cal_dict["pxPerMmX"] = round(det.px_per_mm_x, 4)
    cal_dict["pxPerMmY"] = round(det.px_per_mm_y, 4)
    cq = compute_cleanroom_clinical_quality(
        dig,
        layout=det.layout_name,
        was_dewarped=bool(rect_r and rect_r.was_dewarped),
        phase_pixels=rect_r.intersections_meshed if rect_r else 0,
        sample_rate_hz=eff_fs,
        calibration=cal_dict,
    )
    if export_wfdb:
        write_wfdb_record(dig.leads_uv, out_dir, record_name="digitized_ecg", sample_rate_hz=eff_fs)
    if export_json:
        write_downstream_json(
            dig.leads_uv,
            dig.confidence,
            out_dir / "downstream-ecg.json",
            sample_rate_hz=eff_fs,
            source_layout=det.layout_name,
            engine="WaveParse-CleanRoom-MIT-v1",
            calibration=cal_dict,
            clinical_quality=cq,
            short_ii_uv=dig.short_ii_uv,
        )
    decoder_meta = dict(dig.metadata)
    decoder_meta.setdefault("device", str(cr.decoder.device.type))
    meta = {
        "engine": "waveparse_cleanroom_mit_v1",
        "license": "MIT",
        "quality": cr.quality_preset,
        "layout": det.layout_name,
        "isCabrera": det.is_cabrera,
        "inputImage": str(in_path),
        "inputShapeHW": [int(rgb.shape[0]), int(rgb.shape[1])],
        "calibration": cal_dict,
        "decoder": decoder_meta,
        "clinicalQuality": cq,
        "uncertaintySummary": unc_stats,
        "rectSeconds": round(rect_r.elapsed_seconds, 2) if rect_r else 0.0,
        "decodeSeconds": round(dig.elapsed_seconds, 2),
        "totalSeconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _run_worker_stdio(args: argparse.Namespace) -> None:
    """Persistent warm worker reading newline-delimited JSON jobs on stdin."""
    proto_out = sys.stdout
    emit = lambda obj: (proto_out.write(json.dumps(obj) + "\n"), proto_out.flush())

    with contextlib.redirect_stdout(sys.stderr):
        try:
            _verify_runtime_integrity_env(args.device)
            cr = _build_digitizer(args)
        except RuntimeIntegrityError as exc:
            print(f"WAVEPARSE_RUNTIME_INTEGRITY_ERROR: {exc}", file=sys.stderr, flush=True)
            emit({"type": "fatal", "code": "runtime_unavailable", "error": str(exc)})
            sys.exit(RUNTIME_INTEGRITY_EXIT_CODE)
        except Exception as exc:
            emit({"type": "fatal", "code": "execution_error", "error": str(exc)})
            sys.exit(1)

    emit({"type": "ready", "device": str(cr.decoder.device.type), "quality": cr.quality_preset})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            emit({"type": "error", "id": None, "error": f"Invalid worker request JSON: {exc}"})
            continue

        req_type = req.get("type")
        req_id = req.get("id")
        if req_type == "shutdown":
            emit({"type": "bye", "id": req_id})
            return
        if req_type != "digitize":
            emit({"type": "error", "id": req_id, "error": f"Unknown worker command: {req_type}"})
            continue

        try:
            with contextlib.redirect_stdout(sys.stderr):
                meta = _digitize_single(
                    Path(req["input"]),
                    Path(req["outDir"]),
                    get_digitizer=lambda: cr,
                    render_layout=str(req.get("renderLayout", args.render_layout)),
                    paper_speed_mm_s=req.get("paperSpeedMmS", args.paper_speed_mm_s),
                    gain_mm_mv=req.get("gainMmMv", args.gain_mm_mv),
                    export_wfdb=bool(req.get("exportWfdb", args.export_wfdb)),
                    export_json=bool(req.get("exportJson", args.export_json)),
                )
                if cr.decoder.device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                elif cr.decoder.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            emit({"type": "ok", "id": req_id, "meta": meta})
        except Exception as exc:
            emit({"type": "error", "id": req_id, "error": str(exc)})


def main() -> None:
    ap = argparse.ArgumentParser(description="WaveParse Clean-Room MIT 12-lead ECG digitizer.")
    ap.add_argument("input", nargs="?", default=None, help="Path to untouched ECG image (PNG/JPEG/WebP/TIFF) or PDF.")
    ap.add_argument("--out-dir", default=None, help="Output directory for digitized exports.")
    ap.add_argument("--worker-stdio", action="store_true", help="Run persistent warm JSON-lines worker on stdin/stdout.")
    ap.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, cuda.")
    ap.add_argument(
        "--quality",
        choices=["fast", "flagship"],
        default=None,
        help=(
            "Optional v0.7.0 pure-MIT preset: 'fast' (default solo: RectV5 + GridAlignerV10.1 + "
            "GFv7.2 ConvNeXt-Base, ~329 MiB) or 'flagship' (dual-backbone ensemble adding GFv7.2 "
            "SwinV2-Base, +205 MiB, for dual-backbone selective-QA disagreement)."
        ),
    )
    ap.add_argument("--rectifier-weights", default=None, help="Optional explicit path to rectifier .pt.")
    ap.add_argument(
        "--decoder-weights",
        default=None,
        help="Optional explicit path to primary lead decoder .pt (overrides preset resolution).",
    )
    ap.add_argument(
        "--secondary-decoder-weights",
        default=None,
        help="Optional explicit path to secondary lead decoder .pt for 2-backbone ensemble (e.g. GFv7.2 SwinV2-Base).",
    )
    ap.add_argument(
        "--crop-aligner-weights",
        default=None,
        help="Optional explicit path to crop/page timing aligner .pt (overrides preset resolution).",
    )
    ap.add_argument(
        "--aligner-bilat-dx-mm",
        type=float,
        default=None,
        help="Post-aligner 1D bilateral horizontal smoothing sigma in mm (defaults to 2.8 for V9/V10 aligners, 0.0 otherwise).",
    )
    ap.add_argument(
        "--aligner-bilat-range-mm",
        type=float,
        default=PUBLIC_MIT_V07_BILAT_RANGE_MM,
        help="Post-aligner 1D bilateral range sigma in mm (default 0.08).",
    )
    ap.add_argument(
        "--decoder-flip-tta",
        choices=["auto", "true", "false"],
        default="auto",
        help="Horizontal flip-TTA override for primary decoder.",
    )
    ap.add_argument(
        "--secondary-decoder-flip-tta",
        choices=["auto", "true", "false"],
        default="auto",
        help="Horizontal flip-TTA override for secondary decoder.",
    )
    ap.add_argument("--fullrow-timing-weights", default=None, help="Optional explicit path to full-row timing .pt.")
    ap.add_argument("--paper-speed-mm-s", type=float, default=None, help="Override paper speed (e.g. 25 or 50); auto-detected if omitted.")
    ap.add_argument("--gain-mm-mv", type=float, default=None, help="Override voltage gain (e.g. 5, 10, or 20); auto-detected if omitted.")
    ap.add_argument(
        "--render-layout",
        choices=["3x4_r1", "6x2", "12x1", "cabrera"],
        default="3x4_r1",
        help="Target layout for clean ECG-paper render.",
    )
    ap.add_argument("--export-wfdb", action="store_true", help="Write PhysioNet WFDB (.hea + .dat).")
    ap.add_argument("--export-json", action="store_true", help="Write structured downstream-ecg.json.")
    args = ap.parse_args()

    if args.worker_stdio:
        _run_worker_stdio(args)
        return

    if not args.input or not args.out_dir:
        ap.error("input and --out-dir are required unless --worker-stdio is set.")

    try:
        _verify_runtime_integrity_env(args.device)
        cached_cr: list[WaveParseCleanRoomDigitizer] = []

        def _get_cr() -> WaveParseCleanRoomDigitizer:
            if not cached_cr:
                cached_cr.append(_build_digitizer(args))
            return cached_cr[0]

        meta = _digitize_single(
            Path(args.input),
            Path(args.out_dir),
            get_digitizer=_get_cr,
            render_layout=args.render_layout,
            paper_speed_mm_s=args.paper_speed_mm_s,
            gain_mm_mv=args.gain_mm_mv,
            export_wfdb=args.export_wfdb,
            export_json=args.export_json,
        )
    except RuntimeIntegrityError as exc:
        print(f"WAVEPARSE_RUNTIME_INTEGRITY_ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(RUNTIME_INTEGRITY_EXIT_CODE)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
