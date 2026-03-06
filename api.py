"""FastAPI backend for Character Part Extractor.

Wraps the CLI pipeline (main.py) with HTTP endpoints so a React frontend
can upload images, trigger processing, poll progress, and download results.
"""

import io
import uuid
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from main import (
    BODY_PART_COLORS,
    _cleanup_small_regions,
    create_psd,
    extract_part,
    find_unique_colors,
    generate_mask,
    group_map_to_mask,
    parse_hex_color,
    remove_background,
)

app = FastAPI(title="Character Part Extractor")

# Pre-compute palette array for fast mask quantization
_PALETTE_COLORS = np.array(
    [[0, 0, 0]] + [list(c) for c in BODY_PART_COLORS.values()],  # black + 6 part colors
    dtype=np.uint8,
)


def _quantize_mask(mask_img: Image.Image) -> Image.Image:
    """Snap every pixel to the nearest BODY_PART_COLOR (or black).

    Canvas anti-aliasing creates blended edge pixels. This maps each pixel
    to the closest colour in the known palette so extraction works correctly.
    """
    arr = np.array(mask_img.convert("RGB"), dtype=np.int32)  # H×W×3
    h, w, _ = arr.shape
    flat = arr.reshape(-1, 3)  # (H*W)×3

    # Euclidean distance to each palette colour → pick nearest
    diffs = flat[:, None, :] - _PALETTE_COLORS[None, :, :]  # (N, 7, 3)
    dists = (diffs ** 2).sum(axis=2)  # (N, 7)
    indices = dists.argmin(axis=1)  # (N,)

    quantized = _PALETTE_COLORS[indices].reshape(h, w, 3).astype(np.uint8)
    return Image.fromarray(quantized, "RGB")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# In-memory job status store
jobs: dict[str, dict] = {}


def _run_pipeline_phase1(
    job_id: str,
    image_path: Path,
    mask_path: Optional[Path],
    remove_bg: bool,
    auto_mask: bool,
    tolerance: int,
    bg_color: tuple,
) -> None:
    """Phase 1: load image, optional bg removal, generate/load mask, then pause."""
    job = jobs[job_id]
    out_dir = RESULTS_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load image
        job["progress"] = 5
        job["step"] = "Loading image"
        image = Image.open(image_path).convert("RGBA")

        # Optional background removal
        if remove_bg:
            job["progress"] = 10
            job["step"] = "Removing background"
            image = remove_background(image)
            nobg_path = out_dir / "nobg.png"
            image.save(nobg_path, "PNG")
            job["files"].append("nobg.png")

        # Generate or load mask
        if auto_mask:
            job["progress"] = 30
            job["step"] = "Generating body-part mask"
            mask, raw_group_map = generate_mask(image)
            mask_save = out_dir / "mask.png"
            mask.save(mask_save, "PNG")
            # Save raw group map for recalculation
            np.save(out_dir / "_raw_group_map.npy", raw_group_map)
            job["files"].append("mask.png")
        else:
            job["progress"] = 30
            job["step"] = "Loading mask"
            mask = Image.open(mask_path).convert("RGB")
            mask_save = out_dir / "mask.png"
            mask.save(mask_save, "PNG")
            if "mask.png" not in job["files"]:
                job["files"].append("mask.png")

        # Save processed image for phase 2 to reload
        processed_path = out_dir / "_processed_image.png"
        image.save(processed_path, "PNG")

        # Always pause here — let the user review/edit the mask
        job["progress"] = 40
        job["step"] = "Mask ready — review and continue"
        job["status"] = "mask_ready"
        job["_params"] = {
            "auto_mask": auto_mask,
            "tolerance": tolerance,
            "bg_color": bg_color,
        }

    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)


def _run_pipeline_phase2(
    job_id: str,
    image: Image.Image,
    mask: Image.Image,
    auto_mask: bool,
    tolerance: int,
    bg_color: tuple,
) -> None:
    """Phase 2: extract parts from mask, create PSD."""
    job = jobs[job_id]
    out_dir = RESULTS_DIR / job_id
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    try:
        width, height = image.size

        # Validate dimensions
        if image.size != mask.size:
            job["status"] = "error"
            job["error"] = (
                f"Image size {image.size} does not match mask size {mask.size}"
            )
            return

        image_array = np.array(image)
        mask_array = np.array(mask)

        # Build color→name mapping
        color_to_name: dict[tuple, str] = {}
        if auto_mask:
            for part_name, color in BODY_PART_COLORS.items():
                color_to_name[color] = part_name

        # Find unique mask colors
        colors = find_unique_colors(mask_array, bg_color)
        if not colors:
            job["status"] = "error"
            job["error"] = "No non-background colors found in mask."
            return

        # Extract parts
        job["step"] = "Extracting parts"
        parts_list: list[tuple[str, Image.Image]] = []
        for i, color in enumerate(colors, 1):
            pct = 50 + int((i / len(colors)) * 35)
            job["progress"] = pct

            part_name = color_to_name.get(color, f"part_{i:03d}")
            part_img = extract_part(image_array, mask_array, color, tolerance=tolerance)

            png_path = parts_dir / f"{part_name}.png"
            part_img.save(png_path, "PNG")
            job["parts"].append(part_name)
            parts_list.append((part_name, part_img))

        # Create PSD
        job["progress"] = 90
        job["step"] = "Creating PSD"
        psd_path = out_dir / "character_layered.psd"
        create_psd(parts_list, width, height, psd_path)
        job["files"].append("character_layered.psd")

        job["progress"] = 100
        job["step"] = "Done"
        job["status"] = "complete"

    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)


@app.post("/api/process")
async def process_image(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    mask: Optional[UploadFile] = File(None),
    remove_bg: bool = Form(True),
    auto_mask: bool = Form(True),
    tolerance: int = Form(0),
    bg_color: str = Form("#000000"),
):
    """Phase 1: remove bg + generate mask, then pause for user review."""
    job_id = str(uuid.uuid4())

    # Save uploaded image
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    image_path = job_dir / image.filename
    image_path.write_bytes(await image.read())

    # Save optional mask
    mask_path = None
    if mask is not None:
        mask_path = job_dir / mask.filename
        mask_path.write_bytes(await mask.read())

    # Validate options
    if not auto_mask and mask_path is None:
        return {"error": "Mask file is required when auto_mask is disabled."}

    try:
        bg = parse_hex_color(bg_color)
    except ValueError as e:
        return {"error": str(e)}

    # Initialise job record
    jobs[job_id] = {
        "status": "processing",
        "progress": 0,
        "step": "Queued",
        "parts": [],
        "files": [],
        "error": None,
    }

    background_tasks.add_task(
        _run_pipeline_phase1,
        job_id,
        image_path,
        mask_path,
        remove_bg,
        auto_mask,
        tolerance,
        bg,
    )

    return {"job_id": job_id, "status": "processing"}


@app.post("/api/recalc-mask/{job_id}")
async def recalc_mask(job_id: str, min_region: int = Form(500)):
    """Re-run cleanup on the raw segmentation with a new min_region threshold."""
    job = jobs.get(job_id)
    if job is None:
        return {"error": "Job not found."}
    if job["status"] != "mask_ready":
        return {"error": "Job is not in mask_ready state."}

    out_dir = RESULTS_DIR / job_id
    raw_path = out_dir / "_raw_group_map.npy"
    if not raw_path.exists():
        return {"error": "No raw group map found (not an auto-mask job)."}

    raw_group_map = np.load(raw_path)
    cleaned = _cleanup_small_regions(raw_group_map, min_pixels=min_region)
    mask = group_map_to_mask(cleaned)
    mask.save(out_dir / "mask.png", "PNG")

    return {"ok": True, "min_region": min_region}


@app.post("/api/fill-unmapped/{job_id}")
async def fill_unmapped(job_id: str):
    """Fill unmasked opaque areas with the nearest mask color.

    Pixels that are black (no mask) but NOT transparent in the original
    image get assigned the nearest body-part color via distance propagation.
    """
    from scipy.ndimage import distance_transform_edt

    job = jobs.get(job_id)
    if job is None:
        return {"error": "Job not found."}
    if job["status"] != "mask_ready":
        return {"error": "Job is not in mask_ready state."}

    out_dir = RESULTS_DIR / job_id
    mask_path = out_dir / "mask.png"
    processed_path = out_dir / "_processed_image.png"

    if not mask_path.exists() or not processed_path.exists():
        return {"error": "Required files not found."}

    # Load current mask and original image alpha
    mask_img = Image.open(mask_path).convert("RGB")
    mask_arr = np.array(mask_img)
    orig = Image.open(processed_path).convert("RGBA")
    alpha = np.array(orig)[:, :, 3]

    # Build group map from current mask colors
    h, w = mask_arr.shape[:2]
    group_map = np.zeros((h, w), dtype=np.int32)
    group_names = list(BODY_PART_COLORS.keys())
    for idx, part_name in enumerate(group_names, start=1):
        color = np.array(BODY_PART_COLORS[part_name], dtype=np.uint8)
        match = np.all(mask_arr == color, axis=2)
        group_map[match] = idx

    # Find pixels to fill: opaque in original (alpha > 10) AND unmasked (group 0)
    opaque = alpha > 10
    unmapped = (group_map == 0) & opaque
    mapped = (group_map > 0)

    if not unmapped.any() or not mapped.any():
        return {"ok": True, "filled": 0}

    # Use distance transform to find nearest mapped pixel for each unmapped pixel
    _, nearest_indices = distance_transform_edt(~mapped, return_distances=True, return_indices=True)

    # Assign unmapped opaque pixels the group of their nearest mapped pixel
    filled_count = 0
    for y in range(h):
        for x in range(w):
            if unmapped[y, x]:
                ny, nx = nearest_indices[0, y, x], nearest_indices[1, y, x]
                group_map[y, x] = group_map[ny, nx]
                filled_count += 1

    # Rebuild mask from updated group map
    new_mask = np.zeros_like(mask_arr)
    for idx, part_name in enumerate(group_names, start=1):
        color = BODY_PART_COLORS[part_name]
        part_mask = (group_map == idx)
        new_mask[part_mask] = color

    Image.fromarray(new_mask, "RGB").save(mask_path, "PNG")
    print(f"[fill-unmapped] filled {filled_count} pixels")

    return {"ok": True, "filled": filled_count}


@app.post("/api/continue/{job_id}")
async def continue_job(
    background_tasks: BackgroundTasks,
    job_id: str,
    mask: Optional[UploadFile] = File(None),
):
    """Phase 2: accept (edited) mask, extract parts, create PSD."""
    job = jobs.get(job_id)
    if job is None:
        return {"error": "Job not found."}
    if job["status"] != "mask_ready":
        return {"error": f"Job is not awaiting mask edit (status: {job['status']})."}

    out_dir = RESULTS_DIR / job_id
    mask_path = out_dir / "mask.png"
    processed_path = out_dir / "_processed_image.png"
    image = Image.open(processed_path).convert("RGBA")

    print(f"[continue] mask uploaded: {mask is not None}")
    if mask is not None:
        # User edited the mask — use the uploaded version
        mask_bytes = await mask.read()
        print(f"[continue] mask bytes: {len(mask_bytes)}")

        # Save raw canvas blob for debugging
        raw_path = out_dir / "mask_raw_from_canvas.png"
        raw_path.write_bytes(mask_bytes)

        raw_mask = Image.open(io.BytesIO(mask_bytes))
        print(f"[continue] raw mask size: {raw_mask.size}, mode: {raw_mask.mode}")

        # Quantize: snap anti-aliased canvas pixels to nearest body-part colour
        clean_mask = _quantize_mask(raw_mask)
        clean_mask.save(mask_path, "PNG")  # overwrite with clean version
        edited_mask = clean_mask.convert("RGBA")
        print(f"[continue] quantized mask size: {edited_mask.size}")
    else:
        # Mask unedited — use the original from disk (no canvas round-trip)
        print("[continue] using original mask from disk")
        edited_mask = Image.open(mask_path).convert("RGBA")

    params = job["_params"]
    job["status"] = "processing"
    job["step"] = "Extracting parts"
    job["progress"] = 45

    background_tasks.add_task(
        _run_pipeline_phase2,
        job_id,
        image,
        edited_mask,
        params["auto_mask"],
        params["tolerance"],
        params["bg_color"],
    )

    return {"job_id": job_id, "status": "processing"}


@app.get("/api/status/{job_id}")
async def job_status(job_id: str):
    """Return current processing status for a job."""
    job = jobs.get(job_id)
    if job is None:
        return {"error": "Job not found."}
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "step": job["step"],
        "parts": job["parts"],
        "files": job["files"],
        "error": job["error"],
    }


@app.get("/api/results/{job_id}/{path:path}")
async def get_result_file(job_id: str, path: str):
    """Download a single result file."""
    file_path = RESULTS_DIR / job_id / path
    if not file_path.exists():
        return {"error": "File not found."}
    return FileResponse(file_path, filename=file_path.name)


@app.get("/api/download-all/{job_id}")
async def download_all(job_id: str):
    """Download all result files as a ZIP archive."""
    job_dir = RESULTS_DIR / job_id
    if not job_dir.exists():
        return {"error": "Job not found."}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in job_dir.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(job_dir))

    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={job_id}.zip"},
    )
