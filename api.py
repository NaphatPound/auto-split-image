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
    allow_origins=["*"],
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
    full_image_path: Optional[Path],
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
        # Load base image (used for mask generation)
        job["progress"] = 5
        job["step"] = "Loading image"
        image = Image.open(image_path).convert("RGBA")

        # Load full complete image if provided (used for extraction)
        full_image = None
        if full_image_path is not None:
            full_image = Image.open(full_image_path).convert("RGBA")

        # Optional background removal
        if remove_bg:
            job["progress"] = 10
            job["step"] = "Removing background"
            image = remove_background(image)
            nobg_path = out_dir / "nobg.png"
            image.save(nobg_path, "PNG")
            job["files"].append("nobg.png")

            if full_image is not None:
                job["step"] = "Removing background (full image)"
                full_image = remove_background(full_image)
                full_nobg_path = out_dir / "full_nobg.png"
                full_image.save(full_nobg_path, "PNG")
                job["files"].append("full_nobg.png")

        # Generate or load mask (always from base image)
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
        # If full_image provided, use it for extraction; otherwise use base image
        processed_path = out_dir / "_processed_image.png"
        extract_image = full_image if full_image is not None else image
        extract_image.save(processed_path, "PNG")

        # Also save the base image separately (for mask editor background)
        base_path = out_dir / "_base_image.png"
        image.save(base_path, "PNG")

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

        # Resize mask if dimensions don't match (e.g. base image != full image)
        if image.size != mask.size:
            mask = mask.resize(image.size, Image.NEAREST)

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
    full_image: Optional[UploadFile] = File(None),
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

    # Save optional full complete image
    full_image_path = None
    if full_image is not None:
        full_image_path = job_dir / full_image.filename
        full_image_path.write_bytes(await full_image.read())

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
        full_image_path,
        remove_bg,
        auto_mask,
        tolerance,
        bg,
    )

    return {"job_id": job_id, "status": "processing"}


@app.post("/api/recalc-mask/{job_id}")
async def recalc_mask(job_id: str, min_region: int = Form(500)):
    """Re-run cleanup on the raw segmentation with a new min_region threshold."""
    out_dir = RESULTS_DIR / job_id
    raw_path = out_dir / "_raw_group_map.npy"
    if not raw_path.exists():
        return {"error": "No raw group map found (not an auto-mask job)."}

    raw_group_map = np.load(raw_path)
    cleaned = _cleanup_small_regions(raw_group_map, min_pixels=min_region)
    mask = group_map_to_mask(cleaned)
    mask.save(out_dir / "mask.png", "PNG")

    return {"ok": True, "min_region": min_region}


def _mask_to_group_map(mask_arr: np.ndarray) -> np.ndarray:
    """Convert an RGB mask array to a group id map."""
    h, w = mask_arr.shape[:2]
    group_map = np.zeros((h, w), dtype=np.int32)
    for idx, part_name in enumerate(BODY_PART_COLORS.keys(), start=1):
        color = np.array(BODY_PART_COLORS[part_name], dtype=np.uint8)
        group_map[np.all(mask_arr == color, axis=2)] = idx
    return group_map


def _fill_unmapped_pixels(group_map: np.ndarray, alpha: np.ndarray) -> int:
    """Fill unmasked opaque pixels with nearest mapped color. Returns fill count."""
    from scipy.ndimage import distance_transform_edt

    opaque = alpha > 10
    unmapped = (group_map == 0) & opaque
    mapped = (group_map > 0)

    if not unmapped.any() or not mapped.any():
        return 0

    _, nearest_indices = distance_transform_edt(
        ~mapped, return_distances=True, return_indices=True
    )

    fill_count = 0
    ys, xs = np.where(unmapped)
    for y, x in zip(ys, xs):
        ny, nx = nearest_indices[0, y, x], nearest_indices[1, y, x]
        group_map[y, x] = group_map[ny, nx]
        fill_count += 1

    return fill_count


def _group_map_to_mask_array(group_map: np.ndarray, h: int, w: int) -> np.ndarray:
    """Convert group map to RGB mask array."""
    mask_arr = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, part_name in enumerate(BODY_PART_COLORS.keys(), start=1):
        color = BODY_PART_COLORS[part_name]
        mask_arr[group_map == idx] = color
    return mask_arr


@app.post("/api/recalc-from-edit/{job_id}")
async def recalc_from_edit(
    job_id: str,
    mask: Optional[UploadFile] = File(None),
    min_region: int = Form(500),
    fill_gaps: bool = Form(True),
):
    """Recalc using the user-edited mask as base.

    1. Take the edited mask (from canvas) or current mask on disk
    2. Quantize canvas colors to palette
    3. Cleanup small regions (< min_region)
    4. Fill unmapped opaque areas with nearest color
    """
    import traceback as _tb
    try:
        out_dir = RESULTS_DIR / job_id
        mask_path = out_dir / "mask.png"
        base_img_path = out_dir / "_base_image.png"

        if not mask_path.exists() and mask is None:
            return {"error": "No mask found on disk and none uploaded."}

        # Load edited mask from canvas or from disk
        if mask is not None:
            mask_bytes = await mask.read()
            raw_mask = Image.open(io.BytesIO(mask_bytes))
            base_mask = _quantize_mask(raw_mask)
        else:
            base_mask = Image.open(mask_path).convert("RGB")

        mask_arr = np.array(base_mask)
        h, w = mask_arr.shape[:2]

        # Convert to group map
        group_map = _mask_to_group_map(mask_arr)

        # Cleanup small regions
        group_map = _cleanup_small_regions(group_map, min_pixels=min_region)

        # Fill unmapped opaque areas (use base image alpha, not full image)
        filled = 0
        if fill_gaps and base_img_path.exists():
            alpha = np.array(Image.open(base_img_path).convert("RGBA"))[:, :, 3]
            filled = _fill_unmapped_pixels(group_map, alpha)

        # Save result
        new_mask = _group_map_to_mask_array(group_map, h, w)
        Image.fromarray(new_mask, "RGB").save(mask_path, "PNG")

        print(f"[recalc-from-edit] min_region={min_region}, filled={filled}")
        return {"ok": True, "min_region": min_region, "filled": filled}
    except Exception as exc:
        _tb.print_exc()
        return {"error": str(exc)}


@app.post("/api/color-propagate/{job_id}")
async def color_propagate(
    job_id: str,
    tolerance: int = Form(30),
    mask: Optional[UploadFile] = File(None),
):
    """Group opaque pixels by base-image color similarity + spatial connectivity.

    Same color (within tolerance) AND connected/nearby pixels → same mask group.
    Each connected region of similar color gets assigned a unique body-part color.
    """
    import traceback as _tb
    try:
        return await _color_propagate_impl(job_id, tolerance, mask)
    except Exception as exc:
        _tb.print_exc()
        return {"error": str(exc)}


async def _color_propagate_impl(job_id, tolerance, mask):
    """Quantize base-image colors into buckets, then label connected components.

    1. Each pixel's RGB is quantized by dividing by `tolerance` (bucket size).
       Pixels with the same bucket = same color.
    2. Connected components of same-bucket opaque pixels form regions.
    3. Each region is assigned the body-part color from the current mask that
       covers the majority of its pixels. Unmatched regions cycle through colors.
    """
    import io as _io

    out_dir = RESULTS_DIR / job_id
    mask_path = out_dir / "mask.png"
    base_img_path = out_dir / "_base_image.png"

    if not base_img_path.exists():
        return {"error": "Required files not found."}

    # Load current mask as guide for assigning part colors
    if mask is not None:
        mask_bytes = await mask.read()
        current_mask = _quantize_mask(Image.open(_io.BytesIO(mask_bytes)))
    elif mask_path.exists():
        current_mask = Image.open(mask_path).convert("RGB")
    else:
        current_mask = None

    cur_group_map = None
    if current_mask is not None:
        cur_group_map = _mask_to_group_map(np.array(current_mask))

    base_arr = np.array(Image.open(base_img_path).convert("RGBA"))
    base_rgb = base_arr[:, :, :3]
    base_alpha = base_arr[:, :, 3]
    h, w = base_rgb.shape[:2]

    opaque = base_alpha > 10
    if not opaque.any():
        return {"ok": True, "changed": 0, "groups": 0}

    # Step 1: Quantize each pixel's color into a bucket
    # tolerance acts as bucket size: RGB(120,45,200) with tol=20 → bucket(6,2,10)
    bucket_size = max(tolerance, 1)
    buckets = (base_rgb.astype(np.int32) // bucket_size)  # (h, w, 3)

    # Encode bucket as single int for fast comparison: r*K*K + g*K + b
    K = (256 // bucket_size) + 1
    bucket_id = buckets[:, :, 0] * K * K + buckets[:, :, 1] * K + buckets[:, :, 2]

    # Step 2: Find connected components of same-bucket opaque pixels
    # Two adjacent pixels connect only if same bucket AND both opaque
    # Use scipy.ndimage.label with a custom check via pre-masked array

    # Create a unique ID per bucket, but set transparent pixels to -1
    pixel_id = np.where(opaque, bucket_id, -1)

    # Build binary masks: horizontal and vertical same-bucket adjacency
    same_h = (pixel_id[:, :-1] == pixel_id[:, 1:]) & (pixel_id[:, :-1] >= 0)
    same_v = (pixel_id[:-1, :] == pixel_id[1:, :]) & (pixel_id[:-1, :] >= 0)

    # BFS with same-bucket constraint (not tolerance-based adjacency)
    from collections import deque
    label_map = np.zeros((h, w), dtype=np.int32)
    visited = np.zeros((h, w), dtype=bool)
    current_label = 0

    for sy in range(h):
        for sx in range(w):
            if visited[sy, sx] or not opaque[sy, sx]:
                continue
            current_label += 1
            queue = deque([(sy, sx)])
            visited[sy, sx] = True
            label_map[sy, sx] = current_label

            while queue:
                y, x = queue.popleft()
                # Right
                if x + 1 < w and not visited[y, x + 1] and same_h[y, x]:
                    visited[y, x + 1] = True
                    label_map[y, x + 1] = current_label
                    queue.append((y, x + 1))
                # Left
                if x - 1 >= 0 and not visited[y, x - 1] and same_h[y, x - 1]:
                    visited[y, x - 1] = True
                    label_map[y, x - 1] = current_label
                    queue.append((y, x - 1))
                # Down
                if y + 1 < h and not visited[y + 1, x] and same_v[y, x]:
                    visited[y + 1, x] = True
                    label_map[y + 1, x] = current_label
                    queue.append((y + 1, x))
                # Up
                if y - 1 >= 0 and not visited[y - 1, x] and same_v[y - 1, x]:
                    visited[y - 1, x] = True
                    label_map[y - 1, x] = current_label
                    queue.append((y - 1, x))

    n_groups = current_label
    print(f"[color-propagate] Found {n_groups} connected color regions (bucket_size={bucket_size})")

    # Step 3: Assign each region a body-part color based on current mask
    # For each connected region, find which mask color covers most of its pixels.
    # Regions with no mask coverage get a cycling fallback color.
    part_names = list(BODY_PART_COLORS.keys())
    n_parts = len(part_names)

    group_sizes = np.bincount(label_map.ravel(), minlength=n_groups + 1)
    sorted_labels = sorted(range(1, n_groups + 1), key=lambda g: -group_sizes[g])

    group_to_gid = {}
    fallback_idx = 0

    for lbl in sorted_labels:
        if group_sizes[lbl] == 0:
            continue

        assigned_gid = None

        # Check current mask: which body part covers most pixels in this region?
        if cur_group_map is not None:
            region_mask = (label_map == lbl)
            mask_vals = cur_group_map[region_mask]
            # Count votes per body part (ignore 0 = background)
            counts = np.bincount(mask_vals, minlength=n_parts + 1)
            counts[0] = 0  # don't count background
            if counts.max() > 0:
                assigned_gid = int(counts.argmax())

        if assigned_gid is None or assigned_gid == 0:
            # Fallback: cycle through colors for unmatched regions
            assigned_gid = (fallback_idx % n_parts) + 1
            fallback_idx += 1

        group_to_gid[lbl] = assigned_gid

    group_map = np.zeros((h, w), dtype=np.int32)
    for lbl, gid in group_to_gid.items():
        group_map[label_map == lbl] = gid

    new_mask = _group_map_to_mask_array(group_map, h, w)
    Image.fromarray(new_mask, "RGB").save(mask_path, "PNG")

    matched = sum(1 for lbl in sorted_labels if group_sizes[lbl] > 0) - fallback_idx
    print(f"[color-propagate] {n_groups} regions: {matched} matched from mask, {fallback_idx} fallback")
    return {"ok": True, "changed": int(opaque.sum()), "groups": n_groups, "matched": matched}


@app.post("/api/fill-unmapped/{job_id}")
async def fill_unmapped(job_id: str):
    """Fill unmasked opaque areas with the nearest mask color."""
    out_dir = RESULTS_DIR / job_id
    mask_path = out_dir / "mask.png"
    base_img_path = out_dir / "_base_image.png"

    if not mask_path.exists() or not base_img_path.exists():
        return {"error": "Required files not found."}

    mask_arr = np.array(Image.open(mask_path).convert("RGB"))
    alpha = np.array(Image.open(base_img_path).convert("RGBA"))[:, :, 3]
    h, w = mask_arr.shape[:2]

    group_map = _mask_to_group_map(mask_arr)
    filled_count = _fill_unmapped_pixels(group_map, alpha)

    new_mask = _group_map_to_mask_array(group_map, h, w)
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
