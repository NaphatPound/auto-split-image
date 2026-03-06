#!/usr/bin/env python3
"""Character Part Extraction From Segmentation Mask.

Extracts individual parts from a character image using a color-coded
segmentation mask. Outputs transparent PNGs per part and a layered PSD.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def remove_background(image: Image.Image) -> Image.Image:
    """Remove background from image using rembg, returning RGBA with transparent bg."""
    from rembg import remove

    return remove(image)


# Body-part groups from the SegFormer human parsing model (mattmdjaga/segformer_b2_clothes)
# Model labels: 0:Background, 1:Hat, 2:Hair, 3:Sunglasses, 4:Upper-clothes,
# 5:Skirt, 6:Pants, 7:Dress, 8:Belt, 9:Left-shoe, 10:Right-shoe,
# 11:Face, 12:Left-leg, 13:Right-leg, 14:Left-arm, 15:Right-arm, 16:Bag, 17:Scarf
BODY_PART_GROUPS = {
    "head":      [1, 2, 3, 11],            # Hat, Hair, Sunglasses, Face
    "body":      [4, 7, 8, 17],            # Upper-clothes, Dress, Belt, Scarf
    "left_arm":  [14],                     # Left-arm
    "right_arm": [15],                     # Right-arm
    "left_leg":  [5, 6, 9, 12],           # Skirt, Pants, Left-shoe, Left-leg
    "right_leg": [10, 13],                # Right-shoe, Right-leg
}

BODY_PART_COLORS = {
    "head":      (229, 22, 22),    # Red
    "body":      (22, 105, 229),   # Blue
    "left_arm":  (22, 229, 105),   # Green
    "right_arm": (229, 229, 22),   # Yellow
    "left_leg":  (229, 22, 229),   # Magenta
    "right_leg": (22, 229, 229),   # Cyan
}


def _cleanup_small_regions(group_map: np.ndarray, min_pixels: int = 100) -> np.ndarray:
    """Reassign small connected regions using spatial awareness.

    Small regions are merged into the most spatially appropriate larger
    neighbor based on vertical position:
      - top of image    → prefer head
      - middle of image → prefer body, arms
      - bottom of image → prefer legs

    Group ids: 0=bg, 1=head, 2=body, 3=left_arm, 4=right_arm,
               5=left_leg, 6=right_leg
    """
    from scipy import ndimage

    h = group_map.shape[0]

    # Expected vertical center (0=top, 1=bottom) for each group.
    # Used to score spatial compatibility.
    GROUP_Y_CENTER = {
        1: 0.15,   # head      → top
        2: 0.40,   # body      → upper-mid
        3: 0.40,   # left_arm  → upper-mid
        4: 0.40,   # right_arm → upper-mid
        5: 0.75,   # left_leg  → bottom
        6: 0.75,   # right_leg → bottom
    }
    # How spread out the preference is (lower = stricter)
    GROUP_Y_SPREAD = {
        1: 0.25,
        2: 0.30,
        3: 0.35,
        4: 0.35,
        5: 0.30,
        6: 0.30,
    }

    def spatial_weight(gid: int, y_ratio: float) -> float:
        """Gaussian-like weight: how well does gid fit at this Y position."""
        if gid == 0 or gid not in GROUP_Y_CENTER:
            return 0.01
        center = GROUP_Y_CENTER[gid]
        spread = GROUP_Y_SPREAD[gid]
        dist = abs(y_ratio - center) / spread
        return max(np.exp(-0.5 * dist * dist), 0.01)

    cleaned = group_map.copy()
    max_gid = int(cleaned.max())

    for gid in range(max_gid + 1):
        binary = (cleaned == gid)
        if not binary.any():
            continue

        labeled, n_components = ndimage.label(binary)

        for comp_id in range(1, n_components + 1):
            comp_mask = (labeled == comp_id)
            if comp_mask.sum() >= min_pixels:
                continue

            # Average Y position of this component (0=top, 1=bottom)
            ys = np.where(comp_mask)[0]
            y_ratio = ys.mean() / h

            # Dilate to find neighboring pixels
            dilated = ndimage.binary_dilation(comp_mask, iterations=3)
            border = dilated & ~comp_mask & (cleaned != gid)

            if not border.any():
                continue

            # Score each candidate neighbor: frequency × spatial_weight
            neighbor_ids = cleaned[border]
            counts = np.bincount(neighbor_ids, minlength=max_gid + 1)
            counts[0] = 0  # never merge into background

            if not counts.any():
                continue

            # Normalize counts, then multiply by spatial compatibility
            scores = np.zeros(max_gid + 1, dtype=np.float64)
            total = counts.sum()
            for cid in range(1, max_gid + 1):
                if counts[cid] > 0:
                    freq = counts[cid] / total
                    sw = spatial_weight(cid, y_ratio)
                    scores[cid] = freq * sw

            best = int(scores.argmax())
            if best > 0:
                cleaned[comp_mask] = best

    return cleaned


def group_map_to_mask(group_map: np.ndarray) -> Image.Image:
    """Convert a group id map to a color-coded RGB mask image."""
    group_names = list(BODY_PART_GROUPS.keys())
    h, w = group_map.shape
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    detected = []
    for idx, part_name in enumerate(group_names, start=1):
        color = BODY_PART_COLORS[part_name]
        part_mask = (group_map == idx)
        if part_mask.any():
            mask[part_mask] = color
            detected.append(f"{part_name}({part_mask.sum()}px)")
    print(f"  Detected parts: {', '.join(detected) if detected else 'none'}")
    return Image.fromarray(mask, "RGB")


def generate_mask(image: Image.Image, min_region: int = 500) -> tuple:
    """Generate a body-part segmentation mask using a human parsing model.

    Returns (mask_image, raw_group_map) so the raw groups can be re-used
    for recalculation with different min_region thresholds.
    """
    import torch
    from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation

    model_name = "mattmdjaga/segformer_b2_clothes"
    print("  Loading human parsing model...")
    processor = SegformerImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)

    # Run inference on RGB version of the image
    rgb_image = image.convert("RGB")
    inputs = processor(images=rgb_image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    upsampled = torch.nn.functional.interpolate(
        logits,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )
    seg = upsampled.argmax(dim=1)[0].cpu().numpy()

    # Map raw model labels → group ids (0 = background)
    h, w = seg.shape
    group_map = np.zeros((h, w), dtype=np.int32)

    for idx, (part_name, label_ids) in enumerate(BODY_PART_GROUPS.items(), start=1):
        part_mask = np.isin(seg, label_ids)
        group_map[part_mask] = idx

    # Save raw group map (before cleanup) for later recalculation
    raw_group_map = group_map.copy()

    # Clean up small isolated regions
    print(f"  Cleaning small regions (< {min_region} px)...")
    group_map = _cleanup_small_regions(group_map, min_pixels=min_region)

    mask = group_map_to_mask(group_map)
    return mask, raw_group_map


def parse_hex_color(hex_str: str) -> tuple:
    """Parse a hex color string like '#FF00AA' to (R, G, B) tuple."""
    hex_str = hex_str.lstrip("#")
    if len(hex_str) != 6:
        raise ValueError(f"Invalid hex color: #{hex_str}")
    return (
        int(hex_str[0:2], 16),
        int(hex_str[2:4], 16),
        int(hex_str[4:6], 16),
    )


def find_unique_colors(mask_array: np.ndarray, bg_color: tuple) -> list:
    """Find all unique RGB colors in the mask, excluding the background."""
    pixels = mask_array[:, :, :3].reshape(-1, 3)
    unique = np.unique(pixels, axis=0)
    bg = np.array(bg_color, dtype=np.uint8)
    return [tuple(int(c) for c in row) for row in unique if not np.array_equal(row, bg)]


def extract_part(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    color: tuple,
    tolerance: int = 0,
) -> Image.Image:
    """Extract pixels from image where mask matches the given color."""
    mask_rgb = mask_array[:, :, :3]
    color_arr = np.array(color, dtype=np.uint8)

    if tolerance > 0:
        diff = np.abs(mask_rgb.astype(np.int16) - color_arr.astype(np.int16))
        match = np.all(diff <= tolerance, axis=2)
    else:
        match = np.all(mask_rgb == color_arr, axis=2)

    h, w = image_array.shape[:2]
    result = np.zeros((h, w, 4), dtype=np.uint8)
    result[:, :, :3] = image_array[:, :, :3]
    result[:, :, 3] = match.astype(np.uint8) * 255

    return Image.fromarray(result, "RGBA")


def create_psd(
    parts: list,
    width: int,
    height: int,
    output_path: Path,
) -> None:
    """Create a layered PSD file from extracted parts using pytoshop."""
    from pytoshop.user import nested_layers
    from pytoshop.enums import ColorMode, Compression

    layer_list = []
    for name, img in parts:
        arr = np.array(img)
        layer = nested_layers.Image(
            name=name,
            visible=True,
            opacity=255,
            top=0,
            left=0,
            bottom=height,
            right=width,
            channels={
                0: arr[:, :, 0],   # Red
                1: arr[:, :, 1],   # Green
                2: arr[:, :, 2],   # Blue
                -1: arr[:, :, 3],  # Alpha
            },
        )
        layer_list.append(layer)

    psd = nested_layers.nested_layers_to_psd(
        layer_list,
        color_mode=ColorMode.rgb,
        size=(height, width),
        compression=Compression.raw,
    )

    with open(output_path, "wb") as f:
        psd.write(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract character parts from a segmentation mask.",
    )
    parser.add_argument(
        "--image", required=True, help="Path to the original character image (PNG)."
    )
    parser.add_argument(
        "--mask", default=None, help="Path to the color-coded segmentation mask (PNG)."
    )
    parser.add_argument(
        "--output-dir", default="./output", help="Output folder (default: ./output)."
    )
    parser.add_argument(
        "--bg-color",
        default="#000000",
        help="Background hex color to ignore (default: #000000).",
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=0,
        help="Color matching tolerance 0-255 (default: 0).",
    )
    parser.add_argument(
        "--remove-bg",
        action="store_true",
        help="Remove background from image using rembg.",
    )
    parser.add_argument(
        "--auto-mask",
        action="store_true",
        help="Auto-generate body-part segmentation mask (head, body, arms, legs).",
    )
    args = parser.parse_args()

    # Validate: either --auto-mask or --mask must be provided
    if not args.auto_mask and args.mask is None:
        parser.error("either --mask or --auto-mask is required.")

    # Resolve paths
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)

    # Validate image exists
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    # Parse background color
    try:
        bg_color = parse_hex_color(args.bg_color)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size
    print(f"Dimensions: {width}x{height}")

    # Create output directory (needed early for intermediate saves)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Optional background removal
    if args.remove_bg:
        print("Removing background...")
        image = remove_background(image)
        nobg_path = output_dir / "nobg.png"
        image.save(nobg_path, "PNG")
        print(f"  Saved: {nobg_path}")

    # Step 2: Get mask — auto-generate or load from file
    if args.auto_mask:
        print("Generating body-part mask...")
        mask, _raw_groups = generate_mask(image)
        mask_save_path = output_dir / "mask.png"
        mask.save(mask_save_path, "PNG")
        print(f"  Saved: {mask_save_path}")
        mask = mask.convert("RGBA")
    else:
        mask_path = Path(args.mask)
        if not mask_path.exists():
            print(f"Error: Mask file not found: {mask_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Loading mask:  {mask_path}")
        mask = Image.open(mask_path).convert("RGBA")

    # Validate dimensions
    if image.size != mask.size:
        print(
            f"Error: Image size {image.size} does not match mask size {mask.size}",
            file=sys.stderr,
        )
        sys.exit(1)

    image_array = np.array(image)
    mask_array = np.array(mask)

    # Build color-to-name mapping for auto-mask mode
    color_to_name = {}
    if args.auto_mask:
        for part_name, color in BODY_PART_COLORS.items():
            color_to_name[color] = part_name

    # Find unique mask colors
    colors = find_unique_colors(mask_array, bg_color)
    if not colors:
        print("No non-background colors found in mask. Nothing to extract.")
        sys.exit(0)

    print(
        f"\nFound {len(colors)} part(s) in mask "
        f"(excluding background {args.bg_color}):"
    )
    for i, color in enumerate(colors, 1):
        name = color_to_name.get(color, f"part_{i:03d}")
        hex_color = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
        print(f"  {name}: RGB({color[0]}, {color[1]}, {color[2]}) -> {hex_color}")

    # Extract parts
    print(f"\nExtracting parts to {output_dir}/")
    parts = []
    for i, color in enumerate(colors, 1):
        part_name = color_to_name.get(color, f"part_{i:03d}")
        part_img = extract_part(
            image_array, mask_array, color, tolerance=args.tolerance
        )

        png_path = output_dir / f"{part_name}.png"
        part_img.save(png_path, "PNG")
        print(f"  Saved: {png_path}")

        parts.append((part_name, part_img))

    # Create layered PSD
    psd_path = output_dir / "character_layered.psd"
    print(f"\nCreating layered PSD...")
    create_psd(parts, width, height, psd_path)
    print(f"  Saved: {psd_path}")

    # Summary
    print(f"\n--- Summary ---")
    print(f"  Parts extracted : {len(parts)}")
    print(f"  PNG files       : {len(parts)}")
    print(f"  PSD file        : 1")
    print(f"  Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
