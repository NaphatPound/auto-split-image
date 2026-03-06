# Project: Character Part Extraction From Segmentation Mask

## 1. Overview
Build a Python CLI tool that takes a character image and a color-coded segmentation mask of the same size. For each unique color in the mask (excluding background), extract the corresponding pixels from the original image into a transparent PNG. Also generate a layered PSD where each extracted part is a separate, aligned layer.

## 2. Inputs
- `--image`: Path to the original character image (PNG recommended).
- `--mask`: Path to the color-coded segmentation mask (PNG recommended). Must match image dimensions exactly.
- `--output-dir`: Output folder for results (default: `./output`).
- `--bg-color` (optional): Background color to ignore in the mask, as hex (default: `#000000`).

## 3. Outputs
- A set of transparent PNGs, one per color group (e.g., `part_001.png`).
- A layered PSD file (e.g., `character_layered.psd`) with each part as a separate layer, aligned to original coordinates.

## 4. Core Behavior
1. Load the image and mask. Validate dimensions match.
2. Find all unique colors in the mask.
3. Exclude the background color.
4. For each remaining color:
   - Create a boolean mask for that color.
   - Extract the corresponding pixels from the original image.
   - Set all other pixels to transparent (alpha = 0).
   - Save to PNG.
5. Create a PSD and add each extracted PNG as its own layer at the correct position.
6. Print a summary of outputs.

## 5. Constraints & Edge Cases
- Handle large images efficiently (avoid unnecessary copies).
- If a color appears in multiple disconnected regions, treat it as one part.
- Mask edges should be sharp; still apply a small optional tolerance for color matching if needed.
- Fail fast with clear errors for missing files or size mismatches.

## 6. Tech Stack
- Python 3.10+
- Image processing: `Pillow` + `numpy` (or `opencv-python` if preferred)
- PSD export: `psd-tools`

## 7. CLI Example
```bash
python main.py --image input/character.png --mask input/mask.png --output-dir output --bg-color #000000
```

## 8. Deliverables
- `main.py` CLI tool
- `requirements.txt`
- `README.md` with usage instructions
