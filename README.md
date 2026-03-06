# Character Part Extraction From Segmentation Mask

A Python CLI tool that extracts individual parts from a character image using a color-coded segmentation mask. Each unique color region in the mask becomes a separate transparent PNG, and all parts are combined into a layered PSD file.

## Requirements

- Python 3.10+

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --image input/character.png --mask input/mask.png --output-dir output --bg-color #000000
```

### Arguments

| Argument       | Required | Default     | Description                                  |
|----------------|----------|-------------|----------------------------------------------|
| `--image`      | Yes      | —           | Path to the original character image (PNG).  |
| `--mask`       | Yes      | —           | Path to the color-coded segmentation mask.   |
| `--output-dir` | No       | `./output`  | Output folder for results.                   |
| `--bg-color`   | No       | `#000000`   | Background hex color to ignore in the mask.  |
| `--tolerance`  | No       | `0`         | Color matching tolerance (0–255).            |

## Outputs

- `part_001.png`, `part_002.png`, ... — One transparent PNG per color region.
- `character_layered.psd` — A layered PSD with each part as a separate layer aligned to the original coordinates.

## How It Works

1. Loads the image and mask, validates that dimensions match.
2. Finds all unique colors in the mask (excluding the background color).
3. For each color, creates a boolean mask and extracts the corresponding pixels from the original image into a transparent PNG.
4. Assembles all extracted parts into a layered PSD file.
