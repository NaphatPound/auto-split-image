"""Generate synthetic test images and run the CLI tool."""
import numpy as np
from PIL import Image
from pathlib import Path

# Create test input directory
Path("input").mkdir(exist_ok=True)

# Create a 100x100 character image with colored regions
w, h = 100, 100
img = np.zeros((h, w, 4), dtype=np.uint8)
# Region 1: red square (top-left)
img[10:40, 10:40, :] = [200, 50, 50, 255]
# Region 2: blue square (top-right)
img[10:40, 60:90, :] = [50, 50, 200, 255]
# Region 3: green square (bottom-center)
img[60:90, 35:65, :] = [50, 200, 50, 255]
Image.fromarray(img, "RGBA").save("input/character.png")
print("Created input/character.png")

# Create matching segmentation mask
mask = np.zeros((h, w, 4), dtype=np.uint8)
# Background is black (default)
# Region 1 mask: pure red
mask[10:40, 10:40, :] = [255, 0, 0, 255]
# Region 2 mask: pure blue
mask[10:40, 60:90, :] = [0, 0, 255, 255]
# Region 3 mask: pure green
mask[60:90, 35:65, :] = [0, 255, 0, 255]
Image.fromarray(mask, "RGBA").save("input/mask.png")
print("Created input/mask.png")

print("\nTest images ready. Run:")
print("  python main.py --image input/character.png --mask input/mask.png")
