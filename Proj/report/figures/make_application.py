"""Render the report's depth-of-field example from the saved course outputs."""
from pathlib import Path

import cv2
import numpy as np

FIGURES = Path(__file__).resolve().parent
VIDEO = FIGURES.parents[1] / "outputs" / "course_part1_part2" / "video"
FRAME = 34
NEAR = 2.6
FAR = 0.75
BLUR_SIGMA = 7.0


def main():
    with np.load(VIDEO / "frames.npz") as archive:
        rgb = archive["frames"][FRAME]
    inverse_depth = np.load(VIDEO / "vda" / "predictions.npy", mmap_mode="r")[FRAME]
    alpha = np.clip((NEAR - inverse_depth) / (NEAR - FAR), 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)
    # Normalize the background blur by mask support to avoid bleeding the foreground into it.
    support = cv2.GaussianBlur(alpha, (0, 0), BLUR_SIGMA)
    color = rgb.astype(np.float32)
    background = cv2.GaussianBlur(color * alpha[..., None], (0, 0), BLUR_SIGMA)
    background /= np.maximum(support[..., None], 1e-5)
    result = np.clip((1 - alpha[..., None]) * color + alpha[..., None] * background, 0, 255)
    output = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(FIGURES / "depth_of_field.png"), output):
        raise OSError("Could not write application output")
    display = np.uint8(np.clip(inverse_depth / 5.27710633277893, 0, 1) * 255)
    display = cv2.applyColorMap(display, cv2.COLORMAP_INFERNO)
    triptych = np.concatenate((cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), display, output), axis=1)
    if not cv2.imwrite(str(FIGURES / "application.jpg"), triptych, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("Could not write application figure")


if __name__ == "__main__":
    main()
