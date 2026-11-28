"""Read metric NYU H5 and TUM frames and fit the flow canvas."""
import cv2
import numpy as np

from depth_project.data.nyu_h5 import read_h5
from depth_project.io import read_rgb


def read_frame(row, previous=False):
    prefix = "previous" if previous else "current"
    path = row[f"{prefix}_rgb"]
    encoding = row["depth_encoding"]
    if encoding == "nyu_h5":
        return read_h5(path)
    if encoding != "tum_png":
        raise ValueError(f"Unsupported video depth encoding: {encoding}")
    rgb = read_rgb(path)
    target = row.get("previous_gt") if previous else row["gt"]
    if target is None:
        return rgb, None
    depth = cv2.imread(target, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise OSError(f"Cannot decode TUM depth: {target}")
    return rgb, depth.astype(np.float32) / 5000


def canvas_transform(shape, canvas):
    height, width = shape[:2]
    scale = min(canvas[0] / height, canvas[1] / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (canvas[1] - size[0]) // 2, (canvas[0] - size[1]) // 2
    return size, left, top


def fit_image(image, canvas):
    size, left, top = canvas_transform(image.shape, canvas)
    resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    output = np.zeros((*canvas, *image.shape[2:]), image.dtype)
    output[top:top + size[1], left:left + size[0]] = resized
    valid = np.zeros(canvas, bool)
    valid[top:top + size[1], left:left + size[0]] = True
    return output, valid


def fit_depth(depth, canvas):
    """Forward-splat measured pixels; nearest surface wins, missing GT stays missing."""
    size, left, top = canvas_transform(depth.shape, canvas)
    y, x = np.where(np.isfinite(depth) & (depth > 0))
    target_x = np.clip(np.floor((x + .5) * size[0] / depth.shape[1]).astype(int), 0, size[0] - 1)
    target_y = np.clip(np.floor((y + .5) * size[1] / depth.shape[0]).astype(int), 0, size[1] - 1)
    output = np.full(np.prod(canvas), np.inf, np.float32)
    np.minimum.at(output, (target_y + top) * canvas[1] + target_x + left, depth[y, x])
    output[~np.isfinite(output)] = 0
    return output.reshape(canvas)


def resize_intrinsics(matrix, shape, canvas):
    size, left, top = canvas_transform(shape, canvas)
    sx, sy = size[0] / shape[1], size[1] / shape[0]
    # OpenCV resize uses pixel centers: x_new = (x_old + .5) * scale - .5 + pad.
    affine = np.array([[sx, 0, left + .5 * sx - .5],
                       [0, sy, top + .5 * sy - .5], [0, 0, 1]])
    return affine @ np.asarray(matrix)
