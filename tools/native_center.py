"""Optional native center reduction for uint16 depth."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _op():
    library = ctypes.CDLL(str(Path(__file__).with_name("crop_center_u16.so")))
    center = library.crop_center_u16
    center.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*5 + [ctypes.c_float]*5 + [ctypes.c_void_p]
    center.restype = ctypes.c_int
    return center


@lru_cache(maxsize=4)
def _meters(scale):
    return np.arange(65536,dtype=np.float32)*scale*0.001


def native_center(raw, depth, scale, box, fx, fy, cx, cy, diameter):
    if raw.dtype != np.uint16 or not raw.flags.c_contiguous or scale < 1e-5:
        return None
    result = np.empty(3,dtype=np.float32)
    found = _op()(raw.ctypes.data,depth.ctypes.data,_meters(scale).ctypes.data,
                  depth.shape[1],*box,fx,fy,cx,cy,diameter*0.75,result.ctypes.data)
    return result if found else None


@lru_cache(maxsize=1)
def _batched_op():
    library = ctypes.CDLL(str(Path(__file__).with_name("crop_center_u16.so")))
    op = library.crop_centers_from_raw
    pointer = ctypes.c_void_p
    op.argtypes = [pointer, ctypes.c_int, pointer, pointer, pointer, pointer,
                   ctypes.c_int, ctypes.c_int, pointer, pointer]
    op.restype = None
    return op


def batched_centers(raw, scale, boxes, camera64, diameters, workers):
    """Compute crop centers from integer depths, without a full metric image."""
    intrinsics = np.ascontiguousarray(camera64, dtype=np.float32)
    bands = np.ascontiguousarray(diameters * 0.75, dtype=np.float32)
    count = len(boxes)
    centers = np.empty((count, 3), dtype=np.float32)
    found = np.empty(count, dtype=np.uint8)
    _batched_op()(raw.ctypes.data, raw.shape[1], _meters(scale).ctypes.data,
                  boxes.ctypes.data, intrinsics.ctypes.data, bands.ctypes.data,
                  count, workers, centers.ctypes.data, found.ctypes.data)
    # The sparse-depth fallback uses the original double-precision camera.
    for i in np.flatnonzero(found == 0):
        r0, r1, c0, c1 = boxes[i]
        fx, cx, fy, cy = camera64[i]
        span = max(r1-r0, c1-c0)
        if span < 10:
            span = 50
        z = diameters[i] * ((fx+fy)/2.0) / span
        centers[i] = (((c0+c1)/2.0-cx)*z/fx, ((r0+r1)/2.0-cy)*z/fy, z)
    return centers
