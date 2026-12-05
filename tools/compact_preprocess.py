"""Prepare one image from its native uint16 depth and runtime detector boxes."""
import os

import numpy as np
import torch

from gpu_preprocess import _normalization, _rasterize, _median
from portable_fp32 import cpu_compatible_weights, block_weights
from native_center import batched_centers


def make_raw_preprocessor(reference, model_xyz_for_class, output_keys):
    workers = int(os.environ.get("CENTER_THREADS", "1"))
    use_block = os.environ.get("WEIGHT_REDUCTION", "block") == "block"
    if workers < 1:
        raise ValueError("CENTER_THREADS must be positive")
    def build(dataset, indices, rgb, depth, scale, model_cache):
        size = dataset.resize_img_width
        if (size != 128 or depth.dtype != np.uint16 or depth.ndim != 2 or not depth.flags.c_contiguous
                or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] < 3
                or rgb.shape[:2] != depth.shape or max(depth.shape) > 65535
                or rgb.size > np.iinfo(np.int32).max
                or not 1e-5 <= scale <= 1000.0 or dataset.depth_augmentation
                or dataset.point_filter != "mad_soft" or not indices):
            return reference(dataset, indices, rgb, depth, scale, model_cache)
        count = len(indices)
        info = [dataset.data_list[i] for i in indices]
        cls = np.asarray([int(r["gt_info"]["obj_id"]) for r in info], dtype=np.int64)
        diameters = np.asarray([
            dataset.diameters[c] if 0 <= c < len(dataset.diameters) and dataset.diameters[c] > 0 else 0.20
            for c in cls], dtype=np.float64)
        cameras = np.array([r["cam_info"]["cam_K"] for r in info], dtype=np.float64)[:, [0,2,4,5]]
        cameras = np.ascontiguousarray(cameras)
        focals = cameras[:, [0,2]]
        if (not np.all((focals >= 0.01) & (focals <= 1e6))
                or not np.all(np.abs(cameras[:, [1,3]]) < 1e6)
                or not np.all((diameters >= 1e-7) & (diameters <= 1e3))
                or np.any(cls < 1)):
            return reference(dataset, indices, rgb, depth, scale, model_cache)
        boxes = np.array([dataset._bbox_to_crop(r["bbox"], *depth.shape) for r in info], dtype=np.int32)
        # Upload immediately; the CPU can compute per-box centers while the
        # device receives the image. These are the actual decoded frame buffers.
        rgb_gpu = torch.from_numpy(np.ascontiguousarray(rgb)).to("cuda", non_blocking=True)
        depth_gpu = torch.from_numpy(depth).to("cuda", non_blocking=True)
        centers = batched_centers(depth,scale,boxes,cameras,diameters,workers)
        metadata = np.empty((count,12), dtype=np.float32)
        # Store exact int32 box bits in the first four float32 slots.
        metadata[:,:4].view(np.int32)[:] = boxes
        metadata[:,4:8] = cameras
        metadata[:,8] = diameters
        metadata[:,9:] = centers
        md = torch.from_numpy(metadata).to("cuda",non_blocking=True)
        diam = torch.from_numpy(diameters).to("cuda",non_blocking=True)
        roi = torch.empty((count,3,size,size),device="cuda")
        xyz = torch.empty_like(roi)
        mask = torch.empty((count,1,size,size),device="cuda")
        dz = torch.empty((count,size*size),device="cuda")
        _rasterize[(count,(size*size+255)//256)](
            rgb_gpu,depth_gpu,md,md,md,_normalization(tuple(dataset.norm.mean),tuple(dataset.norm.std)),
            roi,xyz,mask,dz,width=depth.shape[1],channels=rgb.shape[2],side=size,block=256,
            exact_depth=True,raw_scale=scale,raw_integer=True,enable_fp_fusion=False)
        weights=(block_weights(dz,diam) if use_block else cpu_compatible_weights(dz,diam,_median)).view_as(mask)
        data=dict(rgb=roi, xyz_all=xyz, depth_valid_mask=mask, class_id=torch.from_numpy(cls-1).reshape(-1,1),
                  point_weight=weights, mean_xyz=torch.from_numpy(centers))
        if "model_xyz" in output_keys:
            data["model_xyz"] = torch.from_numpy(np.stack([
                model_xyz_for_class(dataset, c, model_cache) for c in cls]))
        return {key:data[key] for key in output_keys}
    return build
