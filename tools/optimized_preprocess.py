"""Input preparation for inference on integer RGB-D frames."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os

from native_center import native_center

import numpy as np
import torch
from torch.nn import functional as F

from lib.point_filter import compute_point_filter


@lru_cache(maxsize=1024)
def nearest_indices(length, size):
    values = torch.arange(length, dtype=torch.float32).reshape(1, 1, -1)
    return F.interpolate(values, size=size, mode="nearest").flatten().numpy().astype(np.intp)


def crop_center(z, x, y, fx, fy, diameter, box, camera):
    positive = z > 0
    valid_z = z[positive]
    if valid_z.size < 10:
        rmin, rmax, cmin, cmax = box
        cx, cy = camera
        span = max(cmax - cmin, rmax - rmin)
        if span < 10.0:
            span = 50.0
        z_est = diameter * ((fx + fy) / 2.0) / span
        return np.array(
            [(((cmin + cmax) / 2.0) - cx) * z_est / fx,
             (((rmin + rmax) / 2.0) - cy) * z_est / fy, z_est], dtype=np.float32,
        )
    median = np.median(valid_z)
    chosen = positive & (np.abs(z - median) < diameter * 0.75)
    if np.count_nonzero(chosen) < 5:
        chosen = positive
    rows, cols = np.nonzero(chosen)
    selected_z = z[rows, cols]
    points = np.empty((len(rows), 3), dtype=np.float32)
    points[:, 0] = x[cols] * selected_z / fx
    points[:, 1] = y[rows] * selected_z / fy
    points[:, 2] = selected_z
    return points.mean(axis=0)


@lru_cache(maxsize=4)
def finite_zeros(size):
    return np.zeros((size,size,3), dtype=np.float32)


def make_integer_preprocessor(reference, model_xyz_for_class, output_keys, accelerator="cpu"):
    if accelerator == "cuda-u16":
        from compact_preprocess import make_raw_preprocessor
        return make_raw_preprocessor(reference, model_xyz_for_class, output_keys)
    if accelerator in ("cuda", "cuda-exact", "cuda-simd"):
        from gpu_preprocess import prepare_gpu
    use_native = os.getenv("PREPROCESS_NATIVE", "0") == "1"
    workers = int(os.environ.get("PREPROCESS_WORKERS", "1"))
    pool = ThreadPoolExecutor(max_workers=workers) if accelerator == "cuda-exact" and workers > 1 else None

    def exact_weight(depth, size, diameter, point_filter):
        depth_roi = F.interpolate(torch.from_numpy(depth)[None, None], size=(size, size),
                                  mode="bilinear", align_corners=False)[0, 0].numpy()
        weight, _ = compute_point_filter(depth_roi, finite_zeros(size), diameter, mode=point_filter,
                                         minimum_support=32, xyz_is_finite=True)
        return torch.from_numpy(weight)[None]

    def build(dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache):
        if (
            raw_rgb.dtype != np.uint8 or raw_depth.dtype.kind not in "ui"
            or raw_depth.dtype.itemsize > 4 or not 0 < depth_scale <= 1e3
            or dataset.depth_augmentation
        ):
            return reference(dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)

        depth = raw_depth.astype(np.float32) * depth_scale * 0.001
        samples = defaultdict(list)
        crops = []
        futures = []
        size = dataset.resize_img_width
        for index in indices:
            info = dataset.data_list[index]
            fx, cx, fy, cy = (info["cam_info"]["cam_K"][k] for k in (0, 2, 4, 5))
            if not (0.01 <= fx <= 1e6 and 0.01 <= fy <= 1e6 and abs(cx) < 1e6 and abs(cy) < 1e6):
                return reference(dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            cls = int(info["gt_info"]["obj_id"])
            diameter = dataset.diameters[cls] if len(dataset.diameters) > cls and dataset.diameters[cls] > 0 else 0.20
            if not 1e-7 <= diameter <= 1e3:
                return reference(dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            radius = diameter / 2.0
            box = dataset._bbox_to_crop(info["bbox"], *depth.shape)
            r0, r1, c0, c1 = box
            z = depth[r0:r1, c0:c1]
            rgb = raw_rgb[r0:r1, c0:c1, :3]
            x_grid = np.arange(c0, c1, dtype=np.float32) - cx
            y_grid = np.arange(r0, r1, dtype=np.float32) - cy
            center = native_center(raw_depth, depth, depth_scale, box, fx, fy, cx, cy, diameter) if use_native else None
            if center is None:
                center = crop_center(z, x_grid, y_grid, fx, fy, diameter, box, (cx, cy))

            samples["class_id"].append(torch.tensor([cls - 1], dtype=torch.long))
            samples["model_xyz"].append(torch.from_numpy(model_xyz_for_class(dataset, cls, model_cache)))
            samples["mean_xyz"].append(torch.from_numpy(center))

            if accelerator in ("cuda", "cuda-exact", "cuda-simd") and dataset.point_filter == "mad_soft":
                crops.append((box, fx, cx, fy, cy, diameter, center))
                if accelerator == "cuda-exact" or (accelerator == "cuda-simd" and size != 128):
                    if pool is None:
                        samples["point_weight"].append(exact_weight(z, size, diameter, dataset.point_filter))
                    else:
                        futures.append(pool.submit(exact_weight, z, size, diameter, dataset.point_filter))
                continue
            rows, cols = nearest_indices(z.shape[0], size), nearest_indices(z.shape[1], size)
            sampled_z = z[rows[:, None], cols]
            xyz = np.empty((size, size, 3), dtype=np.float32)
            xyz[..., 0] = x_grid[cols][None, :] * sampled_z / fx - center[0]
            xyz[..., 1] = y_grid[rows][:, None] * sampled_z / fy - center[1]
            xyz[..., 2] = sampled_z - center[2]
            mask = (sampled_z > 0).astype(np.float32)

            rgb_tensor = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1).contiguous()[None]
            rgb_tensor = F.interpolate(rgb_tensor, size=(size, size), mode="bilinear", align_corners=False)[0]
            normalized_depth = F.interpolate(torch.from_numpy(z)[None, None], size=(size, size),
                                             mode="bilinear", align_corners=False)[0, 0].numpy()
            weight, _ = compute_point_filter(normalized_depth, xyz, diameter, mode=dataset.point_filter,
                                             minimum_support=32)
            xyz *= mask[..., None]
            xyz /= radius

            samples["rgb"].append(dataset.norm(rgb_tensor))
            samples["xyz_all"].append(torch.from_numpy(xyz).permute(2, 0, 1).contiguous())
            samples["depth_valid_mask"].append(torch.from_numpy(mask)[None])
            samples["point_weight"].append(torch.from_numpy(weight)[None])
        packed = {key: torch.stack(tensors) for key, tensors in samples.items()}
        if crops:
            exact_depth = accelerator == "cuda-simd" and size == 128
            packed.update(prepare_gpu(raw_rgb, depth, crops, size, dataset.norm,
                                      accelerator == "cuda" or exact_depth, exact_depth=exact_depth))
        if futures:
            packed["point_weight"] = torch.stack([pending.result() for pending in futures])
        return {key: packed[key] for key in output_keys}

    return build
