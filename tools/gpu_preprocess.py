"""Fused raster preprocessing for a batch of same-image detector boxes."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from optimized_preprocess import nearest_indices
from portable_fp32 import cpu_compatible_weights


@triton.jit
def _rasterize(rgb, depth, bounds, intr, maps, rgb_stats, image_out, xyz_out, valid_out, bilinear_depth,
               width: tl.constexpr, channels: tl.constexpr, side: tl.constexpr, block: tl.constexpr, exact_depth: tl.constexpr, raw_scale=1., raw_integer: tl.constexpr=False):
    obj = tl.program_id(0)
    pix = tl.program_id(1) * block + tl.arange(0, block)
    active = pix < side * side
    row = pix // side
    col = pix % side
    if raw_integer:
        # One interleaved metadata upload, with lossless int32 bounds.
        header = obj*12
        r0 = tl.load(intr+header).to(tl.int32,bitcast=True)
        r1 = tl.load(intr+header+1).to(tl.int32,bitcast=True)
        c0 = tl.load(intr+header+2).to(tl.int32,bitcast=True)
        c1 = tl.load(intr+header+3).to(tl.int32,bitcast=True)
        fx = tl.load(intr+header+4)
        cx = tl.load(intr+header+5)
        fy = tl.load(intr+header+6)
        cy = tl.load(intr+header+7)
        radius = tl.load(intr+header+8)*0.5
        mx = tl.load(intr+header+9)
        my = tl.load(intr+header+10)
        mz = tl.load(intr+header+11)
        nr = r0 + (row*(r1-r0))//side
        nc = c0 + (col*(c1-c0))//side
    else:
        r0 = tl.load(bounds + obj * 4)
        r1 = tl.load(bounds + obj * 4 + 1)
        c0 = tl.load(bounds + obj * 4 + 2)
        c1 = tl.load(bounds + obj * 4 + 3)
        fx = tl.load(intr + obj * 8)
        cx = tl.load(intr + obj * 8 + 1)
        fy = tl.load(intr + obj * 8 + 2)
        cy = tl.load(intr + obj * 8 + 3)
        radius = tl.load(intr + obj * 8 + 4) * 0.5
        mx = tl.load(intr + obj * 8 + 5)
        my = tl.load(intr + obj * 8 + 6)
        mz = tl.load(intr + obj * 8 + 7)

        nr = tl.load(maps + obj * 2 * side + row, active, 0) + r0
        nc = tl.load(maps + obj * 2 * side + side + col, active, 0) + c0
    nz = tl.load(depth + nr * width + nc, active, 0)
    if raw_integer:
        nz = nz.to(tl.float32) * raw_scale * 0.001
    valid = nz > 0.0
    x = tl.div_rn((nc.to(tl.float32) - cx) * nz, fx) - mx
    y = tl.div_rn((nr.to(tl.float32) - cy) * nz, fy) - my
    z = nz - mz
    for dim in tl.static_range(0, 3):
        coord = x if dim == 0 else (y if dim == 1 else z)
        tl.store(xyz_out + (obj * 3 + dim) * side * side + pix,
                 tl.div_rn(coord * valid.to(tl.float32), radius), active)
    tl.store(valid_out + obj * side * side + pix, valid.to(tl.float32), active)

    rr = tl.maximum((r1-r0).to(tl.float32) * (1.0 / side) * (row.to(tl.float32) + 0.5) - 0.5, 0.0)
    cc = tl.maximum((c1-c0).to(tl.float32) * (1.0 / side) * (col.to(tl.float32) + 0.5) - 0.5, 0.0)
    ri = tl.minimum(rr.to(tl.int32), r1-r0-1)
    ci = tl.minimum(cc.to(tl.int32), c1-c0-1)
    rbeta = tl.minimum(rr-ri.to(tl.float32), 1.0)
    cbeta = tl.minimum(cc-ci.to(tl.float32), 1.0)
    top = (r0+ri) * width
    down = tl.minimum(r0+ri+1, r1-1) * width
    left = c0+ci
    right = tl.minimum(c0+ci+1, c1-1)
    for d in tl.static_range(0, 4):
        if d < 3:
            p00 = tl.load(rgb+(top+left)*channels+d, active, 0).to(tl.float32)
            p01 = tl.load(rgb+(top+right)*channels+d, active, 0).to(tl.float32)
            p10 = tl.load(rgb+(down+left)*channels+d, active, 0).to(tl.float32)
            p11 = tl.load(rgb+(down+right)*channels+d, active, 0).to(tl.float32)
        else:
            p00 = tl.load(depth+top+left, active, 0)
            p01 = tl.load(depth+top+right, active, 0)
            p10 = tl.load(depth+down+left, active, 0)
            p11 = tl.load(depth+down+right, active, 0)
        if raw_integer and d == 3:
            p00 = p00.to(tl.float32) * raw_scale * 0.001
            p01 = p01.to(tl.float32) * raw_scale * 0.001
            p10 = p10.to(tl.float32) * raw_scale * 0.001
            p11 = p11.to(tl.float32) * raw_scale * 0.001
        interp = (1.0-rbeta) * ((1.0-cbeta)*p00+cbeta*p01) + rbeta * ((1.0-cbeta)*p10+cbeta*p11)
        if d == 3 and exact_depth:
            # ATen's single-channel CPU interpolation fuses the left
            # multiply-add at both levels for this fixed 128x128 output.
            t0 = tl.fma(1.0-cbeta, p00, cbeta*p01)
            t1 = tl.fma(1.0-cbeta, p10, cbeta*p11)
            interp = tl.fma(1.0-rbeta, t0, rbeta*t1)
        if d < 3:
            mean, std = tl.load(rgb_stats+d), tl.load(rgb_stats+3+d)
            tl.store(image_out+(obj*3+d)*side*side+pix, tl.div_rn(interp-mean,std),active)
        else:
            tl.store(bilinear_depth+obj*side*side+pix,interp,active)


@lru_cache(maxsize=8)
def _normalization(mean, std):
    return torch.tensor((*mean, *std), dtype=torch.float32, device="cuda")


def _median(values, valid, count):
    sorted_v = values.masked_fill(~valid, float("inf")).sort(dim=1).values
    left = ((count-1).clamp_min(0)//2).reshape(-1, 1)
    right = (count//2).reshape(-1, 1)
    lo = sorted_v.gather(1,left)
    hi = sorted_v.gather(1,right)
    return torch.where(count[:,None]>0,(lo+hi)*0.5,0)


def _soft_weights(depth, diameter):
    valid = depth > 0
    count = valid.sum(dim=1)
    median = _median(depth, valid, count)
    abs_dev = (depth-median).abs()
    mad = _median(abs_dev, valid, count)
    # The reference forms thresholds in Python float and applies the scalars
    # to NumPy float32 arrays. Preserve that conversion point.
    diam64 = diameter[:, None]
    sigma = torch.maximum(1.4826*mad.double(), 0.02*diam64).clamp_min(1e-4)
    threshold = (3.0*sigma).clamp(0.15*diam64, 0.75*diam64)
    temperature = torch.maximum(0.10*threshold,0.01*diam64).clamp_min(1e-4)
    logit = ((threshold.float()-abs_dev)/temperature.float()).clamp(-30.0,30.0)
    scores = 1.0/(1.0+(-logit).exp())
    support = valid & (scores>=0.05)
    return torch.where(support.sum(dim=1,keepdim=True)<32,valid.float(),scores*support)


def prepare_gpu(rgb, depth, crops, size, norm, use_gpu_weights, exact_depth=False):
    count = len(crops)
    intr = np.empty((count, 8), dtype=np.float32)
    diameter = np.empty(count, dtype=np.float64)
    bounds = np.empty((count, 4), dtype=np.int32)
    maps = np.empty((count, 2, size), dtype=np.int32)
    for i,(box,fx,cx,fy,cy,d,center) in enumerate(crops):
        r0,r1,c0,c1 = box
        bounds[i] = box
        intr[i] = fx,cx,fy,cy,d,*center
        diameter[i] = d
        maps[i,0] = nearest_indices(r1-r0,size)
        maps[i,1] = nearest_indices(c1-c0,size)

    def move(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to("cuda",non_blocking=True)

    roi = torch.empty((count,3,size,size),device="cuda",dtype=torch.float32)
    xyz = torch.empty_like(roi)
    mask = torch.empty((count,1,size,size),device="cuda",dtype=torch.float32)
    depth_roi = torch.empty((count,size*size),device="cuda",dtype=torch.float32)
    grid=(count,triton.cdiv(size*size,256))
    _rasterize[grid](move(rgb),move(depth),move(bounds),move(intr),move(maps),
                     _normalization(tuple(norm.mean),tuple(norm.std)),roi,xyz,mask,depth_roi,
                     width=depth.shape[1],channels=rgb.shape[2],side=size,block=256,exact_depth=exact_depth,
                     enable_fp_fusion=False)
    output = {"rgb":roi,"xyz_all":xyz,"depth_valid_mask":mask}
    if use_gpu_weights:
        if exact_depth:
            weights = cpu_compatible_weights(depth_roi,move(diameter),_median)
        else:
            weights = _soft_weights(depth_roi,move(diameter))
        output["point_weight"] = weights.reshape(count,1,size,size)
    return output
