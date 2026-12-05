"""FP32 SIMD-compatible exp on the limited interval used by the MAD weights.

The range reduction and coefficients follow the NumPy 1.26 AVX2/FMA3 and
AVX512F float-exp implementation. See NUMPY-LICENSE.txt for the BSD license.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def clipped_exp(x):
    # Caller supplies -30 <= x <= 30; all outputs are finite and normal.
    exponent = libdevice.rint(x * 1.4426950408889634)
    reduced = tl.fma(exponent, -6.93145752e-1, x)
    reduced = tl.fma(exponent, -1.42860677e-6, reduced)
    numerator = tl.fma(5.082762527590693718096e-4, reduced, 6.757896990527504603057e-3)
    numerator = tl.fma(numerator, reduced, 5.114512081637298353406e-2)
    numerator = tl.fma(numerator, reduced, 2.473615434895520810817e-1)
    numerator = tl.fma(numerator, reduced, 7.257664613233124478488e-1)
    numerator = tl.fma(numerator, reduced, 9.999999999980870924916e-1)
    denominator = tl.fma(2.159509375685829852307e-2, reduced, -2.742335390411667452936e-1)
    denominator = tl.fma(denominator, reduced, 1.0)
    mantissa = tl.div_rn(numerator, denominator)
    bits = mantissa.to(tl.int32, bitcast=True) + (exponent.to(tl.int32) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _score(z,med,deviation,diameter):
    d = tl.maximum(diameter.to(tl.float64), 1e-4)
    sigma = tl.maximum(tl.maximum(1.4826*deviation,0.02*d),1e-4)
    threshold = tl.maximum(0.15*d,tl.minimum(0.75*d,3.*sigma))
    temperature = tl.maximum(tl.maximum(0.10*threshold,0.01*d),1e-4)
    logit = tl.div_rn(threshold.to(tl.float32)-tl.abs(z-med),temperature.to(tl.float32))
    sig = tl.div_rn(1., 1. + clipped_exp(-tl.maximum(-30.,tl.minimum(logit,30.))))
    return sig


@triton.jit
def mad_weight(depth, median, mad, diameter, result, core, count:tl.constexpr, block:tl.constexpr):
    obj = tl.program_id(0)
    p = tl.program_id(1)*block + tl.arange(0,block)
    z = tl.load(depth + obj*count + p, p<count, 0.)
    med = tl.load(median+obj)
    sig = _score(z, med, tl.load(mad+obj).to(tl.float64), tl.load(diameter+obj))
    supported = (z>0) & (sig >= 0.05)
    tl.store(result + obj*count+p,tl.where(supported,sig,0.),p<count)
    tl.store(core+obj*tl.cdiv(count,block)+tl.program_id(1), tl.sum(supported.to(tl.int32),0))


def cpu_compatible_weights(depth, diameter, median_of_valid):
    import torch
    valid=depth>0
    count=valid.sum(dim=1)
    median=median_of_valid(depth,valid,count)
    mad=median_of_valid((depth-median).abs(),valid,count)
    batch,pixels=depth.shape
    blocks=triton.cdiv(pixels,256)
    weights=torch.empty_like(depth)
    parts=torch.empty((batch,blocks),device=depth.device,dtype=torch.int32)
    mad_weight[(batch,blocks)](depth,median,mad,diameter,weights,parts,pixels,256,
                              enable_fp_fusion=False)
    return torch.where(parts.sum(dim=1,keepdim=True)<32,valid.float(),weights)


@triton.jit
def _median_sorted(x, valid, count, offsets):
    ordered = tl.sort(tl.where(valid,x,float("inf")), descending=False)
    left = tl.maximum(count-1,0)//2
    right = count//2
    lo = tl.sum(tl.where(offsets==left,ordered,0.), axis=0)
    hi = tl.sum(tl.where(offsets==right,ordered,0.), axis=0)
    return tl.where(count>0,(lo+hi)*0.5,0.)


@triton.jit
def _block_weights(depth,diameter,out, pixels:tl.constexpr):
    obj=tl.program_id(0)
    offsets=tl.arange(0,pixels)
    z=tl.load(depth+obj*pixels+offsets)
    valid=z>0.
    count=tl.sum(valid.to(tl.int32),axis=0)
    median=_median_sorted(z,valid,count,offsets)
    mad=_median_sorted(tl.abs(z-median),valid,count,offsets)
    weights=_score(z,median,mad.to(tl.float64),tl.load(diameter+obj))
    supported=valid & (weights>=0.05)
    fallback=tl.sum(supported.to(tl.int32),axis=0)<32
    tl.store(out+obj*pixels+offsets,tl.where(fallback,valid.to(tl.float32),
                                            tl.where(supported,weights,0.)))


def block_weights(depth, diameter):
    import torch
    batch, pixels = depth.shape
    assert pixels==16384
    out=torch.empty_like(depth)
    _block_weights[(batch,)](depth,diameter,out,pixels,num_warps=8,enable_fp_fusion=False)
    return out
