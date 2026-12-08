"""Build the GLM spline blocks from compact CUDA predictors."""

import os
import re
import shutil

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_spline_block(
    Characteristics,
    Macros,
    Industries,
    Knots,
    Output,
    first_row,
    block_rows,
    FEATURES: tl.constexpr,
    STOCK_FEATURES: tl.constexpr,
    MACRO_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = index < block_rows * FEATURES * 5
    row = (first_row + index // (FEATURES * 5)).to(tl.int64)
    feature = index // 5 % FEATURES
    term = index % 5
    macro_group = feature // STOCK_FEATURES
    is_characteristic = macro_group < MACRO_GROUPS
    stock = tl.load(
        Characteristics + row * STOCK_FEATURES + feature % STOCK_FEATURES,
        valid & is_characteristic,
        other=0.0,
    )
    macro = tl.load(
        Macros + row * MACRO_GROUPS + macro_group,
        valid & is_characteristic,
        other=0.0,
    )
    industry = tl.load(Industries + row, valid & ~is_characteristic, other=-1)
    raw = tl.where(
        is_characteristic,
        stock * macro,
        (industry == feature - STOCK_FEATURES * MACRO_GROUPS).to(tl.float32),
    )
    knot = tl.load(
        Knots + (term - 2) * FEATURES + feature,
        valid & (term >= 2),
        other=0.0,
    )
    hinge = tl.maximum(raw - knot, 0.0)
    basis = tl.where(term == 0, raw, tl.where(term == 1, raw * raw, hinge * hinge))
    tl.store(Output + index, basis, valid)


def spline_products(x, knots, mean, scale, parts, chunk_rows=16_384):
    """Reuse a CUDA spline scratch block and the reference cuBLAS products."""
    ptxas_path = os.environ.get("TRITON_PTXAS_PATH") or triton.__file__
    if (
        torch.cuda.get_device_capability()[0] < 8
        or not re.fullmatch(r"[A-Za-z0-9/_.-]+", ptxas_path)
        or not (shutil.which(os.environ.get("CC", "gcc")) or shutil.which("clang"))
    ):
        return None

    rows, width = x.shape
    characteristics, macro_host, industries_host = parts
    macros = macro_host.shape[1]
    raw_host = x[:, :characteristics]
    resident_bytes = raw_host.nbytes + macro_host.nbytes + industries_host.nbytes
    capacity = min(chunk_rows, rows)
    scratch_bytes = capacity * width * 5 * x.itemsize
    needed = resident_bytes + scratch_bytes + rows * x.itemsize * 3 + 128 * 1024**2
    if needed > torch.cuda.mem_get_info()[0]:
        return None

    try:
        raw = torch.as_tensor(raw_host, device="cuda").contiguous()
        macro = torch.as_tensor(macro_host, device="cuda").contiguous()
        industries = torch.as_tensor(industries_host, device="cuda").contiguous()
        cutoffs = torch.as_tensor(knots, device="cuda").contiguous()
        location = torch.as_tensor(mean, device="cuda")
        spread = torch.as_tensor(scale, device="cuda")
        scratch = torch.empty((capacity, width * 5), device="cuda", dtype=raw.dtype)
    except torch.OutOfMemoryError:
        return None

    def basis(start, stop):
        count = stop - start
        block_size = 256
        _fill_spline_block[(triton.cdiv(count * width * 5, block_size),)](
            raw,
            macro,
            industries,
            cutoffs,
            scratch,
            start,
            count,
            width,
            characteristics,
            macros,
            block_size,
            enable_fp_fusion=False,
        )
        return scratch[:count]

    def matvec(weights):
        weights = torch.as_tensor(weights, device="cuda", dtype=raw.dtype) / spread
        shift = location @ weights
        return (
            torch.cat(
                [
                    basis(start, min(start + chunk_rows, rows)) @ weights - shift
                    for start in range(0, rows, chunk_rows)
                ]
            )
            .cpu()
            .numpy()
        )

    def rmatvec(values):
        values = torch.as_tensor(values, device="cuda", dtype=raw.dtype)
        product = torch.zeros_like(location)
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            product += basis(start, stop).T @ values[start:stop]
        return ((product - location * values.sum()) / spread).cpu().numpy()

    return matvec, rmatvec
