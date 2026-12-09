import tilelang
import tilelang.language as T
import torch


@T.macro
def decode(W, tile, row, start, bn, bk, n, k):
    for i, j in T.Parallel(bn, bk):
        nr, kr = row + i, start + j
        if (nr < n) & (kr < k):
            tile[i, j] = T.cast(W[nr, kr], "bfloat16")
        else:
            tile[i, j] = 0


@tilelang.jit
def matmul(n, k, bm, bn, bk, split, full_input_tiles):
    m = T.dynamic("m")

    @T.prim_func
    def fp8_matmul(
        X: T.Tensor((m, k), "bfloat16"),
        W: T.Tensor((n, k), "float8_e4m3fn"),
        S: T.Tensor((1, n), "float32"),
        P: T.Tensor((T.dynamic("workspace"),), "float32"),
        Y: T.Tensor((m, n), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(m, bm), T.ceildiv(n, bn), split, threads=128) as (pm, pn, ps):
            xs = T.alloc_shared((bm, bk), "bfloat16")
            weights = T.alloc_shared((bn, bk), "bfloat16")
            acc = T.alloc_fragment((bm, bn), "float32")
            T.clear(acc)
            for step in T.Pipelined(T.ceildiv(k, bk * split), num_stages=2):
                start = (step * split + ps) * bk
                if full_input_tiles:
                    T.copy(X[pm * bm, start], xs)
                else:
                    for i, j in T.Parallel(bm, bk):
                        xs[i, j] = T.if_then_else(
                            (pm * bm + i < m) & (start + j < k), X[pm * bm + i, start + j], 0
                        )
                decode(W, weights, pn * bn, start, bn, bk, n, k)
                T.gemm(xs, weights, acc, transpose_B=True)
            for i, j in T.Parallel(bm, bn):
                if (pm * bm + i < m) & (pn * bn + j < n):
                    value = acc[i, j] * S[0, pn * bn + j]
                    if split == 1:
                        Y[pm * bm + i, pn * bn + j] = value
                    else:
                        P[(ps * m + pm * bm + i) * n + pn * bn + j] = value
        if split > 1:
            with T.Kernel(T.ceildiv(m * n, 256), threads=128) as block:
                pieces = T.alloc_fragment((split, 256), "float32")
                summed = T.alloc_fragment((256,), "float32")
                for s, j in T.Parallel(split, 256):
                    offset = block * 256 + j
                    pieces[s, j] = T.if_then_else(offset < m * n, P[s * m * n + offset], 0)
                T.reduce_sum(pieces, summed, dim=0)
                for j in T.Parallel(256):
                    offset = block * 256 + j
                    if offset < m * n:
                        Y[offset // n, offset % n] = summed[j]

    return fp8_matmul


@tilelang.jit
def gemv(n, k, bn, bk=256):

    @T.prim_func
    def fp8_gemv(
        X: T.Tensor((1, k), "bfloat16"),
        W: T.Tensor((n, k), "float8_e4m3fn"),
        S: T.Tensor((1, n), "float32"),
        Y: T.Tensor((1, n), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(n, bn), threads=128) as block:
            weights = T.alloc_fragment((bn, bk), "bfloat16")
            acc = T.alloc_fragment((bn, bk), "float32")
            summed = T.alloc_fragment((bn,), "float32")
            T.clear(acc)
            for step in T.serial(T.ceildiv(k, bk)):
                decode(W, weights, block * bn, step * bk, bn, bk, n, k)
                for i, j in T.Parallel(bn, bk):
                    acc[i, j] += T.if_then_else(
                        step * bk + j < k, weights[i, j] * T.cast(X[0, step * bk + j], "float32"), 0
                    )
            T.reduce_sum(acc, summed, dim=1)
            for i in T.Parallel(bn):
                if block * bn + i < n:
                    Y[0, block * bn + i] = summed[i] * S[0, block * bn + i]

    return fp8_gemv


@torch.library.custom_op("vllm_re::fp8_linear", mutates_args=("out",))
def _linear(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.shape
    n = out.shape[1]
    if m == 1:
        bn = 4 if n < 4096 else 8
        gemv(n, k, bn)(x, weight, scales, out)
        return
    large = m >= 512 or (m >= 128 and n >= 4096)
    if large:
        bm, bn = (64, 64) if n >= 4096 else (32, 128)
        bk = 64
    else:
        bm, bn = 16, 64
        bk = 128 if k >= 4096 else 64
    grid = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    target, limit = (512, 16) if bk == 128 and not large else (256, 8)
    split = 1 if large else max(1, min(limit, (target + grid - 1) // grid))
    split = 1 << (split - 1).bit_length()
    partial = torch.empty(split * m * n if split > 1 else 1, device=x.device, dtype=torch.float32)
    full_input_tiles = large and m % bm == 0 and k % bk == 0
    matmul(n, k, bm, bn, bk, split, full_input_tiles)(x, weight, scales, partial, out)


@_linear.register_fake
def _fake(x, weight, scales, out):
    return None


def linear(x, weight, scales, out=None):
    n = weight.shape[0]
    if out is None:
        out = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)
    _linear(x, weight, scales, out)
    return out
