import tilelang
import tilelang.language as T
import torch

from .formats import fp4_code, fp4_value, scale_offset

EXACT = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}


@tilelang.jit(pass_configs=EXACT)
def _maximum(length, dtype, final):
    @T.prim_func
    def maximum(X: T.Tensor((length,), dtype), Y: T.Tensor((T.ceildiv(length, 4096),), "float32")):
        with T.Kernel(T.ceildiv(length, 4096), threads=128) as block:
            values = T.alloc_fragment((4096,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(4096):
                values[i] = T.if_then_else(
                    block * 4096 + i < length, T.abs(T.cast(X[block * 4096 + i], "float32")), 0
                )
            T.reduce_max(values, maximum, dim=0)
            Y[block] = (1.0 / T.max(maximum[0], 1e-12)) * 2688.0 if final else maximum[0]

    return maximum


def multiplier(weight):
    values = weight.reshape(-1)
    while True:
        count = (values.numel() + 4095) // 4096
        out = torch.empty(count, device=weight.device, dtype=torch.float32)
        _maximum(values.numel(), str(values.dtype).split(".")[-1], count == 1)(values, out)
        if count == 1:
            return out
        values = out


@tilelang.jit(pass_configs=EXACT)
def _fp8(k, dtype):
    n = T.dynamic("n")
    block = tilelang.math.next_power_of_2(k)

    @T.prim_func
    def encode_fp8(
        X: T.Tensor((n, k), dtype),
        W: T.Tensor((n, k), "float8_e4m3fn"),
        S: T.Tensor((n, 1), "float32"),
    ):
        with T.Kernel(n, threads=128) as row:
            values = T.alloc_fragment((block,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(block):
                values[i] = T.if_then_else(i < k, T.abs(T.cast(X[row, i], "float32")), 0)
            T.reduce_max(values, maximum, dim=0)
            S[row, 0] = T.max(maximum[0] * (1.0 / 448.0), 1e-12)
            for i in T.Parallel(block):
                if i < k:
                    W[row, i] = T.cast(
                        T.min(
                            T.max(
                                T.cast(X[row, i], "float32")
                                / T.max(maximum[0] * (1.0 / 448.0), 1e-12),
                                -448.0,
                            ),
                            448.0,
                        ),
                        "float8_e4m3fn",
                    )

    return encode_fp8


def encode_fp8(weight):
    n, k = weight.shape
    packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty((n, 1), device=weight.device, dtype=torch.float32)
    _fp8(k, str(weight.dtype).split(".")[-1])(weight, packed, scales)
    return packed, scales


@tilelang.jit(pass_configs=EXACT)
def _nvfp4(n, k, dtype):
    sf_size = ((n + 127) // 128) * 128 * (k // 16)

    @T.prim_func
    def encode_nvfp4(
        X: T.Tensor((n, k), dtype),
        Multiplier: T.Tensor((1,), "float32"),
        W: T.Tensor((n, k // 2), "uint8"),
        S: T.Tensor((sf_size,), "float8_e4m3fn"),
    ):
        with T.Kernel(n, T.ceildiv(k // 16, 16), threads=128) as (row, block):
            values = T.alloc_fragment((16, 16), "float32")
            absolute = T.alloc_fragment((16, 16), "float32")
            maximum = T.alloc_fragment((16,), "float32")
            scales = T.alloc_fragment((2, 16), "float32")
            codes = T.alloc_fragment((2, 16, 16), "uint32")
            errors = T.alloc_fragment((2, 16, 2), "float32")
            total = T.alloc_fragment((2, 16), "float32")
            candidate_codes = T.alloc_shared((2, 16, 16), "uint32")
            candidate_scales = T.alloc_shared((2, 16), "float32")
            candidate_errors = T.alloc_shared((2, 16), "float32")
            for i, j in T.Parallel(16, 16):
                col = block * 256 + i * 16 + j
                values[i, j] = T.if_then_else(col < k, T.cast(X[row, col], "float32"), 0)
                absolute[i, j] = T.abs(values[i, j])
            T.reduce_max(absolute, maximum, dim=1)
            for candidate, i in T.Parallel(2, 16):
                scales[candidate, i] = T.cast(
                    T.cast(
                        T.min(
                            maximum[i]
                            * T.fast_rcp(T.float32(6.0))
                            * Multiplier[0]
                            * T.if_then_else(candidate == 0, 1.5, 1.0),
                            448.0,
                        ),
                        "float8_e4m3fn",
                    ),
                    "float32",
                )
            for candidate, i, j in T.Parallel(2, 16, 16):
                inverse = T.if_then_else(
                    maximum[i] == 0, 0, T.fast_rcp(scales[candidate, i] * T.fast_rcp(Multiplier[0]))
                )
                codes[candidate, i, j] = T.if_then_else(
                    maximum[i] == 0, 0, fp4_code(values[i, j] * inverse)
                )
            T.copy(codes, candidate_codes)
            T.copy(scales, candidate_scales)
            T.clear(errors)
            for j in T.serial(8):
                for candidate, i, half in T.Parallel(2, 16, 2):
                    col = block * 256 + i * 16 + half * 8 + j
                    original = T.if_then_else(col < k, T.cast(X[row, col], "float32"), 0)
                    value = T.cast(
                        fp4_value(candidate_codes[candidate, i, half * 8 + j]), "float32"
                    )
                    scaled = T.call_pure_extern(
                        "float32", "__fmul_rn", value, candidate_scales[candidate, i]
                    )
                    restored = T.call_pure_extern(
                        "float32", "__fmul_rn", scaled, T.fast_rcp(Multiplier[0])
                    )
                    difference = T.call_pure_extern("float32", "__fsub_rn", restored, original)
                    error = T.call_pure_extern("float32", "__fmul_rn", difference, difference)
                    errors[candidate, i, half] = T.call_pure_extern(
                        "float32", "__fadd_rn", errors[candidate, i, half], error
                    )
            T.reduce_sum(errors, total, dim=2)
            T.copy(total, candidate_errors)
            for i, j in T.Parallel(16, 8):
                if block * 256 + i * 16 + j * 2 < k:
                    chosen = T.if_then_else(candidate_errors[0, i] < candidate_errors[1, i], 0, 1)
                    W[row, block * 128 + i * 8 + j] = T.cast(
                        candidate_codes[chosen, i, j * 2]
                        | (candidate_codes[chosen, i, j * 2 + 1] << 4),
                        "uint8",
                    )
            for i in T.Parallel(16):
                group = block * 16 + i
                if group < k // 16:
                    S[scale_offset(row, group, k)] = T.cast(
                        candidate_scales[
                            T.if_then_else(candidate_errors[0, i] < candidate_errors[1, i], 0, 1), i
                        ],
                        "float8_e4m3fn",
                    )

    return encode_nvfp4


def encode_nvfp4(weight, scale):
    n, k = weight.shape
    packed = torch.empty((n, k // 2), device=weight.device, dtype=torch.uint8)
    scales = torch.zeros(
        ((n + 127) // 128) * 128 * (k // 16), device=weight.device, dtype=torch.uint8
    )
    _nvfp4(n, k, str(weight.dtype).split(".")[-1])(
        weight, scale, packed, scales.view(torch.float8_e4m3fn)
    )
    return packed, scales
