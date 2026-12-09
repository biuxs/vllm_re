import tilelang
import tilelang.language as T


def decode_splits(batch, kv_heads):
    grid = batch * kv_heads
    return 64 if grid < 16 else 16 if grid <= 128 else 4


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def quantize_store(heads, dim, k_stride, v_stride, dtype):
    tokens, capacity = T.dynamic("tokens"), T.dynamic("capacity")

    @T.prim_func
    def fp8_encode_store(
        K: T.StridedTensor((tokens, heads, dim), (k_stride, dim, 1), dtype),
        V: T.StridedTensor((tokens, heads, dim), (v_stride, dim, 1), dtype),
        Slots: T.Tensor((tokens,), "int32"),
        KC: T.Tensor((capacity, heads, dim), "float8_e4m3fn"),
        VC: T.Tensor((capacity, heads, dim), "float8_e4m3fn"),
        KS: T.Tensor((capacity, heads), "float32"),
        VS: T.Tensor((capacity, heads), "float32"),
    ):
        with T.Kernel(tokens, heads, threads=128) as (token, head):
            key = T.alloc_fragment((1, dim), "float32")
            value = T.alloc_fragment((1, dim), "float32")
            abs_key = T.alloc_fragment((1, dim), "float32")
            abs_value = T.alloc_fragment((1, dim), "float32")
            max_key = T.alloc_fragment((1,), "float32")
            max_value = T.alloc_fragment((1,), "float32")
            if Slots[token] >= 0:
                for i, j in T.Parallel(1, dim):
                    key[i, j], value[i, j] = K[token, head, j], V[token, head, j]
                    abs_key[i, j], abs_value[i, j] = T.abs(key[i, j]), T.abs(value[i, j])
                T.reduce_max(abs_key, max_key, dim=1)
                T.reduce_max(abs_value, max_value, dim=1)
                for i, j in T.Parallel(1, dim):
                    KC[Slots[token], head, j] = T.cast(
                        T.min(
                            T.max(key[i, j] / T.max(max_key[i] * (1.0 / 448.0), 1e-12), -448.0),
                            448.0,
                        ),
                        "float8_e4m3fn",
                    )
                    VC[Slots[token], head, j] = T.cast(
                        T.min(
                            T.max(value[i, j] / T.max(max_value[i] * (1.0 / 448.0), 1e-12), -448.0),
                            448.0,
                        ),
                        "float8_e4m3fn",
                    )
                for i in T.Parallel(1):
                    KS[Slots[token], head] = T.max(max_key[i] * (1.0 / 448.0), 1e-12)
                    VS[Slots[token], head] = T.max(max_value[i] * (1.0 / 448.0), 1e-12)

    return fp8_encode_store


@tilelang.jit
def paged_attention(heads, kv_heads, dim, block_size, q_stride, dtype, prefill, splits=1):
    """Apply K scales to scores and V scales to probabilities within each tile."""
    tokens, batch, capacity, pages = (
        T.dynamic(n) for n in ("tokens", "batch", "capacity", "pages")
    )
    group = heads // kv_heads
    bm, bn = (32, 64) if prefill else (16, 16)
    scale = dim**-0.5 * 1.4426950408889634
    workspace_elements = T.dynamic("workspace_elements")

    @T.prim_func
    def fp8_paged_attention(
        Q: T.StridedTensor((tokens, heads, dim), (q_stride, dim, 1), dtype),
        K: T.Tensor((capacity, kv_heads, dim), "float8_e4m3fn"),
        V: T.Tensor((capacity, kv_heads, dim), "float8_e4m3fn"),
        KS: T.Tensor((capacity, kv_heads), "float32"),
        VS: T.Tensor((capacity, kv_heads), "float32"),
        Tables: T.StridedTensor((batch, pages), (pages, 1), "int32"),
        Lengths: T.Tensor((batch + 1 if prefill else batch,), "int32"),
        Offsets: T.Tensor((batch + 1 if prefill else batch,), "int32"),
        Slots: T.Tensor((tokens,), "int32"),
        Output: T.Tensor((tokens, heads, dim), dtype),
        Workspace: T.Tensor((workspace_elements,), "float32"),
        max_query: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(max_query * group, bm) if prefill else T.ceildiv(group, bm),
            batch * kv_heads,
            splits,
            threads=128 if prefill else 64,
        ) as (tile, bh, split):
            row, head = bh // kv_heads, bh % kv_heads
            start = Offsets[row] if prefill else row
            qlen = Offsets[row + 1] - start if prefill else 1
            if tile * bm < qlen * group:
                length = (
                    Lengths[row + 1] - Lengths[row]
                    if prefill
                    else T.if_then_else(Slots[row] >= 0, Lengths[row], 0)
                )
                chunks = T.ceildiv(T.ceildiv(length, bn), splits)
                limit = T.min(length, length - qlen + T.ceildiv((tile + 1) * bm, group))
                qs = T.alloc_shared((bm, dim), dtype)
                ks = T.alloc_shared((bn, dim), dtype)
                vs = T.alloc_shared((bn, dim), dtype)
                ps = T.alloc_shared((bm, bn), dtype)
                kscale = T.alloc_shared((bn,), "float32")
                vscale = T.alloc_shared((bn,), "float32")
                scores = T.alloc_fragment((bm, bn), "float32")
                acc = T.alloc_fragment((bm, dim), "float32")
                maximum = T.alloc_fragment((bm,), "float32")
                previous = T.alloc_fragment((bm,), "float32")
                alpha = T.alloc_fragment((bm,), "float32")
                denominator = T.alloc_fragment((bm,), "float32")
                rowsum = T.alloc_fragment((bm,), "float32")
                for i, j in T.Parallel(bm, dim):
                    qs[i, j] = T.if_then_else(
                        (tile * bm + i) // group < qlen,
                        Q[
                            start + (tile * bm + i) // group,
                            head * group + (tile * bm + i) % group,
                            j,
                        ],
                        0,
                    )
                T.clear(acc)
                T.clear(denominator)
                T.fill(maximum, -1e30)
                for block in T.serial(
                    split * chunks, T.min((split + 1) * chunks, T.ceildiv(limit, bn))
                ):
                    for i, j in T.Parallel(bn, dim):
                        pos = block * bn + i
                        slot = Tables[row, pos // block_size] * block_size + pos % block_size
                        ks[i, j] = T.if_then_else(pos < length, T.cast(K[slot, head, j], dtype), 0)
                        vs[i, j] = T.if_then_else(pos < length, T.cast(V[slot, head, j], dtype), 0)
                    for i in T.Parallel(bn):
                        pos = block * bn + i
                        slot = Tables[row, pos // block_size] * block_size + pos % block_size
                        kscale[i] = T.if_then_else(pos < length, KS[slot, head], 0)
                        vscale[i] = T.if_then_else(pos < length, VS[slot, head], 0)
                    T.clear(scores)
                    T.gemm(qs, ks, scores, transpose_B=True)
                    for i, j in T.Parallel(bm, bn):
                        valid = (block * bn + j < length) & (
                            block * bn + j <= length - qlen + (tile * bm + i) // group
                        )
                        scores[i, j] = T.if_then_else(
                            valid, scores[i, j] * kscale[j] * scale, -1e30
                        )
                    T.copy(maximum, previous)
                    T.reduce_max(scores, maximum, dim=1, clear=False)
                    for i in T.Parallel(bm):
                        alpha[i] = T.exp2(previous[i] - maximum[i])
                    for i, j in T.Parallel(bm, bn):
                        valid = (block * bn + j < length) & (
                            block * bn + j <= length - qlen + (tile * bm + i) // group
                        )
                        scores[i, j] = T.if_then_else(valid, T.exp2(scores[i, j] - maximum[i]), 0)
                        ps[i, j] = scores[i, j] * vscale[j]
                    T.reduce_sum(scores, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        denominator[i] = denominator[i] * alpha[i] + rowsum[i]
                    for i, j in T.Parallel(bm, dim):
                        acc[i, j] *= alpha[i]
                    T.gemm(ps, vs, acc)
                for i, j in T.Parallel(bm, dim):
                    if (tile * bm + i) // group < qlen:
                        if splits == 1:
                            Output[
                                start + (tile * bm + i) // group,
                                head * group + (tile * bm + i) % group,
                                j,
                            ] = acc[i, j] / T.max(denominator[i], 1e-30)
                        else:
                            index = (row * heads + head * group + tile * bm + i) * splits + split
                            Workspace[index * dim + j] = acc[i, j]
                if splits > 1:
                    for i in T.Parallel(bm):
                        if tile * bm + i < group:
                            index = (row * heads + head * group + tile * bm + i) * splits + split
                            Workspace[batch * heads * splits * dim + index] = maximum[i]
                            Workspace[batch * heads * splits * (dim + 1) + index] = denominator[i]
        if splits > 1:
            with T.Kernel(batch, heads, threads=128) as (reduce_row, reduce_head):
                m = T.alloc_fragment((splits, dim), "float32")
                d = T.alloc_fragment((splits, dim), "float32")
                a = T.alloc_fragment((splits, dim), "float32")
                max_m = T.alloc_fragment((dim,), "float32")
                total = T.alloc_fragment((dim,), "float32")
                out = T.alloc_fragment((dim,), "float32")
                for s, j in T.Parallel(splits, dim):
                    index = (reduce_row * heads + reduce_head) * splits + s
                    m[s, j] = Workspace[batch * heads * splits * dim + index]
                T.reduce_max(m, max_m, dim=0)
                for s, j in T.Parallel(splits, dim):
                    factor = T.exp2(m[s, j] - max_m[j])
                    index = (reduce_row * heads + reduce_head) * splits + s
                    d[s, j] = Workspace[batch * heads * splits * (dim + 1) + index] * factor
                    a[s, j] = Workspace[index * dim + j] * factor
                T.reduce_sum(d, total, dim=0)
                T.reduce_sum(a, out, dim=0)
                for j in T.Parallel(dim):
                    Output[reduce_row, reduce_head, j] = out[j] / T.max(total[j], 1e-30)

    return fp8_paged_attention
