import tilelang.language as T


def fp4_value(code):
    """Map the E2M1 exponent, mantissa and sign into BF16 bits."""
    magnitude = code & 7
    bits = T.if_then_else(
        magnitude < 2, magnitude * 0x3F00, ((magnitude // 2 + 126) << 7) | ((magnitude & 1) << 6)
    )
    return T.reinterpret(T.cast(bits | ((code & 8) << 12), "uint16"), "bfloat16")


def fp4_code(value):
    """E2M1 thresholds alternate strict comparisons for nearest-even rounding."""
    magnitude = T.abs(value)
    code = (
        T.cast(magnitude > 0.25, "uint32")
        + T.cast(magnitude >= 0.75, "uint32")
        + T.cast(magnitude > 1.25, "uint32")
        + T.cast(magnitude >= 1.75, "uint32")
        + T.cast(magnitude > 2.5, "uint32")
        + T.cast(magnitude >= 3.5, "uint32")
        + T.cast(magnitude > 5.0, "uint32")
    )
    return code | ((T.reinterpret(value, "uint32") >> 28) & 8)


def scale_offset(row, group, k):
    """A 128-by-4 scale tile interleaves four groups of 32 rows."""
    return (
        row // 128 * (k // 16) * 128
        + group // 4 * 512
        + row % 32 * 16
        + row % 128 // 32 * 4
        + group % 4
    )
