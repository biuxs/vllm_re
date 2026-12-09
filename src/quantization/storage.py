def storage_bytes(model):
    tensors = {id(t): t for t in (*model.parameters(), *model.buffers())}
    return sum(t.numel() * t.element_size() for t in tensors.values())


def conversion_report(scheme, before, model, replaced, skipped):
    return {
        "scheme": scheme,
        "activation_dtype": str(next(model.parameters()).dtype).split(".")[-1],
        "execution": {
            "none": "nn.Linear",
            "fp8": "W8A16 TileLang",
            "nvfp4": "W4A16 FlashInfer CuTe, E2M1 and group-16 E4M3 scales",
            "gptq": "W4A16 Marlin, symmetric group 128",
        }[scheme],
        "replaced": replaced,
        "skipped": skipped,
        "parameter_bytes_before": before,
        "parameter_and_quantized_buffer_bytes_after": storage_bytes(model),
    }
