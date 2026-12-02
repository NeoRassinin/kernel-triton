from importlib import import_module

import torch
from torch import nn

# The existing project directories are not valid Python identifiers.
quantize_fp16_to_int4_packed = import_module(
    "1_int4-quantization.quantize_int4"
).quantize_fp16_to_int4_packed
matmul_bf16_int4 = import_module("bf16-int4-matmul.bf16_int4_matmul").matmul_bf16_int4


class Int4Linear(nn.Module):
    """Inference-only linear layer with BF16 activations and packed INT4 weights."""

    def __init__(self, packed, scales, bias=None):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)
        self.out_features, half_width = packed.shape
        self.in_features = 2 * half_width

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer, method="two_pass"):
        weight = layer.weight
        if not weight.is_cuda or weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Expected a CUDA linear layer with BF16 or FP16 weights")
        if layer.in_features % 2 or min(weight.shape) == 0:
            raise ValueError("INT4 packing requires nonempty weights of even input width")
        with torch.cuda.device(weight.device):
            packed, scales = quantize_fp16_to_int4_packed(weight, method=method)
        bias = None if layer.bias is None else layer.bias.detach().to(torch.float32)
        return cls(packed, scales, bias).eval()

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last input dimension {self.in_features}")
        matrix = x.reshape(-1, self.in_features)
        if self.bias is None:
            output = matmul_bf16_int4(matrix, self.packed, self.scales)
        else:
            output = matmul_bf16_int4(matrix, self.packed, self.scales, out_dtype=torch.float32)
            output = (output + self.bias).to(torch.bfloat16)
        return output.reshape(*x.shape[:-1], self.out_features)


def quantize_llama_(model, method="two_pass"):
    """Replace every nn.Linear (including lm_head) in place and return its names.

    Load the model in BF16 on a BF16-capable CUDA GPU before conversion.
    The input embedding keeps its original weights even if lm_head was tied.
    """
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("Expected a Llama model")
    embedding = model.get_input_embeddings().weight
    if embedding.dtype != torch.bfloat16 or not embedding.is_cuda:
        raise ValueError("Move the Llama model to CUDA in BF16 before converting its linear layers")
    replacements = {
        name: Int4Linear.from_linear(layer, method)
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
    }
    for name, layer in replacements.items():
        model.set_submodule(name, layer)
    return list(replacements)
