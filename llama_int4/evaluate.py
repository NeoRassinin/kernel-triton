"""Measure BF16 and packed INT4 Llama on the WikiText-2 raw test split."""

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
import transformers
import triton
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .linear import quantize_llama_

MODEL = "unsloth/Llama-3.2-1B-Instruct"
MODEL_REV = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
DATASET = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
TEST_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def load_tokens():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    path = hf_hub_download(DATASET, TEST_FILE, repo_type="dataset", revision=DATA_REV)
    rows = parquet.read_table(path, columns=["text"]).column("text").to_pylist()
    text = "\n\n".join(rows)
    return tokenizer(text, add_special_tokens=False, return_tensors="pt", verbose=False).input_ids


def scoring_windows(length, context, stride):
    """Yield (window start, first target, window end) in absolute token offsets."""
    if length < 2 or not 1 <= stride < context:
        raise ValueError("Need at least two tokens and 1 <= stride < context")
    first_target = 1
    for start in range(0, length, stride):
        end = min(start + context, length)
        yield start, first_target, end
        if end == length:
            break
        first_target = end


@torch.inference_mode()
def perplexity(model, ids, context, stride):
    total_nll = torch.zeros((), dtype=torch.float64, device=ids.device)
    targets = 0
    for start, first, end in scoring_windows(ids.shape[1], context, stride):
        logits = model(ids[:, start:end], use_cache=False).logits[0]
        # Bound FP32 softmax memory for the 128k vocabulary.
        for pos in range(first, end, 128):
            stop = min(pos + 128, end)
            scores = logits[pos - start - 1:stop - start - 1].float()
            losses = F.cross_entropy(scores, ids[0, pos:stop], reduction="none")
            total_nll += losses.sum(dtype=torch.float64)
        targets += end - first
        del logits
    mean_nll = total_nll.item() / targets
    if not math.isfinite(mean_nll):
        raise ValueError("Non-finite language-model loss")
    return {"scored_tokens": targets, "mean_nll": mean_nll, "perplexity": math.exp(mean_nll)}


@torch.inference_mode()
def benchmark_prefill(model, ids, lengths, warmup, repeats):
    measurements = {}
    for length in lengths:
        prompt = ids[:, :length]
        for _ in range(warmup):
            model(prompt, use_cache=False)
        torch.cuda.synchronize(ids.device)
        samples = []
        for _ in range(repeats):
            before = perf_counter()
            model(prompt, use_cache=False)
            torch.cuda.synchronize(ids.device)
            samples.append(1000 * (perf_counter() - before))
        latency = median(samples)
        measurements[str(length)] = {
            "median_ms": latency,
            "tokens_per_second": 1000 * length / latency,
            "samples_ms": samples,
        }
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=1024)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument(
        "--methods", nargs="+", choices=["two_pass", "fused", "mse"], default=["two_pass", "mse"]
    )
    parser.add_argument("--max-tokens", type=int, help="evaluate only a prefix for a smoke test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.stride < args.context or min(args.lengths + [args.warmup, args.repeats]) < 1:
        parser.error("Require 1 <= stride < context and positive lengths, warmup and repeats")
    if args.max_tokens is not None and args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("A CUDA GPU with native BF16 support is required")
    ids = load_tokens()
    full_length = ids.shape[1]
    ids = ids[:, :args.max_tokens].to("cuda")
    if max(args.lengths) > ids.shape[1]:
        parser.error("Benchmark length exceeds the available token sequence")

    report = {
        "model": MODEL,
        "model_revision": MODEL_REV,
        "dataset": DATASET,
        "dataset_revision": DATA_REV,
        "split_file": TEST_FILE,
        "test_tokens": full_length,
        "evaluated_tokens": ids.shape[1],
        "context": args.context,
        "stride": args.stride,
        "batch_size": 1,
        "use_cache": False,
        "attention": "sdpa",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
    }
    for variant in ["bf16", *dict.fromkeys(args.methods)]:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=MODEL_REV, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("cuda").eval()
        if max(args.context, *args.lengths) > model.config.max_position_embeddings:
            parser.error("Window or benchmark length exceeds the model context")
        names = [] if variant == "bf16" else quantize_llama_(model, variant)
        print(f"Evaluating {variant} on {ids.shape[1]} tokens", flush=True)
        timing = benchmark_prefill(model, ids, args.lengths, args.warmup, args.repeats)
        quality = perplexity(model, ids, args.context, args.stride)
        report[variant] = {
            "prefill": timing,
            "quantized_linears": len(names),
            "quantized_lm_head": "lm_head" in names,
            **quality,
        }
        print(f"{variant} perplexity {quality['perplexity']:.4f}", flush=True)
        del model
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
