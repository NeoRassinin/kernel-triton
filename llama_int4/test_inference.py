import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from .evaluate import perplexity, scoring_windows
from .linear import Int4Linear, quantize_llama_


class WikiTextScoringTest(unittest.TestCase):
    def test_overlap_scores_each_target_once(self):
        for length in (2, 4, 5, 7, 8, 12):
            for stride in (1, 2, 3):
                with self.subTest(length=length, stride=stride):
                    positions = []
                    for start, first, end in scoring_windows(length, 4, stride):
                        self.assertLess(start, first)
                        self.assertLessEqual(end - start, 4)
                        positions.extend(range(first, end))
                    self.assertEqual(positions, list(range(1, length)))

    def test_shift_and_token_weighted_loss(self):
        table = torch.tensor([[4., 1., -2.], [0., 2., 1.], [1., -1., 3.]])
        ids = torch.tensor([[0, 1, 1, 2, 0, 0, 0, 2, 1]])

        def model(inputs, *, use_cache):
            return SimpleNamespace(logits=table[inputs])

        result = perplexity(model, ids, context=4, stride=2)
        log_probs = table.double().log_softmax(dim=1)
        expected = -log_probs[ids[0, :-1], ids[0, 1:]].mean().item()
        self.assertEqual(result["scored_tokens"], ids.shape[1] - 1)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected), places=5)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
    "native CUDA BF16 required",
)
class Int4InferenceTest(unittest.TestCase):
    def test_linear_matches_unpacked_reference(self):
        layer = nn.Linear(32, 13, bias=True, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(3, 2, 32, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        for method in ("two_pass", "fused", "mse"):
            with self.subTest(method=method):
                packed_layer = Int4Linear.from_linear(layer, method)
                packed = packed_layer.packed
                nibbles = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1)
                q = ((nibbles ^ 8) - 8).flatten(1).float()
                expected = ((x.float() @ q.T) * packed_layer.scales + layer.bias.float()).bfloat16()
                torch.testing.assert_close(packed_layer(x), expected)
                self.assertEqual(packed_layer(x[0, 0]).shape, (13,))
                self.assertEqual(packed_layer(x[:, :0]).shape, (2, 0, 13))

    @torch.inference_mode()
    def test_tied_llama_forward_and_generation(self):
        config = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
            bos_token_id=1, eos_token_id=None, pad_token_id=0,
        )
        model = LlamaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
        embeddings = model.get_input_embeddings().weight
        self.assertIs(model.lm_head.weight, embeddings)
        original = model.lm_head.weight.detach().clone()
        linears = {name for name, layer in model.named_modules() if isinstance(layer, nn.Linear)}
        self.assertEqual(set(quantize_llama_(model)), linears)
        self.assertEqual(len(linears), 8)
        self.assertIs(model.get_input_embeddings().weight, embeddings)
        torch.testing.assert_close(embeddings, original)
        self.assertIsInstance(model.lm_head, Int4Linear)
        self.assertEqual(list(model.lm_head.named_parameters()), [])
        ids = torch.tensor([[1, 3, 5]], device="cuda")
        logits = model(ids, use_cache=False).logits
        self.assertEqual(logits.shape, (1, 3, 64))
        self.assertTrue(logits.isfinite().all().item())
        generated = model.generate(ids, max_new_tokens=2, do_sample=False)
        self.assertEqual(generated.shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
