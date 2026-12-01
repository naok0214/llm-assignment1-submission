"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model import Config, GPT, Block
from train import make_targets

def test_causal_masking_blocks_future_information():
    torch.manual_seed(0)

    model = GPT(Config(vocab_size = 16, context = 8, layers = 1, heads = 2, width = 16))
    model.eval()

    ids_a = torch.tensor([[1, 2, 3, 4]])
    ids_b = torch.tensor([[1, 2, 3, 9]])

    with torch.no_grad():
        logits_a, _ = model(ids_a)
        logits_b, _ = model(ids_b)

    # Earlier predictions must not depend on future token.

    torch.testing.assert_close(
        logits_a[:, :3, :],
        logits_b[:, :3, :],
        rtol = 0,
        atol = 1e-6,
    )

def test_targets_are_shifted_by_one_token():
    windows = torch.tensor([
        [10, 11, 12, 13],
        [20, 21, 22, 23],
    ])

    x, y = make_targets(windows)

    expected_x = torch.tensor([
        [10, 11, 12],
        [20, 21, 22],
    ])

    expected_y = torch.tensor([
        [11, 12, 13],
        [21, 22, 23],
    ])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)

def test_block_uses_gelu_in_ffn_branch_cpu():
    cfg = Config(
        vocab_size = 32,
        context = 8,
        layers = 1,
        heads = 2,
        width = 8,
        activation = "gelu",
    )

    block = Block(cfg).cpu().eval()

    # set controlled weights to isolate the FFN calculation.
    with torch.no_grad():
        block.attn.qkv.weight.zero_()
        block.attn.out.weight.zero_()

        block.gate.weight.zero_()
        block.up.weight.zero_()
        block.down.weight.zero_()

        block.gate.weight[0, 0] = 1.5
        block.up.weight[0, 1] = 1.0
        block.down.weight[0, 0] = 1.0

    x = torch.tensor([[
        [-2.0, 1.0, 0.3, -0.5, 0.0, 0.2, -0.1, 0.4],
        [2.0, 1.0, 0.3, -0.5, 0.0, 0.2, -0.1, 0.4],
    ]])

    cos = torch.ones(cfg.context, cfg.width // cfg.heads // 2)
    sin = torch.zeros_like(cos)

    actual = block(x, cos, sin)

    # calculate the expected result using GELU explicitly.

    h = block.ffn_norm(x)
    gate0 = 1.5 * h[..., 0]
    up0 = h[..., 1]

    expected_gelu = x.clone()
    expected_gelu[..., 0] = x[..., 0] + F.gelu(gate0) * up0

    expected_silu = x.clone()
    expected_silu[..., 0] = x[..., 0] + F.silu(gate0) * up0

    # The actual output must match GELU, not SiLU
    torch.testing.assert_close(actual, expected_gelu, atol = 1e-6, rtol = 1e-6)
    assert not torch.allclose(actual, expected_silu, atol = 1e-6, rtol = 1e-6)