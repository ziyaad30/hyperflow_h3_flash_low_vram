"""Regression test for MiniMax-H3 original GGUF SwiGLU half ordering."""
import torch
import torch.nn.functional as F

from engine.transformer_block import h3_swiglu


def test_h3_swiglu_uses_gate_then_value():
    fused = torch.tensor([[2.0, -1.0, 5.0, 7.0]])
    gate, value = fused.chunk(2, dim=-1)
    expected = F.silu(gate) * value
    actual = h3_swiglu(fused)
    assert torch.equal(actual, expected)


def test_h3_swiglu_rejects_odd_width():
    try:
        h3_swiglu(torch.ones((2, 3)))
    except ValueError:
        return
    raise AssertionError("odd-width H3 SwiGLU input was accepted")
