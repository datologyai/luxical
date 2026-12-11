"""Tests for the shared two-layer ReLU model."""

import torch

from embeval.small_nn_modeling import TwoLayerReLUNet, TwoLayerReLUNetConfig


def test_forward_output_shape() -> None:
    config = TwoLayerReLUNetConfig(input_dim=64, hidden_dim=32)
    model = TwoLayerReLUNet(config)
    x = torch.randn(10, 64)
    out = model(x)
    assert out.shape == (10, 1)
