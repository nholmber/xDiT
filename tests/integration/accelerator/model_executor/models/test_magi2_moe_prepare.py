"""MAGI-2's MX MoE weight prep (magi2/rocm/moe.py prepare_mx8 / prepare_mx6): chunked over experts, bit for bit."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.rocm


@pytest.fixture(scope="module", autouse=True)
def _gfx950_with_kernels():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip("requires gfx950")
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from xfuser.model_executor.models.magi2.rocm import a6w6_linear

    if not os.path.isdir(a6w6_linear.AITER_BRANCH_KERNELS):
        pytest.skip(f"requires the AITER FlyDSL kernels at {a6w6_linear.AITER_BRANCH_KERNELS}")
    a6w6_linear._kernels()


@pytest.mark.parametrize("fmt", ["mx8", "mx6"])
def test_prepare_matches_one_shot_and_releases_bf16(fmt):
    from xfuser.model_executor.models.magi2.rocm import moe

    mx8 = moe._mx_kernel(fmt)

    E, D, inter = moe.MX8_CHUNK * 2 + 32, 256, 1280  # two full chunks and a partial one
    torch.manual_seed(0)
    w = [torch.randn(E, D, inter, device="cuda").bfloat16(), torch.randn(E, D, inter, device="cuda").bfloat16(),
         torch.randn(E, inter, D, device="cuda").bfloat16()]
    expected = mx8.prepare(*w)
    module = SimpleNamespace(W_gate=torch.nn.Parameter(w[0].clone()), W_up=torch.nn.Parameter(w[1].clone()),
                             W_down=torch.nn.Parameter(w[2].clone()))
    moe.prepare_mx8(module, fmt)
    assert len(module._mx8) == len(expected)
    for got, ref in zip(module._mx8, expected):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert all(getattr(module, n).numel() == 0 for n in ("W_gate", "W_up", "W_down"))
    moe.prepare_mx8(module, fmt)  # a second call keeps the prepared weights
    assert torch.equal(module._mx8[0].view(torch.uint8), expected[0].view(torch.uint8))
