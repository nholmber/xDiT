"""A6W6 (MXFP6 activations and weights) linear_proj on AITER's FlyDSL 4-wave host GEMM
(MAGI2_A6W6_PROJ=1).

The kernel (gemm_a6w6_4wave_host) is on an AITER branch that the container's AITER does not have
yet: MAGI2_A6W6_AITER points at that checkout (default /magi2/aiter-mk), and its FlyDSL kernels
directory is put first on the container AITER's aiter.ops.flydsl.kernels path, so those modules
(and only those) come from the branch. quant_mxfp6_gemm is the container AITER's.

Quality: MXFP6 linear_proj input and weights were checked at 100 steps with mxfp6_fake.py
(visually the same video; below the bf16 run-to-run spread).
"""
import os

import torch

_compiled = {}


def enabled() -> bool:
    return os.environ.get("MAGI2_A6W6_PROJ", "0") == "1"


def _kernels():
    import aiter.jit.utils.chip_info as chip_info
    import aiter.ops.flydsl.kernels as kpkg

    if not hasattr(chip_info, "get_cdna4_num_xcds"):
        # Newer AITER helper the branch's kernels import: gfx950 has 32 CUs per XCD.
        def get_cdna4_num_xcds(cu_num=None):
            cu_num = int(chip_info.get_cu_num() if cu_num is None else cu_num)
            if cu_num <= 0 or cu_num % 32:
                raise ValueError(f"CDNA4 CU count must be a positive multiple of 32, got {cu_num}")
            return cu_num // 32

        chip_info.get_cdna4_num_xcds = get_cdna4_num_xcds

    root = os.environ.get("MAGI2_A6W6_AITER", "/magi2/aiter-mk")
    kdir = os.path.join(root, "aiter", "ops", "flydsl", "kernels")
    if kdir not in kpkg.__path__:
        kpkg.__path__.insert(0, kdir)
    from aiter.ops.flydsl.kernels import gemm_a6w6_4wave_host as host
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    return host, _run_compiled


def _kernel(K: int):
    k = _compiled.get(K)
    if k is None:
        from aiter.jit.utils.chip_info import get_cu_num

        host, _ = _kernels()
        k = _compiled[K] = host.compile_a6w6_host_4w(K=K, num_cu=get_cu_num())
    return k


class A6W6Linear:
    """y = x @ w.T (bf16 out) with x and w in MXFP6. w [N, K] bf16, N % 256 == 0, K % 128 == 0."""

    def __init__(self, w: torch.Tensor):
        import aiter

        host, run = _kernels()
        self._run = run
        self.N, self.K = w.shape
        assert self.N % 256 == 0 and self.K % 128 == 0, w.shape
        self.b, self.b_scale = aiter.quant_mxfp6_gemm(w[host.host_weight_order(self.N).to(w.device)].contiguous())
        self.kernel = _kernel(self.K)
        self.ones = torch.ones(self.N, device=w.device)
        self.dummy = torch.zeros(1, device=w.device)

    def gemm(self, a, a_scale, m, out=None):
        import flydsl.expr as fx

        if out is None:
            out = torch.empty(m, self.N, dtype=torch.bfloat16, device=a.device)
        self._run(self.kernel, a.view(-1), self.b.view(-1), out.view(-1), a_scale.view(-1), self.b_scale.view(-1),
                  self.ones, self.dummy, self.dummy, self.dummy, m, self.N,
                  fx.Stream(torch.cuda.current_stream()))
        return out

    def __call__(self, x: torch.Tensor, out=None) -> torch.Tensor:
        import aiter

        a, a_scale = aiter.quant_mxfp6_gemm(x)
        return self.gemm(a, a_scale, x.shape[0], out)


def gemms_enabled() -> bool:
    """MAGI2_A6W6_GEMMS=1: the shared-weight layers' other bf16 GEMMs (K/V and Q projections, MoE split and
    merge, shared experts) on the A6W6 GEMM too (quality: 100-step MXFP6 fake-quant of all of them is
    visually the same as bf16)."""
    return os.environ.get("MAGI2_A6W6_GEMMS", "0") == "1"


def quant(x: torch.Tensor):
    """(A codes, A scales) of x [M, K] for A6W6Linear.gemm: quantize once, share across GEMMs."""
    import aiter

    return aiter.quant_mxfp6_gemm(x.contiguous())


def cached(owner, attr: str, w: torch.Tensor) -> "A6W6Linear":
    """The A6W6Linear of weight w [N, K], built once and kept on owner."""
    a6 = owner.__dict__.get(attr)
    if a6 is None:
        a6 = A6W6Linear(w.contiguous())
        owner.__dict__[attr] = a6
    return a6
