"""A6W6 (MXFP6 activations and weights) GEMMs on AITER's FlyDSL 4-wave host GEMM, for the MAGI-2 linears
that --gemm_quantization fp6 selects (rocm/options.py).

The kernel (gemm_a6w6_4wave_host) and the FlyDSL helpers the MAGI-2 kernels share are on an AITER branch
(nholmber/aiter post-attn-mono) that released AITER does not have yet. Until they land, that checkout must be
at AITER_BRANCH_KERNELS (the deployment image mounts it there); its FlyDSL kernels directory is put first on
the installed AITER's aiter.ops.flydsl.kernels path, so those modules (and only those) come from it.
quant_mxfp6_gemm is the installed AITER's.

Quality: MXFP6 linear_proj input and weights were checked at 100 steps with mxfp6_fake.py
(visually the same video; below the bf16 run-to-run spread).
"""
import os

import torch

_compiled = {}


AITER_BRANCH_KERNELS = "/magi2/aiter-mk"


def enabled() -> bool:
    """linear_proj in A6W6 (--gemm_quantization fp6, linear_proj not kept high precision)."""
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().quant("linear_proj")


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

    root = AITER_BRANCH_KERNELS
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


def quantized(target: str) -> bool:
    """Whether a MAGI-2 quantization target (rocm/options.py QUANT_TARGETS) runs in A6W6."""
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().quant(target)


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
