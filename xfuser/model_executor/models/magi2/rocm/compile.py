"""Stand-in for SandAI MagiCompiler.

By default every decorator is a pass-through, so MAGI-2 runs eager. With MAGI2_COMPILE=1,
``magi_compile`` on a module class compiles its forward with torch.compile (dynamic shapes), and
``magi_register_custom_op`` keeps the op opaque to the compiler (a graph break), as MagiCompiler's
subgraph boundaries do: attention and the MoE run their AITER kernels unchanged in between.
Methods (the turbo VAE decoder) are compiled only with MAGI2_COMPILE_VAE=1.
"""
import functools
import os

import torch


def _enabled(name: str = "MAGI2_COMPILE") -> bool:
    return os.environ.get(name, "0") == "1"


def _compile_class(cls):
    forward = cls.forward
    compiled = torch.compile(forward, dynamic=True)

    @functools.wraps(forward)
    def wrapped(self, *args, **kwargs):
        return compiled(self, *args, **kwargs)

    cls.forward = wrapped
    return cls


def magi_compile(*args, **kwargs):
    def deco(obj):
        if isinstance(obj, type):
            return _compile_class(obj) if _enabled() else obj
        return torch.compile(obj, dynamic=True) if _enabled("MAGI2_COMPILE_VAE") else obj

    if len(args) == 1 and not kwargs and callable(args[0]):
        return deco(args[0])
    return deco


def magi_register_custom_op(*args, **kwargs):
    def deco(fn):
        return torch.compiler.disable(fn, recursive=True) if _enabled() else fn

    if len(args) == 1 and not kwargs and callable(args[0]):
        return deco(args[0])
    return deco


class CompileConfig:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def __getattr__(self, name):
        return None
