"""MAGI-2-preview (SandAI) on xDiT.

The model, sampler and codecs are SandAI's inference code vendored under
``xfuser.model_executor.models.magi2``; this runner owns process-group setup, inputs and outputs.

Parallelism follows the reference: Ulysses context parallelism over all ranks (``--ulysses_degree``)
and expert parallelism for the multi-head MoE over the same ranks.

Weights: the ``sand-ai/MAGI-2-preview`` snapshot (``preview/``, ``text_encoder/``, ``vae/``,
``turbo_vae/``, ``stable-audio-open-1.0/``) is taken from ``MAGI2_CKPT_ROOT`` when set, and from the
Hugging Face cache otherwise (downloaded there on first use).
"""

import os
from typing import Optional

import torch
import torch.distributed as dist

from xfuser.config import xFuserArgs
from xfuser.core.distributed import get_world_group
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)
from xfuser.core.utils.runner_utils import log

_MAGI2_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "magi2")
_SECONDS = 10.0  # the only clip length the preview model supports

# Components that stay on the GPU by default: MI355X holds the whole model, the reference
# defaults (text encoder on CPU, preview roundtrip) target 80 GB GPUs.
_OFFLOAD_DEFAULTS = {
    "MAGI2_TEXT_ENC_OFFLOAD_MODE": "gpu",
    "MAGI2_PREVIEW_OFFLOAD_MODE": "gpu",
    "MAGI2_VAE_OFFLOAD_MODE": "gpu",
    "MAGI2_REFINER_OFFLOAD_MODE": "gpu",
}


def _refiner_size() -> Optional[tuple]:
    """MAGI2_REFINER=1 runs the refiner stage after the preview: (width, height) of the refined video,
    MAGI2_REFINER_SIZE=WxH (default 1920x1088, the reference's 1080p tier)."""
    if os.environ.get("MAGI2_REFINER", "0") != "1":
        return None
    w, h = os.environ.get("MAGI2_REFINER_SIZE", "1920x1088").lower().split("x")
    return int(w), int(h)


class _Magi2Pipe:
    """Holds the reference engine; not a diffusers pipeline."""

    def __init__(self, pipeline):
        self.magi2 = pipeline
        self.engine = pipeline.evaluator.inference_engine
        self.model = pipeline.model

    def components(self):
        return {"model": self.model}


@register_model("sand-ai/MAGI-2-preview")
@register_model("MAGI-2-preview")
class xFuserMagi2PreviewModel(xFuserModel):
    attention_heads = 24
    attention_head_dims = frozenset({128})

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        data_parallel_degree=False,
        use_vae_channels_last_format=False,
    )
    default_input_values = DefaultInputValues(
        height=512,
        width=896,
        num_inference_steps=100,
    )
    settings = ModelSettings(
        model_name="sand-ai/MAGI-2-preview",
        output_name="magi2_preview",
        model_output_type="video",
        fps=12,
    )

    def __init__(self, config: xFuserArgs) -> None:
        super().__init__(config)
        self._audio = None
        self._video_fps = None

    # ------------------------------------------------------------------ loading

    def _magi2_config(self):
        from xfuser.model_executor.models.magi2.common.magi2_config import load_config

        if not os.environ.get("MAGI2_CKPT_ROOT"):
            from huggingface_hub import snapshot_download

            os.environ["MAGI2_CKPT_ROOT"] = snapshot_download(self.settings.model_name)
        for key, value in _OFFLOAD_DEFAULTS.items():
            os.environ.setdefault(key, value)
        name = "magi2_refiner.json" if _refiner_size() else "magi2_preview.json"
        if _refiner_size():
            # The first rank gathers and decodes the 1080p video: keep the text encoder off it.
            os.environ.setdefault("MAGI2_TEXT_ENC_RANK", "last")
        cfg = load_config(os.path.join(_MAGI2_DIR, "configs", name))
        world = dist.get_world_size()
        cp = self.config.ulysses_degree or 1
        if cp != world:
            raise ValueError(f"MAGI-2 runs Ulysses over every rank: --ulysses_degree must be {world}, got {cp}")
        cfg.engine_config.cp_size = cp
        # The reference runs EP over every rank, which pads MAGI-2's 12 MoE heads to 16 on 8 ranks:
        # two ranks hold only padding. MAGI2_EP_SIZE=4 gives two replicas of 3 real heads per rank.
        ep = int(os.environ.get("MAGI2_EP_SIZE", world))
        if ep < 1 or world % ep:
            raise ValueError(f"MAGI2_EP_SIZE={ep} must divide the world size {world}")
        cfg.engine_config.ep_size = ep
        cfg.engine_config.seed = self.config.seed if getattr(self.config, "seed", None) is not None else 42
        return cfg

    def _load_model(self):
        from xfuser.model_executor.models.magi2.infra.distributed import (
            initialize_expert_parallel,
            initialize_model_parallel,
        )
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Pipeline

        from xfuser.core.distributed.parallel_state import initialize_model_parallel as xdit_model_parallel
        from xfuser.core.distributed.parallel_state import model_parallel_is_initialized

        cfg = self._magi2_config()
        torch.cuda.set_device(get_world_group().local_rank)
        if not model_parallel_is_initialized():
            # A diffusers pipeline gets these from DiTRuntimeState; this runner's runtime state is external.
            pc = self.engine_config.parallel_config
            xdit_model_parallel(
                data_parallel_degree=pc.dp_degree,
                classifier_free_guidance_degree=pc.cfg_degree,
                sequence_parallel_degree=pc.sp_degree,
                ulysses_degree=pc.ulysses_degree,
                ring_degree=pc.ring_degree,
                tensor_parallel_degree=pc.tp_degree,
                pipeline_parallel_degree=pc.pp_degree,
                fully_shard_degree=pc.fs_degree,
                vae_parallel_size=pc.vae_parallel_size,
                use_parallel_vae=pc.use_parallel_vae,
            )
        initialize_model_parallel(
            cp_size=cfg.engine_config.cp_size,
            distributed_timeout_minutes=cfg.engine_config.distributed_timeout_minutes,
        )
        if cfg.engine_config.ep_size > 1:
            initialize_expert_parallel(cfg.engine_config.ep_size)
        log(f"MAGI-2: cp={cfg.engine_config.cp_size} ep={cfg.engine_config.ep_size}")
        self._magi2_cfg = cfg
        return _Magi2Pipe(Magi2Pipeline(cfg))

    def _install_phase_timers(self, engine) -> None:
        """MAGI2_TIMING=1: time the engine's phases (synchronized) and print them per run."""
        import time

        self._phase_times = {}

        def wrap(obj, name):
            fn = getattr(obj, name)

            def timed(*args, **kwargs):
                torch.cuda.synchronize()
                t = time.perf_counter()
                out = fn(*args, **kwargs)
                torch.cuda.synchronize()
                self._phase_times[name] = self._phase_times.get(name, 0.0) + time.perf_counter() - t
                return out

            setattr(obj, name, timed)

        for name in ("get_text_embedding", "_encode_images", "decode_video", "decode_audio", "post_process",
                     "evaluate_magi2_refiner_with_latent"):
            wrap(engine, name)
        wrap(engine.sampler, "sample")

    def _enable_parallel_vae(self) -> None:
        """Decode the turbo VAE's windows on every context-parallel rank (it is loaded on the first only)."""
        from xfuser.model_executor.models.magi2.infra.distributed import psm
        from xfuser.model_executor.models.magi2.model.turbo_vaed import get_turbo_vaed
        from xfuser.model_executor.models.magi2.rocm import vae as rocm_vae

        engine = self.pipe.engine
        cfg = self._magi2_cfg.evaluation_config
        if not cfg.use_turbo_vae:
            log("MAGI2_PARALLEL_VAE needs the turbo VAE (use_turbo_vae); decoding on one rank")
            return
        if not hasattr(engine, "turbo_vae"):
            engine.turbo_vae = get_turbo_vaed(cfg.student_config, cfg.student_ckpt, engine.device, weight_dtype=engine.dtype)
        group = psm.get_parallel_group("cp")
        engine.decode_video = lambda latent: rocm_vae.decode_video(engine, latent, group)
        log(f"MAGI-2: turbo VAE decode over {dist.get_world_size(group)} ranks")

    def _get_runtime_state_pipeline(self):
        return None  # not a diffusers pipeline; xDiT keeps an external runtime state

    def _warm_text_encoder(self) -> None:
        """Encode a dummy prompt once at load time: the first call of the Qwen3.5 encoder in a process
        spends ~5-20 s on one-time setup (hipBLASLt heuristics per GEMM shape, torch op dispatch,
        MIOpen conv search, Triton JIT), which otherwise lands on the first request. MAGI2_WARM_TEXT_ENC=0
        skips it."""
        if os.environ.get("MAGI2_WARM_TEXT_ENC", "1") != "1":
            return
        import time

        t = time.perf_counter()
        engine = self.pipe.engine
        # Every rank: the source rank encodes, all ranks take the broadcast, so the group's RCCL
        # communicator (created lazily on the first collective) is set up here as well.
        engine.get_text_embedding(
            "A short warm-up prompt about a quiet forest, so the encoder's kernels are set up before the "
            "first request.")
        torch.cuda.synchronize()
        log(f"MAGI-2: text encoder and its broadcast warmed up in {time.perf_counter() - t:.1f} s")

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        from xfuser.model_executor.models.magi2.rocm import moe as rocm_moe
        from xfuser.model_executor.models.magi2.rocm import vae as rocm_vae

        from xfuser.model_executor.models.magi2.rocm import mxfp6_fake

        n = mxfp6_fake.fake_weights(self.pipe.model)
        if n:
            log(f"MAGI-2: {n} linear weights rounded through {mxfp6_fake.gemm_format()} (MAGI2_FAKE_MX_GEMM)")
        self._warm_text_encoder()

        if rocm_vae.enabled():
            self._enable_parallel_vae()

        if rocm_moe.backend() in ("aiter", "flydsl", "flydsl2"):
            from xfuser.model_executor.models.magi2.model.magi2_preview import CoreMultiHeadMoE

            # Convert the expert weights to AITER's layout now rather than inside the first step.
            for module in self.pipe.model.modules():
                if isinstance(module, CoreMultiHeadMoE) and module.has_real_moe_heads:
                    rocm_moe.prepare(module)

    def _set_eval_mode(self) -> None:
        self.pipe.model.eval()

    def _enable_options(self) -> None:
        pass

    def _decoding_vaes(self):
        return []

    def prepare_run(self, input_args: dict) -> None:
        pass  # no xDiT step schedules or VAE manager state to reset

    # ------------------------------------------------------------------ running

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if input_args["height"] % 16 or input_args["width"] % 16:
            raise ValueError("MAGI-2 needs height and width divisible by 16")

    def _preprocess_args_images(self, input_args: dict) -> dict:
        # The reference engine loads its own first-frame image from a path.
        self._validate_args(input_args)
        return input_args

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompt = input_args["prompt"]
        if isinstance(prompt, list):
            prompt = prompt[0]
        images = input_args.get("input_images") or []
        image = images[0] if images else None
        seed = input_args.get("seed", 42)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        engine = self.pipe.engine
        if os.environ.get("MAGI2_TIMING", "0") == "1":
            if not hasattr(self, "_phase_times"):
                self._install_phase_timers(engine)
            self._phase_times.clear()
        size = _refiner_size()
        refiner = {}
        if size:
            steps = int(os.environ.get("MAGI2_REFINER_STEPS", self._magi2_cfg.evaluation_config.magi2_refiner_num_inference_steps))
            refiner = dict(refiner_width=size[0], refiner_height=size[1], magi2_refiner_num_inference_steps=steps)
        sync_debug = os.environ.get("MAGI2_SYNC_DEBUG", "0") == "1" and dist.get_rank() == 0
        if sync_debug:
            # Count host-synchronizing CUDA calls by Python source line (rank 0, this run only).
            import collections
            import warnings

            sync_sites = collections.Counter()
            old_show = warnings.showwarning

            def show(message, category, filename, lineno, file=None, line=None):
                if "synchronizing" in str(message):
                    sync_sites[f"{filename}:{lineno}"] += 1
                else:
                    old_show(message, category, filename, lineno, file, line)

            warnings.showwarning = show
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
        video_np, audio_np = engine.evaluate(
            prompt=prompt,
            image=image,
            seconds=_SECONDS,
            preview_width=input_args["width"],
            preview_height=input_args["height"],
            br_num_inference_steps=input_args["num_inference_steps"],
            **refiner,
        )
        if sync_debug:
            torch.cuda.set_sync_debug_mode(0)
            warnings.showwarning = old_show
            for site, n in sync_sites.most_common(30):
                print(f"[magi2 sync] {n:6d}  {site}", flush=True)
        if os.environ.get("MAGI2_TIMING", "0") == "1":
            times = " ".join(f"{k}={v:.2f}s" for k, v in self._phase_times.items())
            print(f"[magi2 timing] rank {dist.get_rank()}: {times}", flush=True)
        self._audio = (audio_np, engine.audio_vae.sample_rate) if audio_np is not None else None
        # The refiner doubles the latent frames (2T - 1), so the clip plays at twice the frame rate.
        self._video_fps = float(self._magi2_cfg.evaluation_config.fps) * (2 if size else 1)
        if video_np is None:  # only the first context-parallel rank decodes
            return DiffusionOutput(pipe_args=input_args)
        return DiffusionOutput(videos=[video_np], pipe_args=input_args)

    def save_output(self, output: DiffusionOutput) -> None:
        if not output.videos:
            return
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Evaluator

        for index, (video, pipe_args) in enumerate(output.get_outputs()):
            prefix = f"{self.config.output_directory}/{self.get_output_name(pipe_args)}_{index}"
            Magi2Evaluator._save_video(video, prefix, _SECONDS, output_fps=self._video_fps)
            path = f"{prefix}.mp4"
            if self._audio is not None:
                Magi2Evaluator._mux_audio(prefix, self._audio[0], self._audio[1])
                path = f"{prefix}_av.mp4"
            log(f"Output video saved to {path}")
