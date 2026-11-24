import torch
from typing import Optional, Union, Dict, Any, Tuple

from diffusers.models.transformers.transformer_wan import WanAttnProcessor
from diffusers.models.transformers.transformer_wan import WanAttention
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from xfuser.model_executor.layers.usp import (
    USP,
    _ft_c_output_all_to_all,
    attention,
    usp_fused_a2a_input_k,
    usp_fused_a2a_input_q,
    usp_fused_a2a_input_v,
)
from xfuser.core.distributed.attention_a2a import (
    fused_a2a_pad_multiple,
    get_fused_a2a_hadamard_placement,
    get_fused_a2a_mode,
    get_fused_a2a_profile,
    use_fused_a2a_interleave,
)
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.core.distributed import (
    get_sequence_parallel_world_size,
    get_sequence_parallel_rank,
    get_ulysses_parallel_world_size,
    get_ring_parallel_world_size,
    get_sp_group,
    get_runtime_state,
)
from xfuser.model_executor.layers.attention_processor import xFuserAttentionProcessorRegister
from xfuser.model_executor.models.transformers.transformers_utils import local_sp_pad_rows, zero_sp_pad_rows_hook
from xfuser.envs import PACKAGES_CHECKER
from xfuser.core.vsa_attention import jenga_scheduled_drop_rate
from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import (
    fused_qk_norm_rope,
    fused_qk_norm_rope_packed,
    wan_flydsl_hadamard,
    _HAS_FLYDSL,
)
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.layers.monokernel import MONOKERNEL, MONOKERNEL_HADAMARD, MONOKERNEL_PROFILES
from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear
from xfuser.model_executor.layers.aiter_int8_linear import (
    EPILOGUE_PREP,
    quantize_shared_input,
    rope_pairs,
    xFuserAiterInt8Linear,
)

env_info = PACKAGES_CHECKER.get_packages_info()
HAS_LONG_CTX_ATTN = env_info["has_long_ctx_attn"]


def _project(linear, hidden_states, shared):
    return linear(hidden_states) if shared is None else linear(hidden_states, quantized=shared)


def _norm_affine(norm, mul, add):
    """A LayerNorm's own affine folded into the following per-channel ``* mul + add``."""
    weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
    if weight is None:
        return mul, add
    bias = 0.0 if bias is None else bias.float()
    return weight.float() * mul, bias * mul + add


def fused_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    """WanTransformerBlock.forward with its residual + LayerNorm sites straight into the next
    GEMM's MXFP6 A (XDIT_FUSED_NORMS=1): norm1 + modulation into the pre-attention
    monokernel, norm2 into the cross-attention Q projection, norm3 + modulation into the
    fused FFN (``layers/fused_norms.py``). The three residuals run in GEMM epilogues: the
    self-attention output projection's (with the post-attention monokernel; otherwise in
    torch), the cross-attention output projection's and FFN down's; the cross-attention
    Q projection's bias runs in its epilogue too."""
    if temb.ndim == 4 or hidden_states.shape[0] != 1 or isinstance(self.norm2, torch.nn.Identity):
        return self._unfused_forward(hidden_states, encoder_hidden_states, temb, rotary_emb)
    from xfuser.model_executor.layers.fused_ffn import fused_ffn_prequantized

    # The six AdaLN vectors in one kernel, each consumer taking a contiguous [D] row.
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = torch.ops.xfuser.adaln_modulation(
        self.scale_shift_table, temb
    ).unbind(0)
    flat = lambda t: t.reshape(-1)
    ones = torch.ones_like(flat(gate_msa))
    zeros = torch.zeros_like(ones)

    def modulated_norm(norm, x, scale, shift):
        """MXFP6 A of norm(x) * (1 + scale) + shift; the kernel adds the 1 when the norm has no affine."""
        if getattr(norm, "weight", None) is None:
            return torch.ops.xfuser.norm_quant(x, flat(scale), flat(shift), norm.eps, True)
        mul, add = _norm_affine(norm, 1 + flat(scale), flat(shift))
        return torch.ops.xfuser.norm_quant(x, mul, add, norm.eps)

    # 1. Self-attention: norm1 + modulation -> the monokernel's MXFP6 input.
    a1 = modulated_norm(self.norm1, hidden_states, scale_msa, shift_msa)
    # The gated residual comes back with the output (in the post-attention monokernel's epilogue).
    hidden_states = self.attn1.processor(
        self.attn1, hidden_states, None, None, rotary_emb, prequantized=a1,
        residual_gate=(hidden_states, flat(gate_msa)),
    )

    # 2. Cross-attention: norm2 -> the Q projection's MXFP6 input.
    if getattr(self.norm2, "weight", None) is not None and getattr(self.norm2, "bias", None) is not None:
        a2, s2 = torch.ops.xfuser.norm_quant(hidden_states, self.norm2.weight, self.norm2.bias, self.norm2.eps)
    else:
        mul, add = _norm_affine(self.norm2, ones, zeros)
        a2, s2 = torch.ops.xfuser.norm_quant(hidden_states, mul, add, self.norm2.eps)
    # The residual comes back with the output (in the output projection's epilogue).
    hidden_states = self.attn2.processor(
        self.attn2, hidden_states, encoder_hidden_states, None, None, prequantized=(a2, s2),
        residual_gate=(hidden_states, None),
    )

    # 3. Feed-forward: norm3 + modulation -> the fused FFN's MXFP6 input.
    a3, s3 = modulated_norm(self.norm3, hidden_states, c_scale_msa, c_shift_msa)
    # The FFN's gated residual runs in FFN down's epilogue.
    return fused_ffn_prequantized(self.ffn, a3, s3, hidden_states, residual=hidden_states, gate=flat(c_gate_msa))


@xFuserAttentionProcessorRegister.register(WanAttnProcessor)
class xFuserWanAttnProcessor(WanAttnProcessor):
    def __init__(
        self,
        use_ulysses_parallel_attention: bool = True,
        is_cross_attention: bool = False,
        attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if use_ulysses_parallel_attention:
            self.attention_function = USP
        else:
            self.attention_function = attention
        self.is_cross_attention = is_cross_attention
        # attention_kwargs is the shared, mutable dict used by sparse backends
        # (SSTA / sparge) to receive layout info like `thw`. Cross-attention and
        # the I2V image-context sub-call below are dense, so they don't read it.
        self.attention_kwargs = attention_kwargs if attention_kwargs is not None else {}

    def _project_query(self, attn: "WanAttention", hidden_states: torch.Tensor, prequantized=None):
        if prequantized is None:
            return attn.to_q(hidden_states)
        if hasattr(attn.to_q, "weight_packed_host") and attn.to_q.bias is not None:
            from xfuser.model_executor.layers.fused_ffn import host_linear

            return host_linear(attn.to_q, prequantized, hidden_states)
        return attn.to_q(hidden_states, quantized=prequantized)

    def _get_qkv_projections(
        self, attn: "WanAttention", hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor,
        prequantized=None,
    ):
        if prequantized is not None:
            # Cross-attention with its Q input packed (XDIT_FUSED_NORMS): K/V from the text.
            if encoder_hidden_states is None or not hasattr(attn.to_q, "weight_packed"):
                raise RuntimeError("a prequantized input is for the MXFP6 cross-attention Q projection")
            if hasattr(attn.to_q, "weight_packed_host") and attn.to_q.bias is not None:
                from xfuser.model_executor.layers.fused_ffn import host_linear

                query = host_linear(attn.to_q, prequantized, hidden_states)
            else:
                query = attn.to_q(hidden_states, quantized=prequantized)
            if attn.fused_projections:
                key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
            else:
                key, value = attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)
            return query, key, value
        # encoder_hidden_states is only passed for cross-attention
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        if attn.fused_projections:
            if attn.cross_attention_dim_head is None:
                # In self-attention layers, we can fuse the entire QKV projection into a single linear
                query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            else:
                # In cross-attention layers, we can only fuse the KV projections into a single linear
                query = attn.to_q(hidden_states)
                key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        elif encoder_hidden_states is hidden_states:
            shared = quantize_shared_input((attn.to_q, attn.to_k, attn.to_v), hidden_states)
            query = _project(attn.to_q, hidden_states, shared)
            key = _project(attn.to_k, hidden_states, shared)
            value = _project(attn.to_v, hidden_states, shared)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)
        return query, key, value

    def _get_added_kv_projections(self, attn: "WanAttention", encoder_hidden_states_img: torch.Tensor):
        if attn.fused_projections:
            key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
        else:
            key_img = attn.add_k_proj(encoder_hidden_states_img)
            value_img = attn.add_v_proj(encoder_hidden_states_img)
        return key_img, value_img

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        prequantized: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        residual_gate: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """``prequantized`` (XDIT_FUSED_NORMS): the projection input as ``quant_mxfp6_gemm``
        packs it; ``hidden_states`` then only gives the shape. ``residual_gate`` ``(res,
        gate)`` (self-attention on the monokernel only): returns ``bf16(res + gate * out)``,
        in the post-attention monokernel's epilogue when it runs."""
        if get_fused_a2a_mode() > 0 and not self.is_cross_attention:
            return self._call_attention_a2a(
                attn,
                hidden_states,
                encoder_hidden_states,
                rotary_emb,
                prequantized,
                residual_gate,
            )

        return self._call_standard(
            attn,
            hidden_states,
            encoder_hidden_states,
            rotary_emb,
            prequantized,
            residual_gate,
        )

    def _call_standard(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]],
        prequantized: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        residual_gate: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        backend = None
        if self.is_cross_attention:
            # We allow specifying a different backend for cross-attention than the main attention backend
            # as some backends may have too much overhead for cross-attention.
            backend = get_runtime_state().get_cross_attention_backend()

        activation_dtype = hidden_states.dtype
        encoder_hidden_states, encoder_hidden_states_img = self._split_i2v_context(
            attn,
            encoder_hidden_states,
        )
        from xfuser.model_executor.layers.cross_kv_cache import ACTIVE as CROSS_KV_STORE, _MODULES

        if (
            CROSS_KV_STORE
            and self.is_cross_attention
            and encoder_hidden_states is not None
            and rotary_emb is None
            and id(attn) in _MODULES
        ):
            # XDIT_CROSS_KV_CACHE: the text K (normalized) and V are the same every step.
            query = self._project_query(attn, hidden_states, prequantized)
            key, value = torch.ops.xfuser.cross_kv_cached(encoder_hidden_states, id(attn))
            query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            hidden_states_img = self._call_i2v_attention(attn, query, encoder_hidden_states_img, backend, activation_dtype)
            hidden_states = self.attention_function(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                backend=backend,
                attention_kwargs=self.attention_kwargs,
                head_balance_layer=attn,
                attn_layer=None,
            ).transpose(1, 2)
            return self._finish_attention(attn, hidden_states, activation_dtype, hidden_states_img, residual_gate)

        query, key, value = self._get_qkv_projections(attn, hidden_states, encoder_hidden_states, prequantized)

        # Collapse norm_q -> norm_k -> apply_rotary_emb(q) -> apply_rotary_emb(k)
        # into a single FlyDSL kernel: inductor cannot fuse RoPE into the norm
        # (the RMS reduction sits between them) and the reference RoPE writes
        # through two stride-2 scatters, so the reference is four uncoalesced
        # bandwidth-bound passes over a [1, S, H*D] bf16 tensor.  FlyDSL is used
        # automatically when importable (no env flag, no Triton path); the entry
        # self-falls-back to the diffusers reference for out-of-envelope shapes.
        # value carries no norm/rope -- it just needs the head split.
        if _HAS_FLYDSL and rotary_emb is not None:
            query, key = fused_qk_norm_rope(
                query,
                key,
                attn.norm_q,
                attn.norm_k,
                rotary_emb[0],
                rotary_emb[1],
                attn.heads,
            )
            value = value.unflatten(2, (attn.heads, -1))
        else:
            query, key, value = self._qk_norm_rope_reference(attn, query, key, value, rotary_emb)

        hidden_states_img = self._call_i2v_attention(
            attn,
            query,
            encoder_hidden_states_img,
            backend,
            activation_dtype,
        )
        hidden_states = self.attention_function(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            backend=backend,
            attention_kwargs=self.attention_kwargs,
            head_balance_layer=attn,
            attn_layer=None if self.is_cross_attention else attn,
        ).transpose(1, 2)

        return self._finish_attention(
            attn,
            hidden_states,
            activation_dtype,
            hidden_states_img,
            residual_gate,
        )

    def _call_attention_a2a(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]],
        prequantized: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        residual_gate: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.attention_function is not USP:
            raise RuntimeError("Attention A2A requires USP")
        if encoder_hidden_states is not None or attn.add_k_proj is not None:
            raise RuntimeError("Attention A2A supports Wan self-attention only")
        if rotary_emb is None or not _HAS_FLYDSL:
            raise RuntimeError("Attention A2A requires the Wan FlyDSL preprocessing path")
        if get_ulysses_parallel_world_size() <= 1 or get_ring_parallel_world_size() != 1:
            raise RuntimeError("Attention A2A requires Ulysses-only sequence parallelism")
        if get_runtime_state().runtime_config.use_sparseattn_head_balance:
            raise RuntimeError("Attention A2A does not support sparse-attention head balancing")

        activation_dtype = hidden_states.dtype
        hadamard_placement = get_fused_a2a_hadamard_placement()
        valid_kv_len = self.attention_kwargs.get("valid_kv_len")
        pending = None
        interleave = use_fused_a2a_interleave() and not attn.fused_projections

        qkv = getattr(attn, "to_qkv", None)
        mono_gemm = None
        if isinstance(qkv, xFuserAiterInt8Linear):
            mono_gemm = "int8"
        elif isinstance(qkv, xFuserMXFP6Linear) and hasattr(qkv, "weight_packed_host"):
            mono_gemm = "a6w6"
        if (
            MONOKERNEL
            and attn.fused_projections
            and mono_gemm is not None
            and hadamard_placement in MONOKERNEL_HADAMARD
            and get_fused_a2a_profile() in MONOKERNEL_PROFILES
        ):
            # One launch: the fused Q/K/V projection with the Q/K prep, the scale exchange,
            # the profile's quantization and the SDMA input hop; then the packed MHA.
            x_2d = hidden_states.reshape(-1, qkv.in_features).contiguous()
            if mono_gemm == "a6w6":
                if prequantized is not None:
                    x_quantized, x_scale = prequantized
                else:
                    x_quantized, x_scale = torch.ops.xfuser.mxfp6_quantize(x_2d)
                weight, weight_scale = qkv.weight_packed_host, qkv.weight_scale_host
            else:
                if prequantized is not None:
                    raise RuntimeError("a prequantized MXFP6 input needs the A6W6 monokernel")
                x_quantized, x_scale = torch.ops.xfuser.aiter_int8_quantize_rows(x_2d)
                weight, weight_scale = qkv.weight_int8, qkv.weight_scale
            pairs = self.attention_kwargs.get("rope_pairs")
            if pairs is None:
                pairs = rope_pairs(rotary_emb[0], rotary_emb[1], qkv.out_features // (3 * attn.heads))
            cos_pairs, sin_pairs = pairs
            eps = attn.norm_q.eps if attn.norm_q.eps is not None else torch.finfo(torch.float32).eps
            # Wan's prep: RMSNorm across all heads, interleaved RoPE, the projection's bias
            # and the profile's Q/K Hadamard.
            from xfuser.model_executor.layers.monokernel import POST_ATTN_MONO, SDMA_OUTPUT_OVERLAP

            out = attn.to_out[0]
            if POST_ATTN_MONO and hasattr(out, "weight_packed_host"):
                # The post-attention monokernel: the output exchange and the output projection, bias included.
                hidden_states = torch.ops.xfuser.monokernel_attention_projected(
                    x_quantized, x_scale, weight, weight_scale, qkv.bias, attn.norm_q.weight, attn.norm_k.weight,
                    cos_pairs, sin_pairs, attn.heads, "rms_across_heads", "interleaved",
                    hadamard_placement == "preprocess", eps, valid_kv_len, get_fused_a2a_profile(), x_2d.shape[0],
                    qkv.in_features, mono_gemm, out.weight_packed_host, out.weight_scale_host, out.bias,
                    *(residual_gate if residual_gate is not None else ()),
                )
                return attn.to_out[1](hidden_states.to(activation_dtype))
            output = torch.ops.xfuser.monokernel_attention(
                x_quantized,
                x_scale,
                weight,
                weight_scale,
                qkv.bias,
                attn.norm_q.weight,
                attn.norm_k.weight,
                cos_pairs,
                sin_pairs,
                attn.heads,
                "rms_across_heads",
                "interleaved",
                hadamard_placement == "preprocess",
                eps,
                valid_kv_len,
                get_fused_a2a_profile(),
                x_2d.shape[0],
                qkv.in_features,
                mono_gemm,
            )
            if not SDMA_OUTPUT_OVERLAP:  # with the overlap the op already ran the output all-to-all
                output = _ft_c_output_all_to_all(output.transpose(1, 2)).transpose(1, 2)
            return self._finish_attention(attn, output, activation_dtype, None, residual_gate)

        if prequantized is not None:
            raise RuntimeError("a prequantized input needs the A6W6 monokernel path (XDIT_FUSED_NORMS)")
        epilogue_prep = (
            interleave
            and EPILOGUE_PREP
            and hadamard_placement == "preprocess"
            and all(isinstance(m, xFuserAiterInt8Linear) for m in (attn.to_q, attn.to_k))
        )
        if epilogue_prep:
            # Norm weight, RoPE and Hadamard run in the projection GEMM's epilogue; the
            # A2A push applies the per-row RMS factor.
            shared = quantize_shared_input((attn.to_q, attn.to_k, attn.to_v), hidden_states)
            head_dim = attn.to_q.out_features // attn.heads
            cos_pairs, sin_pairs = rope_pairs(rotary_emb[0], rotary_emb[1], head_dim)
            query, factor = attn.to_q.forward_prep(hidden_states, shared, attn.norm_q, cos_pairs, sin_pairs)
            query = query.unflatten(2, (attn.heads, -1))
            pending = usp_fused_a2a_input_q(query, valid_kv_len, row_scale=factor)
            key, factor = attn.to_k.forward_prep(hidden_states, shared, attn.norm_k, cos_pairs, sin_pairs)
            key = key.unflatten(2, (attn.heads, -1))
            pending = usp_fused_a2a_input_k(key, pending, valid_kv_len, row_scale=factor)
            value = _project(attn.to_v, hidden_states, shared).unflatten(2, (attn.heads, -1))
            pending = usp_fused_a2a_input_v(value, pending, valid_kv_len)
        elif interleave:
            # Submit each role on the transport stream while the next
            # projection is still running on the compute stream.
            shared = quantize_shared_input((attn.to_q, attn.to_k, attn.to_v), hidden_states)
            query = _project(attn.to_q, hidden_states, shared)
            query, _ = fused_qk_norm_rope(
                query,
                query,
                attn.norm_q,
                attn.norm_q,
                rotary_emb[0],
                rotary_emb[1],
                attn.heads,
                single_role=True,
                apply_hadamard=hadamard_placement == "preprocess",
            )
            if hadamard_placement == "epilogue":
                query = wan_flydsl_hadamard(query)
            pending = usp_fused_a2a_input_q(query, valid_kv_len)

            key = _project(attn.to_k, hidden_states, shared)
            key, _ = fused_qk_norm_rope(
                key,
                key,
                attn.norm_k,
                attn.norm_k,
                rotary_emb[0],
                rotary_emb[1],
                attn.heads,
                single_role=True,
                apply_hadamard=hadamard_placement == "preprocess",
            )
            if hadamard_placement == "epilogue":
                key = wan_flydsl_hadamard(key)
            pending = usp_fused_a2a_input_k(key, pending, valid_kv_len)

            value = _project(attn.to_v, hidden_states, shared).unflatten(2, (attn.heads, -1))
            pending = usp_fused_a2a_input_v(value, pending, valid_kv_len)
        else:
            query, key, value = self._get_qkv_projections(attn, hidden_states, None)
            query, key = fused_qk_norm_rope(
                query,
                key,
                attn.norm_q,
                attn.norm_k,
                rotary_emb[0],
                rotary_emb[1],
                attn.heads,
                apply_hadamard=hadamard_placement == "preprocess",
            )
            if hadamard_placement == "epilogue":
                query = wan_flydsl_hadamard(query)
                key = wan_flydsl_hadamard(key)
            # A fused Q/K/V projection leaves V a strided slice; the input hop reads whole rows.
            value = value.unflatten(2, (attn.heads, -1)).contiguous()

        output = self.attention_function(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            backend=None,
            attention_kwargs=self.attention_kwargs,
            head_balance_layer=attn,
            attn_layer=attn,
            attention_a2a_enabled=True,
            attention_a2a_pending=pending,
        ).transpose(1, 2)
        return self._finish_attention(attn, output, activation_dtype)

    @staticmethod
    def _split_i2v_context(attn, encoder_hidden_states):
        if attn.add_k_proj is None:
            return encoder_hidden_states, None
        # 512 is the context length of the text encoder, hardcoded for now.
        image_context_length = encoder_hidden_states.shape[1] - 512
        return (
            encoder_hidden_states[:, image_context_length:],
            encoder_hidden_states[:, :image_context_length],
        )

    def _call_i2v_attention(
        self,
        attn,
        query,
        encoder_hidden_states_img,
        backend,
        activation_dtype,
    ):
        if encoder_hidden_states_img is None:
            return None
        key_img, value_img = self._get_added_kv_projections(attn, encoder_hidden_states_img)
        key_img = attn.norm_added_k(key_img)
        key_img = key_img.unflatten(2, (attn.heads, -1))
        value_img = value_img.unflatten(2, (attn.heads, -1))
        output = self.attention_function(
            query.transpose(1, 2),
            key_img.transpose(1, 2),
            value_img.transpose(1, 2),
            backend=backend,
            attention_kwargs=self.attention_kwargs,
        ).transpose(1, 2)
        return output.flatten(2, 3).to(activation_dtype)

    @staticmethod
    def _finish_attention(attn, hidden_states, activation_dtype, hidden_states_img=None, residual_gate=None):
        """``residual_gate`` ``(res, gate)``: returns ``bf16(res + gate * out)``, in the output projection's
        epilogue when it is an MXFP6 layer in the host layout (XDIT_FUSED_NORMS)."""
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(activation_dtype)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        out = attn.to_out[0]
        if residual_gate is not None and hasattr(out, "weight_packed_host") and out.bias is not None:
            from xfuser.model_executor.layers.fused_ffn import host_linear

            res, gate = residual_gate
            x_2d = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
            quantized = torch.ops.xfuser.mxfp6_quantize(x_2d)
            return attn.to_out[1](host_linear(out, quantized, res, residual=res, gate=gate))
        hidden_states = out(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if residual_gate is not None:
            res, gate = residual_gate
            if gate is None:
                hidden_states = res + hidden_states
            else:
                hidden_states = (res.float() + hidden_states * gate).type_as(res)
        return hidden_states

    def _qk_norm_rope_reference(
        self,
        attn: "WanAttention",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]],
    ):
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        return query, key, value


@usp_sdma.sdma_processor(xFuserWanAttnProcessor)
class xFuserWanSdmaAttnProcessor(xFuserWanAttnProcessor):
    """xFuserWanAttnProcessor under --ulysses_a2a sdma --ulysses_sdma_overlap_qkv.

    The QK norm spans every head, so Q/K/V cannot be projected one head group at a time.
    Self-attention instead sends Q and K, normed, rotated and packed peer by peer in one
    kernel, before V is projected, in one head group (usp_sdma.qk_first_attention). Calls
    that path does not cover take the base path.
    """

    def sdma_qk_first(self, attn) -> bool:
        """Whether `attn`'s self-attention can take the path, as far as its modules tell: plain
        Ulysses self-attention with BF16 nn.Linear projections and nn.RMSNorm QK norms. The
        call checks the rest (_qk_first_eligible)."""
        if (
            self.is_cross_attention
            or self.attention_function is not USP
            or attn.add_k_proj is not None
            or getattr(attn, "fused_projections", False)
        ):
            return False
        linears = (attn.to_q, attn.to_k, attn.to_v)
        if not all(usp_sdma.plain_linear(m) and m.weight.dtype == torch.bfloat16 for m in linears):
            return False
        return all(
            isinstance(norm, torch.nn.RMSNorm) and norm.weight is not None and norm.weight.dtype == torch.bfloat16
            for norm in (attn.norm_q, attn.norm_k)
        )

    def _call_standard(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if usp_sdma.overlap_qkv() and self._qk_first_eligible(attn, hidden_states, encoder_hidden_states, rotary_emb):
            output = self._call_qk_first(attn, hidden_states, rotary_emb)
            if output is not None:
                return self._finish_attention(attn, output.transpose(1, 2), hidden_states.dtype, None)
        return super()._call_standard(attn, hidden_states, encoder_hidden_states, rotary_emb)

    def _qk_first_eligible(self, attn, hidden_states, encoder_hidden_states, rotary_emb) -> bool:
        """Whether this call can send Q/K before V: plain self-attention in inference, batch one and
        BF16 (the packed norm/RoPE producer's layout), with resident unhooked nn.Linear
        projections and nn.RMSNorm QK norms."""
        if (
            self.is_cross_attention
            or self.attention_function is not USP
            or encoder_hidden_states is not None
            or attn.add_k_proj is not None
            or rotary_emb is None
            or torch.is_grad_enabled()
            or getattr(attn, "fused_projections", False)
        ):
            return False
        if hidden_states.device.type != "cuda" or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[0] != 1:
            return False
        linears = (attn.to_q, attn.to_k, attn.to_v)
        if not all(usp_sdma.plain_linear(m) for m in linears):
            return False
        if len({m.weight.shape for m in linears}) != 1 or attn.to_q.weight.shape[0] % attn.heads:
            return False
        for module in linears:
            if (
                type(module) is not torch.nn.Linear
                or hasattr(module.weight, "placements")
                or module.weight.device != hidden_states.device
                or module.weight.dtype != hidden_states.dtype
                or module._forward_hooks
                or module._forward_pre_hooks
                or hasattr(module, "_hf_hook")
            ):
                return False
        return all(
            isinstance(norm, torch.nn.RMSNorm) and norm.weight is not None and norm.weight.dtype == hidden_states.dtype
            for norm in (attn.norm_q, attn.norm_k)
        )

    def _call_qk_first(self, attn, hidden_states, rotary_emb):
        """Q/K normed, rotated and packed peer by peer in one kernel, sent; then V. USP's
        [b, H, s, d], or None if the call cannot take the SDMA path."""
        from yunchang.globals import PROCESS_GROUP

        group = PROCESS_GROUP.ULYSSES_PG
        world = torch.distributed.get_world_size(group)

        def project_qk():
            query, key = attn.to_q(hidden_states), attn.to_k(hidden_states)
            return fused_qk_norm_rope_packed(query, key, attn.norm_q, attn.norm_k, *rotary_emb, attn.heads, world)

        def project_v(token):
            value = torch.ops.xfuser.sdma_ulysses_linear(token, hidden_states, attn.to_v.weight, attn.to_v.bias)
            return value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

        return usp_sdma.qk_first_attention(
            hidden_states,
            project_qk,
            project_v,
            heads=attn.heads,
            head_dim=attn.to_q.weight.shape[0] // attn.heads,
            backend=None,
            attention_kwargs=self.attention_kwargs,
            group=group,
        )


class xFuserWanTransformer3DWrapper(WanTransformer3DModel):
    def __init__(
        self,
        patch_size: Tuple[int, ...] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            patch_size,
            num_attention_heads,
            attention_head_dim,
            in_channels,
            out_channels,
            text_dim,
            freq_dim,
            ffn_dim,
            num_layers,
            cross_attn_norm,
            qk_norm,
            eps,
            image_dim,
            added_kv_proj_dim,
            rope_max_seq_len,
            pos_embed_seq_len,
        )
        self.attention_kwargs = attention_kwargs
        # Self-attention also needs the SP pad length, published per forward. A
        # model built without attention_kwargs gets a dict holding only that, so
        # the layout options it never had (`thw`) stay unpublished. The key is
        # always present because torch.compile guards on the dict's key set.
        # Cross-attention is not given this dict: its keys are the text, which
        # carries no SP pad.
        self._self_attn_kwargs = attention_kwargs if attention_kwargs is not None else {}
        self._self_attn_kwargs.setdefault("valid_kv_len", None)
        # The monokernel's RoPE pair tables, set per forward with XFUSER_MONOKERNEL.
        self._self_attn_kwargs.setdefault("rope_pairs", None)
        for block in self.blocks:
            block.attn1.processor = xFuserWanAttnProcessor(attention_kwargs=self._self_attn_kwargs)
            block.attn2.processor = xFuserWanAttnProcessor(
                use_ulysses_parallel_attention=False, is_cross_attention=True
            )
            # Per-layer head permutation buffer for the Ulysses block-sparse head
            # balancer (read/updated in-place inside USP; identity = no balancing).
            # Registered pre-compile and non-persistent so it stays out of the
            # state_dict and is captured as a graph input by torch.compile.
            block.attn1.register_buffer(
                "head_perm",
                torch.arange(num_attention_heads, dtype=torch.long),
                persistent=False,
            )
        # attn2 is cross-attention over the text encoder: no Ulysses collective.
        register_fp8_comms_eligible_modules(self, [block.attn1 for block in self.blocks])
        # Pad rows of this rank's chunk, set per forward; 0 leaves the blocks untouched.
        self._sp_pad = {"local_rows": 0}
        for block in self.blocks:
            block.register_forward_hook(zero_sp_pad_rows_hook(self._sp_pad))
        from xfuser.model_executor.layers.fused_ffn import FUSED_FFN, fused_ffn_forward

        from xfuser.model_executor.layers import cross_kv_cache
        from xfuser.model_executor.layers.fused_norms import FUSED_NORMS

        if cross_kv_cache.ACTIVE:
            for block in self.blocks:
                cross_kv_cache.register(block.attn2)

        if FUSED_NORMS and not FUSED_FFN:
            raise RuntimeError("XDIT_FUSED_NORMS=1 needs XDIT_FUSED_FFN=1")
        if FUSED_FFN:
            import types

            for block in self.blocks:
                ffn = block.ffn
                ffn._unfused_forward = ffn.forward
                ffn.forward = types.MethodType(fused_ffn_forward, ffn)
                if FUSED_NORMS:
                    block._unfused_forward = block.forward
                    block.forward = types.MethodType(fused_block_forward, block)

    def _update_vsa_attention_kwargs(self, timestep: torch.LongTensor) -> None:
        """Publish the current AITER VSA schedule values to its backend."""
        if self.attention_kwargs is None or not self.attention_kwargs.get("vsa_drop_rates"):
            return

        runtime_state = get_runtime_state()
        step_index, num_steps = runtime_state.advance_vsa_schedule(float(timestep.reshape(-1)[0].item()))
        self.attention_kwargs["vsa_step_index"] = step_index
        self.attention_kwargs["vsa_num_steps"] = num_steps
        effective_drop_rate = jenga_scheduled_drop_rate(
            step_index,
            num_steps,
            self.attention_kwargs["vsa_drop_rates"],
        )
        self.attention_kwargs["vsa_effective_drop_rate"] = effective_drop_rate
        self.attention_kwargs["vsa_use_dense"] = effective_drop_rate <= 0.25

    def _chunk_and_pad_sequence(
        self, x: torch.Tensor, sp_world_rank: int, sp_world_size: int, pad_amount: int, dim: int
    ) -> torch.Tensor:
        if pad_amount > 0:
            if dim < 0:
                dim = x.ndim + dim
            pad_shape = list(x.shape)
            pad_shape[dim] = pad_amount
            x = torch.cat(
                [
                    x,
                    torch.zeros(
                        pad_shape,
                        dtype=x.dtype,
                        device=x.device,
                    ),
                ],
                dim=dim,
            )
        x = torch.chunk(x, sp_world_size, dim=dim)[sp_world_rank]
        return x

    def _gather_and_unpad(self, x: torch.Tensor, pad_amount: int, dim: int) -> torch.Tensor:
        x = get_sp_group().all_gather(x, dim=dim)
        size = x.size(dim)
        return x.narrow(dim=dim, start=0, length=size - pad_amount)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        self._update_vsa_attention_kwargs(timestep)
        get_runtime_state().increment_step_counter()

        sp_world_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w
        if self.attention_kwargs is not None:
            self.attention_kwargs["thw"] = (
                post_patch_num_frames,
                post_patch_height,
                post_patch_width,
            )

        # 1. RoPE
        rotary_emb = self.rope(hidden_states)

        hidden_states = self.patch_embedding(hidden_states)
        # Without the copy, the strided layout slows every elementwise op in the residual stream.
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        raw_encoder_hidden_states = encoder_hidden_states
        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
        )
        from xfuser.model_executor.layers import cross_kv_cache

        if cross_kv_cache.CROSS_KV_CACHE and not torch.compiler.is_compiling():
            # One text-state tensor per prompt for the generation: its address keys the K/V cache.
            encoder_hidden_states = cross_kv_cache.text_states(raw_encoder_hidden_states, encoder_hidden_states, self)
        if cross_kv_cache.BATCHED_TEXT_KV and not torch.compiler.is_compiling():
            # Every block's text K/V in one GEMM; the blocks' cross-attention reads them from the store.
            cross_kv_cache.precompute_batched(self.blocks, encoder_hidden_states)
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            # We only reach this for Wan2.1, when doing cross attention with image embeddings
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        # Part of sequence parallel: given the resolution, we may need to pad the sequence length to match this prior to chunking
        seq_len = hidden_states.shape[1]
        attention_a2a_padding = (
            get_fused_a2a_mode() > 0
            and get_ulysses_parallel_world_size() > 1
            and get_ring_parallel_world_size() == 1
            and not get_runtime_state().runtime_config.use_sparseattn_head_balance
        )
        pad_multiple = fused_a2a_pad_multiple(sp_world_size) if attention_a2a_padding else sp_world_size
        pad_amount = (pad_multiple - (hidden_states.shape[1] % pad_multiple)) % pad_multiple
        # Padded keys would act as an attention sink. Publish the real global
        # length for ordinary USP slicing or direct packed K/V output.
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        hidden_states = self._chunk_and_pad_sequence(hidden_states, sp_world_rank, sp_world_size, pad_amount, dim=1)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, hidden_states.shape[1], sp_world_rank)

        if ts_seq_len is not None:  # (wan2.2 ti2v)
            temb = self._chunk_and_pad_sequence(temb, sp_world_rank, sp_world_size, pad_amount, dim=1)
            timestep_proj = self._chunk_and_pad_sequence(timestep_proj, sp_world_rank, sp_world_size, pad_amount, dim=1)

        freqs_cos, freqs_sin = rotary_emb

        def get_rotary_emb_chunk(freqs, pad_amount):
            freqs = self._chunk_and_pad_sequence(freqs, sp_world_rank, sp_world_size, pad_amount, dim=1)
            return freqs

        freqs_cos = get_rotary_emb_chunk(freqs_cos, pad_amount)
        freqs_sin = get_rotary_emb_chunk(freqs_sin, pad_amount)
        rotary_emb = (freqs_cos, freqs_sin)
        if MONOKERNEL:
            # Every block's monokernel reads the same tables: build them once per forward.
            self._self_attn_kwargs["rope_pairs"] = rope_pairs(freqs_cos, freqs_sin, self.config.attention_head_dim)

        # 4. Transformer blocks
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.blocks:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            for block in self.blocks:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

        # 5. Output norm, projection & unpatchify
        if temb.ndim == 3:
            # batch_size, seq_len, inner_dim (wan 2.2 ti2v)
            shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, inner_dim
            shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        # Move the shift and scale tensors to the same device as hidden_states.
        # When using multi-GPU inference via accelerate these will be on the
        # first device rather than the last device, which hidden_states ends up
        # on.
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = self._gather_and_unpad(hidden_states, pad_amount, dim=-2)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
