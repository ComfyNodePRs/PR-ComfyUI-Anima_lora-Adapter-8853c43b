"""fp32 residual stream for Anima, as anima_lora's ``--stream fp32``
(``library/anima/stream.py``): the stream, modulation, embedder and head run in fp32 around
the block GEMMs, which stay in the model's own format (bf16, or INT8 / fp8 on a quantized
file). The q / k norms and RoPE run in fp32 too: ComfyUI fuses them into one kernel that
follows its input's dtype, so forward hooks widen what ``q_proj`` and ``k_proj`` return, and
an ``attn_op`` object patch rounds q and k back on entry to FA2.

No weight changes, so any loaded MODEL can be patched. An ``APPLY_MODEL`` wrapper keeps the
fp32 input that ``_apply_model`` would truncate, and a ``DIFFUSION_MODEL`` wrapper hands it
to the forward with an fp32 context, which ``final_layer`` reads for its dtype. Both read
the live modules, so a Block Compile rebuild downstream is fine. Pre-hooks on the linears
that read the stream cast their input back to the compute dtype, or the fp32 embedding
would pull every GEMM to fp32 (``Block.forward`` takes ``compute_dtype`` from it); they are
object patches, so they exist before a compiled block is first traced.

``comfy_kitchen.int8_linear`` rounds the value, scale and quotient to bf16 around its
activation division on a bf16 input (comfy-kitchen#289). :func:`int8_kernel_fp32_` gives
each INT8 block linear an fp32 input and rounds its output back, as anima_lora's
``Int8TrainLinear`` does. Remove it when a kitchen release carries the fix.
"""

import logging
from collections import OrderedDict

import comfy.model_management
import comfy.patcher_extension
import comfy.sd
import folder_paths
import torch
from comfy.ldm.modules.attention import AttentionTensorContainer

logger = logging.getLogger(__name__)

WRAPPER_KEY = "anima_lora_stream_fp32"
XC_KEY = "anima_lora_stream_xc"
# ``output_proj`` and ``layer2`` read GEMM outputs.
STREAM_READERS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "cross_attn.q_proj",
    "cross_attn.k_proj",
    "cross_attn.v_proj",
    "mlp.layer1",
)
QK_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "cross_attn.q_proj",
    "cross_attn.k_proj",
)
STREAM_MODES = ("fp32", "bf16")


def _fp32_ops(dit):
    """The weighted ops that read fp32: everything but the block GEMMs."""
    yield dit.x_embedder
    yield dit.t_embedder
    yield dit.t_embedding_norm
    yield dit.final_layer
    for block in dit.blocks:
        yield block.adaln_modulation_self_attn
        yield block.adaln_modulation_cross_attn
        yield block.adaln_modulation_mlp
        for attn in (block.self_attn, block.cross_attn):
            yield attn.q_norm
            yield attn.k_norm


def apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
    base = executor.class_obj
    xc = base.model_sampling.calculate_input(t, x)
    if c_concat is not None:
        xc = torch.cat((xc, comfy.model_management.cast_to_device(c_concat, xc.device, xc.dtype)), dim=1)
    transformer_options = {**transformer_options, XC_KEY: xc.float()}
    return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


def diffusion_model_wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
    """Casts the ops below for the one call, which dynamic VRAM does anyway and a fully
    loaded plain patcher does not, so clones without the patch stay untouched."""
    xc = kwargs["transformer_options"].get(XC_KEY)
    if xc is None:  # called around apply_model
        return executor(x, timesteps, context, fps, padding_mask, **kwargs)
    uncast = [
        m
        for op in _fp32_ops(executor.class_obj)
        for m in op.modules()
        if getattr(m, "comfy_cast_weights", True) is False
    ]
    for module in uncast:
        module.comfy_cast_weights = True
    try:
        return executor(xc, timesteps, context.float(), fps, padding_mask, **kwargs)
    finally:
        for module in uncast:
            module.comfy_cast_weights = False


def _add_hook(model, key, hook):
    hooks = OrderedDict(model.get_model_object(key))
    hooks[WRAPPER_KEY] = hook
    model.add_object_patch(key, hooks)


def int8_kernel_fp32_(model):
    """Patches ``model``'s INT8 block linears; returns their module paths. A linear that
    dequantizes (no int8 compute on this device) is left as it is."""
    dit = model.get_model_object("diffusion_model")
    compute = model.model.get_dtype_inference()

    def to_fp32(_module, inputs):
        return (inputs[0].float(), *inputs[1:])

    def to_compute(_module, _inputs, output):
        return output.to(compute)

    paths = set()
    for i, block in enumerate(dit.blocks):
        for name, module in block.named_modules():
            if (
                getattr(module, "quant_format", None) == "int8_tensorwise"
                and not getattr(module, "_full_precision_mm", False)
            ):
                path = f"diffusion_model.blocks.{i}.{name}"
                _add_hook(model, f"{path}._forward_pre_hooks", to_fp32)
                _add_hook(model, f"{path}._forward_hooks", to_compute)
                paths.add(path)
    return paths


def rope_fp32_(model, compute):
    """q and k leave their projections in fp32 and reach FA2 in ``compute``."""

    def to_fp32(_module, _inputs, output):
        return output.to(compute).float()

    def rounded(attn_op):
        def run(q, k, v, **kwargs):
            q = AttentionTensorContainer(q.take().to(compute))
            k = AttentionTensorContainer(k.take().to(compute))
            return attn_op(q, k, v, **kwargs)

        return run

    dit = model.get_model_object("diffusion_model")
    for i, block in enumerate(dit.blocks):
        for name in QK_PROJECTIONS:
            _add_hook(model, f"diffusion_model.blocks.{i}.{name}._forward_hooks", to_fp32)
        for name, attn in (("self_attn", block.self_attn), ("cross_attn", block.cross_attn)):
            model.add_object_patch(f"diffusion_model.blocks.{i}.{name}.attn_op", rounded(attn.attn_op))


def stream_fp32_(model, rope=True):
    """Installs the stream on ``model``, a patcher already cloned for this node. Returns
    whether it did: anything it cannot run on stays as it is, so a graph keeps working.
    ``rope=False`` leaves the q / k norms and RoPE in the compute dtype."""
    dit = model.get_model_object("diffusion_model")
    if not all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        logger.warning("Anima fp32 stream: not an Anima DiT, leaving this model as it is.")
        return False
    compute = model.model.get_dtype_inference()
    if compute == torch.float32:
        return False

    def to_compute(_module, inputs):
        return (inputs[0].to(compute), *inputs[1:])

    int8 = int8_kernel_fp32_(model)
    for i in range(len(dit.blocks)):
        for name in STREAM_READERS:
            path = f"diffusion_model.blocks.{i}.{name}"
            if path not in int8:
                _add_hook(model, f"{path}._forward_pre_hooks", to_compute)
    if rope:
        rope_fp32_(model, compute)
    patcher_extension = comfy.patcher_extension
    model.remove_wrappers_with_key(patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY)
    model.remove_wrappers_with_key(patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    model.add_wrapper_with_key(patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, apply_model_wrapper)
    model.add_wrapper_with_key(patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, diffusion_model_wrapper)
    return True


class AnimaStreamFP32:
    """The fp32 residual stream as a MODEL patch, for a MODEL with no adapter."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Runs the Anima DiT with an fp32 residual stream, modulation, q / k norms, RoPE, "
        "embedder and head around the block GEMMs (bf16, INT8 or fp8). No weight is "
        "reloaded. Anima Adapter "
        "Loader applies the same patch through its stream input."
    )

    def patch(self, model):
        out = model.clone()
        stream_fp32_(out)
        return (out,)


class AnimaInt8Loader:
    """An Anima DiT file with INT8 block linears, loaded for accurate int8 kernels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (
                    folder_paths.get_filename_list("diffusion_models"),
                    {
                        "tooltip": (
                            "An INT8 Anima file from models/diffusion_models/, such as "
                            "anima-base-v1.0_int8_gptq.safetensors "
                            "(huggingface.co/sorryhyun/anima-base-v1.0-int8)."
                        )
                    },
                ),
            },
            "optional": {
                "stream": (
                    STREAM_MODES,
                    {
                        "default": "fp32",
                        "tooltip": (
                            "DiT residual stream precision. fp32: the stream, "
                            "modulation, q / k norms, RoPE, embedder and head run in "
                            "fp32 around the INT8 block GEMMs. bf16: only the kernels' "
                            "input is fp32."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads an INT8 Anima DiT with an fp32 input to its int8 kernels, which ComfyUI's "
        "own loader leaves at bf16 (comfy-kitchen#289). Stock LoRA and adapter loaders "
        "chain after it."
    )

    def load(self, unet_name, stream="fp32"):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(path)
        found = int8_kernel_fp32_(model)
        if stream == "fp32":
            stream_fp32_(model)
        if not found:
            logger.warning("Anima INT8 Loader: %s runs no int8 kernels here.", unet_name)
        return (model,)
