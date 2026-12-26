"""Validate the official unsliced Mundo checkpoint before installing native bypass adapters."""

import math
from pathlib import Path

import folder_paths
from safetensors import safe_open
import comfy.sd
from .reference_embedding import bind_reference_embedding

TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
DEFAULT_FILE = str(Path("Mundo") / "mundo_lora.safetensors")


def files():
    return sorted(
        {
            name
            for root in folder_paths.get_folder_paths("loras")
            for name in folder_paths.recursive_search(root, [".git"])[0]
            if name.lower().endswith(".safetensors") and "mundo" in Path(name).name.lower()
        }
    )


def validate_checkpoint(handle, transformer):
    if len(transformer.blocks) != 50 or transformer.hidden_size != 5376:
        raise ValueError("Mundo requires the full 50-block H3 Ref2VA transformer")
    keys = set(handle.keys())
    if "reference_view_embedding" not in keys or handle.get_slice("reference_view_embedding").get_shape() != [
        5376
    ]:
        raise ValueError("Missing or invalid Mundo reference_view_embedding")
    expected = {"reference_view_embedding"}
    for i, block in enumerate(transformer.blocks):
        for target in TARGETS:
            layer = block.get_submodule(target)
            name = f"lora_unet_blocks_{i}_{target.replace('.', '_')}"
            for suffix, shape in (
                ("lora_down.weight", [128, layer.in_features]),
                ("lora_up.weight", [layer.out_features, 128]),
            ):
                key = f"{name}.{suffix}"
                if key not in keys or handle.get_slice(key).get_shape() != shape:
                    raise ValueError(f"{key} must have shape {shape}")
                expected.add(key)
            alpha = name + ".alpha"
            if (
                alpha not in keys
                or handle.get_tensor(alpha).numel() != 1
                or not math.isfinite(float(handle.get_tensor(alpha)))
            ):
                raise ValueError(f"Missing or invalid {alpha}")
            expected.add(alpha)
    if keys != expected:
        raise ValueError(f"Unexpected Mundo checkpoint keys: {sorted(keys - expected)[:5]}")


def load(model, filename, references, strength=1.0):
    if model.get_injections("bypass_lora"):
        raise ValueError(
            "Connect the clean H3 loader output. This branch already has bypass LoRA injections."
        )
    path = folder_paths.get_full_path("loras", filename)
    if path is None or filename not in files():
        raise FileNotFoundError(f"Place {filename} in a registered ComfyUI loras directory")
    with safe_open(path, framework="pt", device="cpu") as handle:
        validate_checkpoint(handle, model.model.diffusion_model)
        embedding = handle.get_tensor("reference_view_embedding")
        weights = {k: handle.get_tensor(k) for k in handle.keys() if k != "reference_view_embedding"}
    patched, _ = comfy.sd.load_bypass_lora_for_models(model.clone(), None, weights, strength, 0)
    if not patched.get_injections("bypass_lora"):
        raise ValueError("ComfyUI did not install the Mundo bypass adapters")
    return bind_reference_embedding(patched, embedding if strength == 1.0 else embedding * strength, references)
