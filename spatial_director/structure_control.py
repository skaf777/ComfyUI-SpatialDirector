"""Add SolarRenderer's frame-aligned control to an existing MiniMax H3 conditioning."""

import importlib.util
import logging
from pathlib import Path

import comfy.utils
import folder_paths
from comfy_api.latest import io


class SpatialDirectorStructureControl(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorStructureControl",
            display_name="SpatialDirector Structure Control",
            category="SpatialDirector",
            description="Adds frame-aligned structure control to an existing MiniMax H3 reference conditioning. "
                        "Connect the same 24 fps previs to MiniMax H3 ref_video_1 and structure_video here.",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="The AV latent from the same MiniMax H3 conditioning node."),
                io.Boolean.Input("structure_control", default=True, display_name="Structure Control"),
                io.Combo.Input("control_lora", options=["none"] + folder_paths.get_filename_list("loras"),
                               tooltip="SolarRenderer Control LoRA. Select none if it is already applied to the model."),
                io.Float.Input("lora_strength", default=1.0, min=-4.0, max=4.0, step=0.05),
                io.Image.Input("structure_video", optional=True,
                               tooltip="Same 24 fps frames connected to MiniMax H3 ref_video_1."),
                io.Vae.Input("vae", optional=True, tooltip="MiniMax H3 video VAE for the structure video."),
            ],
            outputs=[io.Model.Output(display_name="model"), io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, model, positive, latent, structure_control=True, control_lora="none", lora_strength=1.0,
                structure_video=None, vae=None) -> io.NodeOutput:
        if not structure_control:
            return io.NodeOutput(model, positive)
        if structure_video is None or vae is None:
            raise ValueError("Structure Control ON requires structure_video and the MiniMax H3 video VAE.")

        samples = latent["samples"]
        if not samples.is_nested or len(samples.unbind()) != 2:
            raise ValueError("Structure Control requires a MiniMax H3 video/audio latent.")
        video = samples.unbind()[0]
        latent_t, height, width = video.shape[2], video.shape[3] * 16, video.shape[4] * 16
        if latent_t < 2 or (latent_t - 2) % 5:
            raise ValueError("Structure Control requires a MiniMax H3 latent on the 17n+5 frame grid.")
        target_frames = 5 + 17 * ((latent_t - 2) // 5)
        frames = min(target_frames, structure_video.shape[0])
        if frames < 5:
            raise ValueError("Structure Control needs at least 5 video frames at 24 fps.")
        frames -= (frames - 5) % 17
        if frames < target_frames:
            logging.warning("SpatialDirector Structure Control: the structure covers %s of %s target frames.",
                            frames, target_frames)
        pixels = structure_video[:frames, ..., :3].movedim(-1, 1)
        if pixels.shape[-2:] != (height, width):
            pixels = comfy.utils.common_upscale(pixels, width, height, "lanczos", "center")
        pixels = pixels.movedim(1, -1).clamp(0.0, 1.0)
        guide = {"resolved_frame_index": 0, "latent": vae.encode(pixels)}
        expected = 2 + 5 * ((frames - 5) // 17)
        if tuple(guide["latent"].shape[2:]) != (expected, height // 16, width // 16):
            raise ValueError("Structure Control: the VAE did not produce the expected MiniMax H3 latent shape.")
        positive = [[entry[0], {**entry[1], "minimax_keyframes": [guide] + list(entry[1].get("minimax_keyframes") or [])}]
                    for entry in positive]

        if control_lora != "none" and lora_strength != 0:
            source = Path(folder_paths.base_path) / "custom_nodes" / "SolarRenderer" / "comfyui" / "nodes.py"
            if not source.is_file():
                raise FileNotFoundError("Install SolarRenderer in custom_nodes/SolarRenderer to load its Control LoRA, "
                                        "or apply the LoRA separately and select none.")
            spec = importlib.util.spec_from_file_location("spatialdirector_solarrenderer_nodes", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.SolarRendererLoraLoader().load(model, control_lora, lora_strength)[0]
        return io.NodeOutput(model, positive)
