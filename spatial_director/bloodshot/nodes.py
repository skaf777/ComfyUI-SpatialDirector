"""BLOODSHOT switch: action previs from the Bloodshot service, or the existing clay render untouched."""

import numpy as np
import torch
from comfy_api.latest import io, ui

from ..render import h3_aligned_previs_count
from . import client

CATEGORY = "SpatialDirector/Bloodshot"
BLOODSHOT = io.Custom("SPATIALDIRECTOR_BLOODSHOT")


def _check_cancel():
    from comfy import model_management
    model_management.throw_exception_if_processing_interrupted()


def aligned_frames(frames):
    """uint8 frames as a ComfyUI IMAGE batch; the last frame repeats to a valid H3 length."""
    count = len(frames)
    batch = torch.empty((h3_aligned_previs_count(count), *frames.shape[1:]), dtype=torch.float32)
    batch[:count] = torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0)
    batch[count:] = batch[count - 1]
    return batch


class SpatialDirectorBloodshotDirector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorBloodshotDirector",
            display_name="SpatialDirector Bloodshot",
            category=CATEGORY,
            description="Place it between the storyboarder and SpatialDirector Render. BLOODSHOT OFF passes the "
                        "storyboard on unchanged. ON sends the scene to the Bloodshot service, which computes the "
                        "action, the camera and the clay previs; the storyboard then carries that camera and motion, "
                        "so Render describes what the previs shows.",
            inputs=[
                io.String.Input("storyboard_result", display_name="STORYBOARD_RESULT", force_input=True),
                io.String.Input("scene_json", display_name="SCENE_JSON", force_input=True,
                                tooltip="SCENE_JSON from SpatialDirector Packet."),
                io.Float.Input("duration", display_name="DURATION", force_input=True,
                               tooltip="DURATION from SpatialDirector Packet."),
                io.Boolean.Input("bloodshot", display_name="BLOODSHOT", default=False, label_on="ON", label_off="OFF",
                                 tooltip="OFF: everything works as before. ON: action previs from Bloodshot."),
                io.String.Input("server", display_name="SERVER", default="",
                                tooltip="Address of the computer that runs Bloodshot, for example 192.168.1.50:8765."),
                io.String.Input("action", display_name="ACTION", default="", multiline=True, optional=True,
                                tooltip="Who does what in this take. Type it, or connect the text of any "
                                        "language model node: local or online."),
                io.Int.Input("width", display_name="WIDTH", default=1344, min=256, max=1920, step=16, optional=True),
                io.Int.Input("height", display_name="HEIGHT", default=768, min=144, max=1088, step=16, optional=True),
                io.Int.Input("decor_seed", display_name="DECOR SEED", default=0, min=0, max=999999, control_after_generate=False, optional=True,
                             tooltip="The set after the photos is modelled once and then reused. Another number models it anew."),
                io.Autogrow.Input("photos", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("photo", tooltip="Photo of the place, with or without people: a general view, then the view to the other side. "
                                                          "The set, the plants and the horizon are built after it."),
                    prefix="photo_", min=0, max=client.MAX_PHOTOS)),
            ],
            outputs=[
                io.String.Output(display_name="STORYBOARD_RESULT", tooltip="Connect to SpatialDirector Render."),
                BLOODSHOT.Output(display_name="BLOODSHOT", tooltip="Connect to SpatialDirector Bloodshot Switch."),
                io.String.Output(display_name="INFO"),
            ],
        )

    @classmethod
    def execute(cls, storyboard_result, scene_json, duration, bloodshot=False, server="", action="",
                width=1344, height=768, decor_seed=0, photos=None) -> io.NodeOutput:
        if not bloodshot:
            info = "BLOODSHOT OFF"
            return io.NodeOutput(storyboard_result, {"frames": None}, info, ui=ui.PreviewText(info))
        request = client.build_request(storyboard_result, scene_json, duration, width, height, action,
                                       [photo for photo in (photos or {}).values() if photo is not None], decor_seed)
        frames, camera, notes = client.read_result(client.post(server, request, check_cancel=_check_cancel), request)
        storyboard = client.merge_storyboard(storyboard_result, camera, duration)
        info = "\n".join([f"BLOODSHOT ON: {len(frames)} frames, {width}x{height}", *notes])
        return io.NodeOutput(storyboard, {"frames": aligned_frames(frames)}, info, ui=ui.PreviewText(info))


class SpatialDirectorBloodshotSwitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorBloodshotSwitch",
            display_name="SpatialDirector Bloodshot Switch",
            category=CATEGORY,
            description="Place it on the wire that carries the clay previs. It follows the BLOODSHOT switch: OFF passes "
                        "the clay previs on unchanged, ON passes the Bloodshot previs and does not request the clay render.",
            inputs=[
                BLOODSHOT.Input("bloodshot", display_name="BLOODSHOT"),
                io.Image.Input("clay", display_name="CLAY", lazy=True, optional=True,
                               tooltip="The clay previs used until now."),
            ],
            outputs=[io.Image.Output(display_name="PREVIS")],
        )

    @classmethod
    def check_lazy_status(cls, bloodshot, clay=None):
        return ["clay"] if bloodshot["frames"] is None and clay is None else []

    @classmethod
    def execute(cls, bloodshot, clay=None) -> io.NodeOutput:
        frames = clay if bloodshot["frames"] is None else bloodshot["frames"]
        if frames is None:
            raise ValueError("BLOODSHOT выключен, а вход CLAY не подключён. (Connect CLAY or switch BLOODSHOT ON.)")
        return io.NodeOutput(frames)
