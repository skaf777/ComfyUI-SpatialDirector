"""ComfyUI loads this folder as a custom node pack; the node list is the SpatialDirector extension."""

WEB_DIRECTORY = "./web"

from .spatial_director.nodes import comfy_entrypoint

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
