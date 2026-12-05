"""ComfyUI loads this folder as a custom node pack."""

WEB_DIRECTORY = "./web"

from .spatial_director.nodes import SpatialDirectorExtension
from .spatial_director.structure_control import SpatialDirectorStructureControl


class SpatialDirectorWithStructureControl(SpatialDirectorExtension):
    async def get_node_list(self):
        return [*(await super().get_node_list()), SpatialDirectorStructureControl]


async def comfy_entrypoint():
    return SpatialDirectorWithStructureControl()


__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
