"""ComfyUI loads this folder as a custom node pack."""

import logging

WEB_DIRECTORY = "./web"

from .spatial_director.nodes import SpatialDirectorExtension
from .spatial_director.aligned_previs import SpatialDirectorAlignedPrevis
from .spatial_director.structure_control import SpatialDirectorStructureControl
from .spatial_director.director_compiler.nodes import (SpatialDirectorDirectorCompiler,
                                                       SpatialDirectorDirectorInput)
from .spatial_director.cinematic_keyframes.nodes import (SpatialDirectorCinematicKeyframeControl,
                                                         SpatialDirectorKeyframeResolver,
                                                         SpatialDirectorShotLibrary,
                                                         SpatialDirectorVisionDirector)
from .spatial_director.cinematic_keyframes.unified_nodes import (SpatialDirectorKeyframeControlV2,
                                                                SpatialDirectorVisionDirectorV2)
from .spatial_director.cinematic_keyframes.server import register_routes
from .spatial_director.mundo.nodes import MundoH3Ref2VA, SpatialDirectorMundoPrevis
from .spatial_director.bloodshot.nodes import SpatialDirectorBloodshotDirector, SpatialDirectorBloodshotSwitch


def _branch_nodes():
    """The Branch node needs dynamic inputs; an older ComfyUI must still load every other node."""
    try:
        from .spatial_director.branch import SpatialDirectorBranch
        SpatialDirectorBranch.GET_SCHEMA()
        return [SpatialDirectorBranch]
    except Exception as error:
        logging.warning("SpatialDirector Branch is unavailable in this ComfyUI version: %s", error)
        return []


class SpatialDirectorWithStructureControl(SpatialDirectorExtension):
    async def get_node_list(self):
        return [*(await super().get_node_list()), SpatialDirectorStructureControl,
                SpatialDirectorAlignedPrevis, SpatialDirectorDirectorInput,
                SpatialDirectorDirectorCompiler, SpatialDirectorShotLibrary,
                SpatialDirectorVisionDirector,
                SpatialDirectorKeyframeResolver, SpatialDirectorCinematicKeyframeControl,
                SpatialDirectorVisionDirectorV2, SpatialDirectorKeyframeControlV2,
                SpatialDirectorMundoPrevis, MundoH3Ref2VA,
                SpatialDirectorBloodshotDirector, SpatialDirectorBloodshotSwitch, *_branch_nodes()]


async def comfy_entrypoint():
    try:
        register_routes()
    except Exception as error:  # the gallery is optional; the nodes must still load
        logging.warning("SpatialDirector shot library endpoints are unavailable: %s", error)
    return SpatialDirectorWithStructureControl()


__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
