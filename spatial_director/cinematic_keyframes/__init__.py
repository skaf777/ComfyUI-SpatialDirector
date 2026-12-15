"""SpatialDirector Cinematic Keyframes.

Four nodes turn a gallery of authored photographs into native MiniMax H3 keyframe guides:

``SpatialDirectorShotLibrary``
    keeps the persistent gallery and publishes its runtime manifest and shared switch;
``SpatialDirectorVisionDirector``
    sends the gallery, the references, the storyboard and the two external SKILLs to a
    multimodal model, stores the returned image analysis on the cards and removes the analysis
    block from the storyboard;
``SpatialDirectorKeyframeResolver``
    separates the director's ``[KEYFRAME BINDINGS]`` block from the storyboard, also when the
    subsystem is OFF;
``SpatialDirectorCinematicKeyframeControl``
    binds the selected cards to the real ``frame_start`` of each shot in ``DEBUG_DATA`` and
    attaches them through the stock ``MiniMaxH3AddGuide``.

The package stores data only. It never renders, re-projects, re-times or re-solves a camera.
Only :mod:`contracts` and :mod:`library` are import-light; the nodes and the validator need
ComfyUI.
"""

from .contracts import (ANALYSIS_SCHEMA, BINDINGS_SCHEMA, KEYFRAME_DATA_SCHEMA, LIBRARY_SCHEMA,
                        TIMELINE_SCHEMA, Binding, BindingDocument, KeyframeContractError,
                        KeyframeData, build_keyframe_data, load_keyframe_data,
                        validate_keyframe_data)
from .catalog import append_catalog, catalog_text
from .resolver import resolve

__all__ = [
    "ANALYSIS_SCHEMA", "BINDINGS_SCHEMA", "KEYFRAME_DATA_SCHEMA", "LIBRARY_SCHEMA",
    "TIMELINE_SCHEMA", "Binding", "BindingDocument", "KeyframeContractError", "KeyframeData",
    "build_keyframe_data", "load_keyframe_data", "validate_keyframe_data",
    "append_catalog", "catalog_text", "resolve",
]
