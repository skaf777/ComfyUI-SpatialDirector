"""SpatialDirector Cinematic Keyframes.

Three nodes turn a library of authored artistic images into native MiniMax H3 keyframe guides:

``SpatialDirectorShotLibrary``
    appends the compact card catalog to the storyboard request;
``SpatialDirectorKeyframeResolver``
    separates the director's ``[KEYFRAME BINDINGS]`` block from the storyboard;
``SpatialDirectorCinematicKeyframeControl``
    binds the selected cards to the real ``frame_start`` of each shot in ``DEBUG_DATA`` and
    attaches them through the stock ``MiniMaxH3AddGuide``.

The package stores data only. It never renders, re-projects, re-times or re-solves a camera.
Only :mod:`contracts` and :mod:`library` are import-light; the nodes and the validator need
ComfyUI.
"""

from .contracts import (BINDINGS_SCHEMA, LIBRARY_SCHEMA, TIMELINE_SCHEMA, Binding,
                        BindingDocument, KeyframeContractError)
from .catalog import append_catalog, catalog_text
from .resolver import resolve

__all__ = [
    "BINDINGS_SCHEMA", "LIBRARY_SCHEMA", "TIMELINE_SCHEMA",
    "Binding", "BindingDocument", "KeyframeContractError",
    "append_catalog", "catalog_text", "resolve",
]
