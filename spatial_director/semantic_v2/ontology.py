"""Universal spatial ontology for Semantic Compiler V2.0.

The predicates below are independent of any scene, character, object count or
room type.  New scene types use the same families; a new predicate is added by
registering a value class and a realization template, never by adding a rule
for a named scene entity.
"""
from enum import Enum


class FactFamily(str, Enum):
    IDENTITY = 'Identity'
    REFERENCE = 'Reference'
    POSITION = 'Position'
    ORIENTATION = 'Orientation'
    RELATIVE_POSITION = 'RelativePosition'
    DISTANCE = 'Distance'
    ALIGNMENT = 'Alignment'
    ATTACHMENT = 'Attachment'
    CONTACT = 'Contact'
    CONTAINMENT = 'Containment'
    SUPPORT = 'Support'
    SCREEN_BOUNDS = 'ScreenBounds'
    SCREEN_ORDER = 'ScreenOrder'
    SCREEN_AXIS = 'ScreenAxis'
    SCREEN_AREA = 'ScreenArea'
    DEPTH = 'Depth'
    VISIBILITY = 'Visibility'
    OCCLUSION = 'Occlusion'
    CROP = 'Crop'
    CAMERA = 'CameraRelation'
    TEMPORAL = 'TemporalEvent'


class Predicate(str, Enum):
    IDENTITY = 'identity'
    REFERENCE = 'reference_binding'
    POSITION = 'physical_position'
    ORIENTATION = 'body_orientation'
    RELATIVE_POSITION = 'relative_position'
    DISTANCE = 'distance'
    ALIGNMENT = 'alignment'
    ATTACHMENT = 'attachment'
    CONTACT = 'contact'
    CONTAINMENT = 'containment'
    SUPPORT = 'support'
    PROJECTED_BOUNDS = 'projected_bounds'
    SCREEN_BOUNDS = 'screen_bounds'
    SCREEN_ORDER = 'screen_order'
    SCREEN_OVERLAP = 'screen_overlap'
    SCREEN_AXIS = 'screen_axis'
    SCREEN_AREA = 'screen_area'
    DEPTH = 'depth'
    VISIBILITY = 'visibility'
    OCCLUSION = 'occlusion'
    CROP = 'crop'
    CAMERA = 'camera_relation'
    CAMERA_VIEW = 'camera_view'
    VISIBILITY_CHANGE = 'visibility_change'
    CAMERA_MOVE = 'camera_move'
    CHARACTER_MOVE = 'character_move'
    SCALE_CHANGE = 'scale_change'


FAMILY = {
    Predicate.IDENTITY: FactFamily.IDENTITY,
    Predicate.REFERENCE: FactFamily.REFERENCE,
    Predicate.POSITION: FactFamily.POSITION,
    Predicate.ORIENTATION: FactFamily.ORIENTATION,
    Predicate.RELATIVE_POSITION: FactFamily.RELATIVE_POSITION,
    Predicate.DISTANCE: FactFamily.DISTANCE,
    Predicate.ALIGNMENT: FactFamily.ALIGNMENT,
    Predicate.ATTACHMENT: FactFamily.ATTACHMENT,
    Predicate.CONTACT: FactFamily.CONTACT,
    Predicate.CONTAINMENT: FactFamily.CONTAINMENT,
    Predicate.SUPPORT: FactFamily.SUPPORT,
    Predicate.PROJECTED_BOUNDS: FactFamily.SCREEN_BOUNDS,
    Predicate.SCREEN_BOUNDS: FactFamily.SCREEN_BOUNDS,
    Predicate.SCREEN_ORDER: FactFamily.SCREEN_ORDER,
    Predicate.SCREEN_OVERLAP: FactFamily.SCREEN_ORDER,
    Predicate.SCREEN_AXIS: FactFamily.SCREEN_AXIS,
    Predicate.SCREEN_AREA: FactFamily.SCREEN_AREA,
    Predicate.DEPTH: FactFamily.DEPTH,
    Predicate.VISIBILITY: FactFamily.VISIBILITY,
    Predicate.OCCLUSION: FactFamily.OCCLUSION,
    Predicate.CROP: FactFamily.CROP,
    Predicate.CAMERA: FactFamily.CAMERA,
    Predicate.CAMERA_VIEW: FactFamily.CAMERA,
    Predicate.VISIBILITY_CHANGE: FactFamily.TEMPORAL,
    Predicate.CAMERA_MOVE: FactFamily.TEMPORAL,
    Predicate.CHARACTER_MOVE: FactFamily.TEMPORAL,
    Predicate.SCALE_CHANGE: FactFamily.TEMPORAL,
}


class CoordinateFrame(str, Enum):
    WORLD = 'world'
    ENTITY_LOCAL = 'entity_local'
    ANATOMICAL = 'anatomical'
    CAMERA = 'camera'
    SCREEN = 'screen'
    CATEGORICAL = 'none'


class TemporalScope(str, Enum):
    WHOLE_TAKE = 'whole_take'
    SHOT = 'shot'
    FRAME = 'frame'
    INTERVAL = 'time_interval'
    INSTANT = 'instantaneous_event'


class Certainty(str, Enum):
    RESOLVED = 'resolved'
    RASTER_CONFIRMED = 'raster_confirmed'
    PROXY_CONFIRMED = 'proxy_confirmed'
    PROJECTED = 'projected_unconfirmed'
    SAMPLED = 'sampled'
    REPORTED = 'reported'
    UNRESOLVED = 'unresolved'


class Source(str, Enum):
    GEOMETRY = 'resolved_geometry'
    RENDERED = 'rendered_composition'
    REFERENCE = 'reference_binding'
    AUTHORED = 'authored_performance'
    SPEECH = 'structured_speech'
    MOTION = 'resolved_motion'


# Source precedence, highest first.  A lower source may never overwrite a fact
# established by a higher one for the same predicate, subject and scope.
SOURCE_PRECEDENCE = (
    Source.GEOMETRY,
    Source.RENDERED,
    Source.REFERENCE,
    Source.AUTHORED,
    Source.SPEECH,
    Source.MOTION,
)


def rank(source: Source) -> int:
    try:
        return SOURCE_PRECEDENCE.index(source)
    except ValueError:
        return len(SOURCE_PRECEDENCE)
