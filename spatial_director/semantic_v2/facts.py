"""Typed semantic fact registry.

One fact is one atomic claim.  A fact carries a typed value object, an explicit
coordinate frame, temporal scope, source and certainty.  Nothing here measures
the scene; values are supplied by :mod:`spatial_director.semantic_v2.extract`
from the resolved Render analysis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal, InvalidOperation
from types import UnionType
import typing

from .ontology import Certainty, CoordinateFrame, Predicate, Source, TemporalScope

ZERO = Decimal('0')
_EPS = Decimal('0.000001')


def d(value) -> Decimal | None:
    """Deterministic Decimal from an engine number; six fractional digits."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, bool):
        return Decimal(int(value))
    else:
        try:
            number = Decimal(str(round(float(value), 6)))
        except (TypeError, ValueError, InvalidOperation):
            return None
    if not number.is_finite():
        return None
    return number


# --- typed values -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityValue:
    label: str
    source_name: str
    kind: str
    picture: int | None
    present: bool


@dataclass(frozen=True)
class ReferenceValue:
    picture: int | None
    proxy_color: str | None
    role: str


@dataclass(frozen=True)
class PositionValue:
    x_m: Decimal
    y_m: Decimal
    z_m: Decimal
    width_m: Decimal
    depth_m: Decimal
    height_m: Decimal
    yaw_deg: Decimal | None
    shape: str


@dataclass(frozen=True)
class OrientationValue:
    body_direction: str | None
    yaw_deg: Decimal | None
    facing_id: str | None
    relation: str | None
    along_sign: str | None
    separated: bool


@dataclass(frozen=True)
class RelativePositionValue:
    relation: str
    parent_id: str | None
    side_world: str | None
    local_side: str | None
    along_fraction: Decimal | None
    distance_to_end_m: Decimal | None
    end: str | None
    vertical_relation: str | None
    measurement: str
    local_forward: str | None = None
    negative_end: str | None = None
    positive_end: str | None = None
    local_left_m: Decimal | None = None
    local_forward_m: Decimal | None = None


@dataclass(frozen=True)
class DistanceValue:
    distance_m: Decimal
    measurement: str
    target: str
    vertical_overlap: bool | None


@dataclass(frozen=True)
class AlignmentValue:
    relation: str
    target_ids: tuple[str, ...]
    angle_deg: Decimal | None


@dataclass(frozen=True)
class SupportValue:
    parent_id: str
    relation: str
    height_above_top_m: Decimal | None


@dataclass(frozen=True)
class ContactValue:
    target_id: str
    relation: str
    evidence: str


@dataclass(frozen=True)
class AttachmentValue:
    parent_id: str
    relation: str
    evidence: str


@dataclass(frozen=True)
class ContainmentValue:
    parent_id: str
    relation: str


@dataclass(frozen=True)
class ProjectedBoundsValue:
    """The complete mathematical projection, before any frame clipping.

    The source coordinates are retained verbatim and may lie outside [0, 1].
    ``clipped_*`` is a separate derived intersection with the unit frame; it is
    never written back into the source bounds.
    """
    x_min: Decimal
    x_max: Decimal
    y_min: Decimal
    y_max: Decimal
    clipped_x_min: Decimal | None
    clipped_x_max: Decimal | None
    clipped_y_min: Decimal | None
    clipped_y_max: Decimal | None
    intersects_frame: bool
    fully_inside: bool
    fully_outside: bool
    clipped_edges: tuple[str, ...]
    basis: str


@dataclass(frozen=True)
class FrameIntersection:
    clipped_x_min: Decimal | None
    clipped_x_max: Decimal | None
    clipped_y_min: Decimal | None
    clipped_y_max: Decimal | None
    intersects: bool
    fully_inside: bool
    fully_outside: bool
    edges: tuple[str, ...]


def frame_intersection(x_min: Decimal, x_max: Decimal, y_min: Decimal,
                       y_max: Decimal) -> FrameIntersection:
    """Clip projection bounds to the unit frame without altering the source."""
    fully_inside = (Decimal('0') <= x_min <= x_max <= Decimal('1')
                    and Decimal('0') <= y_min <= y_max <= Decimal('1'))
    fully_outside = (x_max < 0 or x_min > 1 or y_max < 0 or y_min > 1)
    intersects = not fully_outside and x_min <= x_max and y_min <= y_max
    edges = tuple(name for name, condition in (
        ('left', x_min < 0), ('right', x_max > 1),
        ('top', y_min < 0), ('bottom', y_max > 1)) if condition)
    if not intersects:
        return FrameIntersection(None, None, None, None, False, fully_inside,
                                 fully_outside, edges)
    return FrameIntersection(max(Decimal('0'), x_min), min(Decimal('1'), x_max),
                             max(Decimal('0'), y_min), min(Decimal('1'), y_max),
                             True, fully_inside, fully_outside, edges)


@dataclass(frozen=True)
class ScreenBoundsValue:
    """Confirmed or approximate visible bounds, always inside the unit frame."""
    x_min: Decimal
    x_max: Decimal
    y_min: Decimal
    y_max: Decimal
    bounds_type: str
    visible_area_pct: Decimal | None
    region_horizontal: str
    region_vertical: str


@dataclass(frozen=True)
class ScreenOrderValue:
    relation: str
    other_id: str
    separated_axis: str


@dataclass(frozen=True)
class ScreenOverlapValue:
    relation: str
    other_id: str
    overlap_fraction: Decimal | None
    horizontal: str
    vertical: str


@dataclass(frozen=True)
class ScreenAxisValue:
    axis_kind: str
    near_x: Decimal | None
    near_y: Decimal | None
    far_x: Decimal | None
    far_y: Decimal | None
    orientation: str
    screen_direction: str | None
    depth_direction: str | None
    entirely_off_frame: bool


@dataclass(frozen=True)
class ScreenAreaValue:
    visible_area_pct: Decimal
    visible_fraction_pct: Decimal | None
    basis: str


@dataclass(frozen=True)
class DepthValue:
    centre_m: Decimal
    near_m: Decimal | None
    far_m: Decimal | None
    band: str


@dataclass(frozen=True)
class VisibilityValue:
    category: str
    basis: str
    projection_status: str | None
    peripheral_category: str | None


@dataclass(frozen=True)
class OcclusionValue:
    occluder_ids: tuple[str, ...]
    relation: str
    visible_fraction_pct: Decimal | None


@dataclass(frozen=True)
class CropValue:
    edges: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class CameraRelationValue:
    shot_id: str
    x_m: Decimal
    y_m: Decimal
    z_m: Decimal
    target_x_m: Decimal
    target_y_m: Decimal
    target_z_m: Decimal
    direction_world: str | None
    fov_y_deg: Decimal
    kind: str
    anchor_id: str | None
    anchor_side: str | None
    anchor_end: str | None
    anchor_distance_m: Decimal | None
    above_top_m: Decimal | None
    subject_id: str | None
    subject_side: str | None
    subject_angle: str | None
    subject_offset_deg: Decimal | None
    eye_distance_m: Decimal | None
    eye_offset_m: Decimal | None
    axis_relation: str | None
    axis_angle_deg: Decimal | None
    correction_m: Decimal | None


@dataclass(frozen=True)
class CameraViewValue:
    shot_id: str
    entity_id: str
    camera_side: str
    view_type: str
    view_angle_deg: Decimal | None
    body_screen_direction: str | None
    body_world_direction: str | None
    camera_distance_m: Decimal | None
    camera_rise_m: Decimal | None


@dataclass(frozen=True)
class EventValue:
    kind: str
    at_s: Decimal
    end_s: Decimal | None
    before: str | None
    after: str | None
    cause: str | None
    distance_m: Decimal | None
    toward: str | None
    detail: str | None


VALUE_TYPES = {
    Predicate.IDENTITY: IdentityValue,
    Predicate.REFERENCE: ReferenceValue,
    Predicate.POSITION: PositionValue,
    Predicate.ORIENTATION: OrientationValue,
    Predicate.RELATIVE_POSITION: RelativePositionValue,
    Predicate.DISTANCE: DistanceValue,
    Predicate.ALIGNMENT: AlignmentValue,
    Predicate.SUPPORT: SupportValue,
    Predicate.CONTACT: ContactValue,
    Predicate.ATTACHMENT: AttachmentValue,
    Predicate.CONTAINMENT: ContainmentValue,
    Predicate.PROJECTED_BOUNDS: ProjectedBoundsValue,
    Predicate.SCREEN_BOUNDS: ScreenBoundsValue,
    Predicate.SCREEN_ORDER: ScreenOrderValue,
    Predicate.SCREEN_OVERLAP: ScreenOverlapValue,
    Predicate.SCREEN_AXIS: ScreenAxisValue,
    Predicate.SCREEN_AREA: ScreenAreaValue,
    Predicate.DEPTH: DepthValue,
    Predicate.VISIBILITY: VisibilityValue,
    Predicate.OCCLUSION: OcclusionValue,
    Predicate.CROP: CropValue,
    Predicate.CAMERA: CameraRelationValue,
    Predicate.CAMERA_VIEW: CameraViewValue,
    Predicate.VISIBILITY_CHANGE: EventValue,
    Predicate.CAMERA_MOVE: EventValue,
    Predicate.CHARACTER_MOVE: EventValue,
    Predicate.SCALE_CHANGE: EventValue,
}


# --- records ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityRecord:
    source_id: str
    label: str
    name: str
    kind: str
    picture: int | None
    present: bool
    x_m: Decimal | None
    y_m: Decimal | None
    z_m: Decimal | None
    width_m: Decimal | None
    depth_m: Decimal | None
    height_m: Decimal | None
    yaw_deg: Decimal | None
    shape: str
    description: str = ''
    pitch_deg: Decimal | None = None
    roll_deg: Decimal | None = None

    @property
    def is_character(self) -> bool:
        return self.kind == 'character'


@dataclass(frozen=True)
class ShotRecord:
    shot_id: str
    index: int
    start_s: Decimal
    end_s: Decimal
    mode: str
    status: str
    camera_x_m: Decimal | None
    camera_y_m: Decimal | None
    camera_z_m: Decimal | None
    target_x_m: Decimal | None
    target_y_m: Decimal | None
    target_z_m: Decimal | None
    fov_y_deg: Decimal | None
    frame_indices: tuple[int, ...]


@dataclass(frozen=True)
class SpeechRecord:
    event_id: str
    actor_id: str
    picture: int
    language: str
    text: str
    start_s: Decimal
    end_s: Decimal
    source_quote: str | None = None
    addressee_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Fact:
    fact_id: str
    predicate: Predicate
    subject_id: str
    object_id: str | None
    value: object
    coordinate_frame: CoordinateFrame
    temporal_scope: TemporalScope
    source: Source
    certainty: Certainty
    unit: str | None = None
    shot_id: str | None = None
    start_s: Decimal | None = None
    end_s: Decimal | None = None
    measurement: str = ''
    uncertainty: str | None = None
    evidence: tuple[str, ...] = ()

    def typed_value(self):
        expected = VALUE_TYPES[self.predicate]
        if not isinstance(self.value, expected):
            raise TypeError(f'{self.fact_id}: {self.predicate.value} expects {expected.__name__}, '
                            f'got {type(self.value).__name__}')
        return self.value


@dataclass(frozen=True)
class FactRegistry:
    entities: tuple[EntityRecord, ...]
    shots: tuple[ShotRecord, ...]
    facts: tuple[Fact, ...]
    speech: tuple[SpeechRecord, ...]
    author_text: str
    duration_s: Decimal = ZERO
    fps: Decimal = Decimal('24')
    aspect: str = '16:9'
    diagnostics: tuple[str, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()
    speech_complete: bool = True
    speech_unresolved: tuple[str, ...] = ()
    scene_type: str = 'INTERIOR'
    object_tracks: tuple[dict, ...] = ()

    def by_id(self) -> dict[str, Fact]:
        return {fact.fact_id: fact for fact in self.facts}

    def entity_map(self) -> dict[str, EntityRecord]:
        return {entity.source_id: entity for entity in self.entities}

    def shot_map(self) -> dict[str, ShotRecord]:
        return {shot.shot_id: shot for shot in self.shots}

    def of(self, predicate: Predicate) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.facts if fact.predicate == predicate)

    def about(self, subject_id: str, predicate: Predicate | None = None) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.facts
                     if (fact.subject_id == subject_id or fact.object_id == subject_id)
                     and (predicate is None or fact.predicate == predicate))

    def in_shot(self, shot_id: str) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.facts if fact.shot_id == shot_id)

    def characters(self) -> tuple[EntityRecord, ...]:
        return tuple(entity for entity in self.entities if entity.is_character)

    def visible_character_ids(self) -> tuple[str, ...]:
        return tuple(sorted({fact.subject_id for fact in self.facts
                             if fact.predicate == Predicate.SCREEN_BOUNDS
                             and (entity := self.entity_map().get(fact.subject_id))
                             and entity.is_character}))

    def take_scope(self) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.facts
                     if fact.temporal_scope == TemporalScope.WHOLE_TAKE)


# --- JSON value conversion --------------------------------------------------------------------------------------


def _is_decimal_annotation(annotation) -> bool:
    if annotation is Decimal:
        return True
    if isinstance(annotation, UnionType):
        return Decimal in annotation.__args__
    origin = typing.get_origin(annotation)
    if origin is UnionType:
        return Decimal in typing.get_args(annotation)
    return False


def value_to_json(value):
    data = {}
    for item in fields(value):
        raw = getattr(value, item.name)
        if isinstance(raw, Decimal):
            data[item.name] = float(raw)
        elif isinstance(raw, tuple):
            data[item.name] = list(raw)
        else:
            data[item.name] = raw
    return data


def value_from_json(predicate: Predicate, data: dict):
    cls = VALUE_TYPES[predicate]
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for item in fields(cls):
        if item.name not in data:
            raise ValueError(f'{cls.__name__}: missing field {item.name}')
        raw = data[item.name]
        annotation = hints.get(item.name, item.type)
        if _is_decimal_annotation(annotation) and raw is not None:
            raw = Decimal(str(raw))
        elif item.name == 'target_ids' and raw is not None:
            raw = tuple(str(part) for part in raw)
        elif item.name in ('edges', 'clipped_edges') and raw is not None:
            raw = tuple(str(part) for part in raw)
        elif item.name == 'occluder_ids' and raw is not None:
            raw = tuple(str(part) for part in raw)
        kwargs[item.name] = raw
    return cls(**kwargs)


def fact_to_json(fact: Fact) -> dict:
    data = {
        'fact_id': fact.fact_id,
        'predicate': fact.predicate.value,
        'family': _family_name(fact.predicate),
        'subject_id': fact.subject_id,
        'object_id': fact.object_id,
        'shot_id': fact.shot_id,
        'coordinate_frame': fact.coordinate_frame.value,
        'temporal_scope': fact.temporal_scope.value,
        'source': fact.source.value,
        'certainty': fact.certainty.value,
        'unit': fact.unit,
        'measurement': fact.measurement,
        'start_s': float(fact.start_s) if fact.start_s is not None else None,
        'end_s': float(fact.end_s) if fact.end_s is not None else None,
        'uncertainty': fact.uncertainty,
        'evidence': list(fact.evidence),
        'value': value_to_json(fact.typed_value()),
    }
    return data


def fact_from_json(data: dict) -> Fact:
    try:
        predicate = Predicate(data['predicate'])
    except ValueError as exc:
        raise ValueError(f'unknown predicate {data.get("predicate")!r}') from exc
    if data.get('family') not in (None, _family_name(predicate)):
        raise ValueError(f'{data.get("predicate")}: family does not match the predicate')
    return Fact(
        fact_id=str(data['fact_id']),
        predicate=predicate,
        subject_id=str(data['subject_id']),
        object_id=None if data.get('object_id') is None else str(data['object_id']),
        value=value_from_json(predicate, data.get('value') or {}),
        coordinate_frame=CoordinateFrame(data.get('coordinate_frame', 'none')),
        temporal_scope=TemporalScope(data.get('temporal_scope', 'shot')),
        source=Source(data.get('source', 'resolved_geometry')),
        certainty=Certainty(data.get('certainty', 'resolved')),
        unit=data.get('unit'),
        shot_id=data.get('shot_id'),
        start_s=None if data.get('start_s') is None else Decimal(str(data['start_s'])),
        end_s=None if data.get('end_s') is None else Decimal(str(data['end_s'])),
        measurement=data.get('measurement') or '',
        uncertainty=data.get('uncertainty'),
        evidence=tuple(str(item) for item in data.get('evidence') or ()),
    )


def _family_name(predicate: Predicate) -> str:
    from .ontology import FAMILY
    return FAMILY[predicate].value


def entity_to_json(entity: EntityRecord) -> dict:
    data = asdict(entity)
    if entity.pitch_deg is None:
        data.pop('pitch_deg')
    if entity.roll_deg is None:
        data.pop('roll_deg')
    for key, value in list(data.items()):
        if isinstance(value, Decimal):
            data[key] = float(value)
    return data


def entity_from_json(data: dict) -> EntityRecord:
    hints = typing.get_type_hints(EntityRecord)
    kwargs = {}
    for item in fields(EntityRecord):
        raw = data.get(item.name)
        if _is_decimal_annotation(hints[item.name]) and raw is not None:
            raw = Decimal(str(raw))
        kwargs[item.name] = raw
    return EntityRecord(**kwargs)


def shot_to_json(shot: ShotRecord) -> dict:
    data = asdict(shot)
    for key, value in list(data.items()):
        if isinstance(value, Decimal):
            data[key] = float(value)
        elif isinstance(value, tuple):
            data[key] = list(value)
    return data


def shot_from_json(data: dict) -> ShotRecord:
    hints = typing.get_type_hints(ShotRecord)
    kwargs = {}
    for item in fields(ShotRecord):
        raw = data.get(item.name)
        if _is_decimal_annotation(hints[item.name]) and raw is not None:
            raw = Decimal(str(raw))
        elif item.name == 'frame_indices' and raw is not None:
            raw = tuple(int(index) for index in raw)
        kwargs[item.name] = raw
    return ShotRecord(**kwargs)


def speech_to_json(speech: SpeechRecord) -> dict:
    data = asdict(speech)
    if not speech.addressee_ids:
        data.pop('addressee_ids')
    data['start_s'] = float(speech.start_s)
    data['end_s'] = float(speech.end_s)
    return data


def speech_from_json(data: dict) -> SpeechRecord:
    return SpeechRecord(
        event_id=str(data['event_id']),
        actor_id=str(data['actor_id']),
        picture=int(data['picture']),
        language=str(data['language']),
        text=str(data['text']),
        start_s=Decimal(str(data['start_s'])),
        end_s=Decimal(str(data['end_s'])),
        source_quote=data.get('source_quote'),
        addressee_ids=tuple(data.get('addressee_ids') or ()),
    )


def registry_to_json(registry: FactRegistry) -> dict:
    return {
        'entities': [entity_to_json(entity) for entity in registry.entities],
        'shots': [shot_to_json(shot) for shot in registry.shots],
        'facts': [fact_to_json(fact) for fact in registry.facts],
        'speech': [speech_to_json(speech) for speech in registry.speech],
        'author_text': registry.author_text,
        'duration_s': float(registry.duration_s),
        'fps': float(registry.fps),
        'aspect': registry.aspect,
        'diagnostics': list(registry.diagnostics),
        'provenance': [[key, value] for key, value in registry.provenance],
        'speech_complete': registry.speech_complete,
        'speech_unresolved': list(registry.speech_unresolved),
        **({'scene_type': registry.scene_type} if registry.scene_type != 'INTERIOR' else {}),
        **({'object_tracks': list(registry.object_tracks)} if registry.object_tracks else {}),
    }


_LEGACY_PROJECTED_TYPES = ('projected',)


def _upgrade_legacy_projected_fact(fact: Fact):
    """Move a legacy projected screen-bound fact to its correct predicate.

    Older contracts could store a full mathematical projection in
    ``screen_bounds`` with ``bounds_type='projected'``.  The source coordinates
    are retained; the frame intersection is derived, and no coordinate is
    clipped in place.  Visible/approximate-visible facts are untouched.
    """
    if fact.predicate != Predicate.SCREEN_BOUNDS:
        return fact, None
    value = fact.value
    if not isinstance(value, ScreenBoundsValue):
        return fact, None
    if value.bounds_type not in _LEGACY_PROJECTED_TYPES:
        return fact, None
    if value.visible_area_pct is not None:
        # A projected fact must not also claim a visible area.
        return fact, None
    intersection = frame_intersection(value.x_min, value.x_max, value.y_min, value.y_max)
    projected = ProjectedBoundsValue(
        value.x_min, value.x_max, value.y_min, value.y_max,
        intersection.clipped_x_min, intersection.clipped_x_max,
        intersection.clipped_y_min, intersection.clipped_y_max,
        intersection.intersects, intersection.fully_inside, intersection.fully_outside,
        intersection.edges, 'mathematical_projection')
    upgraded = replace(fact, predicate=Predicate.PROJECTED_BOUNDS, value=projected,
                       measurement='full mathematical projection; frame intersection is separate',
                       uncertainty='a frame intersection is not proof of visible pixels')
    note = (f'{fact.fact_id}: legacy {value.bounds_type!r} screen bounds '
            'upgraded to projected_bounds; source coordinates retained')
    return upgraded, note


def registry_from_json(data: dict) -> FactRegistry:
    facts = []
    diagnostics = list(str(item) for item in data.get('diagnostics') or ())
    for item in data['facts']:
        fact, note = _upgrade_legacy_projected_fact(fact_from_json(item))
        facts.append(fact)
        if note:
            diagnostics.append(note)
    return FactRegistry(
        entities=tuple(entity_from_json(item) for item in data['entities']),
        shots=tuple(shot_from_json(item) for item in data['shots']),
        facts=tuple(facts),
        speech=tuple(speech_from_json(item) for item in data['speech']),
        author_text=str(data.get('author_text') or ''),
        duration_s=Decimal(str(data.get('duration_s', 0))),
        fps=Decimal(str(data.get('fps', 24))),
        aspect=str(data.get('aspect', '16:9')),
        diagnostics=tuple(diagnostics),
        provenance=tuple((str(item[0]), str(item[1])) for item in data.get('provenance') or ()),
        speech_complete=bool(data.get('speech_complete', True)),
        speech_unresolved=tuple(str(item) for item in data.get('speech_unresolved') or ()),
        scene_type=str(data.get('scene_type') or 'INTERIOR'),
        object_tracks=tuple(item for item in data.get('object_tracks', ()) if isinstance(item, dict)),
    )
