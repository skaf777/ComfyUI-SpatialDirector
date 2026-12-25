"""Semantic consistency validation before language realization.

Conflicts are never resolved by silently choosing the more convenient version:
an established source hierarchy may replace a lower-precedence duplicate in the
planner, while a contradiction inside one scope is a compilation error.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .facts import Fact, FactRegistry, frame_intersection
from .ontology import Certainty, CoordinateFrame, Predicate, Source, TemporalScope
from .planner import FactPlan


class SemanticValidationError(ValueError):
    """The selected facts contradict each other or an established contract rule."""


ALLOWED_FRAMES = {
    Predicate.IDENTITY: {CoordinateFrame.CATEGORICAL},
    Predicate.REFERENCE: {CoordinateFrame.CATEGORICAL},
    Predicate.POSITION: {CoordinateFrame.WORLD},
    Predicate.ORIENTATION: {CoordinateFrame.WORLD},
    Predicate.RELATIVE_POSITION: {CoordinateFrame.WORLD, CoordinateFrame.ENTITY_LOCAL,
                                  CoordinateFrame.ANATOMICAL},
    Predicate.DISTANCE: {CoordinateFrame.WORLD, CoordinateFrame.ENTITY_LOCAL,
                         CoordinateFrame.ANATOMICAL, CoordinateFrame.CAMERA},
    Predicate.ALIGNMENT: {CoordinateFrame.WORLD},
    Predicate.SUPPORT: {CoordinateFrame.WORLD},
    Predicate.CONTAINMENT: {CoordinateFrame.WORLD},
    Predicate.CONTACT: {CoordinateFrame.WORLD},
    Predicate.ATTACHMENT: {CoordinateFrame.WORLD},
    Predicate.PROJECTED_BOUNDS: {CoordinateFrame.SCREEN},
    Predicate.SCREEN_BOUNDS: {CoordinateFrame.SCREEN},
    Predicate.SCREEN_ORDER: {CoordinateFrame.SCREEN},
    Predicate.SCREEN_OVERLAP: {CoordinateFrame.SCREEN},
    Predicate.SCREEN_AXIS: {CoordinateFrame.SCREEN},
    Predicate.SCREEN_AREA: {CoordinateFrame.SCREEN},
    Predicate.DEPTH: {CoordinateFrame.CAMERA},
    Predicate.VISIBILITY: {CoordinateFrame.SCREEN},
    Predicate.OCCLUSION: {CoordinateFrame.SCREEN},
    Predicate.CROP: {CoordinateFrame.SCREEN},
    Predicate.CAMERA: {CoordinateFrame.CAMERA},
    Predicate.CAMERA_VIEW: {CoordinateFrame.CAMERA},
    Predicate.VISIBILITY_CHANGE: {CoordinateFrame.SCREEN},
    Predicate.CAMERA_MOVE: {CoordinateFrame.CAMERA},
    Predicate.CHARACTER_MOVE: {CoordinateFrame.WORLD},
    Predicate.SCALE_CHANGE: {CoordinateFrame.SCREEN},
}


@dataclass(frozen=True)
class ValidationReport:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _outside(value: Decimal, low: Decimal, high: Decimal) -> bool:
    return value < low or value > high


def _validate_value(fact: Fact, errors: list[str]) -> None:
    try:
        value = fact.typed_value()
    except TypeError as exc:
        errors.append(str(exc))
        return
    predicate = fact.predicate
    if predicate == Predicate.PROJECTED_BOUNDS:
        for label, number in (('x_min', value.x_min), ('x_max', value.x_max),
                              ('y_min', value.y_min), ('y_max', value.y_max)):
            if not number.is_finite():
                errors.append(f'{fact.fact_id}: {label} is not finite')
        if value.x_min > value.x_max or value.y_min > value.y_max:
            errors.append(f'{fact.fact_id}: inverted projected bounds')
        if all(number.is_finite() for number in
               (value.x_min, value.x_max, value.y_min, value.y_max)):
            expected = frame_intersection(value.x_min, value.x_max, value.y_min, value.y_max)
            actual = (value.clipped_x_min, value.clipped_x_max, value.clipped_y_min,
                      value.clipped_y_max, value.intersects_frame, value.fully_inside,
                      value.fully_outside, value.clipped_edges)
            if actual != (expected.clipped_x_min, expected.clipped_x_max,
                          expected.clipped_y_min, expected.clipped_y_max, expected.intersects,
                          expected.fully_inside, expected.fully_outside, expected.edges):
                errors.append(f'{fact.fact_id}: projected frame intersection is inconsistent '
                              'with its source bounds')
        if value.fully_inside and not value.intersects_frame:
            errors.append(f'{fact.fact_id}: fully inside projection does not intersect the frame')
        if value.fully_outside and value.intersects_frame:
            errors.append(f'{fact.fact_id}: fully outside projection intersects the frame')
        if value.intersects_frame:
            clipped = (value.clipped_x_min, value.clipped_x_max,
                       value.clipped_y_min, value.clipped_y_max)
            if any(item is None for item in clipped):
                errors.append(f'{fact.fact_id}: intersecting projection has no clipped bounds')
            else:
                for label, number in zip(('clipped_x_min', 'clipped_x_max',
                                          'clipped_y_min', 'clipped_y_max'), clipped):
                    if _outside(number, Decimal('0'), Decimal('1')):
                        errors.append(f'{fact.fact_id}: {label} is outside the unit frame')
                if value.clipped_x_min > value.clipped_x_max or \
                        value.clipped_y_min > value.clipped_y_max:
                    errors.append(f'{fact.fact_id}: inverted clipped bounds')
        elif any(item is not None for item in (value.clipped_x_min, value.clipped_x_max,
                                               value.clipped_y_min, value.clipped_y_max)):
            errors.append(f'{fact.fact_id}: non-intersecting projection carries clipped bounds')
        if any(edge not in ('left', 'right', 'top', 'bottom') for edge in value.clipped_edges):
            errors.append(f'{fact.fact_id}: unknown projected edge')
        if value.fully_inside and value.clipped_edges:
            errors.append(f'{fact.fact_id}: fully inside projection carries clipped edges')
        if value.fully_outside and not value.clipped_edges:
            errors.append(f'{fact.fact_id}: fully outside projection has no clipped edge')
    elif predicate == Predicate.SCREEN_BOUNDS:
        if value.bounds_type not in ('visible', 'approximate-visible'):
            errors.append(f'{fact.fact_id}: screen bounds are {value.bounds_type!r}; visible '
                          'and approximate-visible are the only visible-bound types')
        if value.x_min > value.x_max or value.y_min > value.y_max:
            errors.append(f'{fact.fact_id}: inverted visible bounds')
        for label, number in (('x_min', value.x_min), ('x_max', value.x_max),
                              ('y_min', value.y_min), ('y_max', value.y_max)):
            if _outside(number, Decimal('0'), Decimal('1')):
                errors.append(f'{fact.fact_id}: {label} {number} is outside the visible '
                              'screen range [0, 1]')
        if value.visible_area_pct is not None and _outside(value.visible_area_pct, Decimal('0'),
                                                           Decimal('100')):
            errors.append(f'{fact.fact_id}: visible area is outside 0-100 percent')
    elif predicate == Predicate.SCREEN_AREA:
        if _outside(value.visible_area_pct, Decimal('0'), Decimal('100')):
            errors.append(f'{fact.fact_id}: visible area is outside 0-100 percent')
        if value.visible_fraction_pct is not None and _outside(value.visible_fraction_pct,
                                                              Decimal('0'), Decimal('100')):
            errors.append(f'{fact.fact_id}: visible fraction is outside 0-100 percent')
    elif predicate == Predicate.DISTANCE:
        if value.distance_m < 0:
            errors.append(f'{fact.fact_id}: distance is negative')
    elif predicate == Predicate.DEPTH:
        # Centre depth is signed: a visible object may cross the camera plane
        # while its centre is behind it. Surface depths are separate evidence.
        if not value.centre_m.is_finite():
            errors.append(f'{fact.fact_id}: camera-space centre depth is not finite')
        if any(number is not None and not number.is_finite()
               for number in (value.near_m, value.far_m)):
            errors.append(f'{fact.fact_id}: visible surface depth is not finite')
        elif value.near_m is not None and value.far_m is not None and value.near_m > value.far_m:
            errors.append(f'{fact.fact_id}: inverted visible surface depth range')
    elif predicate == Predicate.RELATIVE_POSITION:
        if value.along_fraction is not None and _outside(value.along_fraction, Decimal('0'),
                                                         Decimal('1')):
            errors.append(f'{fact.fact_id}: station fraction is outside 0-1')
        if value.distance_to_end_m is not None and value.distance_to_end_m < 0:
            errors.append(f'{fact.fact_id}: distance to end is negative')
    elif predicate == Predicate.ORIENTATION:
        if value.yaw_deg is not None and _outside(value.yaw_deg, Decimal('0'), Decimal('360')):
            errors.append(f'{fact.fact_id}: yaw is outside 0-360 degrees')
    elif predicate == Predicate.SCREEN_AXIS:
        if value.orientation not in ('horizontal', 'vertical', 'diagonal'):
            errors.append(f'{fact.fact_id}: unknown axis orientation')
        if value.entirely_off_frame and value.axis_kind != 'outside':
            errors.append(f'{fact.fact_id}: an off-frame axis is not marked outside')
    elif predicate == Predicate.SCREEN_OVERLAP:
        if value.relation not in ('partial', 'contains', 'contained', 'indeterminate'):
            errors.append(f'{fact.fact_id}: unknown screen overlap relation')
        if value.relation == 'indeterminate' and fact.certainty != Certainty.UNRESOLVED:
            errors.append(f'{fact.fact_id}: an indeterminate interval cannot be certain')
    elif predicate == Predicate.CROP:
        if any(edge not in ('left', 'right', 'top', 'bottom') for edge in value.edges):
            errors.append(f'{fact.fact_id}: unknown frame edge')
    elif predicate == Predicate.VISIBILITY:
        if value.category not in ('V', 'P', 'E', 'H', 'B', 'O', 'U', 'N'):
            errors.append(f'{fact.fact_id}: unknown visibility category {value.category!r}')
    elif predicate in (Predicate.VISIBILITY_CHANGE, Predicate.CAMERA_MOVE,
                       Predicate.CHARACTER_MOVE, Predicate.SCALE_CHANGE):
        if value.end_s is not None and value.end_s < value.at_s:
            errors.append(f'{fact.fact_id}: event ends before it starts')
        if predicate == Predicate.CAMERA_MOVE and value.after == 'static' and (value.distance_m or 0) > 0:
            errors.append(f'{fact.fact_id}: a static camera cannot travel a positive distance')


def _validate_frame(fact: Fact, errors: list[str]) -> None:
    allowed = ALLOWED_FRAMES.get(fact.predicate)
    if allowed is not None and fact.coordinate_frame not in allowed:
        errors.append(f'{fact.fact_id}: {fact.predicate.value} is not valid in '
                      f'{fact.coordinate_frame.value} coordinates')


def _validate_scope(fact: Fact, registry: FactRegistry, errors: list[str]) -> None:
    shots = {shot.shot_id: shot for shot in registry.shots}
    if fact.shot_id is not None and fact.shot_id not in shots:
        errors.append(f'{fact.fact_id}: unknown shot {fact.shot_id!r}')
        return
    if fact.temporal_scope in (TemporalScope.SHOT, TemporalScope.FRAME,
                               TemporalScope.INTERVAL, TemporalScope.INSTANT):
        if fact.shot_id is None:
            errors.append(f'{fact.fact_id}: shot-scoped fact has no shot id')
            return
        shot = shots[fact.shot_id]
        if fact.start_s is not None and fact.start_s < shot.start_s - Decimal('0.0005'):
            errors.append(f'{fact.fact_id}: starts before its shot')
        if fact.end_s is not None and fact.end_s > shot.end_s + Decimal('0.0005'):
            errors.append(f'{fact.fact_id}: ends after its shot')
    elif fact.shot_id is not None:
        errors.append(f'{fact.fact_id}: whole-take fact carries a shot id')


def _validate_consistency(plan: FactPlan, errors: list[str]) -> None:
    facts = plan.selected
    visibility: dict[tuple[str, str | None], Fact] = {}
    for fact in plan.registry.facts:
        if fact.predicate == Predicate.VISIBILITY:
            visibility[(fact.subject_id, fact.shot_id)] = fact
    for fact in facts:
        category = visibility.get((fact.subject_id, fact.shot_id))
        value = fact.typed_value()
        if fact.predicate == Predicate.OCCLUSION:
            if category is not None and category.typed_value().category in ('V', 'P'):
                if value.relation == 'fully_occluded':
                    errors.append(f'{fact.fact_id}: fully occluded entity is also declared visible')
        if fact.predicate in (Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA, Predicate.CROP):
            if category is not None and category.typed_value().category != 'V':
                errors.append(f'{fact.fact_id}: visible-bound fact on a non-visible entity')
        if fact.predicate in (Predicate.SCREEN_ORDER, Predicate.SCREEN_OVERLAP):
            for identity in (fact.subject_id, fact.object_id):
                entry = visibility.get((identity, fact.shot_id))
                if entry is not None and entry.typed_value().category != 'V':
                    errors.append(f'{fact.fact_id}: screen interval fact uses a non-visible '
                                  f'entity {identity!r}')
        if fact.predicate == Predicate.CONTACT and (fact.source != Source.GEOMETRY
                                                    or fact.certainty != Certainty.RESOLVED):
            errors.append(f'{fact.fact_id}: contact is not confirmed by resolved geometry')
        if fact.predicate == Predicate.ATTACHMENT and fact.source != Source.GEOMETRY:
            errors.append(f'{fact.fact_id}: attachment is not confirmed by resolved geometry')

    pairs: dict[tuple[str, str, str | None], set[str]] = {}
    for fact in facts:
        if fact.predicate in (Predicate.SCREEN_ORDER, Predicate.SCREEN_OVERLAP):
            key = tuple(sorted((fact.subject_id, fact.object_id or ''))) + (fact.shot_id,)
            pairs.setdefault(key, set()).add(fact.predicate.value)
            if fact.predicate == Predicate.SCREEN_OVERLAP and fact.certainty == Certainty.RASTER_CONFIRMED:
                errors.append(f'{fact.fact_id}: screen interval overlap is not physical occlusion')
    for key, kinds in pairs.items():
        if len(kinds) > 1:
            errors.append(f'{key[0]}/{key[1]} in {key[2]}: order and overlap are both asserted '
                          'for one interval pair')

    orders: dict[tuple[str, str, str | None], str] = {}
    for fact in facts:
        if fact.predicate != Predicate.SCREEN_ORDER:
            continue
        key = tuple(sorted((fact.subject_id, fact.object_id or ''))) + (fact.shot_id,)
        value = fact.typed_value()
        relation = value.relation
        if key in orders and orders[key] != relation:
            errors.append(f'{fact.fact_id}: contradictory screen order for one interval pair')
        orders[key] = relation


def validate(plan: FactPlan) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    registry = plan.registry
    ids = {entity.source_id for entity in registry.entities}
    ids.add('camera')
    camera_shots = {fact.shot_id for fact in plan.selected if fact.predicate == Predicate.CAMERA}
    for shot in registry.shots:
        if shot.status == 'rendered' and shot.shot_id not in camera_shots:
            errors.append(f'{shot.shot_id}: rendered shot has no resolved camera fact')
    for fact in plan.registry.facts:
        if not isinstance(fact.predicate, Predicate):
            errors.append(f'{fact.fact_id}: predicate is not typed')
        if fact.subject_id not in ids:
            errors.append(f'{fact.fact_id}: unknown subject {fact.subject_id!r}')
        if fact.object_id is not None and fact.object_id not in ids:
            errors.append(f'{fact.fact_id}: unknown object {fact.object_id!r}')
        if fact.source == Source.AUTHORED and fact.predicate in (
                Predicate.POSITION, Predicate.ORIENTATION, Predicate.DISTANCE,
                Predicate.RELATIVE_POSITION, Predicate.SUPPORT, Predicate.CONTAINMENT):
            errors.append(f'{fact.fact_id}: authored text cannot establish physical geometry')
        _validate_frame(fact, errors)
        _validate_scope(fact, registry, errors)
        _validate_value(fact, errors)
    _validate_consistency(plan, errors)
    if registry.speech_complete is False:
        warnings.append('structured speech block is incomplete: ' +
                        ('; '.join(registry.speech_unresolved) or 'unresolved lines'))
    return ValidationReport(tuple(errors), tuple(warnings))


def validate_or_raise(plan: FactPlan) -> ValidationReport:
    report = validate(plan)
    if report.errors:
        raise SemanticValidationError('; '.join(report.errors))
    return report
