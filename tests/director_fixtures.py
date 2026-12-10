"""Deterministic takes for the Director Compiler tests.

One spec produces both a valid FactRegistry contract and the matching RCS text,
so a test can mutate exactly one source and prove that the adapter rejects the
mismatch instead of repairing it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json

from spatial_director.director_compiler.contracts import packet_id
from spatial_director.semantic_v2.contract import contract_from_registry, dump_contract
from spatial_director.semantic_v2.facts import (Fact, FactRegistry, EntityRecord, ShotRecord,
                                                SpeechRecord, d, IdentityValue, ReferenceValue,
                                                PositionValue, OrientationValue,
                                                RelativePositionValue, DistanceValue,
                                                VisibilityValue, ScreenBoundsValue, DepthValue,
                                                OcclusionValue, CameraViewValue, EventValue,
                                                CameraRelationValue)
from spatial_director.semantic_v2.ontology import (Certainty, CoordinateFrame, Predicate, Source,
                                                   TemporalScope)

STATE_CATEGORY = {
    'visible': 'V', 'approx': 'V', 'occluded': 'H', 'outside': 'O', 'behind': 'B',
    'unresolved': 'U', 'peripheral': 'E', 'absent': 'N',
}


@dataclass
class Character:
    key: str
    label: str
    picture: int | None
    appearance: str = 'Appearance from the assigned Picture.'
    proxy: str | None = 'blue'
    station: dict | None = None


@dataclass
class ShotSpec:
    shot_id: str
    index: int
    first_frame: int
    last_frame: int
    states: dict
    camera_text: str = 'Static camera throughout this shot.'
    composition_text: str = 'The scene is composed as resolved.'
    performance_text: str = 'No timed authored performance supplied for this interval.'
    changes_text: str = 'No camera or resolved character-composition change is recorded.'
    camera_move: dict | None = None
    character_moves: list = field(default_factory=list)


@dataclass
class TakeSpec:
    characters: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    shots: list = field(default_factory=list)
    speech: list = field(default_factory=list)
    duration_s: Decimal = Decimal('2.000')
    fps: Decimal = Decimal('24')
    aspect: str = '16:9'
    title: str = 'Test take'
    environment: str = 'A plain test room.'
    environment_pictures: tuple = ()
    environment_label: str = 'Test room'
    environment_subject: int = 99
    architecture: str = 'The room is a simple enclosed volume.'
    anchor_title: str = 'SUPPORT'
    anchor_text: str = 'A support is present.'
    staging: str = 'Staging is resolved.'
    soundscape: str = 'The room is quiet.'
    music: str = ''
    video_number: int | None = 1
    include_video_line: bool = True


def _entity(key, label, kind, picture=None, x=0.0, z=0.0, width=0.5, depth=0.4, height=1.7):
    return EntityRecord(
        source_id=key, label=label, name=label, kind=kind, picture=picture, present=True,
        x_m=d(x), y_m=d(0), z_m=d(z), width_m=d(width), depth_m=d(depth), height_m=d(height),
        yaw_deg=d(0), shape='box', description='')


def _bounds(index):
    left = 0.05 + 0.1 * index
    return (d(left), d(left + 0.12), d(0.2), d(0.8))


def build_take(spec: TakeSpec):
    """Return (registry, rcs_text) for one deterministic take."""
    entities = [_entity(item.key, item.label, 'character', item.picture)
                for item in spec.characters]
    entities += [_entity(item['key'], item['label'], item.get('kind', 'object'),
                         item.get('picture'))
                 for item in spec.objects]
    facts = []
    counter = [0]

    def add(predicate, subject, value, *, shot=None, scope=TemporalScope.WHOLE_TAKE,
            frame=CoordinateFrame.WORLD, source=Source.GEOMETRY,
            certainty=Certainty.RESOLVED, object_id=None, start=None, end=None, unit=None):
        counter[0] += 1
        facts.append(Fact(
            fact_id=f'f_{counter[0]:04d}', predicate=predicate, subject_id=subject,
            object_id=object_id, value=value, coordinate_frame=frame, temporal_scope=scope,
            source=source, certainty=certainty, unit=unit, shot_id=shot,
            start_s=start, end_s=end, measurement='test fixture'))

    numbers = {item.key: index + 1 for index, item in enumerate(spec.characters)}
    for item in spec.characters:
        add(Predicate.IDENTITY, item.key,
            IdentityValue(item.label, item.label, 'character', item.picture, True),
            frame=CoordinateFrame.CATEGORICAL, source=Source.REFERENCE,
            certainty=Certainty.REPORTED)
        if item.picture is not None:
            add(Predicate.REFERENCE, item.key,
                ReferenceValue(item.picture, item.proxy, 'appearance'),
                frame=CoordinateFrame.CATEGORICAL, source=Source.REFERENCE,
                certainty=Certainty.REPORTED)
        add(Predicate.POSITION, item.key,
            PositionValue(d(0), d(0), d(0), d(0.5), d(0.4), d(1.7), d(0), 'mannequin'))
        if item.station:
            station = item.station
            add(Predicate.RELATIVE_POSITION, item.key,
                RelativePositionValue('station', station['parent'], station.get('side', 'north'),
                                      '-z', d(0.5), d(station.get('end_distance', 0.4)),
                                      station.get('end', 'west'), None, 'base point to edge',
                                      None, station.get('end', 'west'), 'east',
                                      None, None),
                frame=CoordinateFrame.ENTITY_LOCAL, object_id=station['parent'])
            add(Predicate.DISTANCE, item.key,
                DistanceValue(d(station.get('edge_distance', 0.3)), 'base_point_to_footprint',
                              'long_edge', None),
                frame=CoordinateFrame.ENTITY_LOCAL, object_id=station['parent'], unit='m')
            add(Predicate.ORIENTATION, item.key,
                OrientationValue(station.get('direction', 'north'), d(0),
                                 station.get('facing'), station.get('relation', 'along'),
                                 'positive', bool(station.get('separated'))),
                frame=CoordinateFrame.WORLD)

    shots = []
    for shot in spec.shots:
        start = Decimal(shot.first_frame) / spec.fps
        end = Decimal(shot.last_frame + 1) / spec.fps
        shots.append(ShotRecord(
            shot_id=shot.shot_id, index=shot.index, start_s=start, end_s=end, mode='metric',
            status='resolved', camera_x_m=d(0), camera_y_m=d(1.5), camera_z_m=d(0),
            target_x_m=d(0), target_y_m=d(1.2), target_z_m=d(1), fov_y_deg=d(40),
            frame_indices=tuple(range(shot.first_frame, shot.last_frame + 1))))
        add(Predicate.CAMERA, 'camera',
            CameraRelationValue(shot.shot_id, d(0), d(1.5), d(0), d(0), d(1.2), d(1),
                                'north', d(40), 'metric', None, None, None, None, None,
                                None, None, None, None, None, None, None, None, None),
            shot=shot.shot_id, scope=TemporalScope.SHOT, frame=CoordinateFrame.CAMERA,
            start=start, end=end)
        for index, item in enumerate(spec.characters):
            state = shot.states.get(item.key, 'visible')
            category = STATE_CATEGORY.get(state, 'U')
            add(Predicate.VISIBILITY, item.key,
                VisibilityValue(category, 'raster_visible' if state == 'visible' else 'test',
                                'visible' if category == 'V' else None, None),
                shot=shot.shot_id, scope=TemporalScope.FRAME, frame=CoordinateFrame.SCREEN,
                source=Source.RENDERED,
                certainty=Certainty.RASTER_CONFIRMED if state == 'visible' else
                Certainty.PROXY_CONFIRMED, start=start, end=start)
            if state in ('visible', 'approx'):
                x0, x1, y0, y1 = _bounds(index)
                add(Predicate.SCREEN_BOUNDS, item.key,
                    ScreenBoundsValue(x0, x1, y0, y1, 'visible' if state == 'visible'
                                      else 'approximate-visible', d(5),
                                      'left' if index == 0 else 'right', 'centre'),
                    shot=shot.shot_id, scope=TemporalScope.FRAME,
                    frame=CoordinateFrame.SCREEN, source=Source.RENDERED,
                    certainty=Certainty.RASTER_CONFIRMED if state == 'visible' else
                    Certainty.PROXY_CONFIRMED, start=start, end=start)
                add(Predicate.DEPTH, item.key,
                    DepthValue(d(2 + index), d(1.8 + index), d(2.2 + index), 'midground'),
                    shot=shot.shot_id, scope=TemporalScope.FRAME, frame=CoordinateFrame.CAMERA,
                    source=Source.RENDERED, certainty=Certainty.RASTER_CONFIRMED,
                    start=start, end=start, unit='m')
                add(Predicate.CAMERA_VIEW, item.key,
                    CameraViewValue(shot.shot_id, item.key, 'rear', 'rear', d(160),
                                    'toward screen-right', 'north', d(3), d(0)),
                    shot=shot.shot_id, scope=TemporalScope.FRAME, frame=CoordinateFrame.CAMERA,
                    source=Source.RENDERED, start=start, end=start)
            elif state == 'occluded':
                add(Predicate.OCCLUSION, item.key,
                    OcclusionValue(('table',) if any(o['key'] == 'table' for o in spec.objects)
                                   else (), 'partly_occluded', d(20)),
                    shot=shot.shot_id, scope=TemporalScope.FRAME, frame=CoordinateFrame.SCREEN,
                    source=Source.RENDERED, start=start, end=start)
        if shot.camera_move:
            move = shot.camera_move
            add(Predicate.CAMERA_MOVE, 'camera',
                EventValue('camera_move', d(move['start']), d(move['end']), None, None,
                           'camera', d(move.get('distance', 0.4)), move.get('toward', 'east'),
                           None),
                shot=shot.shot_id, scope=TemporalScope.INTERVAL, frame=CoordinateFrame.CAMERA,
                source=Source.RENDERED, start=d(move['start']), end=d(move['end']), unit='m')
        for move in shot.character_moves:
            add(Predicate.CHARACTER_MOVE, move['key'],
                EventValue('character_move', d(move['start']), d(move['end']), None, None,
                           'resolved_motion', d(move.get('distance', 0.5)),
                           move.get('toward', 'east'), None),
                shot=shot.shot_id, scope=TemporalScope.INTERVAL, frame=CoordinateFrame.WORLD,
                source=Source.MOTION, start=d(move['start']), end=d(move['end']), unit='m')

    speeches = []
    for item in spec.speech:
        speeches.append(SpeechRecord(
            event_id=item['event_id'], actor_id=item['actor'], picture=int(item['picture']),
            language=item.get('language', 'English'), text=item['text'],
            start_s=d(item['start']), end_s=d(item['end'])))

    registry = FactRegistry(
        entities=tuple(entities), shots=tuple(shots), facts=tuple(facts), speech=tuple(speeches),
        author_text='', duration_s=spec.duration_s, fps=spec.fps, aspect=spec.aspect,
        diagnostics=(), provenance=(), speech_complete=True, speech_unresolved=())
    return registry, rcs_text(spec, registry)


def _time(value):
    return f'{Decimal(value):.3f}'


def rcs_text(spec: TakeSpec, registry):
    lines = ['RESOLVED CINEMATIC SCENE v1.0d',
             f'Take: {spec.title} / {_time(spec.duration_s)} s / {spec.aspect} / '
             f'{int(spec.fps) if Decimal(spec.fps) == Decimal(spec.fps).to_integral_value() else spec.fps} fps',
             'Task: test take.', '', '[IDENTITY]']
    subject_number = {item.key: index + 1 for index, item in enumerate(spec.characters)}
    for item in spec.characters:
        picture = f'<Picture {item.picture}>' if item.picture is not None else 'Picture unassigned'
        lines.append(f'{item.label} | {picture} | <Subject {subject_number[item.key]}> | '
                     f'{item.appearance}')
    if spec.include_video_line and spec.video_number:
        lines.append(f'<Video {spec.video_number}> | Structure reference only.')
    if spec.environment_pictures:
        refs = ', '.join(f'<Picture {number}>' for number in spec.environment_pictures)
        lines.append(f'{spec.environment_label} | <Subject {spec.environment_subject}> | '
                     f'The environment is reproduced from {refs}.')
    lines += ['', '[WORLD]', 'ENVIRONMENT: ' + spec.environment,
              'ARCHITECTURE: ' + spec.architecture,
              f'{spec.anchor_title}: ' + spec.anchor_text,
              'STAGING: ' + spec.staging, '', '[SHOTS]', '']
    for shot in spec.shots:
        start = Decimal(shot.first_frame) / spec.fps
        end = Decimal(shot.last_frame + 1) / spec.fps
        lines.append(f'SHOT {shot.index + 1:02d} | {_time(start)}–{_time(end)} s | '
                     f'frames {shot.first_frame}–{shot.last_frame}')
        lines.append('CAMERA: ' + shot.camera_text)
        confirmed = [item for item in spec.characters
                     if shot.states.get(item.key, 'visible') == 'visible']
        lines.append(f'CAST (at opening; {len(confirmed)} confirmed visible character'
                     f'{"s" if len(confirmed) != 1 else ""}):')
        for item in spec.characters:
            state = shot.states.get(item.key, 'visible')
            line = f'{item.label} | <Subject {subject_number[item.key]}> | ' \
                   f'Picture {item.picture} | '
            if state in ('visible', 'approx'):
                left = 5 + 10 * spec.characters.index(item)
                line += f'screen {left}–{left + 12}%, height about 50%, screen region.'
            elif state == 'occluded':
                line += 'partly hidden by the support.'
            elif state == 'outside':
                line += 'outside the frame at opening.'
            elif state == 'behind':
                line += 'behind the camera at opening.'
            elif state == 'unresolved':
                line += 'visibility unresolved at opening.'
            else:
                line += 'not present.'
            lines.append(line)
        lines.append('COMPOSITION: ' + shot.composition_text)
        lines.append('PERFORMANCE: ' + shot.performance_text)
        lines.append('CHANGES: ' + shot.changes_text)
        lines.append('')
    lines += ['[AUDIO]', 'Authored sound environment: ' + spec.soundscape]
    for index, item in enumerate(spec.speech, 1):
        lines.append(f'A{index} | Speaker: {item["label"]} | <Subject {item["subject"]}> | '
                     f'<Picture {item["picture"]}>')
        lines.append('Addressee: ' + item.get('addressee', 'not specified'))
        lines.append(f'Start: {_time(item["start"])} s | End: {_time(item["end"])} s | '
                     f'Language: {item.get("language", "English")}')
        lines.append('Exact dialogue: ' + item['text'])
    if not spec.speech:
        lines.append('No structured speech events supplied.')
    lines.append('Non-diegetic music: ' + (spec.music or 'none authored'))
    lines.append('[/AUDIO]')
    return '\n'.join(lines) + '\n'


def contract_text(registry):
    return dump_contract(contract_from_registry(registry))


def base_spec(**overrides):
    """Two characters, one table, one 2-second shot, no speech."""
    spec = TakeSpec(
        characters=[
            Character('niza', 'Niza', 1, 'Niza in a grey jacket.', 'blue',
                      {'parent': 'table', 'side': 'south', 'end': 'west',
                       'end_distance': 0.4, 'edge_distance': 0.3, 'direction': 'north',
                       'facing': 'irma', 'relation': 'along'}),
            Character('irma', 'Irma', 2, 'Irma in a white coat.', 'orange',
                      {'parent': 'table', 'side': 'south', 'end': 'east',
                       'end_distance': 0.6, 'edge_distance': 0.3, 'direction': 'north',
                       'facing': 'niza', 'relation': 'along'}),
        ],
        objects=[{'key': 'table', 'label': 'Work table', 'kind': 'object'}],
        shots=[ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'},
                        performance_text='Niza folds her hands.')],
        environment_pictures=(3,),
        duration_s=Decimal(2),
    )
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec


def response_for(packet, events_by_shot, **overrides):
    """Wrap event dictionaries into a valid response body."""
    body = {
        'schema': 'spatialdirector.director_performance/1',
        'packet_id': packet_id(packet),
        'shots': [{'shot_id': shot_id, 'events': events}
                  for shot_id, events in events_by_shot.items()],
        'soundscape': None,
        'music': None,
        'unresolved': [],
    }
    body.update(overrides)
    return json.dumps(body, ensure_ascii=False)
