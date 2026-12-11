import json
from pathlib import Path
import unittest
from dataclasses import replace
from decimal import Decimal

from spatial_director.semantic_v2.contract import parse_contract
from spatial_director.resolved_cinematic_scene import (
    _raster_changes, _storyboard_directions)
from spatial_director.resolved_cinematic_scene import serialize as _serialize


def serialize(*args, **kwargs):
    """This module pins the v2.0 readable card, kept as the regression reference."""
    kwargs.setdefault('version', '2.0')
    return _serialize(*args, **kwargs)

ROOT = Path(__file__).resolve().parents[1]


class ResolvedSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = parse_contract((ROOT / 'fixtures/spatial_facts.json').read_text(encoding='utf-8')).registry
        cls.original = (ROOT / 'fixtures/original_take.txt').read_text(encoding='utf-8')
        cls.result = serialize(cls.registry, original_take=cls.original)

    def test_sections_and_cuts(self):
        text = self.result.text
        positions = [text.index(s) for s in ('[IDENTITY]', '[WORLD]', '[SHOTS]', '[AUDIO]', '[/AUDIO]')]
        self.assertEqual(positions, sorted(positions))
        for item in ('0.000–2.000 s | frames 0–47', '2.000–4.625 s | frames 48–110',
                     '4.625–7.000 s | frames 111–167', '7.000–10.000 s | frames 168–239'):
            self.assertIn(item, text)
        self.assertNotIn('00:04.600', text)
        self.assertEqual(text, serialize(self.registry, original_take=self.original).text)

    def test_binding_staging_speech_and_disputed_visibility(self):
        text = self.result.text
        for phrase in ('Niza | <Picture 1> | <Subject 1>', 'Chara | <Picture 2> | <Subject 2>',
                       'Irma | <Picture 3> | <Subject 3>', 'Tair | <Picture 4> | <Subject 4>',
                       'long axis running east–west', 'turns her head from the artefact',
                       'why are its systems compatible with human biology?', 'Addressee: Chara',
                       'Irma: her black armoured gloves folded', 'Authored sound environment: The laboratory is quiet.'):
            self.assertIn(phrase, text)
        shot2 = text.split('SHOT 02', 1)[1].split('SHOT 03', 1)[0]
        shot3 = text.split('SHOT 03', 1)[1].split('SHOT 04', 1)[0]
        shot4 = text.split('SHOT 04', 1)[1].split('[AUDIO]', 1)[0]
        self.assertIn("Niza and Irma are on the camera's side", shot2)
        self.assertIn('Chara and Tair are across it', shot2)
        self.assertIn('Niza and Irma are across it', shot4)
        self.assertIn('Niza | <Subject 1>', shot4)
        self.assertIn('partly hidden by central research workstation', shot4)
        self.assertIn('no confirmed visible pixels', shot3)
        self.assertNotIn('Irma: outside → visible', shot3)
        self.assertIn('Tair is seen through the transparent', shot3)
        self.assertNotIn('<Video 1>', text)
        self.assertNotIn('<Audio 1>', text)
        self.assertTrue(self.result.sources)

    def test_explicit_references(self):
        metadata = json.dumps({'video': {'number': 2}, 'audio': {'number': 3, 'role': 'voice timbre only', 'speaker_id': 'irma', 'voice_id': 'S1'}})
        text = serialize(self.registry, original_take=self.original, reference_metadata=metadata).text
        self.assertIn('<Video 2>', text)
        self.assertIn('<Audio 3>', text)
        self.assertIn('voice (S1)', text)
        self.assertIn('All four characters appear at least once.', text)
        self.assertNotIn('<Audio 1>', text)

    def test_reference_layout_and_audio_context(self):
        text = self.result.text
        self.assertIn('Take: LAB-03 / 10.000 s / 16:9 / 24 fps', text)
        self.assertIn('Task: Ref2VA reference generation + audio reference.', text)
        self.assertIn('\nWORKSTATION: ', text)
        self.assertIn('Four fixed standing stations throughout.', text)
        self.assertIn('CAST (screen left to right at opening; unchanged):', text)
        self.assertIn('Niza | <Subject 1> | Picture 1 | screen 17–24%, height about 50%', text)
        self.assertIn('The continuous event crosses only the cut at 2.000 s.', text)
        self.assertIn('Only Irma articulates during A1', text)
        self.assertIn('Non-diegetic music: none authored.', text)

    def test_orientation_camera_and_screen_are_separate(self):
        text = self.result.text
        shot1 = text.split('SHOT 01', 1)[1].split('SHOT 02', 1)[0]
        self.assertIn('Physical orientation: faces north.', shot1)
        self.assertIn('Camera view: rear three-quarter from behind.', shot1)
        self.assertIn('Projected body direction on screen: toward screen-right.', shot1)
        self.assertIn('viewing angle, not a tilt of the object', shot1)
        shot2 = text.split('SHOT 02', 1)[1].split('SHOT 03', 1)[0]
        self.assertIn("On screen, the central research workstation", shot2)
        self.assertIn('top-surface long axis', shot2)
        self.assertIn('physical east–west long axis', shot1)

    def test_camera_main_anchor_and_room_versus_map_extent(self):
        text = self.result.text
        shot1 = text.split('SHOT 01', 1)[1].split('SHOT 02', 1)[0]
        shot2 = text.split('SHOT 02', 1)[1].split('SHOT 03', 1)[0]
        self.assertIn('2.66 m from the central research workstation footprint', shot1)
        self.assertIn('southeast corner sector', shot1)
        self.assertIn('1.2 m from the central research workstation footprint, on its south long side, near its west end', shot2)
        architecture = text.split('ARCHITECTURE:', 1)[1].split('WORKSTATION:', 1)[0]
        self.assertIn('The complete spatial map spans', architecture)
        self.assertIn('not the size of a single room', architecture)
        self.assertIn('The primary room around the central research workstation', architecture)
        self.assertIn('This is the room extent, not the full spatial-map extent', architecture)

    def test_qualitative_layout_and_transparent_reading(self):
        text = self.result.text
        shot1 = text.split('SHOT 01', 1)[1].split('SHOT 02', 1)[0]
        shot4 = text.split('SHOT 04', 1)[1].split('[AUDIO]', 1)[0]
        self.assertIn('Screen layout — screen-left region:', shot1)
        self.assertIn('lies between', shot1)
        self.assertIn('seen through the transparent', shot1)
        self.assertIn('Screen layout —', shot4)
        self.assertIn('on the far side of the central research workstation from the camera', shot4)
        self.assertIn('which lies between the camera and the character', shot4)

    def test_near_empty_visible_mask_does_not_claim_exit(self):
        from spatial_director.spatial_facts import pose_key
        frames = [{'frame_index': 0, 'position': (0,), 'target': (1,), 'fov_y_deg': 40},
                  {'frame_index': 1, 'position': (1,), 'target': (1,), 'fov_y_deg': 40}]
        states = {pose_key(frames[0]): {'person': {'raster_visible': True, 'bounds': (0, 0, 1, .9)}},
                  pose_key(frames[1]): {'person': {'raster_visible': True, 'bounds': (0, .94, 1, 1)}}}
        text = _raster_changes({'frames': frames}, states, {'person': 'Person'}, Decimal(24))
        self.assertIn('no exit is asserted', text[-1])

    def test_frame_transitions_need_actual_state(self):
        frames = [{'frame_index': 0, 'position': (0,), 'target': (1,), 'fov_y_deg': 40},
                  {'frame_index': 1, 'position': (1,), 'target': (1,), 'fov_y_deg': 40}]
        from spatial_director.spatial_facts import pose_key
        states = {pose_key(frames[0]): {'person': {'status': 'outside'}},
                  pose_key(frames[1]): {'person': {'status': 'visible', 'raster_visible': True}}}
        self.assertIn('visible', _raster_changes({'frames': frames}, states, {'person': 'Person'}, Decimal(24))[0])
        states[pose_key(frames[1])]['person'] = {'status': 'projected_but_unresolved_at_render_resolution'}
        self.assertEqual([], _raster_changes({'frames': frames}, states, {'person': 'Person'}, Decimal(24)))
        states[pose_key(frames[1])]['person'] = {'status': 'visible', 'camera_visible': True}
        self.assertIn('approximately visible', _raster_changes({'frames': frames}, states, {'person': 'Person'}, Decimal(24))[0])

    def test_missing_optional_data_is_not_fabricated(self):
        r = replace(self.registry, speech=(), author_text='')
        result = serialize(r)
        self.assertIn('Structured speech unavailable or incomplete: [SPEECH EVENTS] block is missing', result.text)
        self.assertNotIn('<Video 1>', result.text)
        self.assertTrue(result.diagnostics)
        bad = serialize(r, reference_metadata='{"video":{"number":-1}}')
        self.assertNotIn('<Video -1>', bad.text)

    def test_empty_scene_and_missing_frames(self):
        from spatial_director.semantic_v2.facts import FactRegistry, ShotRecord
        shot = ShotRecord('only', 0, Decimal(0), Decimal(1), 'metric', 'unknown',
                          None, None, None, None, None, None, None, ())
        result = serialize(FactRegistry((), (shot,), (), (), '', duration_s=Decimal(1)))
        self.assertIn('frames unavailable', result.text)
        self.assertIn('CAMERA: Not established.', result.text)
        self.assertIn('STRUCTURAL ANCHORS: Not established.', result.text)
        self.assertTrue(any('frame membership unavailable' in item for item in result.diagnostics))

    def test_moving_character_transition(self):
        from types import SimpleNamespace
        from spatial_director.spatial_facts import pose_key
        first = {'frame_index': 0, 'position': (0,), 'target': (1,), 'fov_y_deg': 40,
                 'scene_entities': [SimpleNamespace(key='actor', center=(0, 0, 0), forward=(0, 0, 1))]}
        second = {'frame_index': 1, 'position': (0,), 'target': (1,), 'fov_y_deg': 40,
                  'character_signature': 'moved',
                  'scene_entities': [SimpleNamespace(key='actor', center=(1, 0, 0), forward=(0, 0, 1))]}
        states = {pose_key(first): {'actor': {'status': 'outside'}},
                  pose_key(second): {'actor': {'raster_visible': True}}}
        text = _raster_changes({'frames': [first, second]}, states, {'actor': 'Dancer'}, Decimal(24))
        self.assertIn('Dancer: outside → visible', text[0])
        self.assertIn('entity motion', text[0])

    def test_storyboard_performance_uses_actual_cut_intervals(self):
        storyboard = ('[TAKE PROMPT]\n'
                      'Shot 1 | 00:01.500–00:02.500 | static | '
                      '<Picture 2> — Chara listens with a worried expression; '
                      'At 00:02.000 Chara smiles.\n'
                      'Shot 2 | 00:04.600–00:07.000 | static | '
                      "Chara's expression is thoughtful and uneasy.\n")
        result = serialize(self.registry, storyboard_text=storyboard)
        text = result.text
        first = text.split('SHOT 01', 1)[1].split('SHOT 02', 1)[0]
        second = text.split('SHOT 02', 1)[1].split('SHOT 03', 1)[0]
        third = text.split('SHOT 03', 1)[1].split('SHOT 04', 1)[0]
        self.assertIn('1.500–2.000 s; storyboard shot 1', first)
        self.assertIn('2.000–2.500 s; storyboard shot 1', second)
        self.assertNotIn('Chara smiles', first)
        self.assertIn('at 2.000 s; storyboard shot 1): At 00:02.000 Chara smiles', second)
        self.assertNotIn('storyboard shot 2', second)
        self.assertIn('4.625–7.000 s; storyboard shot 2', third)

    def test_storyboard_without_original_take_and_english_object_names(self):
        story = (ROOT / 'fixtures/adapted_storyboard.txt').read_text(encoding='utf-8')
        result = serialize(self.registry, storyboard_text=story)
        self.assertIn("Chara's expression is thoughtful and uneasy", result.text)
        self.assertIn('black armoured gloves folded', result.text)
        self.assertIn('Only Irma\'s lips move', result.text)
        self.assertIn('turning her head from the artefact', result.text)
        self.assertIn('2.000–4.625 s; storyboard shot 2', result.text)
        self.assertNotRegex(result.text, r'[\u0400-\u04ff]')
        self.assertIn('Wall display', result.text)
        self.assertIn('glass-fronted refrigerator', result.text.lower())
        self.assertIn('Addressee: Chara', result.text)
        self.assertIn('why are its systems compatible with human biology?', result.text)
        with_original = serialize(self.registry, original_take=self.original, storyboard_text=story).text
        shot4 = with_original.split('SHOT 04', 1)[1].split('[AUDIO]', 1)[0]
        self.assertIn('turning her head', shot4)
        self.assertIn('her eyes on the artefact', with_original.split('SHOT 03', 1)[1].split('SHOT 04', 1)[0])

    def test_authored_sentences_keep_subjects_and_context(self):
        characters = self.registry.characters()
        story = ('[TAKE PROMPT]\nShot 1 | 00:00.000–00:04.550 | static | '
                 'Chara turns her head toward Irma, her expression thoughtful and uneasy, her lips closed. '
                 'Chara looks at Irma. Irma turns away. '
                 'Chara watches Irma while Tair speaks. '
                 'Chara and Irma remain silent. Her hands tremble, her eyes widen.\n'
                 'Shot 2 | 00:04.550–00:07.000 | static | '
                 'Chara turns her head toward Irma, her lips closed.\n')
        directions, diagnostics = _storyboard_directions(story, [], characters)
        self.assertFalse(diagnostics)
        self.assertIn('Chara turns her head toward Irma, her expression thoughtful and uneasy, her lips closed', directions[0].text)
        self.assertEqual('chara', directions[0].actor_id)
        self.assertEqual('irma', directions[0].target_id)
        self.assertEqual('irma', directions[2].actor_id)
        self.assertIsNone(directions[3].actor_id)
        self.assertIsNone(directions[4].actor_id)
        self.assertIsNone(directions[5].actor_id)
        shots = list(self.registry.shots)
        shots[1] = replace(shots[1], frame_indices=tuple(range(48, 110)))
        shots[2] = replace(shots[2], frame_indices=tuple(range(110, 168)))
        result = serialize(replace(self.registry, shots=tuple(shots)), storyboard_text=story).text
        previous = result.split('SHOT 02', 1)[1].split('SHOT 03', 1)[0]
        following = result.split('SHOT 03', 1)[1].split('SHOT 04', 1)[0]
        self.assertNotIn('storyboard shot 2', previous)
        self.assertIn('storyboard shot 2', following)
        self.assertIn('Chara turns her head toward Irma, her lips closed', following)

    def test_authored_extraction_does_not_change_other_sections(self):
        from unittest.mock import patch
        story = ('[TAKE PROMPT]\nShot 1 | 00:00.000–00:02.000 | static | '
                 'Chara watches Irma, her lips closed.\n')
        actual = serialize(self.registry, storyboard_text=story).text
        with patch('spatial_director.resolved_cinematic_scene._storyboard_directions', return_value=([], [])):
            baseline = serialize(self.registry, storyboard_text=story).text
        without_performance = lambda text: [line for line in text.splitlines() if not line.startswith('PERFORMANCE:')]
        self.assertEqual(without_performance(actual), without_performance(baseline))

    def test_niza_authored_speech_contract_keeps_full_event(self):
        quote = ('It all started with the archaeological discoveries on Mars. '
                 'Some of the samples exhibited rather unusual physical properties.')
        payload = {'schema': 'spatialdirector.speech/1', 'events': [{
            'event_id': 'speech_01', 'actor_id': 'niza', 'picture': 1,
            'language': 'English', 'start_s': '1.500', 'end_s': '9.000', 'text': quote,
            'addressee': 'Chara'}]}
        story = ('[TAKE PROMPT]\nShot 1 | 00:00.000–00:10.000 | static | Niza speaks.\n'
                 '[SPEECH EVENTS]\n' + json.dumps(payload) + '\n[/SPEECH EVENTS]')
        text = serialize(self.registry, storyboard_text=story).text
        audio = text.split('[AUDIO]', 1)[1].split('[/AUDIO]', 1)[0]
        self.assertIn('Speaker: Niza', audio)
        self.assertIn('Addressee: Chara', audio)
        self.assertIn('Start: 1.500 s | End: 9.000 s | Language: English', audio)
        self.assertIn('Exact dialogue: ' + quote, audio)
        self.assertEqual(audio.count('Exact dialogue:'), 1)
        self.assertIn('cuts at 2.000', audio)

    def test_precision_and_speech_remain_continuous(self):
        speech = replace(self.registry.speech[0], start_s=Decimal('1.23456'), end_s=Decimal('2.34567'))
        payload = {'schema': 'spatialdirector.speech/1', 'events': [{'event_id': speech.event_id,
                   'actor_id': speech.actor_id, 'picture': speech.picture, 'language': speech.language,
                   'text': speech.text, 'start_s': str(speech.start_s), 'end_s': str(speech.end_s)}]}
        story = '[SPEECH EVENTS]\n' + json.dumps(payload) + '\n[/SPEECH EVENTS]\n'
        result = serialize(replace(self.registry, speech=(speech,)), storyboard_text=story).text
        self.assertIn('Start: 1.23456 s | End: 2.34567 s', result)
        self.assertEqual(1, result.count('A1 | Speaker:'))
        self.assertIn('crosses only the cut at 2.000 s', result)

    def test_unknown_non_english_names_remain_distinct_without_guessing(self):
        from spatial_director.resolved_cinematic_scene import _english_entities
        first, second = [e for e in self.registry.entities if e.kind == 'object'][:2]
        registry = replace(self.registry, entities=(replace(first, label='Неизвестный предмет'),
                                                    replace(second, label='Другой предмет')))
        converted, diagnostics = _english_entities(registry)
        self.assertEqual([e.label for e in converted.entities], ['Object 1', 'Object 2'])
        self.assertEqual([e.source_id for e in converted.entities], [first.source_id, second.source_id])
        self.assertEqual(len(diagnostics), 2)


if __name__ == '__main__':
    unittest.main()
