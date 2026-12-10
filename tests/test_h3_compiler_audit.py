import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import unittest

from spatial_director.h3_compiler import parse_v4
from spatial_director.h3_compiler.candidate import candidate, _articulation
from spatial_director.h3_compiler.dialogue import extract_authored_speech
from spatial_director.h3_compiler.plan import plan_composition
from spatial_director.h3_compiler.realize import Context, _opening_v2, _wall_name, _wall_sides

ROOT = Path(__file__).parent / 'fixtures' / 'h3'


def read(name):
    return (ROOT / name).read_text(encoding='utf-8-sig')


def replace_line(text, prefix, replacement):
    lines = text.split('\n')
    for index, line in enumerate(lines):
        if line.strip().startswith(prefix):
            lines[index] = replacement
            return '\n'.join(lines)
    raise AssertionError('line not found: ' + prefix)


def real_take():
    """D04 with the real failed-take data for the frontal speaker and the opening.

    The projection spans and the three objects behind the opening are taken
    from the reported take.  D04 supplies the rest of a valid V4 package.
    """
    source = read('D04_semantic_input.txt')
    source = source.replace(
        'Views Irma from their anatomical right side, front three-quarter '
        '(45° from their facing); camera 1.25 m from their eye, 0.04 m above eye level; '
        'camera height 1.64 m above the floor.',
        'Views Irma from their front side, frontal (<1° from their facing); '
        'camera 1.6 m from their eye, 0.06 m above eye level; '
        'camera height 1.64 m above the floor.')
    source = source.replace(
        "Camera sees the character's anatomical right side, front three-quarter, "
        "45° from their facing; body screen direction: toward screen-right.",
        "Camera sees the character's front side, frontal, <1° from their facing; "
        "body screen direction: toward the camera.")
    i = source.index('SHOT shot_02')
    j = source.index('SHOT shot_03')
    segment = source[i:j]
    segment = replace_line(
        segment, '- South open passage to technical room:',
        '- South open passage to technical room: approximate projected plane occupying '
        'across most of the frame width (horizontal 21%–100% of frame width; '
        'vertical 0%–100% of frame height).')
    segment = replace_line(
        segment, 'Surfaces observed beyond the plane through this opening:',
        '  Surfaces observed beyond the plane through this opening: wall surface '
        'Стена (9) (5.89–5.98 m deeper than the opening plane in camera-space Z); '
        'objects laboratory door (5.90–6.10 m deeper than the opening plane in '
        'camera-space Z), Вмонтированные компьютерные консоли панели на стене. (1) '
        '(5.91–6.11 m deeper than the opening plane in camera-space Z), '
        'Вмонтированные компьютерные консоли панели на стене. (2) '
        '(5.92–6.12 m deeper than the opening plane in camera-space Z).')
    objects = (
        '- laboratory door: horizontal 53%–70% of frame width; vertical 55%–73% of frame '
        'height; visible surface camera-space depth 9.71–9.84 m; visible area 2.1% of frame; '
        'partly hidden by Irma; 91% of projected area visible.\n'
        '- Вмонтированные компьютерные консоли панели на стене. (1): horizontal 78%–96% of '
        'frame width; vertical 31%–45% of frame height; visible surface camera-space depth '
        '9.72–9.85 m; visible area 2.4% of frame.\n'
        '- Вмонтированные компьютерные консоли панели на стене. (2): horizontal 29%–46% of '
        'frame width; vertical 33%–47% of frame height; visible surface camera-space depth '
        '9.73–9.86 m; visible area 2.2% of frame.\n')
    assert 'BACKGROUND:\n' in segment
    segment = segment.replace('BACKGROUND:\n', 'BACKGROUND:\n' + objects, 1)
    source = source[:i] + segment + source[j:]
    registry = (
        'OQ | obj_audit_lab_door | laboratory door | object | 0.06,0.5,8.99 | 0.06,0,8.99 | '
        '1.72,1,0.47 | 0 | -\n'
        'OP | obj_audit_console_2 | Вмонтированные компьютерные консоли панели на стене. (2) | '
        'object | 2.49,0.5,8.99 | 2.49,0,8.99 | 1.72,1,0.47 | 0 | -\n'
        'OR | obj_audit_console_1 | Вмонтированные компьютерные консоли панели на стене. (1) | '
        'object | -2.6,0.5,8.98 | -2.6,0,8.98 | 1.72,1,0.47 | 0 | -\n')
    marker = 'CAMERAS ('
    assert marker in source
    source = source.replace(marker, registry + marker, 1)
    relations = ('NEAR_WALL(OQ,W9,0)\nNEAR_WALL(OP,W9,0)\n'
                 'NEAR_WALL(OR,W9,0)\n')
    marker = '[/RELATION GRAPH]'
    assert marker in source
    source = source.replace(marker, relations + marker, 1)
    return source


def shot_paragraph(prompt, shot_number):
    detail = prompt.split('detailed_description:', 1)[1].split('overall_soundscape:', 1)[0]
    start = detail.index(f'[Shot {shot_number}]')
    end = detail.index(f'\n[Shot {shot_number + 1}]', start) if f'\n[Shot {shot_number + 1}]' in detail[start:] else len(detail)
    return detail[start:end]


def with_raw_labels(facts, performance):
    raw = json.loads(performance)
    raw['labels'] = [{'entity_id': entity.source_id, 'english_name': entity.name}
                     for entity in facts.entities]
    return json.dumps(raw, ensure_ascii=False)


class VisibleSideAndSpeechTests(unittest.TestCase):
    def test_frontal_speaker_keeps_face_and_lip_sync(self):
        source = real_take()
        facts = parse_v4(source)
        shot = plan_composition(facts).shots[1]
        self.assertEqual(shot.camera.subject_id, 'irma')
        self.assertEqual(shot.camera.subject_side, 'front')
        self.assertEqual(shot.camera.subject_angle, 'frontal')
        self.assertEqual(shot.camera.eye_distance, Decimal('1.6'))
        self.assertEqual(shot.camera.height_m, Decimal('1.64'))
        view = shot.characters[0]
        self.assertEqual(view.side, 'front')
        self.assertEqual(view.angle, 'frontal')
        self.assertEqual(view.screen_direction, 'toward the camera')
        self.assertIn('Head', view.visible_parts)
        self.assertIn('neck and shoulders, chest', view.boundary_parts)

        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        self.assertIn('a medium close view of Irma from the front, frontally', paragraph)
        self.assertIn('about 1.6 m from her eye', paragraph)
        self.assertIn('body angled toward the camera', paragraph)
        self.assertIn('Her face and lips are visible, articulating the words', paragraph)
        self.assertNotIn('face is turned from the camera', paragraph)
        self.assertNotIn('group view', paragraph)

    def test_character_side_variant_of_the_camera_line_is_parsed(self):
        source = real_take().replace(
            'Views Irma from their front side', "Views Irma from the character's front side")
        shot = plan_composition(parse_v4(source)).shots[1]
        self.assertEqual(shot.camera.subject_id, 'irma')
        self.assertEqual(shot.camera.subject_side, 'front')
        self.assertEqual(shot.camera.eye_distance, Decimal('1.6'))

    def test_unknown_head_orientation_is_not_replaced_by_body_direction(self):
        source = real_take()
        shot = plan_composition(parse_v4(source)).shots[1]
        view = shot.characters[0]
        unknown = SimpleNamespace(characters=(replace(view, side=None, angle=None),))
        text = _articulation(unknown, 'irma', {'irma': 'she'})
        self.assertIn('does not resolve the face or lip movement', text)
        self.assertNotIn('face is turned', text)

        rear = SimpleNamespace(characters=(replace(view, side='rear', angle='rear'),))
        self.assertIn('face is turned from the camera',
                      _articulation(rear, 'irma', {'irma': 'she'}))

    def test_offscreen_speech_is_not_renamed_voiceover(self):
        source = real_take()
        shot = plan_composition(parse_v4(source)).shots[1]
        missing = SimpleNamespace(characters=())
        text = _articulation(missing, 'irma', {'irma': 'she'})
        self.assertIn('off-screen', text)
        self.assertNotIn('voiceover', text)

    def test_speech_prefix_from_the_real_take_keeps_its_timing(self):
        source = real_take().replace(
            '00:01.500–00:08.600: <Picture 3> (Irma) says in English:',
            'Speech 00:01.250–00:03.300:\n<Picture 3> (Irma) says in English:')
        speech = extract_authored_speech(parse_v4(source))
        self.assertEqual(len(speech), 1)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.250'), Decimal('3.300')))


class WallBindingTests(unittest.TestCase):
    def test_wall_side_uses_long_axis_and_position_not_normal(self):
        facts = parse_v4(read('D04_semantic_input.txt'))
        scene = plan_composition(facts).scene
        by_name = {entity.name: entity.source_id for entity in facts.entities}
        sides = _wall_sides(scene)
        self.assertEqual(sides[by_name['Стена (1)']], 'north')
        self.assertEqual(sides[by_name['Стена (2)']], 'east')
        self.assertEqual(sides[by_name['Стена (3)']], 'west')
        self.assertEqual(sides[by_name['Стена (9)']], 'south')

    def test_derived_labels_state_world_side_and_keep_picture(self):
        source = read('D04_semantic_input.txt')
        facts = parse_v4(source)
        performance = with_raw_labels(facts, read('D04_performance.json'))
        prompt, _ = candidate(source, performance)
        self.assertIn('eastern wall (Стена (2)) from <Picture 9>', prompt)
        self.assertIn('western wall (Стена (3)) from <Picture 8>', prompt)
        self.assertIn('northern wall from <Picture 7>', prompt)
        self.assertGreaterEqual(prompt.count('eastern wall (Стена (2)) from <Picture 9>'), 2)
        self.assertGreaterEqual(prompt.count('western wall (Стена (3)) from <Picture 8>'), 2)
        pictures = {entity.source_id: entity.picture for entity in facts.entities}
        by_name = {entity.name: entity.source_id for entity in facts.entities}
        self.assertEqual(pictures[by_name['Стена (1)']], 7)
        self.assertEqual(pictures[by_name['Стена (2)']], 9)
        self.assertEqual(pictures[by_name['Стена (3)']], 8)

    def test_curated_wall_names_are_preserved(self):
        prompt, _ = candidate(read('D04_semantic_input.txt'), read('D04_performance.json'))
        self.assertIn('north wall from <Picture 7>', prompt)
        self.assertIn('east wall from <Picture 9>', prompt)
        self.assertIn('west wall from <Picture 8>', prompt)

    def test_wall_identity_is_kept_when_more_than_one_wall_shares_a_side(self):
        facts = parse_v4(read('D04_semantic_input.txt'))
        scene = plan_composition(facts).scene
        context = Context({entity.source_id: entity.name for entity in facts.entities},
                          {entity.source_id: entity.picture for entity in facts.entities}, {}, {}, {})
        sides = _wall_sides(scene)
        by_name = {entity.name: entity.source_id for entity in facts.entities}
        self.assertIn('Стена (2)', _wall_name(scene, context, by_name['Стена (2)'], sides))
        self.assertEqual(_wall_name(scene, context, by_name['Стена (1)'], sides),
                         'northern wall')


class OpeningObjectTests(unittest.TestCase):
    def test_all_significant_objects_beyond_the_opening_are_preserved(self):
        source = real_take()
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        opening = paragraph.split('Behind Irma,', 1)[1]
        self.assertIn('far south wall of the technical room lies 5.89–5.98 m beyond', opening)
        self.assertIn('. (1) at 78%–96% of frame width', opening)
        self.assertIn('. (2) at 29%–46% of frame width', opening)
        self.assertIn('laboratory door at 53%–70% of frame width', opening)
        self.assertIn('between 55% and 73% of frame height', opening)
        self.assertIn('partly hidden by Irma, 91% visible', opening)
        self.assertEqual(opening.count('laboratory door'), 1)

    def test_overlapping_spans_are_not_given_a_false_left_right_order(self):
        source = real_take().replace(
            'horizontal 53%–70% of frame width', 'horizontal 53%–85% of frame width')
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        self.assertIn('overlap on screen; no left-to-right order is asserted', paragraph)

    def test_opening_objects_are_not_repeated_as_backdrop_children(self):
        source = real_take()
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        opening = paragraph.split('Behind Irma,', 1)[1]
        self.assertEqual(opening.count('laboratory door'), 1)

    def test_direct_opening_plan_keeps_order_and_occlusion(self):
        facts = parse_v4(real_take())
        composition = plan_composition(facts)
        shot = composition.shots[1]
        labels = {entity.source_id: entity.name for entity in facts.entities}
        pictures = {entity.source_id: entity.picture for entity in facts.entities
                    if entity.picture is not None}
        context = Context(labels, pictures, {}, {}, {})
        text = ' '.join(clause.text for clause in
                        _opening_v2(shot, composition.scene, context))
        self.assertIn('(2) at 29%–46%', text)
        self.assertIn('laboratory door at 53%–70%', text)
        self.assertIn('(1) at 78%–96%', text)

    def test_visible_child_of_the_far_wall_survives_a_missing_beyond_entry(self):
        source = real_take().replace(
            'laboratory door (5.90–6.10 m deeper than the opening plane in camera-space Z), ', '')
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        self.assertIn('laboratory door at 53%–70% of frame width', paragraph)


class StationTests(unittest.TestCase):
    def test_each_character_keeps_the_physical_station_in_the_shot(self):
        prompt, _ = candidate(read('D04_semantic_input.txt'), read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 1)
        self.assertIn("Tair (<Subject 4>, <Picture 4>, pink mannequin) stands at the "
                      "western end of the worktop's northern side", paragraph)
        self.assertIn("Chara (<Subject 2>, <Picture 2>, blue mannequin) stands at the "
                      "eastern end of the worktop's northern side", paragraph)
        self.assertIn("Niza (<Subject 1>, <Picture 1>, green mannequin) stands at the "
                      "western end of the worktop's southern side", paragraph)
        self.assertNotIn("stands left of centre", paragraph)
        self.assertNotIn("stands on the right", paragraph)
        self.assertNotIn("stands in the centre", paragraph)


class UpstreamConflictTests(unittest.TestCase):
    def test_author_text_does_not_replace_the_resolved_shot_cast(self):
        source = read('D04_semantic_input.txt').replace(
            'Shot 2 | 00:00.500–00:04.550',
            'Shot 2 | 00:00.500–00:04.550 | Niza steps into the frame beside Irma')
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 2)
        self.assertIn('Exactly one person is visible', paragraph)
        cast = paragraph.split('A sliver of', 1)[0]
        self.assertIn('Irma', cast)
        self.assertNotIn('Niza', cast)

    def test_sync_warning_does_not_rewrite_the_resolved_cast(self):
        source = read('D04_semantic_input.txt')
        prompt, _ = candidate(source, read('D04_performance.json'))
        paragraph = shot_paragraph(prompt, 3)
        self.assertIn('Exactly three people are visible', paragraph)
        cast = paragraph.split('The central research workstation fills', 1)[0]
        for name in ('Niza', 'Chara', 'Irma'):
            self.assertIn(name, cast)
        self.assertNotIn('Tair (<Subject', cast)


class CompositionFunctionsTests(unittest.TestCase):
    """The nine functions from SELF-SKILL v2.0, section 5."""

    @classmethod
    def setUpClass(cls):
        cls.prompt, _ = candidate(read('D04_semantic_input.txt'),
                                  read('D04_performance.json'))

    def test_1_reference_segment(self):
        for number, time in ((1, '00:00.000'), (2, '00:00.500'), (3, '00:09.250')):
            self.assertIn(f'[Shot {number}]', self.prompt)
            if number > 1:
                self.assertIn(f'At {time}, the camera cuts to', self.prompt)

    def test_2_subject_binding(self):
        self.assertIn('<Subject 1>', self.prompt)
        self.assertIn('<Picture 1>', self.prompt)
        self.assertIn('orange mannequin', self.prompt)
        self.assertIn('Exactly four people are visible', self.prompt)

    def test_3_camera_anchor(self):
        self.assertIn('The camera is 1.55 m above the floor', self.prompt)
        self.assertIn('looking north-west', self.prompt)
        self.assertIn('vertical field of view is 52°', self.prompt)
        self.assertIn('tracks left', self.prompt)

    def test_4_visible_body(self):
        self.assertIn('seen from behind in a rear three-quarter view', self.prompt)
        self.assertIn('body angled toward screen-right', self.prompt)
        self.assertIn('head, shoulders and chest are in frame', self.prompt)

    def test_5_physical_anchor(self):
        self.assertIn("at the eastern end of the worktop's southern side", self.prompt)
        self.assertIn("at the western end of the worktop's northern side", self.prompt)

    def test_6_screen_composition(self):
        self.assertIn('51%–61% of frame width', self.prompt)
        self.assertIn('reading 64% of frame height', self.prompt)
        self.assertIn('much smaller than', self.prompt)

    def test_7_occlusion_and_depth(self):
        self.assertIn('partly behind Irma', self.prompt)
        self.assertIn('beyond the opening plane', self.prompt)
        self.assertIn('about 52% of his figure is exposed', self.prompt)

    def test_8_background_asymmetry_and_continuity(self):
        self.assertIn('The north wall from <Picture 7> closes the right side of the background',
                      self.prompt)
        self.assertIn('The west wall from <Picture 8> runs along the left edge of the background',
                      self.prompt)

    def test_9_performance(self):
        self.assertIn('folds her black-gloved hands', self.prompt)
        self.assertIn('<d>[English]', self.prompt)
        self.assertIn('(S1)', self.prompt)
        self.assertIn('Her face and lips are visible', self.prompt)


if __name__ == '__main__':
    unittest.main()
