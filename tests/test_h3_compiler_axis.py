from decimal import Decimal
from pathlib import Path
import unittest

from spatial_director.h3_compiler.candidate import candidate
from spatial_director.h3_compiler.ir import Entity, ShotFacts
from spatial_director.h3_compiler.plan import _parse_axis
from spatial_director.h3_compiler.realize import _axis_phrase

ROOT = Path(__file__).parent / 'fixtures' / 'h3'
TABLE = Entity('obj_table', 'Central research workstation', 'object', None, None, 1)


def read(name):
    return (ROOT / name).read_text(encoding='utf-8-sig')


def axis_for(line):
    shot = ShotFacts('s', Decimal('0'), Decimal('10'), 1, ((1, line),))
    return _parse_axis(shot, (TABLE,))


def inside(x0, y0, x1, y1, direction):
    return (f'The Central research workstation top-surface axis lies within the real frame from '
            f'X {x0}%, Y {y0}% (nearer) to X {x1}%, Y {y1}% (farther), running {direction}; '
            f'this is a sampled projected axis, not a confirmed visible edge.')


def enters(x0, y0, x1, y1, direction):
    return (f'The Central research workstation top-surface axis enters the real frame at '
            f'X {x0}%, Y {y0}% and runs {direction} to X {x1}%, Y {y1}% (farther end); '
            f'this is a sampled projected axis, not a confirmed visible edge. '
            f'Its nearer end lies outside the frame.')


def crosses(x0, y0, x1, y1, direction):
    return (f'The Central research workstation top-surface axis crosses the real frame from '
            f'X {x0}%, Y {y0}% to X {x1}%, Y {y1}%, running {direction}; '
            f'this is a sampled projected axis, not a confirmed visible edge.')


def leaves(x0, y0, x1, y1, direction):
    return (f'The Central research workstation top-surface axis starts at '
            f'X {x0}%, Y {y0}% (nearer end) and leaves the real frame at X {x1}%, Y {y1}%, '
            f'running {direction}; this is a sampled projected axis, not a confirmed visible edge.')


class AxisParsingTests(unittest.TestCase):
    def test_horizontal_axis_keeps_its_screen_span_and_height(self):
        axis = axis_for(inside(20, 49, 80, 49, 'roughly horizontal toward screen-right'))
        self.assertEqual(axis.orientation, 'horizontal')
        self.assertEqual(axis.kind, 'inside')
        self.assertEqual(_axis_phrase(axis),
                         'runs horizontally across the image, from X 20% to X 80%, at Y 49%')

    def test_horizontal_axis_is_not_reversed_by_near_and_far(self):
        axis = axis_for(inside(80, 49, 20, 49, 'roughly horizontal toward screen-left'))
        self.assertEqual(axis.orientation, 'horizontal')
        phrase = _axis_phrase(axis)
        self.assertIn('from X 20% to X 80%', phrase)
        self.assertNotIn('receding', phrase)
        self.assertNotIn('diagonal', phrase)

    def test_vertical_axis_with_slight_drift_stays_vertical(self):
        axis = axis_for(inside(96, 100, 93, 67, 'roughly vertical upward'))
        self.assertEqual(axis.orientation, 'vertical')
        self.assertEqual(axis.vertical_direction, 'upward')
        self.assertEqual(_axis_phrase(axis),
                         'runs nearly vertically upward, from X 96%, Y 100% to X 93%, Y 67%')

    def test_vertical_enters_keeps_the_clipped_near_end(self):
        axis = axis_for(enters(96, 100, 93, 67, 'roughly vertical upward'))
        self.assertEqual((axis.kind, axis.orientation), ('enters', 'vertical'))
        self.assertEqual(_axis_phrase(axis),
                         'enters the frame at X 96%, Y 100% and runs nearly vertically upward '
                         'to X 93%, Y 67%; the nearer end lies outside the frame')

    def test_diagonal_enters_keeps_both_screen_components(self):
        axis = axis_for(enters(100, 91, 60, 75, 'diagonally upward screen-left'))
        self.assertEqual((axis.orientation, axis.vertical_direction, axis.direction),
                         ('diagonal', 'upward', 'left'))
        self.assertEqual(_axis_phrase(axis),
                         'enters the frame at X 100%, Y 91% and runs diagonally upward toward '
                         'screen-left to X 60%, Y 75%; the nearer end lies outside the frame')

    def test_crosses_and_leaves_are_not_reduced_to_depth(self):
        crossed = axis_for(crosses(10, 20, 90, 80, 'diagonally downward screen-right'))
        self.assertEqual((crossed.kind, crossed.orientation), ('crosses', 'diagonal'))
        self.assertEqual(_axis_phrase(crossed),
                         'crosses the frame from X 10%, Y 20% to X 90%, Y 80%, running '
                         'diagonally downward toward screen-right')

        left = axis_for(leaves(20, 30, 90, 70, 'diagonally downward screen-right'))
        self.assertEqual((left.kind, left.orientation), ('leaves', 'diagonal'))
        self.assertEqual(_axis_phrase(left),
                         'starts at X 20%, Y 30% and leaves the frame at X 90%, Y 70%, '
                         'running diagonally downward toward screen-right')

    def test_fully_outside_axis_has_no_fake_screen_direction(self):
        axis = axis_for('The Central research workstation projected top-surface axis lies '
                        'entirely outside the real frame; it is off-frame geometry, not a '
                        'visible screen edge.')
        self.assertEqual(axis.kind, 'outside')
        self.assertEqual(_axis_phrase(axis),
                         'lies entirely outside this frame; it is off-frame geometry, '
                         'not a visible screen edge')

    def test_orientation_falls_back_to_projected_points(self):
        axis = axis_for(inside(10, 10, 90, 80, 'running toward the right edge'))
        self.assertEqual(axis.orientation, 'diagonal')
        self.assertEqual(axis.vertical_direction, 'downward')
        self.assertEqual(axis.direction, 'right')


class AxisInPromptTests(unittest.TestCase):
    def prompt_for(self, old, new):
        source = read('D04_semantic_input.txt')
        self.assertIn(old, source)
        prompt, _ = candidate(source.replace(old, new), read('D04_performance.json'))
        return prompt

    def test_horizontal_shot_4_sentence(self):
        old = ('The Central research workstation top-surface axis lies within the real frame from '
               'X 73%, Y 61% (nearer) to X 36%, Y 53% (farther), running roughly horizontal toward '
               'screen-left; this is a sampled projected axis, not a confirmed visible edge; its '
               'deviation bound applies to the sampled points.')
        prompt = self.prompt_for(
            old, inside(20, 49, 80, 49, 'roughly horizontal toward screen-right'))
        line = next(line for line in prompt.splitlines()
                    if 'projected longitudinal axis' in line)
        self.assertIn("The workstation's projected longitudinal axis runs horizontally across "
                      'the image, from X 20% to X 80%, at Y 49%', line)
        self.assertNotIn('receding', line)
        self.assertNotIn('top-surface axis', line)

    def test_vertical_shot_3_sentence(self):
        old = ('The Central research workstation top-surface axis enters the real frame at '
               'X 0%, Y 72% and runs roughly horizontal toward screen-right to X 50%, Y 60% '
               '(farther end); this is a sampled projected axis, not a confirmed visible edge; '
               'its deviation bound applies to the sampled points.')
        prompt = self.prompt_for(
            old, enters(96, 100, 93, 67, 'roughly vertical upward'))
        line = next(line for line in prompt.splitlines()
                    if 'enters the frame at X 96%' in line)
        self.assertIn("The workstation's projected longitudinal axis enters the frame at "
                      'X 96%, Y 100% and runs nearly vertically upward to X 93%, Y 67%; '
                      'the nearer end lies outside the frame', line)
        self.assertNotIn('receding', line)

    def test_physical_orientation_is_not_substituted_for_screen_orientation(self):
        old = ('The Central research workstation top-surface axis lies within the real frame from '
               'X 73%, Y 61% (nearer) to X 36%, Y 53% (farther), running roughly horizontal toward '
               'screen-left; this is a sampled projected axis, not a confirmed visible edge; its '
               'deviation bound applies to the sampled points.')
        prompt = self.prompt_for(
            old, inside(20, 49, 80, 49, 'roughly horizontal toward screen-right'))
        line = next(line for line in prompt.splitlines()
                    if 'projected longitudinal axis' in line)
        self.assertNotIn('east–west', line)
        self.assertNotIn('north–south', line)
        self.assertNotIn('receding', line)


if __name__ == '__main__':
    unittest.main()
