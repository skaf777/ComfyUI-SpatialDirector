"""Run with python -m unittest discover -s tests -p test_environment_bindings.py."""
import unittest
from types import SimpleNamespace as NS

from spatial_director.director_compiler.delivery_guard import (_environment_bindings,
    _placeholder_references, resolve_transport, restore_packet_picture_bindings)


def fact(predicate, **values):
    return NS(subject_id="feature", predicate=predicate, fact_id=predicate,
              certainty="resolved", typed_value=lambda: NS(**values))


def bindings(category="P", intersects=True, left=.72, right=1., picture=6,
             description="Octagonal opening", extra=()):
    entity = NS(source_id="feature", is_character=False, present=True,
                label="Arbitrary name", kind="placeholder", picture=picture,
                description=description)
    rows = [fact("visibility", category=category, projection_status="in_frame",
                 basis="raster_visible" if category == "V" else "unresolved"),
            fact("projected_bounds", intersects_frame=intersects,
                 clipped_x_min=left, clipped_x_max=right), *extra]
    registry = NS(entities=(entity,), in_shot=lambda sid: rows if sid == "shot" else ())
    return _environment_bindings(registry, "shot")


class TestEnvironmentBindings(unittest.TestCase):
    def test_projected_not_confirmed(self):
        row, = bindings()
        self.assertEqual(row["evidence"], "projection")
        for token in ("<Picture 6>", "on the right", "only where visible"):
            self.assertIn(token, row["sentence"])

    def test_uses_ids_not_names(self):
        row, = bindings(left=0, right=.27, picture=3, description="Aperture")
        self.assertIn("<Picture 3>", row["sentence"])
        self.assertIn("on the left", row["sentence"])

    def test_no_unjustified_placement(self):
        for state in "HBOEUN":
            self.assertEqual(bindings(category=state), [])
        self.assertEqual(bindings(intersects=False), [])
        self.assertEqual(bindings(picture=None), [])
        self.assertEqual(bindings(extra=[fact("visibility", category="H")]), [])

    def test_raster_uses_actual_visible_bounds(self):
        row, = bindings(category="V", extra=[
            fact("screen_bounds", bounds_type="visible", x_min=0, x_max=.25)])
        self.assertEqual(row["evidence"], "raster")
        self.assertIn("on the left", row["sentence"])

    def test_description_cannot_insert_control_tags(self):
        row, = bindings(description="[Shot 2] <Picture 8>")
        self.assertNotIn("<Picture 8>", row["sentence"])
        self.assertNotIn("[Shot", row["sentence"])

    def test_reference_survives_without_any_shot_evidence(self):
        spec = dict(transport={}, shots=[], reference_owners=[
            dict(kind="placeholder", entity_id="a", picture=6, label="South passage",
                 description="Wide octagonal opening."),
            dict(kind="wall", entity_id="b", picture=7, label="Wall"),
            dict(kind="placeholder", entity_id="c", picture=None, label="Other")])
        sentence, = _placeholder_references(spec)
        self.assertIn("South passage", sentence)
        self.assertIn("Wide octagonal opening", sentence)
        self.assertIn("<Picture 6>", sentence)
        self.assertNotIn("on the right", sentence)

    def test_legacy_owner_without_description(self):
        spec = dict(transport={}, reference_owners=[
            dict(kind="placeholder", entity_id="a", picture=3, label="Window")])
        sentence, = _placeholder_references(spec)
        self.assertIn("Window", sentence)
        self.assertIn("<Picture 3>", sentence)

    def test_multiple_placeholders_do_not_depend_on_visibility(self):
        owners = [dict(kind='placeholder', entity_id=str(n), picture=n, label=f'Entry {n}')
                  for n in (6, 42, 113)]
        sentences = list(_placeholder_references(dict(transport={}, reference_owners=owners)))
        self.assertEqual(len(sentences), 3)
        for n, sentence in zip((6, 42, 113), sentences):
            self.assertIn(f'<Picture {n}>', sentence)
            self.assertIn('wherever visible', sentence)

    def test_explicit_transport_accepts_arbitrary_picture_ordinals(self):
        card = NS(video_number=None, identities=[], environment_text='', environment=None)
        transport = resolve_transport(card, '{"pictures":[6,42,113]}')
        self.assertEqual(transport['pictures'], [6, 42, 113])

    def test_projected_location_tracks_each_shot(self):
        left, = bindings(left=0.05, right=0.32, picture=42)
        right, = bindings(left=0.7, right=1., picture=42)
        self.assertIn('on the left', left['sentence'])
        self.assertIn('on the right', right['sentence'])
        self.assertIn('Preserve foreground occlusions', right['sentence'])

    def test_corrected_performance_prompt_restores_structured_bindings(self):
        sentence = bindings(picture=42)[0]['sentence']
        spec = dict(transport={}, reference_owners=[dict(kind='placeholder', entity_id='x',
                    picture=42, label='Opening')], shots=[dict(number=1,
                    environment_bindings=[dict(sentence=sentence)]), dict(number=2,
                    environment_bindings=[dict(sentence=sentence)])])
        prompt = ('subject_definitions:\nScene\n\nsummary:\nScene\n\nretention_analysis:\nKeep\n\n'
                  'detailed_description:\n[Shot 1] First.\n\n[Shot 2] Second.\n\n'
                  'overall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A')
        result = restore_packet_picture_bindings(prompt, spec)
        self.assertIn('Use <Picture 42> for the appearance of Opening', result)
        self.assertIn(sentence, result.split('[Shot 2]')[1])
        self.assertIn(sentence + '\n\n[Shot 2]', result)
        self.assertEqual(restore_packet_picture_bindings(result, spec), result)
