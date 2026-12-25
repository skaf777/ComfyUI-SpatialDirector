"""Regression: environment Picture references must survive the existing pipeline."""
import json
from dataclasses import replace
import unittest
from director_fixtures import base_spec, build_take, contract_text
from spatial_director.director_compiler import build_semantic_packet, final_validation as fv
from spatial_director.director_compiler.contracts import DirectorError
from spatial_director.semantic_v2.prompt_contract import dump_semantic_packet, load_semantic_packet
from test_h3_delivery_integration import PROMPT, TRANSPORT


class PictureTransportRegression(unittest.TestCase):
    def build(self, pictures=(3,), declared=(1, 2, 3), *, explicit=True):
        registry, rcs = build_take(base_spec(include_video_line=False, video_number=None,
                                             environment_pictures=pictures))
        transport = json.dumps({'previs': 1, 'pictures': list(declared), 'audio': []})
        packet, request = build_semantic_packet(rcs, contract_text(registry),
                                                reference_transport=transport if explicit else None)
        packet, _ = load_semantic_packet(dump_semantic_packet(packet))
        return packet

    def test_identity_only_environment_picture_survives(self):
        p = self.build()
        req = next(o.requirement for o in p.obligations if o.category == 'REFERENCE_BINDING'
                   and o.requirement.startswith('Environment: '))
        self.assertIn('<Picture 3>', req)
        ctx = fv.context_from_contract(p)
        self.assertEqual(ctx.environment_pictures, (3,))
        self.assertEqual(ctx.pictures, (1, 2, 3))
        self.assertFalse(fv.finalize_h3_prompt(PROMPT, p)[1].has_critical)

    def test_multiple_environment_pictures_including_last_after_and(self):
        p = self.build((3, 4, 5), (1, 2, 3, 4, 5))
        ctx = fv.context_from_contract(p)
        self.assertEqual(ctx.environment_pictures, (3, 4, 5))
        self.assertEqual(ctx.pictures, (1, 2, 3, 4, 5))
        prompt = PROMPT.replace('from <Picture 3>.', 'from <Picture 3>, <Picture 4> and <Picture 5>.')
        self.assertFalse(fv.finalize_h3_prompt(prompt, p)[1].has_critical)

    def test_picture_ordinals_above_nine_reach_final_context(self):
        p = self.build((42,), (1, 2, 42))
        ctx = fv.context_from_contract(p)
        self.assertIn(42, ctx.pictures)
        self.assertIn(42, ctx.environment_pictures)

    def test_legacy_parser_also_preserves_all_environment_references(self):
        p = self.build((3, 4, 5), explicit=False)
        ctx = fv.context_from_contract(p)
        self.assertEqual(ctx.environment_pictures, (3, 4, 5))
        self.assertEqual(ctx.pictures, (1, 2, 3, 4, 5))

    def test_transport_missing_required_picture_is_rejected_at_source(self):
        with self.assertRaisesRegex(DirectorError, 'PICTURE_TRANSPORT_CONFLICT'):
            self.build(declared=(1, 2))

    def test_extra_declared_picture_is_not_mistaken_for_environment_owner(self):
        p = self.build(declared=(1, 2, 3, 4))
        ctx = fv.context_from_contract(p)
        self.assertEqual(ctx.pictures, (1, 2, 3, 4))
        self.assertEqual(ctx.environment_pictures, (3,))

    def test_unassigned_picture_still_rejected(self):
        p = self.build()
        with self.assertRaisesRegex(fv.FinalPromptError, 'REFERENCE_(UNKNOWN|UNDECLARED)_PICTURE'):
            fv.finalize_h3_prompt(PROMPT.replace('<Picture 3>', '<Picture 4>'), p)

    def test_inconsistent_transport_in_loaded_context_is_not_silently_accepted(self):
        p = self.build()
        data = json.loads(p.delivery_spec_json)
        data['transport']['pictures'] = [1, 2]
        # Direct context test, intentionally bypassing packet-integrity loader.
        malformed = replace(p, delivery_spec_json=json.dumps(data))
        with self.assertRaisesRegex(fv.FinalPromptError, 'PICTURE_TRANSPORT_CONFLICT'):
            fv.context_from_contract(malformed)


if __name__ == '__main__':
    unittest.main()
