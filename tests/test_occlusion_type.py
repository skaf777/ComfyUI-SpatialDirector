"""Acceptance tests for OCCLUSION TYPE: SOLID, OPEN and CUSTOM occlusion geometry.

Every consumer of the occlusion geometry must agree: the previs mesh, the visibility
rays behind the spatial report, the ID buffer and the sampled body coverage all read
the same `occlusion_geometry`. Placement bounds never change: SOLID, OPEN and CUSTOM
objects keep the same position, size and orientation, and only their opaque shape
differs.
"""
import unittest
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.composition import spatial_text
from spatial_director.projection import _ray_opaque
from spatial_director.render import _background, opaque_triangles
from spatial_director.rendered_composition import _frame_state, _meshes


def render_state(doc, camera, duration=1 / 24):
    # Keep the authored camera: the tests measure occlusion, not camera placement.
    with patch("spatial_director.projection._prepare_metric",
               side_effect=lambda s, *args: (s.keyframes, "ok", None)):
        analysis, _ = analyze(doc, camera, duration)
    entities = analysis["entities"]
    physical, full, pieces = _meshes(entities)
    state = _frame_state(analysis["frames"][0], entities, physical, full, pieces,
                         _background(640, 360), 640 / 360)
    return analysis, state, entities


def camera_at(position, target, fov=60):
    return camera_doc([shot("s", 0, 1 / 24, static_camera(position, target, fov))])


class OcclusionType(unittest.TestCase):
    def opaque_manipulator(self, mode):
        """A manipulator whose bounds stand between the camera and a character."""
        obj = box("arm", "Manipulator arm", (0, 0, 2), (2, 2, .4))
        obj["occlusion_geometry"] = {"mode": mode}
        return obj

    def test_open_manipulator_stops_false_full_occlusion_but_keeps_its_bounds(self):
        doc = scene(objects=[self.opaque_manipulator("open")],
                    characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, entities = render_state(doc, camera_at((0, 1, 0), (0, 1, 4)))
        arm = entities[0]
        # The placement bounds are the same as in SOLID; only the opaque shape differs.
        self.assertEqual(arm.center, (0, 1, 2))
        self.assertEqual(arm.half, (1, 1, .2))
        self.assertEqual(arm.occlusion_geometry, {"mode": "open"})
        self.assertIsNone(_ray_opaque((0, 1, 0), (0, 0, 4), arm))
        self.assertEqual(len(opaque_triangles(arm)), 0)
        self.assertEqual(state["p"]["status"], "visible")
        self.assertGreater(state["p"]["visible_pixels"], 0)
        self.assertNotEqual(analysis["frames"][0]["entities"]["p"]["state"], "occluded")
        text = spatial_text(analysis, True, True)
        self.assertNotIn("fully occluded by", text)

        doc = scene(objects=[self.opaque_manipulator("solid")],
                    characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, entities = render_state(doc, camera_at((0, 1, 0), (0, 1, 4)))
        self.assertGreater(len(opaque_triangles(entities[0])), 0)
        self.assertEqual(state["p"]["status"], "fully_occluded")
        self.assertEqual(analysis["frames"][0]["entities"]["p"]["state"], "occluded")
        self.assertIn("Manipulator arm", spatial_text(analysis, True, True))

    def test_solid_table_occludes_the_lower_body_only(self):
        table = box("table", "Work table", (0, .375, 2), (1.2, .75, 1.0))
        doc = scene(objects=[table], characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, _ = render_state(doc, camera_at((0, 1.2, -5), (0, 1.0, 4)))
        self.assertEqual(state["p"]["status"], "partly_occluded")
        self.assertGreater(state["p"]["visible_pixels"], 0)
        self.assertLess(state["p"]["visible_pixels"], state["p"]["projected_pixels"])
        self.assertEqual(analysis["frames"][0]["entities"]["p"]["blocked"] > 0, True)
        self.assertFalse(analysis["frames"][0]["entities"]["p"]["fully_occluded"])
        text = spatial_text(analysis, True, True)
        self.assertIn("partly occluded", text)
        self.assertNotIn("fully occluded by Work table", text)

    def test_custom_components_occlude_only_their_own_primitives(self):
        rig = box("rig", "Instrument rig", (0, 1, 2), (2, 2, .4))
        rig["occlusion_geometry"] = {"mode": "components", "components": [
            {"primitive_type": "box", "center": {"x": -.75, "y": 0, "z": 0},
             "size": {"x": .5, "y": 2, "z": .4}},
            {"primitive_type": "box", "center": {"x": .75, "y": 0, "z": 0},
             "size": {"x": .5, "y": 2, "z": .4}}]}
        doc = scene(objects=[rig], characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, entities = render_state(doc, camera_at((0, 1, 0), (0, 1, 4)))
        entity = entities[0]
        self.assertEqual(entity.occlusion_geometry["mode"], "components")
        self.assertIsNone(_ray_opaque((0, 1, 0), (0, 0, 4), entity))
        self.assertIsNotNone(_ray_opaque((.75, 1, 0), (0, 0, 4), entity))
        self.assertGreater(len(opaque_triangles(entity)), 0)
        # The open middle lets the person through: not a false full occlusion.
        self.assertEqual(state["p"]["status"], "visible")

        # Move one post in front of the body and the occlusion becomes partial.
        rig["occlusion_geometry"]["components"] = [
            {"primitive_type": "box", "center": {"x": 0, "y": 0, "z": 0},
             "size": {"x": .5, "y": 2, "z": .4}}]
        doc = scene(objects=[rig], characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, _ = render_state(doc, camera_at((0, 1, 0), (0, 1, 4)))
        self.assertEqual(state["p"]["status"], "partly_occluded")

    def test_solid_and_open_share_placement_and_relations(self):
        """Only geometry decides occlusion; bounds keep placement and relations."""
        records = {}
        for mode in ("solid", "open", "components"):
            with self.subTest(mode=mode):
                obj = box("rack", "Rack", (1.5, 1, 2), (1, 2, .5), orientation_deg=30)
                obj["occlusion_geometry"] = (
                    {"mode": "components", "components": [
                        {"primitive_type": "cylinder", "center": {"x": 0, "y": 0, "z": 0},
                         "size": {"x": .4, "y": 2, "z": .4}}]}
                    if mode == "components" else {"mode": mode})
                doc = scene(objects=[obj], characters=[character("p", "Person", (0, 0, 4))])
                analysis, _, entities = render_state(doc, camera_at((0, 1, 0), (0, 1, 4)))
                entity = entities[0]
                self.assertEqual(entity.center, (1.5, 2, 2))
                self.assertEqual(entity.half, (.5, 1, .25))
                records[mode] = analysis["frames"][0]["entities"]["rack"]
        solid, open_, custom = records["solid"], records["open"], records["components"]
        for field in ("bbox", "region", "band", "depth"):
            self.assertEqual(solid[field], open_[field])
            self.assertEqual(solid[field], custom[field])

    def test_default_is_solid_for_a_packet_without_the_field(self):
        """Older packets have no occlusion_geometry; their objects stay solid."""
        table = box("table", "Work table", (0, .375, 2), (1.2, .75, 1.0))
        del table["occlusion_geometry"]
        doc = scene(objects=[table], characters=[character("p", "Person", (0, 0, 4))])
        analysis, state, entities = render_state(doc, camera_at((0, 1.2, -5), (0, 1.0, 4)))
        self.assertEqual(entities[0].occlusion_geometry, {"mode": "solid"})
        self.assertEqual(state["p"]["status"], "partly_occluded")
        self.assertFalse(analysis["frames"][0]["entities"]["p"]["fully_occluded"])


if __name__ == "__main__":
    unittest.main()
