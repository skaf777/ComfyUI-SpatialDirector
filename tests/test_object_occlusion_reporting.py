"""Acceptance tests for the report_object_occlusion switch in SpatialDirector Render."""
import json
import unittest

import numpy as np

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera
from spatial_director.compiler import compiler_input
from spatial_director.composition import spatial_text
from spatial_director.debug_map import debug_json
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache
from spatial_director.render import render_frames


def section(text, name):
    start = text.index("[" + name + "]") + len(name) + 2
    end = text.index("[/" + name + "]", start)
    return text[start:end]


def object_line(text, name):
    return next(line for line in text.splitlines() if '"' + name + '"' in line)


class ObjectOcclusionReporting(unittest.TestCase):
    def test_node_camera_json_is_the_corrected_camera(self):
        from scene_fixtures import storyboard
        from spatial_director.compiler import rendered_edit
        doc = scene(objects=[box('obstacle', 'Obstacle', (0, 0, 0), (1, 3, 1))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        camera = camera_doc([shot('s', 0, .125, static_camera((0, 1.3, 0), (0, 1.3, 4), 60))], .125)
        analysis, _ = analyze(doc, camera, .125)
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        result = SpatialDirectorRender.execute(storyboard(camera), json.dumps(doc), .125)
        output_camera = json.loads(result.args[1])['shots'][0]['keyframes'][0]
        actual = rendered_edit(analysis)['shots'][0]['keyframes'][0]
        for field in ('position_m', 'look_at_m', 'fov_y_deg'):
            self.assertEqual(output_camera[field], actual[field])

    def build(self, keyframes=None, duration=2):
        objects = [box("table", "Work table", (0, 0.7, 0), (1.2, 0.6, 1.0)),
                   box("micro", "Microscope", (0, 1.0, 0), (0.2, 0.2, 0.2)),
                   box("outside", "Outside object", (5, 0, 0), (0.5, 0.5, 0.5)),
                   box("side", "Side console", (1.5, 0.7, 1.5), (0.4, 0.6, 0.4))]
        doc = scene(objects=objects, characters=[character("blocker", "Blocker", (0, 0, -1.5),
                                                            size=(2.0, 1.9, 0.6))])
        doc["geometry"]["placeholders"] = [box("marker", "Reference marker", (1.5, 0.75, -2.0),
                                                (0.4, 0.5, 0.4), primitive_type="placeholder")]
        camera = camera_doc([shot("s", 0, duration,
                                  keyframes or static_camera((0, 1.5, -5), (0, 1.2, 0), 45))], duration)
        analysis, prompt = analyze(doc, camera, duration)
        return analysis, prompt

    def compile(self, analysis, prompt, flag, full=False):
        return compiler_input(prompt, analysis, spatial_text(analysis, flag, full), report_object_occlusion=flag, full_spatial_context=full, strict_visibility=False)

    def test_off_keeps_occluded_table_and_microscope(self):
        analysis, prompt = self.build()
        text = self.compile(analysis, prompt, False)
        composition = section(text, "RENDERED SHOT COMPOSITION")
        for name in ("Work table", "Microscope", "Side console"):
            line = object_line(composition, name)
            self.assertIn("in_frame", line)
            self.assertRegex(line, r"(visible|isolated|approximate-projected)-bbox")
            self.assertIn("camera-depth", line)
            self.assertNotIn("fully_occluded", line)
            self.assertNotIn("partly_occluded", line)
            self.assertNotIn("occluded-by", line)
            self.assertNotIn("pixels=", line)
        description = section(text, "SHOT COMPOSITION DESCRIPTION")
        self.assertIn('"Microscope" ["micro"] is in the camera field of view', description)
        self.assertNotIn('"Microscope" ["micro"] is visible', description)
        projection = json.loads(section(text, "SCENE PROJECTION JSON"))
        objects = {entry["id"]: entry for entry in projection["shots"][0]["objects"]}
        self.assertIn("micro", objects)
        self.assertEqual(objects["micro"]["initial"]["projection"], "in_frame")
        self.assertIn("bbox", objects["micro"]["initial"])
        self.assertIn("depth_m", objects["micro"]["initial"])
        self.assertNotIn("visibility", objects["micro"]["initial"])
        spatial = section(text, "SPATIAL_TEXT")
        self.assertIn("Microscope:", spatial)
        self.assertIn("Work table:", spatial)
        self.assertNotIn("sampled visibility of reference bounds", spatial)
        self.assertNotIn("occluders:", spatial)

    def test_shared_bounds_and_relations_in_both_modes(self):
        from spatial_director.render_context import RenderContext
        analysis, _ = self.build(duration=0.25)
        frame = analysis["frames"][0]
        results = []
        for flag in (False, True):
            context = RenderContext(analysis, workers=1)
            context.report_object_occlusion = flag
            composition = context.composition_state(frame)
            values, through, relations = context.shot_state(frame)
            results.append((composition, values, through, relations))
        off, on = results
        self.assertEqual(set(off[1]), set(on[1]))
        self.assertEqual(off[2:], on[2:])
        for key in off[1]:
            self.assertEqual(off[1][key]["region"], on[1][key]["region"])
            self.assertEqual(off[1][key]["x"], on[1][key]["x"])
            if "bounds" in off[1][key]:
                self.assertEqual(off[1][key]["bounds"], on[1][key]["bounds"])
                self.assertTrue(all(0 <= n <= 1 for n in off[1][key]["bounds"]))
        self.assertEqual(off[0]["micro"]["bounds"], on[0]["micro"]["bounds"])
        self.assertEqual(off[0]["micro"]["bounds_type"], "isolated")

    def test_moving_character_reveals_stationary_object(self):
        from spatial_director.render_context import RenderContext
        doc = scene(objects=[box("micro", "Microscope", (0, 1, 0), (0.25, 0.25, 0.25))],
                    characters=[character("blocker", "Blocker", (0, 0, -1.5),
                                          size=(1.2, 1.9, 0.5))])
        camera = camera_doc([shot("s", 0, 2, static_camera((0, 1.5, -5), (0, 1.1, 0), 45))], 2)
        camera["character_actions"] = [dict(char_id="blocker", action="move_to",
                                             position_m=[2, -1.5], start_s=0, end_s=2)]
        analysis, prompt = analyze(doc, camera, 2)
        frames = [analysis["frames"][0], analysis["frames"][-1]]
        context = RenderContext(analysis, workers=1)
        states = [context.composition_state(frame)["micro"] for frame in frames]
        self.assertEqual(states[0]["status"], "fully_occluded")
        self.assertGreater(states[1]["visible_pixels"], 0)
        self.assertEqual(states[0]["bounds_type"], "isolated")
        self.assertEqual(states[1]["bounds_type"], "visible")
        centers = [next(e.center for e in f["scene_entities"] if e.key == "micro") for f in frames]
        self.assertEqual(centers[0], centers[1])
        for flag in (False, True):
            text = section(self.compile(analysis, prompt, flag), "SHOT COMPOSITION DESCRIPTION")
            self.assertNotIn('"Microscope" ["micro"] enters the frame', text)
            self.assertNotIn('"Microscope" ["micro"] moves to', text)

    def test_large_table_depth_and_landmark_relation(self):
        from spatial_director.render_context import RenderContext
        doc = scene(objects=[box("table", "Long table", (0, 0.1, 0), (3, 0.8, 4)),
                             box("beyond", "Beyond", (0, 0, 4), (0.5, 1, 0.5))],
                    characters=[character("person", "Person", (0, 0, -0.5))],
                    openings=[box("door", "Passage", (0, 0, 2), (3, 3, 0.2))])
        camera = camera_doc([shot("s", 0, 0.25, static_camera((0, 1.5, -4), (0, 1, 1), 50))], 0.25)
        analysis, _ = analyze(doc, camera, 0.25)
        frame = analysis["frames"][0]
        results = []
        for flag in (False, True):
            context = RenderContext(analysis, workers=1)
            context.report_object_occlusion = flag
            results.append(context.shot_state(frame))
        self.assertEqual(results[0][1:], results[1][1:])
        from spatial_director.projection import pose_from_frame
        from spatial_director.unified_spatial_facts import bounding_depth
        entities = {entity.key: entity for entity in analysis['entities']}
        table = bounding_depth(pose_from_frame(frame), entities['table'], 'frame 0').value
        person = bounding_depth(pose_from_frame(frame), entities['person'], 'frame 0').value
        self.assertLess(table['bounds_near_m'], person['bounds_far_m'])
        self.assertGreater(table['bounds_far_m'], person['bounds_near_m'])

    def test_on_adds_the_existing_occlusion_information(self):
        analysis, prompt = self.build()
        text = self.compile(analysis, prompt, True)
        composition = section(text, "RENDERED SHOT COMPOSITION")
        micro = object_line(composition, "Microscope")
        self.assertIn("fully_occluded", micro)
        self.assertIn("occluded-by IDs", micro)
        self.assertIn("pixels=0/", micro)
        table = object_line(composition, "Work table")
        self.assertIn("fully_occluded", table)
        self.assertIn("occluded-by IDs", table)
        description = section(text, "SHOT COMPOSITION DESCRIPTION")
        self.assertIn("is in the camera field of view but fully occluded", description)
        projection = json.loads(section(text, "SCENE PROJECTION JSON"))
        objects = {entry["id"]: entry for entry in projection["shots"][0]["objects"]}
        self.assertIn("visibility", objects["micro"]["initial"])
        self.assertEqual(objects["micro"]["initial"]["visibility"]["state"], "fully_occluded_sampled")

    def test_object_outside_the_field_is_absent_in_both_modes(self):
        analysis, prompt = self.build()
        for flag in (False, True):
            text = self.compile(analysis, prompt, flag)
            for name in ("SCENE PROJECTION JSON", "RENDERED SHOT COMPOSITION",
                         "SHOT COMPOSITION DESCRIPTION", "SPATIAL_TEXT"):
                self.assertNotIn("Outside object", section(text, name), name)
                self.assertNotIn('"outside"', section(text, name), name)
        # The COMPILER_INPUT scene copy is filtered to the union of objects in view.
        scene_copy = section(self.compile(analysis, prompt, False), "SCENE JSON")
        self.assertNotIn("Outside object", scene_copy)
        self.assertIn("Work table", scene_copy)
        self.assertIn('"blocker"', scene_copy)
        # The internal metric scene is untouched.
        self.assertIn("Outside object", json.dumps(analysis["scene"]))

    def test_full_context_and_occlusion_are_independent(self):
        analysis, prompt = self.build(duration=0.25)
        original = json.loads(json.dumps(analysis["scene"]))
        for full in (False, True):
            for occlusion in (False, True):
                with self.subTest(full=full, occlusion=occlusion):
                    text = self.compile(analysis, prompt, occlusion, full)
                    scene_copy = json.loads(section(text, "SCENE JSON"))
                    projection = json.loads(section(text, "SCENE PROJECTION JSON"))
                    entries = {item["id"]: item for item in projection["shots"][0]["objects"]}
                    self.assertEqual("outside" in entries, full)
                    if full:
                        self.assertEqual(scene_copy, original)
                        state = entries["outside"]["initial"]
                        self.assertEqual(state["projection"], "outside")
                        composition = section(text, "RENDERED SHOT COMPOSITION")
                        self.assertIn('"Outside object"', composition.split("NOT VISIBLE:")[1].split("DEPTH ORDER")[0])
                        description = section(text, "SHOT COMPOSITION DESCRIPTION")
                        self.assertIn('"Outside object" ["outside"]', description.split("CAMERA-RELATIVE ORIENTATION:")[1])
                        self.assertIn("object centre", object_line(description, "Outside object"))
                        self.assertIn("not in frame: Outside object", section(text, "SPATIAL_TEXT"))
                    else:
                        self.assertNotIn("Outside object", json.dumps(scene_copy))
                    self.assertEqual("visibility" in entries["micro"]["initial"], occlusion)
        self.assertEqual(analysis["scene"], original)

    def test_full_context_reuses_render_and_preserves_outputs(self):
        from unittest.mock import patch
        import spatial_director.nodes as nodes
        from scene_fixtures import storyboard
        analysis, _ = self.build(duration=0.25)
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            with patch("spatial_director.nodes.render_frames", wraps=nodes.render_frames) as render:
                outputs = [SpatialDirectorRender.execute(storyboard(analysis["camera_document"]),
                           json.dumps(analysis["scene"]), 0.25, report_object_occlusion=occ,
                           full_spatial_context=full)
                           for occ in (False, True) for full in (False, True)]
                self.assertEqual(render.call_count, 1)
            for output in outputs[1:]:
                np.testing.assert_array_equal(outputs[0].args[4].numpy(), output.args[4].numpy())
                self.assertEqual(outputs[0].args[1], output.args[1])
                self.assertEqual(outputs[0].args[6], output.args[6])
            self.assertNotEqual(ResultCache.key("p", "s", 1, full_spatial_context=False),
                                ResultCache.key("p", "s", 1, full_spatial_context=True))
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

    def test_compiler_scene_is_a_filtered_copy(self):
        from spatial_director.compiler import compiler_scene
        analysis, _ = self.build()
        filtered = compiler_scene(analysis, False)
        self.assertNotIn("Outside object", json.dumps(filtered))
        self.assertIn("Work table", json.dumps(filtered))
        self.assertIn("Outside object", json.dumps(analysis["scene"]))
        self.assertEqual(len(analysis["scene"]["geometry"]["objects"]), 4)
        self.assertEqual(len(filtered["geometry"]["objects"]), 3)
        self.assertIsNot(filtered, analysis["scene"])
        self.assertIsNot(filtered["geometry"], analysis["scene"]["geometry"])

    def test_turning_camera_updates_the_described_object_set(self):
        analysis, prompt = self.build(keyframes=[
            keyframe(0, (0, 1.5, -5), (0, 1.2, 0), 45),
            keyframe(1.5, (0, 1.5, -5), (10, 1.2, -5), 45),
        ], duration=1.5)
        text = self.compile(analysis, prompt, False)
        composition = section(text, "RENDERED SHOT COMPOSITION")
        self.assertIn('"Work table"', composition)
        self.assertIn("leaves the camera field of view", composition)
        description = section(text, "SHOT COMPOSITION DESCRIPTION")
        self.assertIn("leaves the frame", description)
        projection = json.loads(section(text, "SCENE PROJECTION JSON"))
        table = next(entry for entry in projection["shots"][0]["objects"] if entry["id"] == "table")
        self.assertTrue(any(change.get("projection") == "outside" for change in table["changes"]))

    def test_switch_does_not_change_previs_pixels_or_debug_data(self):
        analysis, prompt = self.build(duration=1)
        before = render_frames(analysis, width=64, height=36).numpy()
        debug_before = debug_json(analysis, "")
        self.compile(analysis, prompt, False)
        self.compile(analysis, prompt, True)
        after = render_frames(analysis, width=64, height=36).numpy()
        np.testing.assert_array_equal(before, after)
        self.assertEqual(debug_before, debug_json(analysis, ""))

    def test_node_reuses_the_previs_image_across_the_switch(self):
        from unittest.mock import patch
        import spatial_director.nodes as nodes
        from spatial_director.previs_cache import ResultCache
        from scene_fixtures import storyboard
        analysis, prompt = self.build(duration=0.25)
        storyboard_text = storyboard(analysis["camera_document"])
        scene_json = json.dumps(analysis["scene"])
        old_full, old_base = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            with patch("spatial_director.nodes.render_frames", wraps=nodes.render_frames) as render:
                off = SpatialDirectorRender.execute(storyboard_text, scene_json, 0.25, False, False)
                self.assertEqual(render.call_count, 1)
                on = SpatialDirectorRender.execute(storyboard_text, scene_json, 0.25, False, True)
                self.assertEqual(render.call_count, 1)
            np.testing.assert_array_equal(off.args[4].numpy(), on.args[4].numpy())
            self.assertEqual(off.args[6], on.args[6])
            self.assertNotEqual(off.args[2], on.args[2])
            self.assertNotEqual(off.args[5], on.args[5])
            again = SpatialDirectorRender.execute(storyboard_text, scene_json, 0.25, False, True)
            self.assertIs(again, on)
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old_full, old_base

    def test_character_visibility_is_unchanged_by_the_switch(self):
        analysis, prompt = self.build()
        off = self.compile(analysis, prompt, False)
        on = self.compile(analysis, prompt, True)
        off_composition = section(off, "RENDERED SHOT COMPOSITION")
        on_composition = section(on, "RENDERED SHOT COMPOSITION")
        self.assertEqual(object_line(off_composition, "Blocker"),
                         object_line(on_composition, "Blocker"))
        self.assertIn("pixels=", object_line(off_composition, "Blocker"))
        off_projection = json.loads(section(off, "SCENE PROJECTION JSON"))
        on_projection = json.loads(section(on, "SCENE PROJECTION JSON"))
        off_blocker = next(entry for entry in off_projection["shots"][0]["objects"]
                           if entry["id"] == "blocker")
        on_blocker = next(entry for entry in on_projection["shots"][0]["objects"]
                          if entry["id"] == "blocker")
        self.assertEqual(off_blocker["initial"]["visibility"], on_blocker["initial"]["visibility"])
        off_spatial = next(line for line in section(off, "SPATIAL_TEXT").splitlines()
                           if line.startswith("- Blocker"))
        on_spatial = next(line for line in section(on, "SPATIAL_TEXT").splitlines()
                          if line.startswith("- Blocker"))
        self.assertEqual(off_spatial, on_spatial)

    def test_cache_key_depends_on_the_switch(self):
        self.assertNotEqual(ResultCache.key("p", "s", 10, False),
                            ResultCache.key("p", "s", 10, True))
        self.assertEqual(ResultCache.key("p", "s", 10, False),
                         ResultCache.key("p", "s", 10.0, False))

    def test_compiler_can_build_its_own_spatial_section(self):
        analysis, prompt = self.build(duration=0.25)
        text = compiler_input(prompt, analysis, report_object_occlusion=False)
        self.assertIn("[SPATIAL_TEXT]", text)
        self.assertIn("object occlusion, visible-pixel counts and occluders are suppressed", text)

    def test_node_exposes_an_off_by_default_switch(self):
        schema = SpatialDirectorRender.define_schema()
        inputs = {item.id: item for item in schema.inputs}
        self.assertTrue(inputs["full_spatial_context"].default)
        self.assertTrue(inputs["full_spatial_context"].optional)
        self.assertIn("report_object_occlusion", inputs)
        self.assertFalse(inputs["report_object_occlusion"].default)
        self.assertTrue(inputs["report_object_occlusion"].optional)


if __name__ == "__main__":
    unittest.main()
