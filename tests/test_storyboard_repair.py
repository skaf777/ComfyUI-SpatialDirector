"""Run with python -m unittest discover -s tests -p test_storyboard_repair.py."""
import json
import unittest

from spatial_director.camera import read_camera
from spatial_director.cinematic_keyframes.storyboard_repair import merge_micro_shots

SUBJECT = {"char_id": "irma", "view": "three_quarter", "side": "left"}


def portrait(number, start, end, fov=24, **extra):
    return {"shot_id": f"shot_{number:02d}", "start_s": start, "end_s": end, "mode": "subject_relative",
            "subject": dict(SUBJECT), "keyframes": [
                {"time_s": start, "distance_m": 1.3, "vertical_angle_deg": 0, "fov_y_deg": fov}], **extra}


def metric(number, start, end, x=0):
    return {"shot_id": f"shot_{number:02d}", "start_s": start, "end_s": end, "mode": "metric", "keyframes": [
        {"time_s": t, "position_m": [x, 1.6, 0], "look_at_m": [1, 1.6, 1], "fov_y_deg": 40} for t in (start, end)]}


def board(shots, lines=None):
    lines = lines or [f"Shot {i} | 00:{s['start_s']:06.3f}–00:{s['end_s']:06.3f} | Camera setup | Action {i}."
                      for i, s in enumerate(shots, 1)]
    return ("[SCENE LOCK]\nRoom.\n[/SCENE LOCK]\n\n[TAKE PROMPT]\n" + "\n\n".join(lines)
            + "\n\nCAMERA STABILITY:\nStable.\n[/TAKE PROMPT]\n\n[CAMERA JSON]\n"
            + json.dumps({"schema": "spatialdirector.camera/1", "duration_s": shots[-1]["end_s"],
                          "aspect_ratio": "16:9", "shots": shots}) + "\n[/CAMERA JSON]\n")


class MergeMicroShots(unittest.TestCase):
    def test_identical_setup_becomes_one_shot(self):
        text, notes = merge_micro_shots(board([portrait(1, 0, .2), portrait(2, .2, 10)]))
        self.assertEqual(len(notes), 1)
        self.assertIn("Shot 1 | 00:00.000–00:10.000 | Camera setup | Action 1. Action 2.\n\nCAMERA STABILITY", text)
        self.assertNotIn("Shot 2", text)
        camera, _ = read_camera(text)
        self.assertEqual([(s.shot_id, s.start_s, s.end_s) for s in camera.shots], [("shot_01", 0, 10)])

    def test_following_shots_are_renumbered(self):
        text, _ = merge_micro_shots(board([portrait(1, 0, .2), portrait(2, .2, 6), metric(3, 6, 10)]))
        camera, _ = read_camera(text)
        self.assertEqual([s.shot_id for s in camera.shots], ["shot_01", "shot_02"])
        self.assertIn("Shot 2 | 00:06.000–00:10.000 | Camera setup | Action 3.", text)

    def test_metric_keys_span_the_merged_shot(self):
        text, _ = merge_micro_shots(board([metric(1, 0, .2), metric(2, .2, 10)]))
        camera, _ = read_camera(text)
        self.assertEqual([k.time_s for k in camera.shots[0].keyframes], [0, 10])

    def test_real_edits_are_untouched(self):
        for shots in ([portrait(1, 0, .2, fov=30), portrait(2, .2, 10)],
                      [metric(1, 0, .2), metric(2, .2, 10, x=1)],
                      [portrait(1, 0, 4), portrait(2, 4, 10)]):
            source = board(shots)
            self.assertEqual(merge_micro_shots(source), (source, []))

    def test_unreadable_or_mismatched_text_is_untouched(self):
        shots = [portrait(1, 0, .2), portrait(2, .2, 10)]
        for source in ("", "no camera", "[CAMERA JSON]\n{bad\n[/CAMERA JSON]",
                       board(shots, ["Shot 1 | 00:00.000–00:10.000 | Camera setup | A."]),
                       board(shots, ["Shot 1 | 00:00.000–00:01.000 | Camera setup | A.",
                                     "Shot 2 | 00:01.000–00:10.000 | Camera setup | B."])):
            self.assertEqual(merge_micro_shots(source), (source, []))


if __name__ == "__main__":
    unittest.main()
