import json
import unittest

from spatial_director.packet import PacketError, parse_packet


def packet(scene):
    body = {"scene_id": "test-scene", "resolved_spatial_scene": scene}
    return "[TAKE PACKET JSON]\n" + json.dumps(body) + "\n[/TAKE PACKET JSON]"


def ship():
    return {"char_id": "ship01", "subject_type": "OBJECT",
            "position": {"x": 0, "y": -8, "z": -40}, "base_y": -8,
            "size": {"x": 12, "y": 4, "z": 22}, "orientation_deg": 0}


class OpenScenePacketTests(unittest.TestCase):
    def test_old_packet_is_unchanged(self):
        scene = {"characters": [{"char_id": "actor"}]}
        self.assertEqual(parse_packet(packet(scene))[1], scene)

    def test_object_negative_altitude_is_unchanged(self):
        scene = {"scene_type": "SPACE", "characters": [ship()]}
        self.assertEqual(parse_packet(packet(scene))[1], scene)

    def test_invalid_scene_and_subject_types_are_not_defaulted(self):
        for value in (None, "", "AUTO", "OBJECTT"):
            with self.subTest(value=value), self.assertRaisesRegex(PacketError, "scene_type"):
                parse_packet(packet({"scene_type": value}))
            item = ship()
            item["subject_type"] = value
            with self.subTest(value=value), self.assertRaisesRegex(PacketError, "ship01.*subject_type"):
                parse_packet(packet({"characters": [item]}))

    def test_duplicate_and_invalid_values(self):
        with self.assertRaisesRegex(PacketError, "duplicate char_id"):
            parse_packet(packet({"characters": [ship(), ship()]}))
        for field, value, message in (("size", 0, "size.x"), ("size", True, "size.x"),
                                      ("position", float("nan"), "position.x")):
            item = ship()
            item[field]["x"] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(PacketError, message):
                parse_packet(packet({"characters": [item]}))
        item = ship()
        item["base_y"] = 0
        with self.assertRaisesRegex(PacketError, "base_y.*position.y"):
            parse_packet(packet({"characters": [item]}))

    def test_linked_geometry_is_not_a_second_subject(self):
        from spatial_director.projection import scene_entities
        item = ship()
        item["object_id"] = "hull"
        geometry = {"id": "hull", "position": dict(item["position"]), "size": dict(item["size"]), "orientation_deg": 0}
        scene = {"scene_type": "SPACE", "characters": [item], "geometry": {"objects": [geometry]}}
        parse_packet(packet(scene))
        self.assertEqual([entity.key for entity in scene_entities(scene, [])], ["ship01"])
        geometry["size"]["x"] = 1
        with self.assertRaisesRegex(PacketError, "ship01.*hull.*size.x"):
            parse_packet(packet(scene))


if __name__ == "__main__":
    unittest.main()
