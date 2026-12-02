import math

from spatial_director.navigation import character_radius, find_path, obstacles_for, segment_clear
from spatial_director.projection import scene_entities
from scene_fixtures import box, character, scene


def entities(objects=(), characters=(), walls=(), openings=()):
    return scene_entities(scene(objects=objects, characters=characters, walls=walls, openings=openings), [])


def test_direct_route_and_table_detour():
    person, table = entities(objects=[box("table", "table", (0, 0, 0), (1, 1, 1))],
                             characters=[character("a", "A", (-2, 0, 0))])[::-1]
    obstacles = obstacles_for(person, [person, table])
    radius = character_radius(person)
    path = find_path((-2, 0), (2, 0), obstacles, radius)
    assert path is not None and len(path) > 2
    assert all(segment_clear(a, b, obstacles, radius) for a, b in zip(path, path[1:]))
    assert find_path((-2, 2), (2, 2), obstacles, radius) == [(-2, 2), (2, 2)]


def test_blocked_goal_and_diagonal_are_rejected():
    wall = entities(walls=[box("wall", "wall", (0, 0, 0), (1, 2, 1), 45)])[0]
    assert find_path((-2, 0), (0, 0), [wall], 0.2) is None
    assert not segment_clear((-1, -1), (1, 1), [wall], 0.2)


def test_vertical_bounds_and_nonphysical_entities():
    person = entities(characters=[character("a", "A", (0, 0, 0))])[0]
    high = entities(objects=[box("high", "high", (0, 3, 0), (1, 1, 1))])[0]
    opening = entities(openings=[box("door", "door", (0, 0, 0), (1, 2, 1))])[0]
    assert obstacles_for(person, [person, high, opening]) == []
    assert math.isclose(character_radius(person), math.hypot(*person.half[::2]))
