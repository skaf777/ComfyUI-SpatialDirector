"""What the language model is asked for: a short action scenario, never code or geometry."""

import json

VIEWS = ("follow", "front", "side", "orbit", "fixed", "shoulder")
TURNS = ("sharp", "normal", "heavy")


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def schema(actor_ids, target_ids, shot_count):
    """JSON schema of a scenario. Ids are closed lists, so an invented id cannot appear."""
    number, text = {"type": "number"}, {"type": "string"}
    point = {"type": "array", "items": number, "minItems": 3, "maxItems": 3}
    actor = _object({
        "id": {"type": "string", "enum": actor_ids},
        "moves": {"type": "string", "enum": ["fly", "drive", "walk", "still"]},
        "body": {"type": "string", "enum": ["ship", "car", "block", "person"]},
        "speed_mps": number,
        "turning": {"type": "string", "enum": list(TURNS)},
        "start_s": number,
        "already_moving": {"type": "boolean"},
        "route": {"type": "array", "items": point, "maxItems": 12},
        "chases": {"type": "string", "enum": ["", *actor_ids]},
        "ending": {"type": "string", "enum": ["stop", "continue"]},
        "smashes": {"type": "array", "items": {"type": "string", "enum": target_ids}, "maxItems": 6},
        "crash_into": {"type": "string", "enum": ["", *target_ids]},
    })
    event = _object({"type": {"type": "string", "enum": ["explode", "fall", "face", "reach"]},
                     "actor": {"type": "string", "enum": ["", *actor_ids]},
                     "target": {"type": "string", "enum": target_ids}, "time_s": number,
                     "after_crash_of": {"type": "string", "enum": ["", *actor_ids]}})
    shot = _object({
        "view": {"type": "string", "enum": list(VIEWS)},
        "subject": {"type": "string", "enum": actor_ids},
        "look_at": {"type": "string", "enum": ["", *actor_ids]},
        "distance_m": number, "height_m": number, "fov_deg": number, "orbit_deg_per_s": number,
        "position": point,
        "storyboard_camera": {"type": "boolean"},
    })
    return _object({
        "idea": text,
        "actors": {"type": "array", "items": actor, "minItems": 1, "maxItems": len(actor_ids)},
        "events": {"type": "array", "items": event, "maxItems": 6},
        "cuts": {"type": "array", "items": number, "maxItems": 5},
        "shots": {"type": "array", "items": shot, "minItems": shot_count or 1, "maxItems": shot_count or 6},
    })


SYSTEM = """You are the action director of a rough 3D previs. You receive a scene measured in metres and a description \
of one take. Answer with one JSON scenario. A physics program performs it: it computes inertia, banking in turns, \
steps, collisions, falling and debris, and finds the way around walls and buildings by itself.

AXES: +Y is up, the ground is y = 0, positions are [x, y, z]. Facing 0 degrees looks along +Z, 90 degrees along +X.

ACTORS
- List every actor that does something. An actor you leave out stays still.
- moves: fly for aircraft and spaceships, drive for ground vehicles, walk for people on foot, still for no motion.
- body: ship for anything with wings or engines, car for a ground vehicle, block for any other thing, person for a person.
- speed_mps: walking 1.4, hurrying 2.5, running 4 to 7; a car in a city 10 to 25; a fighter between buildings 40 to 70.
- turning: sharp for an agile craft, heavy for one that drifts wide in turns.
- already_moving: true when the take opens with the actor in motion.
- route: the points the actor passes, WITHOUT its present position. Fly: the height matters. Drive and walk: y is ignored.
  The route must be long enough for the time: about speed times duration in total length. Use the free space between
  the listed solids. Put points in the middle of streets and rooms, never inside a solid.
- chases: the id of the actor that is pursued, otherwise "". A chasing actor follows the other one's path and needs no route.
- ending: stop at the last point or continue past it.
- crash_into: the id of the solid or actor this actor smashes into and is wrecked by, otherwise "". Name exactly the
  thing that the take says is hit. The program leads the actor from the last route point into it, so the route only
  brings the actor near. An actor that chases somebody but hits a wall or building needs its own route.
  Without crash_into an actor never hits anything.
- smashes: ids of walls, panels, doors or fences, in order, that this actor breaks through and survives: a hero who
  punches through walls, a car through a fence. The program shatters each one where the actor meets it, throws the pieces
  ahead and moves the fist of a person. The route must lead through them: one point in front of each and one behind it,
  in a straight line, or end right in front of the last one if the actor only strikes it. Otherwise [].

EVENTS
- explode: a solid or an actor bursts into pieces . fall: a person drops to the ground.
  For both actor is "".
- face: the person named in actor turns to look at target. reach: that person turns to target and puts a hand on it.
  Both begin when the person has arrived there, but not before time_s. Give one for whatever a person stops in front of,
  looks at, touches, takes or presses; the target is the exact small thing if it is listed.
- after_crash_of: the id of the actor whose crash causes the event; it then happens at the moment of that crash and
  time_s is ignored. Otherwise "" and the event happens at time_s.
- What an actor crashes into is damaged by itself; do not make it explode before the actor gets there.
- Use an event only if the take asks for it.
- Spread the action over the whole duration: choose speeds and start times so that nothing ends seconds too early.

SHOTS
- One camera per shot, in order. follow is behind the subject, front is ahead of it looking back, side is beside it,
  orbit circles it at orbit_deg_per_s, shoulder looks over the subject's shoulder at look_at, fixed stands at position
  and turns after the subject.
- distance_m is measured from the subject: 2 to 5 for a person, about 3 times its length for a craft.
- height_m: for a person or anything on the ground it is the height of the camera above the floor, as on a tripod: 0.5
  is low, 1.5 is eye level, 2.5 looks down. For something that flies it is the height above the craft, negative is below.
  For fixed the height is in position and height_m is 0.
- storyboard_camera: true lets the program run the storyboard's own camera for this shot, exactly; your camera is then the
  reserve. It is false only when the wish of the person asks for a different camera.
- When the storyboard's camera is given for a shot, it is the director's intention. Keep the side it looks from, its
  height, its closeness and the order of the views as far as the action allows. A camera that stands in one place is
  fixed at that position; one that travels behind, beside or ahead of somebody is follow, side or front.
- fov_deg: 35 for a close view, 50 for a normal one, 65 for a wide one.
- Choose cameras like a film editor: each cut shows the action from a clearly different place, and the important
  moment (the hit, the turn, the meeting) is in frame. Use fixed when something rushes past or crashes.
- A detail such as a hand on an object needs its own close shot: side, 1.2 to 2 m, fov 35 to 45, in the last part of the take.
- position is read only for fixed; otherwise give [0, 0, 0].

Do only what the take describes. Do not add actors, weapons or disasters of your own."""


def _spot(values):
    return "[" + ", ".join(f"{value:.1f}" for value in values) + "]"


def user_text(take):
    """The scene as short lines of text."""
    lines = [f"DURATION: {take['duration_s']:g} s", "PLACE: " + ("outer space, no ground, no gravity" if take["space"] else "on the ground"), "", "ACTORS (centre, size as width x height x length, facing)"]
    for item in take["actors"]:
        size = [2 * half for half in item["half"]]
        lines.append(f"- id {item['id']}: {item['name']}, {'person' if item['human'] else 'object'}, centre "
                     f"{_spot(item['center'])}, size {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f}, facing {item['yaw']:.0f} deg"
                     + (f", {item['about']}" if item["about"] else ""))
    lines += ["", "SOLIDS (footprint x from..to, z from..to, height from..to)"]
    solids = sorted(take["props"], key=lambda item: -item["half"][0] * item["half"][1] * item["half"][2])
    for item in solids[:120]:
        low, high = item["low"], item["high"]
        lines.append(f"- id {item['id']}: {item['name']}, x {low[0]:.1f}..{high[0]:.1f}, z {low[2]:.1f}..{high[2]:.1f}, "
                     f"y {low[1]:.1f}..{high[1]:.1f}")
    if len(solids) > 120:
        lines.append(f"- and {len(solids) - 120} smaller ones")
    if take["openings"]:
        lines += ["", "DOORS AND WINDOWS (centre, size)"]
        lines += [f"- {item['name']}: {_spot(item['center'])}, {_spot([2 * half for half in item['half']])}" for item in take["openings"]]
    if take["shots"]:
        lines += ["", f"SHOTS: exactly {len(take['shots'])}, with these times; leave cuts empty"]
        for index, shot in enumerate(take["shots"]):
            lines.append(f"- shot {index + 1}: {shot['start_s']:g} to {shot['end_s']:g} s" + (f"; storyboard's camera: {shot['camera']}" if shot["camera"] else ""))
    else:
        lines += ["", "SHOTS: choose 1 to 4 shots; cuts holds the times between them, one fewer than the shots"]
    if take["authored"]:
        lines += ["", "WHAT THE STORYBOARD HAS PEOPLE DO (keep their goals and times; turns are performed without you)"]
        for key, rows in take["authored"].items():
            lines += [f"- {key}: {kind} {start:g} to {end:g} s" + "".join(
                f", {name} {json.dumps(details[name])}" for name in ("position_m", "target_id", "distance_m", "angle_deg") if name in details)
                for start, end, kind, details in rows]
    lines += ["", "TAKE DESCRIPTION", take["storyboard"].strip() or "(none)"]
    if take["action"]:
        lines += ["", "WISH OF THE PERSON FOR THIS TAKE (it outranks the description)", take["action"]]
    return "\n".join(lines)


def ready_made(action):
    """A scenario written by a language model outside this service, or None for ordinary words."""
    text = action.strip()
    if text.startswith("```"):
        text = text.strip("`").partition("\n")[2] if "\n" in text else text
    try:
        value = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) and isinstance(value.get("actors"), list) and "shots" in value else None
