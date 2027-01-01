"""What the language model is asked for: a short action scenario, never code or geometry."""

import json

import cinema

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
        "purpose": text,
        "subject": {"type": "string", "enum": actor_ids},
        "with": {"type": "string", "enum": ["", *target_ids]},
        "size": {"type": "string", "enum": list(cinema.SIZES)},
        "end_size": {"type": "string", "enum": list(cinema.SIZES)},
        "angle": {"type": "string", "enum": list(cinema.ANGLES)},
        "side": {"type": "string", "enum": ["any", "left", "right"]},
        "height": {"type": "string", "enum": list(cinema.HEIGHTS)},
        "move": {"type": "string", "enum": list(cinema.MOVES)},
    })
    return _object({
        "idea": text,
        "actors": {"type": "array", "items": actor, "minItems": 1, "maxItems": len(actor_ids)},
        "events": {"type": "array", "items": event, "maxItems": 6},
        "cuts": {"type": "array", "items": number, "maxItems": 2},
        "shots": {"type": "array", "items": shot, "minItems": shot_count or 1, "maxItems": shot_count or 3},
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
You direct the camera in the words of a film set. The program finds the place of the camera and its lens by itself, keeps it out of
walls and holds the subject in frame. Never write camera coordinates, distances or lens angles.
- purpose: first decide, in a few words, what the viewer must see or understand in this shot. Everything below serves it.
- subject: the one the shot is about. with: the person or thing that belongs in the same picture, otherwise "".
- size: extreme_wide shows the place and a small figure; wide shows the figure and its surroundings; full is head to feet;
  medium is from the waist up; close is the face; detail shows only the thing named in with, for example a hand on it.
- end_size: the same as size, or the size the camera arrives at when it moves in or back during the shot.
- angle: where the camera looks from, relative to the way the subject faces or travels: front, three_quarter (from the front at
  an angle, the best view of a face), side, three_quarter_back, back, over_shoulder (from behind the shoulder of the
  subject at the one named in with).
- side: the subject's own left or right, or any.
- height: eye is natural; low makes the subject mighty; high shows the layout of the place.
- move: still is a tripod that only turns after somebody who leaves the frame; push_in and pull_back are slow; follow travels with a
  moving subject; arc slides a little around it; orbit goes far around it; rise lifts the camera.

HOW TO CHOOSE
- One shot shows one thing. Action, running, flying, breaking and crashing need wide or full: both cause and result are in the picture.
  A look, a reaction, a conversation need medium or close. Do not go close while somebody runs or something breaks.
- Move the camera only for a reason: follow for somebody who travels, push_in for a growing thought or threat, arc for a figure that
  stands still and matters, pull_back to reveal. Without a reason choose still.
- People who talk or look at each other: over_shoulder of one at the other, or both together from the side.
- Neighbouring shots differ clearly in size or angle. Do not repeat one pattern for everybody.
- When the storyboard's camera is given for a shot, it is the director's choice: keep its subject, size, angle, side and move, as
  long as the event of the shot can be seen that way. The wish of the person outranks it.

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
    solids = sorted((item for item in take["props"] if not item.get("far")), key=lambda item: -item["half"][0] * item["half"][1] * item["half"][2])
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
        lines += ["", "SHOTS: one shot for the whole take is best; 2 or 3 only when one camera cannot show the event. cuts holds the times "
                      "between them, one fewer than the shots"]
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
