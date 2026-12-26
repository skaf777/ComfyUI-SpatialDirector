"""Remove accidental micro-shots that repeat the neighbouring camera setup.

The director sometimes splits a take at the lip-sync guard boundary (speech start minus one
second) and emits, for example, a 0.2 s shot followed by a shot with exactly the same camera.
That is a cut on paper only: PREVIS shows no edit, while the prompt still orders a hard cut and
the video model fills it with an invented view. Only such invisible cuts are merged; a short
shot with its own camera is an authored edit and is left alone.
"""

import json
import re

from ..camera import CAMERA_CLOSE, CAMERA_OPEN

MICRO_SHOT_S = 0.5
_EPSILON = 1e-6
_CLOCK = r"\d+:\d{1,2}(?:[.,]\d+)?"
_LINE = re.compile(r"^(\s*Shot\s+)(\d+)(\s*\|\s*)(" + _CLOCK + r")(\s*[–—\-]\s*)(" + _CLOCK
                   + r")(\s*\|[^|\n]*\|)(.*)$", re.I | re.M)
_ORDINAL_ID = re.compile(r"^(.*?)(\d+)$")


def _seconds(clock):
    minutes, seconds = clock.replace(",", ".").split(":")
    return int(minutes) * 60 + float(seconds)


def _setup(shot):
    """A comparable description of a shot whose camera does not move, or None."""
    mode = shot.get("mode")
    if mode == "ots":
        if shot.get("movement", "static") != "static":
            return None
        return ("ots", shot.get("foreground_id"), shot.get("target_id"),
                shot.get("side", "auto"), shot.get("framing", "medium_closeup"))
    if mode not in ("metric", "subject_relative"):
        return None
    keys = shot.get("keyframes")
    if not isinstance(keys, list) or not keys or not all(isinstance(key, dict) for key in keys):
        return None
    poses = {json.dumps({name: value for name, value in key.items() if name != "time_s"},
                        sort_keys=True) for key in keys}
    if len(poses) != 1:
        return None
    return mode, json.dumps(shot.get("subject"), sort_keys=True), poses.pop()


def _merge(first, second):
    merged = {**first, "end_s": second["end_s"]}
    if merged["mode"] == "metric":
        # A metric shot needs its first key at the start and its last key at the end.
        pose = first["keyframes"][0]
        merged["keyframes"] = [{**pose, "time_s": merged["start_s"]},
                               {**pose, "time_s": merged["end_s"]}]
    elif merged["mode"] == "subject_relative":
        merged["keyframes"] = [{**first["keyframes"][0], "time_s": merged["start_s"]}]
    return merged


def merge_micro_shots(storyboard):
    """Return (storyboard, notes). The text is unchanged when nothing can be merged safely."""
    text = storyboard or ""
    start = text.find(CAMERA_OPEN)
    end = text.find(CAMERA_CLOSE, start + len(CAMERA_OPEN)) if start >= 0 else -1
    if start < 0 or end < 0:
        return storyboard, []
    try:
        document = json.loads(text[start + len(CAMERA_OPEN):end])
        shots = document["shots"]
        spans = [(float(shot["start_s"]), float(shot["end_s"])) for shot in shots]
    except (ValueError, KeyError, TypeError):
        return storyboard, []
    lines = list(_LINE.finditer(text))
    if len(shots) < 2 or len(lines) != len(shots):
        return storyboard, []
    for line, span in zip(lines, spans):
        if (abs(_seconds(line[4]) - span[0]) > 0.002 or abs(_seconds(line[6]) - span[1]) > 0.002):
            return storyboard, []

    groups = []
    notes = []
    for index, shot in enumerate(shots):
        if groups:
            merged, members = groups[-1]
            shortest = min(float(merged["end_s"]) - float(merged["start_s"]),
                           spans[index][1] - spans[index][0])
            setup = _setup(shot)
            if (shortest < MICRO_SHOT_S - _EPSILON and setup is not None and setup == _setup(merged)
                    and abs(float(merged["end_s"]) - spans[index][0]) < _EPSILON):
                notes.append(f"MICRO-SHOT MERGED: the cut at {spans[index][0]:g} s joined two identical "
                             f"camera setups ({shortest:g} s shot); it is now one continuous shot.")
                groups[-1] = (_merge(merged, shot), members + [index])
                continue
        groups.append((shot, [index]))
    if not notes:
        return storyboard, []

    result = []
    replacements = {}
    for number, (shot, members) in enumerate(groups, 1):
        shot = dict(shot)
        match = _ORDINAL_ID.match(str(shot.get("shot_id", "")))
        if match and int(match[2]) == members[0] + 1:
            shot["shot_id"] = match[1] + str(number).zfill(len(match[2]))
        result.append(shot)
        first, last = lines[members[0]], lines[members[-1]]
        body = " ".join(lines[index][8].strip() for index in members)
        replacements[members[0]] = (f"{first[1]}{number}{first[3]}{first[4]}{first[5]}{last[6]}"
                                    f"{first[7]} {body}")
    document["shots"] = result

    pieces = []
    position = 0
    for index, line in enumerate(lines):
        pieces.append(text[position:line.start()])
        position = line.end()
        if index in replacements:
            pieces.append(replacements[index])
        else:
            pieces[-1] = pieces[-1].rstrip("\n")
    pieces.append(text[position:])
    edited = "".join(pieces)
    start = edited.find(CAMERA_OPEN) + len(CAMERA_OPEN)
    end = edited.find(CAMERA_CLOSE, start)
    return (edited[:start] + "\n" + json.dumps(document, ensure_ascii=False, indent=2) + "\n"
            + edited[end:]), notes
