#!/usr/bin/env python3
"""Bloodshot service: SpatialDirector scene in, action previs out. Standard library only.

    python3 service.py --engine <action_previs> --llm http://127.0.0.1:8080/v1 [--host 0.0.0.0] [--port 8765]

GET /health tells whether the engine and the language model answer; POST /previs does the work, one take at a time.
The key of the language model is read from the environment variable named by --llm-key-env and is never printed.
"""

import argparse
import base64
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cinema  # noqa: E402
import openings  # noqa: E402
import planner  # noqa: E402
import scenario  # noqa: E402
import sculptor  # noqa: E402

REQUEST_SCHEMA = "spatialdirector.bloodshot_request/1"
RESULT_SCHEMA = "spatialdirector.bloodshot_result/1"
MAX_BODY = 128 << 20
LLM_TRIES = 3
WALK_LIMIT = 1.6   # SpatialDirector describes a person's motion only up to this speed


class ServiceError(Exception):
    """A sentence for the person at the ComfyUI computer."""


# --- request ----------------------------------------------------------------------------------------------------------
def _authored_actions(storyboard, people):
    """What the storyboard's own block tells each person to do: [(start, end, kind, details)] by time."""
    start, end = storyboard.rfind("[CAMERA JSON]"), storyboard.rfind("[/CAMERA JSON]")
    try:
        block = storyboard[start + 13:end] if 0 <= start < end else "{}"
        actions = json.loads(block[block.index("{"):block.rindex("}") + 1]).get("character_actions") or []
    except (ValueError, AttributeError):
        return {}
    result = {}
    for action in actions if isinstance(actions, list) else []:
        try:
            if action["char_id"] in people:
                result.setdefault(action["char_id"], []).append((float(action["start_s"]), float(action["end_s"]), str(action["action"]), action))
        except (KeyError, TypeError, ValueError):
            continue
    return {key: sorted(rows, key=lambda row: row[:2]) for key, rows in result.items()}


def _camera_shots(storyboard, duration):
    """Shot ids and times of the storyboard's camera block, or [] when it has none that fits the take."""
    start, end = storyboard.rfind("[CAMERA JSON]"), storyboard.rfind("[/CAMERA JSON]")
    if start < 0 or end < start:
        return []
    try:
        block = storyboard[start + 13:end]
        shots = json.loads(block[block.index("{"):block.rindex("}") + 1])["shots"]
        out = [{"shot_id": str(s["shot_id"]), "start_s": float(s["start_s"]), "end_s": float(s["end_s"]),
                "raw": s} for s in shots]
    except (ValueError, KeyError, TypeError, AttributeError):
        return []
    edges = [0.0, *[s["end_s"] for s in out]]
    joined = all(abs(s["start_s"] - edges[n]) < 0.02 and s["end_s"] > s["start_s"] for n, s in enumerate(out))
    return out if out and joined and abs(edges[-1] - duration) < 0.05 else []


def read_take(document):
    if not isinstance(document, dict) or document.get("schema") != REQUEST_SCHEMA:
        raise ServiceError(f"запрос в другом формате, нужен {REQUEST_SCHEMA}")
    if "entities" not in document:
        raise ServiceError("узел SpatialDirector Bloodshot старой версии: обновите ComfyUI-SpatialDirector")
    try:
        storyboard = str(document.get("storyboard") or "")
        take = {"duration_s": float(document["duration_s"]), "fps": int(document["fps"]), "width": int(document["width"]),
                "height": int(document["height"]), "action": str(document.get("action") or "").strip(),
                "storyboard": storyboard.split("[CAMERA JSON]")[0][:24000], "actors": [], "props": [], "openings": [],
                "space": document["scene"].get("scene_type") == "SPACE"}
        if not (0 < take["duration_s"] <= 60 and 1 <= take["fps"] <= 60 and 64 <= take["width"] <= 1920 and 64 <= take["height"] <= 1088):
            raise ValueError("size or duration out of range")
        for item in document["entities"]:
            if item["kind"] == "opening":
                take["openings"].append(item)
            elif item["kind"] in ("human", "object"):
                take["actors"].append(dict(item, human=item["kind"] == "human"))
            else:
                points = item["mesh"]["v"]
                if points:
                    take["props"].append(dict(item, low=[min(p[k] for p in points) for k in range(3)],
                                              high=[max(p[k] for p in points) for k in range(3)]))
        openings.carve(take)
        postures = {c.get("char_id"): c.get("posture") for c in document["scene"].get("characters") or [] if isinstance(c, dict)}
        for actor in take["actors"]:
            actor["posture"] = postures.get(actor["id"])
        take["authored"] = _authored_actions(storyboard, {a["id"] for a in take["actors"] if a["human"]})
        # Parts of the scene that an older node does not send.
        outdated = any(not a["human"] and "held_by" not in a for a in take["actors"])
        take["notes"] = ["узел в ComfyUI старее службы: обновите SpatialDirector и перезапустите ComfyUI"] if outdated else []
        take["photos"] = [[str(kind), str(data)] for kind, data in document.get("photos") or []][:4]
        take["tint"] = document.get("tint") is True   # a node that knows the colours of the characters asks for them
        take["decor_seed"] = int(document.get("decor_seed") or 0)
        take["shots"] = _camera_shots(storyboard, take["duration_s"])
        for shot in take["shots"]:
            shot["camera"] = cinema.words_of(shot["raw"], take, shot["start_s"], shot["end_s"])
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        raise ServiceError(f"запрос не читается: {error}") from error
    if not take["actors"]:
        raise ServiceError("в сцене нет ни одного героя: двигаться некому")
    return take


# --- language model ---------------------------------------------------------------------------------------------------
class Writer:
    """An OpenAI-compatible chat endpoint."""

    def __init__(self, url, key, model=""):
        self.url, self.key, self.model = url.rstrip("/"), key, model

    def _call(self, path, body=None, timeout=300):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as error:
            raise ServiceError(f"языковая модель ответила ошибкой {error.code}: {error.read(300).decode('utf-8', 'replace')}") from error
        except (OSError, ValueError) as error:
            raise ServiceError(f"языковая модель не отвечает: {getattr(error, 'reason', error)}") from error

    def name(self):
        if not self.model:
            try:
                self.model = self._call("/models", timeout=10)["data"][0]["id"]
            except (KeyError, IndexError, TypeError) as error:
                raise ServiceError("языковая модель не назвала себя") from error
        return self.model

    def write(self, messages, form, tokens=6000):
        body = {"model": self.name(), "messages": messages, "temperature": 0.4, "max_tokens": tokens, "stream": False,
                "response_format": {"type": "json_schema", "json_schema": {"name": "scenario", "strict": True, "schema": form}}}
        try:
            return self._call("/chat/completions", body)["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise ServiceError("языковая модель прислала пустой ответ") from error


# --- engine -----------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, program, workers):
        self.program, self.workers = str(program), workers

    def _run(self, *args):
        return subprocess.Popen([self.program, *map(str, args)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    @staticmethod
    def _finish(process):
        _, errors = process.communicate(timeout=1800)
        if process.returncode:
            raise ServiceError("движок остановился: " + errors.decode("utf-8", "replace").strip()[-400:])

    def simulate(self, folder, text, count):
        (folder / "take.txt").write_text(text)
        self._finish(self._run(folder / "take.txt", folder / "motion.txt"))
        return planner.read_motion((folder / "motion.txt").read_text(), count)

    def draw(self, folder, frames):
        """Every worker repeats the same exact simulation and draws its own part of the frames."""
        workers = max(1, min(self.workers, frames // 6))
        edges = [frames * n // workers for n in range(workers + 1)]
        jobs = [self._run(folder / "take.txt", folder / f"motion{n}.txt", folder / f"part{n}.raw", edges[n], edges[n + 1])
                for n in range(workers)]
        try:
            for job in jobs:
                self._finish(job)
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.kill()
        return [folder / f"part{n}.raw" for n in range(workers)]


# --- the set after photographs ----------------------------------------------------------------------------------------
def portrait(engine, folder, meshes, side=336):
    """Clay models side by side as one PNG in base64, each filling its own square."""
    strips = []
    for points, triangles in meshes:
        reach = max(math.sqrt(sum(v * v for v in p)) for p in points)
        mesh = {"v": [[v / reach for v in p] for p in points], "t": triangles}
        low = min(p[1] for p in mesh["v"])
        mesh["v"] = [[x, y - low, z] for x, y, z in mesh["v"]]
        middle = -low
        nobody = {"center": [0, -5, 0], "half": [0.01] * 3, "right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, 1], "human": False,
                  "mesh": {"v": [[0, -5, 0], [0.01, -5, 0], [0, -5, 0.01]], "t": [[0, 1, 2]]}}
        take = {"duration_s": 1 / 24, "fps": 24, "width": side, "height": side, "space": False,
                "props": [{"id": "model", "kind": "prop", "center": [0, middle, 0], "half": [0.6] * 3, "mesh": mesh, "solids": []}]}
        plan = {"gone": {}, "quiet": {}, "extra": [], "pieces": [], "solids": [], "actors": [
            {"id": "nobody", "moves": 0, "body": 4, "actor": nobody, "speed": 0, "thrust": 1, "ahead": 0.4, "start": 0, "rolling": False, "crash": None, "onward": False, "chase": -1,
             "fall": planner.NEVER, "gone": planner.NEVER, "carrier": -1, "turns": [], "face": (planner.NEVER, [0, 0, 0]), "reach": (planner.NEVER, [0, 0, 0]),
             "route": [], "through": [], "blows": []}],
            "shots": [{"start": 0, "end": 1, "subject": 0, "fov": 31.0, "keys": [[0, 2.0, middle + 1.5, 3.1, 0, middle, 0, 31.0]]}]}
        (folder / "take.txt").write_text(planner.take_text(take, plan))
        strips.append(b"".join(path.read_bytes() for path in engine.draw(folder, 1)))
    rows = b"".join(strip[y * side:(y + 1) * side] for y in range(side) for strip in strips)
    return base64.b64encode(sculptor.png(rows, side * len(strips), side)).decode()


def dress(engine, writer, take, store, log):
    """Model the set after the photographs of the request; without them, or when it fails, the plain primitives stay."""
    if not take["photos"]:
        return
    try:
        with tempfile.TemporaryDirectory(prefix="bloodshot-set-") as name:
            take["notes"] += sculptor.dress(take, take["photos"], take["decor_seed"], store, lambda messages, form: writer.write(messages, form, 12000),
                                            lambda meshes: portrait(engine, Path(name), meshes), log)
    except ServiceError as error:
        log(f"set: {error}")
        take["notes"].append(f"декорация по фото не получилась, стоят простые формы: {error}")


# --- one take ---------------------------------------------------------------------------------------------------------
def perform(engine, folder, take, script):
    """Simulate until nobody hits what the scenario does not want hit. Returns plan, motion and notes."""
    plan = planner.build(take, script)
    names = [a["actor"]["name"] for a in plan["actors"]]
    notes, frames = list(take["notes"]), round(take["duration_s"] * take["fps"])
    for attempt in range(6):
        motion = engine.simulate(folder, planner.take_text(take, plan), len(names))
        if len(motion["lenses"]) != max(1, frames):
            raise ServiceError("движок вернул не то число кадров")
        bumped = sorted({hit["actor"] for hit in motion["hits"] if not hit["wrecked"]})
        if not bumped or attempt == 5:
            break
        for index in bumped:
            planner.steer_clear(take, plan, index)
    for index in bumped:
        notes.append(f"{names[index]}: задевает препятствие")
    linked = planner.link_events(plan, motion, take["fps"])
    linked = planner.break_slabs(take, plan, motion) or linked
    if linked:
        motion = engine.simulate(folder, planner.take_text(take, plan), len(names))
    # The camera comes last: it frames what really happens.
    notes += cinema.place(take, plan, motion, planner.sees, planner.inside)
    motion = engine.simulate(folder, planner.take_text(take, plan), len(names))
    targets = [p["name"] for p in take["props"] + plan["extra"]] + names
    wrecks = [hit for hit in motion["hits"] if hit["wrecked"]]
    for hit in wrecks:
        notes.append(f"{names[hit['actor']]}: столкновение ({targets[hit['prop']]}), {hit['time']:.1f} с")
    done = {hit["actor"] for hit in wrecks}
    for actor, name in zip(plan["actors"], names):
        notes += [f"{name}: пробивает ({next(p['name'] for p in take['props'] if p['id'] == key)}), {plan['quiet'][key]:.1f} с"
                  for key, _ in actor["smashes"] if key in plan["quiet"]]
    missed = [a["id"] for n, a in enumerate(plan["actors"]) if a["crash"] is not None and n not in done
              or any(key not in plan["quiet"] for key, _ in a["smashes"])]
    return plan, motion, notes, missed


def make(engine, writer, take, store, log):
    dress(engine, writer, take, store, log)
    script = scenario.ready_made(take["action"])
    messages = None
    if script is None:
        form = scenario.schema([a["id"] for a in take["actors"]], [x["id"] for x in take["actors"] + take["props"]][:400], len(take["shots"]))
        messages = [{"role": "system", "content": scenario.SYSTEM}, {"role": "user", "content": scenario.user_text(take)}]
    with tempfile.TemporaryDirectory(prefix="bloodshot-") as name:
        folder, best, problem = Path(name), None, ""
        for attempt in range(LLM_TRIES if messages else 1):
            began, answer = time.time(), ""
            try:
                if messages:
                    answer = writer.write(messages, form)
                    log(f"scenario {time.time() - began:.1f} s: {answer}")
                    try:
                        script = json.loads(answer)
                    except ValueError as error:
                        raise planner.PlanError("the answer was not complete JSON; make the scenario shorter") from error
                result = perform(engine, folder, take, script)
                best = result
                if not result[3]:
                    break
                late = "; ".join(f"{key} did not reach everything it must crash into or smash within {take['duration_s']:g} s" for key in result[3])
                raise planner.PlanError(late + ". Give it a shorter route or a higher speed "
                                               "(length = speed times time, counted from its present position)")
            except planner.PlanError as error:
                problem = str(error)
                log("scenario refused: " + problem)
                if messages:
                    messages = messages[:2] + [{"role": "assistant", "content": answer},
                                               {"role": "user", "content": f"The program refused this scenario: {problem}. Send the corrected full scenario."}]
        if best is None:
            raise ServiceError("сценарий действия не получился: " + problem)
        plan, motion, notes, missed = best
        for key in missed:
            notes.append(f"{key}: не успевает сделать всё за время дубля")
        for index, actor in enumerate(plan["actors"]):
            track = motion["bodies"][index]
            down = min([actor["fall"], actor["gone"]] + [h["time"] for h in motion["hits"] if h["wrecked"] and index in
                                                         (h["actor"], h["prop"] - len(take["props"]) - len(plan["extra"]))])
            steps = track[:max(1, int(down * take["fps"]))] if down < take["duration_s"] else track
            top = max((math.dist(a[:3], b[:3]) * take["fps"] for a, b in zip(steps, steps[1:])), default=0)
            if actor["actor"]["human"] and top > WALK_LIMIT * 1.15:
                notes.append(f"{actor['actor']['name']}: бежит {top:.1f} м/с, в тексте промпта путь будет короче")
        (folder / "take.txt").write_text(planner.take_text(take, plan))
        began, frames = time.time(), len(motion["lenses"])
        parts = engine.draw(folder, frames)
        log(f"drew {frames} frames in {time.time() - began:.1f} s")
        shape = (frames, 2, take["height"], take["width"]) if take["tint"] else (frames, take["height"], take["width"])
        return pack(parts, shape, planner.camera_document(take, plan, motion), notes, list(planner.painted(take, plan)))


def _header(shape):
    text = f"{{'descr': '|u1', 'fortran_order': False, 'shape': {tuple(shape)!r}, }}"
    text += " " * ((64 - (len(text) + 11) % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode("latin1")


def pack(parts, shape, camera, notes, painted=()):
    if sum(p.stat().st_size for p in parts) != math.prod(shape):
        raise ServiceError("движок записал не все кадры")
    meta = json.dumps({"schema": RESULT_SCHEMA, "camera": camera, "notes": notes, "painted": list(painted)}, ensure_ascii=False).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        entry = zipfile.ZipInfo("frames.npy")
        entry.compress_type = zipfile.ZIP_DEFLATED
        with archive.open(entry, "w", force_zip64=True) as file:
            file.write(_header(shape))
            for part in parts:
                with part.open("rb") as source:
                    while block := source.read(1 << 22):
                        file.write(block)
        archive.writestr("meta.npy", _header((len(meta),)) + meta)
    return out.getvalue()


# --- http -------------------------------------------------------------------------------------------------------------
def handler(engine, writer, store):
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 120

        def log_message(self, form, *args):
            print(time.strftime("%H:%M:%S"), form % args, flush=True)

        def _send(self, status, data, kind="application/json"):
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": "нет такого адреса"})
            report = {"engine": os.access(engine.program, os.X_OK), "workers": engine.workers}
            try:
                report["llm"] = writer.name()
                writer._call("/models", timeout=10)
            except ServiceError as error:
                report["llm_error"] = str(error)
            report["ok"] = report["engine"] and "llm_error" not in report
            return self._send(200 if report["ok"] else 503, report)

        def do_POST(self):
            if self.path != "/previs":
                return self._send(404, {"error": "нет такого адреса"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_BODY:
                    raise ServiceError("запрос пустой или слишком большой")
                try:
                    document = json.loads(self.rfile.read(size))
                except ValueError as error:
                    raise ServiceError(f"запрос не читается: {error}") from error
                take = read_take(document)
                with busy:
                    began = time.time()
                    data = make(engine, writer, take, store, lambda text: self.log_message("%s", text))
                    self.log_message("%s", f"take of {take['duration_s']:g} s done in {time.time() - began:.1f} s, {len(data) >> 10} KiB")
            except ServiceError as error:
                self.log_message("%s", f"failed: {error}")
                return self._send(422, {"error": str(error)})
            except Exception as error:  # the service must outlive one bad take
                traceback.print_exc()
                return self._send(500, {"error": f"внутренняя ошибка службы: {type(error).__name__}: {error}"})
            return self._send(200, data, "application/octet-stream")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True, help="the built action_previs program")
    parser.add_argument("--llm", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible address, ends with /v1")
    parser.add_argument("--llm-key-env", default="STRATA_API_KEY", help="environment variable that holds the key")
    parser.add_argument("--llm-model", default="", help="model name; empty takes the first one the server lists")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--sets", type=Path, default=Path.home() / ".local/share/previs-bloodshot/sets", help="where finished sets are kept")
    args = parser.parse_args()
    if not os.access(args.engine, os.X_OK):
        parser.error(f"no program at {args.engine}")
    server = ThreadingHTTPServer((args.host, args.port), handler(
        Engine(Path(args.engine).resolve(), args.workers), Writer(args.llm, os.environ.get(args.llm_key_env, ""), args.llm_model), args.sets))
    server.daemon_threads = True
    print(f"Bloodshot service on http://{args.host}:{args.port}, {args.workers} workers", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
