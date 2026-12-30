"""The persistent library of artistic shot images.

The store is deliberately small and boring: one JSON manifest per gallery, one folder of
images, one folder of thumbnails, one stable UUID per card and an atomically replaced
manifest. It is the same architectural approach the H3 reference libraries use — a manifest
with permanent ids, a revision counter, a content hash and a lock around the read-modify-write
cycle — implemented here for this node pack, with no third-party code copied.

The manifest keeps a permanent ``next_card_number`` counter. Deleting ``K05`` therefore does
not make the next upload ``K05`` again; the counter is only ever raised. A manifest written
before the counter existed is migrated once from its highest surviving code.
The UI numbers photos relative to the first code of the batch. Emptying the gallery
starts a new batch, while a partial deletion preserves the numbers of the survivors.

``content_revision`` changes when the set sent to the director changes (upload, delete, card
enable/disable). ``analysis_revision`` changes only when a model analysis is stored. The cache
fingerprint uses the content revision, so saving a description never triggers another analysis.

Layout under ``ComfyUI/input`` (never inside the custom node folder, so an update of the node
pack never touches the user's images)::

    SpatialDirector/shot_libraries/<gallery_id>/manifest.json
    SpatialDirector/shot_libraries/<gallery_id>/images/<card_id>.png
    SpatialDirector/shot_libraries/<gallery_id>/thumbnails/<card_id>.jpg

Nothing in this module renders, measures or resolves a camera.

For tests and portable installs the root can be redirected with the
``SPATIALDIRECTOR_SHOT_LIBRARY_ROOT`` environment variable; otherwise it is
``<ComfyUI>/input/SpatialDirector/shot_libraries``.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import uuid
from pathlib import Path

from .contracts import LIBRARY_SCHEMA, KeyframeContractError, sha256_bytes

LIBRARY_FOLDER = ("SpatialDirector", "shot_libraries")
MANIFEST_NAME = "manifest.json"
IMAGE_FOLDER = "images"
THUMBNAIL_FOLDER = "thumbnails"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGE_BYTES = 64 * 1024 * 1024
THUMBNAIL_EDGE = 384

_LIBRARY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CODE = re.compile(r"^K(\d+)$")

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class LibraryError(KeyframeContractError):
    """The shot library cannot be read, written or trusted."""


# --- locations -------------------------------------------------------------------------------------------------------

def _comfy_root() -> Path:
    override = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
    if override:
        return Path(override)
    try:
        import folder_paths  # noqa: PLC0415 - imported lazily so the pure tests need no ComfyUI

        return Path(folder_paths.get_input_directory())
    except Exception:
        return Path(__file__).resolve().parents[3] / "input"


def storage_root() -> Path:
    root = _comfy_root()
    for part in LIBRARY_FOLDER:
        root = root / part
    return root


def check_library_name(name) -> str:
    """A library folder name that cannot escape the storage root."""
    text = str(name or "").strip()
    if not text:
        raise LibraryError("no shot library was selected")
    if not _LIBRARY_NAME.match(text) or text in (".", ".."):
        raise LibraryError(
            f"{text!r} is not a valid shot library name; use letters, digits, '_', '-' and '.'")
    return text


def library_dir(name) -> Path:
    root = storage_root()
    path = (root / check_library_name(name)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise LibraryError(f"shot library {name!r} resolves outside the storage root")
    return path


def _lock(name: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(name.lower())
        if lock is None:
            lock = _LOCKS[name.lower()] = threading.RLock()
        return lock


# --- atomic writes ---------------------------------------------------------------------------------------------------

def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


# --- manifests -------------------------------------------------------------------------------------------------------

def empty_manifest(name: str) -> dict:
    return {
        "schema": LIBRARY_SCHEMA,
        "library_id": name,
        "revision": 0,
        "content_revision": 0,
        "analysis_revision": 0,
        "next_card_number": 1,
        "batch_first_number": 1,
        "enabled": True,
        "cards": [],
    }


def list_libraries() -> list:
    """Every stored library, newest revision last. A broken manifest is still listed."""
    root = storage_root()
    if not root.is_dir():
        return []
    names = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if not entry.is_dir():
            continue
        if not _LIBRARY_NAME.match(entry.name):
            continue
        names.append(entry.name)
    return names


def library_exists(name) -> bool:
    try:
        return (library_dir(name) / MANIFEST_NAME).is_file()
    except LibraryError:
        return False


def resolve_library_name(name) -> str:
    """The stored folder name of a library id, matched case-insensitively."""
    text = str(name or "").strip()
    if not text:
        return ""
    if library_exists(text):
        return text
    for existing in list_libraries():
        if existing.casefold() == text.casefold():
            return existing
    return text


def _normalise(name: str, payload: dict) -> dict:
    """A readable manifest: stable codes, one entry per card, schema and library id in place."""
    if not isinstance(payload, dict):
        raise LibraryError(f"the manifest of {name!r} does not hold a JSON object")
    schema = payload.get("schema")
    if schema != LIBRARY_SCHEMA:
        raise LibraryError(f"the manifest of {name!r} has schema {schema!r}, expected {LIBRARY_SCHEMA}")
    cards = payload.get("cards")
    if not isinstance(cards, list):
        raise LibraryError(f"the manifest of {name!r} has no cards list")
    normalised = []
    used = set()
    for card in cards:
        if not isinstance(card, dict):
            continue
        card_id = str(card.get("card_id") or "").strip()
        image_file = str(card.get("image_file") or "").strip()
        if not card_id or not image_file:
            continue
        if Path(image_file).name != image_file:
            continue
        card = dict(card)
        card["card_id"] = card_id
        card["image_file"] = image_file
        card["description"] = str(card.get("description") or "")
        card["enabled"] = bool(card.get("enabled", True))
        card["sha256"] = str(card.get("sha256") or "")
        analysis = card.get("analysis")
        card["analysis"] = dict(analysis) if isinstance(analysis, dict) else {}
        card["analysis_status"] = str(card.get("analysis_status")
                                     or ("COMPLETE" if card["analysis"] else "PENDING"))
        card["analysis_cache_key"] = str(card.get("analysis_cache_key") or "")
        code = str(card.get("code") or "").strip().upper()
        if not _CODE.match(code) or code in used:
            code = ""
        card["code"] = code
        used.add(code)
        normalised.append(card)
    next_number = _highest_code_number(normalised)
    stored_next = payload.get("next_card_number")
    try:
        stored_next = int(stored_next)
    except (TypeError, ValueError):
        stored_next = 0
    if stored_next < next_number:
        # Migration: a manifest written before the permanent counter existed starts after
        # its highest surviving code. Once stored, the counter never goes down.
        stored_next = next_number
    for card in normalised:
        if not card["code"]:
            while True:
                candidate = "K{:02d}".format(stored_next)
                stored_next += 1
                if candidate not in used:
                    break
            card["code"] = candidate
            used.add(candidate)
    payload = dict(payload)
    payload["schema"] = LIBRARY_SCHEMA
    payload["library_id"] = str(payload.get("library_id") or name)
    payload["revision"] = int(payload.get("revision") or 0)
    payload["content_revision"] = int(payload.get("content_revision") or 0)
    payload["analysis_revision"] = int(payload.get("analysis_revision") or 0)
    payload["next_card_number"] = int(stored_next)
    payload["enabled"] = bool(payload.get("enabled", True))
    payload["cards"] = normalised
    payload["batch_first_number"] = batch_first_number(payload)
    return payload


def batch_first_number(manifest):
    cards = manifest.get("cards") or []
    if not cards:
        return manifest.get("next_card_number") or 1
    # Older manifests only recorded permanent codes.
    lowest = min((_code_number(card) for card in cards), default=1)
    first = manifest.get("batch_first_number")
    return first if type(first) is int and 0 < first <= lowest else lowest


def _highest_code_number(cards) -> int:
    """One past the highest surviving code. Used only to migrate an old manifest."""
    highest = 0
    for card in cards:
        match = _CODE.match(str(card.get("code") or ""))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def load_manifest(name) -> dict | None:
    folder = library_dir(name)
    path = folder / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LibraryError(f"the manifest of {name!r} cannot be read: {error}") from error
    return _normalise(check_library_name(name), payload)


def save_manifest(name, manifest: dict, *, bump: bool = True) -> dict:
    """Write the manifest atomically, with the revision advanced by one."""
    folder = library_dir(name)
    payload = dict(manifest)
    if bump:
        payload["revision"] = int(payload.get("revision") or 0) + 1
    payload["schema"] = LIBRARY_SCHEMA
    payload["library_id"] = str(payload.get("library_id") or check_library_name(name))
    payload = _normalise(check_library_name(name), payload)
    _write_json(folder / MANIFEST_NAME, payload)
    return payload


def create_library(name) -> dict:
    clean = check_library_name(name)
    with _lock(clean):
        existing = load_manifest(clean)
        if existing is not None:
            return existing
        folder = library_dir(clean)
        (folder / IMAGE_FOLDER).mkdir(parents=True, exist_ok=True)
        (folder / THUMBNAIL_FOLDER).mkdir(parents=True, exist_ok=True)
        return save_manifest(clean, empty_manifest(clean), bump=False)


def empty_manifest_document(name: str = "") -> dict:
    """The runtime document when no library is selected or the library is absent."""
    return {**empty_manifest(str(name or "")), "present": False}


# --- cards -----------------------------------------------------------------------------------------------------------

def card_code(card: dict) -> str:
    return str(card.get("code") or "")


def find_card(manifest, key) -> dict | None:
    """A card by its stable code (``K01``) or its stable id. Never by list position."""
    if not isinstance(manifest, dict):
        return None
    wanted = str(key or "").strip()
    if not wanted:
        return None
    for card in manifest.get("cards") or ():
        if not isinstance(card, dict):
            continue
        if wanted == str(card.get("card_id") or "") or wanted.upper() == card_code(card):
            return card
    return None


def enabled_cards(manifest) -> list:
    if not isinstance(manifest, dict):
        return []
    cards = [card for card in manifest.get("cards") or ()
             if isinstance(card, dict) and card.get("enabled", True)]
    return sorted(cards, key=lambda card: (_code_number(card), card_code(card)))


def _code_number(card: dict) -> int:
    match = _CODE.match(card_code(card))
    return int(match.group(1)) if match else 10 ** 6


def image_path(name, card: dict, *, thumbnail: bool = False) -> Path:
    folder = library_dir(name)
    raw = str(card.get("image_file") or "")
    if not raw:
        raise LibraryError("the card has no image file")
    if Path(raw).name != raw or raw in (".", ".."):
        raise LibraryError("the card image file must be a plain file name inside the library")
    root = folder / (THUMBNAIL_FOLDER if thumbnail else IMAGE_FOLDER)
    name_part = raw if not thumbnail else (Path(raw).stem + ".jpg")
    path = (root / name_part).resolve()
    if not path.is_relative_to(root.resolve()):
        raise LibraryError("the card image resolves outside the library folder")
    return path


def _decode_image(data: bytes):
    """Validate the bytes as an image and return a PIL image, or raise ``LibraryError``."""
    try:
        from PIL import Image, ImageOps  # noqa: PLC0415 - Pillow ships with ComfyUI
    except Exception:
        return None
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as error:
        raise LibraryError(f"the uploaded file is not a readable image: {error}") from error
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    return image.convert("RGB") if image.mode not in ("RGB", "RGBA") else image


def _thumbnail(image) -> bytes | None:
    if image is None:
        return None
    copy = image.copy()
    copy.thumbnail((THUMBNAIL_EDGE, THUMBNAIL_EDGE))
    buffer = io.BytesIO()
    copy.convert("RGB").save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def _extension(filename: str) -> str:
    suffix = Path(str(filename or "")).suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    if suffix not in IMAGE_EXTENSIONS:
        raise LibraryError(f"{filename!r} is not a PNG, JPEG or WebP image")
    return suffix


def add_images(name, items) -> dict:
    """Add uploaded images to a library.

    ``items`` is a list of ``{"filename", "data", "description"}`` where ``data`` is the raw
    image bytes. One entry per file; the image is validated, hashed and written before the
    manifest names it, so a crash never leaves a card pointing at a half-written file.
    """
    clean = check_library_name(name)
    entries = []
    for item in items or ():
        filename = str(item.get("filename") or "image.png")
        data = item.get("data") or b""
        if not data:
            raise LibraryError(f"{filename!r} is empty")
        if len(data) > MAX_IMAGE_BYTES:
            raise LibraryError(f"{filename!r} is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        extension = _extension(filename)
        image = _decode_image(data)
        entries.append((filename, data, extension, image, str(item.get("description") or "")))
    if not entries:
        raise LibraryError("no image was supplied")

    with _lock(clean):
        manifest = load_manifest(clean) or create_library(clean)
        folder = library_dir(clean)
        next_number = int(manifest.get("next_card_number") or 1)
        new_cards = []
        for filename, data, extension, image, description in entries:
            card_id = uuid.uuid4().hex
            image_file = card_id + extension
            _write_bytes(folder / IMAGE_FOLDER / image_file, data)
            thumbnail = _thumbnail(image)
            if thumbnail:
                _write_bytes(folder / THUMBNAIL_FOLDER / (card_id + ".jpg"), thumbnail)
            new_cards.append({
                "card_id": card_id,
                "code": "K{:02d}".format(next_number),
                "image_file": image_file,
                "description": description,
                "enabled": True,
                "sha256": sha256_bytes(data),
                "analysis": {},
                "analysis_status": "PENDING",
                "analysis_cache_key": "",
            })
            next_number += 1
        manifest["cards"] = list(manifest.get("cards") or []) + new_cards
        manifest["next_card_number"] = next_number
        manifest["content_revision"] = int(manifest.get("content_revision") or 0) + 1
        return save_manifest(clean, manifest)


def update_card(name, card_id, *, description=None, enabled=None, metadata=None) -> dict:
    clean = check_library_name(name)
    with _lock(clean):
        manifest = load_manifest(clean)
        if manifest is None:
            raise LibraryError(f"shot library {clean!r} does not exist")
        card = find_card(manifest, card_id)
        if card is None:
            raise LibraryError(f"shot library {clean!r} has no card {card_id!r}")
        content_changed = False
        if description is not None:
            card["description"] = str(description)
        if enabled is not None:
            content_changed = bool(enabled) != bool(card.get("enabled", True))
            card["enabled"] = bool(enabled)
        if metadata is not None:
            card["metadata"] = dict(metadata)
        if content_changed:
            # Enabling or disabling a card changes the set sent to the director.
            manifest["content_revision"] = int(manifest.get("content_revision") or 0) + 1
        return save_manifest(clean, manifest)


def delete_cards(name, card_ids) -> dict:
    clean = check_library_name(name)
    wanted = {str(item).strip() for item in (card_ids or ()) if str(item or "").strip()}
    with _lock(clean):
        manifest = load_manifest(clean)
        if manifest is None:
            raise LibraryError(f"shot library {clean!r} does not exist")
        keep, removed = [], []
        for card in manifest.get("cards") or ():
            if str(card.get("card_id")) in wanted or card_code(card) in wanted:
                removed.append(card)
            else:
                keep.append(card)
        manifest["cards"] = keep
        manifest["content_revision"] = int(manifest.get("content_revision") or 0) + 1
        result = save_manifest(clean, manifest)
    for card in removed:
        for thumbnail in (False, True):
            try:
                image_path(clean, card, thumbnail=thumbnail).unlink(missing_ok=True)
            except (LibraryError, OSError):
                pass
    return result


def copy_manifest_for_runtime(name, enabled=None) -> dict:
    """The manifest the nodes pass around, with ``present`` and ``enabled`` runtime flags."""
    try:
        manifest = load_manifest(name)
    except LibraryError:
        manifest = None
    if manifest is None:
        document = empty_manifest_document(name)
        document["enabled"] = False
        return document
    document = {**manifest, "present": True}
    document["enabled"] = (bool(enabled) if enabled is not None
                           else bool(manifest.get("enabled", True)))
    return document


def content_signature(manifest, enabled=None) -> dict:
    """The cache identity of the gallery content, never of its analysis results."""
    document = manifest if isinstance(manifest, dict) else {}
    cards = []
    for card in document.get("cards") or ():
        if not isinstance(card, dict):
            continue
        cards.append({
            "card_id": str(card.get("card_id") or ""),
            "code": str(card.get("code") or ""),
            "enabled": bool(card.get("enabled", True)),
            "sha256": str(card.get("sha256") or ""),
        })
    return {
        "gallery_id": str(document.get("library_id") or ""),
        "present": bool(document.get("present", False)),
        "enabled": (bool(document.get("enabled", True)) if enabled is None else bool(enabled)),
        "content_revision": int(document.get("content_revision") or 0),
        "cards": cards,
    }


def save_analysis(name, entries, *, cache_key: str = "") -> tuple[dict, list, int]:
    """Store analysis results atomically; a changed or deleted image is never overwritten.

    ``entries`` is a list of ``{"card_id", "image_sha256", "analysis", "description",
    "cache_key"}``. The current manifest is re-read under the library lock, so a card that was
    deleted or replaced while the API request was in flight keeps its current state.
    Returns ``(manifest, notes)``.
    """
    clean = check_library_name(name)
    notes = []
    with _lock(clean):
        manifest = load_manifest(clean)
        if manifest is None:
            raise LibraryError(f"shot library {clean!r} does not exist")
        by_id = {str(card.get("card_id")): card for card in manifest.get("cards") or ()
                 if isinstance(card, dict)}
        changed = 0
        for entry in entries or ():
            if not isinstance(entry, dict):
                continue
            card = by_id.get(str(entry.get("card_id") or ""))
            if card is None:
                notes.append(f"{entry.get('card_id')}: the card was removed before the analysis "
                             f"was stored")
                continue
            expected = str(entry.get("image_sha256") or "")
            if expected and str(card.get("sha256") or "") != expected:
                notes.append(f"{card.get('code')}: the image changed before the analysis was "
                             f"stored")
                continue
            analysis = entry.get("analysis")
            if not isinstance(analysis, dict):
                continue
            card["analysis"] = dict(analysis)
            card["analysis_status"] = "COMPLETE"
            card["analysis_cache_key"] = str(entry.get("cache_key") or cache_key or "")
            description = entry.get("description")
            if isinstance(description, str) and description.strip():
                card["description"] = description.strip()
            changed += 1
        if changed:
            manifest["analysis_revision"] = int(manifest.get("analysis_revision") or 0) + 1
            manifest = save_manifest(clean, manifest)
    return manifest, notes, changed


def read_manifest_json(text: str) -> tuple[dict, str]:
    """(manifest, note) of a ``SHOT_LIBRARY_JSON`` string; the note names why it is unusable."""
    if not (text or "").strip():
        return {}, "SHOT_LIBRARY_JSON is empty"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        return {}, f"SHOT_LIBRARY_JSON is not valid JSON ({error.msg})"
    if not isinstance(payload, dict):
        return {}, "SHOT_LIBRARY_JSON does not hold a JSON object"
    if payload.get("schema") != LIBRARY_SCHEMA:
        return payload, f"SHOT_LIBRARY_JSON schema is {payload.get('schema')!r}"
    if not payload.get("present", True):
        return payload, "the selected shot library is not present in the filesystem"
    if not payload.get("cards"):
        return payload, "the selected shot library has no cards"
    return payload, ""


def verify_card_file(name, card: dict) -> tuple[bool, str]:
    """(ok, reason) of the card's image on disk: it exists and still has the recorded hash."""
    try:
        path = image_path(name, card)
    except LibraryError as error:
        return False, str(error)
    if not path.is_file():
        return False, f"{path.name} is missing from the library"
    recorded = str(card.get("sha256") or "")
    if not recorded:
        return True, "no content hash recorded"
    digest = sha256_bytes(path.read_bytes())
    if digest != recorded:
        return False, f"{path.name} no longer matches its recorded sha256"
    return True, ""
