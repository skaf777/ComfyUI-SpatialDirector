"""REST endpoints of the shot library.

The browser gallery, not the graph, owns the library: it lists, creates, uploads, edits and
deletes cards. Every endpoint resolves the library name and the card through the manifest, so a
request can never name a file path. Images are served by card id from the library folder; a path
that resolves outside it is refused.

The endpoints never touch a take, a camera or a conditioning tensor.
"""

from __future__ import annotations

import base64
import re
import sys

from . import library as store
from .contracts import LIBRARY_SCHEMA

ROUTE_PREFIX = "/spatial_director/shot_library"
VISION_PREFIX = "/spatial_director/vision"
MAX_BODY_BYTES = 96 * 1024 * 1024


def _error(message: str, status: int = 400):
    from aiohttp import web  # noqa: PLC0415

    return web.json_response({"error": str(message)}, status=status)


async def _body(request) -> dict:
    try:
        payload = await request.json()
    except Exception as error:  # aiohttp raises its own JSON errors
        raise ValueError(f"the request body is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("the request body does not hold a JSON object")
    return payload


def _manifest_response(manifest: dict):
    from aiohttp import web  # noqa: PLC0415

    return web.json_response(manifest)


# --- handlers --------------------------------------------------------------------------------------------------------

async def list_libraries(request):
    from aiohttp import web  # noqa: PLC0415

    items = []
    for name in store.list_libraries():
        try:
            manifest = store.load_manifest(name)
        except store.LibraryError as error:
            items.append({"library_id": name, "error": str(error)})
            continue
        if manifest is None:
            continue
        cards = manifest.get("cards") or []
        items.append({
            "library_id": manifest.get("library_id") or name,
            "revision": manifest.get("revision", 0),
            "cards": len(cards),
            "enabled": len([card for card in cards if card.get("enabled", True)]),
        })
    return web.json_response({"schema": LIBRARY_SCHEMA, "libraries": items})


async def get_manifest(request):
    from aiohttp import web  # noqa: PLC0415

    name = request.query.get("library", "")
    try:
        manifest = store.load_manifest(name)
    except store.LibraryError as error:
        return _error(error)
    if manifest is None:
        return _error(f"shot library {name!r} does not exist", 404)
    return web.json_response(manifest)


async def autonomous_state(request):
    from aiohttp import web
    from . import autonomous_analysis as analysis, autonomous_analysis_cache as cache, card_review

    name = request.query.get('library', '')
    try:
        manifest = store.load_manifest(name)
    except store.LibraryError as error:
        return _error(error)
    if manifest is None:
        return _error('shot library does not exist', 404)
    state = cache.read_state(name)
    if not state:
        return web.json_response({'library_id': name, 'context_hash': None, 'cards': {}})
    cards = {}
    for card in manifest.get('cards', []):
        item = state.get('cards', {}).get(card.get('card_id'), {})
        if item.get('image_sha256') != card.get('sha256'):
            continue
        status = item.get('status', 'PENDING')
        if status in ('ANALYZING', 'REPAIRING') and name not in cache.ACTIVE_LIBRARIES:
            status = 'PENDING'
        entry = {'status': status, 'reason': item.get('reason', ''), 'attempts': item.get('attempts', 0)}
        if status == 'ANALYZED':
            key = str(item.get('key') or '')
            document, reason = cache.read(key) if re.fullmatch(r'[0-9a-f]{64}', key) else (None, 'invalid cache key')
            ok, file_reason = store.verify_card_file(name, card)
            try:
                if document is None or not ok:
                    raise ValueError(reason or file_reason)
                entry['analysis'] = analysis.validate(document, state.get('characters', []), state.get('bindings', []))
            except ValueError as error:
                entry.update(status='REVIEW', reason=str(error))
        entry['key'] = item.get('key')
        source = entry.get('analysis')
        if source is None and entry['status'] in ('FAILED', 'REVIEW'):
            source = card_review.editable_document(card, item, state)
        if source is not None:
            entry['source_hash'] = cache.digest(source)
            if 'analysis' not in entry:
                entry['review_subjects'] = source.get('subjects', [])
        cards[card['card_id']] = entry
    return web.json_response({'library_id': name, 'context_hash': state.get('context_hash'),
                              'characters': state.get('characters', []), 'cards': cards,
                              'busy': name in cache.ACTIVE_LIBRARIES})


async def review_card(request):
    from aiohttp import web
    from . import card_review
    try:
        card_review.apply(await _body(request))
    except (ValueError, KeyError, TypeError, store.LibraryError) as error:
        return _error(error)
    return web.json_response({'ok': True})


async def create_library(request):
    try:
        payload = await _body(request)
        manifest = store.create_library(payload.get("library"))
    except (ValueError, store.LibraryError) as error:
        return _error(error)
    return _manifest_response(manifest)


async def add_images(request):
    try:
        payload = await _body(request)
        entries = []
        for item in payload.get("images") or ():
            if not isinstance(item, dict):
                continue
            encoded = str(item.get("data") or "")
            if not encoded:
                continue
            if len(encoded) > MAX_BODY_BYTES * 4 // 3:
                raise store.LibraryError("the uploaded image is too large")
            try:
                data = base64.b64decode(encoded, validate=True)
            except Exception as error:
                raise store.LibraryError(f"the upload is not valid base64: {error}") from error
            entries.append({"filename": item.get("filename") or "image.png",
                            "data": data,
                            "description": item.get("description") or ""})
        manifest = store.add_images(payload.get("library"), entries)
    except (ValueError, store.LibraryError) as error:
        return _error(error)
    return _manifest_response(manifest)


async def update_card(request):
    try:
        payload = await _body(request)
        manifest = store.update_card(
            payload.get("library"), payload.get("card_id"),
            description=payload.get("description"),
            enabled=payload.get("enabled"),
            metadata=payload.get("metadata"))
    except (ValueError, store.LibraryError) as error:
        return _error(error)
    return _manifest_response(manifest)


async def delete_cards(request):
    try:
        payload = await _body(request)
        manifest = store.delete_cards(payload.get("library"), payload.get("card_ids") or [])
    except (ValueError, store.LibraryError) as error:
        return _error(error)
    return _manifest_response(manifest)


async def card_image(request):
    from aiohttp import web  # noqa: PLC0415

    name = request.query.get("library", "")
    card_key = request.query.get("card", "")
    thumbnail = request.query.get("size") == "thumb"
    try:
        manifest = store.load_manifest(name)
        if manifest is None:
            return _error(f"shot library {name!r} does not exist", 404)
        card = store.find_card(manifest, card_key)
        if card is None:
            return _error(f"shot library {name!r} has no card {card_key!r}", 404)
        path = store.image_path(name, card, thumbnail=thumbnail)
        if thumbnail and not path.is_file():
            path = store.image_path(name, card)
    except store.LibraryError as error:
        return _error(error)
    if not path.is_file():
        return _error("the card image is missing from the library", 404)
    return web.FileResponse(path, headers={"Cache-Control": "no-store"})


async def vision_models(request):
    """Read the model list at a user-supplied endpoint. The API key stays in the request body."""
    from aiohttp import web  # noqa: PLC0415

    from . import vision_client  # noqa: PLC0415

    try:
        payload = await _body(request)
    except ValueError as error:
        return _error(error)
    api_key = str(payload.get("api_key") or "")
    try:
        models = vision_client.list_models(
            str(payload.get("base_url") or ""), api_key,
            int(payload.get("timeout") or 15),
            provider=str(payload.get("provider") or ""))
    except vision_client.VisionClientError as error:
        return web.json_response({
            "models": [],
            "error": vision_client.redact(error, api_key),
        }, status=502)
    return web.json_response({
        "models": models,
        "provider": str(payload.get("provider") or ""),
        "base_url": str(payload.get("base_url") or ""),
    })


# --- registration ----------------------------------------------------------------------------------------------------

def register_routes(routes=None) -> bool:
    """Attach the routes to the running PromptServer. A no-op without a server."""
    if routes is None:
        server = sys.modules.get("server")
        instance = getattr(getattr(server, "PromptServer", None), "instance", None)
        if instance is None:
            return False
        routes = instance.routes
    for method, path, handler in (
            ("get", ROUTE_PREFIX + "/libraries", list_libraries),
            ("get", ROUTE_PREFIX + "/manifest", get_manifest),
            ("get", ROUTE_PREFIX + "/autonomous_state", autonomous_state),
            ("post", ROUTE_PREFIX + "/create", create_library),
            ("post", ROUTE_PREFIX + "/add", add_images),
            ("post", ROUTE_PREFIX + "/update", update_card),
            ("post", ROUTE_PREFIX + "/review", review_card),
            ("post", ROUTE_PREFIX + "/delete", delete_cards),
            ("get", ROUTE_PREFIX + "/image", card_image),
            ("post", VISION_PREFIX + "/models", vision_models)):
        try:
            getattr(routes, method)(path)(handler)
        except RuntimeError:
            # Hot reload: the same method and path are already registered.
            pass
    return True


def dispatch(name: str):
    """A small test hook: the handler function by route name."""
    return {
        "list_libraries": list_libraries,
        "manifest": get_manifest,
        "autonomous_state": autonomous_state,
        "create": create_library,
        "add": add_images,
        "update": update_card,
        "delete": delete_cards,
        "image": card_image,
        "vision_models": vision_models,
    }.get(name)
