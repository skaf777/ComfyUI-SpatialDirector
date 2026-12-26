"""Place Mundo's reference-view embedding on the selected H3 reference rows."""

from contextlib import nullcontext


def reference_spans(layout, references):
    segments = iter((a, b, kind) for a, b, kind in layout.segments
                    if kind in ("ref_img", "ref_audio"))
    selected = []
    for ref in references:
        kind = ref["kind"]
        if kind not in ("image", "video", "video_audio", "audio"):
            raise ValueError(f"Unsupported H3 reference kind: {kind}")
        if ref.get("mundo_role") not in ("proxy", "context", "reference"):
            raise ValueError("Every H3 reference needs a Mundo role")
        audio_t = ref.get("ref_audio_t", 0)
        if audio_t:
            segment = next(segments, None)
            if segment is None or segment[2] != "ref_audio" or segment[1] - segment[0] != 2 * audio_t:
                raise ValueError("H3 reference audio layout mismatch")
        if kind == "audio":
            continue
        frames = 1 if kind == "image" else ref["latent_t"]
        rows = frames * (ref["latent_h"] // 2) * (ref["latent_w"] // 2)
        segment = next(segments, None)
        if segment is None or segment[2] != "ref_img" or segment[1] - segment[0] != rows:
            raise ValueError("H3 reference visual layout mismatch")
        if ref.get("mundo_role") == "reference":
            if kind != "image":
                raise ValueError("Mundo subject references must be images")
            selected.append(segment[:2])
    if next(segments, None) is not None:
        raise ValueError("H3 reference layout contains unaccounted segments")
    return selected


def make_reference_patch(embedding, references, allocation_scope=nullcontext):
    if embedding.numel() != 5376:
        raise ValueError("Mundo reference_view_embedding must contain 5376 values")
    embedding = embedding.detach().reshape(-1).clone()
    references = tuple(dict(ref) for ref in references)

    def patch(args, extra):
        hidden = args["img"]
        if hidden.shape[-1] != embedding.numel():
            raise ValueError("Mundo reference embedding does not match H3 hidden size")
        spans = reference_spans(args["layout"], references)
        # This temporary is unique to block zero. Keep it outside H3's repeated
        # block allocation graph, then resume recording before running the block.
        with allocation_scope():
            updated = hidden.clone()
            value = embedding.to(device=hidden.device, dtype=hidden.dtype)
            for start, end in spans:
                updated[..., start:end, :] += value
        return extra["original_block"](dict(args, img=updated))

    return patch


def bind_reference_embedding(model, embedding, references):
    from comfy.model_prefetch import pause_malloc_graph

    options = model.model_options.get("transformer_options", {})
    replacements = options.get("patches_replace", {}).get("dit", {})
    if ("double_block", 0) in replacements:
        raise ValueError("H3 first block already has a replacement; use a clean model branch")
    clone = model.clone()
    patch = make_reference_patch(embedding, references, allocation_scope=pause_malloc_graph)
    clone.set_model_patch_replace(patch, "dit", "double_block", 0)
    return clone
