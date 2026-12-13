# Corrector SKILL — revision for deterministic speech assembly

Status: point revision on top of the published Corrector SKILL. It adds one
mandatory section and changes nothing else. Insert the section below as its own
top-level section, after the review rules for speech and before the output
contract, and let it take precedence over any earlier wording about speech if
the two ever disagree.

Stage: **CORRECTOR** (the review of the six-field prompt written by the
Compiler).

## What the stage receives

- The complete `RESOLVED_CINEMATIC_SCENE` once.
- The compact Semantic Fact Contract.
- `speech_assembly`: the same protected plan the Compiler received, with slot,
  event id, actor id, starting shot, start/end time and voice number.

The first answer usually already carries the expanded canonical speech block,
because the Compiler stage ran the same deterministic assembly. Treat it as
protected data that belongs to the contract, not as prose to improve.

## Mandatory section (verbatim)

DETERMINISTIC SPEECH ASSEMBLY

Speech events are protected programmatic data.

Do not generate or modify dialogue tags,
speaker bindings, voice IDs, dialogue wording,
speech language or speech timing.

Use the supplied speech slot exactly once
inside its assigned shot.

Describe the authored delivery, expression,
gesture and visual performance separately.

Do not infer the speaker from the visible cast.

Do not assign speech to listeners.

The programmatic compiler expands speech slots
into the final MiniMax H3 syntax.

Internal placeholders are not part of the final
MiniMax H3 prompt.

## Practical rules of this revision

1. If the previous answer already contains a canonical sentence of the form
   `At MM:SS.mmm, <Subject N> Name (<Picture P>), (Sx), begins speaking … <d>[Language] …</d>`,
   keep it byte for byte. Do not rewrite it, do not shorten it, do not repeat it.
2. If a technical slot `{{SD:SPEECH:000001}}` is still present, keep it exactly
   once in its assigned shot. The compiler expands it.
3. Never write a `<d>` line yourself, and never correct the words inside one.
4. Review delivery, expression, gesture, posture, gaze, lighting and atmosphere
   as before. Never move speech to another character, never add a voice
   identifier for a listener.
5. The corrector never re-orders shots, never re-times a cut and never moves a
   line to a different shot.
6. A take with `"speech_events": []` is silent. Report any dialogue tag or voice
   identifier as an error instead of editing it into shape.

## Unchanged

Everything else in the Corrector SKILL stays as published: the six H3 fields and
their order, the reference and retention checks, the montage checks, the spatial
review and the prohibition on inventing or rewriting scene facts.
