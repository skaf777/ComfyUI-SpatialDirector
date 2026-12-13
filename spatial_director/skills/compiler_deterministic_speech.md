# Compiler SKILL — revision for deterministic speech assembly

Status: point revision on top of the published Compiler SKILL. It adds one
mandatory section and changes nothing else. Insert the section below as its own
top-level section, after the reference/speech rules and before the output
contract, and let it take precedence over any earlier wording about speech if
the two ever disagree.

Stage: **COMPILER** (the first write of the six-field MiniMax H3 prompt).

## What the stage receives

- The complete `RESOLVED_CINEMATIC_SCENE` once.
- The compact Semantic Fact Contract.
- `speech_assembly`: one entry per protected speech event, with its technical
  slot, event id, actor id, starting shot, start/end time and voice number.
- `speech` inside `h3_delivery_contract.speech_events`: the protected typed
  speech events.

Every value above is programme-generated. Nothing in this stage may recalculate
it, and nothing returned by the model is trusted as speech data.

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

1. Write the slot exactly as supplied, including braces:
   `{{SD:SPEECH:000001}}`. It belongs in `detailed_description`, inside the
   `[Shot N]` block named by `shot_number`. Never write it in any other field.
2. Never write a `<d>` line yourself. The slot becomes the complete canonical
   sentence, including speaker, `(Sx)`, addressee, start, end, language and the
   exact authored words.
3. A slot that starts in one shot and continues across a cut is still written
   once, in the shot where it starts. Do not duplicate it after the cut.
4. You may describe delivery, expression, gesture, posture, gaze and visible
   articulation around the slot. Do not attach a voice identifier to a listener,
   and do not say that a character who is not the speaker is speaking.
5. If you do not know where a line belongs, place its slot in the shot named by
   `shot_number`; the compiler restores a missing slot there, so an omission is
   recoverable but a misplaced one is a defect.
6. A take with `"speech_events": []` is silent. Write no dialogue tag and no
   voice identifier anywhere.

## Unchanged

Everything else in the Compiler SKILL stays as published: the six H3 fields and
their order, reference bindings, retention vocabulary, montage labels, spatial
wording, camera vocabulary, audio rules and the prohibition on inventing facts.
