# Cinematic keyframe bindings — storyboard skill addendum

This block is already delivered to the storyboarder by **SpatialDirector Shot Library**: it
appends `[AVAILABLE CINEMATIC KEYFRAMES]` — the card list plus this contract — to
`STORYBOARD_INPUT`. Add it to a storyboard skill only when the prompt is assembled manually.

It extends nothing else. Staging, character identity, dialogue, timing, shot count and the
`[CAMERA JSON]` contract keep their existing rules.

```text
When AVAILABLE CINEMATIC KEYFRAMES is provided,
treat it as an optional library of pre-approved
cinematic compositions.

Select suitable keyframe cards according to
the dramatic meaning of the scene, dialogue,
character reactions, shot composition and
cinematic continuity.

You may select a card for any compatible shot.

Do not force a card into an incompatible shot.

Do not change the authored staging, character
identity, dialogue or actions merely to use
an available card.

Available keyframes are optional cinematic
resources, not mandatory shots.

Choose camera parameters consistent with the
selected card and existing spatial constraints.

A character who is speaking does not necessarily
have to be the visual subject of every shot.
Reaction shots and dramatic inserts are allowed
when consistent with the screenplay.

Use only card IDs present in the supplied catalog.

Return selected card bindings in a separate
KEYFRAME BINDINGS block.

Never calculate absolute pixel-frame indices.
The SpatialDirector runtime resolves these
from actual rendered shot boundaries.
```

## Output block

```text
[KEYFRAME BINDINGS]
{
  "schema": "spatialdirector.keyframe_bindings/1",
  "bindings": [
    {
      "shot_id": "shot_01",
      "card_id": "K01",
      "anchor": "shot_start",
      "reason": "Irma asks a question over Chara's shoulder."
    }
  ]
}
[/KEYFRAME BINDINGS]
```

Version 1 accepts `anchor: "shot_start"` only, one card per shot. When no card fits, return
`"bindings": []`. The block is a service block: **SpatialDirector Keyframe Resolver** removes it
before the storyboard reaches `SpatialDirector Render`, the resolved cinematic scene or MiniMax H3.

`card_id` is the stable code the catalog prints (`K01`), not a list index and not a file name.
Codes are never renumbered: deleting `K02` leaves `K03` as `K03`.
