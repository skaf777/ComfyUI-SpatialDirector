# Bloodshot service

Turns a SpatialDirector scene into an action previs: flights and chases with inertia and banking, crashes with debris, walls that break where somebody
goes through them,
people who walk, run, fall, turn and reach for things, and cameras that follow all of it. Plain untextured clay, 24 frames per second.

```
ComfyUI computer                              Bloodshot computer
SpatialDirector Bloodshot  -- scene, text -->  service.py
                                                 1. asks the language model for a short scenario (scenario.py)
                                                 2. finds free routes (planner.py)
                                                 3. simulates at 240 Hz (action_previs.blood, CPU only)
                                                 4. places the camera for what really happens (cinema.py)
                                                 5. draws
SpatialDirector Bloodshot  <-- frames, camera and motion --
```

The language model writes a scenario, never code or geometry. A scenario that cannot be performed goes back to it with
the reason, up to three times. If `ACTION` in ComfyUI already holds a scenario in the same JSON form, no model is asked.

## Set after photographs

With photos on the `photo_` inputs of the node a language model that reads pictures builds the place in clay:

1. `survey.py` - it frames the things and people of the Blocking Map in each photo; from these frames the service finds where the photo was
   taken. So everything else it points at gets a place and a size in metres.
   People it takes for each other, and west taken for east, are told apart by the geometry. Then it is asked about every long wall and
   railing of the map, one by one, with all photos at once: what stands along it.
2. `scenery.py` - stretches along walls and railings (planters, hedges, colonnades, shelves) run along their whole edge; their pieces are
   modelled once and repeated. They replace the short pieces the map has of them. The horizon is traced as silhouettes.
3. `sculptor.py` - it models the single things out of simple parts, sees its own clay next to the photos once and corrects it.
4. `openings.py` - doors and windows of the map are holes in the walls; glass becomes a frame with posts.

Furniture, vehicles and railings that the scene keeps among its characters are modelled too; while they stand they belong to the set.
Plants are smooth masses without leaves: a lump for a bush, a stem with a crown for a palm. Past some amount of detail MiniMax H3 copies the guide video
instead of the reference pictures, so the guide only says where something stands and how large it is.

People and the furniture they use stay where the map has them. Where the map and a photo differ about the surroundings the photo counts.

- 1 to 4 photos, each showing at least three things or people of the map. People in the photo help. One towards the room, one towards the view.
- INFO lists what was added, and says so when the place of a photo was not found; that photo then only gives the forms of the things.
- One set is modelled once (a few minutes) and kept in `~/.local/share/previs-bloodshot/sets`; later takes with the same photos reuse it.
  Another `DECOR SEED` models it anew.
- The language model server must accept pictures (Strata: `--vision on`). Without that the plain shapes stay and INFO says so.

## Mannequins

People have no eyes and no mouth: MiniMax H3 copies small features of a guide. Hewn planes and two greys tell the sides apart (`figure.py`): a light face with
the ledge of the brow, the nose and the chin, one dark block of hair over the crown and the nape, a chest that stands forward and a flat, darker back. The
same figure stands, sits, walks, runs and falls. Somebody who lies, kneels or leans keeps the exact figure of the Blocking Map.

People and things that move carry the colour that the prompt names for them (the palette of the clay render). The set and standing furniture stay grey, so a
figure never melts into what is behind it. The service sends a second plane with every frame that says who is seen; the node paints. An older node gets grey.

## Camera

Where nobody runs, drives, flies or falls and the storyboard gives its camera in numbers, that camera is filmed exactly: the prompt for MiniMax H3
is written for it, and a guide that shows another person or another side makes the model mix places up. INFO then says so; `ACTION` cannot change it.
In action takes the storyboard did not know where everybody ends up, so the camera is found anew:

A shot is directed in words: `subject`, `with`, `size` (and `end_size` when the camera moves in or back), `angle`, `side`, `height`, `move`. The
camera of the storyboard is translated into the same words; its coordinates are not replayed. `cinema.py` then follows
Bloodshot's own guide (`skills/bloodshot/references/camera.md`) and what works for MiniMax H3 reference videos:

- one fixed lens per shot, about 44 mm (35 mm for wide shots, wider only in rooms that are too small), no zoom;
- the distance follows from what must fill the frame and is fitted once per shot;
- one plain move per shot with a soft start and end; a standing camera does not drift;
- the camera stays out of solids, sees its subject, keeps its side of the line of action and avoids jump cuts.

Use 1344x768, the size MiniMax H3 gives a 16:9 reference video.

## Requirements

- Python 3.10 or newer, no packages.
- For sets after photographs the language model must read pictures.
- A Bloodshot checkout that builds its own examples on this computer.
- An OpenAI-compatible language model server with JSON schema output, for example Strata.
- `ffmpeg` for `check.py` only.

## Start

```bash
export STRATA_API_KEY=...            # the key of the language model server
./start.sh ~/bloodshot               # builds the engine when needed, then listens on 127.0.0.1:8765
./start.sh ~/bloodshot --host 0.0.0.0  # the same for the whole local network
```

`python3 service.py --help` lists the other options. The service has no login of its own: use `--host 0.0.0.0` only in
a private network.

## Check

```bash
curl http://127.0.0.1:8765/health
python3 check.py --out /tmp/previs   # sends samples/*.json.gz and saves the videos
```

## Limits

- Characters and rigid `OBJECT` subjects move. Everything else stands still or explodes.
- SpatialDirector describes walking up to 1.6 m/s. A faster run is correct in the previs, but shorter in the prompt text.
- Only the primitives of the scene are drawn; GLB models are not loaded.
