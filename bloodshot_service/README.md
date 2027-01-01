# Bloodshot service

Turns a SpatialDirector scene into an action previs: flights and chases with inertia and banking, crashes with debris, walls that break where somebody
goes through them,
people who walk, run, fall, turn and reach for things, and cameras that follow all of it. Plain untextured clay, 24 frames per second.

```
ComfyUI computer                              Bloodshot computer
SpatialDirector Bloodshot  -- scene, text -->  service.py
                                                 1. asks the language model for a short scenario (scenario.py)
                                                 2. finds free routes and places cameras (planner.py)
                                                 3. simulates at 240 Hz and draws (action_previs.blood, CPU only)
SpatialDirector Bloodshot  <-- frames, camera and motion --
```

The language model writes a scenario, never code or geometry. A scenario that cannot be performed goes back to it with
the reason, up to three times. If `ACTION` in ComfyUI already holds a scenario in the same JSON form, no model is asked.

## Requirements

- Python 3.10 or newer, no packages.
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
