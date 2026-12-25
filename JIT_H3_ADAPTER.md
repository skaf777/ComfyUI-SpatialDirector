# SpatialDirector JiT H3 Adapter

Experimental H3 AV integration. It does not reproduce the Tencent JiT-World DMD sampler or establish visual identity consistency.

Connect Render `JIT_WORLD_DATA` [10] to `jit_world_data`, the Stage 1 MODEL before RefPack AutoCache to `model`, and the old Video 1 to `original_video`. Connect the adapter's `MODEL` and `JIT_VIDEO` to AutoCache `model` and `ref_video_0`; route AutoCache's MODEL to all Stage 1 consumers. Keep pictures, audio and other references connected as before. Optionally connect Render `PREVIS_FRAMES` [4] for the monitor. Set width, height and length to the same values as H3. A zero value derives them from the packet.

Start with `PREVIEW` to inspect boxes, then `ON`, LoRA strength 1, Picture gain 1 and AutoCache `previs_mode=OFF`. `PREVIEW` blocks downstream MODEL and IMAGE outputs; use ComfyUI's partial execution on this node. `OFF` returns the input MODEL and original Video 1 unchanged. `ON` replaces Video 1 with text-free contours. Picture gain above 1 enables experimental regional attention; it requires compatible streaming CUDA attention and an unambiguous H3 reference layout. The monitor labels are never part of `JIT_VIDEO`.

The adapter expects `models/JiT-World/lora.pt` with the official SHA-256. It registers scoped hooks on a model clone and removes them on eject. Existing H3Turbo/other LoRAs are not disabled; their combinations remain unverified. JiT weights currently transfer from CPU during each forward, which can add substantial latency. Full-scene VRAM and visual quality depend on resolution and have not been established by the small technical probe. If another attention patch conflicts with Picture gain, use gain 1.

Suggested prompt addition (enter manually):

> Use <Video 1> for framing, movement, timing and spatial placement. Use the assigned pictures for appearance. Keep each person in their assigned position. Do not render the colored outlines.

The current server must be restarted separately by the operator to discover newly installed Python nodes and frontend extensions.
