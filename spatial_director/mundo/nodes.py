from comfy_api.latest import io
from . import pipeline, previs, weights

MUNDO = io.Custom("MUNDO_DATA")


class SpatialDirectorMundoPrevis(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorMundoPrevis",
            display_name="SpatialDirector Mundo Previs",
            category="SpatialDirector/Mundo",
            inputs=[
                io.String.Input("scene_json", display_name="SCENE_JSON", force_input=True),
                io.Custom("SPATIALDIRECTOR_JIT_WORLD_DATA").Input(
                    "jit_world_data", display_name="JIT_WORLD_DATA"
                ),
                io.Int.Input(
                    "shot_index", display_name="Start at shot", default=0, min=0,
                    tooltip="0 uses the full scene timeline. Later starting shots include all remaining shots."
                ),
            ],
            outputs=[io.Image.Output(display_name="Mundo Previs"), MUNDO.Output(display_name="MUNDO_DATA")],
        )

    @classmethod
    def execute(cls, scene_json, jit_world_data, shot_index=0):
        return io.NodeOutput(*previs.render_shot(scene_json, jit_world_data, shot_index))


class MundoH3Ref2VA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = weights.files() or [weights.DEFAULT_FILE]
        return io.Schema(
            node_id="MundoH3Ref2VA",
            display_name="Mundo H3 Ref2VA",
            is_deprecated=True,
            category="SpatialDirector/Mundo",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Image.Input("previs", display_name="Mundo Previs"),
                MUNDO.Input("mundo_data"),
                io.String.Input("prompt", multiline=True),
                io.Combo.Input("lora", options=options),
                io.Boolean.Input(
                    "enabled", default=True, tooltip="Apply the Mundo LoRA and its subject embedding."
                ),
                io.Autogrow.Input(
                    "pictures",
                    optional=True,
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("picture", optional=True),
                        [f"picture_{i}" for i in range(1, 10)],
                        min=9,
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(),
                io.Conditioning.Output(),
                io.Latent.Output(),
                io.Sampler.Output(),
                io.Sigmas.Output(),
            ],
        )

    @classmethod
    def execute(cls, model, clip, vae, previs, mundo_data, prompt, lora, enabled=True, pictures=None):
        return io.NodeOutput(*pipeline.prepare(model, clip, vae, previs, mundo_data, prompt,
                                               pictures or {}, lora, float(enabled)))
