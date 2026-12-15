import { app } from "../../scripts/app.js";
import { ModelPicker, VISION_NODE } from "./spatial_director_keyframes_shared.js";

// SpatialDirector Vision Director (legacy) and Vision Director V2: the model picker.
// It is a convenience for the connection settings; the model can always be typed into the
// MODEL widget. The API key is sent in the POST body only and is never displayed or logged.

const NODE = VISION_NODE;

app.registerExtension({
    name: "SpatialDirector.VisionDirector",
    async nodeCreated(node) {
        if (node.comfyClass === NODE || node.type === NODE) {
            new ModelPicker(node);
        }
    },
});
