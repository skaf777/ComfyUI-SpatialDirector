import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    CONTROL_NODE,
    KEYFRAME_NODES,
    LIBRARY_NODE,
    RECOVERY_FLAG,
    ShotGallery,
    TimelinePreview,
    VISION_NODE,
} from "./spatial_director_keyframes_shared.js";

// SpatialDirector Cinematic Keyframes: the legacy four-node interface.
// The gallery and timeline components are shared with Vision Director V2 and Control V2.

function missingKeyframeNodes() {
    const registered = globalThis.LiteGraph?.registered_node_types;
    if (!registered) return [];
    if (Object.keys(registered).length < 100) return [];
    return KEYFRAME_NODES.filter((name) => !(name in registered));
}

async function recoverStaleNodeDefs() {
    const missing = missingKeyframeNodes();
    if (!missing.length) return;
    if (sessionStorage.getItem(RECOVERY_FLAG)) {
        console.warn("[SpatialDirector] node definitions still lack:", missing.join(", "));
        return;
    }
    sessionStorage.setItem(RECOVERY_FLAG, "1");
    console.warn("[SpatialDirector] this page holds stale node definitions, refreshing once:",
        missing.join(", "));
    try {
        await app.refreshComboInNodes?.();
        console.info("[SpatialDirector] node definitions refreshed after a stale page load.");
    } catch (error) {
        console.warn("[SpatialDirector] node definition refresh failed", error);
    }
}

let recovery = null;

function scheduleNodeDefCheck() {
    setTimeout(() => {
        if (recovery) return;
        recovery = recoverStaleNodeDefs();
    }, 0);
}

function refreshAfterRun(node) {
    const gallery = node?.__sdGallery;
    if (gallery) {
        // Analysis was persisted by the server; reload the descriptions.
        gallery.refresh();
    }
}

app.registerExtension({
    name: "SpatialDirector.CinematicKeyframes",
    registerCustomNodes() {
        scheduleNodeDefCheck();
    },
    async setup() {
        scheduleNodeDefCheck();
        api.addEventListener("executed", (event) => {
            const detail = event?.detail || {};
            const node = app.graph?.getNodeById?.(Number(detail.node));
            const type = node?.comfyClass || node?.type || "";
            if (type !== VISION_NODE && type !== LIBRARY_NODE) return;
            for (const candidate of app.graph?._nodes || []) refreshAfterRun(candidate);
        });
    },
    async nodeCreated(node) {
        if (node.comfyClass === LIBRARY_NODE || node.type === LIBRARY_NODE) {
            node.__sdGallery = new ShotGallery(node);
        } else if (node.comfyClass === CONTROL_NODE || node.type === CONTROL_NODE) {
            new TimelinePreview(node);
        }
    },
});
