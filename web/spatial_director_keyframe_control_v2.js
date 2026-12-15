import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    BORDER,
    COLOR,
    CONTROL_V2_NODE,
    FONT,
    MUTED,
    PANEL,
    SMALL,
    TimelinePreview,
    make,
} from "./spatial_director_keyframes_shared.js";

// SpatialDirector Keyframe Control V2: real backend timeline preview and diagnostics.
// The preview never reads STRING widgets as a fallback, never scans neighbouring nodes and
// never calls a model. It reads the sd_keyframe_timeline UI result of this node's execution.

const NODE = CONTROL_V2_NODE;

class ControlDiagnostics {
    constructor(node) {
        this.node = node;
        this.collapsed = true;
        this.root = this.build();
        this.widget = node.addDOMWidget("sd_control_diagnostics", "SD_CONTROL_DIAGNOSTICS", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.updateSize();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "width:100%", "box-sizing:border-box",
            `color:${COLOR}`, `font:${FONT}`, "overflow:hidden",
        ].join(";"));
        this.button = make("button", [
            "display:flex", "align-items:center", "gap:6px", "width:100%", "text-align:left",
            `font:${SMALL}`, "font-weight:700", `color:${COLOR}`, `background:${PANEL}`,
            `border:1px solid ${BORDER}`, "border-radius:5px", "padding:4px 8px",
            "cursor:pointer", "flex:0 0 auto",
        ].join(";"), "\u25b8 DIAGNOSTICS");
        this.button.type = "button";
        this.button.addEventListener("click", (event) => {
            event.preventDefault();
            this.toggle();
        });
        this.content = make("div", [
            "display:none", "padding:5px 8px", `font:${SMALL}`, `color:${COLOR}`,
            "white-space:pre-wrap", "word-break:break-word", "overflow-y:auto",
            "max-height:130px", "box-sizing:border-box", "flex:1 1 auto",
        ].join(";"), "No execution result yet.");
        this.root.append(this.button, this.content);
        return this.root;
    }

    updateSize() {
        const height = this.collapsed ? 28 : 150;
        this.root.style.setProperty("--comfy-widget-min-height", `${height}px`);
        this.widget.computeLayoutSize = () => ({ minHeight: height, minWidth: 320 });
    }

    toggle() {
        const before = this.node.computeSize ? this.node.computeSize() : [0, 0];
        this.collapsed = !this.collapsed;
        this.button.textContent = `${this.collapsed ? "\u25b8" : "\u25be"} DIAGNOSTICS`;
        this.content.style.display = this.collapsed ? "none" : "flex";
        this.updateSize();
        const after = this.node.computeSize ? this.node.computeSize() : [0, 0];
        const width = this.node.size?.[0] || after[0] || 420;
        const height = Math.max(180, (this.node.size?.[1] || after[1] || 280)
            + ((after[1] || 0) - (before[1] || 0)));
        this.node.setSize?.([width, height]);
        this.node.setDirtyCanvas?.(true, true);
    }

    setText(text) {
        this.content.textContent = String(text || "No execution result yet.");
    }
}

function applyControlV2Output(node, output) {
    if (!node) return;
    const timelineDocument = output?.sd_keyframe_timeline?.[0];
    if (timelineDocument && node.__sdTimelinePreview) {
        node.__sdTimelinePreview.applyTimeline(timelineDocument);
    }
    const text = output?.text?.[0];
    if (typeof text === "string" && node.__sdControlDiagnostics) {
        node.__sdControlDiagnostics.setText(text);
    }
}

function isControlV2(node) {
    const type = node?.comfyClass || node?.type || "";
    return type === NODE;
}

app.registerExtension({
    name: "SpatialDirector.KeyframeControlV2",
    async setup() {
        api.addEventListener("executed", (event) => {
            const detail = event?.detail || {};
            const node = app.graph?.getNodeById?.(Number(detail.node));
            if (!isControlV2(node)) return;
            applyControlV2Output(node, detail.output || {});
        });
        api.addEventListener("execution_start", () => {
            for (const node of app.graph?._nodes || []) {
                if (!isControlV2(node)) continue;
                node.__sdTimelinePreview?.clear("Waiting for the Keyframe Control result\u2026");
                node.__sdControlDiagnostics?.setText("Executing\u2026");
            }
        });
        api.addEventListener("executing", (event) => {
            const detail = event?.detail || {};
            if (detail.node == null) return;
            const node = app.graph?.getNodeById?.(Number(detail.node));
            if (!isControlV2(node)) return;
            node.__sdTimelinePreview?.clear("Executing\u2026");
        });
    },
    async nodeCreated(node) {
        if (!isControlV2(node)) return;
        if (node.__sdControlV2Ready) return;
        node.__sdControlV2Ready = true;
        node.__sdTimelinePreview = new TimelinePreview(node, { source: "execution" });
        node.__sdControlDiagnostics = new ControlDiagnostics(node);
        setTimeout(() => {
            node.setSize?.([
                Math.max(node.size?.[0] || 380, 420),
                Math.max(node.size?.[1] || 280, 430),
            ]);
        }, 0);

        const previousExecuted = node.onExecuted;
        node.onExecuted = function (message, ...args) {
            const result = typeof previousExecuted === "function"
                ? previousExecuted.apply(this, [message, ...args]) : undefined;
            applyControlV2Output(this, message || {});
            return result;
        };
    },
});
