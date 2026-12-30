import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    CollapsibleSections,
    ModelPicker,
    ShotGallery,
    hideWidget,
    VISION_V2_NODE,
} from "./spatial_director_keyframes_shared.js";

// SpatialDirector Vision Director V2: embedded gallery, model picker and collapsible settings.
// The interface only edits the existing ComfyUI widgets; values and serialization are untouched.

const NODE = VISION_V2_NODE;

function bindPhotoThinking(node) {
    const provider = node.widgets?.find(w => w.name === "provider");
    const thinking = node.widgets?.find(w => w.name === "image_analysis_thinking");
    if (!provider || !thinking) return;
    const sync = () => {
        const deepseek = provider.value === "DeepSeek";
        const choices = deepseek ? ["OFF", "LOW", "HIGH", "MAX"] : ["OFF", "ON", "AUTO"];
        thinking.options.values = choices;
        if (!choices.includes(thinking.value)) {
            thinking.value = !thinking.value ? "OFF" : deepseek ? "HIGH" : "ON";
        }
    };
    const changed = provider.callback;
    provider.callback = function (...args) {
        const result = changed?.apply(this, args);
        sync();
        return result;
    };
    const configured = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configured?.apply(this, args);
        sync();
        return result;
    };
    sync();
}

function wrapApiKeyMask(node) {
    if (node.__sdApiKeyMask) return;
    node.__sdApiKeyMask = true;
    const previous = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        const result = typeof previous === "function" ? previous.apply(this, arguments) : undefined;
        if (this.flags?.collapsed) return result;
        const target = this.widgets?.find((entry) => entry.name === "api_key");
        if (!target || target.hidden || target.last_y == null) return result;
        const type = String(target.type || "");
        if (type === "converted-widget" || type.startsWith("converted-widget:")) return result;
        const height = target.height ?? 20;
        const width = this.size?.[0] || 0;
        if (width < 60 || height < 8) return result;
        const y = target.last_y;
        ctx.save();
        ctx.fillStyle = "#1b222c";
        ctx.fillRect(0, y, width, height);
        ctx.fillStyle = "#8b97a5";
        ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
        ctx.textBaseline = "middle";
        ctx.fillText("API KEY  \u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022", 12, y + height / 2);
        ctx.restore();
        return result;
    };
}

function summarizeDiagnostics(text) {
    const raw = String(text || "");
    if (raw.startsWith("PHOTO ROWS /") || raw.includes("AUTONOMOUS — STAGE 2B")) return raw;
    const match = (pattern) => {
        const found = raw.match(pattern);
        return found ? String(found[1] || "").trim() : "";
    };
    const status = match(/^Status:\s*(.+)$/m)
        || (raw.includes("Status: ERROR") ? "ERROR" : "");
    const references = match(/^Reference images:\s*(\d+)/m);
    const photographs = match(/^Cinematic keyframes:\s*(\d+)/m);
    const selected = match(/^Accepted bindings:\s*(\d+)/m);
    const lines = raw.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    const errors = lines.filter((line) => /^(Analysis error:|Error:|Status: ERROR|API error:)/i.test(line))
        .slice(0, 6);
    const warnings = lines.filter((line) => /^Note:/i.test(line)
        || /^Rejected bindings:/i.test(line)
        || /SNAPSHOT GUARD/i.test(line)
        || /excluded/i.test(line))
        .slice(0, 8);
    return [
        `Status: ${status || "not run"}`,
        `References: ${references || "0"}`,
        `Photographs: ${photographs || "0"}`,
        `Selected keyframes: ${selected || "0"}`,
        `API errors: ${errors.length ? errors.join(" | ") : "none"}`,
        `Resolver warnings: ${warnings.length ? warnings.join("\n") : "none"}`,
    ].join("\n");
}

function applyVisionV2Output(node, output) {
    if (!node) return;
    if (output?.sd_photo_plan) node.__sdGallery?.receivePhotoPlan(output.sd_photo_plan[0]);
    const text = output?.text?.[0] ?? output?.text;
    if (typeof text === "string" && node.__sdSections) {
        node.__sdSections.setDiagnostics(summarizeDiagnostics(text));
    }
    for (const candidate of app.graph?._nodes || []) {
        if (candidate.__sdGallery) candidate.__sdGallery.refresh();
    }
}

app.registerExtension({
    name: "SpatialDirector.VisionDirectorV2",
    async setup() {
        api.addEventListener("executed", (event) => {
            const detail = event?.detail || {};
            const node = app.graph?.getNodeById?.(Number(detail.node));
            const type = node?.comfyClass || node?.type || "";
            if (type !== NODE) return;
            applyVisionV2Output(node, detail.output || {});
        });
    },
    async nodeCreated(node) {
        if (node.comfyClass !== NODE && node.type !== NODE) return;
        if (node.__sdVisionV2Ready) return;
        node.__sdVisionV2Ready = true;

        const gallery = new ShotGallery(node);
        node.__sdGallery = gallery;
        hideWidget(node, "photo_choices");
        const choices = node.widgets?.find(w => w.name === "photo_choices");
        if (choices) choices.serializeValue = () => gallery.queuedChoices();
        const picker = new ModelPicker(node);
        const sections = new CollapsibleSections(node, [
            {
                id: "connection",
                title: "CONNECTION / API",
                collapsed: true,
                widgets: ["provider", "base_url", "model", "api_key"],
                extraWidgets: [{ widget: picker.widget, element: picker.root }],
            },
            {
                id: "generation",
                title: "GENERATION SETTINGS",
                collapsed: true,
                widgets: ["temperature", "top_p", "top_k", "max_tokens", "seed", "control_after_generate", "thinking", "timeout"],
            },
            {
                id: "image_analysis",
                title: "IMAGE ANALYSIS",
                collapsed: true,
                widgets: ["image_analysis_size", "image_quality", "max_request_mb", "image_analysis_thinking"],
            },
            {
                id: "diagnostics",
                title: "DIAGNOSTICS",
                collapsed: true,
                diagnostics: true,
                widgets: [],
            },
        ], { galleryWidget: gallery.widget });
        node.__sdSections = sections;
        bindPhotoThinking(node);
        sections.setDiagnostics("No execution result yet.");
        wrapApiKeyMask(node);

        setTimeout(() => {
            node.setSize?.([
                Math.max(node.size?.[0] || 420, 440),
                Math.max(node.size[1], node.computeSize()[1]),
            ]);
        }, 0);

        const previousExecuted = node.onExecuted;
        node.onExecuted = function (message, ...args) {
            const result = typeof previousExecuted === "function"
                ? previousExecuted.apply(this, [message, ...args]) : undefined;
            applyVisionV2Output(this, message || {});
            return result;
        };
    },
});
