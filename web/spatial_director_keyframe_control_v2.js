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
    hideWidget,
    make,
    readJSON,
    setWidgetValue,
    widgetValue,
} from "./spatial_director_keyframes_shared.js";

// SpatialDirector Keyframe Control V2: real backend timeline preview and diagnostics.
// The selector edits a workflow input. Timing and the last attached photos come from the backend.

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

class PhotoReplacement {
    constructor(node, preview) {
        this.node = node;
        this.preview = preview;
        const label = make("label", `display:flex;align-items:center;gap:4px;font:${SMALL};color:${COLOR}`, "PHOTO");
        this.select = make("select", preview.toggleButton.style.cssText + ";min-width:58px");
        this.select.title = "Replace the photo at the selected key";
        this.select.disabled = true;
        this.select.addEventListener("change", () => this.selectPhoto(this.select.value));
        label.append(this.select);
        preview.controls.append(label);
        preview.onGuideSelected = guide => {
            this.select.disabled = !guide || !this.editor || (this.managed() && !this.owner());
            this.select.value = guide?.card_id || "";
        };
        preview.onKeyNavigation = guide => {
            const gallery = this.owner();
            const index = preview.timeline?.guides.indexOf(guide) ?? -1;
            if (gallery && index >= 0 && gallery.targetSlot !== index) {
                gallery.targetSlot = index;
                gallery.renderDetail();
            }
        };
        hideWidget(node, "photo_overrides");
    }

    cacheFile() {
        const graph = this.node.graph;
        if (!graph?.id || this.node.id == null || this.node.id === -1) return null;
        return "spatialdirector/keyframe_previews/" + encodeURIComponent(graph.id) + "_" +
            encodeURIComponent(this.node.id) + ".json";
    }

    async restore() {
        const file = this.cacheFile();
        if (!file || this.document) return;
        try {
            const response = await api.getUserData(file);
            if (!response.ok) return;
            const saved = await response.json();
            if (file === this.cacheFile() && !this.document && saved?.document?.guides && saved?.editor?.cards)
                this.receive(saved.document, saved.editor, true);
        } catch { /* The next execution also supplies the preview. */ }
    }

    receive(document, editor, restored = false) {
        if (document === this.document && editor === this.editor) return;
        const time = editor?.scope && this.editor?.scope === editor.scope ? this.preview.previewTime : null;
        this.document = document;
        this.editor = editor;
        this.select.replaceChildren(...(editor?.cards || []).map(c => new Option(c.code, c.id)));
        const file = this.cacheFile();
        if (!restored && file) {
            const persist = () => api.storeUserData(file, editor ? {document, editor} : {});
            this.saving = (this.saving || Promise.resolve()).then(persist).catch(() => {});
        }
        this.render(time);
        if (restored) this.preview.header.textContent += " · last run";
    }

    choices() {
        if (this.managed()) return this.owner()?.choices() || {};
        const saved = readJSON(widgetValue(this.node, "photo_overrides"));
        return saved?.scope === this.editor?.scope ? saved?.choices || {} : {};
    }

    linkedGallery() {
        const index = this.node.inputs?.findIndex(input => input.name === "keyframe_data");
        let source = index >= 0 ? this.node.getInputNode?.(index) : null;
        const seen = new Set();
        while (source && !seen.has(source)) {
            seen.add(source);
            if (source.type === "Reroute") source = source.getInputNode?.(0);
            else if (source.type === "GetNode") source = source.findSetter?.(source.graph)?.getInputNode?.(0);
            else break;
        }
        return source?.__sdGallery || null;
    }

    managed() {
        return this.editor?.source === "director" || Boolean(this.linkedGallery()?.photoPlan);
    }

    owner() {
        const gallery = this.linkedGallery();
        const plan = gallery?.photoPlan;
        if (!plan || !this.editor) return null;
        const scope = this.editor.source === "director" ? plan.scope : plan.legacy_scope;
        return scope === this.editor.scope ? gallery : null;
    }

    render(time) {
        const {document, editor, preview} = this;
        if (!editor || (this.managed() && !this.owner())) {
            preview.applyTimeline(document);
            this.select.disabled = true;
            return;
        }
        const cards = new Map(editor.cards.map(c => [c.id, c]));
        const choices = this.choices();
        let pending = false;
        const guides = document.guides.map((guide, index) => {
            const id = choices[index]?.id || editor.originals[index];
            const card = cards.get(id);
            if (!card || guide.card_id === id) return guide;
            pending = true;
            return {...guide, card_id:id, code:card.code, card_key:card.code, sha256:card.sha256,
                description:"", reason:"Photo change pending the next Run."};
        });
        preview.applyTimeline({...document, guides});
        if (pending) preview.header.textContent += " · photo change pending Run";
        if (time != null) { preview.pinned = true; preview.showTime(time); }
    }

    selectPhoto(id) {
        const {editor, preview, node} = this;
        const guide = preview.currentGuide;
        const card = editor?.cards.find(c => c.id === id);
        if (!guide || !card) return;
        const index = preview.timeline.guides.indexOf(guide);
        if (index < 0) return;
        if (this.managed()) {
            this.owner()?.choosePhoto(index, id);
            return;
        }
        const choices = {...this.choices()};
        if (card.id === editor.originals[index]) delete choices[index];
        else choices[index] = {id:card.id, sha256:card.sha256};
        node.graph?.beforeChange?.(node);
        setWidgetValue(node, "photo_overrides", Object.keys(choices).length
            ? JSON.stringify({scope:editor.scope, choices}) : "");
        node.graph?.afterChange?.(node);
        this.render(preview.previewTime);
    }
}

function applyControlV2Output(node, output) {
    if (!node) return;
    const timelineDocument = output?.sd_keyframe_timeline?.[0];
    if (timelineDocument && node.__sdPhotoReplacement) {
        node.__sdPhotoReplacement.receive(timelineDocument, output?.sd_photo_editor?.[0]);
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
                if (!node.__sdPhotoReplacement?.document) node.__sdTimelinePreview?.clear("Waiting for the Keyframe Control result\u2026");
            }
        });
        api.addEventListener("executing", (event) => {
            const detail = event?.detail || {};
            if (detail.node == null) return;
            const node = app.graph?.getNodeById?.(Number(detail.node));
            if (!isControlV2(node)) return;
            node.__sdControlDiagnostics?.setText("Executing\u2026");
        });
    },
    async nodeCreated(node) {
        if (!isControlV2(node)) return;
        if (node.__sdControlV2Ready) return;
        node.__sdControlV2Ready = true;
        node.__sdTimelinePreview = new TimelinePreview(node, { source: "execution" });
        node.__sdPhotoReplacement = new PhotoReplacement(node, node.__sdTimelinePreview);
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            setTimeout(() => this.__sdPhotoReplacement.restore(), 0);
            return result;
        };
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
