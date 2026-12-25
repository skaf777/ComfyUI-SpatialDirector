import { api } from "../../scripts/api.js";

// Shared interface components of SpatialDirector Cinematic Keyframes.
// Everything here is interface only: the nodes store the gallery, call the model and attach
// guides on the server. No component measures, re-times or invents a take value.

export const LIBRARY_NODE = "SpatialDirectorShotLibrary";
export const CONTROL_NODE = "SpatialDirectorCinematicKeyframeControl";
export const RESOLVER_NODE = "SpatialDirectorKeyframeResolver";
export const VISION_NODE = "SpatialDirectorVisionDirector";
export const VISION_V2_NODE = "SpatialDirectorVisionDirectorV2";
export const CONTROL_V2_NODE = "SpatialDirectorKeyframeControlV2";
export const KEYFRAME_NODES = [
    LIBRARY_NODE, RESOLVER_NODE, CONTROL_NODE, VISION_NODE,
    VISION_V2_NODE, CONTROL_V2_NODE,
];
export const RECOVERY_FLAG = "SpatialDirector.KeyframeNodes.recovered";
export const ROUTE = "/spatial_director/shot_library";
export const MODELS_ROUTE = "/spatial_director/vision/models";

export const FONT = "12px ui-sans-serif, system-ui, sans-serif";
export const SMALL = "11px ui-sans-serif, system-ui, sans-serif";
export const COLOR = "#dbe3ec";
export const MUTED = "#8b97a5";
export const PANEL = "#161b22";
export const BORDER = "#2c3642";
export const ON_GREEN = "#1f6f3f";
export const OFF_RED = "#7a2f2f";
const AUTONOMOUS_COLORS = { PENDING: MUTED, ANALYZING: "#e4ca58", REPAIRING: "#ed9f4d",
    ANALYZED: "#5fd18a", FAILED: "#e07a72", REVIEW: "#bd8be8" };

function contextSignature(node) {
    const visited = new Set();
    const collect = (current) => {
        if (!current || visited.has(current.id)) return null;
        visited.add(current.id);
        const values = (current.widgets || []).filter((entry) => entry.name !== "api_key" && entry.name !== "shot_gallery")
            .map((entry) => [entry.name, entry.value]);
        const links = (current.inputs || []).filter((input) => input.name !== "api_key").map((input) => {
            const link = current.graph?.links?.[input.link];
            return link ? [input.name, link.origin_slot, collect(current.graph.getNodeById(link.origin_id))] : null;
        });
        return [current.comfyClass || current.type, values, links];
    };
    const text = JSON.stringify(collect(node));
    let hash = 2166136261;
    for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
    return (hash >>> 0).toString(16);
}

export function make(tag, css, text) {
    const element = document.createElement(tag);
    if (css) element.style.cssText = css;
    if (text != null) element.textContent = text;
    return element;
}

export function widget(node, name) {
    return node.widgets?.find((entry) => entry.name === name);
}

export function widgetValue(node, name) {
    const target = widget(node, name);
    return target ? target.value : "";
}

export function setWidgetValue(node, name, value) {
    const target = widget(node, name);
    if (!target) return;
    target.value = value;
    target.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

export function hideWidget(node, name) {
    const target = widget(node, name);
    if (!target) return;
    target.hidden = true;
    target.computeSize = () => [0, -4];
}

export function readJSON(text) {
    if (!text || typeof text !== "string") return null;
    try {
        return JSON.parse(text);
    } catch (error) {
        return null;
    }
}

export function newGalleryId() {
    const raw = globalThis.crypto?.randomUUID?.()
        || `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
    return "g" + raw.replace(/[^a-zA-Z0-9]/g, "");
}

export function ensureGalleryId(node) {
    const target = widget(node, "library");
    if (!target) return "";
    if (!String(target.value || "").trim()) {
        target.value = newGalleryId();
        node.setDirtyCanvas?.(true, true);
    }
    return String(target.value).trim();
}

export async function call(path, options) {
    const response = await api.fetchApi(ROUTE + path, options);
    let payload = null;
    try {
        payload = await response.json();
    } catch (error) {
        payload = null;
    }
    if (!response.ok) {
        const error = new Error(payload?.error || `request failed (${response.status})`);
        error.status = response.status;
        throw error;
    }
    return payload;
}

export function postJSON(path, body) {
    return call(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
    });
}

export function thumbnail(library, cardKey, options = {}) {
    const width = options.width || "100%";
    const height = options.height || "100%";
    const wrapper = make("div", `width:${width};height:${height};flex:0 0 auto;background:#0e1217;`
        + `border:1px solid ${BORDER};border-radius:6px;overflow:hidden;display:flex;`
        + "align-items:center;justify-content:center");
    if (!library || !cardKey) {
        wrapper.textContent = "no image";
        wrapper.style.cssText += `color:${MUTED};font:${SMALL};`;
        return wrapper;
    }
    const query = new URLSearchParams({ library: library || "", card: cardKey || "", size: "thumb" });
    const image = document.createElement("img");
    image.src = api.apiURL(`${ROUTE}/image?${query.toString()}`);
    image.loading = "lazy";
    image.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;display:block";
    image.addEventListener("error", () => {
        image.remove();
        wrapper.textContent = cardKey;
        wrapper.style.cssText += `color:${MUTED};font:${SMALL};`;
    });
    wrapper.appendChild(image);
    return wrapper;
}

export function isConvertedWidget(node, target) {
    if (!target) return false;
    const type = String(target.type || "");
    if (type === "converted-widget" || type.startsWith("converted-widget")) return true;
    return Boolean((node.inputs || []).some((input) => input?.widget === target));
}

// --- the gallery -----------------------------------------------------------------------------------------------------

export class ShotGallery {
    constructor(node) {
        this.node = node;
        this.manifest = null;
        this.autonomousState = null;
        this.directorBindings = [];
        this.directorSignature = "";
        this.onDirectorEvent = (event) => {
            if (event.detail?.library_id !== widgetValue(this.node, "library")
                || String(event.detail?.node_id) !== String(this.node.id)) return;
            this.directorBindings = event.detail.bindings || [];
            this.directorSignature = contextSignature(this.node);
            this.render();
        };
        api.addEventListener("spatialdirector-autonomous-director", this.onDirectorEvent);
        this.contextVerified = false;
        this.busy = false;
        this.selectedId = "";
        this.onAutonomousEvent = (event) => {
            if (event.detail?.library_id !== widgetValue(this.node, "library")
                || String(event.detail?.node_id) !== String(this.node.id)) return;
            if (event.detail.phase === "START") {
                try { localStorage.setItem(`sd-autonomous:${event.detail.library_id}:${event.detail.context_hash}`, contextSignature(this.node)); } catch (_) {}
                this.contextChanged = false;
            }
            clearTimeout(this.eventTimer);
            this.eventTimer = setTimeout(() => this.refreshAutonomous(), 100);
        };
        api.addEventListener("spatialdirector-autonomous-analysis", this.onAutonomousEvent);
        this.contextTimer = setInterval(() => {
            if (!this.node.graph) return;
            if (this.directorBindings.length && this.directorSignature !== contextSignature(this.node)) {
                this.directorBindings = [];
                this.render();
            }
            if (this.verifiedSignature && this.verifiedSignature !== contextSignature(this.node) && !this.contextChanged) {
                this.contextVerified = false;
                this.contextChanged = true;
                this.render();
            }
        }, 1500);
        const previousRemoval = node.onRemoved;
        node.onRemoved = (...args) => {
            clearInterval(this.contextTimer);
            clearTimeout(this.eventTimer);
            api.removeEventListener("spatialdirector-autonomous-analysis", this.onAutonomousEvent);
            api.removeEventListener("spatialdirector-autonomous-director", this.onDirectorEvent);
            return previousRemoval?.apply(node, args);
        };
        ensureGalleryId(node);
        this.root = this.build();
        this.widget = node.addDOMWidget("shot_gallery", "SHOT_GALLERY", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: 320, minWidth: 380 });
        setTimeout(() => {
            hideWidget(node, "library");
            hideWidget(node, "enabled");
            if (node.comfyClass === VISION_V2_NODE || node.type === VISION_V2_NODE) hideWidget(node, "autonomous");
            ensureGalleryId(node);
            node.setSize?.([Math.max(node.size?.[0] || 380, 420),
                Math.max(node.size?.[1] || 520, 660)]);
            this.refresh();
        }, 0);
        this.refresh();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:6px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:8px", `color:${COLOR}`, `font:${FONT}`,
            "overflow:hidden",
        ].join(";"));
        root.style.setProperty("--comfy-widget-min-height", "320px");

        const bar = make("div", "display:flex;gap:6px;align-items:center;flex:0 0 auto");
        this.toggle = this.button("CINEMATIC KEYFRAMES: ON", () => this.toggleSwitch(),
            "The single shared switch. OFF excludes the gallery from directing but keeps the "
            + "photographs and their stored descriptions.");
        this.toggle.style.fontWeight = "700";
        const addButton = this.button("ADD IMAGES", () => this.pickFiles());
        const reloadButton = this.button("\u21bb", () => this.refresh(), "Reload the gallery");
        bar.append(this.toggle);
        if (this.node.comfyClass === VISION_V2_NODE || this.node.type === VISION_V2_NODE) {
            this.autonomousToggle = this.button("AUTONOMOUS: OFF", () => {
                setWidgetValue(this.node, "autonomous", !Boolean(widgetValue(this.node, "autonomous")));
                this.syncSwitch();
                this.refreshAutonomous();
            });
            this.autonomousToggle.style.fontWeight = "700";
            bar.append(this.autonomousToggle);
        }
        bar.append(addButton, reloadButton);

        this.fileInput = document.createElement("input");
        this.fileInput.type = "file";
        this.fileInput.accept = "image/png,image/jpeg,image/webp";
        this.fileInput.multiple = true;
        this.fileInput.style.display = "none";
        this.fileInput.addEventListener("change", () => this.upload(this.fileInput.files));

        this.status = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.grid = make("div", [
            "flex:1 1 auto", "overflow-y:auto", "display:grid",
            "grid-template-columns:repeat(auto-fill,minmax(88px,1fr))", "gap:7px",
            "align-content:start", "padding-right:2px", "min-height:140px",
        ].join(";"));
        this.detail = make("div", [
            "flex:0 0 auto", "min-height:52px", "max-height:126px", "overflow-y:auto",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:6px",
            "padding:6px 8px", `font:${SMALL}`, `color:${COLOR}`, "white-space:pre-wrap",
            "word-break:break-word",
        ].join(";"), "Select a photograph to read its analysis.");

        root.append(bar, this.status, this.grid, this.detail, this.fileInput);
        this.bindDrop(root);
        return root;
    }

    bindDrop(element) {
        const mark = (active) => {
            element.style.outline = active ? "2px dashed #4ea1ff" : "none";
            element.style.outlineOffset = "-6px";
        };
        element.addEventListener("dragenter", (event) => {
            event.preventDefault();
            mark(true);
        });
        element.addEventListener("dragover", (event) => {
            event.preventDefault();
            if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
            mark(true);
        });
        element.addEventListener("dragleave", (event) => {
            if (event.target === element) mark(false);
        });
        element.addEventListener("drop", (event) => {
            event.preventDefault();
            mark(false);
            this.upload(event.dataTransfer?.files);
        });
    }

    button(label, onClick, title) {
        const element = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:4px 8px", "cursor:pointer", "flex:0 0 auto",
        ].join(";"), label);
        if (title) element.title = title;
        element.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            onClick();
        });
        return element;
    }

    syncSwitch() {
        const on = Boolean(widgetValue(this.node, "enabled"));
        this.toggle.textContent = `CINEMATIC KEYFRAMES: ${on ? "ON" : "OFF"}`;
        this.toggle.style.background = on ? ON_GREEN : OFF_RED;
        this.toggle.style.borderColor = on ? "#3fbf74" : "#c45a5a";
        if (this.autonomousToggle) {
            const autonomous = Boolean(widgetValue(this.node, "autonomous"));
            this.autonomousToggle.textContent = `AUTONOMOUS: ${autonomous ? "ON" : "OFF"}`;
            this.autonomousToggle.style.background = autonomous ? ON_GREEN : OFF_RED;
            this.autonomousToggle.style.borderColor = autonomous ? "#3fbf74" : "#c45a5a";
        }
        return on;
    }

    toggleSwitch() {
        setWidgetValue(this.node, "enabled", !Boolean(widgetValue(this.node, "enabled")));
        this.syncSwitch();
    }

    setStatus(text, isError) {
        this.status.textContent = text || "";
        this.status.style.color = isError ? "#e07a72" : MUTED;
    }

    async refresh() {
        ensureGalleryId(this.node);
        this.syncSwitch();
        const name = widgetValue(this.node, "library");
        try {
            if (!name) {
                this.manifest = null;
                this.render();
                return;
            }
            let manifest = null;
            try {
                manifest = await call(`/manifest?library=${encodeURIComponent(name)}`);
            } catch (error) {
                if (error.status !== 404) throw error;
                manifest = await postJSON("/create", { library: name });
            }
            this.manifest = manifest;
            await this.refreshAutonomous(false);
            if (this.selectedId && !(manifest.cards || []).some((card) => card.card_id === this.selectedId)) {
                this.selectedId = "";
            }
            this.render();
        } catch (error) {
            this.manifest = null;
            this.render();
            this.setStatus(String(error.message || error), true);
        }
    }

    async refreshAutonomous(render = true) {
        if (!this.autonomousToggle || !Boolean(widgetValue(this.node, "autonomous"))) {
            this.autonomousState = null;
        } else {
            const name = widgetValue(this.node, "library");
            try {
                this.autonomousState = await call(`/autonomous_state?library=${encodeURIComponent(name)}`);
                const key = `sd-autonomous:${name}:${this.autonomousState?.context_hash}`;
                let saved = null;
                try { saved = localStorage.getItem(key); } catch (_) {}
                this.verifiedSignature = saved || this.verifiedSignature || contextSignature(this.node);
                this.contextVerified = Boolean(saved && saved === contextSignature(this.node));
                if (saved && !this.contextVerified) this.contextChanged = true;
            } catch (_) {
                this.autonomousState = null;
            }
        }
        if (render) this.render();
    }

    cardStatus(card) {
        if (!this.autonomousToggle || !Boolean(widgetValue(this.node, "autonomous"))) {
            return String(card.analysis_status || "PENDING");
        }
        const entry = this.autonomousState?.cards?.[card.card_id];
        if (!entry) return "PENDING";
        if (this.contextChanged) return "PENDING";
        return entry.status || "PENDING";
    }

    pickFiles() {
        this.fileInput.value = "";
        this.fileInput.click();
    }

    async upload(fileList) {
        if (!fileList || !fileList.length) return;
        const name = ensureGalleryId(this.node);
        if (!name) return;
        this.setStatus(`Uploading ${fileList.length} image(s)\u2026`);
        const images = [];
        for (const file of fileList) {
            const data = await new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
                reader.onerror = () => reject(new Error(`cannot read ${file.name}`));
                reader.readAsDataURL(file);
            });
            images.push({ filename: file.name, data });
        }
        try {
            await postJSON("/create", { library: name }).catch(() => null);
            this.manifest = await postJSON("/add", { library: name, images });
            this.render();
            this.setStatus(`Added ${images.length} image(s). Descriptions appear after the Vision Director analyses them.`);
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    async removeCard(card) {
        const name = widgetValue(this.node, "library");
        if (!name) return;
        if (!window.confirm(`Delete ${card.code} and its image?`)) return;
        try {
            this.manifest = await postJSON("/delete", { library: name, card_ids: [card.card_id] });
            if (this.selectedId === card.card_id) this.selectedId = "";
            this.render();
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    async setCardEnabled(card, value) {
        const name = widgetValue(this.node, "library");
        if (!name) return;
        try {
            this.manifest = await postJSON("/update", {
                library: name, card_id: card.card_id, enabled: Boolean(value),
            });
            this.render();
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    selectCard(card) {
        this.selectedId = card.card_id === this.selectedId ? "" : card.card_id;
        this.render();
    }

    render() {
        this.grid.replaceChildren();
        this.syncSwitch();
        const manifest = this.manifest;
        if (!manifest) {
            this.setStatus("The gallery folder is created automatically when the first image is added.");
            this.renderDetail();
            return;
        }
        const cards = manifest.cards || [];
        const active = cards.filter((card) => card.enabled !== false).length;
        const analyzed = cards.filter((card) => ["COMPLETE", "ANALYZED"].includes(this.cardStatus(card))).length;
        const failed = cards.filter((card) => this.cardStatus(card) === "FAILED").length;
        const review = cards.filter((card) => this.cardStatus(card) === "REVIEW").length;
        const pending = cards.filter((card) => this.cardStatus(card) === "PENDING").length;
        this.setStatus(
            `${cards.length} photograph${cards.length === 1 ? "" : "s"} \u00b7 ${analyzed} analyzed`
            + (failed ? ` \u00b7 ${failed} failed` : "")
            + (review ? ` \u00b7 ${review} review` : "")
            + (pending ? ` \u00b7 ${pending} awaiting analysis` : "")
            + (this.autonomousState?.context_hash && !this.contextVerified && !this.contextChanged ? " \u00b7 last run; context unverified" : "")
            + (active !== cards.length ? ` \u00b7 ${active} active` : "")
            + ` \u00b7 revision ${manifest.revision ?? 0}`
            + ` \u00b7 content ${manifest.content_revision ?? 0}`);
        if (!cards.length) {
            this.grid.append(make("div", `color:${MUTED};font:${SMALL};padding:10px;`
                + `border:1px dashed ${BORDER};border-radius:8px;text-align:center;`
                + "grid-column:1 / -1",
                "Drop photographs here or use ADD IMAGES."));
            this.renderDetail();
            return;
        }
        for (const card of cards) this.grid.append(this.cardElement(card, manifest));
        this.renderDetail();
    }

    description(card) {
        const analysis = card.analysis && typeof card.analysis === "object" ? card.analysis : {};
        return String(analysis.description || card.description || "").trim();
    }

    cardElement(card, manifest) {
        const selected = card.card_id === this.selectedId;
        const assignments = (this.directorBindings || []).filter((item) => item.card_uuid === card.card_id);
        const wrapper = make("div", [
            "position:relative", "display:flex", "flex-direction:column", "min-width:0",
            `background:${PANEL}`, `border:1px solid ${assignments.length ? "#e9b64d" : selected ? "#4ea1ff" : (card.enabled !== false ? BORDER : "#20262e")}`,
            "border-radius:7px", "overflow:hidden", "cursor:pointer",
            `opacity:${card.enabled !== false ? "1" : "0.62"}`,
            selected ? "box-shadow:0 0 0 1px #4ea1ff inset" : "",
        ].join(";"));
        wrapper.addEventListener("click", () => this.selectCard(card));

        const thumbBox = make("div", "position:relative;width:100%;aspect-ratio:4/3;"
            + "background:#0e1217;overflow:hidden;display:flex;align-items:center;justify-content:center");
        const thumb = thumbnail(manifest.library_id, card.card_id || card.code, { width: "100%", height: "100%" });
        thumb.style.border = "none";
        thumb.style.borderRadius = "0";
        thumbBox.append(thumb);

        const code = make("span", [
            "position:absolute", "left:4px", "top:4px", "font:700 10px ui-sans-serif,system-ui,sans-serif",
            "color:#7fc7ff", "background:rgba(10,16,22,0.84)", `border:1px solid ${BORDER}`,
            "border-radius:4px", "padding:0 4px", "line-height:15px",
        ].join(";"), card.code);
        const statusText = this.cardStatus(card);
        const status = make("span", [
            "position:absolute", "left:4px", "bottom:4px", "font:10px ui-sans-serif,system-ui,sans-serif",
            `color:${AUTONOMOUS_COLORS[statusText] || (statusText === "COMPLETE" ? "#5fd18a" : MUTED)}`,
            "background:rgba(10,16,22,0.78)", "border-radius:3px", "padding:0 4px", "line-height:14px",
        ].join(";"), statusText);
        const remove = this.button("\u00d7", () => this.removeCard(card), "Delete this photograph");
        remove.style.cssText = [
            "position:absolute", "right:4px", "top:4px", "width:20px", "height:20px", "padding:0",
            "line-height:17px", "font:14px ui-sans-serif,system-ui,sans-serif", "color:#e07a72",
            "background:rgba(20,12,12,0.84)", "border:1px solid #5a2d2d", "border-radius:5px",
            "cursor:pointer",
        ].join(";");
        remove.addEventListener("click", (event) => event.stopPropagation());

        thumbBox.append(code, status, remove);
        if (assignments.length) {
            const first = assignments[0];
            const badge = make("span", "position:absolute;right:4px;bottom:4px;color:#ffe29a;background:#342b17;font:700 10px sans-serif;padding:2px 4px;border-radius:3px", `${first.shot_id} · ${Number(first.time_s).toFixed(2)}s · ${first.role}`);
            badge.title = assignments.map((item) => `${item.shot_id} · ${Number(item.time_s).toFixed(2)}s · ${item.role}`).join("\n");
            thumbBox.append(badge);
        }
        wrapper.append(thumbBox);
        return wrapper;
    }

    renderDetail() {
        this.detail.replaceChildren();
        const manifest = this.manifest;
        const card = (manifest?.cards || []).find((entry) => entry.card_id === this.selectedId);
        if (!card) {
            this.detail.textContent = "Select a photograph to read its analysis.";
            this.detail.style.color = MUTED;
            return;
        }
        this.detail.style.color = COLOR;
        const head = make("div", "display:flex;gap:6px;align-items:center;margin-bottom:4px");
        head.append(make("span", "font:700 11px ui-sans-serif,system-ui,sans-serif;color:#7fc7ff", card.code));
        const status = this.cardStatus(card);
        head.append(make("span", `font:${SMALL};color:${AUTONOMOUS_COLORS[status] || (status === "COMPLETE" ? "#5fd18a" : MUTED)}`, status));
        head.append(make("span", "flex:1 1 auto"));
        const include = this.button(card.enabled !== false ? "ON" : "OFF",
            () => this.setCardEnabled(card, card.enabled === false),
            "Include or exclude this photograph in the sent gallery");
        include.style.color = card.enabled !== false ? "#5fd18a" : MUTED;
        include.style.padding = "2px 6px";
        head.append(include);
        const entry = this.autonomousState?.cards?.[card.card_id];
        const analysis = entry?.analysis;
        let detail = this.description(card) || "Description waiting for the Vision Director.";
        if (this.autonomousToggle && Boolean(widgetValue(this.node, "autonomous")) && entry) {
            if (analysis) {
                const names = Object.fromEntries((this.autonomousState.characters || []).map((c) => [c.char_id, c.name || c.char_id]));
                const subjects = (analysis.subjects || []).map((s) => `${names[s.char_id] || s.char_id || "Unknown"} — Picture ${s.picture ?? "?"} — ${s.identity_status}`).join("\n");
                const camera = analysis.camera || {};
                detail = [analysis.description, subjects && `Characters:\n${subjects}`,
                    `Camera:\n${[camera.shot_size, camera.vertical_angle, camera.horizontal_view].filter(Boolean).join(" · ")}`,
                    ...(analysis.subjects || []).map((s) => [s.posture, s.left_hand, s.right_hand, s.gaze_direction, s.emotion, s.speech_visibility].filter(Boolean).join(" · ")),
                    analysis.environment?.location && `Environment: ${analysis.environment.location}`].filter(Boolean).join("\n\n");
            } else detail = entry.reason ? `Reason: ${entry.reason}\nRepair attempts: ${entry.attempts || 0}` : "Waiting for analysis.";
        }
        const assignments = (this.directorBindings || []).filter((item) => item.card_uuid === card.card_id);
        if (assignments.length) detail += "\n\nDirector: " + assignments.map((item) => `${item.shot_id} · ${Number(item.time_s).toFixed(2)}s · ${item.role}`).join("\n");
        const text = make("div", "white-space:pre-wrap", detail);
        this.detail.append(head, text);
    }
}

// --- model picker ----------------------------------------------------------------------------------------------------

export class ModelPicker {
    constructor(node) {
        this.node = node;
        this.root = this.build();
        this.widget = node.addDOMWidget("vision_model_picker", "MODEL PICKER", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: 74, minWidth: 320 });
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:4px", "width:100%",
            "box-sizing:border-box", "padding:4px 8px", `color:${COLOR}`, `font:${FONT}`,
        ].join(";"));
        root.style.setProperty("--comfy-widget-min-height", "74px");

        const bar = make("div", "display:flex;gap:6px;align-items:center");
        this.select = make("select", [
            "flex:1 1 auto", "min-width:120px", "font:inherit", "color:inherit",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:5px",
            "padding:3px 6px",
        ].join(";"));
        this.select.addEventListener("change", () => {
            if (this.select.value) setWidgetValue(this.node, "model", this.select.value);
        });
        const button = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:3px 8px", "cursor:pointer", "flex:0 0 auto",
        ].join(";"), "REFRESH MODELS");
        button.title = "Read GET {BASE URL}/models. The model can also be typed manually.";
        button.addEventListener("click", (event) => {
            event.preventDefault();
            this.refresh();
        });
        bar.append(this.select, button);
        this.status = make("div", `font:${SMALL};color:${MUTED};white-space:pre-wrap`, "");
        root.append(bar, this.status);
        this.setOptions([]);
        return root;
    }

    setOptions(models) {
        this.select.replaceChildren();
        if (!models.length) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = "REFRESH MODELS \u2014 or type a model id";
            this.select.appendChild(option);
            return;
        }
        const first = document.createElement("option");
        first.value = "";
        first.textContent = `${models.length} model(s) served`;
        this.select.appendChild(first);
        for (const model of models) {
            const option = document.createElement("option");
            option.value = model;
            option.textContent = model;
            this.select.appendChild(option);
        }
    }

    async refresh() {
        const payload = {
            provider: widgetValue(this.node, "provider"),
            base_url: widgetValue(this.node, "base_url"),
            api_key: widgetValue(this.node, "api_key"),
            timeout: 20,
        };
        this.status.textContent = "Reading the model list\u2026";
        this.status.style.color = MUTED;
        try {
            const response = await api.fetchApi(MODELS_ROUTE, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            let body = null;
            try {
                body = await response.json();
            } catch (error) {
                body = null;
            }
            if (!response.ok) {
                throw new Error(body?.error || `request failed (${response.status})`);
            }
            const models = body?.models || [];
            this.setOptions(models);
            const current = String(widgetValue(this.node, "model") || "").trim();
            if (current) {
                this.select.value = models.includes(current) ? current : "";
            }
            this.status.textContent = models.length
                ? `Model list read from ${body?.base_url || widgetValue(this.node, "base_url")}.`
                : "The server returned no models; type the id manually.";
            this.status.style.color = MUTED;
        } catch (error) {
            this.setOptions([]);
            this.status.textContent = String(error.message || error);
            this.status.style.color = "#e07a72";
        }
    }
}

// --- timeline --------------------------------------------------------------------------------------------------------

const STATUS_COLORS = {
    APPLIED: { color: "#5fd18a", border: "#3fbf74", label: "APPLIED" },
    REJECTED: { color: "#e07a72", border: "#c45a5a", label: "REJECTED" },
    CONFLICT: { color: "#f0a64a", border: "#d9862f", label: "CONFLICT" },
    UNVERIFIED: { color: "#a7b3c0", border: "#59636f", label: "UNVERIFIED" },
    DISABLED: { color: "#9aa4ae", border: "#59636f", label: "DISABLED" },
    NO_MATCH: { color: "#d08a84", border: "#8a4f4a", label: "NO_MATCH" },
    VERIFIED: { color: "#5fd18a", border: "#3fbf74", label: "VERIFIED" },
};

function statusStyle(status) {
    return STATUS_COLORS[String(status || "").toUpperCase()]
        || { color: MUTED, border: BORDER, label: String(status || "UNKNOWN") };
}

function formatSeconds(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "time n/a";
    return `${number.toFixed(3)} s`;
}

export class TimelinePreview {
    constructor(node, options = {}) {
        this.node = node;
        this.source = options.source || "widgets";
        this.timeline = null;
        this.root = this.build();
        this.widget = node.addDOMWidget("keyframe_timeline", "KEYFRAME_TIMELINE", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({
            minHeight: this.source === "execution" ? 190 : 150,
            minWidth: 320,
        });
        this.root.style.setProperty("--comfy-widget-min-height",
            this.source === "execution" ? "190px" : "150px");
        if (this.source === "widgets") this.refresh();
        else this.clear();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:6px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:6px 8px", `color:${COLOR}`, `font:${FONT}`,
            "overflow:hidden",
        ].join(";"));
        this.header = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.track = make("div", [
            "position:relative", "flex:0 0 auto", "height:132px", "min-height:132px",
            "border-radius:6px", "overflow-x:auto", "overflow-y:hidden",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "display:none",
        ].join(";"));
        this.scaleNote = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.list = make("div", "flex:1 1 auto;overflow-y:auto;display:flex;flex-direction:column;gap:5px");
        const refresh = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:2px 8px", "cursor:pointer", "align-self:flex-start",
        ].join(";"), "refresh preview");
        refresh.addEventListener("click", (event) => {
            event.preventDefault();
            this.refresh();
        });
        root.append(this.header, this.track, this.scaleNote, this.list, refresh);
        return root;
    }

    clear(message) {
        this.track.style.display = "none";
        this.track.replaceChildren();
        this.scaleNote.textContent = "";
        this.list.replaceChildren();
        this.header.textContent = message || "Waiting for the Keyframe Control result\u2026";
    }

    applyTimeline(document) {
        if (typeof document === "string") document = readJSON(document);
        if (!document || typeof document !== "object") {
            this.timeline = null;
            this.clear("No keyframe timeline result.");
            return;
        }
        this.timeline = document;
        this.track.replaceChildren();
        this.track.style.display = "none";
        this.scaleNote.textContent = "";
        this.list.replaceChildren();

        if (document.enabled === false) {
            this.header.textContent = "CINEMATIC KEYFRAMES: OFF";
            const notes = Array.isArray(document.notes) ? document.notes : [];
            for (const note of notes) {
                this.list.append(make("div", `font:${SMALL};color:${MUTED};white-space:pre-wrap`, `Note: ${note}`));
            }
            return;
        }

        const guides = Array.isArray(document.guides) ? document.guides : [];
        const selected = Number.isFinite(Number(document.selected_cards))
            ? Number(document.selected_cards) : guides.length;
        const applied = Number.isFinite(Number(document.applied_guides))
            ? Number(document.applied_guides) : guides.filter((guide) => guide.status === "APPLIED").length;
        const rejected = Number.isFinite(Number(document.rejected_guides))
            ? Number(document.rejected_guides) : guides.filter((guide) => guide.status !== "APPLIED").length;
        const libraryId = String(document.library_id || "");
        this.header.textContent = `${libraryId || "gallery n/a"} \u00b7 ${selected} selected \u00b7 `
            + `${applied} applied` + (rejected ? ` \u00b7 ${rejected} rejected` : "");

        if (!guides.length) {
            this.list.append(make("div", `font:${SMALL};color:${MUTED}`,
                "No cinematic keyframe selected by the director."));
            return;
        }

        const ordered = [...guides].sort((left, right) => {
            const lf = Number.isFinite(Number(left.frame_index)) ? Number(left.frame_index) : 1e9;
            const rf = Number.isFinite(Number(right.frame_index)) ? Number(right.frame_index) : 1e9;
            if (lf !== rf) return lf - rf;
            return String(left.code || "").localeCompare(String(right.code || ""));
        });

        const take = document.take && typeof document.take === "object" ? document.take : {};
        let duration = Number(take.duration_s);
        if (!(Number.isFinite(duration) && duration > 0)) {
            const frames = Number(take.frame_count);
            const fps = Number(take.fps);
            duration = (Number.isFinite(frames) && frames > 0 && Number.isFinite(fps) && fps > 0)
                ? frames / fps : null;
        }
        const allTimes = ordered.every((guide) => Number.isFinite(Number(guide.start_s)));
        const scaleable = Boolean(duration && allTimes);

        if (scaleable) {
            this.track.style.display = "block";
            const line = make("div", [
                "position:absolute", "left:10px", "right:10px", "top:78px", "height:2px",
                `background:${BORDER}`,
            ].join(";"));
            const endLabel = make("div", [
                "position:absolute", "right:8px", "top:112px", `font:${SMALL}`, `color:${MUTED}`,
            ].join(";"), `${duration.toFixed(2)} s`);
            const startLabel = make("div", [
                "position:absolute", "left:8px", "top:112px", `font:${SMALL}`, `color:${MUTED}`,
            ].join(";"), "0.00 s");
            this.track.append(line, endLabel, startLabel);
            for (const guide of ordered) {
                const style = statusStyle(guide.status);
                const percent = Math.min(100, Math.max(0,
                    (Number(guide.start_s) / duration) * 100));
                const marker = make("div", [
                    "position:absolute", `left:${percent}%`, "top:4px", "width:76px",
                    "transform:translateX(-50%)", "display:flex", "flex-direction:column",
                    "align-items:center", "gap:2px", "pointer-events:auto",
                ].join(";"));
                marker.title = `${guide.code || guide.card_id || "?"} \u00b7 ${style.label}`
                    + (guide.spatial ? ` \u00b7 spatial ${guide.spatial}` : "")
                    + (guide.reason ? ` \u00b7 ${guide.reason}` : "");
                const thumb = thumbnail(libraryId, guide.card_id || guide.code,
                    { width: "52px", height: "38px" });
                thumb.style.borderColor = style.border;
                marker.append(thumb);
                marker.append(make("span", [
                    `font:700 10px ui-sans-serif,system-ui,sans-serif`, `color:${style.color}`,
                    `background:${PANEL}`, `border:1px solid ${style.border}`, "border-radius:4px",
                    "padding:0 4px", "line-height:14px", "white-space:nowrap",
                ].join(";"), String(guide.code || guide.card_id || "?")));
                marker.append(make("span", `font:10px ui-sans-serif,system-ui,sans-serif;color:${MUTED};white-space:nowrap`,
                    formatSeconds(guide.start_s)));
                marker.append(make("span", [
                    "width:8px", "height:8px", "border-radius:50%", `background:${style.color}`,
                    `border:1px solid ${style.border}`, "margin-top:1px",
                ].join(";")));
                this.track.append(marker);
            }
        } else {
            this.scaleNote.textContent = "Duration or shot times are unavailable; positions are listed "
                + "without a scaled timeline.";
        }

        for (const guide of ordered) {
            const style = statusStyle(guide.status);
            const row = make("div", [
                "display:flex", "gap:8px", "align-items:flex-start", "padding:4px 6px",
                `background:${PANEL}`, `border:1px solid ${style.border}`, "border-radius:6px",
            ].join(";"));
            row.append(thumbnail(libraryId, guide.card_id || guide.code, { width: "52px", height: "38px" }));
            const body = make("div", "display:flex;flex-direction:column;gap:2px;min-width:0;flex:1 1 auto");
            const head = make("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap");
            head.append(make("span", `font:700 11px ui-sans-serif,system-ui,sans-serif;color:${style.color}`,
                String(guide.code || guide.card_id || "?")));
            const time = Number.isFinite(Number(guide.start_s)) ? formatSeconds(guide.start_s) : "time n/a";
            const frame = Number.isInteger(guide.frame_index)
                ? `Frame ${String(guide.frame_index).padStart(3, "0")}` : "Frame n/a";
            head.append(make("span", `font:${SMALL};color:#7fc7ff`,
                `${time} \u00b7 ${frame} \u00b7 ${guide.shot_id || "shot n/a"}`));
            head.append(make("span", [
                `font:10px ui-sans-serif,system-ui,sans-serif`, `color:${style.color}`,
                `border:1px solid ${style.border}`, "border-radius:4px", "padding:0 4px",
            ].join(";"), style.label));
            if (guide.spatial) {
                const spatialStatus = String(guide.spatial).toUpperCase();
                const spatialColor = spatialStatus === "VERIFIED"
                    ? "#5fd18a" : (spatialStatus === "CONFLICT" ? "#f0a64a" : MUTED);
                head.append(make("span", [
                    "font:10px ui-sans-serif,system-ui,sans-serif", `color:${spatialColor}`,
                    `border:1px solid ${BORDER}`, "border-radius:4px", "padding:0 4px",
                ].join(";"), `spatial ${spatialStatus}`));
            }
            body.append(head);
            if (guide.reason) {
                body.append(make("div", `font:${SMALL};color:${MUTED};overflow:hidden;`
                    + "text-overflow:ellipsis;white-space:nowrap", guide.reason));
                row.title = guide.reason;
            }
            row.append(body);
            this.list.append(row);
        }
    }

    refresh() {
        if (this.source !== "widgets") {
            if (this.timeline) this.applyTimeline(this.timeline);
            else this.clear();
            return;
        }
        // Legacy Control node: read the ordinary input widgets exactly as before.
        const bindings = readJSON(widgetValue(this.node, "keyframe_bindings"));
        const library = readJSON(widgetValue(this.node, "shot_library_json"));
        const debug = readJSON(widgetValue(this.node, "debug_data"));
        this.track.style.display = "none";
        this.track.replaceChildren();
        this.scaleNote.textContent = "";
        this.list.replaceChildren();
        const entries = bindings?.bindings || [];
        if (!entries.length) {
            this.header.textContent = bindings
                ? "No cinematic keyframe selected by the director."
                : "Connect KEYFRAME_BINDINGS to preview the selected cards.";
            return;
        }
        const shots = new Map((debug?.shots || []).map((shot) => [shot.shot_id, shot]));
        this.header.textContent = `Gallery ${library?.library_id || "?"} r${library?.revision ?? "?"} \u00b7 `
            + `${entries.length} selected`;
        for (const binding of entries) {
            const shot = shots.get(binding.shot_id);
            const code = String(binding.card_id || "").toUpperCase();
            const card = (library?.cards || []).find((entry) => entry.code === code);
            const row = make("div", [
                "display:flex", "gap:8px", "align-items:center", "padding:4px 6px",
                `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:6px",
            ].join(";"));
            if (library?.library_id && code) {
                row.append(thumbnail(library.library_id, categoryCardKey(card, code),
                    { width: "76px", height: "52px" }));
            }
            const text = make("div", "display:flex;flex-direction:column;gap:2px;min-width:0");
            const time = shot ? `${Number(shot.start_s).toFixed(3)} s` : "time n/a";
            const frame = shot && Number.isInteger(shot.frame_start)
                ? `Frame ${String(shot.frame_start).padStart(3, "0")}` : "Frame n/a";
            text.append(make("div", `font:${SMALL};color:#7fc7ff`,
                `${time}  \u00b7  ${frame}  \u00b7  ${binding.shot_id}  \u00b7  ${code}`));
            text.append(make("div", `font:${SMALL};color:${MUTED};overflow:hidden;`
                + "text-overflow:ellipsis;white-space:nowrap", card?.description || binding.reason || ""));
            row.append(text);
            this.list.append(row);
        }
    }
}

function categoryCardKey(card, code) {
    return card?.card_id || code;
}

// --- collapsible native-widget sections ------------------------------------------------------------------------------

function storeWidgetState(map, target) {
    if (!target || map.has(target)) return;
    map.set(target, {
        ownComputeSize: Object.prototype.hasOwnProperty.call(target, "computeSize"),
        computeSize: target.computeSize,
        ownComputeLayoutSize: Object.prototype.hasOwnProperty.call(target, "computeLayoutSize"),
        computeLayoutSize: target.computeLayoutSize,
        hidden: target.hidden,
    });
}

function restoreWidgetState(map, target) {
    const saved = map.get(target);
    if (!saved) return;
    try {
        target.hidden = saved.hidden;
    } catch (error) {
        // Some widgets expose hidden as a read-only compatibility getter.
    }
    try {
        if (saved.ownComputeSize) target.computeSize = saved.computeSize;
        else delete target.computeSize;
    } catch (error) {
        // Leave the widget's own layout method untouched when it is not writable.
    }
    try {
        if (saved.ownComputeLayoutSize) target.computeLayoutSize = saved.computeLayoutSize;
        else delete target.computeLayoutSize;
    } catch (error) {
        // Leave the widget's own layout method untouched when it is not writable.
    }
}

function collapseLayout(target) {
    try {
        target.computeSize = () => [0, -4];
    } catch (error) {
        // A widget with a read-only computeSize is hidden through visibility above.
    }
    try {
        target.computeLayoutSize = () => ({ minHeight: 0, minWidth: 0 });
    } catch (error) {
        // A widget with a read-only computeLayoutSize is hidden through visibility above.
    }
}

export class CollapsibleSections {
    constructor(node, sections, options = {}) {
        this.node = node;
        this.sections = [];
        this.originals = new Map();
        this.galleryWidget = options.galleryWidget || null;
        for (const definition of sections) {
            this.sections.push({
                id: definition.id,
                title: definition.title,
                collapsed: definition.collapsed !== false,
                diagnostics: Boolean(definition.diagnostics),
                nativeWidgets: (definition.widgets || [])
                    .map((name) => widget(node, name))
                    .filter(Boolean),
                extraWidgets: (definition.extraWidgets || []).map((entry) => (
                    entry && entry.widget
                        ? { widget: entry.widget, element: entry.element || entry.widget.element || null }
                        : { widget: entry, element: entry?.element || null }
                )).filter((entry) => entry.widget),
                headerWidget: null,
                headerButton: null,
                content: null,
            });
        }
        this._createHeaders();
        this._reorderWidgets();
        this._applyAll();
    }

    _createHeaders() {
        for (const section of this.sections) {
            const root = make("div", [
                "display:flex", "flex-direction:column", "width:100%", "box-sizing:border-box",
                `color:${COLOR}`, `font:${FONT}`, "overflow:hidden",
            ].join(";"));
            const button = make("button", [
                "display:flex", "align-items:center", "gap:6px", "width:100%",
                "text-align:left", `font:${SMALL}`, "font-weight:700", `color:${COLOR}`,
                `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:5px",
                "padding:4px 8px", "cursor:pointer", "flex:0 0 auto",
            ].join(";"), `\u25b8 ${section.title}`);
            button.type = "button";
            button.addEventListener("click", (event) => {
                event.preventDefault();
                this.toggle(section.id);
            });
            const content = make("div", [
                "display:none", "flex-direction:column", "gap:4px", "padding:5px 8px",
                `font:${SMALL}`, `color:${COLOR}`, "white-space:pre-wrap", "word-break:break-word",
                "overflow-y:auto", "max-height:150px", "box-sizing:border-box", "flex:1 1 auto",
            ].join(";"));
            root.append(button, content);
            const headerWidget = this.node.addDOMWidget(
                `sd_section_${section.id}`, `SD_SECTION_${section.id.toUpperCase()}`,
                root, {
                    serialize: false,
                    hideOnZoom: false,
                    getValue: () => "",
                    setValue: () => {},
                });
            headerWidget.serialize = false;
            const updateSize = () => {
                const height = section.diagnostics && !section.collapsed ? 170 : 28;
                root.style.setProperty("--comfy-widget-min-height", `${height}px`);
                headerWidget.computeLayoutSize = () => ({ minHeight: height, minWidth: 320 });
            };
            updateSize();
            headerWidget.computeLayoutSize = () => ({
                minHeight: section.diagnostics && !section.collapsed ? 170 : 28,
                minWidth: 320,
            });
            root.style.setProperty("--comfy-widget-min-height", "28px");
            section.headerWidget = headerWidget;
            section.headerButton = button;
            section.content = content;
            section.root = root;
            section.updateSize = updateSize;
            storeWidgetState(this.originals, headerWidget);
        }
    }

    _reorderWidgets() {
        // Insert DOM headers/extra widgets around the native widgets while keeping the exact
        // relative order of every serializable native widget. Workflow widgets_values order is
        // therefore unchanged.
        const headerAndExtra = new Set();
        const extraBySection = new Map();
        const lastNative = new Map();
        const nativeToSection = new Map();
        for (const section of this.sections) {
            for (const target of section.nativeWidgets) nativeToSection.set(target, section);
            if (section.nativeWidgets.length) {
                lastNative.set(section, section.nativeWidgets[section.nativeWidgets.length - 1]);
            }
            for (const entry of section.extraWidgets) headerAndExtra.add(entry.widget);
            headerAndExtra.add(section.headerWidget);
            extraBySection.set(section, section.extraWidgets.map((entry) => entry.widget));
        }
        const original = [...(this.node.widgets || [])];
        const desired = [];
        const insertedHeaders = new Set();
        let galleryInserted = false;
        const insertGallery = () => {
            if (galleryInserted || !this.galleryWidget) return;
            desired.push(this.galleryWidget);
            galleryInserted = true;
        };
        for (const entry of original) {
            if (entry === this.galleryWidget) continue;
            if (headerAndExtra.has(entry)) continue; // headers/extras are placed below
            const section = nativeToSection.get(entry);
            if (section) {
                if (!insertedHeaders.has(section)) {
                    insertGallery();
                    desired.push(section.headerWidget);
                    insertedHeaders.add(section);
                }
                desired.push(entry);
                if (lastNative.get(section) === entry) {
                    desired.push(...(extraBySection.get(section) || []));
                }
                continue;
            }
            // Native widget outside a section (for example hidden library/enabled).
            desired.push(entry);
        }
        insertGallery();
        // Sections without native widgets (diagnostics) and any section missed above.
        for (const section of this.sections) {
            if (insertedHeaders.has(section)) continue;
            desired.push(section.headerWidget);
            desired.push(...(extraBySection.get(section) || []));
            insertedHeaders.add(section);
        }
        this.node.widgets.length = 0;
        this.node.widgets.push(...desired);
    }

    _applyAll() {
        for (const section of this.sections) this._applySection(section);
    }

    _applySection(section) {
        const collapsed = section.collapsed;
        for (const target of section.nativeWidgets) {
            if (isConvertedWidget(this.node, target)) {
                // A converted physical input owns its hidden state and socket. Leave both alone:
                // restoring the old hidden value would hide the physical input socket.
                continue;
            }
            storeWidgetState(this.originals, target);
            if (collapsed) {
                try {
                    target.hidden = true;
                } catch (error) {
                    // Fall through to the layout change below.
                }
                collapseLayout(target);
            } else {
                restoreWidgetState(this.originals, target);
            }
        }
        for (const entry of section.extraWidgets) {
            storeWidgetState(this.originals, entry.widget);
            const element = entry.element || entry.widget.element || entry.widget.root;
            if (element) element.style.display = collapsed ? "none" : "flex";
            try {
                if (entry.widget.hidden !== undefined) entry.widget.hidden = collapsed;
            } catch (error) {
                // The DOM element itself is already hidden above.
            }
            if (collapsed) collapseLayout(entry.widget);
            else restoreWidgetState(this.originals, entry.widget);
        }
        section.headerButton.textContent = `${collapsed ? "\u25b8" : "\u25be"} ${section.title}`;
        if (section.content) section.content.style.display = collapsed ? "none" : "flex";
        section.updateSize();
    }

    toggle(id) {
        const section = this.sections.find((entry) => entry.id === id);
        if (!section) return;
        const before = this.node.computeSize ? this.node.computeSize() : [0, 0];
        section.collapsed = !section.collapsed;
        this._applySection(section);
        const after = this.node.computeSize ? this.node.computeSize() : [0, 0];
        const width = this.node.size?.[0] || after[0] || 420;
        const currentHeight = this.node.size?.[1] || after[1] || 200;
        const delta = (after[1] || 0) - (before[1] || 0);
        const height = Math.max(160, currentHeight + delta);
        this.node.setSize?.([width, height]);
        this.node.setDirtyCanvas?.(true, true);
    }

    setDiagnostics(text) {
        const section = this.sections.find((entry) => entry.diagnostics);
        if (section?.content) section.content.textContent = String(text || "");
    }
}
