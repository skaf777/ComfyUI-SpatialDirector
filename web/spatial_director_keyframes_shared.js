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

const ANALYSIS_INPUTS = new Set([
    "system_prompt", "keyframe_skill", "storyboard_input",
    "provider", "base_url", "model", "temperature", "top_p", "top_k", "max_tokens",
    "image_analysis_thinking", "timeout", "image_analysis_size", "image_quality", "max_request_mb",
    ...Array.from({ length: 9 }, (_, index) => "image_" + (index + 1)),
]);

function analysisText(value, input) {
    if (typeof value !== "string") return value;
    if (input === "keyframe_skill" && value.includes("[AUTONOMOUS_ANALYSIS]")) {
        const matches = [...value.matchAll(/\[AUTONOMOUS_ANALYSIS\]([\s\S]*?)\[\/AUTONOMOUS_ANALYSIS\]/g)];
        return matches.length === 1 ? matches[0][1].trim() : value;
    }
    if (input === "storyboard_input" && value.includes("[TAKE PACKET JSON]")) {
        const match = value.match(/\[TAKE PACKET JSON\]([\s\S]*?)\[\/TAKE PACKET JSON\]/);
        try {
            const packet = JSON.parse(match[1]);
            const characters = packet.characters ?? packet.resolved_spatial_scene?.characters ?? [];
            const fields = ["char_id", "name", "picture", "picture_reference", "reference_bindings"];
            const canonical = (item) => {
                if (Array.isArray(item)) return item.map(canonical);
                if (item && typeof item === "object") return Object.fromEntries(
                    Object.keys(item).sort().map((key) => [key, canonical(item[key])]));
                return item;
            };
            const identity = (Array.isArray(characters) ? characters : []).filter(
                (character) => character && typeof character === "object" && !Array.isArray(character)
            ).map((character) => Object.fromEntries(fields.filter((key) => key in character)
                .map((key) => [key, canonical(character[key])])));
            identity.sort((a, b) => String(a.char_id || "").localeCompare(String(b.char_id || ""))
                || String(a.name || "").localeCompare(String(b.name || "")));
            const bindings = Array.isArray(packet.reference_bindings) ? packet.reference_bindings : [];
            const normalizedBindings = bindings.map(canonical).sort((a, b) =>
                JSON.stringify(a).localeCompare(JSON.stringify(b)));
            return JSON.stringify({ characters: identity, reference_bindings: normalizedBindings });
        } catch (_) {
            return value;
        }
    }
    return value;
}

function contextSignature(node, analysisOnly = false) {
    const sharedPhotoCache = analysisOnly && widgetValue(node, "provider") === "DeepSeek";
    const collect = (current, input, visited) => {
        if (!current || visited.has(current.id)) return null;
        visited.add(current.id);
        const root = current === node;
        const relevant = ({ name }) => name !== "api_key" && name !== "shot_gallery" && name !== "photo_choices"
            && (!root || (name !== "seed" && name !== "control_after_generate"))
            && (!analysisOnly || !root || ANALYSIS_INPUTS.has(name));
        const values = (current.widgets || []).filter(relevant)
            .map((entry) => {
                if (sharedPhotoCache && root && entry.name === "image_analysis_thinking") return [entry.name, "OFF"];
                return [entry.name, analysisOnly ? analysisText(entry.value, root ? entry.name : input) : entry.value];
            });
        const links = (current.inputs || []).filter(relevant)
            .map((entry) => {
                const link = current.graph?.links?.[entry.link];
                return link ? [entry.name, link.origin_slot,
                    collect(current.graph.getNodeById(link.origin_id), root ? entry.name : input, new Set(visited))] : null;
            });
        return [current.comfyClass || current.type, values, links];
    };
    const text = JSON.stringify(collect(node, "", new Set()));
    let hash = 2166136261;
    for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
    return (hash >>> 0).toString(16);
}

function analysisSignature(node) {
    return contextSignature(node, true);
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

export function photoBatchStart(source) {
    if (Number.isInteger(source?.batch_first_number)) return source.batch_first_number;
    // Saved previews from earlier versions only contain the permanent codes.
    let first = Infinity;
    for (const card of source?.cards || []) {
        if (/^K\d+$/.test(card.code)) first = Math.min(first, Number(card.code.slice(1)));
    }
    return Number.isFinite(first) ? first : null;
}

export function photoNumber(code, first) {
    if (!first || !/^K\d+$/.test(code)) return code;
    const number = Number(code.slice(1)) - first + 1;
    return number > 0 ? "№" + String(number).padStart(2, "0") : code;
}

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
            this.receivePhotoPlan(event.detail.plan, event.detail.bindings || []);
        };
        api.addEventListener("spatialdirector-autonomous-director", this.onDirectorEvent);
        this.contextVerified = false;
        this.busy = false;
        this.selectedId = "";
        this.onAutonomousEvent = (event) => {
            if (event.detail?.library_id !== widgetValue(this.node, "library")
                || String(event.detail?.node_id) !== String(this.node.id)) return;
            if (event.detail.phase === "START") {
                const signature = analysisSignature(this.node);
                const key = "sd-autonomous-analysis-v2:" + event.detail.library_id + ":" + event.detail.context_hash;
                try { localStorage.setItem(key, signature); } catch (_) {}
                this.startedContext = { library: event.detail.library_id, hash: event.detail.context_hash, signature };
            }
            clearTimeout(this.eventTimer);
            this.eventTimer = setTimeout(() => this.refreshAutonomous(), 100);
        };
        api.addEventListener("spatialdirector-autonomous-analysis", this.onAutonomousEvent);
        this.contextTimer = setInterval(() => {
            if (!this.node.graph) return;
            if (this.directorBindings.length && this.directorSignature !== contextSignature(this.node)) {
                this.receivePhotoPlan(null, []);
            }
            const baseline = this.verifiedSignature || this.unverifiedSignature;
            if (baseline) {
                const changed = baseline !== analysisSignature(this.node);
                if (changed !== this.contextChanged) {
                    this.contextChanged = changed;
                    this.contextVerified = !changed && Boolean(this.verifiedSignature);
                    this.render();
                }
            }
        }, 1500);
        const previousRemoval = node.onRemoved;
        node.onRemoved = (...args) => {
            clearInterval(this.contextTimer);
            clearTimeout(this.eventTimer);
            clearTimeout(this.configureTimer);
            api.removeEventListener("spatialdirector-autonomous-analysis", this.onAutonomousEvent);
            api.removeEventListener("spatialdirector-autonomous-director", this.onDirectorEvent);
            return previousRemoval?.apply(node, args);
        };
        ensureGalleryId(node);
        this.root = this.build();
        if (this.autonomousToggle) {
            const previousConfigure = node.onConfigure;
            node.onConfigure = (...args) => {
                const result = previousConfigure?.apply(node, args);
                clearTimeout(this.configureTimer);
                this.configureTimer = setTimeout(() => {
                    this.syncSwitch();
                    const saved = node.properties?.sdPhotoPlan;
                    if (saved?.signature === contextSignature(node)) this.receivePhotoPlan(saved.plan);
                    this.refreshAutonomous();
                }, 0);
                return result;
            };
        }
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
            if (node.comfyClass !== VISION_V2_NODE && node.type !== VISION_V2_NODE) {
                node.setSize?.([Math.max(node.size?.[0] || 380, 420),
                    Math.max(node.size?.[1] || 520, 660)]);
            }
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

        const bar = make("div", "display:flex;flex-wrap:wrap;gap:6px;align-items:center;flex:0 0 auto");
        this.toggle = this.button("CINEMATIC KEYFRAMES: ON", () => this.toggleSwitch(),
            "The single shared switch. OFF excludes the gallery from directing but keeps the "
            + "photographs and their stored descriptions.");
        this.toggle.style.fontWeight = "700";
        const addButton = this.button("ADD IMAGES", () => this.pickFiles());
        const clearButton = this.button("DELETE ALL", () => this.removeAllCards(),
            "Delete all photographs and their stored analyses from this gallery");
        const reloadButton = this.button("\u21bb", () => this.refresh(), "Reload the gallery");
        bar.append(this.toggle);
        if (this.node.comfyClass === VISION_V2_NODE || this.node.type === VISION_V2_NODE) {
            this.autonomousToggle = this.button("AUTONOMOUS: OFF", () => {
                if (!Boolean(widgetValue(this.node, "enabled"))) return;
                setWidgetValue(this.node, "autonomous", !Boolean(widgetValue(this.node, "autonomous")));
                this.syncSwitch();
                this.refreshAutonomous();
            });
            this.autonomousToggle.style.fontWeight = "700";
            bar.append(this.autonomousToggle);
        }
        bar.append(addButton, clearButton, reloadButton);

        this.fileInput = document.createElement("input");
        this.fileInput.type = "file";
        this.fileInput.accept = "image/png,image/jpeg,image/webp";
        this.fileInput.multiple = true;
        this.fileInput.style.display = "none";
        this.fileInput.addEventListener("change", () => this.upload(this.fileInput.files));

        this.status = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.grid = make("div", [
            "flex:1 1 auto", "overflow-y:auto", "display:grid",
            "grid-template-columns:repeat(auto-fill,minmax(88px,1fr))", "grid-auto-rows:max-content", "gap:7px",
            "align-content:start", "padding-right:2px", "min-height:140px",
        ].join(";"));
        this.detail = make("div", [
            "flex:0 0 auto", "min-height:52px", "max-height:126px", "overflow-y:auto",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:6px",
            "padding:6px 8px", `font:${SMALL}`, `color:${COLOR}`, "white-space:pre-wrap",
            "word-break:break-word",
        ].join(";"), "Select a photograph to read its analysis.");

        root.append(bar, this.status, this.grid, this.detail, this.resizeHandle(), this.fileInput);
        this.bindDrop(root);
        return root;
    }

    resizeHandle() {
        const handle = make("div", "display:grid;place-items:center;flex:0 0 12px;"
            + "cursor:ns-resize;touch-action:none;user-select:none");
        handle.append(make("span", `width:44px;height:4px;background:${MUTED};border-radius:2px`));
        handle.tabIndex = 0;
        handle.setAttribute("role", "separator");
        handle.setAttribute("aria-label", "Gallery height");
        handle.setAttribute("aria-orientation", "horizontal");
        handle.title = "Drag to resize the gallery, or use the up and down arrow keys";
        const node = this.node;
        const resize = (height) => {
            const min = node.computeSize()[1];
            node.setSize([node.size[0], Math.max(min, Math.round(height))]);
            node.setDirtyCanvas?.(true, true);
            handle.setAttribute("aria-valuenow", String(this.root.offsetHeight));
        };
        let drag = null;
        handle.addEventListener("pointerdown", (event) => {
            if (event.button !== 0 || drag) return;
            event.preventDefault();
            event.stopPropagation();
            const scale = handle.getBoundingClientRect().height / handle.offsetHeight || 1;
            handle.setPointerCapture(event.pointerId);
            drag = { id: event.pointerId, y: event.clientY, height: node.size[1], scale };
            node.graph?.beforeChange?.(node);
        });
        handle.addEventListener("pointermove", (event) => {
            if (drag?.id !== event.pointerId) return;
            event.stopPropagation();
            resize(drag.height + (event.clientY - drag.y) / drag.scale);
        });
        handle.addEventListener("lostpointercapture", () => {
            if (!drag) return;
            drag = null;
            node.graph?.afterChange?.(node);
        });
        handle.addEventListener("focus", () => handle.setAttribute("aria-valuenow", String(this.root.offsetHeight)));
        handle.addEventListener("keydown", (event) => {
            if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
            event.preventDefault();
            event.stopPropagation();
            node.graph?.beforeChange?.(node);
            resize(node.size[1] + (event.key === "ArrowUp" ? -32 : 32));
            node.graph?.afterChange?.(node);
        });
        return handle;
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
            const properties = this.node.properties || (this.node.properties = {});
            const key = "sdAutonomousBeforeDisabled";
            let autonomous = Boolean(widgetValue(this.node, "autonomous"));
            if (!on && autonomous) {
                properties[key] = true;
                setWidgetValue(this.node, "autonomous", false);
                autonomous = false;
            } else if (on && typeof properties[key] === "boolean") {
                autonomous = properties[key];
                delete properties[key];
                if (Boolean(widgetValue(this.node, "autonomous")) !== autonomous) {
                    setWidgetValue(this.node, "autonomous", autonomous);
                }
            }
            this.autonomousToggle.textContent = "AUTONOMOUS: " + (autonomous ? "ON" : "OFF");
            this.autonomousToggle.disabled = !on;
            this.autonomousToggle.style.background = on ? (autonomous ? ON_GREEN : OFF_RED) : "#343a40";
            this.autonomousToggle.style.borderColor = on ? (autonomous ? "#3fbf74" : "#c45a5a") : "#59636f";
            this.autonomousToggle.style.opacity = on ? "1" : "0.35";
            this.autonomousToggle.style.cursor = on ? "pointer" : "not-allowed";
        }
        return on;
    }

    toggleSwitch() {
        const enabled = Boolean(widgetValue(this.node, "enabled"));
        if (enabled && this.autonomousToggle) {
            const properties = this.node.properties || (this.node.properties = {});
            properties.sdAutonomousBeforeDisabled = Boolean(widgetValue(this.node, "autonomous"));
        }
        setWidgetValue(this.node, "enabled", !enabled);
        this.syncSwitch();
        if (this.autonomousToggle) this.refreshAutonomous();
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
            const previous = this.manifest;
            this.manifest = manifest;
            if (previous?.library_id !== manifest.library_id || previous.revision !== manifest.revision) {
                this.syncPhotoLibrary();
            }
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
        const request = this.stateRequest = Symbol();
        if (!this.autonomousToggle || !Boolean(widgetValue(this.node, "autonomous"))) {
            this.autonomousState = null;
            this.stateUnavailable = false;
        } else {
            const name = widgetValue(this.node, "library");
            if (this.autonomousState?.library_id !== name) this.autonomousState = null;
            const signature = analysisSignature(this.node);
            try {
                const state = await call("/autonomous_state?library=" + encodeURIComponent(name));
                if (request !== this.stateRequest || name !== widgetValue(this.node, "library")) return;
                this.autonomousState = state;
                this.stateUnavailable = false;
                const current = analysisSignature(this.node);
                const key = "sd-autonomous-analysis-v2:" + name + ":" + state?.context_hash;
                let saved = null;
                try { saved = localStorage.getItem(key); } catch (_) {}
                if (!saved && this.startedContext?.library === name && this.startedContext.hash === state?.context_hash) {
                    saved = this.startedContext.signature;
                }
                if (state?.context_hash && saved && saved === current && signature === current) {
                    this.verifiedSignature = current;
                    this.unverifiedSignature = null;
                    this.unverifiedContext = null;
                    this.contextVerified = true;
                    this.contextChanged = false;
                    try { localStorage.setItem(key, current); } catch (_) {}
                } else if (state?.context_hash && saved) {
                    this.verifiedSignature = saved;
                    this.unverifiedSignature = null;
                    this.unverifiedContext = null;
                    this.contextVerified = false;
                    this.contextChanged = saved !== current;
                } else {
                    this.verifiedSignature = null;
                    const context = state?.context_hash ? name + ":" + state.context_hash : null;
                    if (context !== this.unverifiedContext) {
                        this.unverifiedContext = context;
                        this.unverifiedSignature = context ? signature : null;
                    }
                    this.contextVerified = false;
                    this.contextChanged = Boolean(this.unverifiedSignature && this.unverifiedSignature !== current);
                }
            } catch (_) {
                if (request !== this.stateRequest || name !== widgetValue(this.node, "library")) return;
                this.stateUnavailable = true;
                this.contextVerified = false;
            }
        }
        if (render) this.render();
    }

    cardStatus(card) {
        if (!this.autonomousToggle || !Boolean(widgetValue(this.node, "autonomous"))) {
            return String(card.analysis_status || "PENDING");
        }
        const entry = this.autonomousState?.cards?.[card.card_id];
        if (entry?.status) return entry.status;
        return this.autonomousState && !this.stateUnavailable ? "PENDING" : "UNKNOWN";
    }

    pickFiles() {
        this.fileInput.value = "";
        this.fileInput.click();
    }

    async upload(fileList) {
        if (!fileList || !fileList.length || this.uploading) return;
        const name = ensureGalleryId(this.node);
        if (!name) return;
        const files = Array.from(fileList);
        let added = 0;
        let current = null;
        this.uploading = true;
        try {
            await postJSON("/create", { library: name });
            for (const file of files) {
                current = file;
                this.setStatus(`Uploading ${added + 1} of ${files.length}: ${file.name}\u2026`);
                const data = await new Promise((resolve, reject) => {
                    const reader = new FileReader();
                    reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
                    reader.onerror = () => reject(new Error(`cannot read ${file.name}`));
                    reader.readAsDataURL(file);
                });
                this.manifest = await postJSON("/add", {
                    library: name, images: [{ filename: file.name, data }],
                });
                added++;
                this.render();
            }
            this.setStatus(`Added ${added} image(s). Descriptions appear after the Vision Director analyses them.`);
        } catch (error) {
            const where = current ? ` Failed at ${current.name}.` : "";
            this.setStatus(`Added ${added} of ${files.length} image(s).${where} ${error.message || error}`, true);
        } finally {
            this.uploading = false;
            if (added) this.syncPhotoLibrary();
        }
    }

    async removeCard(card) {
        const name = widgetValue(this.node, "library");
        if (!name) return;
        if (!window.confirm(`Delete ${this.photoLabel(card.code)} and its image?`)) return;
        try {
            this.manifest = await postJSON("/delete", { library: name, card_ids: [card.card_id] });
            if (this.selectedId === card.card_id) this.selectedId = "";
            this.syncPhotoLibrary();
            this.render();
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    async removeAllCards() {
        const name = widgetValue(this.node, "library");
        const cards = this.manifest?.cards || [];
        if (!name || !cards.length) return;
        if (!window.confirm(`Delete all ${cards.length} photographs and their stored analyses?`)) return;
        try {
            this.manifest = await postJSON("/delete", {
                library: name, card_ids: cards.map((card) => card.card_id),
            });
            this.selectedId = "";
            this.syncPhotoLibrary();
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

    photoLabel(code) {
        return photoNumber(code, photoBatchStart(this.manifest));
    }

    syncPhotoLibrary() {
        const ids = new Set(this.manifest.cards.map(card => card.card_id));
        if (this.photoPlan?.slots.some(slot => !ids.has(slot.card_uuid))) this.receivePhotoPlan(null);
        else this.refreshPhotoControls();
    }

    receivePhotoPlan(plan, bindings = []) {
        if (plan && plan.library_id !== widgetValue(this.node, "library")) return;
        if (this.photoPlan?.scope !== plan?.scope) this.targetSlot = plan?.slots.length === 1 ? 0 : null;
        if (plan?.unconfirmed && plan.slots.length === 1 && !this.selectedId) {
            this.selectedId = plan.slots[0].card_uuid;
        }
        this.photoPlan = plan;
        this.directorBindings = plan?.slots || bindings;
        this.directorSignature = contextSignature(this.node);
        const props = this.node.properties ||= {};
        if (plan) {
            const {adopted, legacy_scopes, ...stable} = plan;
            props.sdPhotoPlan = {plan:stable, signature:this.directorSignature};
            if (adopted) {
                const saved = readJSON(widgetValue(this.node, "photo_choices")) || {};
                const controls = this.photoControls().filter(control => {
                    const old = readJSON(widgetValue(control.node, "photo_overrides"));
                    return legacy_scopes?.includes(old?.scope) && JSON.stringify(old.choices) === JSON.stringify(adopted);
                });
                if (controls.length) {
                    this.node.graph?.beforeChange?.(this.node);
                    saved[plan.scope] ||= adopted;
                    delete saved._legacy;
                    setWidgetValue(this.node, "photo_choices", JSON.stringify(saved));
                    for (const control of controls) setWidgetValue(control.node, "photo_overrides", "");
                    this.node.graph?.afterChange?.(this.node);
                }
            }
        }
        else delete props.sdPhotoPlan;
        this.render();
        this.refreshPhotoControls();
    }

    photoControls() {
        return (this.node.graph?._nodes || []).map(node => node.__sdPhotoReplacement)
            .filter(control => control?.linkedGallery() === this);
    }

    queuedChoices() {
        const saved = readJSON(widgetValue(this.node, "photo_choices")) || {};
        const legacy = this.photoControls().map(control => readJSON(widgetValue(control.node, "photo_overrides")))
            .filter(entry => entry?.scope && entry.choices);
        if (legacy.length) saved._legacy = legacy;
        else delete saved._legacy;
        return Object.keys(saved).length ? JSON.stringify(saved) : "";
    }

    refreshPhotoControls(focusSlot = null) {
        for (const control of this.photoControls()) {
            const slot = control.owner() === this && this.photoPlan?.slots[focusSlot];
            control.render(slot ? slot.time_s : control.preview.previewTime);
        }
    }

    targetPhoto(index) {
        this.targetSlot = index;
        this.renderDetail();
        this.refreshPhotoControls(index);
    }

    choices(scope = this.photoPlan?.scope) {
        return readJSON(widgetValue(this.node, "photo_choices"))?.[scope] || {};
    }

    choosePhoto(index, id, plan = this.photoPlan) {
        const slot = plan?.slots[index];
        const card = this.manifest?.cards.find(c => c.card_id === id && c.enabled !== false);
        if (!slot || !card || plan.library_id !== this.manifest.library_id ||
            plan.library_id !== widgetValue(this.node, "library")) return;
        const saved = readJSON(widgetValue(this.node, "photo_choices")) || {};
        delete saved._legacy;
        const choices = {...saved[plan.scope]};
        if (id === slot.card_uuid) delete choices[index];
        else choices[index] = {id, sha256:card.sha256};
        if (Object.keys(choices).length) saved[plan.scope] = choices;
        else delete saved[plan.scope];
        const graph = this.node.graph;
        graph?.beforeChange?.(this.node);
        if (plan.unconfirmed) {
            for (const control of this.photoControls()) {
                const old = readJSON(widgetValue(control.node, "photo_overrides"));
                if (plan.unconfirmed.includes(old?.scope)) setWidgetValue(control.node, "photo_overrides", "");
            }
            delete plan.unconfirmed;
            if (this.node.properties?.sdPhotoPlan) delete this.node.properties.sdPhotoPlan.plan.unconfirmed;
        }
        setWidgetValue(this.node, "photo_choices", Object.keys(saved).length ? JSON.stringify(saved) : "");
        this.targetSlot = index;
        graph?.afterChange?.(this.node);
        this.render();
        this.refreshPhotoControls(index);
    }

    assignmentsFor(card) {
        if (!this.photoPlan) return (this.directorBindings || []).filter(item => item.card_uuid === card.card_id);
        if (this.photoPlan.library_id !== this.manifest?.library_id) return [];
        const choices = this.choices();
        return this.photoPlan.slots.flatMap((slot, index) => {
            const choice = choices[index];
            return (choice?.id || slot.card_uuid) === card.card_id ? [{...slot, index, manual:!!choice}] : [];
        });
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
            `${cards.length} photograph${cards.length === 1 ? "" : "s"}`
            + (this.autonomousToggle && widgetValue(this.node, "autonomous") && !this.autonomousState ? "" : ` \u00b7 ${analyzed} analyzed`)
            + (failed ? ` \u00b7 ${failed} failed` : "")
            + (review ? ` \u00b7 ${review} review` : "")
            + (pending ? ` \u00b7 ${pending} awaiting analysis` : "")
            + (this.stateUnavailable ? " \u00b7 status update unavailable; click ↻ to retry"
                : this.autonomousState?.context_hash && !this.contextVerified ? " \u00b7 last run; current inputs unverified" : "")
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
        const assignments = this.assignmentsFor(card);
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
        ].join(";"), this.photoLabel(card.code));
        code.title = card.code;
        wrapper.title = card.code;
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
            const first = assignments.find(item => item.index === this.targetSlot) || assignments[0];
            const badge = make(this.photoPlan ? "button" : "span", "position:absolute;right:4px;bottom:4px;color:#ffe29a;background:#342b17;font:700 10px sans-serif;padding:2px 4px;border-radius:3px", `${first.shot_id} · ${Number(first.time_s).toFixed(2)}s · ${first.role}${first.manual ? " · Ваш выбор" : ""}${assignments.length > 1 ? " (+" + (assignments.length - 1) + ")" : ""}`);
            badge.title = assignments.map((item) => `${item.shot_id} · ${Number(item.time_s).toFixed(2)}s · ${item.role}`).join("\n");
            if (this.photoPlan) {
                badge.type = "button";
                badge.addEventListener("click", event => {
                    event.stopPropagation();
                    this.selectedId = card.card_id;
                    this.targetPhoto(first.index);
                    this.render();
                });
            }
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
        const label = make("span", "font:700 11px ui-sans-serif,system-ui,sans-serif;color:#7fc7ff", this.photoLabel(card.code));
        label.title = card.code;
        head.append(label);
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
        const assignments = this.assignmentsFor(card);
        if (assignments.length) detail += "\n\n" + assignments.map((item) => `${item.shot_id} · ${Number(item.time_s).toFixed(2)}s · ${item.role}${item.manual ? " · Ваш выбор" : ""}`).join("\n");
        const text = make("div", "white-space:pre-wrap", detail);
        this.detail.append(head);
        if (this.photoPlan && this.photoPlan.library_id === manifest.library_id) this.photoActions(card);
        this.detail.append(text);
        if (entry?.key && this.autonomousToggle && widgetValue(this.node, "autonomous")
            && !this.contextChanged && !this.stateUnavailable && !this.autonomousState.busy && !this.reviewSaving) {
            this.addReviewControls(head, card, entry);
        }
    }

    photoActions(card) {
        const slots = this.photoPlan.slots;
        const group = make("div", "display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:4px 0 8px");
        const describe = slot => `${slot.shot_id} · кадр ${slot.frame} · ${slot.time_s.toFixed(2)}s · ${slot.role}`;
        const choices = this.choices();
        const codes = new Map(this.manifest.cards.map(c => [c.card_id, c.code]));
        const currentCode = (slot, i) => codes.get(choices[i]?.id) || slot.code;
        if (slots.length > 1) {
            const select = make("select", `font:${SMALL};background:${PANEL};color:${COLOR};max-width:100%`);
            select.setAttribute("aria-label", "Ключ раскадровки");
            select.append(new Option("Выберите ключ раскадровки", ""));
            slots.forEach((slot, i) => select.append(new Option(`${describe(slot)} · ${this.photoLabel(currentCode(slot, i))}`, String(i))));
            select.value = this.targetSlot == null ? "" : String(this.targetSlot);
            select.addEventListener("change", () => {
                this.targetPhoto(select.value === "" ? null : Number(select.value));
            });
            group.append(select);
        }
        const index = this.targetSlot;
        const slot = slots[index];
        if (slot) {
            const choice = choices[index];
            const current = currentCode(slot, index);
            if (current !== card.code && card.enabled !== false) {
                group.append(this.button(`Заменить ${this.photoLabel(current)} на ${this.photoLabel(card.code)} · ${describe(slot)}`,
                    () => this.choosePhoto(index, card.card_id), "Применить к промпту и ключу при следующем Run"));
            }
            if (choice) group.append(this.button(`Вернуть выбор раскадровщика · ${this.photoLabel(slot.code)}`,
                () => this.choosePhoto(index, slot.card_uuid), describe(slot)));
            else if (this.photoPlan.unconfirmed) group.append(this.button(`Оставить выбор раскадровщика · ${this.photoLabel(slot.code)}`,
                () => this.choosePhoto(index, slot.card_uuid), describe(slot)));
        }
        this.detail.append(group);
    }

    addReviewControls(head, card, entry) {
        const subjects = entry.analysis?.subjects || entry.review_subjects || [];
        const characters = (this.autonomousState.characters || []).filter(c => c.char_id);
        const submit = async (action, assignments) => {
            if (this.reviewSaving) return;
            this.reviewSaving = true;
            try {
                await postJSON("/review", { action, assignments, library: this.manifest.library_id,
                    card_id: card.card_id, context_hash: this.autonomousState.context_hash,
                    key: entry.key, source_hash: entry.source_hash });
                this.receivePhotoPlan(null);
                this.reviewSaving = false;
                await this.refresh();
                this.setStatus(action === "retry" ? `${this.photoLabel(card.code)}: queued for analysis on the next Run.`
                    : `${this.photoLabel(card.code)}: character assignment saved.`);
            } catch (error) {
                this.setStatus(String(error.message || error), true);
            } finally {
                this.reviewSaving = false;
            }
        };
        if (entry.source_hash && subjects.length && characters.length) {
            head.append(this.button("SET CHARACTERS", () => {
                const panel = make("div", "display:grid;gap:4px;padding:3px 0");
                const fields = subjects.map((s, index) => {
                    const row = make("label", "display:flex;align-items:center;gap:6px;min-width:0");
                    const position = [s.screen_position, ...(Array.isArray(s.identity_evidence) ? s.identity_evidence.slice(0, 1) : [])]
                        .filter(v => typeof v === "string" && v.trim()).join(" · ");
                    row.append(make("span", "flex:1", `Person ${index + 1}${position ? ": " + position : ""}`));
                    const select = make("select", "max-width:48%;color:inherit;background:#161b22;font:inherit");
                    select.append(new Option(s.char_id ? "Keep: " + (characters.find(c => c.char_id === s.char_id)?.name || s.char_id)
                        : "Choose character…", ""));
                    for (const c of characters) {
                        select.append(new Option(c.name && c.name !== c.char_id ? `${c.name} (${c.char_id})` : c.char_id, c.char_id));
                    }
                    row.append(select);
                    panel.append(row);
                    return select;
                });
                const save = this.button("SAVE", () => {
                    const changes = fields.flatMap((f, index) => f.value ? [{subject:index, char_id:f.value}] : []);
                    if (changes.length) submit("assign", changes);
                });
                save.disabled = true;
                panel.addEventListener("change", () => { save.disabled = !fields.some(f => f.value); });
                const actions = make("div", "display:flex;gap:4px");
                actions.append(save, this.button("CANCEL", () => this.renderDetail()));
                panel.append(actions);
                this.detail.replaceChildren(panel);
                this.detail.scrollTop = 0;
            }, "Choose a scene character for a specific person in this photo"));
        }
        if (["FAILED", "REVIEW", "ANALYZED"].includes(entry.status)) {
            head.append(this.button("RETRY PHOTO", () => {
                if (window.confirm(`Analyze ${this.photoLabel(card.code)} again on the next Run? This replaces its current description and manual assignments.`)) {
                    submit("retry");
                }
            }, "Request a fresh description of this photo on the next Run"));
        }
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
        this.widget.computeLayoutSize = () => ({ minHeight: 74, maxHeight: 74, minWidth: 320 });
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:4px", "width:100%",
            "box-sizing:border-box", "padding:4px 8px", "overflow-y:auto", `color:${COLOR}`, `font:${FONT}`,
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
        this.previewEnabled = this.source === "execution";
        this.segments = [];
        this.images = new Map();
        this.previewTime = 0;
        this.pinned = false;
        this.dragging = false;
        this.raf = 0;
        this.root = this.build();
        this.widget = node.addDOMWidget("keyframe_timeline", "KEYFRAME_TIMELINE", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.layoutHeight = this.source === "execution" ? 224 : 150;
        this.widget.computeLayoutSize = () => ({ minHeight: this.layoutHeight, minWidth: 320 });
        this.root.style.setProperty("--comfy-widget-min-height", this.layoutHeight + "px");
        if (this.source === "execution") {
            this.resizeObserver = new ResizeObserver((entries) => {
                const width = entries[0].contentRect.width;
                if (Math.abs(width - (this.observedWidth || 0)) < 1) return;
                this.observedWidth = width;
                this.updatePreviewSize();
            });
            this.resizeObserver.observe(this.root);
            const previousRemoval = node.onRemoved;
            node.onRemoved = (...args) => {
                this.resizeObserver.disconnect();
                if (this.raf) cancelAnimationFrame(this.raf);
                this.images.clear();
                return previousRemoval?.apply(node, args);
            };
        }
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
        this.preview = make("div", "position:relative;flex:0 0 auto;align-self:center;width:100%;max-width:640px;aspect-ratio:16/9;max-height:360px;background:#090c10;overflow:hidden;border-radius:5px");
        this.previewImage = make("div", "position:absolute;inset:0;display:flex;align-items:center;justify-content:center");
        this.previewInfo = make("div", "position:absolute;left:0;right:0;bottom:0;padding:4px 8px;background:#10151dcc;color:" + COLOR + ";font:" + SMALL + ";white-space:nowrap;overflow:hidden;text-overflow:ellipsis", "No applied photo");
        this.preview.append(this.previewImage, this.previewInfo);
        this.controls = make("div", "display:flex;align-items:center;justify-content:center;gap:6px;flex:0 0 auto");
        const button = (label, title, action) => {
            const element = make("button", "font:" + SMALL + ";color:" + COLOR + ";background:" + PANEL + ";border:1px solid " + BORDER + ";border-radius:4px;padding:2px 8px;cursor:pointer", label);
            element.type = "button";
            element.title = title;
            element.addEventListener("click", (event) => { event.preventDefault(); action(); });
            return element;
        };
        this.previousButton = button("◀", "Previous keyframe", () => this.stepPreview(-1));
        this.nextButton = button("▶", "Next keyframe", () => this.stepPreview(1));
        this.toggleButton = button("PREVIEW ON", "Toggle photo preview", () => {
            this.previewEnabled = !this.previewEnabled;
            this.preview.style.display = this.previewEnabled ? "block" : "none";
            this.toggleButton.textContent = "PREVIEW " + (this.previewEnabled ? "ON" : "OFF");
            this.updatePreviewSize(true);
        });
        this.controls.append(this.previousButton, this.nextButton, this.toggleButton);
        if (this.source !== "execution") {
            this.preview.style.display = "none";
            this.controls.style.display = "none";
        }
        this.track = make("div", [
            "position:relative", "flex:0 0 auto", "height:132px", "min-height:132px",
            "width:100%", "max-width:100%", "min-width:0", "box-sizing:border-box",
            "border-radius:6px", "overflow:hidden",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "display:none",
        ].join(";"));
        if (this.source === "execution") {
            this.track.style.touchAction = "none";
            this.track.addEventListener("pointerdown", (event) => {
                if (event.button !== 0) return;
                this.dragging = true;
                this.pinned = true;
                this.track.setPointerCapture(event.pointerId);
                this.queuePlayhead(event.clientX);
                event.preventDefault();
            });
            this.track.addEventListener("pointermove", (event) => {
                if (this.dragging || !this.pinned) this.queuePlayhead(event.clientX);
            });
            const endDrag = () => { this.dragging = false; };
            this.track.addEventListener("pointerup", endDrag);
            this.track.addEventListener("pointercancel", endDrag);
            this.track.addEventListener("lostpointercapture", endDrag);
        }
        this.scaleNote = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.details = make("details", "flex:1 1 auto;min-height:0;overflow-y:auto");
        this.detailsSummary = make("summary", `font:${SMALL};color:${MUTED};cursor:pointer`, "KEYFRAME DETAILS (0)");
        this.list = make("div", "display:flex;flex-direction:column;gap:5px;padding-top:5px");
        this.details.append(this.detailsSummary, this.list);
        const refresh = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:2px 8px", "cursor:pointer", "align-self:flex-start",
        ].join(";"), "refresh preview");
        refresh.addEventListener("click", (event) => {
            event.preventDefault();
            this.refresh();
        });
        const rules = make("style", "", "@container (max-width: 100px) { .sd-timeline-detail { display:none } } @container (max-width: 65px) { .sd-timeline-thumb { display:none !important } }");
        root.append(rules, this.header, this.preview, this.controls, this.track, this.scaleNote, this.details, refresh);
        return root;
    }

    updatePreviewSize(resizeNode = false) {
        if (!this.widget || this.source !== "execution") return;
        const width = Math.max(0, this.observedWidth || ((this.node.size?.[0] || 420) - 16));
        const previewHeight = this.previewEnabled ? Math.min(width * 9 / 16, 360) : 0;
        const height = 224 + Math.ceil(previewHeight);
        const delta = height - this.layoutHeight;
        if (!delta) return;
        this.layoutHeight = height;
        this.root.style.setProperty("--comfy-widget-min-height", height + "px");
        if (resizeNode && this.node.size && this.node.setSize) {
            this.node.setSize([this.node.size[0], Math.max(180, this.node.size[1] + delta)]);
            this.node.setDirtyCanvas?.(true, true);
        }
    }

    queuePlayhead(clientX) {
        const rect = this.track.getBoundingClientRect();
        if (!rect.width || !(this.duration > 0)) return;
        this.pendingTime = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * this.duration;
        if (this.raf) return;
        this.raf = requestAnimationFrame(() => {
            this.raf = 0;
            this.showTime(this.pendingTime);
            if (this.pinned) this.onKeyNavigation?.(this.currentGuide);
        });
    }

    showTime(time) {
        if (!(this.duration > 0)) return;
        this.previewTime = Math.max(0, Math.min(this.duration, time));
        if (this.playhead) this.playhead.style.left = "calc(" + (this.previewTime / this.duration * 100) + "% - " + (this.previewTime / this.duration * 2) + "px)";
        const segment = this.segments.find((item) => this.previewTime >= item.start && this.previewTime < item.end)
            || (this.previewTime === this.duration ? this.segments.findLast((item) => item.end === this.duration) : null);
        const frame = this.fps > 0 && this.frameCount > 0
            ? Math.min(Math.floor(this.previewTime * this.fps + 1e-8), this.frameCount - 1) : null;
        this.currentGuide = segment?.keys.findLast(key => key.frame_index <= frame) || segment?.guide || null;
        this.onGuideSelected?.(this.currentGuide);
        if (!segment) {
            this.previewImage.replaceChildren();
            this.currentImage = null;
            this.previewInfo.textContent = "No photo · " + this.previewTime.toFixed(3) + " s";
            return;
        }
        const image = this.images.get(segment.identity);
        if (image && image !== this.currentImage) {
            this.previewImage.replaceChildren(image);
            this.currentImage = image;
        }
        this.previewInfo.title = segment.code;
        this.previewInfo.textContent = photoNumber(segment.code, this.timeline?.batch_first_number) + " | " + (segment.shot || "shot n/a") + " | "
            + this.previewTime.toFixed(3) + " s | " + (frame === null ? "Frame n/a" : "Frame " + String(frame).padStart(3, "0"));
    }

    stepPreview(direction) {
        if (this.stepPlannedKey) return this.stepPlannedKey(direction);
        if (!this.segments.length) return;
        const keys = this.segments.flatMap(segment => segment.keys);
        const timeOf = key => this.fps > 0 ? key.frame_index / this.fps : key.start_s;
        const key = this.currentGuide ? keys[keys.indexOf(this.currentGuide) + direction]
            : direction > 0 ? keys.find(k => timeOf(k) >= this.previewTime)
            : keys.findLast(k => timeOf(k) < this.previewTime);
        if (!key) return;
        this.pinned = true;
        this.showTime(timeOf(key));
        this.onKeyNavigation?.(this.currentGuide);
    }

    preparePreview(segments, libraryId, duration, fps, frameCount) {
        this.segments = segments;
        this.duration = duration;
        this.fps = fps;
        this.frameCount = Number.isFinite(frameCount) && frameCount > 0 ? Math.floor(frameCount)
            : (fps > 0 ? Math.ceil(duration * fps) : 0);
        this.images.clear();
        this.currentImage = null;
        this.previewImage.replaceChildren();
        for (const segment of segments) {
            if (this.images.has(segment.identity) || !libraryId || !segment.identity) continue;
            const image = new Image();
            image.style.cssText = "width:100%;height:100%;object-fit:contain;display:block";
            image.alt = segment.code;
            const query = new URLSearchParams({ library: libraryId, card: segment.identity });
            image.src = api.apiURL(ROUTE + "/image?" + query.toString());
            this.images.set(segment.identity, image);
        }
        this.pinned = false;
        this.showTime(0);
    }

    clear(message) {
        this.currentGuide = null;
        this.onGuideSelected?.(null);
        this.track.style.display = "none";
        this.track.replaceChildren();
        if (this.raf) cancelAnimationFrame(this.raf);
        this.raf = 0;
        this.segments = [];
        this.duration = 0;
        this.images.clear();
        this.currentImage = null;
        this.previewImage.replaceChildren();
        this.previewInfo.textContent = "No applied photo";
        this.scaleNote.textContent = "";
        this.list.replaceChildren();
        this.detailsSummary.textContent = "KEYFRAME DETAILS (0)";
        this.header.textContent = message || "Waiting for the Keyframe Control result\u2026";
    }

    applyTimeline(document) {
        this.currentGuide = null;
        this.onGuideSelected?.(null);
        if (typeof document === "string") document = readJSON(document);
        if (!document || typeof document !== "object") {
            this.timeline = null;
            this.clear("No keyframe timeline result.");
            return;
        }
        this.timeline = document;
        if (this.raf) cancelAnimationFrame(this.raf);
        this.raf = 0;
        this.segments = [];
        this.duration = 0;
        this.images.clear();
        this.currentImage = null;
        this.previewImage.replaceChildren();
        this.previewInfo.textContent = "No applied photo";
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
        const libraryId = String(document.library_id || "");
        const applied = guides.filter((guide) => guide.status === "APPLIED");
        const shots = Array.isArray(document.shots) ? document.shots : [];
        const take = document.take && typeof document.take === "object" ? document.take : {};
        let duration = Number(take.duration_s);
        const fps = Number(take.fps);
        if (!(Number.isFinite(duration) && duration > 0) && Number(take.frame_count) > 0 && fps > 0) {
            duration = Number(take.frame_count) / fps;
        }
        const photos = new Set(applied.map((guide) => guide.card_id || guide.code));
        const shotCount = shots.length || new Set(applied.map((guide) => guide.shot_id).filter(Boolean)).size;
        this.header.textContent = `${photos.size} PHOTOS · ${applied.length} KEYS · ${shotCount} SHOTS · `
            + (duration > 0 ? `${duration.toFixed(2)}s` : "duration n/a");
        this.detailsSummary.textContent = `KEYFRAME DETAILS (${guides.length})`;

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

        const timeOf = (guide) => Number.isFinite(Number(guide.frame_index)) && fps > 0
            ? Number(guide.frame_index) / fps : Number(guide.start_s);
        const valid = applied.filter((guide) => Number.isFinite(timeOf(guide)))
            .sort((a, b) => timeOf(a) - timeOf(b));
        const scaleable = Number.isFinite(duration) && duration > 0;
        if (scaleable) {
            this.track.style.display = "block";
            const pct = (time) => Math.max(0, Math.min(100, time / duration * 100));
            const shotTrack = make("div", "position:absolute;inset:0 0 auto;height:24px;overflow:hidden");
            const clips = make("div", "position:absolute;top:24px;left:0;right:0;height:72px;overflow:hidden");
            const ruler = make("div", `position:absolute;top:96px;left:0;right:0;bottom:0;border-top:1px solid ${BORDER};overflow:hidden`);
            this.track.append(shotTrack, clips, ruler);
            for (const shot of shots) {
                const start = Number(shot.start_s), end = Number(shot.end_s);
                if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
                const block = make("div", `position:absolute;left:${pct(start)}%;width:${pct(end)-pct(start)}%;height:100%;box-sizing:border-box;border-left:2px solid #dfe7ed;border-right:1px solid ${BORDER};background:#303c4b;overflow:hidden;white-space:nowrap;font:${SMALL};padding:4px`, String(shot.shot_id || "SHOT"));
                block.title = `${shot.shot_id || "SHOT"} · ${start.toFixed(3)}–${end.toFixed(3)} s${start > 0 ? " · CUT" : ""}`;
                shotTrack.append(block);
            }
            const segments = [];
            valid.forEach((guide, index) => {
                const start = Math.max(0, Math.min(duration, timeOf(guide)));
                const shot = shots.find((item) => item.shot_id === guide.shot_id);
                const shotEnd = Number(shot?.end_s);
                const end = Math.max(start, Math.min(duration, valid[index + 1] ? timeOf(valid[index + 1]) : duration,
                    Number.isFinite(shotEnd) ? shotEnd : duration));
                const code = String(guide.code || guide.card_id || "?");
                const identity = guide.card_id || code;
                const previous = segments.at(-1);
                if (previous && previous.identity === identity && previous.shot === guide.shot_id && Math.abs(previous.end-start) < 1e-6) {
                    previous.end = end;
                    previous.keys.push(guide);
                } else segments.push({start, end, code, identity, shot:guide.shot_id, keys:[guide], guide});
            });
            for (const segment of segments) {
                let hash = 0;
                for (const char of String(segment.identity)) hash = (Math.imul(hash, 31) + char.charCodeAt(0)) >>> 0;
                const hue = hash % 360;
                const clip = make("div", `position:absolute;left:${pct(segment.start)}%;width:${pct(segment.end)-pct(segment.start)}%;height:72px;box-sizing:border-box;overflow:hidden;border:1px solid hsl(${hue} 55% 60%);background:hsl(${hue} 35% 23%);container-type:inline-size`);
                clip.title = `${segment.code} · ${segment.shot || "shot n/a"} · ${segment.start.toFixed(3)}–${segment.end.toFixed(3)} s · frames ${segment.keys.map((g) => g.frame_index).join(", ")} (interval between keys)`;
                const content = make("div", "height:100%;display:flex;align-items:center;gap:4px;overflow:hidden;min-width:0");
                const thumb = thumbnail(libraryId, segment.guide.card_id || segment.code, {width:"52px",height:"48px"});
                thumb.className = "sd-timeline-thumb";
                const label = make("div", "min-width:0;overflow:hidden;white-space:nowrap;font:700 10px ui-sans-serif,system-ui,sans-serif", photoNumber(segment.code, document.batch_first_number));
                const detail = make("div", `font:${SMALL};white-space:nowrap`, `${segment.start.toFixed(3)}–${segment.end.toFixed(3)}s`);
                detail.className = "sd-timeline-detail";
                label.append(detail);
                content.append(thumb, label);
                clip.append(content);
                for (const key of segment.keys) {
                    const relative = segment.end > segment.start ? (timeOf(key)-segment.start)/(segment.end-segment.start)*100 : 0;
                    const mark = make("div", `position:absolute;left:${Math.max(0,Math.min(100,relative))}%;bottom:0;width:2px;height:12px;background:white;pointer-events:none`);
                    mark.title = `Frame ${key.frame_index}`;
                    clip.append(mark);
                }
                clips.append(clip);
            }
            for (const shot of shots) {
                const start = Number(shot.start_s);
                if (start > 0 && start < duration) clips.append(make("div", `position:absolute;left:${pct(start)}%;top:0;bottom:0;width:2px;background:#fff;pointer-events:none`));
            }
            for (const guide of ordered.filter((g) => g.status !== "APPLIED" && Number.isFinite(timeOf(g)))) {
                const mark = make("div", `position:absolute;left:${pct(timeOf(guide))}%;top:0;width:3px;height:100%;background:#ff5656`);
                mark.title = `${guide.code || guide.card_id || "?"} · ${guide.status} · ${guide.reason || ""}`;
                clips.append(mark);
            }
            for (let second = 0; second <= duration; second++) {
                const tick = make("div", `position:absolute;left:${pct(second)}%;top:0;height:6px;border-left:1px solid ${MUTED}`);
                ruler.append(tick);
                if (second > 0 && second < duration) {
                    tick.append(make("span", `position:absolute;top:7px;left:2px;font:10px ui-sans-serif,system-ui,sans-serif;color:${MUTED}`, String(second)));
                }
            }
            ruler.append(make("div", `position:absolute;left:2px;bottom:2px;font:${SMALL};color:${MUTED}`, "0.000"),
                make("div", `position:absolute;right:2px;bottom:2px;font:${SMALL};color:${MUTED}`, duration.toFixed(3)));
            if (this.source === "execution") {
                this.playhead = make("div", "position:absolute;left:0;top:0;bottom:0;width:2px;background:#ff4141;pointer-events:none;z-index:5");
                const triangle = make("div", "position:absolute;top:0;left:-5px;width:0;height:0;border-left:6px solid transparent;border-right:6px solid transparent;border-top:9px solid #ff4141");
                this.playhead.append(triangle);
                this.track.append(this.playhead);
                this.preparePreview(segments, libraryId, duration, fps, Number(take.frame_count));
            }
            this.scaleNote.textContent = "Segments show intervals between keys; they do not represent image influence.";
        } else {
            this.scaleNote.textContent = "Duration unavailable; keyframes are listed without a scaled timeline.";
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
                String(photoNumber(guide.code, document.batch_first_number) || guide.card_id || "?")));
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
            if (this.stepPlannedKey) return this.stepPlannedKey(0);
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
                `${time}  \u00b7  ${frame}  \u00b7  ${binding.shot_id}  \u00b7  ${photoNumber(code, photoBatchStart(library))}`));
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
        target.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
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
                "padding:0 10px", `color:${COLOR}`, `font:${FONT}`, "overflow:hidden",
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
                    // ComfyUI subtracts twice this margin from the allocated height.
                    margin: 0,
                    serialize: false,
                    hideOnZoom: false,
                    getValue: () => "",
                    setValue: () => {},
                });
            headerWidget.serialize = false;
            const updateSize = () => {
                const height = section.diagnostics && !section.collapsed ? 170 : 28;
                root.style.setProperty("--comfy-widget-min-height", `${height}px`);
                root.style.setProperty("--comfy-widget-max-height", `${height}px`);
                headerWidget.computeLayoutSize = () => ({ minHeight: height, maxHeight: height, minWidth: 320 });
            };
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
        section.content.style.display = section.diagnostics && !collapsed ? "flex" : "none";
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
