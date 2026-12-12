import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// SpatialDirector Cinematic Keyframes: the gallery and the resolved timeline preview.
// Both widgets are interface only. Nothing here encodes, measures or attaches a guide; the nodes do
// that on the server, from the manifest on disk and from DEBUG_DATA.

const LIBRARY_NODE = "SpatialDirectorShotLibrary";
const CONTROL_NODE = "SpatialDirectorCinematicKeyframeControl";
const RESOLVER_NODE = "SpatialDirectorKeyframeResolver";
const VISION_NODE = "SpatialDirectorVisionDirector";
const KEYFRAME_NODES = [LIBRARY_NODE, RESOLVER_NODE, CONTROL_NODE, VISION_NODE];
const RECOVERY_FLAG = "SpatialDirector.KeyframeNodes.recovered";
const ROUTE = "/spatial_director/shot_library";
const FONT = "12px ui-sans-serif, system-ui, sans-serif";
const SMALL = "11px ui-sans-serif, system-ui, sans-serif";
const COLOR = "#dbe3ec";
const MUTED = "#8b97a5";
const PANEL = "#161b22";
const BORDER = "#2c3642";
const ON_GREEN = "#1f6f3f";
const OFF_RED = "#7a2f2f";

function make(tag, css, text) {
    const element = document.createElement(tag);
    if (css) element.style.cssText = css;
    if (text != null) element.textContent = text;
    return element;
}

// --- stale node definitions ------------------------------------------------------------------------------------------
//
// ComfyUI fetches /object_info once per page load and registers it. A page that was opened before a
// custom node pack changed keeps the node list it fetched. Recover once per session with the same
// action as "Refresh Node Definitions".

function missingKeyframeNodes() {
    const registered = globalThis.LiteGraph?.registered_node_types;
    if (!registered) return [];
    if (Object.keys(registered).length < 100) {
        return [];
    }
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

async function call(path, options) {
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

function postJSON(path, body) {
    return call(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
    });
}

function widget(node, name) {
    return node.widgets?.find((entry) => entry.name === name);
}

function widgetValue(node, name) {
    const target = widget(node, name);
    return target ? target.value : "";
}

function setWidgetValue(node, name, value) {
    const target = widget(node, name);
    if (!target) return;
    target.value = value;
    target.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

function hideWidget(node, name) {
    const target = widget(node, name);
    if (!target) return;
    target.hidden = true;
    target.computeSize = () => [0, -4];
}

function readJSON(text) {
    if (!text || typeof text !== "string") return null;
    try {
        return JSON.parse(text);
    } catch (error) {
        return null;
    }
}

function newGalleryId() {
    const raw = globalThis.crypto?.randomUUID?.()
        || `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
    return "g" + raw.replace(/[^a-zA-Z0-9]/g, "");
}

function ensureGalleryId(node) {
    const target = widget(node, "library");
    if (!target) return "";
    if (!String(target.value || "").trim()) {
        target.value = newGalleryId();
        node.setDirtyCanvas?.(true, true);
    }
    return String(target.value).trim();
}

function thumbnail(library, code) {
    const wrapper = make("div", `width:132px;height:88px;flex:0 0 auto;background:#0e1217;border:1px solid ${BORDER};`
        + "border-radius:6px;overflow:hidden;display:flex;align-items:center;justify-content:center");
    const query = new URLSearchParams({ library: library || "", card: code || "", size: "thumb" });
    const image = document.createElement("img");
    image.src = api.apiURL(`${ROUTE}/image?${query.toString()}`);
    image.loading = "lazy";
    image.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;display:block";
    image.addEventListener("error", () => {
        image.remove();
        wrapper.textContent = "no image";
        wrapper.style.cssText += `color:${MUTED};font:${SMALL};`;
    });
    wrapper.appendChild(image);
    return wrapper;
}

// --- the gallery -----------------------------------------------------------------------------------------------------

class ShotGallery {
    constructor(node) {
        this.node = node;
        this.manifest = null;
        this.busy = false;
        ensureGalleryId(node);
        this.root = this.build();
        this.widget = node.addDOMWidget("shot_gallery", "SHOT_GALLERY", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: 460, minWidth: 380 });
        setTimeout(() => {
            hideWidget(node, "library");
            hideWidget(node, "enabled");
            ensureGalleryId(node);
            node.setSize?.([Math.max(node.size?.[0] || 380, 400),
                Math.max(node.size?.[1] || 520, 620)]);
            this.refresh();
        }, 0);
        this.refresh();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:8px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:8px", `color:${COLOR}`, `font:${FONT}`,
            "overflow:hidden",
        ].join(";"));
        root.style.setProperty("--comfy-widget-min-height", "460px");

        const bar = make("div", "display:flex;gap:6px;align-items:center;flex:0 0 auto");
        this.toggle = this.button("CINEMATIC KEYFRAMES: ON", () => this.toggleSwitch(),
            "The single shared switch. OFF excludes the gallery from directing.");
        this.toggle.style.fontWeight = "700";
        const addButton = this.button("ADD IMAGES", () => this.pickFiles());
        const reloadButton = this.button("\u21bb", () => this.refresh(), "Reload the gallery");
        bar.append(this.toggle, addButton, reloadButton);

        this.fileInput = document.createElement("input");
        this.fileInput.type = "file";
        this.fileInput.accept = "image/png,image/jpeg,image/webp";
        this.fileInput.multiple = true;
        this.fileInput.style.display = "none";
        this.fileInput.addEventListener("change", () => this.upload(this.fileInput.files));

        this.status = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.grid = make("div", [
            "flex:1 1 auto", "overflow-y:auto", "display:flex", "flex-direction:column",
            "gap:8px", "padding-right:2px", "min-height:120px",
        ].join(";"));

        root.append(bar, this.status, this.grid, this.fileInput);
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
            onClick();
        });
        return element;
    }

    syncSwitch() {
        const on = Boolean(widgetValue(this.node, "enabled"));
        this.toggle.textContent = `CINEMATIC KEYFRAMES: ${on ? "ON" : "OFF"}`;
        this.toggle.style.background = on ? ON_GREEN : OFF_RED;
        this.toggle.style.borderColor = on ? "#3fbf74" : "#c45a5a";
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
            this.render();
        } catch (error) {
            this.manifest = null;
            this.render();
            this.setStatus(String(error.message || error), true);
        }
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

    render() {
        this.grid.replaceChildren();
        this.syncSwitch();
        const manifest = this.manifest;
        if (!manifest) {
            this.setStatus("The gallery folder is created automatically when the first image is added.");
            return;
        }
        const cards = manifest.cards || [];
        const active = cards.filter((card) => card.enabled !== false).length;
        const pending = cards.filter((card) => (card.analysis_status || "PENDING") !== "COMPLETE").length;
        this.setStatus(`${cards.length} photograph(s), ${active} active, ${pending} awaiting analysis`
            + ` \u00b7 revision ${manifest.revision ?? 0}`
            + ` \u00b7 content ${manifest.content_revision ?? 0}`
            + ` \u00b7 analysis ${manifest.analysis_revision ?? 0}`);
        if (!cards.length) {
            this.grid.append(make("div", `color:${MUTED};font:${SMALL};padding:6px;`
                + "border:1px dashed " + BORDER + ";border-radius:8px;text-align:center",
                "Drop photographs here or use ADD IMAGES."));
            return;
        }
        for (const card of cards) this.grid.append(this.cardElement(card, manifest));
    }

    description(card) {
        const analysis = card.analysis && typeof card.analysis === "object" ? card.analysis : {};
        return String(analysis.description || card.description || "").trim();
    }

    cardElement(card, manifest) {
        const row = make("div", [
            "display:flex", "gap:8px", "align-items:flex-start", "padding:6px",
            `background:${PANEL}`, `border:1px solid ${card.enabled !== false ? BORDER : "#20262e"}`,
            "border-radius:7px", "opacity:" + (card.enabled !== false ? "1" : "0.62"),
        ].join(";"));

        row.append(thumbnail(manifest.library_id, card.code));

        const body = make("div", "flex:1 1 auto;display:flex;flex-direction:column;gap:4px;min-width:0");
        const head = make("div", "display:flex;gap:6px;align-items:center");
        head.append(make("span", [
            "font:700 12px ui-sans-serif,system-ui,sans-serif", "color:#7fc7ff",
            "background:#12202c", `border:1px solid ${BORDER}`, "border-radius:4px", "padding:0 5px",
        ].join(";"), card.code));
        const status = String(card.analysis_status || "PENDING");
        head.append(make("span", `font:${SMALL};color:${status === "COMPLETE" ? "#5fd18a" : MUTED}`,
            status));
        head.append(make("span", "flex:1 1 auto"));

        const include = this.button(card.enabled !== false ? "ON" : "OFF",
            () => this.setCardEnabled(card, card.enabled === false),
            "Include or exclude this photograph");
        include.style.color = card.enabled !== false ? "#5fd18a" : MUTED;
        const remove = this.button("\u00d7", () => this.removeCard(card), "Delete this photograph");
        remove.style.color = "#e07a72";
        head.append(include, remove);

        const text = this.description(card);
        const description = make("div", [
            "font:inherit", "white-space:pre-wrap", "word-break:break-word", "min-height:16px",
            `color:${text ? COLOR : MUTED}`,
        ].join(";"), text || "Description waiting for the Vision Director.");
        body.append(head, description);
        row.append(body);
        return row;
    }
}

// --- the resolved timeline preview -----------------------------------------------------------------------------------

class TimelinePreview {
    constructor(node) {
        this.node = node;
        this.root = this.build();
        this.widget = node.addDOMWidget("keyframe_timeline", "KEYFRAME_TIMELINE", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: 150, minWidth: 320 });
        this.refresh();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:6px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:6px 8px", `color:${COLOR}`, `font:${FONT}`,
            "overflow:hidden",
        ].join(";"));
        root.style.setProperty("--comfy-widget-min-height", "150px");
        this.header = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto`, "");
        this.list = make("div", "flex:1 1 auto;overflow-y:auto;display:flex;flex-direction:column;gap:5px");
        const refresh = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:2px 8px", "cursor:pointer", "align-self:flex-start",
        ].join(";"), "refresh preview");
        refresh.addEventListener("click", (event) => {
            event.preventDefault();
            this.refresh();
        });
        root.append(this.header, this.list, refresh);
        return root;
    }

    refresh() {
        const bindings = readJSON(widgetValue(this.node, "keyframe_bindings"));
        const library = readJSON(widgetValue(this.node, "shot_library_json"));
        const debug = readJSON(widgetValue(this.node, "debug_data"));
        this.list.replaceChildren();
        const entries = bindings?.bindings || [];
        if (!entries.length) {
            this.header.textContent = bindings
                ? "No cinematic keyframe selected by the director."
                : "Connect KEYFRAME_BINDINGS to preview the selected cards.";
            return;
        }
        const shots = new Map((debug?.shots || []).map((shot) => [shot.shot_id, shot]));
        const head = `Gallery ${library?.library_id || "?"} r${library?.revision ?? "?"} \u00b7 `
            + `${entries.length} selected`;
        this.header.textContent = head;
        for (const binding of entries) {
            const shot = shots.get(binding.shot_id);
            const code = String(binding.card_id || "").toUpperCase();
            const card = (library?.cards || []).find((entry) => entry.code === code);
            const row = make("div", [
                "display:flex", "gap:8px", "align-items:center", "padding:4px 6px",
                `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:6px",
            ].join(";"));
            if (library?.library_id && code) {
                row.append(thumbnail(library.library_id, code));
            }
            const text = make("div", "display:flex;flex-direction:column;gap:2px;min-width:0");
            const time = shot ? `${Number(shot.start_s).toFixed(3)} s` : "time n/a";
            const frame = shot && Number.isInteger(shot.frame_start)
                ? `Frame ${String(shot.frame_start).padStart(3, "0")}` : "Frame n/a";
            text.append(make("div", `font:${SMALL};color:#7fc7ff`,
                `${time}  \u00b7  ${frame}  \u00b7  ${binding.shot_id}  \u00b7  ${code}`));
            text.append(make("div", `font:${SMALL};color:${MUTED};overflow:hidden;text-overflow:ellipsis;`
                + "white-space:nowrap", card?.description || binding.reason || ""));
            row.append(text);
            this.list.append(row);
        }
    }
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
            // The Vision Director persisted an analysis; every gallery shows the new description.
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
