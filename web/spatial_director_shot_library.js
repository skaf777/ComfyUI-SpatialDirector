import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// SpatialDirector Cinematic Keyframes: the shot library gallery and the resolved timeline preview.
// Both widgets are interface only. Nothing here encodes, measures or attaches a guide; the nodes do
// that on the server, from the manifest on disk and from DEBUG_DATA.

const LIBRARY_NODE = "SpatialDirectorShotLibrary";
const CONTROL_NODE = "SpatialDirectorCinematicKeyframeControl";
const RESOLVER_NODE = "SpatialDirectorKeyframeResolver";
const KEYFRAME_NODES = [LIBRARY_NODE, RESOLVER_NODE, CONTROL_NODE];
const RECOVERY_FLAG = "SpatialDirector.KeyframeNodes.recovered";
const ROUTE = "/spatial_director/shot_library";
const FONT = "12px ui-sans-serif, system-ui, sans-serif";
const SMALL = "11px ui-sans-serif, system-ui, sans-serif";
const COLOR = "#dbe3ec";
const MUTED = "#8b97a5";
const PANEL = "#161b22";
const BORDER = "#2c3642";

function make(tag, css, text) {
    const element = document.createElement(tag);
    if (css) element.style.cssText = css;
    if (text != null) element.textContent = text;
    return element;
}

// --- stale node definitions ------------------------------------------------------------------------------------------
//
// ComfyUI fetches /object_info once per page load and registers it. A page that was opened before a
// custom node pack changed keeps the node list it fetched, and a soft page refresh does not always
// reach this window (the desktop shell ignores the browser reload chord). The backend has the nodes,
// the page does not. Recover once per session with the same action as "Refresh Node Definitions".

function missingKeyframeNodes() {
    const registered = globalThis.LiteGraph?.registered_node_types;
    if (!registered) return [];
    if (Object.keys(registered).length < 100) {
        // The app is still booting; an empty registry is not a stale one.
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
        // The same action as the "Refresh Node Definitions" command; it reports its own progress.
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
        throw new Error(payload?.error || `request failed (${response.status})`);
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

function widgetValue(node, name) {
    const widget = node.widgets?.find((entry) => entry.name === name);
    return widget ? widget.value : "";
}

function setWidgetValue(node, name, value) {
    const widget = node.widgets?.find((entry) => entry.name === name);
    if (!widget) return;
    widget.value = value;
    widget.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

function readJSON(text) {
    if (!text || typeof text !== "string") return null;
    try {
        return JSON.parse(text);
    } catch (error) {
        return null;
    }
}

function thumbnail(library, code) {
    const wrapper = make("div", `width:118px;height:76px;flex:0 0 auto;background:#0e1217;border:1px solid ${BORDER};`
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
        this.libraries = [];
        this.manifest = null;
        this.busy = false;
        this.root = this.build();
        this.widget = node.addDOMWidget("shot_gallery", "SHOT_GALLERY", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: 440, minWidth: 360 });
        this.refresh();
    }

    build() {
        const root = make("div", [
            "display:flex", "flex-direction:column", "gap:8px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:8px", `color:${COLOR}`, `font:${FONT}`,
            "overflow:hidden",
        ].join(";"));
        root.style.setProperty("--comfy-widget-min-height", "440px");

        const bar = make("div", "display:flex;gap:6px;align-items:center;flex:0 0 auto");
        this.select = make("select", [
            "flex:1 1 auto", "min-width:120px", "font:inherit", "color:inherit",
            `background:${PANEL}`, `border:1px solid ${BORDER}`, "border-radius:5px", "padding:3px 6px",
        ].join(";"));
        this.select.addEventListener("change", () => this.onSelect());

        const addButton = this.button("ADD IMAGES", () => this.pickFiles());
        const newButton = this.button("NEW", () => this.createLibrary());
        const reloadButton = this.button("\u21bb", () => this.refresh(), "Refresh the library list");

        this.fileInput = document.createElement("input");
        this.fileInput.type = "file";
        this.fileInput.accept = "image/png,image/jpeg,image/webp";
        this.fileInput.multiple = true;
        this.fileInput.style.display = "none";
        this.fileInput.addEventListener("change", () => this.upload(this.fileInput.files));

        bar.append(this.select, addButton, newButton, reloadButton, this.fileInput);

        this.status = make("div", `font:${SMALL};color:${MUTED};flex:0 0 auto;white-space:pre-wrap`, "");
        this.grid = make("div", [
            "flex:1 1 auto", "overflow-y:auto", "display:flex", "flex-direction:column",
            "gap:8px", "padding-right:2px",
        ].join(";"));

        root.append(bar, this.status, this.grid);
        return root;
    }

    button(label, onClick, title) {
        const element = make("button", [
            `font:${SMALL}`, "color:inherit", `background:${PANEL}`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:3px 8px", "cursor:pointer", "flex:0 0 auto",
        ].join(";"), label);
        if (title) element.title = title;
        element.addEventListener("click", (event) => {
            event.preventDefault();
            onClick();
        });
        return element;
    }

    setStatus(text, isError) {
        this.status.textContent = text || "";
        this.status.style.color = isError ? "#e07a72" : MUTED;
    }

    async refresh() {
        try {
            const payload = await call("/libraries");
            this.libraries = payload?.libraries || [];
            this.fillSelect();
            const wanted = String(widgetValue(this.node, "library") || "").trim();
            if (wanted) {
                this.select.value = wanted;
                await this.load(wanted);
            } else if (this.libraries.length) {
                this.select.value = this.libraries[0].library_id;
                await this.load(this.select.value);
            } else {
                this.manifest = null;
                this.render();
                this.setStatus("No library yet. Use NEW to create one, then ADD IMAGES.");
            }
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    fillSelect() {
        this.select.replaceChildren();
        if (!this.libraries.length) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = "(no library)";
            this.select.appendChild(option);
            return;
        }
        for (const entry of this.libraries) {
            const option = document.createElement("option");
            option.value = entry.library_id;
            option.textContent = `${entry.library_id}  (${entry.enabled}/${entry.cards} on, r${entry.revision})`;
            this.select.appendChild(option);
        }
    }

    async onSelect() {
        const name = this.select.value;
        setWidgetValue(this.node, "library", name);
        await this.load(name);
    }

    async load(name) {
        if (!name) {
            this.manifest = null;
            this.render();
            return;
        }
        try {
            this.manifest = await call(`/manifest?library=${encodeURIComponent(name)}`);
            this.render();
            this.setStatus(`${this.manifest.cards?.length || 0} cards, revision ${this.manifest.revision}.`);
        } catch (error) {
            this.manifest = null;
            this.render();
            this.setStatus(String(error.message || error), true);
        }
    }

    async createLibrary() {
        const name = window.prompt("New shot library name (letters, digits, _ and -):", "LAB03");
        if (!name) return;
        try {
            const manifest = await postJSON("/create", { library: name.trim() });
            setWidgetValue(this.node, "library", manifest.library_id);
            await this.refresh();
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    pickFiles() {
        if (!this.manifest) {
            this.setStatus("Create or select a library before adding images.", true);
            return;
        }
        this.fileInput.value = "";
        this.fileInput.click();
    }

    async upload(fileList) {
        if (!fileList || !fileList.length) return;
        const library = this.manifest?.library_id;
        if (!library) return;
        this.setStatus(`Uploading ${fileList.length} image(s)\u2026`);
        const images = [];
        for (const file of fileList) {
            const data = await new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
                reader.onerror = () => reject(new Error(`cannot read ${file.name}`));
                reader.readAsDataURL(file);
            });
            images.push({
                filename: file.name,
                description: file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "),
                data,
            });
        }
        try {
            this.manifest = await postJSON("/add", { library, images });
            this.render();
            await this.refreshListOnly();
            this.setStatus(`Added ${images.length} image(s). Edit the descriptions under each card.`);
        } catch (error) {
            this.setStatus(String(error.message || error), true);
        }
    }

    async refreshListOnly() {
        try {
            const payload = await call("/libraries");
            this.libraries = payload?.libraries || [];
            const current = this.select.value;
            this.fillSelect();
            if (current) this.select.value = current;
        } catch (error) {
            /* the card list is already current; the dropdown refresh is cosmetic */
        }
    }

    render() {
        this.grid.replaceChildren();
        const manifest = this.manifest;
        if (!manifest) return;
        if (!manifest.cards?.length) {
            this.grid.append(make("div", `color:${MUTED};font:${SMALL};padding:6px`,
                "The library is empty. Use ADD IMAGES."));
            return;
        }
        for (const card of manifest.cards) this.grid.append(this.cardElement(card, manifest));
    }

    cardElement(card, manifest) {
        const row = make("div", [
            "display:flex", "gap:8px", "align-items:flex-start", "padding:6px",
            `background:${PANEL}`, `border:1px solid ${card.enabled ? BORDER : "#20262e"}`,
            "border-radius:7px", "opacity:" + (card.enabled ? "1" : "0.62"),
        ].join(";"));

        row.append(thumbnail(manifest.library_id, card.code));

        const body = make("div", "flex:1 1 auto;display:flex;flex-direction:column;gap:4px;min-width:0");
        const head = make("div", "display:flex;gap:6px;align-items:center");
        head.append(make("span", [
            "font:700 12px ui-sans-serif,system-ui,sans-serif", "color:#7fc7ff",
            "background:#12202c", `border:1px solid ${BORDER}`, "border-radius:4px", "padding:0 5px",
        ].join(";"), card.code));

        const toggle = this.button(card.enabled ? "ON" : "OFF", async () => {
            try {
                this.manifest = await postJSON("/update", {
                    library: manifest.library_id, card_id: card.card_id, enabled: !card.enabled,
                });
                this.render();
                await this.refreshListOnly();
            } catch (error) {
                this.setStatus(String(error.message || error), true);
            }
        }, "Enable or disable this card in the director's catalog");
        toggle.style.color = card.enabled ? "#5fd18a" : MUTED;

        const remove = this.button("\u00d7", async () => {
            if (!window.confirm(`Delete ${card.code} and its image?`)) return;
            try {
                this.manifest = await postJSON("/delete", {
                    library: manifest.library_id, card_ids: [card.card_id],
                });
                this.render();
                await this.refreshListOnly();
            } catch (error) {
                this.setStatus(String(error.message || error), true);
            }
        }, "Delete this card");
        remove.style.color = "#e07a72";

        head.append(make("span", "flex:1 1 auto"), toggle, remove);

        const description = make("textarea", [
            "width:100%", "box-sizing:border-box", "resize:vertical", "min-height:34px",
            "font:inherit", "color:inherit", `background:#0f141a`, `border:1px solid ${BORDER}`,
            "border-radius:5px", "padding:4px 6px",
        ].join(";"));
        description.value = card.description || "";
        description.rows = 2;
        description.addEventListener("change", async () => {
            try {
                this.manifest = await postJSON("/update", {
                    library: manifest.library_id, card_id: card.card_id,
                    description: description.value,
                });
                this.setStatus(`${card.code} description saved. Revision ${this.manifest.revision}.`);
                await this.refreshListOnly();
            } catch (error) {
                this.setStatus(String(error.message || error), true);
            }
        });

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
            setValue: () => "",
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
        const head = `Library ${library?.library_id || "?"} r${library?.revision ?? "?"} \u00b7 `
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

app.registerExtension({
    name: "SpatialDirector.CinematicKeyframes",
    registerCustomNodes() {
        scheduleNodeDefCheck();
    },
    async setup() {
        scheduleNodeDefCheck();
    },
    async nodeCreated(node) {
        if (node.comfyClass === LIBRARY_NODE || node.type === LIBRARY_NODE) {
            new ShotGallery(node);
        } else if (node.comfyClass === CONTROL_NODE || node.type === CONTROL_NODE) {
            new TimelinePreview(node);
        }
    },
});
