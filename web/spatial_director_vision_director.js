import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// SpatialDirector Vision Director: the model picker. It is a convenience for the connection
// settings; the model can always be typed into the MODEL widget. The API key is sent in the POST
// body only and is never displayed or logged.

const NODE = "SpatialDirectorVisionDirector";
const MODELS_ROUTE = "/spatial_director/vision/models";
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

function widget(node, name) {
    return node.widgets?.find((entry) => entry.name === name);
}

function value(node, name) {
    const target = widget(node, name);
    return target ? target.value : "";
}

function setValue(node, name, next) {
    const target = widget(node, name);
    if (!target) return;
    target.value = next;
    target.callback?.(next);
    node.setDirtyCanvas?.(true, true);
}

class ModelPicker {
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
            if (this.select.value) setValue(this.node, "model", this.select.value);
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
            provider: value(this.node, "provider"),
            base_url: value(this.node, "base_url"),
            api_key: value(this.node, "api_key"),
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
            const current = String(value(this.node, "model") || "").trim();
            if (current) {
                this.select.value = models.includes(current) ? current : "";
            }
            this.status.textContent = models.length
                ? `Model list read from ${body?.base_url || value(this.node, "base_url")}.`
                : "The server returned no models; type the id manually.";
            this.status.style.color = MUTED;
        } catch (error) {
            this.setOptions([]);
            this.status.textContent = String(error.message || error);
            this.status.style.color = "#e07a72";
        }
    }
}

app.registerExtension({
    name: "SpatialDirector.VisionDirector",
    async nodeCreated(node) {
        if (node.comfyClass === NODE || node.type === NODE) {
            new ModelPicker(node);
        }
    },
});
