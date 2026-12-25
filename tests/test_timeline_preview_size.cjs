const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../web/spatial_director_keyframes_shared.js"), "utf8")
    .replace('import { api } from "../../scripts/api.js";', "")
    .replace(/\bexport /g, "") + "\nthis.TimelinePreview = TimelinePreview;";

class Element {
    constructor() {
        this.style = { setProperty(name, value) { this[name] = value; } };
        this.listeners = {};
        this.children = [];
    }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(name, handler) { this.listeners[name] = handler; }
    click() { this.listeners.click({ preventDefault() {} }); }
}
class Observer {
    constructor(callback) { this.callback = callback; }
    observe() {}
    disconnect() {}
    resize(width) { this.callback([{ contentRect: { width } }]); }
}
const context = {
    document: { createElement: () => new Element() },
    ResizeObserver: Observer,
    cancelAnimationFrame() {},
};
vm.createContext(context);
vm.runInContext(source, context);

function createNode(size) {
    return {
        size: [...size],
        addDOMWidget() { return {}; },
        setSize(size) { this.size = [...size]; },
        setDirtyCanvas() {},
    };
}

let size = [800, 1100];
for (let i = 0; i < 5; i++) {
    const node = createNode(size);
    const preview = new context.TimelinePreview(node, { source: "execution" });
    preview.resizeObserver.resize(780);
    assert.deepEqual(node.size, size, "loading a saved node must not increase its size");
    assert.equal(preview.layoutHeight, 584);
    size = [...node.size];
    node.onRemoved();
}

const node = createNode([800, 1100]);
const preview = new context.TimelinePreview(node, { source: "execution" });
preview.resizeObserver.resize(780);
preview.toggleButton.click();
assert.deepEqual(node.size, [800, 740]);
preview.toggleButton.click();
assert.deepEqual(node.size, [800, 1100]);
for (const width of [400, 580, 880, 1180, 780]) {
    const previous = [...node.size];
    preview.resizeObserver.resize(width);
    assert.deepEqual(node.size, previous, "observed width changes must not resize the node");
}
node.onRemoved();
console.log("Timeline preview sizing: OK");
