import { app } from "../../scripts/app.js";

// SpatialDirector Branch: every connected input is labelled with the title of its source node.
// A name typed by hand is kept, names stay unique, and both the name and the selection follow
// the wire when ComfyUI moves it to another input. The stock Branch node is not touched.

const NODE_CLASS = "SpatialDirectorBranch";
const GROUP = "autogrow.";
const STATE = "sd_branch";
const SUBGRAPH_INPUT_ID = -10;
const live = new Set();

const ordinalOf = name => Number(/\d+$/.exec(name)?.[0] ?? -1);
const slotsOf = node => (node.inputs ?? []).filter(input => input.name?.startsWith(GROUP));
const widgetOf = (node, name) => node.widgets?.find(widget => widget.name === name);
const getLink = (graph, id) => (id == null ? null
    : graph?.getLink?.(id) ?? graph?.links?.get?.(id) ?? graph?.links?.[id] ?? null);

/** The title of the node a wire comes from, looking through Reroute nodes; null if unknown. */
function sourceName(graph, link) {
    for (let hops = 0; link && hops < 64; hops++) {
        if (Number(link.origin_id) === SUBGRAPH_INPUT_ID) {
            const input = graph.inputs?.[link.origin_slot];
            return (input?.label || input?.name || "").trim() || null;
        }
        const source = graph.getNodeById?.(link.origin_id);
        if (!source) return null;
        if (source.type === "Reroute") {
            const next = getLink(graph, source.inputs?.[0]?.link);
            if (next) {
                link = next;
                continue;
            }
        }
        const title = String(source.title || source.type || "").trim();
        return (source.type === "GetNode" ? title.replace(/^Get_/, "") : title) || null;
    }
    return null;
}

function uniqueName(base, used) {
    let name = base;
    for (let n = 2; used.has(name); n++) name = `${base} ${n}`;
    used.add(name);
    return name;
}

/** Bring labels and the selected value in line with the wires. Writes only what has changed. */
function sync(node) {
    const graph = node.graph;
    const selector = widgetOf(node, "branch");
    if (!graph || !selector || app.configuringGraph) return;

    const old = node.properties?.[STATE] ?? { slots: {}, value: "", selected: null };
    const oldSlots = old.slots ?? {};
    const byLink = new Map(Object.values(oldSlots).filter(s => s.link != null).map(s => [s.link, s]));
    const inputs = slotsOf(node);

    // 1. What each input should be called: the hand-written name, otherwise the source title.
    const rows = inputs.map(input => {
        const here = oldSlots[input.name];
        const link = input.link ?? null;
        const typed = (input.label ?? "") !== (here?.shown ?? "") ? (input.label ?? "").trim() : null;
        const carried = link == null ? here : byLink.get(link) ?? (here?.manual ? here : null);
        let manual = null;
        if (typed !== null) manual = typed || null;
        else if (carried?.manual && (link != null || carried.link == null)) manual = carried.manual;
        const auto = link == null ? null
            : sourceName(graph, getLink(graph, link)) ?? carried?.base ?? input.name.slice(GROUP.length);
        return { input, link, manual, base: manual ?? auto };
    });

    // 2. Which wire is selected, judged by the names that were on screen until now.
    const value = selector.value ?? "";
    let selected = old.selected;
    if (value !== old.value) {
        const row = rows.find(r => r.link != null && r.input.label === value);
        selected = row ? { link: row.link, slot: row.input.name } : null;
    }

    // 3. Unique names, hand-written ones first so that an automatic name gives way.
    const used = new Set();
    for (const manualPass of [true, false])
        for (const row of rows)
            if (row.base && !!row.manual === manualPass) row.shown = uniqueName(row.base, used);

    // 4. The selection follows its wire, or a new wire put into the same input.
    const connected = rows.filter(r => r.link != null);
    let row = selected && (connected.find(r => r.link === selected.link)
        ?? connected.find(r => r.input.name === selected.slot && !byLink.has(r.link)));
    row ??= connected.find(r => r.shown === value);
    if (!row && (!value || !byLink.size)) row = connected[0];

    const slots = {};
    let changed = false;
    for (const { input, link, manual, base, shown } of rows) {
        if ((input.label ?? "") !== (shown ?? "")) {
            input.label = shown;
            changed = true;
        }
        if (shown) slots[input.name] = { link, base, shown, ...(manual ? { manual } : {}) };
    }
    const nextValue = row ? row.shown : value;
    if (nextValue !== value) {
        selector.value = nextValue;
        changed = true;
    }
    const names = connected.map(r => r.shown);
    if (names.join("\n") !== selector.sdNames.join("\n")) {
        selector.sdNames.splice(0, selector.sdNames.length, ...names);
        changed = true;
    }
    const state = {
        slots, value: nextValue, selected: row ? { link: row.link, slot: row.input.name } : null,
    };
    if (JSON.stringify(state) !== JSON.stringify(node.properties?.[STATE])) {
        node.properties ??= {};
        node.properties[STATE] = state;
    }
    if (changed) node.setDirtyCanvas?.(true, true);
}

function safeSync(node) {
    try {
        sync(node);
    } catch (error) {
        console.error("SpatialDirector Branch: could not update input names", error);
    }
}

function namesByOrdinal(node) {
    const names = [];
    for (const input of slotsOf(node))
        if (input.link != null) names[ordinalOf(input.name)] = input.label || input.name.slice(GROUP.length);
    return JSON.stringify(Array.from(names, name => name ?? ""));
}

app.registerExtension({
    name: "SpatialDirector.Branch",

    getCustomWidgets() {
        return {
            SPATIALDIRECTOR_BRANCH_SELECTOR(node, inputName) {
                const names = [];
                const widget = node.addWidget("combo", inputName, "", () => safeSync(node), { values: names });
                widget.sdNames = names;
                widget.serializeValue = () => {
                    safeSync(node);
                    return widget.value;
                };
                return { widget };
            },
            SPATIALDIRECTOR_BRANCH_NAMES(node, inputName) {
                const widget = node.addCustomWidget({
                    name: inputName, type: "hidden", value: "[]", hidden: true, y: 0,
                    options: { socketless: true, hidden: true },
                    draw() {},
                    computeSize: () => [0, -4],
                    serializeValue: () => namesByOrdinal(node),
                });
                return { widget };
            },
        };
    },

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_CLASS) return;
        const chain = (name, after) => {
            const original = nodeType.prototype[name];
            nodeType.prototype[name] = function (...args) {
                const result = original?.apply(this, args);
                after.call(this);
                return result;
            };
        };
        chain("onAdded", function () { live.add(this); });
        chain("onRemoved", function () { live.delete(this); });
    },

    setup() {
        // One light pass covers everything that has no common event across ComfyUI versions:
        // wires, hand-written names, renamed source nodes, and inputs moved by ComfyUI itself.
        setInterval(() => live.forEach(safeSync), 250);
    },
});
