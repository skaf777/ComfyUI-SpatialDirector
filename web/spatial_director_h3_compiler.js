import { app } from "../../scripts/app.js";

// SpatialDirector H3 Compiler: make the source socket label follow DIRECT TEMPLATE.
// ON requires Render's SPATIAL_FACTS_JSON; OFF accepts SPATIAL_FACTS_JSON or V4 PROMPT.
// Only the displayed label changes; the input name and workflow serialization stay untouched.

const NODE_CLASS = "SpatialDirectorH3Compiler";
const SOURCE_INPUT = "prompt";
const SWITCH_WIDGET = "direct_template";

const LABEL_DIRECT = "SOURCE: SPATIAL_FACTS_JSON (Render output)";
const LABEL_NORMAL = "SOURCE: SPATIAL_FACTS_JSON / PROMPT (V4)";
const TOOLTIP_DIRECT =
    "DIRECT TEMPLATE is ON: connect SpatialDirector Render -> SPATIAL_FACTS_JSON. " +
    "Render PROMPT (V4) is not accepted in this mode. Never connect COMPILER_INPUT.";
const TOOLTIP_NORMAL =
    "DIRECT TEMPLATE is OFF: connect SpatialDirector Render -> SPATIAL_FACTS_JSON " +
    "or Render -> PROMPT (V4 text). Never connect COMPILER_INPUT.";

function updateSourceLabel(node) {
    if (!node?.inputs) return;
    const slot = node.inputs.find((entry) => entry?.name === SOURCE_INPUT);
    if (!slot) return;
    const toggle = node.widgets?.find((entry) => entry?.name === SWITCH_WIDGET);
    const direct = !!toggle?.value;
    const label = direct ? LABEL_DIRECT : LABEL_NORMAL;
    const tooltip = direct ? TOOLTIP_DIRECT : TOOLTIP_NORMAL;
    if (slot.label !== label) slot.label = label;
    if (slot.localized_name !== label) slot.localized_name = label;
    if (slot.tooltip !== tooltip) slot.tooltip = tooltip;
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "SpatialDirector.H3Compiler.SourceHint",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_CLASS) return;

        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            const node = this;
            const toggle = node.widgets?.find((entry) => entry?.name === SWITCH_WIDGET);
            if (toggle && !toggle.__sdSourceHintWrapped) {
                toggle.__sdSourceHintWrapped = true;
                const previous = toggle.callback;
                toggle.callback = function (...callbackArgs) {
                    const value = previous?.apply(this, callbackArgs);
                    updateSourceLabel(node);
                    return value;
                };
            }
            updateSourceLabel(node);
            setTimeout(() => updateSourceLabel(node), 0);
            return result;
        };

        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            updateSourceLabel(this);
            setTimeout(() => updateSourceLabel(this), 0);
            return result;
        };
    },
    async nodeCreated(node) {
        if (node?.comfyClass !== NODE_CLASS && node?.type !== NODE_CLASS) return;
        updateSourceLabel(node);
        setTimeout(() => updateSourceLabel(node), 0);
    },
});
