import { app } from "../../scripts/app.js";

// Perspective icons for the SpatialDirector Render slider: rectilinear on the left,
// fisheye on the right. The widget itself stays a normal 0-100 slider.

const NODE_CLASS = "SpatialDirectorRender";
const WIDGET_NAME = "perspective";

function drawLens(ctx, x, y, fisheye, color) {
    const halfWidth = 5;
    const halfHeight = 4;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.9;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (fisheye) {
        ctx.arc(x, y, halfWidth, 0, Math.PI * 2);
        ctx.moveTo(x - halfWidth, y);
        ctx.quadraticCurveTo(x, y - 1.1 * halfHeight, x + halfWidth, y);
        ctx.moveTo(x - halfWidth, y);
        ctx.quadraticCurveTo(x, y + 1.1 * halfHeight, x + halfWidth, y);
        ctx.moveTo(x, y - halfHeight);
        ctx.lineTo(x, y + halfHeight);
    } else {
        ctx.rect(x - halfWidth, y - halfHeight, 1.1 * halfWidth, 2 * halfHeight);
        ctx.moveTo(x - 0.45 * halfWidth, y - halfHeight);
        ctx.lineTo(x + halfWidth, y);
        ctx.lineTo(x - 0.45 * halfWidth, y + halfHeight);
    }
    ctx.stroke();
    ctx.restore();
}

app.registerExtension({
    name: "SpatialDirector.Perspective",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_CLASS) return;

        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            const result = onDrawForeground?.apply(this, arguments);
            if (this.flags?.collapsed) return result;
            const widget = this.widgets?.find(entry => entry.name === WIDGET_NAME);
            if (!widget || widget.hidden || widget.last_y == null || !this.size) return result;
            const width = this.size[0];
            const height = widget.height ?? 20;
            if (width < 140 || height < 10) return result;
            const y = widget.last_y + height / 2;
            drawLens(ctx, 12, y, false, "#c9d5e2");
            drawLens(ctx, width - 12, y, true, "#c9d5e2");
            return result;
        };
    },
});
