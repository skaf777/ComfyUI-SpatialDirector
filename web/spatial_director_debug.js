import { app } from "../../scripts/app.js";

// SpatialDirector Debug Map: a top-down orthographic view of the staging and the cameras Render computed.
// Everything drawn here comes from DEBUG_DATA; the widget never measures, corrects or re-renders a take.

const NODE_CLASS = "SpatialDirectorDebugMap";
const MIN_HEIGHT = 320;
const MIN_WIDTH = 360;
const FONT = "11px ui-sans-serif, system-ui, sans-serif";
const SMALL_FONT = "10px ui-sans-serif, system-ui, sans-serif";

const STATUS = {
    fallback: { color: "#d9a52c", text: "OTS fallback portrait" },
    ok: { color: "#48b06a", text: "no correction needed" },
    corrected: { color: "#d9a52c", text: "corrected by smart placement" },
    no_placement: { color: "#d9534a", text: "no valid camera found" },
    not_checked: { color: "#78838f", text: "check not performed" },
    not_evaluated: { color: "#78838f", text: "mode not evaluated" },
};
const STATUS_FALLBACK = { color: "#78838f", text: "status unknown" };

const SHOT_HUES = [205, 35, 150, 285, 0, 95, 320, 240];

const BACKGROUND = "#12161c";
const GRID = "#1e252e";
const GRID_MAJOR = "#2b3644";
const WALL_FILL = "#3d4650";
const WALL_LINE = "#59636f";
const OPENING_FILL = "#0d1116";
const OPENING_LINE = "#6d7a88";
const OBJECT_FILL = "#252e39";
const OBJECT_LINE = "#4a5765";
const CAMERA = "#f2f6fb";
const AUTHENTIC_CAMERA = "#9fb0c3";

const CORNER_SIGNS = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

function shotColor(index, alpha) {
    const hue = SHOT_HUES[(Math.max(1, index) - 1) % SHOT_HUES.length];
    return `hsla(${hue}, 72%, 64%, ${alpha})`;
}

function shotLabel(index) {
    return `SHOT ${String(index).padStart(2, "0")}`;
}

function metres(value) {
    return Number(value).toFixed(2);
}

function rgbOf(entity) {
    const [r, g, b] = entity.rgb ?? [0.8, 0.8, 0.8];
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function footprint(entity) {
    const [cx, , cz] = entity.center;
    const [hx, , hz] = entity.half;
    const [rx, , rz] = entity.right;
    const [fx, , fz] = entity.forward;
    return CORNER_SIGNS.map(([sx, sz]) =>
        [cx + rx * sx * hx + fx * sz * hz, cz + rz * sx * hx + fz * sz * hz]);
}

function sphereFootprint(entity) {
    const [cx, , cz] = entity.center;
    const [hx, , hz] = entity.half;
    const r = entity.right, f = entity.forward;
    return Array.from({ length: 48 }, (_, index) => {
        const angle = 2 * Math.PI * index / 48;
        const x = hx * Math.cos(angle), z = hz * Math.sin(angle);
        return [cx + r[0] * x + f[0] * z, cz + r[2] * x + f[2] * z];
    });
}

function horizontalFov(aspect, fovYDeg) {
    return 2 * Math.atan(Math.tan((fovYDeg * Math.PI) / 360) * aspect) * (180 / Math.PI);
}

function make(tag, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    return node;
}

class DebugMap {
    constructor(node) {
        this.node = node;
        this.payload = null;
        this.filter = "all";
        this.frame = 0;
        this.playing = false;
        this.showAuthored = true;
        this.view = { cx: 0, cz: 0, scale: 48 };
        this.fitted = false;
        this.dragging = null;
        this.raf = 0;
        this.tickAt = 0;
        this.root = this.build();
        this.widget = node.addDOMWidget("spatial_map", "SPATIAL_MAP", this.root, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        });
        this.widget.serialize = false;
        this.widget.computeLayoutSize = () => ({ minHeight: MIN_HEIGHT, minWidth: MIN_WIDTH });
        this.observer = new ResizeObserver(() => this.draw());
        this.observer.observe(this.root);
        this.draw();
    }

    // --- interface ---------------------------------------------------------------------------------------------------

    build() {
        const root = make("div", "sd-map");
        root.style.cssText = [
            "display:flex", "flex-direction:column", "gap:6px", "width:100%", "height:100%",
            "box-sizing:border-box", "padding:6px 8px 4px", "color:#dbe3ec",
            `font:${FONT}`, "user-select:none", "overflow:hidden",
            `--comfy-widget-min-height:${MIN_HEIGHT}px`,
        ].join(";");

        const bar = make("div", "sd-bar");
        bar.style.cssText = "display:flex;gap:6px;align-items:center;flex:0 0 auto";

        this.shotSelect = make("select", "sd-shots");
        this.shotSelect.style.cssText =
            "font:inherit;color:inherit;background:#1b232d;border:1px solid #37414e;border-radius:5px;padding:2px 4px";
        this.shotSelect.addEventListener("change", () => {
            this.filter = this.shotSelect.value;
            this.draw();
        });

        this.playButton = this.button("PLAY", 52, () => this.togglePlay());
        this.authoredButton = this.button("ORIGINAL CAMERAS", 136, () => {
            this.showAuthored = !this.showAuthored;
            this.syncBar();
            this.draw();
        });
        this.fitButton = this.button("FIT", 42, () => {
            this.fit();
            this.draw();
        });
        bar.append(this.shotSelect, this.playButton, this.authoredButton, this.fitButton);

        this.info = make("div", "sd-info");
        this.info.style.cssText = [
            "flex:0 0 auto", "display:flex", "gap:6px", "align-items:center", "min-height:18px",
            `font:${SMALL_FONT}`, "white-space:nowrap", "overflow:hidden", "color:#aebbca",
        ].join(";");
        this.statusDot = make("span");
        this.statusDot.style.cssText =
            "flex:0 0 auto;width:7px;height:7px;border-radius:50%;background:#78838f";
        this.infoText = make("span");
        this.infoText.style.cssText = "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis";
        this.info.append(this.statusDot, this.infoText);

        const frame = make("div", "sd-frame");
        frame.style.cssText =
            `position:relative;flex:1 1 auto;min-height:0;border:1px solid #26303b;border-radius:4px;` +
            `overflow:hidden;background:${BACKGROUND}`;
        this.canvas = make("canvas");
        this.canvas.style.cssText = "display:block;width:100%;height:100%;cursor:grab";
        this.empty = make("div");
        this.empty.style.cssText = [
            "position:absolute", "inset:0", "display:flex", "align-items:center", "justify-content:center",
            "padding:16px", "text-align:center", "color:#6f7d8c", `font:${FONT}`, "pointer-events:none",
        ].join(";");
        frame.append(this.canvas, this.empty);

        const timeline = make("div", "sd-timeline");
        timeline.style.cssText = "flex:0 0 auto;display:flex;flex-direction:column;gap:3px";
        this.bands = make("div");
        this.bands.style.cssText =
            "position:relative;height:4px;border-radius:2px;overflow:hidden;background:#1b232d";
        this.slider = make("input", "sd-slider");
        this.slider.type = "range";
        this.slider.min = "0";
        this.slider.max = "0";
        this.slider.step = "1";
        this.slider.value = "0";
        this.slider.style.cssText = "width:100%;margin:0;accent-color:#c9d5e2";
        this.slider.addEventListener("input", () => {
            this.pause();
            this.setFrame(Number(this.slider.value));
        });
        const foot = make("div");
        foot.style.cssText = `display:flex;justify-content:space-between;gap:8px;font:${SMALL_FONT};color:#8b98a6`;
        this.timeText = make("span");
        this.rangeText = make("span");
        foot.append(this.timeText, this.rangeText);
        timeline.append(this.bands, this.slider, foot);

        root.append(bar, this.info, frame, timeline);
        this.attachCanvasEvents();
        this.syncBar();
        this.setEmpty("Connect DEBUG_DATA from SpatialDirector Render, then queue the prompt.");
        return root;
    }

    button(label, width, action) {
        const node = make("button", "sd-button");
        node.type = "button";
        node.textContent = label;
        node.style.cssText = [
            `font:${FONT}`, "color:inherit", "background:#1b232d", "border:1px solid #37414e",
            "border-radius:5px", "padding:2px 6px", "cursor:pointer", `min-width:${width}px`,
        ].join(";");
        node.addEventListener("click", (event) => {
            event.stopPropagation();
            action();
        });
        return node;
    }

    syncBar() {
        this.playButton.textContent = this.playing ? "PAUSE" : "PLAY";
        this.authoredButton.style.background = this.showAuthored ? "#2c3a49" : "#1b232d";
        this.authoredButton.style.color = this.showAuthored ? "#e7eef6" : "#8b98a6";
    }

    setEmpty(text) {
        this.empty.textContent = text;
        this.empty.style.display = text ? "flex" : "none";
    }

    // --- data --------------------------------------------------------------------------------------------------------

    applyPayload(payload) {
        if (!payload || typeof payload !== "object" || !Array.isArray(payload.entities)) return;
        const previous = this.payload;
        this.payload = payload;
        const changed = !previous || previous.frame_count !== payload.frame_count ||
            previous.scene_json !== payload.scene_json;
        this.fillShots();
        this.fillBands();
        this.slider.max = String(Math.max(0, (payload.frame_count || 1) - 1));
        if (changed) {
            this.fitted = false;
            this.frame = 0;
            this.filter = "all";
            this.shotSelect.value = "all";
        }
        const limit = Math.max(0, (payload.frame_count || 1) - 1);
        this.frame = Math.max(0, Math.min(limit, this.frame));
        this.slider.value = String(this.frame);
        this.setEmpty(payload.frame_count ? "" : "DURATION is 0, so the take has no frame to place a camera on.");
        if (!this.fitted) this.fit();
        this.refresh();
    }

    fillShots() {
        const payload = this.payload;
        this.shotSelect.textContent = "";
        const all = make("option");
        all.value = "all";
        all.textContent = "ALL";
        this.shotSelect.append(all);
        for (const shot of payload.shots) {
            const option = make("option");
            option.value = String(shot.index);
            option.textContent = shotLabel(shot.index);
            option.title = `${shot.shot_id} · ${metres(shot.start_s)}-${metres(shot.end_s)} s · ${shot.mode}`;
            this.shotSelect.append(option);
        }
        const keep = payload.shots.some(shot => String(shot.index) === this.filter);
        this.filter = keep ? this.filter : "all";
        this.shotSelect.value = this.filter;
    }

    fillBands() {
        const duration = Number(this.payload.duration_s) || 0;
        this.bands.textContent = "";
        if (duration <= 0) return;
        for (const shot of this.payload.shots) {
            const band = make("div");
            const start = Math.max(0, Math.min(duration, shot.start_s));
            const end = Math.max(0, Math.min(duration, shot.end_s));
            band.style.cssText = `position:absolute;top:0;bottom:0;left:${(start / duration) * 100}%;` +
                `width:${Math.max(0, ((end - start) / duration) * 100)}%;background:${shotColor(shot.index, 0.75)}`;
            band.title = `${shotLabel(shot.index)} ${metres(shot.start_s)}-${metres(shot.end_s)} s`;
            this.bands.append(band);
        }
    }

    frameSlot() {
        const frames = this.payload?.frames;
        if (!Array.isArray(frames)) return null;
        return frames[this.frame] ?? null;
    }

    currentShot() {
        const slot = this.frameSlot();
        if (!slot) return null;
        return this.payload.shots[slot[0] - 1] ?? null;
    }

    shotAtTime() {
        if (!this.payload) return null;
        const fps = Number(this.payload.fps) || 24;
        const time = this.frame / fps;
        return this.payload.shots.find(shot => time >= shot.start_s && time < shot.end_s) ?? null;
    }

    visibleShots() {
        if (!this.payload) return [];
        if (this.filter === "all") return this.payload.shots;
        return this.payload.shots.filter(shot => String(shot.index) === this.filter);
    }

    // --- playback ----------------------------------------------------------------------------------------------------

    setFrame(frame) {
        const limit = Math.max(0, (this.payload?.frame_count || 1) - 1);
        this.frame = Math.max(0, Math.min(limit, Math.round(frame)));
        this.slider.value = String(this.frame);
        this.refresh();
    }

    togglePlay() {
        if (this.playing) this.pause();
        else this.play();
        this.syncBar();
    }

    play() {
        if (!this.payload?.frame_count) return;
        this.playing = true;
        this.tickAt = performance.now();
        const tick = () => {
            if (!this.playing) return;
            const now = performance.now();
            const elapsed = (now - this.tickAt) / 1000;
            this.tickAt = now;
            const fps = Number(this.payload.fps) || 24;
            let next = this.frame + Math.max(1, Math.round(elapsed * fps));
            if (next > this.payload.frame_count - 1) next = 0;
            this.setFrame(next);
            this.raf = requestAnimationFrame(tick);
        };
        this.raf = requestAnimationFrame(tick);
    }

    pause() {
        this.playing = false;
        if (this.raf) cancelAnimationFrame(this.raf);
        this.raf = 0;
        this.syncBar();
    }

    // --- view --------------------------------------------------------------------------------------------------------

    bounds() {
        if (!this.payload) return null;
        const box = { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity };
        const add = (x, z) => {
            box.minX = Math.min(box.minX, x);
            box.maxX = Math.max(box.maxX, x);
            box.minZ = Math.min(box.minZ, z);
            box.maxZ = Math.max(box.maxZ, z);
        };
        for (const entity of this.payload.entities) {
            for (const [x, z] of footprint(entity)) add(x, z);
        }
        for (const shot of this.payload.shots) {
            for (const key of shot.actual_keyframes) add(key.position_m[0], key.position_m[2]);
            if (this.showAuthored) {
                for (const key of shot.authored_keyframes) add(key.position_m[0], key.position_m[2]);
            }
        }
        for (const points of Object.values(this.payload.character_trajectories || {})) {
            for (const [, x, z] of points) add(x, z);
        }
        return box.minX === Infinity ? null : box;
    }

    fit() {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        if (!this.payload) {
            this.view = { cx: 0, cz: 0, scale: 48 };
            this.fitted = true;
            return;
        }
        if (width < 8 || height < 8) return; // laid out later; the resize observer fits again
        const box = this.bounds();
        if (!box) {
            this.view = { cx: 0, cz: 0, scale: 48 };
            this.fitted = true;
            return;
        }
        const spanX = Math.max(1, box.maxX - box.minX);
        const spanZ = Math.max(1, box.maxZ - box.minZ);
        const scale = Math.min((width - 48) / spanX, (height - 48) / spanZ);
        this.view = {
            cx: (box.minX + box.maxX) / 2,
            cz: (box.minZ + box.maxZ) / 2,
            scale: Math.max(3, Math.min(400, scale || 40)),
        };
        this.fitted = true;
    }

    toScreen(x, z) {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        return [(x - this.view.cx) * this.view.scale + width / 2, (z - this.view.cz) * this.view.scale + height / 2];
    }

    toWorld(sx, sy) {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        return [(sx - width / 2) / this.view.scale + this.view.cx,
                (sy - height / 2) / this.view.scale + this.view.cz];
    }

    attachCanvasEvents() {
        const canvas = this.canvas;
        canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            event.stopPropagation();
            const rect = canvas.getBoundingClientRect();
            const mx = event.clientX - rect.left;
            const my = event.clientY - rect.top;
            const [wx, wz] = this.toWorld(mx, my);
            const scale = Math.max(3, Math.min(400, this.view.scale * Math.pow(1.0015, -event.deltaY)));
            this.view.scale = scale;
            this.view.cx = wx - (mx - canvas.clientWidth / 2) / scale;
            this.view.cz = wz - (my - canvas.clientHeight / 2) / scale;
            this.draw();
        }, { passive: false });
        canvas.addEventListener("pointerdown", (event) => {
            event.preventDefault();
            event.stopPropagation();
            this.dragging = { x: event.clientX, y: event.clientY, cx: this.view.cx, cz: this.view.cz };
            canvas.setPointerCapture(event.pointerId);
            canvas.style.cursor = "grabbing";
        });
        canvas.addEventListener("pointermove", (event) => {
            if (!this.dragging) return;
            event.stopPropagation();
            this.view.cx = this.dragging.cx - (event.clientX - this.dragging.x) / this.view.scale;
            this.view.cz = this.dragging.cz - (event.clientY - this.dragging.y) / this.view.scale;
            this.draw();
        });
        const stop = (event) => {
            if (!this.dragging) return;
            event.stopPropagation();
            this.dragging = null;
            canvas.style.cursor = "grab";
        };
        canvas.addEventListener("pointerup", stop);
        canvas.addEventListener("pointercancel", stop);
        canvas.addEventListener("dblclick", (event) => {
            event.preventDefault();
            this.fit();
            this.draw();
        });
    }

    // --- drawing -----------------------------------------------------------------------------------------------------

    refresh() {
        this.updateInfo();
        this.draw();
    }

    updateInfo() {
        const payload = this.payload;
        if (!payload) {
            this.infoText.textContent = "";
            this.timeText.textContent = "";
            this.rangeText.textContent = "";
            return;
        }
        const fps = Number(payload.fps) || 24;
        this.timeText.textContent = `${metres(this.frame / fps)} s · frame ${this.frame} / ${payload.frame_count}`;
        this.rangeText.textContent = `${payload.aspect_text} · ${payload.fps} fps · ${metres(payload.duration_s)} s`;

        const slot = this.frameSlot();
        const shot = this.currentShot() ?? this.shotAtTime();
        if (!shot) {
            this.statusDot.style.background = STATUS_FALLBACK.color;
            this.infoText.textContent = "NO SHOT · no shot covers this moment of the take";
            return;
        }
        const status = STATUS[shot.status] ?? STATUS_FALLBACK;
        this.statusDot.style.background = status.color;
        if (!slot) {
            this.infoText.textContent =
                `${shotLabel(shot.index)} · ${shot.shot_id} · no evaluated camera in this shot · ${status.text}`;
            return;
        }
        const parts = [shotLabel(shot.index), shot.shot_id];
        if (shot.subject) {
            const subject = payload.entities.find(entity => entity.key === shot.subject.char_id);
            const name = subject ? subject.name : shot.subject.char_id;
            parts.push(subject?.picture ? `${name} ${subject.picture}` : name);
        }
        if (shot.ots) {
            parts.push(`OTS ${shot.ots.foreground_id} → ${shot.ots.target_id} · shoulder ${shot.ots.side ?? "none"} · ${shot.ots.actual_composition} · ${shot.ots.movement}`);
        }
        const [, x, y, z] = slot;
        parts.push(`X ${metres(x)}  Y ${metres(y)}  Z ${metres(z)}`);
        parts.push(`h ${metres(y)} m`);
        parts.push(`FOV ${Number(slot[7]).toFixed(1)}° / ${horizontalFov(payload.aspect_ratio, slot[7]).toFixed(1)}°`);
        const distance = this.targetDistance(shot, slot);
        parts.push(`dist ${distance === null ? "—" : `${metres(distance)} m`}`);
        parts.push(status.text);
        this.infoText.textContent = parts.join(" · ");
    }

    targetDistance(shot, slot) {
        if (!shot.subject) return null;
        const subject = this.payload.entities.find(entity => entity.key === shot.subject.char_id);
        if (!subject?.eye_point) return null;
        const eye = subject.eye_point;
        return Math.hypot(slot[1] - eye[0], slot[2] - eye[1], slot[3] - eye[2]);
    }

    draw() {
        const canvas = this.canvas;
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        if (!width || !height) return;
        if (this.payload && !this.fitted) this.fit();
        const dpr = window.devicePixelRatio || 1;
        const pixelWidth = Math.round(width * dpr);
        const pixelHeight = Math.round(height * dpr);
        if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
            canvas.width = pixelWidth;
            canvas.height = pixelHeight;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = BACKGROUND;
        ctx.fillRect(0, 0, width, height);
        if (!this.payload) return;
        this.drawGrid(ctx, width, height);
        this.drawCharacterTrails(ctx);
        const states = this.payload.character_states?.[this.frame] || {};
        const angles = this.payload.character_orientations?.[this.frame] || {};
        for (const entity of this.payload.entities) {
            const state = states[entity.key];
            const angle = state?.orientation_deg ?? angles[entity.key];
            const center = state?.position_m;
            if (typeof angle === "number" || center) {
                const radians = (typeof angle === "number" ? angle : 0) * Math.PI / 180;
                this.drawEntity(ctx, {...entity, center: center ?? entity.center,
                    right: [Math.cos(radians), 0, -Math.sin(radians)],
                    forward: [Math.sin(radians), 0, Math.cos(radians)]});
            } else this.drawEntity(ctx, entity);
        }
        for (const shot of this.visibleShots()) this.drawShot(ctx, shot);
        this.drawCurrentCamera(ctx);
        this.drawScale(ctx, height);
    }

    drawCharacterTrails(ctx) {
        const trajectories = this.payload.character_trajectories || {};
        for (const entity of this.payload.entities) {
            if (!entity.kind || entity.kind !== "character") continue;
            const points = trajectories[entity.key];
            if (!Array.isArray(points) || points.length < 2) continue;
            const [r, g, b] = rgbOf(entity);
            ctx.strokeStyle = `rgba(${r},${g},${b},0.38)`;
            ctx.lineWidth = 1.2;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            points.forEach(([, x, z], index) => {
                const [sx, sy] = this.toScreen(x, z);
                if (index === 0) ctx.moveTo(sx, sy);
                else ctx.lineTo(sx, sy);
            });
            ctx.stroke();
            ctx.setLineDash([]);
        }
    }

    gridStep() {
        const target = 46;
        const steps = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50];
        for (const step of steps) {
            if (step * this.view.scale >= target) return step;
        }
        return steps[steps.length - 1];
    }

    drawGrid(ctx, width, height) {
        const step = this.gridStep();
        const [left, top] = this.toWorld(0, 0);
        const [right, bottom] = this.toWorld(width, height);
        ctx.lineWidth = 1;
        ctx.font = SMALL_FONT;
        ctx.textBaseline = "top";
        for (let x = Math.floor(left / step) * step; x <= right; x += step) {
            const [sx] = this.toScreen(x, 0);
            const major = Math.abs(x / (step * 5) - Math.round(x / (step * 5))) < 1e-6;
            ctx.strokeStyle = major ? GRID_MAJOR : GRID;
            ctx.beginPath();
            ctx.moveTo(Math.round(sx) + 0.5, 0);
            ctx.lineTo(Math.round(sx) + 0.5, height);
            ctx.stroke();
            if (major) {
                ctx.fillStyle = "#5d6a78";
                ctx.fillText(`${Number(x.toFixed(2))}`, Math.round(sx) + 3, 2);
            }
        }
        for (let z = Math.floor(top / step) * step; z <= bottom; z += step) {
            const [, sy] = this.toScreen(0, z);
            const major = Math.abs(z / (step * 5) - Math.round(z / (step * 5))) < 1e-6;
            ctx.strokeStyle = major ? GRID_MAJOR : GRID;
            ctx.beginPath();
            ctx.moveTo(0, Math.round(sy) + 0.5);
            ctx.lineTo(width, Math.round(sy) + 0.5);
            ctx.stroke();
        }
    }

    drawEntity(ctx, entity) {
        const points = (entity.primitive === "sphere" ? sphereFootprint(entity) : footprint(entity)).map(([x, z]) => this.toScreen(x, z));
        ctx.beginPath();
        ctx.moveTo(points[0][0], points[0][1]);
        for (let index = 1; index < points.length; index += 1) ctx.lineTo(points[index][0], points[index][1]);
        ctx.closePath();
        const isCharacter = entity.kind === "character";
        if (entity.kind === "wall") {
            ctx.fillStyle = WALL_FILL;
            ctx.strokeStyle = WALL_LINE;
            ctx.lineWidth = 1.5;
        } else if (entity.kind === "opening") {
            ctx.fillStyle = OPENING_FILL;
            ctx.strokeStyle = OPENING_LINE;
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
        } else if (isCharacter) {
            const [r, g, b] = rgbOf(entity);
            ctx.fillStyle = `rgba(${r},${g},${b},0.30)`;
            ctx.strokeStyle = `rgb(${r},${g},${b})`;
            ctx.lineWidth = 2;
        } else {
            ctx.fillStyle = OBJECT_FILL;
            ctx.strokeStyle = OBJECT_LINE;
            ctx.lineWidth = 1.2;
        }
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);

        if (isCharacter) this.drawFacing(ctx, entity);

        const top = Math.min(...points.map(point => point[1]));
        const left = Math.min(...points.map(point => point[0]));
        const labelX = isCharacter ? left + 8 : left;
        if (isCharacter) {
            const [r, g, b] = rgbOf(entity);
            ctx.fillStyle = `rgb(${r},${g},${b})`;
            ctx.fillRect(left, top - 12, 3, 9);
        }
        ctx.font = FONT;
        ctx.textBaseline = "bottom";
        ctx.fillStyle = isCharacter ? "#e6eef7" : "#aebbc9";
        ctx.fillText(entity.label, labelX, top - 2);
        if (isCharacter && entity.picture) {
            ctx.font = SMALL_FONT;
            ctx.fillStyle = "#8b98a6";
            ctx.textBaseline = "top";
            ctx.fillText(entity.picture, labelX, top + 2);
        }
    }

    drawFacing(ctx, entity) {
        const [cx, , cz] = entity.center;
        const [fx, , fz] = entity.forward;
        const length = Math.max(0.7, (entity.half[0] + entity.half[2]) * 1.6);
        const [sx, sy] = this.toScreen(cx, cz);
        const [tx, ty] = this.toScreen(cx + fx * length, cz + fz * length);
        const angle = Math.atan2(ty - sy, tx - sx);
        const size = 5;
        const [r, g, b] = rgbOf(entity);
        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.fillStyle = ctx.strokeStyle;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(tx - size * Math.cos(angle - 0.4), ty - size * Math.sin(angle - 0.4));
        ctx.lineTo(tx - size * Math.cos(angle + 0.4), ty - size * Math.sin(angle + 0.4));
        ctx.closePath();
        ctx.fill();
    }

    drawShot(ctx, shot) {
        if (!shot.evaluated || !shot.actual_keyframes.length) return;
        const colour = shotColor(shot.index, 0.85);
        const actual = shot.actual_keyframes;
        if (this.showAuthored && shot.corrected && shot.authored_keyframes.length) {
            this.drawPath(ctx, shot.authored_keyframes, shotColor(shot.index, 0.40), true);
            this.drawMarker(ctx, shot.authored_keyframes[0], AUTHENTIC_CAMERA, false);
        }
        this.drawPath(ctx, actual, colour, false);
        for (const key of actual) this.drawTarget(ctx, key.look_at_m, shotColor(shot.index, 0.45));
        this.drawAim(ctx, actual[0], shotColor(shot.index, 0.55));
        const first = actual[0];
        this.drawMarker(ctx, first, colour, true);
        const [sx, sy] = this.toScreen(first.position_m[0], first.position_m[2]);
        ctx.font = FONT;
        ctx.textBaseline = "bottom";
        ctx.fillStyle = colour;
        ctx.fillText(shotLabel(shot.index), sx + 6, sy - 4);
        if (actual.length > 1) this.drawMarker(ctx, actual[actual.length - 1], colour, false);
    }

    aimLength() {
        return Math.max(1.6, 3.2 * this.view.scale) / this.view.scale;
    }

    drawAim(ctx, keyframe, colour) {
        const [x, y, z] = keyframe.position_m;
        const [tx, , tz] = keyframe.look_at_m;
        const dx = tx - x;
        const dz = tz - z;
        if (Math.hypot(dx, dz) < 0.05) return;
        const angle = Math.atan2(dz, dx);
        const half = (horizontalFov(this.payload.aspect_ratio, keyframe.fov_y_deg) * Math.PI) / 360;
        const length = this.aimLength();
        const [sx, sy] = this.toScreen(x, z);
        const [ax, ay] = this.toScreen(x + Math.cos(angle - half) * length, z + Math.sin(angle - half) * length);
        const [bx, by] = this.toScreen(x + Math.cos(angle + half) * length, z + Math.sin(angle + half) * length);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ax, ay);
        ctx.moveTo(sx, sy);
        ctx.lineTo(bx, by);
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(sx, sy, 4, 0, Math.PI * 2);
        ctx.stroke();
    }

    drawTarget(ctx, target, colour) {
        const [sx, sy] = this.toScreen(target[0], target[2]);
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(sx - 3, sy);
        ctx.lineTo(sx + 3, sy);
        ctx.moveTo(sx, sy - 3);
        ctx.lineTo(sx, sy + 3);
        ctx.stroke();
    }

    drawPath(ctx, keyframes, colour, dashed) {
        if (keyframes.length < 2) return;
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1.4;
        ctx.setLineDash(dashed ? [4, 4] : []);
        ctx.beginPath();
        keyframes.forEach((key, index) => {
            const [sx, sy] = this.toScreen(key.position_m[0], key.position_m[2]);
            if (index === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
        ctx.setLineDash([]);
    }

    drawMarker(ctx, keyframe, colour, filled) {
        if (!keyframe) return;
        const [sx, sy] = this.toScreen(keyframe.position_m[0], keyframe.position_m[2]);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1.4;
        ctx.stroke();
        if (filled) {
            ctx.fillStyle = colour;
            ctx.fill();
        }
    }

    drawCurrentCamera(ctx) {
        const slot = this.frameSlot();
        if (!slot) return;
        const [, x, , z, tx, , tz, fov] = slot;
        const [sx, sy] = this.toScreen(x, z);
        const [vx, vy] = this.toScreen(tx, tz);
        const dx = vx - sx;
        const dy = vy - sy;
        if (Math.hypot(dx, dy) < 1) {
            ctx.strokeStyle = CAMERA;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(sx, sy, 6, 0, Math.PI * 2);
            ctx.stroke();
            ctx.font = SMALL_FONT;
            ctx.fillStyle = CAMERA;
            ctx.textBaseline = "top";
            ctx.fillText("camera looks straight down", sx + 9, sy + 3);
            return;
        }
        // A top-down projection of the calibrated horizontal axis rays. Vertical
        // extent cannot be shown in a top-down map.
        const peripheral = this.payload.peripheral_vision;
        if (peripheral?.enabled) {
            const worldDx = tx - x, worldDz = tz - z, worldDy = slot[5] - slot[2];
            const horizontal = Math.hypot(worldDx, worldDz);
            const distance = Math.hypot(horizontal, worldDy);
            const fx = worldDx / distance, fz = worldDz / distance;
            const rx = -worldDz / horizontal, rz = worldDx / horizontal;
            const tangent = Math.tan(fov * Math.PI / 360) * 1.15 * this.payload.aspect_ratio * 1.03;
            const base = Math.atan(tangent);
            const ray = (extra, sign) => {
                const t = Math.tan(Math.min(89.5 * Math.PI / 180, base + extra * Math.PI / 180));
                const vx = fx + sign * rx * t, vz = fz + sign * rz * t;
                const scale = this.aimLength() / Math.hypot(vx, vz);
                return this.toScreen(x + vx * scale, z + vz * scale);
            };
            const left = ray(peripheral.left_deg || 0, -1);
            const right = ray(peripheral.right_deg || 0, 1);
            ctx.beginPath();
            ctx.moveTo(sx, sy);
            ctx.lineTo(...left);
            ctx.moveTo(sx, sy);
            ctx.lineTo(...right);
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = "#f4b65f";
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = "#f4b65f";
            ctx.font = SMALL_FONT;
            ctx.textBaseline = "top";
            ctx.fillText(`periphery L ${peripheral.left_deg}° · R ${peripheral.right_deg}° · vertical ${peripheral.vertical_deg}°`, sx + 8, sy + 8);
        }
        const angle = Math.atan2(dy, dx);
        const half = (horizontalFov(this.payload.aspect_ratio, fov) * Math.PI) / 360;
        const length = this.aimLength();
        const [ax, ay] = this.toScreen(x + Math.cos(angle - half) * length, z + Math.sin(angle - half) * length);
        const [bx, by] = this.toScreen(x + Math.cos(angle + half) * length, z + Math.sin(angle + half) * length);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.closePath();
        ctx.fillStyle = "rgba(242,246,251,0.10)";
        ctx.fill();
        ctx.strokeStyle = "rgba(242,246,251,0.42)";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.setLineDash([2, 3]);
        ctx.strokeStyle = "rgba(242,246,251,0.55)";
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(vx, vy);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = CAMERA;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(vx - 4, vy);
        ctx.lineTo(vx + 4, vy);
        ctx.moveTo(vx, vy - 4);
        ctx.lineTo(vx, vy + 4);
        ctx.stroke();

        ctx.fillStyle = CAMERA;
        ctx.beginPath();
        ctx.arc(sx, sy, 4.5, 0, Math.PI * 2);
        ctx.fill();
    }

    drawScale(ctx, height) {
        const step = this.gridStep();
        const x0 = 12;
        const y0 = height - 14;
        const length = Math.max(12, step * this.view.scale);
        ctx.strokeStyle = "#6f7d8c";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x0 + length, y0);
        ctx.moveTo(x0, y0 - 3);
        ctx.lineTo(x0, y0 + 3);
        ctx.moveTo(x0 + length, y0 - 3);
        ctx.lineTo(x0 + length, y0 + 3);
        ctx.stroke();
        ctx.font = SMALL_FONT;
        ctx.fillStyle = "#8b98a6";
        ctx.textBaseline = "bottom";
        ctx.fillText(`${Number(step.toFixed(2))} m`, x0, y0 - 5);
    }

    destroy() {
        this.pause();
        this.observer?.disconnect();
        this.observer = null;
    }
}

app.registerExtension({
    name: "SpatialDirector.DebugMap",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_CLASS) return;

        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            if (!this.__sdMap) {
                this.__sdMap = new DebugMap(this);
                this.setSize([Math.max(this.size[0], 540), Math.max(this.size[1], MIN_HEIGHT + 130)]);
            }
            return result;
        };

        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message, ...args) {
            const result = executed?.apply(this, [message, ...args]);
            const payload = message?.spatial_debug?.[0];
            if (payload && this.__sdMap) this.__sdMap.applyPayload(payload);
            return result;
        };

        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            requestAnimationFrame(() => this.__sdMap?.draw());
            return result;
        };

        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function (...args) {
            this.__sdMap?.destroy();
            this.__sdMap = null;
            return removed?.apply(this, args);
        };
    },
});
