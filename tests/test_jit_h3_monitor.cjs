const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

let extension, nextFrame = 0;
const frames = new Map(), pendingImages = [], painted = [];
global.app = { registerExtension(value) { extension = value; } };
global.requestAnimationFrame = fn => { const id = nextFrame++; frames.set(id, fn); return id; };
global.cancelAnimationFrame = id => frames.delete(id);
global.Option = class { constructor(text, value) { this.text = text; this.value = value; } };
global.Image = class { set src(value) { this.url = value; pendingImages.push(this); } };
class Element {
    constructor() { this.style = {}; this.children = []; this.value = '0'; }
    append(...children) { this.children.push(...children); }
    addEventListener() {}
    replaceChildren() { this.children = []; }
    add(option) { this.children.push(option); }
    remove() { this.removed = true; }
    getContext() { return { drawImage(image) { painted.push(image.url); }, clearRect() {}, strokeRect() {},
        fillRect() {}, fillText() {}, measureText() { return {width: 10}; } }; }
}
global.document = { createElement() { return new Element(); } };
const code = fs.readFileSync(require('path').join(__dirname, '../web/spatial_jit_h3.js'), 'utf8')
    .replace('import { app } from "../../scripts/app.js";', '');
vm.runInThisContext(code);
class Node {
    constructor() { this.size = [424, 400]; }
    addDOMWidget(name, type, box) { this.box = box; return {}; }
    computeSize() { return [424, 400]; }
    setSize(size) { this.size = size; }
}
extension.beforeRegisterNodeDef(Node, { name: 'SpatialDirectorJiTH3Adapter' });
const node = new Node();
node.onNodeCreated();
node.onExecuted({sd_jit: [{status:'PREVIEW', total:5, width:32, height:32, names:[], pics:[], colors:[],
    rows:Array.from({length:5}, (_, i) => ({shot:0, boxes:[], png:`frame${i}`}))}]});
const seek = node.box.children[2], play = node.box.children[3].children[0];
function tick(time) {
    const [id, fn] = frames.entries().next().value;
    frames.delete(id); fn(time);
}
function finish() { pendingImages.shift().onload(); }
assert.strictEqual(seek.value, '0');
play.onclick();
tick(0); tick(45); tick(90);
assert.strictEqual(seek.value, '2');
assert.strictEqual(pendingImages.length, 1, 'decodes must be bounded');
finish();
assert.deepStrictEqual(painted, ['data:image/png;base64,frame0']);
assert.strictEqual(pendingImages[0].url, 'data:image/png;base64,frame2');
tick(140);
finish();
assert.strictEqual(painted.at(-1), 'data:image/png;base64,frame2');
assert.strictEqual(pendingImages[0].url, 'data:image/png;base64,frame3');
seek.value = '1'; seek.oninput();
assert.strictEqual(play.textContent, '▶');
finish(); // an old decode must not paint after seeking
assert.strictEqual(painted.at(-1), 'data:image/png;base64,frame2');
finish();
assert.strictEqual(painted.at(-1), 'data:image/png;base64,frame1');
play.onclick(); tick(200); tick(250);
assert.strictEqual(seek.value, '2');
node.onRemoved();
assert.strictEqual(frames.size, 0);
assert(node.box.removed);
console.log('OK: playback from zero and after seeking, delayed images, cancellation and removal');
