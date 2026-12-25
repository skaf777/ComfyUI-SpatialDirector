const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = { setProperty() {} }; this.textContent = ''; }
    append(...items) { this.children.push(...items); }
    appendChild(item) { this.children.push(item); }
    replaceChildren(...items) { this.children = items; this.textContent = ''; }
    addEventListener() {}
}
const api = { addEventListener() {}, removeEventListener() {}, apiURL: (url) => url };
const code = fs.readFileSync('web/spatial_director_keyframes_shared.js', 'utf8')
    .replace(/^import .*;\s*/m, '').replace(/\bexport\s+(?=(class|function|const|async)\b)/g, '')
    + '\nthis.ShotGallery = ShotGallery;';
const context = { api, document: { createElement: (tag) => new Element(tag) },
    globalThis, URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval };
vm.runInNewContext(code, context);
const gallery = Object.create(context.ShotGallery.prototype);
gallery.node = { widgets: [{name:'autonomous', value:true}, {name:'enabled', value:true}], inputs: [] };
gallery.autonomousToggle = new Element('button');
gallery.toggle = new Element('button');
gallery.grid = new Element('div');
gallery.detail = new Element('div');
gallery.status = new Element('div');
gallery.manifest = {library_id:'TEST', cards:[{card_id:'1',code:'K01'}, {card_id:'2',code:'K02'}]};
gallery.autonomousState = {context_hash:'abc', characters:[{char_id:'a',name:'A'}], cards:{
    '1': {status:'ANALYZED', analysis:{description:'Frame', subjects:[{char_id:'a',picture:1,identity_status:'CONFIRMED'}], camera:{}, environment:{}}},
    '2': {status:'FAILED', reason:'Invalid response', attempts:2}
}};
gallery.contextVerified = true;
gallery.contextChanged = false;
gallery.selectedId = '2';
gallery.render();
assert.match(gallery.status.textContent, /2 photographs.*1 analyzed.*1 failed/);
assert.match(gallery.detail.children[1].textContent, /Invalid response.*Repair attempts: 2/s);
gallery.selectedId = '1';
gallery.renderDetail();
assert.match(gallery.detail.children[1].textContent, /A.*Picture 1.*CONFIRMED/s);
gallery.contextChanged = true;
assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[0]), 'PENDING');
console.log('Autonomous gallery status tests passed');
