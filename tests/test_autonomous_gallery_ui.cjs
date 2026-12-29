const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = { setProperty() {} }; this.textContent = ''; this.listeners = {}; }
    append(...items) { this.children.push(...items); }
    appendChild(item) { this.children.push(item); }
    replaceChildren(...items) { this.children = items; this.textContent = ''; }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    fire(name) { this.listeners[name]({ preventDefault() {}, stopPropagation() {} }); }
}
const api = { addEventListener() {}, removeEventListener() {}, apiURL: (url) => url };
const code = fs.readFileSync('web/spatial_director_keyframes_shared.js', 'utf8')
    .replace(/^import .*;\s*/m, '').replace(/\bexport\s+(?=(class|function|const|async)\b)/g, '')
    + '\nthis.ShotGallery = ShotGallery; this.analysisSignature = analysisSignature;';
const context = { api, document: { createElement: (tag) => new Element(tag) },
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    window: { confirm: () => true }, globalThis, URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval };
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
gallery.directorBindings = [
    {card_uuid:'1', shot_id:'S02', time_s:1.5, role:'START'},
    {card_uuid:'1', shot_id:'S03', time_s:4, role:'ACTION'},
];
gallery.render();
const badge = gallery.grid.children[0].children[0].children.find((item) => item.textContent.includes('S02'));
assert.match(badge.textContent, /S02.*1\.50s.*START/);
assert.match(gallery.detail.children[1].textContent, /S02.*START.*S03.*ACTION/s);

const provider = { name:'provider', value:'DeepSeek' };
const effort = { name:'image_analysis_thinking', value:'OFF' };
gallery.node.widgets.push(provider, effort);
const original = context.analysisSignature(gallery.node);
effort.value = 'LOW';
assert.strictEqual(context.analysisSignature(gallery.node), original);
gallery.node.widgets.push({ name:'image_quality', value:75 });
assert.notStrictEqual(context.analysisSignature(gallery.node), original);

async function checkReviewButtons() {
    const calls = [];
    api.fetchApi = async (url, options) => {
        assert.ok(url.endsWith('/review'));
        calls.push(JSON.parse(options.body));
        return {ok:true, json:async () => ({})};
    };
    gallery.refresh = async () => {};
    gallery.contextChanged = false;
    gallery.selectedId = '2';
    const entry = gallery.autonomousState.cards['2'];
    Object.assign(entry, {key:'selected', source_hash:'document', review_subjects:[
        {screen_position:'left'}, {screen_position:'right'}]});
    gallery.renderDetail();
    const button = (parent, label) => parent.children.find(e => e.textContent === label);
    button(gallery.detail.children[0], 'SET CHARACTERS').fire('click');
    const panel = gallery.detail.children[0];
    assert.match(panel.children[1].children[0].textContent, /right/);
    const save = button(panel.children[2], 'SAVE');
    assert.ok(save.disabled);
    panel.children[1].children[1].value = 'a';
    panel.fire('change');
    assert.strictEqual(save.disabled, false);
    save.fire('click');
    await new Promise(resolve => setImmediate(resolve));
    assert.deepStrictEqual(calls[0], {action:'assign', assignments:[{subject:1,char_id:'a'}], library:'TEST',
                                      card_id:'2', context_hash:'abc', key:'selected', source_hash:'document'});
    gallery.renderDetail();
    button(gallery.detail.children[0], 'RETRY PHOTO').fire('click');
    await new Promise(resolve => setImmediate(resolve));
    assert.strictEqual(calls[1].action, 'retry');
    assert.strictEqual(calls[1].card_id, '2');
}
checkReviewButtons().then(() => console.log('Autonomous gallery status and review tests passed'))
    .catch(error => { console.error(error); process.exitCode = 1; });
