const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = { setProperty() {} }; this.textContent = ''; this.listeners = {}; }
    append(...items) { this.children.push(...items); }
    appendChild(item) { this.children.push(item); }
    replaceChildren(...items) { this.children = items; this.textContent = ''; }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    setAttribute(name, value) { this[name] = value; }
    fire(name) { this.listeners[name]({ preventDefault() {}, stopPropagation() {} }); }
}
const api = { addEventListener() {}, removeEventListener() {}, apiURL: (url) => url };
const code = fs.readFileSync('web/spatial_director_keyframes_shared.js', 'utf8')
    .replace(/^import .*;\s*/m, '').replace(/\bexport\s+(?=(class|function|const|async)\b)/g, '')
    + '\nthis.ShotGallery = ShotGallery; this.analysisSignature = analysisSignature;';
const context = { api, app:{registerExtension() {}}, document: { createElement: (tag) => new Element(tag) },
    Image:class extends Element { constructor() { super('img'); } },
    ResizeObserver:class { observe() {} },
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    window: { confirm: () => true }, globalThis, URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval };
vm.runInNewContext(code, context);
vm.runInContext(fs.readFileSync('web/spatial_director_keyframe_control_v2.js','utf8')
    .replace(/^import [\s\S]*?;\r?\n/gm,'') + '\nObject.assign(this, {PhotoReplacement, ControlDiagnostics});', context);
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
gallery.contextVerified = false;
gallery.render();
assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[0]), 'ANALYZED');
assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[1]), 'FAILED');
assert.strictEqual(gallery.cardStatus({card_id:'new'}), 'PENDING');
assert.match(gallery.status.textContent, /1 analyzed.*1 failed.*current inputs unverified/);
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
gallery.node.widgets.push({name:'seed', value:123});
gallery.node.inputs.push({name:'seed', link:111});
gallery.node.widgets.find(w => w.name === 'seed').value = 456;
assert.strictEqual(context.analysisSignature(gallery.node), original);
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
async function checkStatusRefresh() {
    const saved = {...gallery.autonomousState, library_id:'TEST'};
    const library = {name:'library', value:'TEST'};
    gallery.node.widgets.push(library);
    gallery.autonomousState = saved;
    api.fetchApi = async () => { throw new Error('offline'); };
    await gallery.refreshAutonomous();
    assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[0]), 'ANALYZED');
    assert.match(gallery.status.textContent, /status update unavailable/);
    library.value = 'OTHER';
    await gallery.refreshAutonomous();
    assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[0]), 'UNKNOWN');
    assert.doesNotMatch(gallery.status.textContent, /awaiting analysis|0 analyzed/);

    library.value = 'TEST';
    let finishOld;
    api.fetchApi = () => new Promise(resolve => { finishOld = resolve; });
    const oldRequest = gallery.refreshAutonomous();
    api.fetchApi = async () => ({ok:true, json:async () => saved});
    await gallery.refreshAutonomous();
    finishOld({ok:true, json:async () => ({library_id:'TEST', cards:{}})});
    await oldRequest;
    assert.strictEqual(gallery.cardStatus(gallery.manifest.cards[0]), 'ANALYZED');
    assert.doesNotMatch(gallery.status.textContent, /status update unavailable/);
}
function checkPhotoReplacement() {
    const graph = {_nodes:[]};
    const node = gallery.node;
    node.graph = graph;
    node.__sdGallery = gallery;
    node.widgets.push({name:'photo_choices',value:''});
    const cards = ['K98','K99','K100','K101'].map((code,i) =>
        ({code, card_id:String(i+1), sha256:'hash'+i}));
    gallery.manifest.cards = cards;
    const frames = [0,12,18,24];
    const slots = cards.map((c,i) => ({card_uuid:c.card_id, code:c.code, shot_id:i === 3 ? 'S02' : 'S01',
        role:i === 0 || i === 3 ? 'START' : 'ACTION', frame:frames[i], time_s:frames[i]/24}));
    const plan = {library_id:'TEST',scope:'take5',slots};
    const lower = {graph, inputs:[{name:'keyframe_data'}], widgets:[{name:'photo_overrides',value:''}],
        getInputNode:() => ({type:'Reroute',getInputNode:() => node}), addDOMWidget:() => ({})};
    graph._nodes.push(node,lower);
    const Timeline = vm.runInContext('TimelinePreview',context);
    const preview = new Timeline(lower,{source:'execution'});
    const control = lower.__sdPhotoReplacement = new context.PhotoReplacement(lower,preview);
    assert.strictEqual(new context.ControlDiagnostics(lower).root.children.length,2);
    const doc = {library_id:'TEST',take:{duration_s:2,fps:24,frame_count:48},
        shots:[{shot_id:'S01',start_s:0,end_s:1},{shot_id:'S02',start_s:1,end_s:2}],
        guides:slots.map(s=>({status:'APPLIED',code:s.code,card_id:s.card_uuid,shot_id:s.shot_id,frame_index:s.frame}))};
    const editor = {source:'director',scope:plan.scope,originals:cards.map(c=>c.card_id),
        cards:cards.map(c=>({id:c.card_id,code:c.code,sha256:c.sha256}))};
    const widget = node.widgets.find(w=>w.name==='photo_choices');
    gallery.selectedId = '';
    lower.widgets[0].value = JSON.stringify({scope:'previous',choices:{0:{id:'3',sha256:'hash2'}}});
    gallery.receivePhotoPlan({...plan, scope:'single', slots:slots.slice(0,1), unconfirmed:['previous']});
    assert.match(preview.header.textContent, /Подтвердите фото.*Vision Director/);
    assert.strictEqual(control.select.disabled,false);
    assert.strictEqual(gallery.selectedId,'1');
    const keep = gallery.detail.children[1].children.find(el => el.textContent.includes('Оставить выбор'));
    keep.fire('click');
    assert.strictEqual(lower.widgets[0].value,'');
    assert.strictEqual(gallery.queuedChoices(),'');
    assert.doesNotMatch(preview.header.textContent, /Подтвердите фото/);
    gallery.receivePhotoPlan(plan);
    control.receive(doc,editor);
    gallery.selectedId = '2';
    gallery.render();
    assert.deepStrictEqual(Array.from(control.select.children,c=>[c.text,c.title,c.value]),
        [['№01','K98','1'],['№02','K99','2'],['№03','K100','3'],['№04','K101','4']]);
    assert.strictEqual(gallery.detail.children[0].children[0].textContent,'№02');
    assert.strictEqual(gallery.detail.children[0].children[0].title,'K99');
    let selector = gallery.detail.children[1].children[0];
    assert.strictEqual(selector.value,'');
    assert.match(selector.children[3].text,/S01.*кадр 18.*№03/);
    selector.value = '2';
    selector.fire('change');
    assert.strictEqual(preview.currentGuide.frame_index,18);
    assert.strictEqual(control.select.value,'3');
    const replace = gallery.detail.children[1].children[1];
    assert.match(replace.textContent,/Заменить №03 на №02/);
    replace.fire('click');
    assert.strictEqual(control.select.value,'2');
    assert.match(preview.header.textContent,/pending Run/);
    assert.match(gallery.detail.children[2].textContent,/Ваш выбор/);
    assert.deepStrictEqual(JSON.parse(widget.value),{take5:{2:{id:'2',sha256:'hash1'}}});
    // Both keys now show the second photo. The arrows must still visit each position.
    preview.previousButton.fire('click');
    assert.strictEqual(preview.currentGuide.frame_index,12);
    assert.strictEqual(gallery.targetSlot,1);
    preview.nextButton.fire('click');
    assert.strictEqual(gallery.targetSlot,2);
    preview.nextButton.fire('click');
    assert.strictEqual(preview.currentGuide.shot_id,'S02');
    control.select.value = '1';
    control.select.fire('change');
    assert.strictEqual(gallery.assignmentsFor(cards[0]).length,2);
    assert.deepStrictEqual(Object.keys(JSON.parse(widget.value).take5),['2','3']);
    assert.strictEqual(lower.widgets[0].value,'');
    const saved = JSON.parse(JSON.stringify(node.properties.sdPhotoPlan));
    gallery.receivePhotoPlan({...plan,scope:'other',slots:[slots[1],slots[0]]});
    assert.strictEqual(control.select.disabled,false);
    assert.strictEqual(control.select.value,'2');
    assert.match(preview.previewInfo.textContent,/№02.*кадр 12/);
    preview.nextButton.fire('click');
    assert.match(preview.previewInfo.textContent,/№01.*кадр 0/);
    control.select.value = '4';
    control.select.fire('change');
    assert.deepStrictEqual(JSON.parse(widget.value).other, {1:{id:'4',sha256:'hash3'}});
    control.select.value = '1';
    control.select.fire('change');
    assert.strictEqual(gallery.assignmentsFor(cards[0]).length,1);
    node.widgets.find(w=>w.name==='seed').value++;
    gallery.receivePhotoPlan(saved.plan);
    assert.strictEqual(node.properties.sdPhotoPlan.signature,saved.signature);
    assert.strictEqual(control.select.disabled,false);
    gallery.targetPhoto(2);
    gallery.detail.children[1].children.find(el=>el.textContent.startsWith('Вернуть')).fire('click');
    assert.deepStrictEqual(Object.keys(JSON.parse(widget.value).take5),['3']);
    assert.strictEqual(control.select.value,'3');
    gallery.choosePhoto(3,'4');
    assert.strictEqual(widget.value,'');
    gallery.receivePhotoPlan(null);
    assert.strictEqual(control.select.disabled,false);
    preview.showTime(0);
    preview.stepPreview(1);
    control.select.value = '3';
    control.select.fire('change');
    assert.deepStrictEqual(JSON.parse(widget.value), {take5:{1:{id:'3',sha256:'hash2'}}});
    control.select.value = '2';
    control.select.fire('change');
    assert.strictEqual(widget.value,'');

    // Old saved PHOTO selection is sent upstream and adopted only for the matching take.
    const old = {scope:'old',choices:{1:{id:'4',sha256:'hash3'}}};
    lower.widgets[0].value = JSON.stringify(old);
    assert.deepStrictEqual(JSON.parse(gallery.queuedChoices())._legacy,[old]);
    gallery.receivePhotoPlan({...plan,legacy_scopes:['old'],adopted:old.choices});
    assert.strictEqual(lower.widgets[0].value,'');
    assert.deepStrictEqual(JSON.parse(gallery.queuedChoices()),{take5:old.choices});
    gallery.receivePhotoPlan({...plan,scope:'single',slots:slots.slice(0,1)});
    assert.strictEqual(gallery.targetSlot,0);
    assert.strictEqual(gallery.detail.children[1].children[0].tag,'button');

    gallery.manifest.cards = [];
    gallery.syncPhotoLibrary();
    assert.strictEqual(gallery.photoPlan,null);
    assert.strictEqual(control.select.children.length,0);
    assert.strictEqual(control.select.disabled,true);
    gallery.manifest.cards = [{code:'K158',card_id:'new',enabled:true}];
    gallery.manifest.batch_first_number = 158;
    gallery.syncPhotoLibrary();
    assert.strictEqual(control.select.children[0].text,'№01');
    assert.strictEqual(control.select.children[0].value,'new');
    assert.strictEqual(control.select.disabled,true);
    assert.match(preview.header.textContent,/Новая партия/);
}
checkReviewButtons().then(checkStatusRefresh).then(checkPhotoReplacement).then(() => console.log('Gallery status, review and synchronized PHOTO tests passed'))
    .catch(error => { console.error(error); process.exitCode = 1; });
