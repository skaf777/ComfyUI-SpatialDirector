const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
let calls = [];
let failAt = 0;
class FileReader {
    readAsDataURL(file) {
        this.result = 'data:image/png;base64,' + file.data;
        this.onload();
    }
}
const code = fs.readFileSync('web/spatial_director_keyframes_shared.js', 'utf8')
    .replace(/^import .*;\s*/m, '').replace(/\bexport\s+(?=(class|function|const|async)\b)/g, '')
    + `\nthis.ShotGallery = ShotGallery; postJSON = async (path, body) => {
        calls.push({path, body});
        if (path === '/add' && calls.filter(c => c.path === '/add').length === failAt) throw new Error('upload failed');
        return {cards: []};
    };`;
const context = { api: {}, FileReader, calls, get failAt() { return failAt; } };
vm.runInNewContext(code, context);
function gallery() {
    const g = Object.create(context.ShotGallery.prototype);
    g.node = { widgets: [{ name: 'library', value: 'test' }] };
    g.render = () => {};
    g.setStatus = (text, error) => { g.statusText = text; g.statusError = error; };
    return g;
}
(async () => {
    const files = Array.from({length: 66}, (_, i) => ({name: `image${i}.png`, data: 'YWJj'}));
    const g = gallery();
    await g.upload(files);
    assert.equal(calls.filter(c => c.path === '/add').length, 66);
    assert(calls.filter(c => c.path === '/add').every(c => c.body.images.length === 1));
    assert.match(g.statusText, /Added 66 image/);
    assert.equal(g.uploading, false);
    calls.length = 0; failAt = 3;
    const partial = gallery();
    await partial.upload(files);
    assert.match(partial.statusText, /Added 2 of 66.*image2.png.*upload failed/);
    assert.equal(partial.statusError, true);
    assert.equal(partial.uploading, false);
    console.log('Gallery upload tests passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
