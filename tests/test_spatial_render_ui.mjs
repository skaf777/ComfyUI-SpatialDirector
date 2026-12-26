import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const source = await readFile(new URL("../web/spatial_director_render_ui.js", import.meta.url), "utf8");
let extension;
const app = {canvas:{ctx:{save(){},restore(){},measureText(s){return {width:s.length*8}}},graph_mouse:[0,0]},registerExtension(e){extension=e}};
const context=vm.createContext({console,app,setTimeout,clearTimeout,globalThis:null,window:{addEventListener(){},removeEventListener(){}},LiteGraph:{NODE_SLOT_HEIGHT:20}});context.globalThis=context;
const module = new vm.SourceTextModule(source,{context});
await module.link(async () => new vm.SyntheticModule(["app"],function(){this.setExport("app",app)},{context}));
await module.evaluate();
const fields=["storyboard_result","scene_json","duration","debug_log","gpu_acceleration","report_object_occlusion","full_spatial_context","ascii_spatial_map","contrast_previs","perspective","peripheral_vision","peripheral_horizontal","peripheral_left","peripheral_right","peripheral_vertical","proxy_opacity","proxy_edge_width","original_take","reference_metadata","cinematic_motion","motion_strength"];
const initial=["take\r\ntext","{}",2,false,false,false,true,false,false,31.25,true,0,20,20,21,75,4,"α\r\nβ","",false,40];
class Node {
 constructor(){this.widgets=fields.map((name,i)=>({name,value:initial[i],type:typeof initial[i],hidden:false,options:{},callback(){}}));this.inputs=fields.map(name=>({name,link:null,widget:{name},pos:[10,10]}));this.outputs=Array.from({length:10},(_,i)=>({name:String(i)}));this.size=[420,800];this.graph={beforeChange(){},afterChange(){},change(){},incrementVersion(){}};this.onNodeCreated();}
 addCustomWidget(w){this.widgets.push(w)}
 computeSize(){return [420,200+this.widgets.at(-1).computeSize(420)[1]]}
 setSize(s){this.size=s}
 setDirtyCanvas(){}
 serialize(){return {widgets_values:this.widgets.filter(w=>w.serialize!==false).map(w=>w.value),inputs:this.inputs.map(s=>({name:s.name,link:s.link,widget:s.widget,pos:s.pos}))}}
 onNodeCreated(){}
 onConfigure(){}
 onConnectionsChange(){}
 onRemoved(){}
}
extension.beforeRegisterNodeDef(Node,{name:"SpatialDirectorRender"});
const n=new Node(), panel=n.widgets.at(-1), baseline=n.serialize().widgets_values;
assert.deepEqual(baseline,initial);
assert.equal(n.widgets[0].type,"string");
assert.equal(n.widgets[0].hidden,true);
n.onConfigure();
const primaryInputs=n.inputs.slice(0,3);
assert(primaryInputs.every(s=>s.link===null && !s.widget));
assert.equal(new Set(primaryInputs.map(s=>s.pos[1])).size,3);
assert(n.serialize().inputs.slice(0,3).every(s=>s.widget?.name===s.name));
for (const name of ["storyboard_result","scene_json","duration","original_take","reference_metadata"]) n.inputs.find(s=>s.name===name).link=fields.indexOf(name);
n.onConnectionsChange();
const connected=n.inputs.filter(s=>s.link!==null);
assert.equal(new Set(connected.map(s=>s.pos[1])).size,5);
assert(connected.every(s=>!s.widget));
assert(n.serialize().inputs.filter(s=>s.link!==null).every(s=>s.widget));
assert(connected.every(s=>!s.widget));
const perspective=n.widgets.find(w=>w.name==="perspective");
perspective.options={round:.1,precision:1};
perspective.setValue=function(v){this.value=Number((Math.round(v/this.options.round)*this.options.round).toFixed(this.options.precision))};
panel.top=200;
panel.mouse({type:"pointerdown"},[216.36,200+4+2*41+18]);
panel.mouse({type:"pointerup"},[216.36,200+4+2*41+18]);
assert.equal(perspective.value,12.75);
assert.deepEqual(perspective.options,{round:.1,precision:1});
perspective.value=initial[9];
const before=n.serialize().widgets_values;
panel.top=200;
panel.mouse({type:"pointerdown"},[20,200+4+3*41+10]); // ADVANCED: three primary inputs are linked
assert.deepEqual(n.serialize().widgets_values,before);
assert(n.size[1]>200);
const m=new Node();assert.notEqual(m.widgets.at(-1),panel);
const converted=m.widgets.find(w=>w.name==="storyboard_result");
converted.type="converted-widget";
const convertedSlot=m.inputs[0];convertedSlot.widget=undefined;convertedSlot.link=42;
m.inputs[1].link=43;m.onConnectionsChange();
assert.notEqual(convertedSlot.pos[1],m.inputs[1].pos[1]);
assert.equal(converted.type,"converted-widget");
const one=n.inputs.find(s=>s.name==="original_take");one.link=null;n.onConnectionsChange();assert.equal(one.widget.name,"original_take");
assert.deepEqual(n.serialize().widgets_values,initial);
n.inputs[0].link=null;n.onConnectionsChange();
assert.equal(n.inputs[0].widget,undefined);
assert.equal(n.serialize().widgets_values[0],initial[0]);
n.onRemoved();assert.equal(n.widgets[0].hidden,false);m.onRemoved();
console.log("PASS: real adapter: serialization, widget preservation, linked socket geometry, folds, disconnect, instance isolation");
