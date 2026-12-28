import { app } from "../../scripts/app.js";

// The original widgets remain the source of values and retain their serialization.
const INSTALLED = Symbol.for("spatialDirector.render.uiA.installed");
const states = new WeakMap(), sockets = new WeakMap(), originals = new WeakMap();
const groups = [
    ["PREVIS", ["contrast_previs", "proxy_opacity", "proxy_edge_width"]],
    ["SPATIAL CONTEXT", ["full_spatial_context", "ascii_spatial_map", "report_object_occlusion"]],
    ["PERIPHERAL VISION", ["peripheral_horizontal", "peripheral_left", "peripheral_right", "peripheral_vertical"], "peripheral_vision"],
    ["TAKE & REFERENCES", ["original_take", "reference_metadata"]],
    ["SYSTEM", ["gpu_acceleration", "debug_log"]],
];
const main = ["cinematic_motion", "motion_strength", "perspective", "wide_dolly_zoom", "wide_dolly_amount"];
const mainToggles = new Set(["cinematic_motion", "wide_dolly_zoom"]);
const primary = ["storyboard_result", "scene_json", "duration"];
const managed = new Set([...primary, ...main, ...groups.flatMap(([, fields, toggle]) => toggle ? [toggle, ...fields] : fields)]);
const labels = { storyboard_result:"STORYBOARD_RESULT", scene_json:"SCENE_JSON", duration:"DURATION", cinematic_motion:"Cinematic Motion", motion_strength:"Motion Strength", perspective:"Perspective", wide_dolly_zoom:"Wide Dolly Zoom", wide_dolly_amount:"Wide Amount", contrast_previs:"Contrast Previs", proxy_opacity:"Proxy Opacity", proxy_edge_width:"Proxy Edge Width", full_spatial_context:"Full Spatial Context", ascii_spatial_map:"ASCII Spatial Map", report_object_occlusion:"Object Occlusion", peripheral_horizontal:"Horizontal", peripheral_left:"Left", peripheral_right:"Right", peripheral_vertical:"Vertical", original_take:"Original Take", reference_metadata:"Reference Metadata", gpu_acceleration:"GPU Acceleration", debug_log:"Debug Log" };
const numbers = { motion_strength:[0,100,5,"%"], perspective:[0,100,.25,""], wide_dolly_amount:[0,100,1,"%"], proxy_opacity:[0,100,1,"%"], proxy_edge_width:[1,12,1," px"], peripheral_horizontal:[0,90,1,"°"], peripheral_left:[0,90,1,"°"], peripheral_right:[0,90,1,"°"], peripheral_vertical:[0,90,1,"°"], duration:[0,Infinity,.1,""] };
const textFields = new Set(["storyboard_result", "scene_json", "original_take", "reference_metadata"]);
const widget = (node, id) => node.widgets?.find(w => w.name === id);
const value = (node, id) => widget(node, id)?.value;
const linked = (node, id) => (node.inputs || []).some(s => (s.name === id || s.widget?.name === id || sockets.get(s)?.widget?.name === id) && s.link != null);
const dirty = node => node.setDirtyCanvas?.(true, true);

function hideOriginals(node) {
    for (const w of node.widgets || []) {
        if (!managed.has(w.name)) continue;
        if (typeof w.type === "string" && w.type.startsWith("converted-widget")) continue;
        if (!originals.has(w)) originals.set(w, { hidden:w.hidden, extension:w.visibility?.suppression?.byExtension, draw:w.draw, ownDraw:Object.hasOwn(w,"draw"), computeSize:w.computeSize, ownCompute:Object.hasOwn(w,"computeSize"), element:w.element, display:w.element?.style.display });
        if (w.visibility?.suppression) w.visibility.suppression.byExtension = true;
        else w.hidden = true;
        w.computeSize = () => [0, -4];
        w.draw = () => {};
        if (w.element) w.element.style.display = "none";
    }
}
function showConnectedSockets(node) {
    const state = states.get(node);
    let row = 0;
    for (const slot of node.inputs || []) {
        let saved = sockets.get(slot);
        const name = slot.widget?.name || saved?.widget?.name || slot.name;
        if (managed.has(name)) {
            const converted = typeof widget(node,name)?.type === "string" && widget(node,name).type.startsWith("converted-widget");
            if(converted && !slot.widget && !saved){saved={widget:undefined,pos:slot.pos,converted:true};sockets.set(slot,saved)}
            const show = primary.includes(name) || slot.link != null || state?.exposed.has(name) || converted;
            if (show && !slot.widget && !saved) sockets.set(slot, {widget:undefined, pos:slot.pos});
            if (show && slot.widget) { sockets.set(slot, {widget:slot.widget, pos:slot.pos}); slot.widget = undefined; }
            else if (!show && !slot.widget && saved) { slot.widget = saved.widget; slot.pos = saved.pos; sockets.delete(slot); }
            if (show && sockets.has(slot)) slot.pos = [10, (node.constructor.slot_start_y || 0) + (row + .7) * (globalThis.LiteGraph?.NODE_SLOT_HEIGHT || 20)];
        }
        if (!slot.widget) row++;
    }
}
function withSocketMetadata(node, fn) {
    const restored = [];
    for (const slot of node.inputs || []) if (!slot.widget && sockets.has(slot)) { const saved=sockets.get(slot); restored.push([slot,slot.pos]); slot.widget = saved.widget; slot.pos=saved.pos; }
    try { return fn(); } finally { for (const [slot,pos] of restored) {slot.widget = undefined;slot.pos=pos;} }
}
function relayout(node) {
    const state = states.get(node); if (!state) return;
    showConnectedSockets(node); hideOriginals(node);
    const width = node.size?.[0] || 400;
    const size = node.computeSize?.();
    if (size) node.setSize?.([width, size[1]]);
    dirty(node);
}
function changed(node, name, next, event) {
    const w = widget(node, name);
    if (!w || linked(node,name) || Object.is(w.value,next)) return false;
    const old = w.value;
    // The installed FLOAT callback derives one decimal from its default options,
    // although the schema's perspective step is 0.25. Limit this override to the
    // native callback and restore the widget options immediately afterwards.
    const opts=w.options, precision=opts?.precision, round=opts?.round;
    try {
        if(name==="perspective" && opts){opts.precision=2;opts.round=.25}
        if (typeof w.setValue === "function") w.setValue(next, { e:event, node, canvas:app.canvas });
        else { w.value = next; w.callback?.call(w,next,app.canvas,node,null,event); node.onWidgetChanged?.(name,next,old,w); node.graph?.incrementVersion?.(); }
    } finally {if(name==="perspective" && opts){if(precision===undefined)delete opts.precision;else opts.precision=precision;if(round===undefined)delete opts.round;else opts.round=round}}
    return true;
}
function apply(node, name, next, event) {
    if (linked(node,name) || !widget(node,name) || Object.is(value(node,name),next)) return false;
    node.graph?.beforeChange?.();
    let did=false;
    try { did=changed(node,name,next,event); if(did)node.graph?.change?.(); }
    finally { node.graph?.afterChange?.(node); }
    if (did) { app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.captureCanvasState?.(); dirty(node); }
    return did;
}
function normalize(id, input) {
    const [min,max,step] = numbers[id];
    const raw = typeof input === "string" ? input.trim().replace(",", ".") : input;
    if (raw === "" || !Number.isFinite(Number(raw))) throw Error("Enter a valid number");
    return Math.max(min, Math.min(max, Math.round((min + Math.round((Number(raw)-min)/step)*step)*100)/100));
}
function rows(node) {
    const s = states.get(node), out = [];
    for (const id of primary) if (widget(node,id) && !linked(node,id)) out.push({kind:id === "duration" ? "number" : "text", id, label:labels[id], depth:0});
    for (const id of main) if (widget(node,id)) out.push({kind:mainToggles.has(id) ? "toggle" : "slider", id, label:labels[id], depth:0});
    out.push({kind:"header", id:"ADVANCED", label:"ADVANCED", open:s.advanced, depth:0});
    if (s.advanced) for (const [id, fields, toggle] of groups) {
        const open = s.expanded.has(id);
        out.push({kind:"header",id,label:id,open,toggle,depth:1});
        if (open) for (const field of fields) if (widget(node,field)) out.push({kind:textFields.has(field)?"text":numbers[field]?"number":"toggle",id:field,label:labels[field],depth:2});
    }
    return out;
}
function layout(node,width,top=0) {
    let y = top + 4;
    const list = rows(node).map(r => { const x=10+(r.depth===1?10:r.depth===2?22:0); const row={...r,x,y,w:Math.max(1,width-x-10),h:36}; y+=41; return row; });
    return { rows:list,height:y-top+5 };
}
function rounded(ctx,x,y,w,h,fill,stroke) { ctx.beginPath(); ctx.roundRect(x,y,Math.max(0,w),h,6); if(fill){ctx.fillStyle=fill;ctx.fill()} if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke()} }
function drawToggle(ctx,x,y,on) { rounded(ctx,x,y,44,22,on?"#57bc4e":"#57595d"); ctx.beginPath(); ctx.fillStyle="#fff"; ctx.arc(x+(on?33:11),y+11,9,0,Math.PI*2); ctx.fill(); }
function disabled(node,id) { return linked(node,id) || (id==="motion_strength" && !value(node,"cinematic_motion")) || (id==="wide_dolly_amount" && !value(node,"wide_dolly_zoom")) || (id==="perspective" && !!value(node,"wide_dolly_zoom")) || (id?.startsWith("peripheral_") && id!=="peripheral_vision" && !value(node,"peripheral_vision")); }
function format(id,v) { if (id==="perspective") return Number.isInteger(Number(v)) ? Number(v).toFixed(1) : String(v); return String(v ?? "")+(numbers[id]?.[3] || ""); }
function sliderRange(ctx,r) { const reserve=Math.max(ctx.measureText(r.id==="perspective"?"100.00":"100%").width,40)+20; const start=Math.max(r.x+r.w*.47,r.x+ctx.measureText(r.label).width+24); return [Math.min(start,r.x+r.w-reserve-24),r.x+r.w-reserve]; }
function paint(node,ctx,width,top) {
    const s=states.get(node); if(!s || node.flags?.collapsed) return;
    ctx.save(); ctx.textBaseline="middle";
    for (const r of layout(node,width,top).rows) {
        const {x,y,w,h}=r, isLinked=linked(node,r.id), dim=disabled(node,r.id);
        ctx.globalAlpha=dim ? 0.48 : 1;
        rounded(ctx,x,y,w,h,r.kind==="header"?"#333436":"#222325","#545558");
        ctx.fillStyle="#f0f0f0"; ctx.font=r.kind==="header"?"bold 14px Arial":"16px Arial"; ctx.textAlign="left";
        const label=r.kind==="header"?`${r.open?"▼":"▶"}  ${r.label}`:r.label;
        ctx.fillText(label,x+12,y+h/2,Math.max(1,w-(r.toggle?72:r.kind==="toggle"?68:120)));
        if (r.kind==="header" && r.toggle) { if(linked(node,r.toggle)){ctx.textAlign="right";ctx.fillText("Linked",x+w-10,y+h/2)} else drawToggle(ctx,x+w-54,y+7,!!value(node,r.toggle)); }
        else if (isLinked) {ctx.textAlign="right";ctx.font="14px Arial";ctx.fillText("Linked",x+w-10,y+h/2)}
        else if(r.kind==="toggle") drawToggle(ctx,x+w-54,y+7,!!value(node,r.id));
        else if(r.kind==="slider") {
            const [start,end]=sliderRange(ctx,r), v=s.drag?.id===r.id?s.drag.value:Number(value(node,r.id)), ratio=Math.max(0,Math.min(1,v/100));
            rounded(ctx,start,y+15,Math.max(1,end-start),6,"#57595d"); rounded(ctx,start,y+15,Math.max(0,(end-start)*ratio),6,"#69ca5e");
            ctx.beginPath();ctx.fillStyle="#fff";ctx.arc(start+(end-start)*ratio,y+18,8,0,Math.PI*2);ctx.fill();ctx.textAlign="right";ctx.fillText(format(r.id,v),x+w-10,y+18);
        } else if(r.kind==="number" || r.kind==="text") { rounded(ctx,x+w-108,y+5,98,26,"#18191a","#545558");ctx.fillStyle="#f0f0f0";ctx.textAlign="right";ctx.fillText(r.kind==="text"?"Edit…":format(r.id,value(node,r.id)),x+w-17,y+18,85); }
    }
    ctx.restore();
}
function closeDialog(node) { const s=states.get(node); if(s?.dialog){s.dialog.remove();s.dialog=null;} }
function edit(node,id,event) {
    if (linked(node,id)) return;
    closeDialog(node); const s=states.get(node), original=value(node,id), numeric=!!numbers[id];
    const overlay=document.createElement("div"), box=document.createElement("div"), title=document.createElement("div"), input=document.createElement(numeric?"input":"textarea"), error=document.createElement("div"), buttons=document.createElement("div"), save=document.createElement("button"), cancel=document.createElement("button");
    Object.assign(overlay.style,{position:"fixed",inset:"0",zIndex:"10000",background:"#000a",display:"grid",placeItems:"center"});
    Object.assign(box.style,{background:"#262729",color:"#eee",padding:"16px",borderRadius:"6px",width:"min(640px,85vw)",font:"14px Arial"});
    title.textContent=labels[id]; input.value=String(original??""); const initial=input.value;
    Object.assign(input.style,{display:"block",boxSizing:"border-box",width:"100%",height:numeric?"36px":"280px",margin:"12px 0",background:"#18191a",color:"#eee",border:"1px solid #545558",padding:"8px"});
    error.style.color="#ffaf9e"; save.textContent="Save"; cancel.textContent="Cancel"; buttons.append(save,cancel); box.append(title,input,error,buttons);overlay.append(box);document.body.append(overlay);s.dialog=overlay;
    cancel.onclick=()=>closeDialog(node); overlay.onclick=e=>{if(e.target===overlay)closeDialog(node)};
    save.onclick=()=>{ if(linked(node,id)){error.textContent="This input is linked.";return} if(input.value===initial){closeDialog(node);return} let next=input.value; try {if(numeric)next=normalize(id,next); if(id==="reference_metadata" && next.trim()) JSON.parse(next);}catch(e){error.textContent=id==="reference_metadata"?"Invalid JSON: "+e.message:e.message;return} apply(node,id,next,event);closeDialog(node); };
    overlay.onkeydown=e=>{e.stopPropagation();if(e.key==="Escape"){e.preventDefault();closeDialog(node)}else if(e.key==="Enter" && numeric){e.preventDefault();save.click()}else if(numeric && (e.key==="ArrowUp" || e.key==="ArrowDown")){e.preventDefault();try{input.value=String(normalize(id,Number(input.value)+(e.key==="ArrowUp"?1:-1)*numbers[id][2]))}catch{}}};
    input.focus();
}
function tooltip(node,r) { if(!r)return ""; const extra={peripheral_horizontal:" left=min(90, Horizontal+Left); right=min(90, Horizontal+Right).",report_object_occlusion:" Adds an occlusion report including visible pixels and occluding objects; render visibility remains active.",ascii_spatial_map:" Adds the spatial map to PROMPT.",proxy_opacity:" Controls OPEN/CUSTOM proxy opacity in PREVIS.",proxy_edge_width:" Controls OPEN/CUSTOM proxy edges in PREVIS.",gpu_acceleration:" Uses the existing acceleration with CPU fallback."}; return (widget(node,r.id||r.toggle)?.tooltip||"")+(extra[r.id]||""); }
function stopDrag(node,commit,event) { const s=states.get(node); if(!s?.drag)return; const d=s.drag;s.drag=null;window.removeEventListener("pointerup",d.up);window.removeEventListener("pointercancel",d.cancel);window.removeEventListener("keydown",d.key);if(commit)apply(node,d.id,d.value,event);dirty(node); }
function interact(node,event,pos,top) {
    const s=states.get(node);if(!s || node.flags?.collapsed)return false;
    const type=event.type||"", [x,y]=pos;
    if(s.drag){ if(/move/.test(type)){const d=s.drag;d.value=normalize(d.id,(x-d.start)/Math.max(1,d.end-d.start)*100);dirty(node);} else if(/up/.test(type))stopDrag(node,true,event);else if(/cancel/.test(type))stopDrag(node,false,event);return true; }
    const r=layout(node,node.size[0],top).rows.find(a=>x>=a.x&&x<=a.x+a.w&&y>=a.y&&y<=a.y+a.h);
    if(!r || /move|up|cancel/.test(type))return false;
    if(r.kind==="header") { if(r.toggle && x>=r.x+r.w-64){if(!linked(node,r.toggle))apply(node,r.toggle,!value(node,r.toggle),event);return true;} if(r.id==="ADVANCED")s.advanced=!s.advanced;else if(!s.expanded.delete(r.id))s.expanded.add(r.id);relayout(node);return true; }
    if(disabled(node,r.id))return true;
    if(r.kind==="toggle")apply(node,r.id,!value(node,r.id),event);
    else if(r.kind==="text" || r.kind==="number")edit(node,r.id,event);
    else if(r.kind==="slider") {
        const ctx=app.canvas?.ctx; if(!ctx)return true;ctx.save();ctx.font="16px Arial";const [start,end]=sliderRange(ctx,r);ctx.restore();
        if(x>end+10){edit(node,r.id,event);return true;}
        const d={id:r.id,start,end,value:normalize(r.id,(x-start)/Math.max(1,end-start)*100)};
        d.up=e=>stopDrag(node,true,e);d.cancel=e=>stopDrag(node,false,e);d.key=e=>{if(e.key==="Escape")stopDrag(node,false,e)};s.drag=d;window.addEventListener("pointerup",d.up);window.addEventListener("pointercancel",d.cancel);window.addEventListener("keydown",d.key);dirty(node);
    }
    return true;
}
function dispose(node) {
    const s=states.get(node);if(!s)return;stopDrag(node,false);closeDialog(node);if(s.timer)clearTimeout(s.timer);
    for (const slot of node.inputs || []) {const saved=sockets.get(slot);if(saved){slot.widget=saved.widget;slot.pos=saved.pos;sockets.delete(slot)}}
    for (const w of node.widgets || []) {const saved=originals.get(w);if(!saved)continue;
        if(w.visibility?.suppression)w.visibility.suppression.byExtension=saved.extension;else w.hidden=saved.hidden;
        if(saved.ownDraw)w.draw=saved.draw;else delete w.draw;
        if(saved.ownCompute)w.computeSize=saved.computeSize;else delete w.computeSize;
        if(saved.element)saved.element.style.display=saved.display;originals.delete(w);
    }
    if(s.panel){s.panel.hidden=true;s.panel.computeSize=()=>[0,-4];s.panel.draw=()=>{};s.panel.mouse=()=>false}
    states.delete(node);
}
function install(node) {
    if(states.has(node))return;
    const s={advanced:false,expanded:new Set(),exposed:new Set(),panel:null,dialog:null,drag:null};states.set(node,s);
    hideOriginals(node);
    const panel={name:"spatialdirector_render_ui_a",type:"custom",serialize:false,options:{serialize:false},computeSize(width){try{return [width,layout(node,width).height]}catch(e){dispose(node);console.error("SpatialDirector Render UI",e);return [0,-4]}},draw(ctx,n,width,y){try{this.top=y;paint(node,ctx,width,y)}catch(e){dispose(node);console.error("SpatialDirector Render UI",e)}},mouse(event,pos){try{return interact(node,event,pos,this.top||0)}catch(e){dispose(node);console.error("SpatialDirector Render UI",e);return false}}};
    s.panel=panel;node.addCustomWidget(panel);
    s.timer=setTimeout(()=>{s.timer=null;try{relayout(node)}catch(e){dispose(node);console.error("SpatialDirector Render UI",e)}},0);
}
export function registerRenderUI(type,data) {
    if(data?.name!=="SpatialDirectorRender")return;
    const p=type.prototype;if(Object.hasOwn(p,INSTALLED))return;Object.defineProperty(p,INSTALLED,{value:true});
    for(const name of ["onNodeCreated","onConfigure","onConnectionsChange","onMouseMove","onRemoved"]) {
        const previous=p[name];p[name]=function(...args){const result=previous?.apply(this,args);try{if(name==="onNodeCreated")install(this);else if(name==="onRemoved")dispose(this);else if(name==="onMouseMove"){const s=states.get(this),pos=args[1];if(s&&pos){const r=layout(this,this.size[0],s.panel.top||0).rows.find(a=>pos[0]>=a.x&&pos[0]<=a.x+a.w&&pos[1]>=a.y&&pos[1]<=a.y+a.h);s.panel.tooltip=tooltip(this,r)}}else if(states.has(this))relayout(this)}catch(e){dispose(this);console.error("SpatialDirector Render UI",e)}return result};
    }
    const previousMenu=p.getExtraMenuOptions;p.getExtraMenuOptions=function(canvas,options,...args){const result=previousMenu?.call(this,canvas,options,...args);const s=states.get(this);if(s&&options){const choices=[...managed].filter(id=>!primary.includes(id)&&widget(this,id)&&!linked(this,id)).map(id=>({content:`${s.exposed.has(id)?"Hide":"Show"} ${labels[id] || id} input`,callback:()=>{if(!s.exposed.delete(id))s.exposed.add(id);relayout(this)}}));options.push({content:"SpatialDirector inputs",submenu:{options:choices}})}return result};
    const computeSize=p.computeSize;p.computeSize=function(...args){const size=computeSize.apply(this,args);size[0]=Math.max(320,size[0]);return size};
    const serialize=p.serialize;p.serialize=function(...args){return withSocketMetadata(this,()=>serialize.apply(this,args))};
}
app.registerExtension({name:"SpatialDirector.Render.CompactA",beforeRegisterNodeDef:registerRenderUI});
