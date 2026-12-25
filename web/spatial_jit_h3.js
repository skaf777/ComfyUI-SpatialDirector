import { app } from "../../scripts/app.js";

function monitor(node) {
    const box=document.createElement("div");
    box.style.cssText="display:flex;flex-direction:column;gap:4px;padding:5px;background:#14181e;color:#d2e0eb;font:12px system-ui;box-sizing:border-box;height:100%;border-radius:8px;overflow:hidden";
    const text=document.createElement("div"), canvas=document.createElement("canvas");
    const strip=document.createElement("div"), seek=document.createElement("input");
    const play=document.createElement("button"), labels=document.createElement("button");
    const shot=document.createElement("select"), info=document.createElement("div");
    text.textContent="JiT · PREVIEW";
    canvas.style.cssText="width:100%;flex:1;min-height:0;object-fit:contain;background:black";
    strip.style.cssText="display:flex;gap:5px;align-items:center";
    seek.type="range"; seek.min="0"; seek.max="0"; seek.value="0";
    seek.style.cssText="width:100%;accent-color:#5cd9b4;margin:0";
    play.textContent="▶"; labels.textContent="Имена";
    strip.append(play,labels,shot,info); box.append(text,canvas,seek,strip);
    for(const ev of ["pointerdown","wheel","dblclick"]) box.addEventListener(ev,e=>e.stopPropagation());
    const widget=node.addDOMWidget("jit_monitor","SpatialJiTMonitor",box,{serialize:false,hideOnZoom:true});
    widget.computeSize = w => [w,315];
    node.setSize([Math.max(424,node.size[0]),Math.max(node.size[1],node.computeSize()[1])]);
    let data, timer=null, mode=0, generation=0, start=null, pos=0;
    let loading=null, queued=null;
    const c=canvas.getContext("2d");
    function stop() {
        if(timer!==null) cancelAnimationFrame(timer);
        timer=null; play.textContent="▶";
    }
    function invalidateImages() { generation++; loading=null; queued=null; }
    function paint(index) {
        if(loading) { queued=index; return; }
        const n=data.rows.length, f=data.rows[Math.min(index,n-1)];
        const request={generation, mode};
        loading=request;
        const img=new Image();
        function finish(ok) {
            if(loading!==request) return;
            loading=null;
            if(ok && request.generation===generation) {
                canvas.width=820; canvas.height=Math.round(820*data.height/data.width);
                const w=canvas.width,h=canvas.height;
                c.drawImage(img,0,0,w,h);
                if(request.mode!==1 && request.mode!==3 && request.mode!==4) {
                    c.font="bold 17px sans-serif";
                    for(const [j,l,t,r,b] of f.boxes) {
                        if(request.mode===2) {
                            c.strokeStyle=`rgb(${data.colors[j].join(",")})`; c.lineWidth=3;
                            c.strokeRect(l*w,t*h,(r-l)*w,(b-t)*h);
                        }
                        const label=(data.pics[j]?"P"+data.pics[j]+" · ":"")+data.names[j];
                        const tw=Math.min(265,c.measureText(label).width+10);
                        const x=Math.max(0,Math.min(w-tw,l*w)), y=Math.max(0,Math.min(h-22,t*h-22));
                        c.fillStyle="rgba(5,9,16,.85)"; c.fillRect(x,y,tw,22);
                        c.fillStyle=data.pics[j]?"#84ffdc":"#eee"; c.fillText(label,x+5,y+17,tw-10);
                    }
                }
            }
            if(queued!==null) { const next=queued; queued=null; paint(next); }
        }
        img.onload=()=>finish(true);
        img.onerror=()=>finish(false);
        img.src=request.mode===4?"data:image/jpeg;base64,"+data.first_frames[String(f.shot)]:
            request.mode===3?"data:image/jpeg;base64,"+f.result:
            request.mode===2?"data:image/jpeg;base64,"+f.bg:"data:image/png;base64,"+f.png;
    }
    function draw(index) {
        if(!data?.rows?.length) return;
        const n=data.rows.length, f=data.rows[Math.min(index,n-1)];
        seek.value=String(index); shot.value=String(f.shot);
        info.textContent=(index+1)+" / "+n+(index>=n?" · хвост":"");
        paint(index);
    }
    function tick(now) {
        if(start===null) start=now;
        const next=(pos+Math.floor((now-start)*.024))%data.total;
        if(+seek.value!==next) draw(next);
        timer=requestAnimationFrame(tick);
    }
    play.onclick=()=>{if(timer!==null) stop(); else if(data?.rows?.length) {
        pos=+seek.value; start=null; play.textContent="Ⅱ";timer=requestAnimationFrame(tick);
    }};
    labels.onclick=()=>{const modes=[0,1]; if(data?.rows?.[0]?.bg) modes.push(2); if(data?.rows?.[0]?.result) modes.push(3); if(data?.first_frames) modes.push(4);
        mode=modes[(modes.indexOf(mode)+1)%modes.length];
        invalidateImages();labels.textContent=["Имена","Контуры","На превизе","Результат JiT","Первый кадр"][mode];draw(+seek.value);};
    seek.oninput=()=>{stop();invalidateImages();draw(+seek.value);};
    shot.onchange=()=>{stop();invalidateImages();draw(data.rows.findIndex(f=>f.shot===+shot.value));};
    return {
        load(d) {
            stop(); invalidateImages(); data=d; mode=0; labels.textContent="Имена";
            c.clearRect(0,0,canvas.width,canvas.height); shot.replaceChildren(); info.textContent="";
            text.textContent=(d?.status || "JiT")+(d?.digest ? " · "+d.digest.slice(0,12) : ""); seek.max=String((d?.total||1)-1);
            if(!d?.rows) return;
            for(const s of new Set(d.rows.map(f=>f.shot))) shot.add(new Option("План "+(s+1),String(s)));
            draw(0);
        },
        dispose(){stop();invalidateImages();data=null;box.remove();}
    };
}
app.registerExtension({
    name:"SpatialDirector.JiTH3Monitor",
    beforeRegisterNodeDef(type,def) {
        if(def.name!=="SpatialDirectorJiTH3Adapter") return;
        const proto=type.prototype, created=proto.onNodeCreated, ran=proto.onExecuted, removed=proto.onRemoved;
        proto.onNodeCreated=function(...args){const result=created?.apply(this,args);this._jitMonitor=monitor(this);return result;};
        proto.onExecuted=function(msg,...args){ran?.call(this,msg,...args);this._jitMonitor?.load(msg?.sd_jit?.[0]);};
        proto.onRemoved=function(...args){this._jitMonitor?.dispose();return removed?.apply(this,args);};
    }
});
