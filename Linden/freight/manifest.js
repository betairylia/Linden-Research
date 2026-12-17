"use strict";
const el = id => document.getElementById(id);
const deck = el("deck"), ctx = deck.getContext("2d");
const wood = el("wood"), paint = wood.getContext("2d");
const winds = ["静","→","↗","↑","↖","←","↙","↓","↘"];
const full = ["静风","向右","向右上","向上","向左上","向左","向左下","向下","向右下"];
const anchors = [[42,80,149],[40,153,184],[85,184,143],[216,202,89],[251,156,53],[243,62,49],[178,10,71]];
const logv = [.03,.11,.26,.52,1,2,4].map(Math.log2);
const colors = Array.from({length:256},(_,i) => {
  const v = i/255*7-5;
  const k = Math.max(0, logv.filter(a => a<v).length-1);
  if(k>=6) return anchors[6];
  const w = Math.max(0,(v-logv[k])/(logv[k+1]-logv[k]));
  return anchors[k].map((a,n) => a*(1-w)+anchors[k+1][n]*w);
});
const key = (a,b) => Math.min(a,b)*66+Math.max(a,b);
const xy = p => [p>=33?980:620,800+9*(37-p%33)];
const chartButtons = [], ports = [];
let item, active = 0, packing = [], wind = -1, index = -1;
let loaded, baseLayer, overlay, pixels, mapped, pointer = null, request = 0;

async function getImage(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}

function layers() {
  const tmp = document.createElement("canvas");
  tmp.width = wood.width;
  tmp.height = wood.height;
  const c = tmp.getContext("2d", {willReadFrequently: true});
  c.drawImage(loaded.ids,0,0);
  const mask = c.getImageData(0,0,tmp.width,tmp.height).data;
  c.clearRect(0,0,tmp.width,tmp.height);
  c.drawImage(loaded.wood,0,0);
  baseLayer = c.getImageData(0,0,tmp.width,tmp.height);
  overlay = c.getImageData(0,0,tmp.width,tmp.height);
  const indices = [];
  for(let i=0;i<mask.length;i+=4){
    if(mask[i]>0) indices.push(i);
  }
  pixels = new Uint32Array(indices);
  mapped = Uint8Array.from(indices, i => mask[i]-1);
}

function underTree(k,dir) {
  const at = (k*9+dir)*item.count, src = baseLayer.data, target = overlay.data;
  for(let i=0; i<pixels.length; i++) {
    const ix=pixels[i], tint = colors[loaded.levels[at+mapped[i]]];
    for(let channel=0; channel<3; channel++){
      target[ix+channel] = tint[channel]*(.32+.82*src[ix+channel]/255);
    }
  }
  paint.putImageData(overlay,0,0);
}

function draw() {
  ctx.drawImage(loaded.art,0,0);
  for(const x of [620,980]){
    ctx.beginPath();
    ctx.roundRect(x-93,727,186,520,26);
    ctx.lineWidth=7;
    ctx.fillStyle="rgba(12,49,45,.22)";
    ctx.fill();
    ctx.strokeStyle="rgba(49,32,20,.40)";
    ctx.stroke();
    ctx.setLineDash([17,14]);
    ctx.strokeStyle="rgba(255,242,187,.86)";
    ctx.lineWidth=4;
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const order = [0,1].sort((a,b) => xy(packing[a])[1]-xy(packing[b])[1]);
  for(const j of order){
    const p = packing[j], [x,y] = xy(p);
    ctx.save();
    ctx.shadowColor="rgba(21,10,13,.80)";
    ctx.shadowBlur=20;
    ctx.shadowOffsetX=11;
    ctx.shadowOffsetY=12;
    ctx.drawImage(loaded.sheet,168*(p%11),268*Math.floor(p/11),168,268,x-84,y-164,168,268);
    ctx.restore();
    if(j===active){
      ctx.beginPath();
      ctx.roundRect(x-77,y-143,154,229,11);
      ctx.strokeStyle="#462716ac";
      ctx.lineWidth=10;
      ctx.stroke();
      ctx.strokeStyle="#ffdf93";
      ctx.lineWidth=5;
      ctx.stroke();
    }
  }
  for(const j of [1-active,active]){
    const [x,y] = xy(packing[j]), on = active===j;
    const bx = x+(x>800?101:-101), by=y-28;
    ctx.beginPath();
    ctx.moveTo(x,by);
    ctx.lineTo(bx,by);
    ctx.strokeStyle="#fff3ce";
    ctx.lineWidth=3;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(bx,by,36,0,2*Math.PI);
    ctx.fillStyle=on?"#ffdf93":"#113a39";
    ctx.strokeStyle=on?"#17433c":"#fff2d3";
    ctx.fill();
    ctx.lineWidth=4;
    ctx.stroke();
    ctx.textAlign="center";
    ctx.font="bold 48px Georgia";
    ctx.fillStyle=on?"#143c3a":"#fff5da";
    ctx.fillText(j?"B":"A",bx,by+17);
    el("pick"+j).setAttribute("aria-pressed",String(on));
  }
}

function refresh(message="") {
  if(!loaded) return;
  const f = item.keys[key(...packing)], values = item.peak[f];
  const init = item.peak[item.keys[key(...item.presets.side)]];
  const max = Math.max(...values), dir = wind<0?values.indexOf(max):wind;
  const start = wind<0?Math.max(...init):init[dir], value=values[dir];
  const diff = (value/start-1)*100;
  const best = item.peak[item.keys[key(...item.presets.best)]];
  el("code").textContent = item.seed+" 号";
  el("value").textContent = value.toFixed(3);
  el("modeTitle").textContent = wind<0?"九种情况下的最高应力":"当前方向的最高应力";
  el("detail").textContent = dir ? full[dir]+"  "+winds[dir] : "静风";
  el("since").textContent = "起始值 "+start.toFixed(3);
  el("diff").textContent = Math.abs(diff)<.005?"与起始相同":(diff>0?"↑ ":"↓ ")+Math.abs(diff).toFixed(1)+"%";
  el("diff").dataset.higher = String(diff>0);
  el("worst").setAttribute("aria-pressed",String(wind<0));
  const limit = 1.03*Math.max(...init,...values);
  chartButtons.forEach((b,i) => {
    b.querySelector("span").style.cssText="--q:"+(100*values[i]/limit)+"%;--p:"+(100*init[i]/limit)+"%";
    const what=full[i]+"   "+values[i].toFixed(3);
    b.title=what;
    b.setAttribute("aria-label",what);
    b.setAttribute("aria-pressed",String(dir===i));
  });
  el("status").textContent=message||(max<=Math.max(...best)+1e-6
    ?"已经找到九种情况下峰值最低的摆法。"
    :"共 1,221 种摆法，数字越小越好。");
  draw();
  underTree(f,dir);
}

async function begin(j) {
  const ticket=++request, next=DATA[j];
  const [art, sheet, woodPic, ids] = await Promise.all(
    [next.art,next.sprites,next.wood,next.ids].map(getImage)
  );
  if(ticket!==request) return;
  item=next;
  index=j;
  active=0;
  pointer=null;
  deck.dataset.drag="false";
  packing=item.presets.side.slice();
  wind=-1;
  loaded={art,sheet,wood:woodPic,ids,levels:Uint8Array.from(atob(next.response),v=>v.charCodeAt(0))};
  ports.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===j)));
  layers();
  refresh();
}

function place(x,y){
  const side=x>=800?1:0;
  const wanted=37-(y-800)/9;
  let got=-1, dist=Infinity;
  for(let i=0; i<33; i++){
    const p=side*33+i;
    if(item.keys[key(p,packing[1-active])]===undefined) continue;
    if(Math.abs(i-wanted)<dist){got=p;dist=Math.abs(i-wanted)}
  }
  if(got<0){
    el("status").textContent="这边的空隙不够。先把另一批移到边上。";
    return;
  }
  if(packing[active]!==got) {
    packing[active]=got;
    refresh();
  }
}

function coords(e){
  const r=deck.getBoundingClientRect();
  return [(e.clientX-r.left)*1600/r.width,(e.clientY-r.top)*1600/r.height];
}

function pick(x,y) {
  // When the tops overlap, the front crate occludes the one farther away.
  const close = [0,1].sort((a,b) => xy(packing[b])[1]-xy(packing[a])[1]);
  return close.find(j=>{
    const [a,b]=xy(packing[j]);
    return Math.abs(x-a)<=95 && y>=b-144 && y<b+97 ||
      Math.hypot(x-a-(a>800?101:-101),y-b+28)<54;
  });
}

deck.addEventListener("pointerdown", e => {
  if(!loaded||pointer||e.button!==0) return;
  const [x,y]=coords(e), hit=pick(x,y);
  if(hit===undefined && (y<677||y>1318||x<351||x>1249)) return;
  e.preventDefault();
  deck.focus({preventScroll:true});
  if(hit!==undefined) active=hit;
  const [u,v]=xy(packing[active]);
  pointer={id:e.pointerId,dx:hit===undefined?0:x-u,dy:hit===undefined?-30:y-v};
  deck.setPointerCapture(e.pointerId);
  deck.dataset.drag="true";
  refresh();
  if(hit===undefined) place(x,y+30);
});
deck.addEventListener("pointermove",e=>{
  if(!loaded)return;
  const [x,y]=coords(e);
  if(pointer && pointer.id===e.pointerId){
    place(x-pointer.dx,y-pointer.dy);
    return;
  }
  deck.style.cursor=pick(x,y)===undefined?"crosshair":"grab";
});
function endDrag(e){
  if(!pointer||pointer.id!==e.pointerId) return;
  pointer=null;
  deck.dataset.drag="false";
}
for(const type of ["pointerup","pointercancel","lostpointercapture"]) deck.addEventListener(type,endDrag);

function select(which) {
  active=which;
  deck.focus({preventScroll:true});
  refresh();
}
deck.addEventListener("keydown",e=>{
  if(!loaded)return;
  const [x,y]=xy(packing[active]);
  const step=e.shiftKey?45:9;
  const move={ArrowRight:[980,y],ArrowLeft:[620,y],ArrowUp:[x,y-step],ArrowDown:[x,y+step]};
  if(e.key in move) {
    e.preventDefault();
    place(...move[e.key]);
  }
  if(e.key.toLowerCase()==="a") select(0);
  if(e.key.toLowerCase()==="b") select(1);
});

function showLarge(body,caption){
  el("content").replaceChildren(body);
  el("caption").textContent=caption;
  el("detailView").showModal();
}
el("overview").onclick=()=>{
  if(!loaded)return;
  const img=new Image();
  img.src=item.thumbnail;
  img.alt="完整树冠港";
  showLarge(img, item.seed+" 号港。装货平台在月牙塔和飞艇之间的钟楼下方。");
};
el("structure").onclick=()=>{
  if(!loaded)return;
  const copy=wood.cloneNode();
  copy.removeAttribute("id");
  copy.getContext("2d").drawImage(wood,0,0);
  showLarge(copy,item.seed+" 号港 · "+el("detail").textContent+"，峰值 "+el("value").textContent+"。蓝绿色较低，橙红色较高。");
};
el("info").onclick=()=>el("about").showModal();
document.querySelectorAll("dialog").forEach(d=>{
  d.querySelector(".close").onclick=()=>d.close();
  d.addEventListener("click",e=>{
    const r=d.getBoundingClientRect();
    if(e.target===d&&(e.clientX<r.x||e.clientX>r.right||e.clientY<r.y||e.clientY>r.bottom)) d.close();
  });
});

for(const j of [0,1])el("pick"+j).onclick=()=>select(j);
el("reset").onclick=()=>{
  if(!loaded)return;
  packing=item.presets.side.slice();
  active=0;
  wind=-1;
  refresh();
};
el("solve").onclick=()=>{
  if(!loaded)return;
  wind=-1;
  packing=item.presets.best.slice();
  refresh();
};
el("worst").onclick=()=>{wind=-1;refresh()};
winds.forEach((s,i)=>{
  const b=document.createElement("button");
  b.innerHTML="<span></span>"+s;
  b.onclick=()=>{wind=i;refresh()};
  chartButtons.push(b);
  el("winds").append(b);
});
DATA.forEach((q,j)=>{
  const b=document.createElement("button");
  const img=new Image();
  img.src=q.thumbnail;
  img.alt="";
  b.append(img,String(q.seed));
  b.title=q.seed+" 号树冠港";
  b.onclick=()=>{if(index!==j)begin(j)};
  ports.push(b);
  el("ports").append(b);
});
begin(0);
