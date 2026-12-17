/* Night-bell festival · chart and compass. No images or network access needed. */
window.NightChart = (() => {
  'use strict';
  const TAU = 2 * Math.PI;
  const ink = '#163f39', copper = '#996338', gold = '#e9bc6c', paper = '#fff5da', red = '#b64028';
  const serif = '"Songti SC",SimSun,"Noto Serif CJK SC",serif';
  const names = {
    Landing:'船埠', Mint:'铸坊', Hothouse:'温室', Scriptorium:'书楼', Belfry:'钟塔', Heart:'市心',
    Inn:'客栈', Stage:'戏台', Observatory:'星台', Quay:'码头', Tailor:'裁缝铺', Post:'邮局',
    House:'民居', Chapel:'礼堂', Orchard:'果园', Bakery:'面包房', Exchange:'商会', Apiary:'蜂场'
  };
  // Each seal is cut into a twenty unit square.
  const seals = {
    Landing:'M0 -9V3H-8L-2 -6M3 -5L8 3H3ZM-9 5Q0 11 9 5Z',
    Mint:'M-9 -2H9Q8 2 3 2L2 5L6 7H-5L-2 5L-3 2Q-8 2 -9 -2ZM-6 -5L1 -9L3 -6L-4 -3ZM-1 -5L1 -2',
    Hothouse:'M0 8V0M0 0C-5 0 -7 -4 -5 -8L-2 -6L0 -9L2 -6L5 -8C7 -4 5 0 0 0ZM0 6Q-6 6 -8 1Q-3 1 0 6Q3 1 8 1Q6 6 0 6',
    Scriptorium:'M-8 -6Q-4 -7 0 -4Q4 -7 8 -6V5Q4 4 0 7Q-4 4 -8 5ZM0 -4V7M-5 -2L-3 -1M3 -1L5 -2M-5 1L-3 2M3 2L5 1',
    Belfry:'M-8 4Q-5 1 -5 -3Q-5 -7 0 -7Q5 -7 5 -3Q5 1 8 4ZM0 -9V-7M-2 6Q0 10 2 6M-4 1H4'
  };
  const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
  const distance = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
  function random(seed) {
    let s = seed | 0;
    return () => ((s = Math.imul(s,1664525)+1013904223|0)>>>0) / 4294967296;
  }
  function surface(w,h) {
    const el = document.createElement('canvas');
    el.width=w; el.height=h;
    const c=el.getContext('2d');
    c.lineJoin=c.lineCap='round';
    return c;
  }
  function paint(c,fill,stroke,width=1) {
    if(fill){c.fillStyle=fill;c.fill()}
    if(stroke){c.strokeStyle=stroke;c.lineWidth=width;c.stroke()}
  }
  function dot(c,x,y,r,fill,stroke,width) {
    c.beginPath();c.arc(x,y,r,0,TAU);paint(c,fill,stroke,width);
  }
  function line(c,points,stroke,width,fill) {
    c.beginPath();
    for(const p of points)c.lineTo(p[0],p[1]);
    if(fill)c.closePath();
    paint(c,fill,stroke,width);
  }
  function leaf(c,x,y,a,n,color,vein) {
    c.save();c.translate(x,y);c.rotate(a);
    c.beginPath();c.moveTo(0,0);
    c.bezierCurveTo(.28*n,-.39*n,.65*n,-.19*n,n,0);
    c.bezierCurveTo(.55*n,.1*n,.31*n,.41*n,0,0);
    paint(c,color);
    if(vein)line(c,[[0,0],[.57*n,0]],vein,n*.037);
    c.restore();
  }
  function text(c,str,x,y,px,color,halo=0) {
    c.font='bold '+px+'px '+serif;
    c.textAlign='center'; c.textBaseline='middle';
    if(halo){c.lineWidth=halo;c.strokeStyle=paper;c.strokeText(str,x,y)}
    c.fillStyle=color;c.fillText(str,x,y);
  }

  // One north-up illustration shared by both views, at two world units per pixel.
  // Ground projections merge stacked storeys. Only the guide uses the full 3D walk.
  const cache = new WeakMap();
  function city(m,feet) {
    if(cache.has(m))return cache.get(m);
    const c=surface(2048,2048), rng=random(m.graph.seed+89);
    c.setTransform(.5,0,0,-.5,0,2048);
    const districts=m.sites.map((site,i)=>{
      const shops=m.places.filter(p=>p.district===i&&!p.level);
      const radius=shops.reduce((s,p)=>s+distance(site,p.stand),0)/shops.length;
      return {site,shops,radius};
    });
    for(const {site:[x,y],radius:r} of districts){
      c.save(); c.translate(x,y);
      const phase=rng()*TAU;
      // Several irregular layers of undergrowth and a darker, bark-coloured core.
      for(const [size,dy,fill,edge] of [
        [1.63,-15,'#acb89544',null], [1.44,-10,'#497362','#315d52'],
        [1.39,0,'#91ad7a','#577960'],[1.16,0,'#d0c388','#83674b'],
        [.9,0,'#698966','#43634c'], [.59,0,'#315e51','#296051']
      ]){
        const points=[];
        for(let i=0;i<84;i++){
          const a=i*TAU/84;
          const q=r*size*(1+.086*Math.cos(3*a+phase)+.06*Math.sin(7*a)+.054*rng());
          points.push([q*Math.cos(a),q*Math.sin(a)+dy]);
        }
        line(c,points,edge,4,fill);
      }
      for(let k=0;k<23;k++){
        const a=k*TAU/23, u=Math.cos(a)*r, v=Math.sin(a)*r;
        const tone=['#446e56','#63895e','#8dad6e','#315c4e'][k%4];
        leaf(c,1.19*u,1.19*v,a+.7, r*(.26+.32*rng()),tone,'#d7d998');
        if(rng()>.45)dot(c,u*1.42,v*1.42,5,'#fae3a7');
      }
      for(let k=0;k<11;k++)leaf(c,0,0,k*2.4,r*(.32+.38*rng()),k%2?'#538360':'#7ca072','#b5cb87');
      c.restore();
    }
    // Separate parapet strokes leave a visible break at flyovers.
    const roads=m.streets.slice().sort((a,b)=>a[a.length>>1][2]-b[b.length>>1][2]);
    for(const road of roads){
      line(c,road,'#825d42',36);
      line(c,road,'#ebbd76',29);
      line(c,road,'#b88b54',21);
      line(c,road,'#fae3ad',16);
    }
    for(const {site:[x,y],shops} of districts){
      for(const p of shops){
        const [a,b]=p.socket;
        c.save(); c.translate(a,b); c.rotate(Math.atan2(b-y,a-x)-Math.PI/2);
        const w=16+11*rng(), h=17+9*rng();
        line(c,[[-w,0],[w,0],[w,h],[-w,h]],'#704734',5,'#dea667');
        line(c,[[-w-3,h],[0,h+15],[w+3,h]],'#734332',4,rng()>.35?'#ad5741':'#397263');
        line(c,[[-w,3],[w,3]],'#fff1be',3);
        c.restore();
      }
    }
    if(feet){
      // Union of measured foot positions, including stairs and passages.
      const mask=surface(2048,2048);
      const raster=mask.createImageData(2048,2048);
      const pixels=new Uint32Array(raster.data.buffer);
      for(let i=0;i<feet.length;i+=3){
        pixels[(2047-(feet[i+1]>>1))*2048+(feet[i]>>1)]=0xffffffff;
      }
      mask.putImageData(raster,0,0);
      mask.globalCompositeOperation='source-in';
      mask.fillStyle='#4d4537';mask.fillRect(0,0,2048,2048);
      c.resetTransform();
      for(const [x,y] of [[-1,0],[0,-1],[1,0],[0,1]])c.drawImage(mask.canvas,x,y);
      mask.fillStyle='#f6d79d';mask.fillRect(0,0,2048,2048);
      c.drawImage(mask.canvas,0,0);
      mask.canvas.width=0;
      // Restore the overpass railing where two projected decks meet.
      c.setTransform(.5,0,0,-.5,0,2048);
      for(let i=1;i<roads.length;i++){
        const road=roads[i];
        for(let j=0;j<i;j++){
          const k=road.findIndex(p=>roads[j].some(q=>distance(p,q)<6));
          if(k<0)continue;
          const over=road.slice(Math.max(0,k-10),k+12);
          line(c,over,'#563e2d',34);
          line(c,over,'#f6d79d',24);
        }
      }
    }
    const result={atlas:c.canvas,districts};
    cache.set(m,result);
    return result;
  }

  function compass(c,x,y,r) {
    c.save();c.translate(x,y);
    dot(c,0,0,r*.83,null,'#b68950',1);
    for(let i=0;i<8;i++){
      c.rotate(TAU/8);
      const length=r*(i%2?1.14:.61);
      line(c,[[0,0],[0,length],[-r*.14,r*.18]],null,0,ink);
      line(c,[[0,0],[0,length],[r*.14,r*.18]],null,0,'#cf9551');
    }
    dot(c,0,0,r*.14,red,paper,1.3);
    text(c,'北',0,-r*1.52,Math.max(11,r*.49),ink);
    c.restore();
  }
  function parchment(c,w,h,m,big) {
    const rng=random(m.graph.seed);
    const gradient=c.createRadialGradient(w*.5,h*.46,0,w*.5,h*.46,Math.hypot(w,h)*.53);
    gradient.addColorStop(0,'#fff9e7');gradient.addColorStop(.72,'#f7ebce');gradient.addColorStop(1,'#e3c694');
    c.fillStyle=gradient;c.fillRect(0,0,w,h);
    c.fillStyle='#8b663034';
    for(let i=0;i<w*h/85;i++)c.fillRect(rng()*w,rng()*h,rng()*1.45,.9);
    // Drifting bands of fine engraved cloud.
    for(let i=0;i<17;i++){
      const x=rng()*w,y=rng()*h,n=24+rng()*76;
      for(let j=0;j<4;j++){
        c.beginPath();c.moveTo(x-n+j*7,y+j*5);
        c.bezierCurveTo(x,y+j*7+5,x-n*.2,y-n*.28+j*4,x+n-j*7,y-n*.23+j*5);
        paint(c,null,'#93713b26',.85);
      }
    }
    const inset=big?12:5;
    c.strokeStyle='#a4753599';
    c.strokeRect(inset,inset,w-2*inset,h-2*inset);
    for(const right of [false,true])for(const lower of [false,true]){
      c.save(); c.translate(right?w-inset:inset,lower?h-inset:inset);
      c.scale((right?-1:1)*(big?1:.55),(lower?-1:1)*(big?1:.55));
      line(c,[[0,48],[5,34],[5,5],[34,5],[48,0]],'#9b723b',1);
      leaf(c,3,3,.785,22,copper,paper);
      dot(c,21,21,2.2,copper);c.restore();
    }
    if(big){
      c.save(); c.translate(46,54); c.rotate(-.09);
      dot(c,0,0,22,null,red,1.5);dot(c,0,0,19,null,red,.75);
      text(c,'夜钟',0,-6,13,red);text(c,String(m.graph.seed).padStart(3,'0'),0,7,13,red);
      c.restore();
      text(c,'树 冠 城',126,50,22,ink);
      line(c,[[86,66],[167,66]],copper,.9);
      dot(c,126,66,2,copper);
      compass(c,w-54,66,23);
    }else compass(c,28,37,13);
  }

  // A little elevation sits in the centre of each wreath. It is omitted on
  // the moving compass, where the exact edges of the walkway matter more.
  function miniature(c,x,y,size,kind,index) {
    c.save();c.translate(x,y);c.scale(size/30,size/30);
    const tile=['#843d30','#27615d','#4f584d'][index%3];
    function cottage(x,y,w,h,peak,color){
      c.save();c.translate(x,y);
      line(c,[[-w,0],[w,0],[w,-h],[-w,-h]],ink,1.3,'#f4c278');
      line(c,[[0,0],[w,0],[w,-h],[0,-h]],null,0,'#bc7547');
      for(const u of [-w*.61,0,w*.61]){
        line(c,[[u,-2],[u,-h*.66]],ink,2.6);
        line(c,[[u,-3],[u,-h*.55]],'#ffdf85',1.25);
      }
      line(c,[[-w-2,-h],[0,-h-peak],[w+2,-h],[0,-h+1]],ink,1.2,color);
      line(c,[[-w-2,-h],[0,-h+1],[w+2,-h]],gold,.8);
      c.restore();
    }
    if(kind==='Landing'){
      line(c,[[-14,2],[14,2],[8,10],[-6,10]],ink,1.6,'#b65d37');
      line(c,[[-1,2],[-1,-17]],ink,1.7);
      line(c,[[-2,-16],[-12,0],[-2,0]],ink,1.2,paper);
      line(c,[[1,-11],[10,-1],[1,0]],ink,1.2,'#e9a44f');
    }else if(kind==='Hothouse'||kind==='Observatory'){
      dot(c,0,0,11,'#9fd2bd',ink,1.8);
      for(const w of [3,7]){
        c.beginPath();c.ellipse(0,0,w,11,0,0,TAU);paint(c,null,'#356f64',1.1);
      }
      dot(c,0,-12,2,gold,ink,1);
      cottage(0,9,12,7,2,'#437668');
    }else if(kind==='Belfry'||kind==='Chapel'){
      cottage(0,10,10,9,6,'#c45736');
      cottage(0,0,6,11,12,'#943524');
      dot(c,0,-23,1.9,gold,ink,.95);
      dot(c,0,-5,3,gold,ink,1);
    }else{
      if(kind==='Mint'){
        line(c,[[5,-3],[5,-19]],ink,5);
        line(c,[[5,-3],[5,-19]],'#be6544',2.5);
      }
      if(kind==='Scriptorium'||kind==='Stage')cottage(1,0,8,9,8,'#326766');
      cottage(1,8,11,10,8,tile);
      if(index%2)cottage(-8,10,6,7,6,'#ad5238');
    }
    c.restore();
  }

  function legend(c,w,h,proj,m) {
    const points=[...m.sites,...m.streets.flatMap(row=>row.filter((_,i)=>i%8===0))].map(proj);
    for(const [x,y] of [[w-202,h-109],[34,h-109],[w-202,h-217],[34,110],[w-202,117]]){
      if(points.some(([u,v])=>u>x-63&&u<x+230&&v>y-53&&v<y+129))continue;
      c.save();c.translate(x,y);
      line(c,[[0,0],[164,0]],'#ab793f',1);
      line(c,[[0,72],[164,72]],'#ab793f',1);
      for(const side of [-1,1]){
        leaf(c,82,0,side<0?Math.PI+.19:-.19,16,copper,paper);
        leaf(c,82,0,side<0?Math.PI+.75:-.75,13,'#3f7060',paper);
      }
      dot(c,82,-1,2.7,red);
      player(c,13,23,.42,6.7);station(c,99,23,true,false,5.4);
      text(c,'所在',49,24,15,ink);text(c,'目的地',137,24,15,ink);
      line(c,[[3,50],[24,50]],'#d74d29',3.4);station(c,99,50,false,true,6);
      text(c,'路线',49,51,15,ink);text(c,'已完成',137,51,15,ink);
      c.restore();
      return [x-5,y-14,x+170,y+78];
    }
  }

  // Evaluate callout positions near each actual stall. The cost of covering a
  // bridge, a station or another label outweighs the cost of longer leader lines.
  function arrange(c,items,m,proj,w,h,big,keyBox,way) {
    const anchors=items.map(t=>proj(t.stand));
    const roads=m.streets.flatMap(s=>s.filter((_,i)=>i%9===0).map(proj));
    const guide=[];
    for(let i=0;i<(way?.length||0);i+=30)guide.push(proj(way[i]));
    const centers=m.sites.map(proj);
    const pinned=big?[[12,12,175,83],[w-88,12,w-12,100]]:[[4,4,49,60]];
    if(keyBox)pinned.push(keyBox);
    const overlap=(a,b)=>Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*
                          Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
    const margin=big?22:9;
    const size=clamp(Math.min(w/44,h/34),11,17);
    const labels=items.map((t,i)=>{
      const main=!!seals[t.kind];
      const [x,y]=anchors[i];
      const px=main?size+1:size;
      const name=t.name;
      c.font='bold '+px+'px '+serif;
      const width=Math.ceil(c.measureText(name).width)+(main?px*2.25:7);
      const height=px*(main?1.82:1.35);
      const choices=[];
      for(const gap of [size*.9,size*1.65,size*2.45])for(let k=0;k<16;k++){
        const a=k*TAU/16,dx=Math.cos(a),dy=Math.sin(a);
        const u=clamp(x+dx*(width/2+gap),margin+width/2,w-margin-width/2);
        const v=clamp(y+dy*(height/2+gap),margin+height/2,h-margin-height/2);
        const rect=[u-width/2-2,v-height/2-2,u+width/2+2,v+height/2+2];
        const outside=([x,y])=>Math.hypot(x-clamp(x,rect[0],rect[2]),y-clamp(y,rect[1],rect[3]));
        const d=outside([x,y]);
        let score=d+gap*.4+Math.abs(dx)*3+Math.max(0,8-d)**2*16;
        for(const q of anchors)score+=Math.max(0,size*.7-outside(q))**2*5;
        for(const q of centers)score+=Math.max(0,size*1.5-outside(q))*1.7;
        for(const q of roads)score+=Math.max(0,6-outside(q))*1.4;
        for(const q of guide)score+=Math.max(0,6-outside(q))*5;
        for(const r of pinned)score+=overlap(rect,r)*2;
        choices.push({rect,score,u,v});
      }
      return {t,main,x,y,width,height,name,px,choices};
    });
    labels.sort((a,b)=>Number(b.main)-Number(a.main));
    for(let pass=0;pass<4;pass++)for(const label of labels){
      let min=Infinity;
      for(const option of label.choices){
        let cost=option.score;
        for(const other of labels)if(other!==label&&other.chosen)cost+=overlap(option.rect,other.chosen.rect)*25;
        if(cost<min){min=cost;label.chosen=option}
      }
    }
    return labels;
  }
  function callout(c,l,selected) {
    const {main,t,name,width,height,px,chosen:{u,v}}=l;
    if(!main){text(c,name,u,v+1,px,selected?red:ink,4);return}
    c.save(); c.translate(u,v);
    const w=width/2,h=height/2;
    const shape=[[-w+4,-h],[w-4,-h],[w,-h+4],[w,h-4],[w-4,h],[-w+4,h],[-w,h-4],[-w,-h+4]];
    line(c,shape,paper,3,selected?red:ink);
    line(c,shape,gold,.95);
    c.save();c.translate(-w+px,0);c.scale(px/16,px/16);
    c.strokeStyle=selected?paper:gold;c.lineWidth=1.7;c.stroke(new Path2D(seals[t.kind]));
    c.restore();
    text(c,name,px*.64,1,px,paper);
    c.restore();
  }
  function station(c,x,y,selected,done,r) {
    const color=selected?red:done?ink:copper;
    if(selected)dot(c,x,y,r+3,null,red,1.6);
    dot(c,x,y,r,color,paper,1.5);
    if(done)line(c,[[x-r*.53,y],[x-r*.13,y+r*.4],[x+r*.5,y-r*.45]],paper,1.5);
    else dot(c,x,y,r*.34,paper);
  }
  function player(c,x,y,angle,r) {
    c.save(); c.translate(x,y); c.rotate(angle);
    c.beginPath();c.moveTo(0,0);
    c.arc(0,0,r*3.4,-2.13,-1.01);c.closePath();paint(c,'#0c90a13b');
    c.scale(r/10,r/10);
    const arrow=[[0,-13],[8,9],[0,5],[-8,9]];
    line(c,arrow,ink,5,ink);
    line(c,arrow,'#fffceb',3,'#007e90');
    c.restore();
  }

  function create(canvas,m,mini=false,positions=null) {
    const context=canvas.getContext('2d');
    const {atlas,districts}=city(m,positions);
    const stands=new Map(m.places.map(p=>[p.idx,p.stand]));
    const districtOf=new Map(m.places.map(p=>[p.idx,p.district]));
    const fallback=m.places.filter(p=>p.main).map(p=>{
      const kind=m.buildings[p.district];
      return {...p,kind,name:names[kind]||kind};
    });
    const X=m.sites.map(p=>p[0]),Y=m.sites.map(p=>p[1]);
    const left=Math.min(...X)-220,right=Math.max(...X)+220;
    const bottom=Math.min(...Y)-220,top=Math.max(...Y)+220;
    let w,h,ratio,background,labels,revision,keyBox,hit=[];
    function draw({position,forward=[0,1],way=[],goal,targets=fallback}) {
      const c=context;
      const width=canvas.clientWidth,height=canvas.clientHeight;
      if(!width||!height)return;
      const density=clamp(window.devicePixelRatio||1,1.5,mini?2:2.5);
      if(width!==w||height!==h||ratio!==density){
        w=width;h=height;ratio=density;
        canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
        c.lineCap=c.lineJoin='round';
        background=null;
      }
      const big=w>=650&&h>=480;
      const cx=w/2,cy=h/2,R=Math.min(cx,cy)-1;
      const scale=mini?R/224:Math.min((w-(big?86:26))/(right-left),(h-(big?86:26))/(top-bottom));
      const focus=mini?position:[(left+right)/2,(top+bottom)/2];
      const facing=Math.atan2(forward[0],forward[1]);
      const co=mini?Math.cos(facing):1,si=mini?Math.sin(facing):0;
      const project=p=>{
        const dx=p[0]-focus[0],dy=p[1]-focus[1];
        return [cx+scale*(dx*co-dy*si),cy-scale*(dy*co+dx*si)];
      };
      function terrain(ctx){
        ctx.save();ctx.translate(cx,cy);
        if(mini)ctx.rotate(-facing);
        ctx.scale(scale,scale);
        ctx.drawImage(atlas,-focus[0],focus[1]-4096,4096,4096);
        ctx.restore();
      }
      const active=typeof goal==='number'?goal:goal?.idx;
      const items=targets.filter(t=>t.kind!=='Water'&&stands.has(t.idx))
        .map(t=>({...t,stand:stands.get(t.idx)}));
      const water=targets.find(t=>t.idx===active&&t.kind==='Water');
      if(water){
        const flower=items.find(t=>t.kind==='Hothouse');
        if(flower){flower.stand=stands.get(active);flower.name=water.name;flower.done=water.done}
      }
      const chosen=t=>t.idx===active||!!water&&t.kind==='Hothouse';
      c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,canvas.width,canvas.height);
      c.setTransform(ratio,0,0,ratio,0,0);
      c.save();
      if(mini){
        dot(c,cx,cy,R,'#efdfb9');c.clip();
        terrain(c);
      }else{
        if(!background){
          const base=surface(canvas.width,canvas.height);
          base.scale(ratio,ratio);parchment(base,w,h,m,big);terrain(base);
          if(big){
            keyBox=legend(base,w,h,project,m);
            m.sites.forEach((p,i)=>miniature(base,...project(p),Math.min(36,scale*137),m.buildings[i],i));
          }
          background=base.canvas;
        }
        c.drawImage(background,0,0,w,h);
        // Keep the lettering steady as the player advances along this route.
        const key=items.map(t=>t.name+String(t.idx)+t.done).join('|')+'@'+w+'x'+h+':'+active;
        if(key!==revision){
          labels=arrange(c,items,m,project,w,h,big,big?keyBox:null,way);
          revision=key;
        }
      }
      hit=[];
      if(way&&way.length){
        c.beginPath();
        c.moveTo(...project(position));
        const step=Math.max(1,Math.floor(1.4/scale));
        for(let i=0;i<way.length;i+=step)c.lineTo(...project(way[i]));
        c.lineTo(...project(way[way.length-1]));
        paint(c,null,paper,mini?5.6:big?6:4);
        paint(c,null,'#d74d29',mini?3.2:big?3.5:2.5);
      }
      if(mini){
        for(const t of items){
          const [x,y]=project(t.stand);
          if(Math.hypot(x-cx,y-cy)>R-6)continue;
          station(c,x,y,chosen(t),t.done,5.5);hit.push({x,y,idx:t.idx});
        }
        const p=stands.get(active);
        if(p){
          const [x,y]=project(p);
          if(Math.hypot(x-cx,y-cy)>R-6){
            c.save();c.translate(cx,cy);c.rotate(Math.atan2(y-cy,x-cx));
            line(c,[[R-5,0],[R-16,-6],[R-16,6]],paper,1.5,red);c.restore();
          }
        }
        dot(c,cx,cy,R-2,null,ink,4);
        dot(c,cx,cy,R-2,null,gold,1);
        c.save();c.translate(cx,cy);c.rotate(-facing);
        for(let i=0;i<24;i++){
          if(i)line(c,[[0,-R+4],[0,-R+(i%6?6:9)]],ink,1);
          c.rotate(TAU/24);
        }
        line(c,[[0,-R+2],[-3,-R+10],[3,-R+10]],paper,1,red);
        c.restore();
      }else{
        for(const l of labels){
          const {x,y,t,chosen:{rect}}=l;
          const edge=[clamp(x,rect[0]+2,rect[2]-2),clamp(y,rect[1]+2,rect[3]-2)];
          const link=[[x,y],edge];
          line(c,link,paper,3.3);
          line(c,link,chosen(t)?red:copper,1.4);
          station(c,x,y,chosen(t),t.done,big?5.9:4.4);
          const district=districts[districtOf.get(t.idx)];
          hit.push({idx:t.idx,x,y,rect,center:project(district.site),radius:district.radius*scale*1.27});
        }
        for(const l of labels)callout(c,l,chosen(l.t));
      }
      player(c,...project(position),mini?0:facing,mini?8:big?10:7);
      c.restore();
    }
    function pick(x,y){
      const pin=hit.find(t=>Math.hypot(t.x-x,t.y-y)<=7);
      if(pin)return pin.idx;
      const box=hit.find(t=>t.rect&&x>=t.rect[0]&&y>=t.rect[1]&&x<=t.rect[2]&&y<=t.rect[3]);
      if(box)return box.idx;
      const island=hit.find(t=>t.center&&distance([x,y],t.center)<=t.radius);
      if(island)return island.idx;
      let best=mini?12:19,idx=null;
      for(const t of hit){
        const d=Math.hypot(t.x-x,t.y-y);
        if(d<best){best=d;idx=t.idx}
      }
      return idx;
    }
    return {draw,pick};
  }
  return {create};
})();
