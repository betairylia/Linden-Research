// Night of Chimes. One town, one saved ticket and one continuous first-person view.
(() => {
  "use strict";
  const $=id=>document.getElementById(id), clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
  const world=$("scene");
  const maps=[
    [2,"桐花港",6,14,17],[6,"千灯岭",7,17,19],[8,"长桥浦",6,15,20],
    [12,"云中庭",7,14,16],[42,"星见湾",6,14,16],[211,"双栈岛",5,13,14]
  ];
  const id3=v=>String(v).padStart(3,"0");
  const slot=id=>"Linden.Chimes."+id;
  let canSave=true;
  function read(id){
    try {return JSON.parse(localStorage.getItem(slot(id))||"null")}
    catch {canSave=false;return null}
  }
  function put(id,v){
    try{localStorage.setItem(slot(id),JSON.stringify(v))}catch{canSave=false}
  }
  const selected=()=>maps.find(m=>m[0]===seed);
  const preferences=read("preferences")||{};
  const req=Number(new URLSearchParams(location.search).get("seed"));
  let seed=maps.find(m=>m[0]===req)?.[0]||maps.find(m=>m[0]===preferences.seed)?.[0]||2;
  let music=preferences.music??true,lights=preferences.lights??true;
  let quality=preferences.quality??(matchMedia("(pointer:coarse)").matches?0:1);
  let clock=preferences.clock??0;
  const clocks=["随委托入夜","晴空","晚霞","星夜"], presets=["轻快","标准","精细"];
  function prefs(){put("preferences",{seed,music,lights,clock,quality})}
  let phase="cover", pointer=null, flight=false, noHud=false, zoom=1;
  let game,feet,guide,atlas,radar,city;
  let yaw=0,pitch=0,spin=0,night=0,bob=0,walkTime=0,time=0,flightYaw=0,flightPitch=.37;
  let noticeUntil=0,fireUntil=-10,currentPin=null,lastStep=-1,path=[],way=[],near=null;
  let lastGoal=null,seq=0,mapDirty=true,saved=0,lastStamp=0,fx=null;
  let approach;
  let mobile=matchMedia("(pointer:coarse)").matches,stickX=0,stickY=0,touchRun=false;
  const keys=new Set(),down=k=>keys.has(k);
  const active=()=>phase==="play";
  const vector=()=>[Math.sin(yaw),Math.cos(yaw)];
  const labels=()=>game.targets;
  const at=kind=>labels().find(t=>t.kind===kind);
  const byId=id=>labels().find(t=>t.idx===id);
  const goal=()=>currentPin||game.goal();
  const progress=()=>game.targets.filter(t=>!t.main).length;
  const distance=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1],p[2]-q[2]);
  const targetName=t=>t?.name||"自由漫游";
  const touchShow=()=>{$("touch").hidden=!mobile||flight};
  const controls=["cover","menu","map"];
  function save(){
    if(!feet||!game||!["play","menu","map"].includes(phase))return;
    put(seed,{quest:game.save(),index:feet.index,yaw,pitch,pin:currentPin?.idx,elapsed:walkTime});
    saved=time;
  }
  function release(){
    keys.clear();stickX=stickY=0;touchRun=false;pointer=null;
    $("stick").firstElementChild.style.transform="";
    if(document.pointerLockElement)document.exitPointerLock();
  }
  function setPhase(p){
    phase=p;release();
    for(const id of controls)$(id).hidden=p!==id&&!(id==="cover"&&p==="loading");
    $("play").hidden=p!=="play"||noHud;
    if(active())world.focus({preventScroll:true});
  }
  function settings(){
    $("music").textContent=music?"声音开":"声音关";
    $("coverSound").querySelector("span").textContent=$("music").textContent;
    $("volume").classList.toggle("off",!music);
    $("coverSound").classList.toggle("off",!music);
    $("clockMode").textContent=clocks[clock];$("quality").textContent=presets[quality];
    $("trail").textContent=lights?"引路灯开":"引路灯关";
    $("full").textContent=document.fullscreenElement?"退出全屏":"全屏";
    $("photo").textContent=flight?"回到街面":"俯瞰全城";
    prefs();
  }
  function seedMenu(){
    const state=read(seed);
    const [n,name,isles,districts,bridges]=selected();
    $("islands").src="plates/city/promenade/"+id3(n)+"/0.jpg";
    $("islands").alt=name+"全景";
    $("progress").textContent=state?.quest?.complete?"已敲响夜钟":state?"已保存旅程":"";
    $("about").textContent=name+"　"+isles+" 座岛 · "+districts+" 个街区 · "+bridges+" 座桥";
    $("message").textContent="";
    $("embark").querySelector("span").textContent=state?"继续漫游":"走进树冠城";
    $("seeds").replaceChildren();
    for(const [id,place] of maps){
      const b=document.createElement("button");
      b.textContent=id3(id);b.title=place;
      b.classList.toggle("chosen",id===n);
      b.setAttribute("aria-pressed",id===n);
      b.onclick=()=>{seed=id;seedMenu()};
      $("seeds").append(b);
    }
    try{history.replaceState(null,"","?seed="+id3(seed))}catch{}
    settings();
  }
  function arrive(){
    const entry=at("Landing"),[dx,dy]=entry.look;
    // Start within earshot, facing the ticket desk with room to see it.
    let id=entry.idx;
    const dst=feet.point(id);
    for(let j=1;j<=9;j++){
      const [a,b]=feet.point(id);
      const x=dst[0]-j*dx-a,y=dst[1]-j*dy-b;
      const k=4*id;
      const delta=Math.abs(x)>Math.abs(y)?(x<0?0:1):(y<0?2:3);
      const next=feet.links[k+delta];
      if(next<0)break;
      id=next;
    }
    feet.reset(id);yaw=Math.atan2(dx,dy);pitch=-.11;
    flight=false;currentPin=null;guide.stop();lastStep=-1;
  }
  const sky=()=>clock===0?([.05,.35,.6,.87][game.status().count]+(game.status().complete?.13:0)):[0,0,.54,1][clock];
  async function embark(){
    if(phase!=="cover")return;
    setPhase("loading");
    $("loading").hidden=false;$("loading").firstChild.style.width="2%";
    const buttons=[$("embark"),...$("seeds").children];
    buttons.forEach(b=>b.disabled=true);
    $("message").textContent="在树梢铺开街道…";
    const ticket=++seq;
    try{
      if(!window.DecompressionStream)throw new Error("请用近期版本的 Chrome 或 Edge 打开。");
      city??=new ChimeCity.City(world);
      feet=await Footpaths.load(seed,"build/trails/");
      game?.dispose();game=Festival.create(feet.marks);guide=LanternGuide.create(feet);
      approach=labels().map(mark=>{
        const ids=new Set([mark.idx]), queue=[mark.idx];
        for(let head=0,n=0;n<15;n++){
          const end=queue.length;
          while(head<end){
            const id=queue[head++];
            for(let k=4*id;k<4*id+4;k++){
              const adj=feet.links[k];
              if(adj>=0&&!ids.has(adj)){ids.add(adj);queue.push(adj)}
            }
          }
        }
        return ids;
      });
      atlas=NightChart.create($("chart"),feet.marks,false,feet.p);
      radar=NightChart.create($("radar"),feet.marks,true,feet.p);
      arrive();noHud=false;
      const data=read(seed);
      walkTime=0;
      if(data&&feet.valid(data.index)&&data.quest?.seed===seed){
        feet.reset(data.index);game.restore(data.quest);
        yaw=Number.isFinite(data.yaw)?data.yaw:yaw;
        pitch=Number.isFinite(data.pitch)?clamp(data.pitch,-1.48,1.48):pitch;
        currentPin=byId(data.pin)||null;walkTime=data.elapsed||0;
      }
      lastGoal=null;lastStep=-1;night=sky();fireUntil=0;fx=null;
      await city.load(seed,feet.position,r=>{
        if(ticket!==seq)return;
        $("loading").firstChild.style.width=Math.round(3+97*r)+"%";
        $("message").textContent="正在点亮"+selected()[1]+"　"+Math.floor(100*r)+"%";
      });
      if(ticket!==seq)return;
      $("notice").hidden=true;noticeUntil=0;
      $("errorChip").hidden=true;
      settings();sync();plan();touchShow();setPhase("play");
      if(music)game.audio(true);
      save();lastStamp=performance.now();
    }catch(e){
      console.error(e);game?.dispose();game=null;
      setPhase("cover");$("message").textContent="加载失败。"+e.message;
    }finally{
      $("loading").hidden=true;buttons.forEach(b=>b.disabled=false);
    }
  }

  function notify(title,text="",seconds=3.6){
    $("notice").hidden=false;
    $("notice").querySelector("strong").textContent=title;
    $("notice").querySelector("p").textContent=text;
    $("notice").querySelector("p").hidden=!text;
    noticeUntil=time+seconds;
  }
  function sync(){
    const st=game.status(currentPin);
    $("where").textContent=selected()[1]+"　"+id3(seed);
    $("stamps").textContent="票印 "+st.extra+" / "+progress();
    $("objective").textContent=st.title;
    $("hint").textContent=st.hint;
    $("hint").hidden=flight;
    ["Mint","Scriptorium","Hothouse"].forEach((k,i)=>{
      const el=$("inventory").children[i];
      el.classList.toggle("got",at(k).done);
    });
    $("inventory").hidden=!st.intro;
    $("follow").querySelector("span").textContent=guide.active?"停止带路":"自动带路";
    $("follow").classList.toggle("active",guide.active);
    $("follow").hidden=flight||!goal();
    $("vista").lastChild.textContent=flight?"回街面":"俯瞰";
    $("aim").hidden=flight;
    $("reticle").hidden=!flight;
    $("reticle").textContent=mobile?"拖动环顾 · 点俯瞰键回到街面":"拖动环顾　·　滚轮调远近　·　V 回到街面";
    $("look").hidden=flight||mobile||!!document.pointerLockElement;
    touchShow();
  }
  function plan(){
    const t=goal();
    if(lastGoal===t&&lastStep===feet.index)return;
    lastStep=feet.index;lastGoal=t;
    path=t?feet.path(t.idx):[];
    way=[];
    // Only the nearby lights need every footstep. Thin the rest for the map.
    for(let j=0;j<path.length;j+=j<200?1:5)way.push(feet.point(path[j]));
    if(path.length)way.push(feet.point(path.at(-1)));
    mapDirty=true;
  }
  function chartState(){
    return {position:feet.position,forward:vector(),targets:labels(),way,goal:goal()};
  }
  function navigate(idx){
    let t=byId(idx);
    if(!t)return;
    if(t.kind==="Hothouse"&&game.status().intro&&!at("Water").done)t=at("Water");
    currentPin=t;
    guide.stop();plan();sync();showMap();save();
  }
  function showMap(){
    const st=game.status();
    const t=goal();
    $("mapTitle").textContent=targetName(t);
    $("mapHint").textContent="点地名选择目的地。"+(st.complete?"再去别处收集票印吧。":"红线沿真实的桥和楼梯走。");
    $("stations").replaceChildren();
    for(const k of ["Landing","Scriptorium","Mint","Hothouse","Belfry"]){
      const v=at(k);
      const b=document.createElement("button"),c=document.createElement("small");
      b.textContent=v.name;
      c.textContent=v.done?"已完成":k==="Hothouse"&&!at("Water").done?"先取露水":v.title;
      b.append(c);b.classList.toggle("marked",v===t||(k==="Hothouse"&&t?.kind==="Water"));
      b.onclick=()=>navigate(v.idx);$("stations").append(b);
    }
    $("pinInfo").textContent=t?(path.length>1?"沿途 "+(path.length-1).toLocaleString()+" 步":"已在目的地")+"　·　"+t.title:"票印已收集 "+st.extra+" / "+progress();
    $("guideTo").disabled=!t;
    atlas.draw(chartState());mapDirty=false;
  }
  function toggleMap(){
    if(phase==="map"){setPhase("play");sync();return}
    if(!active())return;
    if(flight)toggleView();
    guide.stop();noHud=false;setPhase("map");plan();showMap();
  }
  function openMenu(){
    if(!active())return;
    save();guide.stop();noHud=false;setPhase("menu");settings();
    $("restart").textContent="重新开始";
    $("chapter").textContent=selected()[1]+"　·　种子 "+id3(seed);
    $("summary").textContent=game.status().title+"　/　委托 "+game.status().count+" 份　/　票印 "+game.status().extra+" 枚";
    $("autosave").textContent=canSave?"每座城的进度都会保存在这个浏览器里。":"浏览器存储不可用，进度只保留到离开本城。";
  }
  function resume(){setPhase("play");sync()}
  function follow(){
    if(flight)toggleView();
    if(guide.active)guide.stop();
    else if(goal()){
      guide.start(goal().idx,yaw,pitch);
      if(noticeUntil>time+1)noticeUntil=time+1;
    }
    sync();
  }
  function stopGuide(){if(guide?.active){guide.stop();sync()}}
  function toggleView(){
    stopGuide();release();flight=!flight;
    if(flight){flightYaw=-.12;flightPitch=.35;zoom=1}
    sync();near=null;
  }
  function use(){
    if(!active()||flight)return;
    if(!near){follow();return}
    stopGuide();
    const t=near, reply=game.use(t);
    if(reply.finale){fireUntil=time+11;clock=0;settings()}
    if(t===currentPin&&t.done||t.main&&t===currentPin&&game.goal()!==t)currentPin=null;
    if(t.main&&t.kind==="Hothouse"&&!t.done&&game.status().intro)currentPin=at("Water");
    if(t.kind==="Landing"&&!t.done)currentPin=null;
    if(reply.success){
      const p=t.socket;
      fx={p:[p[0]+.5,p[1]+.5,p[2]+10],start:time,type:t.kind};
    }
    notify(reply.title,reply.text,reply.finale?8:t.kind==="Landing"?6:3.5);
    sync();plan();findInteraction();save();
  }
  function findInteraction(){
    let hit=null,score=Infinity;
    for(const [i,t] of labels().entries()){
      if(!approach[i].has(feet.index))continue;
      const p=feet.point(t.idx),d=distance(feet.position,p);
      if(d>11||Math.abs(feet.position[2]-p[2])>4)continue;
      const scoreHere=d-(t===goal()?2.5:0);
      if(scoreHere<score){score=scoreHere;hit=t}
    }
    near=hit;
    $("interact").hidden=!hit||flight||(guide.active&&score>2);
    if(hit)$("interact").querySelector("span").textContent=hit.name+" · "+hit.title;
  }
  function move(dt){
    let moving=false;
    const sprint=down("ShiftLeft")||down("ShiftRight")||touchRun;
    const u=(down("KeyD")?1:0)-(down("KeyA")?1:0)+stickX;
    const v=(down("KeyW")?1:0)-(down("KeyS")?1:0)-stickY;
    const r=Number(down("ArrowRight"))-Number(down("ArrowLeft"));
    const a=Number(down("ArrowUp"))-Number(down("ArrowDown"));
    if(flight){
      flightYaw+=dt*(r+u)*.94;
      flightPitch=clamp(flightPitch+dt*(v+a)*.66,.027,1.455);
    }else{
      if(u||v||r||a)stopGuide();
      if(guide.active){
        const state=guide.step(dt,sprint?145:80);
        yaw=state.yaw;pitch=state.pitch;moving=state.moving;
        if(state.arrived){sync();save()}
      }else{
        yaw+=dt*r*1.91;pitch=clamp(pitch+dt*a*1.45,-1.48,1.48);
        const [x,y]=vector(),speed=(sprint?82:43)*dt/Math.max(1,Math.hypot(u,v));
        const [ox,oy]=feet.position;
        feet.move((u*y+v*x)*speed,(-u*x+v*y)*speed,dt);
        moving=Math.abs(feet.position[0]-ox)+Math.abs(feet.position[1]-oy)>.0001;
      }
    }
    if(moving)bob+=dt*(sprint?14:9);
    game.update(dt,moving,sprint);
    walkTime+=dt;
    night+=(sky()-night)*-Math.expm1(-dt*.61);
    spin+=dt*(at("Mint").done?.56:.236);
    return moving;
  }
  function paintLights(){
    const m=[],[x,y,z]=feet.position;
    const dot=(x,y,z,d,r,g,b,a)=>m.push(x,y,z,d,r,g,b,a);
    if(lights&&!noHud&&goal()&&!flight){
      // Points are anchored to actual steps. Their phase is measured back
      // from the destination so they stay put while the traveller moves.
      for(let i=path.length%6;i<Math.min(path.length,191);i+=6){
        if(i<5)continue;
        const p=way[i],phase=(i-path.length)*.132-time*3.2;
        dot(p[0],p[1],p[2]+.92,3.85,.08,.94,1,(.84+.42*Math.sin(phase))*(1-i/210));
      }
      const t=goal(),p=feet.point(t.idx);
      if(distance(feet.position,p)<174){
        for(let j=0;j<10;j++){
          const a=j*Math.PI*.2+time;
          dot(p[0]+3.2*Math.sin(a),p[1]+3.2*Math.cos(a),p[2]+1.8,2,.2,1,.9,.97);
        }
        const [sx,sy,sz]=t.socket;
        for(let j=0;j<4;j++)dot(sx+.5,sy+.5,sz+18+j*.72+Math.sin(time*2),2.9-j*.5,.53,1,.91,.9);
      }
    }
    if(!flight){
      const wrap=a=>((a%1)+1)%1;
      for(let i=0;i<140;i++){
        const u=wrap(i*.405349+.5+time*.013-x/130)-.5;
        const v=wrap(i*.081167+.5+.022*Math.sin(time+i)-y/130)-.5;
        const w=wrap(i*.53331+.5+time*.043-z/57)-.5;
        const s=Math.max(0,1-2*Math.max(Math.abs(u),Math.abs(v),Math.abs(w)));
        dot(x+u*130,y+v*130,z+15+w*57,.86,1,.88,.43,s*(.45+.64*night)*(.75+.53*Math.sin(time*1.5+i)));
      }
      if(fx&&time-fx.start<1.75){
        const dt=time-fx.start,[a,b,c]=fx.p;
        const wet=fx.type==="Water",pink=fx.type==="Hothouse";
        for(let i=0;i<44;i++){
          const r=dt*(3+i%7),angle=i*2.4;
          dot(a+r*Math.sin(angle),b+r*Math.cos(angle),c+dt*(5+i%11)-dt*dt*4,
            1.2,wet?.16:1,pink?.19:.72,wet||pink?1:.16,1-dt/1.75);
        }
      }
    }
    if(time<fireUntil){
      for(let k=0;k<6;k++){
        const t=(time+13-k*.74)%3;
        const angle=k*2.4+time*.1,range=flight?390:23;
        for(let j=0;j<92;j++){
          const a=j*2.4+k,z0=2*j/91-1,b=t*Math.sqrt(1-z0*z0)*range*.48;
          dot(x+Math.sin(angle)*range+Math.sin(a)*b,y+Math.cos(angle)*range+Math.cos(a)*b,
            z+17+range*(.36+.58*z0*t-.214*t*t),flight?18:1.62,
            k%3===0?.18:1,k%3===1?.33:.86,k%3===2?.21:.85,1-t/3);
        }
      }
    }
    return new Float32Array(m);
  }
  function render(moving){
    const [x,y,z]=feet.position;
    let eye=[x,y,z+15.25+(moving&&!guide.active?.115*Math.sin(bob):0)];
    let theta=yaw,phi=pitch;
    if(flight){
      theta=flightYaw;phi=-flightPitch;
      eye=city.overview(theta,phi,zoom);
    }
    const scale=[.75,1,1.32][quality],detail=[.64,1,1.36][quality];
    city.draw({eye,yaw:theta,pitch:phi,time,night,spin,scale,detail,motes:paintLights(),fov:flight?46:68});
  }
  function hud(){
    if(noHud)return;
    const t=goal();
    if(flight){$("interact").hidden=true;$("destination").hidden=true;return}
    findInteraction();
    $("destination").hidden=!t||near===t;
    if(t){
      const [x,y]=feet.position;
      const [a,b]=way[Math.min(way.length-1,28)]||feet.point(t.idx);
      $("bearing").style.transform="rotate("+(Math.atan2(a-x,b-y)-yaw)+"rad)";
      $("goal").textContent=(guide.active?"带路中 · ":"")+t.name;
      $("away").textContent=Math.max(0,path.length-1).toLocaleString()+" 步";
    }
    radar.draw(chartState());
    if(game.status(currentPin).hint!==$("hint").textContent)sync();
  }
  let drawn=0,lastHud=0;
  function frame(now){
    requestAnimationFrame(frame);
    if(!active()||document.hidden)return;
    if(now-drawn<7.5)return;
    drawn=now;
    const dt=clamp((now-lastStamp)/1000,0,.084);lastStamp=now;time+=dt;
    if(time>noticeUntil)$("notice").hidden=true;
    const moving=move(dt);
    plan();
    if(time-lastHud>.06||mapDirty&&time-lastHud>.039){hud();lastHud=time;mapDirty=false}
    render(moving);
    if(city.error){
      $("errorChip").hidden=false;$("errorChip").textContent="部分街景没有加载，请重新进城。";
    }
    if(time-saved>4)save();
  }
  function keyLook(dx,dy,scale=.00245){
    if(!active())return;
    if(guide.active&&Math.abs(dx)+Math.abs(dy)<3)return;
    stopGuide();
    if(flight){
      flightYaw+=dx*scale;
      flightPitch=clamp(flightPitch+dy*scale,.025,1.455);
    }else{
      yaw+=dx*scale;pitch=clamp(pitch-dy*scale,-1.48,1.48);
    }
  }
  function lock(){
    if(!active()||mobile||flight)return;
    try{world.requestPointerLock?.()?.catch(()=>{})}catch{}
  }
  function press(id,fn){$(id).onclick=fn}
  press("embark",embark);
  press("interact",use);
  press("look",lock);
  press("follow",()=>follow());
  press("vista",toggleView);
  press("mapButton",toggleMap);
  press("closeMap",toggleMap);
  press("backMap",toggleMap);
  press("guideTo",()=>{toggleMap();follow()});
  press("autoGoal",()=>{currentPin=null;plan();sync();showMap();save()});
  press("menuButton",openMenu);press("more",openMenu);
  press("leaveMenu",resume);press("resume",resume);
  press("selectSeed",()=>{save();game.dispose();game=null;feet=null;city.reset();seedMenu();setPhase("cover")});
  press("restart",()=>{
    const b=$("restart");
    if(b.textContent!=="确认重开本城"){b.textContent="确认重开本城";return}
    game.restore(null);arrive();walkTime=0;fx=null;fireUntil=0;clock=0;night=sky();noticeUntil=0;
    resume();plan();save();
  });
  press("dock",()=>{arrive();resume();plan();save()});
  press("photo",()=>{resume();toggleView()});
  press("trail",()=>{lights=!lights;settings()});
  press("quality",()=>{quality=(quality+1)%presets.length;settings()});
  function sound(){
    music=!music;
    if(game&&phase!=="cover")game.audio(music);
    settings();
  }
  function day(){
    clock=(clock+1)%clocks.length;settings();
    if(active())notify(clocks[clock],"",1.25);
  }
  async function screen(){
    try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
    catch{notify("请按 F11 进入全屏")}
  }
  press("dayButton",day);press("clockMode",day);
  for(const id of ["volume","music","coverSound"])press(id,sound);
  press("full",screen);document.addEventListener("fullscreenchange",settings);
  $("chart").onclick=e=>{
    const r=$("chart").getBoundingClientRect();
    const idx=atlas.pick(e.clientX-r.left,e.clientY-r.top);
    if(idx!=null)navigate(idx);
  };
  window.addEventListener("resize",()=>{if(phase==="map")showMap()});
  window.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.altKey||e.metaKey)return;
    const k=e.code;
    if(phase==="cover"||phase==="loading")return;
    if(k.startsWith("Arrow")||k==="Space")e.preventDefault();
    if(e.repeat)return;
    if(k==="Escape"||k==="KeyP"){
      if(phase==="map")toggleMap();
      else if(phase==="menu")resume();
      else openMenu();
      return;
    }
    if(k==="KeyM"&&phase!=="menu"){toggleMap();return}
    if(k==="KeyB"){sound();return}
    if(k==="KeyF"){screen();return}
    if(!active())return;
    keys.add(k);
    if(/^Key[WASD]$/.test(k)||k.startsWith("Arrow"))stopGuide();
    if(k==="KeyE"&&!flight){findInteraction();if(near){if(music)game.audio(true);use()}}
    if(k==="KeyN")day();
    if(k==="KeyV")toggleView();
    if(k==="KeyG")follow();
    if(k==="KeyT"){lights=!lights;settings();notify(lights?"引路灯开":"引路灯关","",1.1)}
    if(k==="KeyH"){noHud=!noHud;$("play").hidden=noHud}
    if(k==="Space"&&!flight)lock();
  });
  window.addEventListener("keyup",e=>keys.delete(e.code));
  window.addEventListener("blur",()=>{save();release();stopGuide()});
  document.addEventListener("visibilitychange",()=>{if(document.hidden){save();release();stopGuide()}});
  window.addEventListener("pagehide",save);
  document.addEventListener("pointerlockchange",()=>{
    if(!game||!active())return;
    pointer=null;sync();
    if(!document.pointerLockElement&&!flight)openMenu();
  });
  world.addEventListener("pointerdown",e=>{
    if(!active())return;
    if(e.pointerType==="touch"){mobile=true;touchShow()}
    if(music)game.audio(true);
    if(document.pointerLockElement)return;
    pointer={id:e.pointerId,x:e.clientX,y:e.clientY,moved:0};world.setPointerCapture(e.pointerId);
  });
  document.addEventListener("mousemove",e=>{
    if(document.pointerLockElement===world&&active())keyLook(e.movementX,e.movementY);
  });
  world.addEventListener("pointermove",e=>{
    if(document.pointerLockElement||pointer?.id!==e.pointerId)return;
    const dx=e.clientX-pointer.x,dy=e.clientY-pointer.y;
    pointer.x=e.clientX;pointer.y=e.clientY;pointer.moved+=Math.hypot(dx,dy);
    keyLook(dx,dy,e.pointerType==="touch"?.005:.0043);
  });
  world.addEventListener("pointerup",e=>{
    if(pointer?.id!==e.pointerId)return;
    if(pointer.moved<6&&e.pointerType==="mouse"&&e.button===0)lock();
    pointer=null;
  });
  world.addEventListener("pointercancel",()=>pointer=null);
  world.addEventListener("wheel",e=>{
    if(flight)zoom=clamp(zoom*Math.exp(e.deltaY*.0009),.32,1.62);
  });
  const pad=$("stick");
  function steer(e){
    const rect=pad.getBoundingClientRect(),x=e.clientX-rect.x-rect.width/2,y=e.clientY-rect.y-rect.height/2;
    const r=rect.width*.32,d=Math.max(r,Math.hypot(x,y));
    stickX=x/d;stickY=y/d;pad.firstElementChild.style.transform="translate("+stickX*r+"px,"+stickY*r+"px)";
  }
  pad.onpointerdown=e=>{pad.setPointerCapture(e.pointerId);steer(e)};
  pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId))steer(e)};
  pad.onlostpointercapture=()=>{stickX=stickY=0;pad.firstElementChild.style.transform=""};
  $("run").onpointerdown=e=>{$("run").setPointerCapture(e.pointerId);touchRun=true};
  $("run").onlostpointercapture=()=>touchRun=false;
  world.addEventListener("webglcontextlost",()=>{save();openMenu();$("summary").textContent="图形设备已断开。请刷新页面，继续上次的旅程。"});
  seedMenu();
  requestAnimationFrame(frame);
})();
