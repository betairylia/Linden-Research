// Stream classic scripts so Nightfall can run directly under file://.
window.ChimeCity = (() => {
  "use strict";
  const DIR="build/trails/";
  const sizeOrder=[225,432,925];
  function script(src,key) {
    return new Promise((ok,fail)=>{
      const el=document.createElement("script");
      el.src=src;
      el.onload=()=>{ el.remove(); const v=el[key]; delete el[key]; v ? ok(v):fail(new Error(src)) };
      el.onerror=()=>{ el.remove();fail(new Error("找不到场景文件 "+src)) };
      document.head.appendChild(el);
    });
  }
  function decode(str) {
    return Uint8Array.fromBase64 ? Uint8Array.fromBase64(str) : Uint8Array.from(atob(str),v=>v.charCodeAt(0));
  }
  // The baker stores 4 two-bit values per quad in the high word. Recover
  // them exactly from the exposed boundary of this same padded tile.
  const occlusion = Uint32Array.from({length:256}, (_,bits) => {
    let value=0;
    for(let k=0;k<4;k++) {
      const a=(bits>>(k&1))&1, b=(bits>>(2+(k>>1)))&1, diag=(bits>>(4+k))&1;
      value |= (a+b===2 ? 3 : a+b+diag) << (19+2*k);
    }
    return value;
  });

  function expand(src, n, items) {
    if(src.length!==n*8) throw new Error("Invalid surface packet");
    const output=new Uint32Array(2*n);
    const level=items[0][1], side=128>>level, mask=side-1;
    const s=side+2, ss=s*s, occupied=new Uint8Array(ss*s);
    const normal=[-ss,ss,-s,s,-1,1], du=[s,s,1,1,ss,ss], dv=[1,1,ss,ss,s,s];
    let start=0,u=0,v=0,t=0;
    for(const entry of items){
      const end=start+entry[3];
      occupied.fill(0);
      for(let i=start;i<end;i++) {
        u=(u+src[i])&mask;
        v=(v+src[i+n])&mask;
        t=(t+src[i+2*n])&mask;
        const f=src[i+3*n], face=f&7;
        const x=face<2?t:face<4?v:u, y=face<2?u:face<4?t:v, z=face<2?v:face<4?u:t;
        const w=src[i+4*n], h=src[i+5*n], mat=src[i+6*n], light=src[i+7*n];
        output[2*i]=x|(y<<7)|(z<<14)|(face<<21)|(w<<24)|(light<<26&0x80000000);
        output[2*i+1]=h|(mat<<7)|((f>>3)<<15)|(light<<27);
        let at=(x+1)*ss+(y+1)*s+z+1;
        const a=du[face], b=dv[face];
        for(let row=0;row<=h;row++,at+=b)
          for(let col=0;col<=w;col++) occupied[at+col*a]=1;
      }
      for(let i=start;i<end;i++) {
        const mat=src[i+6*n];
        if(mat>=128 && mat<=132)continue;
        const lo=output[2*i], face=(lo>>21)&7;
        const j=((lo&127)+1)*ss+(((lo>>7)&127)+1)*s+((lo>>14)&127)+1+normal[face];
        const a=du[face], b=dv[face];
        // Every occupied side cell touches the exposed air cell. A diagonal
        // also touches air unless both sides are solid, which saturates AO.
        const bits=occupied[j-a]|(occupied[j+a]<<1)|(occupied[j-b]<<2)|(occupied[j+b]<<3)|
          (occupied[j-a-b]<<4)|(occupied[j+a-b]<<5)|(occupied[j-a+b]<<6)|(occupied[j+a+b]<<7);
        output[2*i+1] |= occlusion[bits];
      }
      start=end;
    }
    if(start!==n)throw new Error("Wrong surface count");
    return new Uint8Array(output.buffer);
  }
  // Pass a URL for the web edition or compressed bytes for the offline edition.
  async function surface(source,n,items) {
    const response = typeof source==="string" || source instanceof URL
      ? await fetch(source) : new Response(source);
    if(!response.ok) throw new Error("Missing scene " + source);
    const stream=response.body.pipeThrough(new DecompressionStream("gzip"));
    return expand(new Uint8Array(await new Response(stream).arrayBuffer()),n,items);
  }
  function texture(gl,w,h,smooth=true,data=null){
    const tex=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,tex);
    for(const k of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]){
      gl.texParameteri(gl.TEXTURE_2D,k,smooth?gl.LINEAR:gl.NEAREST);
    }
    for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]){
      gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);
    }
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,data);
    return tex;
  }
  function buffer(gl,w,h,useDepth){
    const fb=gl.createFramebuffer();
    const tex=texture(gl,w,h);
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
    const depth=useDepth ? gl.createRenderbuffer() : null;
    if(depth){
      gl.bindRenderbuffer(gl.RENDERBUFFER,depth);
      gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) throw new Error("显存不足，请降低画质");
    return {w,h,fb,tex,release(){
      gl.deleteTexture(tex);gl.deleteFramebuffer(fb);if(depth)gl.deleteRenderbuffer(depth);
    }};
  }
  const dot=(a,x,y,z)=>a[0]*x+a[1]*y+a[2]*z;
  function camera(eye,yaw,pitch,fov,aspect){
    const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.cos(pitch),b=Math.sin(pitch);
    const north=[s*a,c*a,b],east=[c,-s,0],up=[-s*b,-c*b,a];
    const h=Math.tan(fov*Math.PI/360),w=h*aspect;
    return {eye,north,east,up,h,w,
      project(p){
        const x=p[0]-eye[0],y=p[1]-eye[1],z=p[2]-eye[2];
        const d=dot(north,x,y,z);
        return [.5+.5*dot(east,x,y,z)/d/w,.5-.5*dot(up,x,y,z)/d/h,d];
      }};
  }

  class City {
    constructor(canvas){
      const gl=canvas.getContext("webgl2",{alpha:false,antialias:false,powerPreference:"high-performance"});
      if(!gl)throw new Error("此浏览器未启用 WebGL 2，请使用带硬件加速的 Edge 或 Chrome。");
      this.canvas=canvas;
      this.gl=gl;
      this.s=ChimeLens(gl);
      this.points=gl.createBuffer();
      this.sceneVao=gl.createVertexArray();
      gl.bindVertexArray(this.sceneVao);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribDivisor(0,1);
      this.trailVao=gl.createVertexArray();
      gl.bindVertexArray(this.trailVao);
      gl.bindBuffer(gl.ARRAY_BUFFER,this.points);
      for(let i=0;i<2;i++){
        gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,4,gl.FLOAT,false,32,i*16);
      }
      gl.bindVertexArray(null);
      this.chunks=[];this.files=[];this.generation=0;this.inflight=0;this.frames=0;
    }
    reset(){
      const gl=this.gl;
      this.generation++;
      this.overhead=null;
      this.error=null;
      for(const f of this.files) if(f.buffer)gl.deleteBuffer(f.buffer);
      if(this.palette)gl.deleteTexture(this.palette);
      this.files=[];this.chunks=[];this.palette=null;this.inflight=0;
    }
    async fetch(f){
      if(f.buffer||f.pending)return f.pending;
      this.inflight++;
      const id=this.generation;
      f.pending=(async()=>{
        try{
          let data;
          if(location.protocol==="file:"){
            const source=await script(f.url+".js","mesh").catch(()=>{
              throw new Error("源码版请在 Linden 目录运行 python -m studies.offline，或在网页上游玩。");
            });
            data=await surface(decode(source),f.n,f.items);
          }else{
            for(let retry=0;;retry++){
              try{data=await surface(f.url+".bin",f.n,f.items);break}
              catch(error){
                if(id!==this.generation)return;
                if(retry>=2)throw error;
              }
            }
          }
          if(id!==this.generation)return;
          const gl=this.gl;
          const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
          gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
          f.buffer=b;
        }finally{ if(id===this.generation)this.inflight--; }
      })();
      return f.pending;
    }
    async load(seed,eye,progress=()=>{}){
      this.reset();
      const url=DIR+seed+"/",gl=this.gl;
      const meta=await script(url+"index.js","scene");
      if(meta.seed!==seed)throw new Error("这份地图和种子不匹配");
      const colors=decode(meta.palette);
      this.drive=meta.drive;
      this.palette=texture(gl,256,colors.length/1024,false,colors);
      const table=new Map();
      for(const [name,bytes,items] of meta.groups){
        const f={url:url+name,items,n:0,bytes,pending:null,buffer:null,rank:Infinity};
        this.files.push(f);
        for(const [k,level,part,n] of items) {
          const key=k+part*32768;
          let t=table.get(key);
          if(!t){
            const x=(k>>10)*128,y=((k>>5)&31)*128,z=(k&31)*128;
            const d=Math.hypot(x+64-eye[0],y+64-eye[1],z+64-eye[2]);
            table.set(key,t={x,y,z,d,part,levels:[]});this.chunks.push(t);
          }
          t.levels[level]={f,start:f.n*8,n,step:1<<level};
          f.n+=n;
          if(level===3 || (t.d < sizeOrder[level]+46)) f.rank=Math.min(f.rank,level===3?0:t.d);
        }
      }
      const boot=this.files.filter(f=>isFinite(f.rank)).sort((a,b)=>a.rank-b.rank);
      const bytes=boot.reduce((v,f)=>v+f.bytes,0);
      let done=0,head=0;
      const worker=async()=>{
        while(head<boot.length){
          const f=boot[head++];
          await this.fetch(f); done+=f.bytes;
          progress(done/bytes);
        }
      };
      await Promise.all([worker(),worker(),worker()]);
    }
    resize(multiplier) {
      const {gl,canvas}=this;
      const ratio=Math.min(1.5,window.devicePixelRatio||1);
      const w=canvas.clientWidth,h=canvas.clientHeight;
      const r=Math.min(ratio,2240/Math.max(1,w),1350/Math.max(1,h))*multiplier;
      const x=Math.max(2,Math.round(w*r)),y=Math.max(2,Math.round(h*r));
      if(this.screen&&canvas.width===x&&canvas.height===y)return;
      canvas.width=x;canvas.height=y;
      if(this.screen)for(const k of [this.screen,this.a,this.b])k.release();
      this.screen=buffer(gl,x,y,true);
      this.a=buffer(gl,Math.max(2,x>>2),Math.max(2,y>>2),false);
      this.b=buffer(gl,this.a.w,this.a.h,false);
    }
    // Intersect frustum planes with the projected tile bounds. Keep a little
    // more space below for the controls, including on tall portrait displays.
    overview(yaw,pitch,zoom) {
      const shape=this.canvas.clientWidth/this.canvas.clientHeight;
      const key=[yaw,pitch,zoom,shape].join("/");
      if(this.overhead?.key===key)return this.overhead.eye;
      const cam=camera([0,0,0],yaw,pitch,46,shape);
      const xlim=cam.w*.94,top=cam.h*.938,bottom=cam.h*.78;
      let left=Infinity,right=-Infinity,high=-Infinity,low=Infinity,far=-Infinity,near=Infinity;
      for(const tile of this.chunks){
        const x=tile.x+64,y=tile.y+64,z=tile.z+64;
        const d=dot(cam.north,x,y,z),u=dot(cam.east,x,y,z),v=dot(cam.up,x,y,z);
        near=Math.min(near,d);far=Math.max(far,d);
        left=Math.min(left,u+xlim*d-94);
        right=Math.max(right,u-xlim*d+94);
        high=Math.max(high,v-top*d+94);
        low=Math.min(low,v+bottom*d-94);
      }
      const f=Math.min((left-right)/(2*xlim),(low-high)/(top+bottom),near-160);
      const offset=(near+far)*.5;
      const cx=(left+right)*.5, cy=(high+low+(top-bottom)*f)*.5;
      const eye=cam.north.map((v,i)=>v*(offset+(f-offset)*zoom)+cam.up[i]*cy+cam.east[i]*cx);
      this.overhead={key,eye};
      return eye;
    }
    // Choose the best resident representation. Preload the next street before
    // a turn, even if it is just outside the frustum.
    visible(cam,detail,spin) {
      const {eye,north,east,up,w,h}=cam;
      const show=[], near=sizeOrder[0]*detail,mid=sizeOrder[1]*detail,far=sizeOrder[2]*detail;
      const rs=Math.sqrt(1+w*w),rt=Math.sqrt(1+h*h);
      for(const f of this.files)f.rank=Infinity;
      const [hx,hy,hz]=this.drive.hub, [ax,ay,az]=this.drive.axis;
      const cs=Math.cos(spin),sn=Math.sin(spin);
      for(const t of this.chunks){
        let x=t.x+64,y=t.y+64,z=t.z+64;
        if(t.part){
          const a=x-hx,b=y-hy,c=z-hz;
          const l=(1-cs)*(a*ax+b*ay+c*az);
          x=hx+a*cs+(ay*c-az*b)*sn+ax*l;
          y=hy+b*cs+(az*a-ax*c)*sn+ay*l;
          z=hz+c*cs+(ax*b-ay*a)*sn+az*l;
        }
        x-=eye[0];y-=eye[1];z-=eye[2];
        const d=Math.sqrt(x*x+y*y+z*z);
        const radius=111, depth=dot(north,x,y,z);
        const seen=depth>-radius && Math.abs(dot(east,x,y,z))<=w*depth+rs*radius && Math.abs(dot(up,x,y,z))<=h*depth+rt*radius;
        if(d<far+130){
          const wanted=d<near+70 ? 0:d<mid+100?1:2;
          for(let j=wanted;j<3;j++){
            const q=t.levels[j];
            if(q&&!q.f.pending)q.f.rank=Math.min(q.f.rank,d+(seen?0:500));
          }
        }
        if(!seen)continue;
        let lv=d<near?0:d<mid?1:d<far?2:3;
        while(lv<3&&!t.levels[lv]?.f.buffer)lv++;
        const q=t.levels[lv];
        if(!q?.f.buffer)continue;
        t.d=d;t.q=q;show.push(t);
      }
      if(this.inflight<2&&!this.error){
        let best=null;
        for(const f of this.files)if(f.rank<(best?.rank??Infinity))best=f;
        if(best){
          const current=this.generation;
          this.fetch(best).catch(e=>{if(this.generation===current)this.error=e});
        }
      }
      return show.sort((a,b)=>a.d-b.d);
    }
    draw({eye,yaw,pitch,night=0,time=0,fov=68,scale=1,detail=1,spin=0,motes=null}){
      this.resize(scale);
      const {gl,canvas,s,screen,a,b}=this;
      const cam=camera(eye,yaw,pitch,fov,canvas.width/canvas.height);
      this.camera=cam;
      const visible=this.visible(cam,detail,spin);
      const setup=p=>{
        gl.useProgram(p.program);
        gl.uniform3fv(p.eye,eye);gl.uniform3fv(p.east,cam.east);
        gl.uniform3fv(p.north,cam.north);gl.uniform3fv(p.up,cam.up);
        gl.uniform2f(p.film,cam.w,cam.h);
        if(p.tide)gl.uniform1f(p.tide,night);
        if(p.time)gl.uniform1f(p.time,time);
      };
      gl.bindFramebuffer(gl.FRAMEBUFFER,screen.fb);
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(null);
      setup(s.sky);gl.drawArrays(gl.TRIANGLES,0,3);
      gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.CULL_FACE);
      const prog=s.scene;
      setup(prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D,this.palette);
      gl.uniform1i(prog.palette,0);
      gl.uniform3fv(prog.hub,this.drive.hub);
      gl.uniform3fv(prog.axis,this.drive.axis);
      gl.uniform2f(prog.rotor,Math.cos(spin),Math.sin(spin));
      gl.bindVertexArray(this.sceneVao);
      let part=-1,buffer=null,count=0;
      for(const t of visible){
        const {q}=t;
        if(part!==t.part){part=t.part;gl.uniform1i(prog.moving,part)}
        if(buffer!==q.f.buffer){buffer=q.f.buffer;gl.bindBuffer(gl.ARRAY_BUFFER,buffer)}
        gl.vertexAttribIPointer(0,2,gl.UNSIGNED_INT,8,q.start);
        gl.uniform4f(prog.tile,t.x,t.y,t.z,q.step);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,q.n);
        count+=q.n;
      }
      gl.disable(gl.CULL_FACE);
      if(motes&&motes.length){
        const p=s.motes;
        setup(p);gl.uniform1f(p.focal,canvas.height/(2*cam.h));
        gl.bindVertexArray(this.trailVao);
        gl.bindBuffer(gl.ARRAY_BUFFER,this.points);
        gl.bufferData(gl.ARRAY_BUFFER,motes,gl.STREAM_DRAW);
        gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);
        gl.depthMask(false);
        gl.drawArrays(gl.POINTS,0,motes.length/8);
        gl.disable(gl.BLEND);gl.depthMask(true);
      }
      gl.bindVertexArray(null);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(s.blur.program);
      gl.uniform1i(s.blur.image,0);
      gl.viewport(0,0,a.w,a.h);
      gl.bindFramebuffer(gl.FRAMEBUFFER,a.fb);gl.bindTexture(gl.TEXTURE_2D,screen.tex);
      gl.uniform2f(s.blur.stride,1.33/a.w,0);gl.drawArrays(gl.TRIANGLES,0,3);
      gl.bindFramebuffer(gl.FRAMEBUFFER,b.fb);gl.bindTexture(gl.TEXTURE_2D,a.tex);
      gl.uniform2f(s.blur.stride,0,1.33/a.h);gl.drawArrays(gl.TRIANGLES,0,3);
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,canvas.width,canvas.height);
      gl.useProgram(s.finish.program);
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,b.tex);
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,screen.tex);
      gl.uniform1i(s.finish.image,0);gl.uniform1i(s.finish.halo,1);
      gl.uniform1f(s.finish.tide,night);
      gl.drawArrays(gl.TRIANGLES,0,3);
      this.stats={count,calls:visible.length,frame:++this.frames,loaded:this.files.filter(f=>f.buffer).length};
      return cam;
    }
  }
  return {City,camera};
})();
