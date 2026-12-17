// Voxel face lighting, air, guiding lights and an optical glow pass.
// Everything uses Z up and native voxel units. RGB colours are authored in sRGB.
window.ChimeLens = (() => {
  "use strict";
  const head = `#version 300 es
precision highp float;
precision highp int;
`;
  const uniforms = `
uniform vec3 eye, east, north, up;
uniform vec2 film;
uniform float tide, time;
const vec3 SUN = vec3(-0.536,-0.447,0.716);
vec4 project(vec3 p) {
  vec3 q=p-eye;
  float z=dot(q,north);
  return vec4(vec2(dot(q,east),dot(q,up))/film, z*1.000012-.52, z);
}
vec3 air(vec3 ray) {
  float t=clamp(ray.z*.99+.13,0.,1.);
  float upper=smoothstep(-.27,.65,ray.z);
  vec3 day=mix(vec3(1.,.929,.781),vec3(.36,.738,.93),pow(t,.59));
  vec3 eve=mix(vec3(.998,.64,.427),vec3(.235,.312,.56),upper);
  vec3 late=mix(vec3(.275,.337,.496),vec3(.043,.069,.19),upper);
  vec3 sky=mix(mix(day,eve,smoothstep(0.,.58,tide)),late,smoothstep(.58,1.,tide));
  float f=clamp(dot(SUN,ray),.0,1.);
  return sky+vec3(1.,.64,.25)*pow(f,10.)*.26*(1.-tide);
}
`;
  const vs = head + uniforms + `
layout(location=0) in uvec2 words;
uniform sampler2D palette;
uniform vec4 tile;
uniform vec3 hub,axis;
uniform vec2 rotor;
uniform int moving;
out vec3 tint;
out float bloom,shade;
out vec3 world;
flat out int material;

vec3 turn(vec3 v) {
  return v*rotor.x + cross(axis,v)*rotor.y + axis*dot(axis,v)*(1.-rotor.x);
}
void main(){
  uint a=words.x, b=words.y;
  int face=int((a>>21u)&7u), d=face>>1, u=(d+1)%3, v=(d+2)%3;
  int corner=gl_VertexID ^ (1-(face & 1));
  vec3 p=vec3(a&127u,(a>>7u)&127u,(a>>14u)&127u);
  p[d]+=float(face&1);
  p[u]+=float(corner&1)*float(1u+((a>>24u)&127u));
  p[v]+=float(corner>>1)*float(1u+(b&127u));
  vec3 n=vec3(0); n[d]=float(2*(face&1)-1);
  world=p*tile.w+tile.xyz;
  if (moving!=0){world=hub+turn(world-hub); n=turn(n);}
  gl_Position=project(world);
  int code=int((b>>7u)&4095u);
  material=code&255;
  vec3 paint=texelFetch(palette,ivec2(material,code>>8),0).rgb;
  float ao=float((b>>uint(19+corner*2))&3u);
  shade=1.-ao*.113;
  float exposure=float(b>>30u)/3.;
  float amber=float((b>>27u)&7u)/7.;
  float sun=float(a>>31u);
  float lambert=max(dot(n,SUN),0.);
  float energy=sun*lambert;
  float ambient=(.54+.23*exposure+.17*n.z+.071*n.x-.046*n.y);
  vec3 shadeDay=vec3(.75,.824,1.)*ambient+vec3(1.12,.917,.622)*energy;
  vec3 shadeBlue=vec3(.146,.221,.464)*ambient+vec3(.154,.25,.527)*energy;
  vec3 l=mix(shadeDay,shadeBlue,tide);
  l+=vec3(1.5,.693,.196)*pow(amber,1.85)*(.52+1.4*tide)*(.88+.12*n.z);
  l+=vec3(.55,.176,.09)*energy*sin(tide*3.14159);
  tint=paint*sqrt(l+.044)+vec3(.028,.023,.04);
  bloom=0.;
  if(material>=128 && material<=132){
    float k=float(material-128)*.25;
    tint=mix(vec3(1.,.526,.147),vec3(1.,1.,.82),sqrt(k))+vec3(.14,.085,.01);
    bloom=.32+.68*k;
    shade=1.;
  } else if(material>=170 && material<=185){
    tint+=vec3(.032,.115,.061)*(.67+.33*exposure)*(1.-.53*tide);
  }
}
`;

  const fs=head+uniforms+`
in vec3 tint;
in float shade,bloom;
in vec3 world;
flat in int material;
out vec4 pixel;
float hash(vec2 p) { return fract(52.982*fract(dot(p,vec2(.06711056,.00583715)))); }
void main(){
  vec3 q=world-eye;
  float s=length(q);
  vec3 ray=q/max(s,.001);
  vec3 rgb=tint*shade;
  if(material>=190 && material<200){
    vec2 st=world.xy*.092;
    float w=sin(st.x+sin(st.y+time*.51)*2.5+time*.71)*sin(st.y*2.4+time*.6);
    rgb+=vec3(.058,.153,.154)+vec3(.48,.39,.27)*smoothstep(.76,1.,w);
  }
  vec3 haze=mix(air(ray),vec3(.502,.673,.795),.36*(1.-tide));
  float fog=mix(.000078,.000282,smoothstep(.44,.66,film.y));
  float t=1.-exp(-fog*max(s-38.,.0));
  t*=1.-.52*bloom;
  rgb=mix(rgb,haze,t*.89);
  rgb+=vec3(.012)*(hash(gl_FragCoord.xy)-.5);
  pixel=vec4(rgb,bloom*(1.-t));
}
`;
  const full=head+`
out vec2 uv;
void main(){
  uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=vec4(uv*2.-1.,1.,1.);
}`;
  const sky=head+uniforms+`
in vec2 uv;
out vec4 pixel;
float hash(vec2 id){
  vec3 p=fract(vec3(id.xyx)*vec3(.1031,.1030,.0973));
  p+=dot(p,p.yzx+33.33);
  return fract((p.x+p.y)*p.z);
}
float haze(vec2 p) {
  vec2 i=floor(p), f=fract(p);
  f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
void main(){
  vec2 s=(uv*2.-1.)*film;
  vec3 ray=normalize(north+s.x*east+s.y*up);
  vec3 a=air(ray);
  vec2 uvw=ray.xy/max(ray.z+.035,.027);
  vec2 p=uvw*vec2(1.9,3.8)+vec2(.005*time,0.);
  float w=haze(p)*.64+haze(p*2.6)*.25+haze(p*6.)*.11;
  float cloud=smoothstep(.53,.72,w)*smoothstep(.01,.28,ray.z);
  a=mix(a,mix(vec3(1.,.977,.883),vec3(.257,.283,.456),tide),cloud*(.68-.41*tide));
  vec2 star=vec2(atan(ray.y,ray.x),asin(ray.z))*123.;
  float k=hash(floor(star));
  float r=length(fract(star)-.5);
  float twinkle=clamp(.71+.4*cos(k*1927.+time),.0,1.);
  a+=vec3(.98,.95,.847)*smoothstep(.46,1.,tide)*step(.982,k)*(1.-smoothstep(.02,.28,r))*twinkle*smoothstep(-.07,.33,ray.z);
  float sun=distance(ray,SUN);
  float moon=distance(ray,normalize(vec3(.512,.863,.438)));
  a+=vec3(1.,.85,.612)*(.74*(1.-smoothstep(.04,.046,sun))+.29*exp(-sun*9.))*(1.-tide);
  a+=vec3(.877,.974,1.)*(.81*(1.-smoothstep(.053,.055,moon))+.16*exp(-moon*6.))*tide;
  pixel=vec4(a,0.);
}`;

  const mote=head+uniforms+`
layout(location=0) in vec4 seed;
layout(location=1) in vec4 color;
out vec4 tint;
uniform float focal;
void main(){
  gl_Position=project(seed.xyz);
  gl_PointSize=clamp(focal*seed.w/max(.2,gl_Position.w),1.,66.);
  tint=color;
}`;
  const glow=head+`
in vec4 tint;
out vec4 pixel;
void main(){
  vec2 q=abs(gl_PointCoord-.5)*2.;
  float r=length(q),e=q.x+q.y;
  float f=max(1.-smoothstep(.16,.63,e),.48*exp(-r*r*4.1));
  pixel=vec4(tint.rgb*f*tint.a,f*tint.a);
}`;
  const blur=head+`
in vec2 uv;
uniform sampler2D image;
uniform vec2 stride;
out vec4 pixel;
void main(){
  float b=texture(image,uv).a*.21;
  for(int j=1;j<5;j++){
    float k=float(j);
    float w=exp(-k*k*.135)*.213;
    b+=(texture(image,uv+stride*k).a+texture(image,uv-stride*k).a)*w;
  }
  pixel=vec4(b);
}
`;
  const finish=head+`
in vec2 uv;
uniform sampler2D image,halo;
uniform float tide;
out vec4 pixel;
void main(){
  vec2 offset=uv-.5;
  float v=dot(offset,offset);
  float l=texture(halo,uv).a;
  vec3 c=texture(image,uv).rgb;
  c+=vec3(1.,.55,.214)*(.47+.98*tide)*l*(1.-c*.64);
  c=(c-.48)*1.046+.483;
  c*=1.032-.27*v;
  pixel=vec4(c,1.);
}
`;
  function link(gl,vertex,fragment) {
    const program=gl.createProgram();
    function attach(kind,src){
      const s=gl.createShader(kind);gl.shaderSource(s,src);gl.compileShader(s);
      if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(program,s);gl.deleteShader(s);
    }
    attach(gl.VERTEX_SHADER,vertex);attach(gl.FRAGMENT_SHADER,fragment);gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));
    const u={program};
    for(let i=0;i<gl.getProgramParameter(program,gl.ACTIVE_UNIFORMS);i++){
      const key=gl.getActiveUniform(program,i).name;
      u[key]=gl.getUniformLocation(program,key);
    }
    return u;
  }
  return gl=>({scene:link(gl,vs,fs),sky:link(gl,full,sky),motes:link(gl,mote,glow),
    blur:link(gl,full,blur),finish:link(gl,full,finish)});
})();
