import {separate,polish} from './dsp.js';
const $=id=>document.getElementById(id);
// cross-origin isolation for threaded wasm
if('serviceWorker' in navigator && !crossOriginIsolated && location.protocol.startsWith('http')){
  navigator.serviceWorker.register('sw.js').then(r=>{ if(!navigator.serviceWorker.controller) setTimeout(()=>location.reload(),300) }).catch(()=>{});
}
let ort,engine='';const sessions={},ready={};let sink=()=>{};const T0=performance.now();const tm=(l)=>console.log('[t] '+l+' '+Math.round(performance.now()-T0)+' ms');
const MODELS={
  fast:{file:'model/fast.onnx',emb:'emb-model-fast',dimf:2048,stem:'vocals',size:15e6,cache:'vr-fast-v1'},
  quality:{file:'model/inst.onnx',emb:'emb-model',dimf:3072,stem:'inst',size:33.4e6,cache:'vr-model-v2'}};
const GOL=new URLSearchParams(location.search).get('gol')||'all',SMOKE_WASM=new URLSearchParams(location.search).get('smoke')==='1';
const OFF=!!document.getElementById('emb-ort');
const raw=async(id,gz)=>{const t=document.getElementById(id).textContent.trim();const r=await fetch('data:application/octet-stream;base64,'+t);
  return gz?new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer():r.arrayBuffer()};
async function loadEngine(){
  if(ort)return;const setStat=(t,p)=>sink(t,p);tm('engine start');
  if(OFF){
    setStat('Unpacking offline engine...',0.02);
    const mod=async(id,gz)=>URL.createObjectURL(new Blob([await raw(id,gz)],{type:'text/javascript'}));
    const wasm=URL.createObjectURL(new Blob([await raw('emb-wasm',true)],{type:'application/wasm'}));
    const ortUrl=await mod('emb-ort',true),glue=await mod('emb-glue',true);
    ort=await import(ortUrl);
    ort.env.wasm.wasmPaths={mjs:glue,wasm:wasm};
  }else{
    ort=await import('./vendor/ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths=new URL('./vendor/',location.href).href;
  }
  ort.env.wasm.numThreads=crossOriginIsolated?Math.min(navigator.hardwareConcurrency||4,8):1;tm('ort module loaded');
}
async function loadModel(mode){
  if(sessions[mode])return sessions[mode];
  const setStat=(t,p)=>sink(t,p);
  await loadEngine();
  const M=MODELS[mode];let buf;
  if(OFF){setStat('Unpacking model...',0.1);buf=new Uint8Array(await raw(M.emb,false))}
  else{
    const url=M.file;
    try{const c=await caches.open(M.cache);let r=await c.match(url);
      if(!r){const net=await fetch(url);const len=+net.headers.get('content-length')||M.size;
        const rd=net.body.getReader();const parts=[];let got=0;
        for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);got+=value.length;setStat('Downloading model '+Math.round(got/len*100)+'% (first time only)',got/len*0.15)}
        buf=new Uint8Array(got);let o=0;for(const p of parts){buf.set(p,o);o+=p.length}
        await c.put(url,new Response(buf));}
      else buf=new Uint8Array(await r.arrayBuffer());
    }catch(e){const net=await fetch(url);buf=new Uint8Array(await net.arrayBuffer())}
  }
  tm('model bytes ready');setStat('Starting engine...',0.16);
  const tryEp=async ep=>{const s=await ort.InferenceSession.create(buf,{executionProviders:[ep],graphOptimizationLevel:GOL,enableMemPattern:false,enableCpuMemArena:false});tm('session created ('+ep+')');
    if(ep==='wasm'&&!SMOKE_WASM)return s;await s.run({input:new ort.Tensor('float32',new Float32Array(4*M.dimf*256),[1,4,M.dimf,256])});return s};
  if(navigator.gpu){try{sessions[mode]=await tryEp('webgpu');engine='WebGPU';tm('session ready (webgpu)');return sessions[mode]}catch(e){console.warn('webgpu failed',e)}}
  sessions[mode]=await tryEp('wasm');tm('session ready (wasm)');engine='WebAssembly'+(ort.env.wasm.numThreads>1?' ('+ort.env.wasm.numThreads+' threads)':'');
  return sessions[mode];
}
async function decode(file){
  const ab=await file.arrayBuffer();
  const ac=new (window.AudioContext||window.webkitAudioContext)({sampleRate:44100});
  const b=await ac.decodeAudioData(ab);ac.close();
  const L=b.getChannelData(0).slice(),R=(b.numberOfChannels>1?b.getChannelData(1):b.getChannelData(0)).slice();
  return {L,R,sr:b.sampleRate};
}
function wav(L,R,sr){
  const n=L.length,buf=new ArrayBuffer(44+n*4),v=new DataView(buf);
  const w=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i))};
  w(0,'RIFF');v.setUint32(4,36+n*4,true);w(8,'WAVEfmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,2,true);
  v.setUint32(24,sr,true);v.setUint32(28,sr*4,true);v.setUint16(32,4,true);v.setUint16(34,16,true);w(36,'data');v.setUint32(40,n*4,true);
  let o=44;const cl=x=>x>1?32767:x<-1?-32768:Math.round(x*32767);
  for(let i=0;i<n;i++){v.setInt16(o,cl(L[i]),true);v.setInt16(o+2,cl(R[i]),true);o+=4}
  return new Uint8Array(buf);
}
async function lame(){
  const OFF=document.getElementById('emb-lame');
  if(OFF){const r=await fetch('data:application/octet-stream;base64,'+OFF.textContent.trim());
    const u=URL.createObjectURL(new Blob([await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()],{type:'text/javascript'}));return import(u)}
  return import('./vendor/lamejs.js');
}
async function mp3(L,R,sr,kbps=320){
  const {Mp3Encoder}=await lame();const enc=new Mp3Encoder(2,sr,kbps),out=[];
  const cv=a=>{const o=new Int16Array(a.length);for(let i=0;i<a.length;i++){const v=a[i];o[i]=v>1?32767:v<-1?-32768:Math.round(v*32767)}return o};
  const l=cv(L),r=cv(R),B=1152*16;
  for(let i=0;i<l.length;i+=B){const x=enc.encodeBuffer(l.subarray(i,i+B),r.subarray(i,i+B));if(x.length)out.push(new Uint8Array(x));if((i/B)%40==0)await new Promise(q=>setTimeout(q))}
  const e=enc.flush();if(e.length)out.push(new Uint8Array(e));
  return new Blob(out,{type:'audio/mpeg'});
}
const crcT=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
const crc=d=>{let c=~0;for(let i=0;i<d.length;i++)c=crcT[(c^d[i])&255]^(c>>>8);return ~c>>>0};
function zip(files){ // store only
  const enc=new TextEncoder(),parts=[],cd=[];let off=0;
  for(const [name,data] of files){const nm=enc.encode(name),c=crc(data);
    const h=new DataView(new ArrayBuffer(30));h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint32(14,c,true);h.setUint32(18,data.length,true);h.setUint32(22,data.length,true);h.setUint16(26,nm.length,true);
    parts.push(new Uint8Array(h.buffer),nm,data);
    const d=new DataView(new ArrayBuffer(46));d.setUint32(0,0x02014b50,true);d.setUint16(4,20,true);d.setUint16(6,20,true);d.setUint32(16,c,true);d.setUint32(20,data.length,true);d.setUint32(24,data.length,true);d.setUint16(28,nm.length,true);d.setUint32(42,off,true);
    cd.push(new Uint8Array(d.buffer),nm);off+=30+nm.length+data.length}
  const cds=cd.reduce((s,x)=>s+x.length,0),e=new DataView(new ArrayBuffer(22));
  e.setUint32(0,0x06054b50,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,cds,true);e.setUint32(16,off,true);
  return new Blob([...parts,...cd,new Uint8Array(e.buffer)],{type:'application/zip'});
}
function save(blob,name){const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
const fmt=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
let ctx,state=null;
function show(id){for(const i of ['pick','prog','res'])$(i).classList.toggle('hide',i!==id)}
const warmUI=(t,p)=>{$('warm').textContent=t};
function warm(mode){
  if(ready[mode])return ready[mode];
  sink=warmUI;$('warm').textContent='Getting ready in the background...';
  ready[mode]=loadModel(mode).then(r=>{if(sink===warmUI)$('warm').textContent='Ready. Drop a song.';return r}).catch(e=>{delete ready[mode];console.warn(e);$('warm').textContent='Will load when you pick a song.'});
  return ready[mode];
}
async function run(file){
  show('prog');$('fname').textContent=file.name;
  const setStat=(t,p)=>{$('stat').textContent=t;if(p!=null)$('pb').style.width=Math.round(p*100)+'%'};
  try{
    const mode=$('mode').value,M=MODELS[mode];
    sink=setStat;const session=await (ready[mode]||warm(mode).then(()=>loadModel(mode)));sink=setStat;
    setStat('Decoding audio...',0.18);
    const {L,R,sr}=await decode(file);
    const t0=performance.now();
    const out=await separate(L,R,async inp=>{
      const o=await session.run({input:new ort.Tensor('float32',inp,[1,4,M.dimf,256])});
      const d=o.output.data.slice?o.output.data.slice():o.output.data;o.output.dispose&&o.output.dispose();await new Promise(r=>setTimeout(r));return d},
      p=>{const el=(performance.now()-t0)/1000,eta=p>0.02?el/p*(1-p):0;
        setStat('Separating '+Math.round(p*100)+'%'+(eta?' (about '+fmt(eta)+' left)':'')+' using '+engine,0.2+p*0.8)},1,1,M.dimf);
    const rest=[new Float32Array(L.length),new Float32Array(L.length)];
    for(let i=0;i<L.length;i++){rest[0][i]=L[i]-out[0][i];rest[1][i]=R[i]-out[1][i]}
    const V=M.stem==='vocals'?out:rest,inst=M.stem==='vocals'?rest:out;
    let fv=V,fi=inst;
    if($('match').checked){setStat('Matching the original sound...',0.99);await new Promise(r=>setTimeout(r,30));const p=polish([L,R],V,inst,sr);fv=p.voc;fi=p.inst}
    state={name:file.name.replace(/\.[^.]+$/,''),sr,mix:[L,R],inst:fi,voc:fv};
    $('eng').textContent='Done in '+fmt((performance.now()-t0)/1000)+' on '+engine;
    show('res');draw();
  }catch(e){console.error(e);setStat('Something went wrong: '+(e.message||e)+'. Try a different file or browser.',0)}
}
function draw(){
  const c=$('wave'),g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);
  const n=state.mix[0].length,W=c.width,H=c.height,step=Math.floor(n/W);
  const pk=a=>{const o=new Float32Array(W);for(let x=0;x<W;x++){let m=0;for(let i=x*step;i<(x+1)*step;i+=8){const v=Math.abs(a[i]);if(v>m)m=v}o[x]=m}return o};
  const v=pk(state.voc[0]),m=pk(state.inst[0]);let mx=0;for(let x=0;x<W;x++)mx=Math.max(mx,v[x],m[x]);
  for(let x=0;x<W;x++){g.fillStyle='#6ea8ff';g.fillRect(x,H/2-m[x]/mx*H/2,1,m[x]/mx*H/2);g.fillStyle='#ff7ab0';g.fillRect(x,H/2,1,v[x]/mx*H/2)}
}
// playback
let srcs=[],gains=[],startAt=0,offset=0,playing=false,raf=0;
function mkBuf(a){const b=ctx.createBuffer(2,a[0].length,state.sr);b.copyToChannel(a[0],0);b.copyToChannel(a[1],1);return b}
function play(from){
  ctx=ctx||new AudioContext({sampleRate:state.sr});stop();
  const dur=state.mix[0].length/state.sr;offset=Math.min(from,dur-0.05);
  state.bv=state.bv||mkBuf(state.voc);state.bm=state.bm||mkBuf(state.inst);
  gains=[];srcs=[state.bv,state.bm].map((b,i)=>{const s=ctx.createBufferSource(),g=ctx.createGain();g.gain.value=+(i?$('vm'):$('vv')).value;s.buffer=b;s.connect(g).connect(ctx.destination);s.start(0,offset);gains.push(g);return s});
  startAt=ctx.currentTime;playing=true;$('play').textContent='Pause';
  srcs[0].onended=()=>{if(playing&&ctx.currentTime-startAt+offset>=dur-0.1){stop();offset=0;tick()}};
  const loop=()=>{tick();if(playing)raf=requestAnimationFrame(loop)};loop();
}
function stop(){playing=false;cancelAnimationFrame(raf);for(const s of srcs){s.onended=null;try{s.stop()}catch(e){}}srcs=[];$('play').textContent='Play'}
function pos(){return playing?offset+ctx.currentTime-startAt:offset}
function tick(){const dur=state.mix[0].length/state.sr;$('time').textContent=fmt(pos())+' / '+fmt(dur)}
$('play').onclick=()=>{if(playing){offset=pos();stop()}else play(offset)};
$('wave').onclick=e=>{const r=e.target.getBoundingClientRect();const t=(e.clientX-r.left)/r.width*state.mix[0].length/state.sr;playing?play(t):(offset=t,tick())};
$('vv').oninput=()=>gains[0]&&(gains[0].gain.value=+$('vv').value);
$('vm').oninput=()=>gains[1]&&(gains[1].gain.value=+$('vm').value);
const fmtSel=()=>$('fmt').value;
async function enc(a){const mp=fmtSel()==='mp3';return mp?await mp3(a[0],a[1],state.sr):new Blob([wav(a[0],a[1],state.sr)],{type:'audio/wav'})}
const ext=()=>fmtSel()==='mp3'?'mp3':'wav';
const busy=async(btn,fn)=>{const t=btn.textContent;btn.disabled=true;btn.textContent='Encoding...';try{await fn()}finally{btn.disabled=false;btn.textContent=t}};
$('dv').onclick=e=>busy(e.target,async()=>save(await enc(state.voc),state.name+' (vocals).'+ext()));
$('dm').onclick=e=>busy(e.target,async()=>save(await enc(state.inst),state.name+' (music).'+ext()));
$('dall').onclick=e=>busy(e.target,async()=>{const v=new Uint8Array(await (await enc(state.voc)).arrayBuffer()),m=new Uint8Array(await (await enc(state.inst)).arrayBuffer());
  save(zip([[state.name+' (vocals).'+ext(),v],[state.name+' (music).'+ext(),m]]),state.name+' (stems).zip')});
$('again').onclick=()=>{stop();state=null;offset=0;$('pb').style.width='0';show('pick')};
$('mode').onchange=()=>warm($('mode').value);
if(document.readyState==='complete')setTimeout(()=>warm($('mode').value),50);else addEventListener('load',()=>setTimeout(()=>warm($('mode').value),50));
const f=$('file'),d=$('drop');d.onclick=()=>f.click();f.onchange=()=>f.files[0]&&run(f.files[0]);
d.ondragover=e=>{e.preventDefault();d.classList.add('over')};d.ondragleave=()=>d.classList.remove('over');
d.ondrop=e=>{e.preventDefault();d.classList.remove('over');e.dataTransfer.files[0]&&run(e.dataTransfer.files[0])};
