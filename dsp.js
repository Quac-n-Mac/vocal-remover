// STFT / iSTFT and MDX-Net chunked separation. Own implementation.
export const NFFT=6144,HOP=1024,DIMT=256,BINS=NFFT/2+1;
const M=NFFT/3;
const win=new Float64Array(NFFT);for(let i=0;i<NFFT;i++)win[i]=0.5-0.5*Math.cos(2*Math.PI*i/NFFT);
// twiddles
const c2=new Float64Array(M/2),s2=new Float64Array(M/2);
for(let i=0;i<M/2;i++){c2[i]=Math.cos(2*Math.PI*i/M);s2[i]=Math.sin(2*Math.PI*i/M)}
const cN=new Float64Array(NFFT),sN=new Float64Array(NFFT);
for(let i=0;i<NFFT;i++){cN[i]=Math.cos(2*Math.PI*i/NFFT);sN[i]=Math.sin(2*Math.PI*i/NFFT)}
const rev=new Uint16Array(M);{let b=Math.log2(M);for(let i=0;i<M;i++){let r=0;for(let j=0;j<b;j++)if(i&(1<<j))r|=1<<(b-1-j);rev[i]=r}}
function fft2(re,im,sign){ // size M, in place, sign -1 forward, +1 inverse (unnormalised)
  for(let i=0;i<M;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
  for(let len=2;len<=M;len<<=1){const h=len>>1,st=M/len;
    for(let i=0;i<M;i+=len)for(let k=0;k<h;k++){
      const wr=c2[k*st],wi=sign*s2[k*st];
      const a=i+k,b=a+h;const xr=re[b]*wr-im[b]*wi,xi=re[b]*wi+im[b]*wr;
      re[b]=re[a]-xr;im[b]=im[a]-xi;re[a]+=xr;im[a]+=xi}}
}
const ar=[0,1,2].map(()=>new Float64Array(M)),ai=[0,1,2].map(()=>new Float64Array(M));
function fftN(re,im,sign){ // size NFFT in place
  for(let r=0;r<3;r++){for(let n=0;n<M;n++){ar[r][n]=re[3*n+r];ai[r][n]=im[3*n+r]}fft2(ar[r],ai[r],sign)}
  for(let k=0;k<NFFT;k++){let sr=0,si=0;const km=k%M;
    for(let r=0;r<3;r++){const idx=(r*k)%NFFT,wr=cN[idx],wi=sign*sN[idx];
      sr+=ar[r][km]*wr-ai[r][km]*wi;si+=ar[r][km]*wi+ai[r][km]*wr}
    re[k]=sr;im[k]=si}
}
const bre=new Float64Array(NFFT),bim=new Float64Array(NFFT);
// stft of x (length multiple of HOP), centered reflect pad. returns {re,im} Float32Array [BINS*T] bin-major
export function stft(x){
  const n=x.length,T=1+Math.floor(n/HOP),p=NFFT/2;
  const re=new Float32Array(BINS*T),im=new Float32Array(BINS*T);
  const get=i=>{if(i<0)i=-i;if(i>=n)i=2*(n-1)-i;return x[i]};
  for(let t=0;t<T;t++){
    for(let i=0;i<NFFT;i++){bre[i]=get(t*HOP-p+i)*win[i];bim[i]=0}
    fftN(bre,bim,-1);
    for(let f=0;f<BINS;f++){re[f*T+t]=bre[f];im[f*T+t]=bim[f]}}
  return {re,im,T};
}
export function istft(re,im,T,n){
  const p=NFFT/2,len=HOP*(T-1)+NFFT;
  const out=new Float64Array(len),nm=new Float64Array(len);
  for(let t=0;t<T;t++){
    for(let f=0;f<BINS;f++){bre[f]=re[f*T+t];bim[f]=im[f*T+t]}
    bim[0]=0;bim[NFFT/2]=0;
    for(let f=1;f<NFFT/2;f++){bre[NFFT-f]=bre[f];bim[NFFT-f]=-bim[f]}
    fftN(bre,bim,1);
    for(let i=0;i<NFFT;i++){out[t*HOP+i]+=bre[i]/NFFT*win[i];nm[t*HOP+i]+=win[i]*win[i]}}
  const y=new Float32Array(n);
  for(let i=0;i<n;i++){const j=i+p;y[i]=nm[j]>1e-8?out[j]/nm[j]:0}
  return y;
}
export const CHUNK=HOP*(DIMT-1),TRIM=NFFT/2,GEN=CHUNK-2*TRIM;
// runModel(Float32Array[4*DIMF*DIMT]) -> Promise<Float32Array same size>
// returns instrumental (model output) as [L,R]
export async function separate(L,R,runModel,onProgress,overlap=1,comp=1.0,DIMF=3072){
  // overlap=1: no overlap (fast). overlap=2: 50% overlap with smooth cross-fade (cleaner seams, 2x slower)
  const n=L.length,STEP=Math.floor(GEN/overlap);
  const nch=Math.max(1,Math.ceil((n+GEN-STEP)/STEP));
  const tot=(nch-1)*STEP+CHUNK+GEN;
  const mix=[new Float32Array(tot),new Float32Array(tot)];
  mix[0].set(L,TRIM);mix[1].set(R,TRIM);
  const out=[new Float32Array(tot),new Float32Array(tot)],wsum=new Float32Array(tot);
  const w=new Float32Array(GEN);for(let i=0;i<GEN;i++)w[i]=overlap>1?Math.sin(Math.PI*(i+0.5)/GEN)**2:1;
  const prep=c=>{
    const inp=new Float32Array(4*DIMF*DIMT);
    for(let ch=0;ch<2;ch++){
      const {re,im,T}=stft(mix[ch].subarray(c*STEP,c*STEP+CHUNK));
      for(let f=0;f<DIMF;f++)for(let t=0;t<DIMT;t++){
        inp[((ch*2)*DIMF+f)*DIMT+t]=re[f*T+t];inp[((ch*2+1)*DIMF+f)*DIMT+t]=im[f*T+t]}}
    return inp};
  let nextInp=prep(0);
  for(let c=0;c<nch;c++){
    const job=runModel(nextInp);            // model runs in its own thread/worker
    nextInp=c+1<nch?prep(c+1):null;         // meanwhile prepare the next chunk
    const res=await job;
    for(let ch=0;ch<2;ch++){
      const re=new Float32Array(BINS*DIMT),im=new Float32Array(BINS*DIMT);
      for(let f=0;f<DIMF;f++)for(let t=0;t<DIMT;t++){
        re[f*DIMT+t]=res[((ch*2)*DIMF+f)*DIMT+t]*comp;im[f*DIMT+t]=res[((ch*2+1)*DIMF+f)*DIMT+t]*comp}
      const y=istft(re,im,DIMT,CHUNK),o=out[ch],base=c*STEP;
      for(let i=0;i<GEN;i++)o[base+i]+=y[TRIM+i]*w[i]}
    for(let i=0;i<GEN;i++)wsum[c*STEP+i]+=w[i];
    onProgress&&onProgress((c+1)/nch);
  }
  const r=[new Float32Array(n),new Float32Array(n)];
  for(let i=0;i<n;i++){const d=wsum[i]>1e-6?wsum[i]:1;r[0][i]=out[0][i]/d;r[1][i]=out[1][i]/d}
  return r;
}

// ---- post-processing: make the music stem sound like the original ----
// restoreHighs: the model's vocal estimate is low-passed so everything above the cutoff stays exactly as in the original.
// matchLoud: scale the music stem so its level equals the original song's level (gain capped at +6 dB, never clips).
export function firLowpass(fc,sr,taps=127){
  const h=new Float64Array(taps),m=(taps-1)/2;let s=0;
  for(let i=0;i<taps;i++){const k=i-m,x=2*fc/sr*k;const sinc=k===0?2*fc/sr:Math.sin(Math.PI*x)/(Math.PI*k);
    h[i]=sinc*(0.42-0.5*Math.cos(2*Math.PI*i/(taps-1))+0.08*Math.cos(4*Math.PI*i/(taps-1)));s+=h[i]}
  for(let i=0;i<taps;i++)h[i]/=s;return h;
}
function conv(x,h){const n=x.length,t=h.length,m=(t-1)/2,y=new Float32Array(n);
  for(let i=0;i<n;i++){let a=0;const lo=Math.max(0,i+m-n+1),hi=Math.min(t,i+m+1);for(let k=lo;k<hi;k++)a+=h[k]*x[i+m-k];y[i]=a}return y}
export function polish(mix,voc,inst,sr,{restoreHighs=true,matchLoud=true}={}){
  let outVoc=voc,outInst=inst,gain=1;
  if(restoreHighs){const h=firLowpass(15000,sr);
    outVoc=[0,1].map(c=>conv(voc[c],h));
    outInst=[0,1].map(c=>{const o=new Float32Array(mix[c].length),v=outVoc[c];for(let i=0;i<o.length;i++)o[i]=mix[c][i]-v[i];return o})}
  if(matchLoud){
    const rms=a=>{let s=0,n=0;for(const ch of a)for(let i=0;i<ch.length;i+=3){s+=ch[i]*ch[i];n++}return Math.sqrt(s/n)};
    let pk=0;for(const ch of outInst)for(let i=0;i<ch.length;i++){const v=Math.abs(ch[i]);if(v>pk)pk=v}
    gain=Math.min(2,rms(mix)/Math.max(rms(outInst),1e-9),pk>0?0.98/pk:1);gain=Math.max(gain,1);
    if(gain>1.0001){const h=firLowpass(15000,sr);  // boost only below the cutoff so the restored highs stay exactly original
      outInst=outInst.map(ch=>{const lp=conv(ch,h),o=new Float32Array(ch.length);for(let i=0;i<o.length;i++)o[i]=lp[i]*gain+(ch[i]-lp[i]);return o})}}
  return {voc:outVoc,inst:outInst,gain};
}
