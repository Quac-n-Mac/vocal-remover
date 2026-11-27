// Adds cross-origin isolation headers (threaded wasm on static hosting) and keeps the engine files cached for instant repeat visits.
const VENDOR='vr-vendor-v1';
const iso=res=>{
  if(res.status===0)return res;
  const h=new Headers(res.headers);
  h.set('Cross-Origin-Embedder-Policy','require-corp');h.set('Cross-Origin-Opener-Policy','same-origin');h.set('Cross-Origin-Resource-Policy','cross-origin');
  return new Response(res.body,{status:res.status,statusText:res.statusText,headers:h});
};
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
  const r=e.request;
  if(r.cache==='only-if-cached'&&r.mode!=='same-origin')return;
  const u=new URL(r.url);
  if(r.method==='GET'&&u.origin===location.origin&&u.pathname.includes('/vendor/')){
    e.respondWith((async()=>{const c=await caches.open(VENDOR);const hit=await c.match(r);if(hit)return hit;
      const res=iso(await fetch(r));if(res.ok)c.put(r,res.clone());return res})().catch(()=>new Response('',{status:504})));
    return;
  }
  e.respondWith(fetch(r).then(iso).catch(err=>{console.error(err);return new Response('',{status:504})}));
});
