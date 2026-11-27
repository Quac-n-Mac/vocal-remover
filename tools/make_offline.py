"""Builds VocalRemover-offline.html: one file with the engine and the model embedded.
Run from the repo root after model/inst.onnx and vendor/*.wasm exist. """
import base64,gzip,re,os
model=open('model/inst.onnx','rb').read()  # already half precision (tools/to_fp16.py)
# 2. single html
b=lambda d:base64.b64encode(d).decode()
gz=lambda d:b(gzip.compress(d,9))
rd=lambda p:open(p,'rb').read()
html=open('index.html').read()
js=open('dsp.js').read().replace('export ','')+'\n'+re.sub(r"import \{separate\} from './dsp.js';\n",'',open('app.js').read())
html=html.replace('<script type="module" src="app.js"></script>','')
emb=''.join('<script id="%s" type="text/plain">%s</script>\n'%(i,v) for i,v in [
 ('emb-ort',gz(rd('vendor/ort.webgpu.min.mjs'))),
 ('emb-glue',gz(rd('vendor/ort-wasm-simd-threaded.asyncify.mjs'))),
 ('emb-wasm',gz(rd('vendor/ort-wasm-simd-threaded.asyncify.wasm'))),
 ('emb-lame',gz(rd('vendor/lamejs.js'))),
 ('emb-model-fast',b(open('model/fast.onnx','rb').read())),
 ('emb-model',b(model))])
html=html.replace('</body>',emb+'<script type="module">\n'+js+'\n</script></body>')
html=html.replace('Runs 100% in your browser.','Works fully offline in this single file.')
open('VocalRemover-offline.html','w').write(html)
print(os.path.getsize('VocalRemover-offline.html')/1e6,'MB')
