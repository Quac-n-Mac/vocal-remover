"""Builds VocalRemover-offline.html: one file with the engine and the model embedded.
Run from the repo root after model/inst.onnx and vendor/*.wasm exist. Needs: pip install onnx numpy"""
import base64,gzip,re,os,numpy as np,onnx
from onnx import numpy_helper,helper,TensorProto
# 1. weights to half precision (33 MB instead of 67 MB, 62 dB SNR vs the original)
m=onnx.load('model/inst.onnx');g=m.graph;keep=[];casts=[]
for i in g.initializer:
    a=numpy_helper.to_array(i)
    if a.size>=1024:
        keep.append(numpy_helper.from_array(a.astype(np.float16),i.name+'_h'))
        casts.append(helper.make_node('Cast',[i.name+'_h'],[i.name],to=TensorProto.FLOAT,name='cast_'+i.name))
    else: keep.append(i)
del g.initializer[:];g.initializer.extend(keep)
nodes=list(g.node);del g.node[:];g.node.extend(casts+nodes)
model=m.SerializeToString()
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
 ('emb-model',b(model))])
html=html.replace('</body>',emb+'<script type="module">\n'+js+'\n</script></body>')
html=html.replace('Runs 100% in your browser.','Works fully offline in this single file.')
open('VocalRemover-offline.html','w').write(html)
print(os.path.getsize('VocalRemover-offline.html')/1e6,'MB')
