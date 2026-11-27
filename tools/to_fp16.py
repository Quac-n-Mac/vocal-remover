"""Halves the model download: float32 weights -> float16 stored, cast back to float32 at load (62 to 70 dB match with the original)."""
import sys,numpy as np,onnx
from onnx import numpy_helper,helper,TensorProto
m=onnx.load(sys.argv[1]);g=m.graph;keep=[];casts=[]
for i in g.initializer:
    a=numpy_helper.to_array(i)
    if a.size>=1024:
        keep.append(numpy_helper.from_array(a.astype(np.float16),i.name+'_h'))
        casts.append(helper.make_node('Cast',[i.name+'_h'],[i.name],to=TensorProto.FLOAT,name='cast_'+i.name))
    else: keep.append(i)
del g.initializer[:];g.initializer.extend(keep)
nodes=list(g.node);del g.node[:];g.node.extend(casts+nodes)
onnx.save(m,sys.argv[2])
