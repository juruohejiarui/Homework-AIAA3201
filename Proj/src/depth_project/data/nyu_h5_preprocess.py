"""NYU toolbox projection and its original C++ cross-bilateral depth filling."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from depth_project.data.nyu_projection import project_depth
from depth_project.paths import PROJECT


@lru_cache(maxsize=2)
def load_cbf(toolbox):
    toolbox=Path(toolbox)
    with zipfile.ZipFile(toolbox) as archive:
        sources={name:archive.read(name) for name in ('cbf.cpp','cbf.h')}
    signature=hashlib.sha256(b''.join(sources.values())+b'quiet-wrapper-v1').hexdigest()
    build=PROJECT/'.runtime/nyu_cbf'/signature[:16]
    build.mkdir(parents=True,exist_ok=True)
    library=build/'libnyu_cbf.so'
    if not library.exists():
        for name,data in sources.items():
            if name=='cbf.cpp':data=data.replace(b'#define PI',b'#define printf(...) ((void)0)\n#define PI')
            (build/name).write_bytes(data)
        wrapper=build/'wrapper.cpp'
        wrapper.write_text('#include "cbf.h"\nextern "C" void nyu_cbf(int h,int w,unsigned char*d,unsigned char*i,bool*m,unsigned char*r){double s[]={12,5,8};double t[]={.2,.08,.02};cbf::cbf(h,w,d,i,m,r,3,s,t);}\n')
        temporary=build/'libnyu_cbf.part.so'
        subprocess.run(['g++','-O3','-shared','-fPIC',str(build/'cbf.cpp'),str(wrapper),'-o',str(temporary)],check=True)
        temporary.replace(library)
    lib=ctypes.CDLL(str(library))
    ptr=ctypes.c_void_p
    lib.nyu_cbf.argtypes=[ctypes.c_int,ctypes.c_int,ptr,ptr,ptr,ptr]
    lib.nyu_cbf.restype=None
    return lib


def fill_cross_bilateral(rgb,depth,toolbox):
    noise=(depth==0)|(depth==10)
    if noise.all():return np.zeros_like(depth,dtype=np.float32)
    maximum=float(depth[~noise].max())
    values=np.asfortranarray(np.clip(np.floor(np.minimum(depth/maximum,1)*255+.5),0,255).astype(np.uint8))
    weights=np.array([.2989360212937754,.5870430744511213,.1140209042551033])
    gray=np.asfortranarray(np.clip(np.floor(rgb.astype(float)@weights+.5),0,255).astype(np.uint8))
    mask=np.asfortranarray(noise)
    output=np.empty_like(values,order='F')
    lib=load_cbf(str(toolbox))
    lib.nyu_cbf(*depth.shape,values.ctypes.data,gray.ctypes.data,mask.ctypes.data,output.ctypes.data)
    return (output.astype(np.float64)/255*maximum).astype(np.float32)


def preprocess(raw_depth,rgb,toolbox,return_sensor_mask=False):
    # The toolbox normalizes depth by its maximum before uint8 quantization.
    # Preserve double precision through that step; casting early can move an
    # occasional pixel into an adjacent 8-bit bin and change its filled value.
    depth,color=project_depth(raw_depth,rgb,output_dtype=np.float64)
    filled=fill_cross_bilateral(color,depth.astype(np.float64),toolbox)
    return (color,filled,(depth>0)&(depth<10)) if return_sensor_mask else (color,filled)
