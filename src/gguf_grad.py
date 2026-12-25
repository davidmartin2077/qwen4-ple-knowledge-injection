"""Read-only GGUF weights for short-prompt Qwen4-35B-A3B experiments.
Packed CUDA expert gather; gradients propagate only to floating inputs.
"""
import ctypes as ct
import os, math
from pathlib import Path
import torch
import numpy as np
from src.server_patcher import SOURCE, EXE
from src.ple_hash import inspect_gguf
from src.iq4_nl import unpack_rows

# GGML K formats, 256 elements per block. One CUDA thread per element.
kernel=r"""
__device__ float fp16(const unsigned char* p) {
    unsigned short v=*(const unsigned short*)p;
    float x;
    asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(v));
    return x;
}
extern "C" __global__ void gather(const unsigned char *src, const long long *idx,
                                  float *out, int type) {
    int i=threadIdx.x;
    int block=idx[blockIdx.y]*4096+blockIdx.x;
    const unsigned char *p=src+block*(type==12?144:type==13?176:210);
    float val;
    if(type==14){
        int half=i/128, j=i%32, k=(i%128)/32;
        int lo=(p[half*64+(k%2)*32+j]>>(4*(k/2)))&15;
        int hi=(p[128+half*32+j]>>(2*k))&3;
        val=fp16(p+208)*(float)((const signed char*)p)[192+i/16]*(lo+hi*16-32);
    } else {
        int g=i/32, j=i%32;
        const unsigned char *s=p+4;
        int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int bias=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        int q=(p[(type==12?16:48)+(g/2)*32+j]>>(4*(g%2)))&15;
        if(type==13) q+=((p[16+j]>>g)&1)*16;
        val=fp16(p)*scale*q-fp16(p+2)*bias;
    }
    out[(blockIdx.y*4096+blockIdx.x)*256+i]=val;
}
"""
P=ct.c_void_p
def check(code):
    if code: raise RuntimeError(f'CUDA code {code}')

class Gather:
    def __init__(self):
        torch.empty(1,device='cuda')
        self.dll=os.add_dll_directory(str(Path(torch.__file__).parent/'lib'))
        nv=ct.CDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        self.driver=d=ct.WinDLL('nvcuda.dll')
        prog=P()
        check(nv.nvrtcCreateProgram(ct.byref(prog),kernel.encode(),b'gather.cu',0,None,None))
        opts=(ct.c_char_p*1)(b'--gpu-architecture=compute_89')
        rc=nv.nvrtcCompileProgram(prog,1,opts)
        size=ct.c_size_t()
        if rc:
            nv.nvrtcGetProgramLogSize(prog,ct.byref(size))
            buf=ct.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(prog,buf)
            raise RuntimeError(buf.value)
        check(nv.nvrtcGetPTXSize(prog,ct.byref(size)))
        buf=ct.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(prog,buf))
        nv.nvrtcDestroyProgram(ct.byref(prog))
        self.module=P()
        self.func=P()
        check(d.cuModuleLoadData(ct.byref(self.module),buf))
        check(d.cuModuleGetFunction(ct.byref(self.func),self.module,b'gather'))

    def __call__(self,w,idx,ty):
        assert idx.is_contiguous() and idx.dtype==torch.long and idx.is_cuda
        assert w.is_cuda and w.dtype==torch.uint8 and w.numel()==256*4096*BLOCK[ty]
        out=torch.empty((idx.numel(),512*2048),device='cuda',dtype=torch.float32)
        args=[P(a.data_ptr()) for a in [w,idx,out]]+[ct.c_int(ty)]
        pointers=(P*4)(*[ct.addressof(x) for x in args])
        check(self.driver.cuLaunchKernel(self.func,4096,idx.numel(),1,256,1,1,0,
              P(torch.cuda.current_stream().cuda_stream),pointers,None))
        return out

BLOCK={12:144,13:176,14:210}
class Expert(torch.autograd.Function):
    @staticmethod
    def f(x,ids,info,transpose):
        gather,w,ty,dim=info
        y=[]
        for xs,ix in zip(x.split(48),ids.split(48)):
            mat=gather(w,ix,ty).view(len(ix),-1,dim)
            if transpose: mat=mat.transpose(1,2)
            y.append(torch.bmm(mat,xs.unsqueeze(-1)).squeeze(-1))
            del mat
        return torch.cat(y)
    @staticmethod
    def forward(ctx,x,ids,info):
        ctx.info=info
        ctx.save_for_backward(ids)
        return Expert.f(x,ids,info,False)
    @staticmethod
    def backward(ctx,grad):
        return Expert.f(grad,ctx.saved_tensors[0],ctx.info,True),None,None

class Weights:
    def __init__(self):
        a,b=sorted(SOURCE.glob('*.gguf'))
        self.meta,self.tensors,offset=inspect_gguf(a)
        assert inspect_gguf(b)[1]=={'per_layer_token_embd.weight':([128,160003584],20,0)}
        self.ple=np.memmap(b,mode='r',offset=inspect_gguf(b)[2],dtype='u1').reshape(-1,72)
        self.raw=np.memmap(a,mode='r',offset=offset,dtype='u1')
        self.dll=os.add_dll_directory(str(EXE.parent))
        self.lib=ct.CDLL(str(EXE.parent/'ggml-base.dll'))
        self.gather=Gather()
        self.cache={}
    def decode(self,ty,offset,n):
        if ty in (0,1,30):
            a=np.frombuffer(self.raw,offset=offset,count=n,dtype={0:'<f4',1:'<f2',30:'<u2'}[ty])
            if ty==30:return (a.astype('u4')<<16).view('f4')
            return a.astype('f4')
        name={8:'q8_0',12:'q4_K',13:'q5_K',14:'q6_K'}[ty]
        out=np.empty(n,'f4')
        getattr(self.lib,'dequantize_row_'+name)(P(self.raw.ctypes.data+offset),P(out.ctypes.data),ct.c_int64(n))
        return out
    def get(self,key):
        if key in self.cache:return self.cache[key]
        shape,ty,off=self.tensors[key]
        n=math.prod(shape)
        if 'exps.' in key:
            assert shape in ([2048,512,256],[512,2048,256])
            raw=self.raw[off:off+n//256*BLOCK[ty]]
            v=(self.gather,torch.from_numpy(raw.copy()).cuda(),ty,shape[0])
        else:
            data=self.decode(ty,off,n)
            v=torch.from_numpy(data).reshape(*reversed(shape)).to(device='cuda',dtype=torch.float16 if n>1000000 else torch.float32)
        self.cache[key]=v
        return v
    def check(self):
        for ty in BLOCK:
            key=next(k for k,v in self.tensors.items() if 'exps.' in k and v[1]==ty)
            op,w,_,_=self.get(key)
            test=op(w,torch.tensor([7],device='cuda'),ty).cpu().numpy().ravel()
            ref=self.decode(ty,self.tensors[key][2]+7*4096*BLOCK[ty],2**20)
            np.testing.assert_allclose(test,ref,rtol=1e-6,atol=1e-7)
            print('verified',key,ty,flush=True)
    def embed(self,ids):
        shape,t,off=self.tensors['token_embd.weight']
        assert t==20 and shape==[2048,248320]
        rows=np.ndarray((248320,1152),'u1',self.raw,off)[ids]
        return torch.from_numpy(unpack_rows(rows.tobytes())).reshape(-1,2048).cuda()

