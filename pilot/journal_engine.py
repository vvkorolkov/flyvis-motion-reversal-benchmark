"""CPU evaluator for the released full FlyVis 000 network; input is retinal luminance.

The C loop evaluates each original edge in source-file order within target. It
uses the checkpoint's full graph, bias, synaptic weight and clipped time constant.
Each lane is an independent movie. No fitting, device emulation or stimulus reduction
is used. Requires FlyVis 1.2.0, NumPy, and a C99 compiler supporting OpenMP.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np

SHA = "d0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f"
PHASES = (0.137,0.419)
CELLS = ("T4b","T5b","T4a","T5a")
MU = 11/32
SOURCE = r"""
#include <stddef.h>
#include <omp.h>
#include <math.h>
#include <string.h>
void steps(int nodes,int batch,int nsteps,int held,int threads,
           int *offset,int *src,float *weight,float *bias,float *tau,int *input_col,
           int columns,float *movie,float dt,float *x,float *pos,
           int *roi,int members,float *readout){
    const int stride=nodes*batch;
    #pragma omp parallel num_threads(threads)
    {
        for(int t=0; t<nsteps; t++){
            #pragma omp for schedule(static)
            for(int n=0;n<nodes;n++){
                #pragma omp simd
                for(int k=0;k<batch;k++) pos[n*batch+k]=fmaxf(0,x[n*batch+k]);
            }
            #pragma omp for schedule(static)
            for(int n=0;n<nodes;n++){
                float accum[batch];
                for(int k=0;k<batch;k++)accum[k]=0;
                for(int j=offset[n];j<offset[n+1];j++){
                    const float *s=pos+src[j]*batch;
                    #pragma omp simd
                    for(int k=0;k<batch;k++)accum[k]+=s[k]*weight[j];
                }
                int c=input_col[n];
                const float inv=1.0f/fmaxf(tau[n],dt);
                #pragma omp simd
                for(int k=0;k<batch;k++){
                    int index=n*batch+k;
                    float external=c<0?0.0f:movie[((t/held)*columns+c)*batch+k];
                    float vel=inv*(((-x[index]+bias[n])+accum[k])+external);
                    x[index]=x[index]+dt*vel;
                }
            }
            if(readout){
                #pragma omp single
                for(int c=0;c<4;c++)for(int k=0;k<batch;k++){
                    double sum=0;
                    for(int i=0;i<members;i++)sum+=(double)x[roi[c*members+i]*batch+k];
                    readout[(t*4+c)*batch+k]=(float)(sum/members);
                }
            }
        }
    }
}
"""

def native():
    tmp=tempfile.TemporaryDirectory(prefix="flyvis-cpu-")
    src=Path(tmp.name)/"engine.c"
    lib=src.with_suffix(".so")
    src.write_text(SOURCE)
    subprocess.run([os.environ.get("CC","cc"),"-std=c99","-O3","-march=native",
                    "-ffp-contract=off","-fopenmp","-shared","-fPIC",str(src),"-lm",
                    "-o",str(lib)],check=True)
    function=ctypes.CDLL(str(lib)).steps
    cint=ctypes.c_int
    ptr=ctypes.c_void_p
    function.argtypes=([cint]*5+[ptr]*6+[cint,ptr,ctypes.c_float,ptr,ptr,ptr,cint,ptr])
    function.restype=None
    return tmp,function


class FullNetwork:
    def __init__(self, threads=4):
        import torch
        from flyvis.network import NetworkView
        from importlib.metadata import version
        if version("flyvis")!="1.2.0":raise RuntimeError("expected FlyVis 1.2.0")
        torch.set_num_threads(1)
        view=NetworkView("flow/0000/000")
        if hashlib.sha256(Path(view.get_checkpoint()).read_bytes()).hexdigest()!=SHA:
            raise ValueError("unexpected checkpoint")
        with torch.inference_mode():
            net=view.init_network(checkpoint="best")
            net.eval();net.clamp()
            if not isinstance(net.dynamics.activation,torch.nn.ReLU):
                raise ValueError("unsupported synaptic activation")
            p=net._param_api()
            self.bias=np.ascontiguousarray(p.nodes.bias.detach().cpu().numpy(),dtype=np.float32)
            self.tau=np.ascontiguousarray(p.nodes.time_const.detach().cpu().numpy(),dtype=np.float32)
            w=p.edges.weight.detach().cpu().numpy()
            n=net.connectome.nodes
            src=net.connectome.edges.source_index[:].astype(np.int32)
            dst=net.connectome.edges.target_index[:].astype(np.int32)
            order=np.argsort(dst,kind="stable")
            self.offset=np.asarray(np.r_[0,np.bincount(dst,minlength=len(self.bias)).cumsum()],np.int32)
            self.source=np.ascontiguousarray(src[order]);self.weight=np.ascontiguousarray(w[order],dtype=np.float32)
            phot=np.asarray(net.stimulus.input_index)
            u,v=n.u[:].astype(int),n.v[:].astype(int)
            types=n.type[:].astype(str)
            self.cols=np.unique(v[phot])
            self.input=np.full(len(u),-1,dtype=np.int32)
            self.input[phot]=np.searchsorted(self.cols,v[phot])
            radius=np.maximum.reduce([abs(u),abs(v),abs(u+v)])
            self.roi=np.array([np.flatnonzero((types==c)&(radius<=5)) for c in CELLS],dtype=np.int32)
        if self.roi.shape!=(4,91) or len(self.bias)!=45669:raise ValueError("unexpected graph")
        self.threads=threads; self.temp,self.fn=native();self.initial={}

    def _advance(self, state, movie, dt, held, capture):
        # Incoming array: time, horizontal column, condition. Float32 once at the boundary.
        movie=np.ascontiguousarray(movie,dtype=np.float32)
        frames,cols,batch=movie.shape
        if cols!=len(self.cols) or state.shape!=(len(self.bias),batch):raise ValueError("shape")
        scratch=np.empty_like(state); n=frames*held
        out=np.empty((n,4,batch),np.float32) if capture else None
        ptr=lambda v:v.ctypes.data
        self.fn(len(state),batch,n,held,self.threads,ptr(self.offset),ptr(self.source),
                ptr(self.weight),ptr(self.bias),ptr(self.tau),ptr(self.input),cols,ptr(movie),
                dt,ptr(state),ptr(scratch),ptr(self.roi),self.roi.shape[1],ptr(out) if capture else None)
        return out

    def run(self,movies,dt=.01,display_hz=50,adapt=136):
        """movies[condition,display-frame,column] includes condition adaptation prefix.
        Returns per-display-frame signed-subtype activities [condition,time,subtype]."""
        held=round(1/(dt*display_hz))
        if held<1 or abs(held*dt*display_hz-1)>1e-10:raise ValueError("incommensurate clocks")
        if dt not in self.initial:
            state=self.bias[:,None].copy()
            gray=np.full((round(1/dt),len(self.cols),1),.5,np.float32)
            self._advance(state,gray,dt,1,False)
            self.initial[dt]=state
        batch=len(movies)
        state=np.repeat(self.initial[dt],batch,axis=1)
        mov=np.asarray(movies).transpose(1,2,0)
        traces=self._advance(state,mov,dt,held,True)
        if not np.isfinite(traces).all():raise FloatingPointError("nonfinite cell trace")
        return traces[adapt*held:].reshape(-1,held,4,batch).mean(axis=1).transpose(2,0,1)


def grating(cols,freq,gain,phase,direction,display_hz=50,wavelength=12,
            adapt=136,scored=272,amplitude=.37):
    n=np.arange(-adapt,scored)
    theta=2*np.pi*(cols[None,:]/wavelength-direction*(freq*n[:,None]/display_hz+phase))
    return (.5+amplitude*np.asarray(gain)[n%len(gain),None]*np.cos(theta)).astype(np.float32)


def odd_measurement(traces):
    """Two phases, each presented right then left; return phase-specific D and raw cells."""
    cells=traces.mean(axis=1,dtype=np.float64).reshape(2,2,4)
    raw=(cells[:,:,0]+cells[:,:,1]-cells[:,:,2]-cells[:,:,3])/2
    return (raw[:,0]-raw[:,1])/2,cells
