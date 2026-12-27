import ctypes
import math
from pathlib import Path
import numpy as np
import torch

DEVICE = torch.device('cuda')
lib = ctypes.CDLL(str(Path(__file__).resolve().with_name('libstencil.so')))
lib.run_stencil.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
lib.run_stencil.restype = ctypes.c_int

def to_cuda(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)

def diffuse(cur, steps, dt):
    if steps == 0:
        return cur
    scratch = torch.empty_like(cur)
    H, W = cur.shape
    stream = torch.cuda.current_stream(cur.device).cuda_stream
    err = lib.run_stencil(cur.data_ptr(),scratch.data_ptr(),H,W,steps,dt,stream)
    if err != 0:
        raise RuntimeError(f'CUDA stencil launch failed: {err}')
    return scratch if steps % 2 else cur

@torch.inference_mode()
def solve(P,M,grid,coords,steps,dt):
    p=to_cuda(P); m=to_cuda(M); cur=to_cuda(grid); xy=to_cuda(coords)
    scores=(p @ m) @ p.T
    scores /= math.sqrt(p.shape[1])
    scores=torch.softmax(scores,dim=1)
    U=scores @ p
    energy=(U*U).sum(dim=1)
    indices=xy[:,0]*cur.shape[1]+xy[:,1]
    cur.view(-1).index_add_(0,indices,energy)
    cur = diffuse(cur, steps, dt)
    return cur.cpu().numpy(), energy.cpu().numpy()
