#!/usr/bin/env python3
import torch, time, argparse

def bench(size, dtype, iters=100):
    dt = {"fp16": torch.float16}[dtype]
    a = torch.randn(size, size, dtype=dt, device="cuda")
    b = torch.randn(size, size, dtype=dt, device="cuda")
    for _ in range(10): torch.mm(a, b)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters): torch.mm(a, b)
    torch.cuda.synchronize()
    print(f"{size}x{size} {dtype}: {(2*size**3*iters)/(time.perf_counter()-start)/1e9:.1f} GFLOPS")
