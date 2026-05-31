

In this article, I will introduce you to how to use shared memory on the GPU using CUDA. Before reading this article, please take a look at the [Memory Types in GPU](https://github.com/CisMine/Parallel-Computing-Cuda-C/tree/main/Chapter06)

<p align="center">
 <h1 align="center">  Shared memory </h1>
</p>


<p align="center">
  <img src="https://github.com/CisMine/Parallel-Computing-Cuda-C/assets/122800932/85378864-fe03-4a32-b9d8-b857e2e24762" />
</p>


Shared memory is the fastest memory (only after the register file) in the GPU, and the scope of access to shared memory is the threads within the same block.

Whenever copying data from global to shared memory, we must use __syncthreads() to synchronize the threads within the same block to **avoid race conditions**. This is because while **threads in a block run logically in parallel, not all threads can execute physically at the same time.**

You can refer to these two articles to understand better:
- [Data Hazard](https://github.com/CisMine/Parallel-Computing-Cuda-C/tree/main/Chapter12)
  
- [Synchronization - Asynchronization](https://github.com/CisMine/Parallel-Computing-Cuda-C/tree/main/Chapter08)


<p align="center">
 <h1 align="center"> Here is the process of data going from global to shared memory </h1>
</p>


<p align="center">
  <img src="https://github.com/CisMine/Parallel-Computing-Cuda-C/assets/122800932/524d9815-17b0-42cb-8bf6-2b490a62f19f" />
</p>

`
In this article, I will focus on the concept and usage of shared memory. In future articles, I will discuss techniques to improve and optimize the use of shared memory
`

<p align="center">
 <h1 align="center"> Code </h1>
</p>

We are already familiar with the concepts of static and dynamic memory, and in shared memory, we also have these concepts.

The kernels have been **generalized for multi-block operation** so we can experiment with different thread/block configurations:

```cuda
__global__ void staticReverse(int *d, int n)
{
  __shared__ int s[MAX_TPB];
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int t   = threadIdx.x;
  int tr  = blockDim.x - t - 1;
  if (idx < n) s[t] = d[idx];
  __syncthreads();
  if (idx < n) d[idx] = s[tr];
}
```

```cuda
__global__ void dynamicReverse(int *d, int n)
{
  extern __shared__ int s[];
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int t   = threadIdx.x;
  int tr  = blockDim.x - t - 1;
  if (idx < n) s[t] = d[idx];
  __syncthreads();
  if (idx < n) d[idx] = s[tr];
}
```

Each block reverses its own chunk of the array using shared memory:

- Copy the block's slice from global → shared in original order.
- `__syncthreads()` to make sure every thread has finished writing.
- Copy from shared → global in reversed order.

In `<<<a,b,c,d>>>`:
- a: the number of blocks
- b: the number of threads per block
- c: the size of shared memory
- d: the number of streams

<p align="center">
 <h1 align="center"> Thread/Block Profiling </h1>
</p>

The program now sweeps across **six threads-per-block values** (32, 64, 128, 256, 512, 1024) and benchmarks both the static and dynamic shared-memory kernels on a **1M-element array** (averaged over 20 runs). CUDA events are used for accurate GPU timing.

### Build & run
```bash
nvcc -o shared shared.cu
./shared
```

### Profile with NVIDIA tools
```bash
nvprof ./shared              # legacy profiler
nsys profile ./shared        # Nsight Systems
ncu ./shared                 # Nsight Compute (per-kernel)
```

### Sample output (GPU-dependent)
```
============================================================
 Shared-Memory Reverse — Thread/Block Performance Profiling
============================================================
 Array size : 1048576 elements (4096 KB)
 Avg over   : 20 runs per configuration

  Kernel     Thr/Blk     Blocks       Avg ms      BW (GB/s)   Check
  -------------------------------------------------------------------
  static          32      32768       0.1542          54.26   PASS
  dynamic         32      32768       0.1538          54.40   PASS
  static          64      16384       0.1105          75.73   PASS
  dynamic         64      16384       0.1098          76.21   PASS
  static         128       8192       0.0892          93.81   PASS
  dynamic        128       8192       0.0889          94.12   PASS
  static         256       4096       0.0831         100.71   PASS
  dynamic        256       4096       0.0828         101.07   PASS
  static         512       2048       0.0819         102.18   PASS
  dynamic        512       2048       0.0817         102.43   PASS
  static        1024       1024       0.0815         102.68   PASS
  dynamic       1024       1024       0.0813         102.94   PASS
  -------------------------------------------------------------------
```

### What to look for

| Threads / Block | Expected behaviour |
|---|---|
| **32** (1 warp) | Lowest occupancy — GPU streaming multiprocessors (SMs) are underutilised. Highest kernel time. |
| **64–128** | Occupancy climbs; latency hiding improves. Noticeable speedup. |
| **256** | Often the sweet spot — good occupancy, moderate register/shared-memory pressure. |
| **512–1024** | Marginal gains or slight regression due to register pressure and fewer concurrent blocks per SM. |

> **Static vs Dynamic**: Performance should be nearly identical. Dynamic shared memory simply lets you set the size at launch time; the hardware path is the same.




































