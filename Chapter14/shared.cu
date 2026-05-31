/*
 * shared.cu — Shared-memory array reversal with thread/block profiling
 *
 * Each block reverses its own chunk of the array using shared memory.
 * The program sweeps across several threads-per-block values (32 … 1024)
 * and reports CUDA-event-timed averages so you can see how thread count
 * affects kernel performance.
 *
 * Compile:  nvcc -o shared shared.cu
 * Run:      ./shared
 * Profile:  nvprof ./shared        (or nsys profile ./shared)
 */

#include <stdio.h>
#include <stdlib.h>

#define ARRAY_SIZE   (1 << 20)   /* 1 048 576 elements */
#define NUM_RUNS     20          /* runs to average per configuration */
#define MAX_TPB      1024        /* max threads per block on most GPUs */

/* ---- Static shared-memory kernel (fixed upper bound) --------------- */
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

/* ---- Dynamic shared-memory kernel ---------------------------------- */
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

/* ---- Verify that every block-sized chunk is correctly reversed ------ */
static int verify(const int *result, const int *input, int n, int blockSize)
{
  int errors = 0;
  for (int b = 0; b < n / blockSize; b++) {
    for (int i = 0; i < blockSize; i++) {
      int idx     = b * blockSize + i;
      int rev_idx = b * blockSize + (blockSize - 1 - i);
      if (result[idx] != input[rev_idx]) {
        if (errors < 3)
          printf("  mismatch at [%d]: got %d, expected %d\n",
                 idx, result[idx], input[rev_idx]);
        errors++;
      }
    }
  }
  return errors;
}

/* ---- Benchmark one (kernel, threadsPerBlock) configuration ---------- */
static float benchmarkKernel(int useStatic, int *d_data, const int *h_input,
                             int *h_output, int n, int threads, int *outErrors)
{
  int blocks = (n + threads - 1) / threads;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  float total_ms = 0.0f;
  for (int r = 0; r < NUM_RUNS; r++) {
    cudaMemcpy(d_data, h_input, n * sizeof(int), cudaMemcpyHostToDevice);

    cudaEventRecord(start);
    if (useStatic)
      staticReverse<<<blocks, threads>>>(d_data, n);
    else
      dynamicReverse<<<blocks, threads, threads * sizeof(int)>>>(d_data, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    total_ms += ms;
  }

  /* verify on the last run's output */
  cudaMemcpy(h_output, d_data, n * sizeof(int), cudaMemcpyDeviceToHost);
  *outErrors = verify(h_output, h_input, n, threads);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return total_ms / NUM_RUNS;
}

/* ---- Print one row of the results table ----------------------------- */
static void printRow(const char *kernel, int threads, int blocks,
                     float avg_ms, int n, int errors)
{
  /* effective bandwidth: each element is read once and written once */
  float bw_gb_s = (2.0f * n * sizeof(int)) / (avg_ms * 1.0e6f);
  printf("  %-10s %7d %10d %12.4f %14.2f   %s\n",
         kernel, threads, blocks, avg_ms, bw_gb_s,
         errors == 0 ? "PASS" : "FAIL");
}

/* ==================================================================== */
int main(void)
{
  const int n = ARRAY_SIZE;
  int threadCounts[] = {32, 64, 128, 256, 512, 1024};
  int numConfigs = sizeof(threadCounts) / sizeof(threadCounts[0]);

  /* host allocations */
  int *h_input  = (int *)malloc(n * sizeof(int));
  int *h_output = (int *)malloc(n * sizeof(int));
  if (!h_input || !h_output) { fprintf(stderr, "host malloc failed\n"); return 1; }

  for (int i = 0; i < n; i++)
    h_input[i] = i;

  /* device allocation */
  int *d_data;
  cudaMalloc(&d_data, n * sizeof(int));

  /* print header */
  printf("============================================================\n");
  printf(" Shared-Memory Reverse — Thread/Block Performance Profiling\n");
  printf("============================================================\n");
  printf(" Array size : %d elements (%lu KB)\n", n,
         (unsigned long)(n * sizeof(int)) / 1024);
  printf(" Avg over   : %d runs per configuration\n\n", NUM_RUNS);
  printf("  %-10s %7s %10s %12s %14s   %s\n",
         "Kernel", "Thr/Blk", "Blocks", "Avg ms", "BW (GB/s)", "Check");
  printf("  -------------------------------------------------------------------\n");

  /* sweep configurations */
  for (int c = 0; c < numConfigs; c++) {
    int threads = threadCounts[c];
    int blocks  = (n + threads - 1) / threads;
    int errors;
    float avg;

    /* static shared memory */
    avg = benchmarkKernel(1, d_data, h_input, h_output, n, threads, &errors);
    printRow("static", threads, blocks, avg, n, errors);

    /* dynamic shared memory */
    avg = benchmarkKernel(0, d_data, h_input, h_output, n, threads, &errors);
    printRow("dynamic", threads, blocks, avg, n, errors);
  }

  printf("  -------------------------------------------------------------------\n\n");

  /* cleanup */
  cudaFree(d_data);
  free(h_input);
  free(h_output);
  return 0;
}
