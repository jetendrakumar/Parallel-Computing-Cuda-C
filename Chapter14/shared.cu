#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", \
              __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(EXIT_FAILURE); \
    } \
  } while (0)

__global__ void staticReverse(int *d, int n)
{
  __shared__ int s[1024];
  int t = threadIdx.x;
  if (t >= n) return;
  int tr = n - t - 1;
  s[t] = d[t];
  __syncthreads();
  d[t] = s[tr];
}

__global__ void dynamicReverse(int *d, int n)
{
  extern __shared__ int s[];
  int t = threadIdx.x;
  if (t >= n) return;
  int tr = n - t - 1;
  s[t] = d[t];
  __syncthreads();
  d[t] = s[tr];
}

int testReverse(int n)
{
  int *a = (int *)malloc(n * sizeof(int));
  int *r = (int *)malloc(n * sizeof(int));
  int *d = (int *)malloc(n * sizeof(int));
  int errors = 0;

  for (int i = 0; i < n; i++) {
    a[i] = i;
    r[i] = n - i - 1;
  }

  int *d_d;
  CUDA_CHECK(cudaMalloc(&d_d, n * sizeof(int)));

  // run version with static shared memory (only for n <= 1024)
  if (n <= 1024) {
    CUDA_CHECK(cudaMemcpy(d_d, a, n * sizeof(int), cudaMemcpyHostToDevice));
    staticReverse<<<1, n>>>(d_d, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(d, d_d, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      if (d[i] != r[i]) {
        printf("  staticReverse Error: d[%d]!=r[%d] (%d, %d)\n", i, i, d[i], r[i]);
        errors++;
      }
    }
    if (errors == 0)
      printf("  staticReverse  n=%-5d PASSED\n", n);
    else
      printf("  staticReverse  n=%-5d FAILED (%d errors)\n", n, errors);
  } else {
    printf("  staticReverse  n=%-5d SKIPPED (n > 1024, single-block limit)\n", n);
  }

  // run dynamic shared memory version
  errors = 0;
  if (n <= 1024) {
    CUDA_CHECK(cudaMemcpy(d_d, a, n * sizeof(int), cudaMemcpyHostToDevice));
    dynamicReverse<<<1, n, n * sizeof(int)>>>(d_d, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(d, d_d, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      if (d[i] != r[i]) {
        printf("  dynamicReverse Error: d[%d]!=r[%d] (%d, %d)\n", i, i, d[i], r[i]);
        errors++;
      }
    }
    if (errors == 0)
      printf("  dynamicReverse n=%-5d PASSED\n", n);
    else
      printf("  dynamicReverse n=%-5d FAILED (%d errors)\n", n, errors);
  } else {
    printf("  dynamicReverse n=%-5d SKIPPED (n > 1024, single-block limit)\n", n);
  }

  CUDA_CHECK(cudaFree(d_d));
  free(a);
  free(r);
  free(d);
  return errors;
}

int main(void)
{
  int sizes[] = {1, 2, 15, 32, 64, 128, 256, 512, 1024};
  int num_sizes = sizeof(sizes) / sizeof(sizes[0]);
  int total_errors = 0;

  printf("Array reversal using shared memory\n");
  printf("===================================\n");
  for (int i = 0; i < num_sizes; i++) {
    printf("Testing n=%d:\n", sizes[i]);
    total_errors += testReverse(sizes[i]);
  }

  printf("===================================\n");
  if (total_errors == 0)
    printf("All tests PASSED\n");
  else
    printf("%d total errors\n", total_errors);

  return total_errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
