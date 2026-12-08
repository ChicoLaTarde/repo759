#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cuda_runtime.h>

#include "reduce.cuh"

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

__global__ void reduce_kernel(float* g_idata, float* g_odata, unsigned int n) {
    extern __shared__ float partial[];
    const unsigned int t = threadIdx.x;
    const unsigned int i = blockIdx.x * (2 * blockDim.x) + t;

    // Reduction #4: each thread adds two global elements during its load.
    float sum = i < n ? g_idata[i] : 0.0f;
    if (i + blockDim.x < n) {
        sum += g_idata[i + blockDim.x];
    }
    partial[t] = sum;
    __syncthreads();

    // Equivalent to stride-halving for powers of two; also handles odd sizes.
    for (unsigned int active = blockDim.x; active > 1;) {
        const unsigned int next = (active + 1) / 2;
        if (t < active / 2) {
            partial[t] += partial[t + next];
        }
        __syncthreads();
        active = next;
    }

    if (t == 0) {
        g_odata[blockIdx.x] = partial[0];
    }
}

void reduce(float** input, float** output, unsigned int N,
            unsigned int threads_per_block) {
    if (N == 0 || N > (1u << 30) || threads_per_block == 0 ||
        threads_per_block > 1024) {
        std::fprintf(stderr,
                     "reduce requires 1 <= N <= 2^30 and 1 <= threads_per_block <= 1024\n");
        std::exit(EXIT_FAILURE);
    }

    float* current = *input;
    float* scratch = *output;
    unsigned int count = N;
    const unsigned int elements_per_block = 2 * threads_per_block;
    while (count > 1) {
        const unsigned int blocks = (count - 1) / elements_per_block + 1;
        reduce_kernel<<<blocks, threads_per_block,
                        threads_per_block * sizeof(float)>>>(current, scratch, count);
        check_cuda(cudaGetLastError(), "launch reduce_kernel");
        std::swap(current, scratch);
        count = blocks;
    }

    // Preserve both caller pointers and put the answer in the ORIGINAL input[0].
    // The copy is device-to-device; no part of the reduction runs on the host.
    if (current != *input) {
        check_cuda(cudaMemcpyAsync(*input, current, sizeof(float),
                                   cudaMemcpyDeviceToDevice),
                   "copy final reduction to input[0]");
    }
    check_cuda(cudaDeviceSynchronize(), "synchronize reduce");
}
