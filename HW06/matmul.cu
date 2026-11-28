#include <cstddef>
#include <cuda_runtime.h>

#include "matmul.cuh"

__global__ void matmul_kernel(const float* A, const float* B, float* C, size_t n) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n * n) {
        return;
    }

    const size_t row_start = (index / n) * n;
    const size_t column = index % n;
    float sum = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        sum += A[row_start + k] * B[k * n + column];
    }
    C[index] = sum;
}

void matmul(const float* A, const float* B, float* C, size_t n,
            unsigned int threads_per_block) {
    if (n == 0) {
        return;
    }

    const size_t blocks = (n * n - 1) / threads_per_block + 1;
    matmul_kernel<<<static_cast<unsigned int>(blocks), threads_per_block>>>(A, B, C, n);
}
