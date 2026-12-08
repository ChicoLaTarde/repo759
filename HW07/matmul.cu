#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "matmul.cuh"

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, unsigned int n) {
    extern __shared__ __align__(16) unsigned char storage[];
    const unsigned int width = blockDim.x;
    T* tile_A = reinterpret_cast<T*>(storage);
    T* tile_B = tile_A + width * width;

    const unsigned int x = threadIdx.x;
    const unsigned int y = threadIdx.y;
    const unsigned int row = blockIdx.y * width + y;
    const unsigned int column = blockIdx.x * width + x;
    const unsigned int local = y * width + x;
    T sum = T{};

    for (unsigned int base = 0; base < n; base += width) {
        tile_A[local] = row < n && base + x < n
                            ? A[static_cast<std::size_t>(row) * n + base + x]
                            : T{};
        tile_B[local] = base + y < n && column < n
                            ? B[static_cast<std::size_t>(base + y) * n + column]
                            : T{};
        __syncthreads();

        for (unsigned int k = 0; k < width; ++k) {
            sum += tile_A[y * width + k] * tile_B[k * width + x];
        }
        // No thread may overwrite a tile while another thread still reads it.
        __syncthreads();
    }

    if (row < n && column < n) {
        C[static_cast<std::size_t>(row) * n + column] = sum;
    }
}

template <typename T>
void launch_matmul(const T* A, const T* B, T* C, unsigned int n,
                   unsigned int block_dim) {
    if (n == 0 || n > (1u << 14) || block_dim == 0 || block_dim > 32) {
        std::fprintf(stderr, "matmul requires 1 <= n <= 16384 and 1 <= block_dim <= 32\n");
        std::exit(EXIT_FAILURE);
    }

    const dim3 block(block_dim, block_dim);
    const unsigned int tiles = (n - 1) / block_dim + 1;
    const dim3 grid(tiles, tiles);
    const std::size_t shared_bytes = 2 * block_dim * block_dim * sizeof(T);
    matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
    check_cuda(cudaGetLastError(), "launch matmul_kernel");
    check_cuda(cudaDeviceSynchronize(), "synchronize matmul");
}

}  // namespace

void matmul_1(const int* A, const int* B, int* C, unsigned int n,
              unsigned int block_dim) {
    launch_matmul(A, B, C, n, block_dim);
}

void matmul_2(const float* A, const float* B, float* C, unsigned int n,
              unsigned int block_dim) {
    launch_matmul(A, B, C, n, block_dim);
}

void matmul_3(const double* A, const double* B, double* C, unsigned int n,
              unsigned int block_dim) {
    launch_matmul(A, B, C, n, block_dim);
}
