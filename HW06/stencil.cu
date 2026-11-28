#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "stencil.cuh"

__global__ void stencil_kernel(const float* image, const float* mask, float* output,
                               unsigned int n, unsigned int R) {
    extern __shared__ float shared[];

    const unsigned int thread = threadIdx.x;
    const unsigned int mask_size = 2 * R + 1;
    const unsigned int tile_size = blockDim.x + 2 * R;
    float* const shared_mask = shared;
    float* const tile = shared_mask + mask_size;
    // Keep the intermediate output in shared memory, including across the readback.
    volatile float* const shared_output = tile + tile_size;

    if (thread < mask_size) {
        shared_mask[thread] = mask[thread];
    }

    const std::int64_t block_start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
    for (unsigned int i = thread; i < tile_size; i += blockDim.x) {
        const std::int64_t source = block_start + i - R;
        tile[i] = (source >= 0 && source < n) ? image[source] : 1.0f;
    }
    __syncthreads();

    const std::int64_t index = block_start + thread;
    if (index < n) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < mask_size; ++k) {
            sum += tile[thread + k] * shared_mask[k];
        }
        shared_output[thread] = sum;
        output[index] = shared_output[thread];
    }
}

__host__ void stencil(const float* image, const float* mask, float* output,
                      unsigned int n, unsigned int R, unsigned int threads_per_block) {
    if (n == 0) {
        return;
    }

    const unsigned int blocks = (n - 1) / threads_per_block + 1;
    const unsigned int mask_size = 2 * R + 1;
    const unsigned int tile_size = threads_per_block + 2 * R;
    const std::size_t shared_bytes = (mask_size + tile_size + threads_per_block) * sizeof(float);
    stencil_kernel<<<blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
}
