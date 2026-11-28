#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <system_error>
#include <vector>
#include <cuda_runtime.h>

#include "stencil.cuh"

namespace {

bool parse_positive(std::string_view text, unsigned int& value) {
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    unsigned int n = 0;
    unsigned int R = 0;
    unsigned int threads_per_block = 0;
    if (argc != 4 || !parse_positive(argv[1], n) || !parse_positive(argv[2], R) ||
        !parse_positive(argv[3], threads_per_block) || threads_per_block > 1024 ||
        R > (threads_per_block - 1) / 2) {
        std::fprintf(stderr, "Usage: %s n R threads_per_block (2*R + 1 to 1024 threads)\n", argv[0]);
        return EXIT_FAILURE;
    }

    const unsigned int mask_size = 2 * R + 1;
    const std::size_t image_bytes = static_cast<std::size_t>(n) * sizeof(float);
    const std::size_t mask_bytes = mask_size * sizeof(float);
    std::vector<float> image(n);
    std::vector<float> mask(mask_size);
    std::vector<float> output(n);
    std::mt19937 generator(std::random_device{}());
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (float& pixel : image) {
        pixel = distribution(generator);
    }
    for (float& weight : mask) {
        weight = distribution(generator);
    }

    float* device_image = nullptr;
    float* device_mask = nullptr;
    float* device_output = nullptr;
    check_cuda(cudaMalloc(&device_image, image_bytes), "allocate device image");
    check_cuda(cudaMalloc(&device_mask, mask_bytes), "allocate device mask");
    check_cuda(cudaMalloc(&device_output, image_bytes), "allocate device output");
    check_cuda(cudaMemcpy(device_image, image.data(), image_bytes, cudaMemcpyHostToDevice),
               "copy image to device");
    check_cuda(cudaMemcpy(device_mask, mask.data(), mask_bytes, cudaMemcpyHostToDevice),
               "copy mask to device");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    check_cuda(cudaEventRecord(start), "record start event");
    stencil(device_image, device_mask, device_output, n, R, threads_per_block);
    check_cuda(cudaEventRecord(stop), "record stop event");
    check_cuda(cudaGetLastError(), "launch stencil");
    check_cuda(cudaEventSynchronize(stop), "wait for stencil");

    float milliseconds = 0.0f;
    check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "measure stencil time");
    check_cuda(cudaMemcpy(output.data(), device_output, image_bytes, cudaMemcpyDeviceToHost),
               "copy output to host");

    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    check_cuda(cudaFree(device_image), "free device image");
    check_cuda(cudaFree(device_mask), "free device mask");
    check_cuda(cudaFree(device_output), "free device output");

    std::printf("%.9g\n%.6f\n", output.back(), milliseconds);
    return EXIT_SUCCESS;
}
