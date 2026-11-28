#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <system_error>
#include <vector>
#include <cuda_runtime.h>

#include "matmul.cuh"

namespace {

template <typename Integer>
bool parse_positive(std::string_view text, Integer& value) {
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
    std::size_t n = 0;
    unsigned int threads_per_block = 0;
    if (argc != 3 || !parse_positive(argv[1], n) ||
        !parse_positive(argv[2], threads_per_block) || threads_per_block > 1024) {
        std::fprintf(stderr, "Usage: %s n threads_per_block (1 to 1024 threads)\n", argv[0]);
        return EXIT_FAILURE;
    }

    const std::size_t max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (n > max_elements / n ||
        (n * n - 1) / threads_per_block >= std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "Matrix is too large for a single CUDA launch\n");
        return EXIT_FAILURE;
    }

    const std::size_t elements = n * n;
    const std::size_t bytes = elements * sizeof(float);
    std::vector<float> A(elements);
    std::vector<float> B(elements);
    std::mt19937 generator(std::random_device{}());
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (std::size_t i = 0; i < elements; ++i) {
        A[i] = distribution(generator);
        B[i] = distribution(generator);
    }

    float* device_A = nullptr;
    float* device_B = nullptr;
    float* device_C = nullptr;
    check_cuda(cudaMalloc(&device_A, bytes), "allocate device A");
    check_cuda(cudaMalloc(&device_B, bytes), "allocate device B");
    check_cuda(cudaMalloc(&device_C, bytes), "allocate device C");
    check_cuda(cudaMemcpy(device_A, A.data(), bytes, cudaMemcpyHostToDevice), "copy A to device");
    check_cuda(cudaMemcpy(device_B, B.data(), bytes, cudaMemcpyHostToDevice), "copy B to device");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    check_cuda(cudaEventRecord(start), "record start event");
    matmul(device_A, device_B, device_C, n, threads_per_block);
    check_cuda(cudaEventRecord(stop), "record stop event");
    check_cuda(cudaGetLastError(), "launch matmul");
    check_cuda(cudaEventSynchronize(stop), "wait for matmul");

    float milliseconds = 0.0f;
    float last = 0.0f;
    check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "measure matmul time");
    check_cuda(cudaMemcpy(&last, device_C + elements - 1, sizeof(last), cudaMemcpyDeviceToHost),
               "copy last result to host");

    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    check_cuda(cudaFree(device_A), "free device A");
    check_cuda(cudaFree(device_B), "free device B");
    check_cuda(cudaFree(device_C), "free device C");

    std::printf("%.9g\n%.6f\n", last, milliseconds);
    return EXIT_SUCCESS;
}
