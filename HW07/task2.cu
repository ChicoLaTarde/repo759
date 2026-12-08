#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <system_error>
#include <vector>
#include <cuda_runtime.h>

#include "reduce.cuh"

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

bool parse_positive(std::string_view text, unsigned int& value) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size() && value > 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    unsigned int N = 0;
    unsigned int threads_per_block = 0;
    if (argc != 3 || !parse_positive(argv[1], N) || N > (1u << 30) ||
        !parse_positive(argv[2], threads_per_block) || threads_per_block > 1024) {
        std::fprintf(stderr, "Usage: %s N threads_per_block (N: 1..2^30, threads: 1..1024)\n",
                     argv[0]);
        return EXIT_FAILURE;
    }
    int device = 0;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "get device");
    check_cuda(cudaGetDeviceProperties(&properties, device), "get device properties");
    if (threads_per_block > static_cast<unsigned int>(properties.maxThreadsPerBlock)) {
        std::fprintf(stderr, "Requested block exceeds this device's thread limit\n");
        return EXIT_FAILURE;
    }

    const std::size_t bytes = static_cast<std::size_t>(N) * sizeof(float);
    std::vector<float> host(N);
    std::mt19937 generator(759);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (float& value : host) {
        value = distribution(generator);
    }

    float* input = nullptr;
    float* output = nullptr;
    const unsigned int blocks = (N - 1) / (2 * threads_per_block) + 1;
    check_cuda(cudaMalloc(&input, bytes), "allocate input");
    check_cuda(cudaMalloc(&output, static_cast<std::size_t>(blocks) * sizeof(float)),
               "allocate output");
    check_cuda(cudaMemcpy(input, host.data(), bytes, cudaMemcpyHostToDevice), "copy input");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    check_cuda(cudaEventRecord(start), "record start");
    reduce(&input, &output, N, threads_per_block);
    check_cuda(cudaEventRecord(stop), "record stop");
    check_cuda(cudaEventSynchronize(stop), "wait for stop");

    float milliseconds = 0.0f;
    float sum = 0.0f;
    check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "measure reduction");
    check_cuda(cudaMemcpy(&sum, input, sizeof(float), cudaMemcpyDeviceToHost), "copy sum");

    // Independent CPU oracle after the GPU reduction and outside its timing.
    // reduce() itself performs no host summation and always leaves input[0] set.
    double reference = 0.0;
    for (float value : host) {
        reference += value;
    }
    const double tolerance = 2e-3 + 1e-5 * std::abs(reference) + 5e-7 * std::sqrt(double(N));
    if (!std::isfinite(sum) || std::abs(static_cast<double>(sum) - reference) > tolerance) {
        std::fprintf(stderr, "Reduction mismatch: got %.9g, expected %.17g (tolerance %.6g)\n",
                     sum, reference, tolerance);
        return EXIT_FAILURE;
    }

    std::printf("%.9g\n%.6f\n", sum, milliseconds);
    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    check_cuda(cudaFree(input), "free input");
    check_cuda(cudaFree(output), "free output");
    return EXIT_SUCCESS;
}
