#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <cuda_runtime.h>

#include "matmul.cuh"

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

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

template <typename T>
T initial_value(std::size_t index, std::uint32_t seed) {
    const int integer = static_cast<int>(mix(static_cast<std::uint32_t>(index) ^ seed) % 17) - 8;
    if constexpr (std::is_integral_v<T>) {
        return integer;
    } else {
        return static_cast<T>(integer) / T{8};
    }
}

void prefetch_if_supported(void* data, std::size_t bytes, int device,
                            const cudaDeviceProp& properties) {
    // Windows WDDM commonly has no concurrent managed-memory access/prefetch.
    if (!properties.concurrentManagedAccess) {
        return;
    }
#if CUDART_VERSION >= 13000
    cudaMemLocation location{};
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
    check_cuda(cudaMemPrefetchAsync(data, bytes, location, 0), "prefetch managed matrix");
#else
    check_cuda(cudaMemPrefetchAsync(data, bytes, device), "prefetch managed matrix");
#endif
}

template <typename T>
void verify_entry(const T* A, const T* B, const T* C, unsigned int n,
                   unsigned int row, unsigned int column) {
    double expected = 0.0;
    for (unsigned int k = 0; k < n; ++k) {
        expected += static_cast<double>(A[static_cast<std::size_t>(row) * n + k]) *
                    static_cast<double>(B[static_cast<std::size_t>(k) * n + column]);
    }
    const double actual = static_cast<double>(C[static_cast<std::size_t>(row) * n + column]);
    const double tolerance = std::is_integral_v<T> ? 0.0 : 1e-5 * std::max(1.0, std::abs(expected));
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        std::fprintf(stderr, "Matmul mismatch at (%u,%u): got %.17g, expected %.17g\n",
                     row, column, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

template <typename T>
void run_case(unsigned int n, unsigned int block_dim, int device,
               const cudaDeviceProp& properties,
               void (*multiply)(const T*, const T*, T*, unsigned int, unsigned int)) {
    const std::size_t elements = static_cast<std::size_t>(n) * n;
    const std::size_t bytes = elements * sizeof(T);
    T* A = nullptr;
    T* B = nullptr;
    T* C = nullptr;
    check_cuda(cudaMallocManaged(&A, bytes), "allocate managed A");
    check_cuda(cudaMallocManaged(&B, bytes), "allocate managed B");
    check_cuda(cudaMallocManaged(&C, bytes), "allocate managed C");
    for (std::size_t i = 0; i < elements; ++i) {
        A[i] = initial_value<T>(i, 759u);
        B[i] = initial_value<T>(i, 2026u);
        C[i] = T{};
    }

    prefetch_if_supported(A, bytes, device, properties);
    prefetch_if_supported(B, bytes, device, properties);
    prefetch_if_supported(C, bytes, device, properties);
    check_cuda(cudaDeviceSynchronize(), "finish matrix setup");

    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    check_cuda(cudaEventRecord(start), "record start");
    multiply(A, B, C, n, block_dim);
    check_cuda(cudaEventRecord(stop), "record stop");
    check_cuda(cudaEventSynchronize(stop), "wait for stop");
    float milliseconds = 0.0f;
    check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "measure matmul");

    // Verification is outside the measured interval. Check every entry for small n.
    if (n <= 64) {
        for (unsigned int row = 0; row < n; ++row) {
            for (unsigned int column = 0; column < n; ++column) {
                verify_entry(A, B, C, n, row, column);
            }
        }
    } else {
        verify_entry(A, B, C, n, 0, 0);
        verify_entry(A, B, C, n, n - 1, n - 1);
        verify_entry(A, B, C, n, 0, n - 1);
        verify_entry(A, B, C, n, n - 1, 0);
        verify_entry(A, B, C, n, n / 2, n / 2);
    }

    // Exactly three lines per type: first element, last element, milliseconds.
    if constexpr (std::is_integral_v<T>) {
        std::printf("%d\n%d\n", C[0], C[elements - 1]);
    } else {
        std::printf("%.17g\n%.17g\n", static_cast<double>(C[0]),
                     static_cast<double>(C[elements - 1]));
    }
    std::printf("%.6f\n", milliseconds);

    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    check_cuda(cudaFree(A), "free A");
    check_cuda(cudaFree(B), "free B");
    check_cuda(cudaFree(C), "free C");
}

}  // namespace

int main(int argc, char* argv[]) {
    unsigned int n = 0;
    unsigned int block_dim = 0;
    if (argc != 3 || !parse_positive(argv[1], n) || n > (1u << 14) ||
        !parse_positive(argv[2], block_dim) || block_dim > 32) {
        std::fprintf(stderr, "Usage: %s n block_dim (n: 1..16384, block_dim: 1..32)\n", argv[0]);
        return EXIT_FAILURE;
    }
    int device = 0;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "get device");
    check_cuda(cudaGetDeviceProperties(&properties, device), "get device properties");
    if (block_dim * block_dim > static_cast<unsigned int>(properties.maxThreadsPerBlock) ||
        block_dim > static_cast<unsigned int>(properties.maxThreadsDim[0]) ||
        block_dim > static_cast<unsigned int>(properties.maxThreadsDim[1]) ||
        2 * block_dim * block_dim * sizeof(double) > properties.sharedMemPerBlock) {
        std::fprintf(stderr, "Requested tile exceeds this device's block/shared-memory limits\n");
        return EXIT_FAILURE;
    }

    run_case<int>(n, block_dim, device, properties, matmul_1);
    run_case<float>(n, block_dim, device, properties, matmul_2);
    run_case<double>(n, block_dim, device, properties, matmul_3);
    return EXIT_SUCCESS;
}
