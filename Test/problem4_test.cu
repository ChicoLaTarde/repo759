#include "problem4.cu"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void checkCuda(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "Line %d: %s: %s\n", line, call,
                     cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkCuda((call), #call, __LINE__)

static std::vector<std::array<double, 3>> reference(
    const std::vector<float4>& bodies) {
    int N = static_cast<int>(bodies.size());
    std::vector<std::array<double, 3>> result(N, {0.0, 0.0, 0.0});

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            double dx = static_cast<double>(bodies[j].x) - bodies[i].x;
            double dy = static_cast<double>(bodies[j].y) - bodies[i].y;
            double dz = static_cast<double>(bodies[j].z) - bodies[i].z;
            double dist2 = dx * dx + dy * dy + dz * dz;
            double scale = bodies[j].w / (dist2 * std::sqrt(dist2));
            result[i][0] += dx * scale;
            result[i][1] += dy * scale;
            result[i][2] += dz * scale;
        }
    }
    return result;
}

static bool runCase(int N) {
    std::mt19937 rng(759);
    std::uniform_real_distribution<float> position(-1.0f, 1.0f);
    std::uniform_real_distribution<float> mass(0.5f, 2.0f);
    std::vector<float4> bodies(N);
    for (int i = 0; i < N; ++i) {
        // Distinct x coordinates guarantee distinct body positions.
        bodies[i] = make_float4(i * 0.125f, position(rng), position(rng),
                               mass(rng));
    }
    auto expected = reference(bodies);
    std::vector<float3> actual(N);

    float4* d_posMass = nullptr;
    float3* d_acceleration = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_posMass),
                          N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_acceleration),
                          N * sizeof(float3)));
    CUDA_CHECK(cudaMemcpy(d_posMass, bodies.data(), N * sizeof(float4),
                          cudaMemcpyHostToDevice));

    bool passed = true;
    for (int version = 0; version < 2; ++version) {
        // NaNs make missing output writes detectable by the comparison.
        CUDA_CHECK(cudaMemset(d_acceleration, 0xff, N * sizeof(float3)));
        if (version == 0) {
            nbodyGlobal<<<(N + 255) / 256, 256>>>(
                d_posMass, d_acceleration, N);
        } else {
            nbodyTiled<<<(N + 255) / 256, 256>>>(
                d_posMass, d_acceleration, N);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(actual.data(), d_acceleration, N * sizeof(float3),
                              cudaMemcpyDeviceToHost));

        bool versionPassed = true;
        double maxError = 0.0;
        for (int i = 0; i < N; ++i) {
            double components[] = {actual[i].x, actual[i].y, actual[i].z};
            for (int c = 0; c < 3; ++c) {
                double error = std::abs(components[c] - expected[i][c]);
                double tolerance = 2e-4 + 5e-4 * std::abs(expected[i][c]);
                if (!std::isfinite(components[c]) || error > tolerance) {
                    if (versionPassed) {
                        std::fprintf(stderr,
                            "N=%d body=%d component=%d: got %.9g, expected %.9g\n",
                            N, i, c, components[c], expected[i][c]);
                    }
                    versionPassed = false;
                }
                maxError = std::max(maxError, error);
            }
        }
        std::printf("N=%d %-6s %s (max absolute error %.3g)\n", N,
                    version == 0 ? "global" : "tiled",
                    versionPassed ? "PASS" : "FAIL", maxError);
        passed = passed && versionPassed;
    }

    CUDA_CHECK(cudaFree(d_acceleration));
    CUDA_CHECK(cudaFree(d_posMass));
    return passed;
}

int main() {
    cudaDeviceProp device{};
    int deviceId = 0;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&device, deviceId));
    std::printf("GPU: %s\n", device.name);

    bool passed = true;
    for (int N : {1, 2, 255, 256, 257, 511, 512, 513}) {
        bool casePassed = runCase(N);
        passed = passed && casePassed;
    }
    std::puts(passed ? "All tests passed." : "Some tests failed.");
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
