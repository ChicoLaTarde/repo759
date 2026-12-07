#include <cuda_runtime.h>

// Assume N > 0 and distinct body positions. The gravitational constant is 1.

// (a) Read all neighboring bodies directly from global memory.
__global__ void nbodyGlobal(const float4* posMass, float3* acceleration, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    float4 p = posMass[i];
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);

    for (int j = 0; j < N; ++j) {
        if (j == i) {
            continue;
        }

        float4 q = posMass[j];
        float dx = q.x - p.x;
        float dy = q.y - p.y;
        float dz = q.z - p.z;
        float dist2 = dx * dx + dy * dy + dz * dz;
        float invDist = rsqrtf(dist2);
        float scale = q.w * invDist * invDist * invDist;

        acc.x += dx * scale;
        acc.y += dy * scale;
        acc.z += dz * scale;
    }

    acceleration[i] = acc;
}

// Host launch statement (inside a host function):
// nbodyGlobal<<<(N + 255) / 256, 256>>>(d_posMass, d_acceleration, N);

// (b) Cooperatively load and reuse tiles of 256 bodies.
__global__ void nbodyTiled(const float4* posMass, float3* acceleration, int N) {
    __shared__ float4 tile[256];

    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    bool active = i < N;

    float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        p = posMass[i];
    }
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);

    // Inactive output threads still load tiles and reach every barrier.
    for (int base = 0; base < N; base += 256) {
        int j = base + t;
        if (j < N) {
            tile[t] = posMass[j];
        }
        __syncthreads();

        int count = min(256, N - base);
        if (active) {
            for (int k = 0; k < count; ++k) {
                if (base + k == i) {
                    continue;
                }

                float4 q = tile[k];
                float dx = q.x - p.x;
                float dy = q.y - p.y;
                float dz = q.z - p.z;
                float dist2 = dx * dx + dy * dy + dz * dz;
                float invDist = rsqrtf(dist2);
                float scale = q.w * invDist * invDist * invDist;

                acc.x += dx * scale;
                acc.y += dy * scale;
                acc.z += dz * scale;
            }
        }

        // Finish reading this tile before any thread loads the next tile.
        __syncthreads();
    }

    if (active) {
        acceleration[i] = acc;
    }
}

// Host launch statement (inside a host function):
// nbodyTiled<<<(N + 255) / 256, 256>>>(d_posMass, d_acceleration, N);
