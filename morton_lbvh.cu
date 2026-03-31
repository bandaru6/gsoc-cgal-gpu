// Pre-application work for GSoC 2026: Spatial Searching on GPU (CGAL)
// Morton code computation + parallel prefix sum skeleton
// Aashrith Bandaru (bandaru6@illinois.edu)
//
// This implements the first two stages of the LBVH build pipeline:
//   1. Compute 64-bit Morton codes for triangle centroids
//   2. A parallel prefix-sum (scan) kernel over the sorted codes
//
// References:
//   Karras 2012: "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"
//   de Matos Menezes et al. CAD 2022: "GPU-based exact and hybrid geometric predicates"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Expand a 21-bit integer into 63 bits by inserting two zeros before each bit.
// This is the standard bit-interleaving trick for 3D Morton codes.
__device__ __forceinline__ uint64_t expand_bits(uint64_t v) {
    v &= 0x1fffffu;
    v = (v | (v << 32)) & 0x1f00000000ffffull;
    v = (v | (v << 16)) & 0x1f0000ff0000ffull;
    v = (v | (v <<  8)) & 0x100f00f00f00f0full;
    v = (v | (v <<  4)) & 0x10c30c30c30c30cull;
    v = (v | (v <<  2)) & 0x1249249249249249ull;
    return v;
}

// Interleave three 21-bit values into a single 63-bit Morton code.
__device__ __forceinline__ uint64_t morton3D(float x, float y, float z) {
    // Map floats in [0,1] to [0, 2^21 - 1]
    x = fminf(fmaxf(x * 2097152.0f, 0.0f), 2097151.0f);
    y = fminf(fmaxf(y * 2097152.0f, 0.0f), 2097151.0f);
    z = fminf(fmaxf(z * 2097152.0f, 0.0f), 2097151.0f);
    uint64_t ix = expand_bits((uint64_t)x);
    uint64_t iy = expand_bits((uint64_t)y);
    uint64_t iz = expand_bits((uint64_t)z);
    return ix * 4 + iy * 2 + iz;
}

// ---------------------------------------------------------------------------
// Kernel 1: compute Morton codes for each triangle centroid
// ---------------------------------------------------------------------------
// centroids  - device array of (cx, cy, cz) triangle centroids, normalized to [0,1]^3
// codes_out  - device array of uint64_t Morton codes (one per triangle)
// n          - number of triangles
// ---------------------------------------------------------------------------
__global__ void compute_morton_codes(
        const float3* __restrict__ centroids,
        uint64_t*     __restrict__ codes_out,
        int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 c = centroids[i];
    codes_out[i] = morton3D(c.x, c.y, c.z);
}

// ---------------------------------------------------------------------------
// Kernel 2: parallel prefix sum (inclusive scan) -- Blelloch-style, one block
// This is a teaching-quality single-block scan; production use would call
// CUB::DeviceScan::InclusiveSum for arbitrary-length arrays.
// ---------------------------------------------------------------------------
__global__ void prefix_sum(const uint64_t* __restrict__ in,
                            uint64_t*       __restrict__ out,
                            int n) {
    extern __shared__ uint64_t sdata[];
    int tid = threadIdx.x;
    if (tid < n) sdata[tid] = in[tid];
    else         sdata[tid] = 0;
    __syncthreads();

    // Up-sweep (reduce) phase
    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < blockDim.x) sdata[idx] += sdata[idx - stride];
        __syncthreads();
    }

    // Down-sweep phase
    if (tid == 0) sdata[blockDim.x - 1] = 0;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < blockDim.x) {
            uint64_t tmp = sdata[idx - stride];
            sdata[idx - stride] = sdata[idx];
            sdata[idx] += tmp;
        }
        __syncthreads();
    }

    // Convert exclusive to inclusive
    if (tid < n) out[tid] = sdata[tid] + in[tid];
}

// ---------------------------------------------------------------------------
// Host driver (for standalone testing)
// ---------------------------------------------------------------------------
int main() {
    const int N = 8;
    float3 h_centroids[N] = {
        {0.1f, 0.2f, 0.3f},
        {0.5f, 0.5f, 0.5f},
        {0.9f, 0.1f, 0.8f},
        {0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f},
        {0.3f, 0.7f, 0.2f},
        {0.6f, 0.4f, 0.9f},
        {0.2f, 0.8f, 0.1f},
    };

    float3*   d_centroids;
    uint64_t* d_codes;
    uint64_t* d_scan;
    cudaMalloc(&d_centroids, N * sizeof(float3));
    cudaMalloc(&d_codes,     N * sizeof(uint64_t));
    cudaMalloc(&d_scan,      N * sizeof(uint64_t));

    cudaMemcpy(d_centroids, h_centroids, N * sizeof(float3), cudaMemcpyHostToDevice);

    compute_morton_codes<<<1, N>>>(d_centroids, d_codes, N);
    prefix_sum<<<1, N, N * sizeof(uint64_t)>>>(d_codes, d_scan, N);

    uint64_t h_codes[N], h_scan[N];
    cudaMemcpy(h_codes, d_codes, N * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_scan,  d_scan,  N * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    printf("Triangle  Morton code            Prefix sum\n");
    for (int i = 0; i < N; i++)
        printf("  %d       %-20llu  %llu\n", i, (unsigned long long)h_codes[i],
                                                 (unsigned long long)h_scan[i]);

    cudaFree(d_centroids);
    cudaFree(d_codes);
    cudaFree(d_scan);
    return 0;
}
