// QuadForge Self-Contained CUDA GEMM Library (replaces cublas64_13.dll & cublasLt64_13.dll).
// Implements all 25 cuBLAS / cuBLASLt entry points referenced by the statically linked 3D
// inference slice (TRELLIS.2, UniRig, UniMate, Flan-T5-base) using native sm_80+/sm_120
// Tensor-Core MMA (FP16/BF16), tiled/Split-K/skinny-N F32, and batched SGEMM kernels.
//
// Zero external BLAS DLL dependencies. CUDA-graph capture safe (no host syncs in launch path).

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qf_blas {

// ============================================================================
// Handle & Descriptor structs (opaque pointers behind cuBLAS/cuBLASLt handles)
// ============================================================================

struct BlasHandle {
    cudaStream_t stream = nullptr;  // nullptr -> default (per-thread) stream
    cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;
};

struct LtHandle {
    int dummy = 0;
};

struct LtLayout {
    cudaDataType type = CUDA_R_32F;
    uint64_t rows = 0;
    uint64_t cols = 0;
    int64_t ld = 0;
    cublasLtOrder_t order = CUBLASLT_ORDER_COL;
};

struct LtMatmulDesc {
    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
    cudaDataType_t scale = CUDA_R_32F;
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    const void* bias_ptr = nullptr;
};

struct LtPreference {
    size_t max_workspace = 0;
};

// ============================================================================
// Type conversion helpers
// ============================================================================

__device__ __forceinline__ uint16_t to_bits(__half v) {
    return __half_as_ushort(v);
}
__device__ __forceinline__ uint16_t to_bits(__nv_bfloat16 v) {
    return __bfloat16_as_ushort(v);
}
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename InT>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_u16(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// ============================================================================
// KERNEL 1: Tensor-Core MMA GEMM for FP16 / BF16 -> FP16 / BF16 / F32
// Column-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C[m, n]
// Tile: BM=64, BN=64, BK=32, 4 warps (128 threads), 2x2 warp grid (each 32x32).
// ============================================================================

template <typename InT, typename OutT, bool TransA, bool TransB>
__global__ void __launch_bounds__(128) gemm_mma_b16_kernel(
    int m, int n, int k,
    float alpha,
    const InT* __restrict__ A, int lda,
    const InT* __restrict__ B, int ldb,
    float beta,
    OutT* __restrict__ C, int ldc
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int BK_PAD = 40;  // 40 u16 = 80 bytes (16-byte aligned for uint4 stores)

    __shared__ uint16_t sA[BM][BK_PAD];
    __shared__ uint16_t sB[BN][BK_PAD];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int tid4 = lane & 3;    // 0..3

    const int wm = (warp_id >> 1) * 32;  // 0 or 32
    const int wn = (warp_id & 1) * 32;   // 0 or 32

    // Accumulators: 2 (M: 2*16=32) x 4 (N: 4*8=32) x 4 floats
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[mi][ni][e] = 0.0f;

    const int num_k_tiles = (k + BK - 1) / BK;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int k0 = kt * BK;

        // Load A tile: 64 x 32 = 2048 elements, 128 threads -> 16 elements/thread
        if constexpr (TransA) {
            // A is [K, M] col-major -> A(row, p) = A[p + row * lda], K-contiguous!
            // 128 threads = 32 rows x 4 threads/row (each loads 8 elements = 16 bytes when aligned)
            const int r_base = tid >> 2;        // 0..31
            const int c_base = (tid & 3) << 3;  // 0, 8, 16, 24
#pragma unroll
            for (int dr = 0; dr < 64; dr += 32) {
                const int r = r_base + dr;
                const int gr = bm + r;
                const int gk = k0 + c_base;
                if (gr < m && gk + 8 <= k && ((reinterpret_cast<uintptr_t>(A + (size_t)gr * lda + gk) & 15) == 0)) {
                    uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)gr * lda + gk);
                    *reinterpret_cast<uint4*>(&sA[r][c_base]) = v;
                } else {
                    const InT* row_ptr = (gr < m) ? (A + (size_t)gr * lda) : nullptr;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        uint16_t val = 0;
                        if (row_ptr && (gk + e) < k) val = to_bits(row_ptr[gk + e]);
                        sA[r][c_base + e] = val;
                    }
                }
            }
        } else {
            // A is [M, K] col-major -> A(row, p) = A[row + p * lda], M-contiguous!
            // 128 threads = 16 k-cols x 8 m-chunks (8 elements each along M)
            const int c_base = tid >> 3;        // 0..15 (along K)
            const int r_base = (tid & 7) << 3;  // 0..56 (along M)
#pragma unroll
            for (int dc = 0; dc < 32; dc += 16) {
                const int c = c_base + dc;
                const int gk = k0 + c;
                const InT* col_ptr = (gk < k) ? (A + (size_t)gk * lda) : nullptr;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = r_base + e;
                    const int gr = bm + r;
                    uint16_t val = 0;
                    if (col_ptr && gr < m) val = to_bits(col_ptr[gr]);
                    sA[r][c] = val;
                }
            }
        }

        // Load B tile: 64 (N) x 32 (K) -> sB[n_local][k_local]
        if constexpr (!TransB) {
            // B is [K, N] col-major -> B(p, col) = B[p + col * ldb], K-contiguous!
            const int r_base = tid >> 2;        // 0..31 (along N)
            const int c_base = (tid & 3) << 3;  // 0, 8, 16, 24 (along K)
#pragma unroll
            for (int dr = 0; dr < 64; dr += 32) {
                const int r = r_base + dr;
                const int gn = bn + r;
                const int gk = k0 + c_base;
                if (gn < n && gk + 8 <= k && ((reinterpret_cast<uintptr_t>(B + (size_t)gn * ldb + gk) & 15) == 0)) {
                    uint4 v = *reinterpret_cast<const uint4*>(B + (size_t)gn * ldb + gk);
                    *reinterpret_cast<uint4*>(&sB[r][c_base]) = v;
                } else {
                    const InT* col_ptr = (gn < n) ? (B + (size_t)gn * ldb) : nullptr;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        uint16_t val = 0;
                        if (col_ptr && (gk + e) < k) val = to_bits(col_ptr[gk + e]);
                        sB[r][c_base + e] = val;
                    }
                }
            }
        } else {
            // B is [N, K] col-major -> B(p, col) = B[col + p * ldb], N-contiguous!
            const int c_base = tid >> 3;        // 0..15 (along K)
            const int r_base = (tid & 7) << 3;  // 0..56 (along N)
#pragma unroll
            for (int dc = 0; dc < 32; dc += 16) {
                const int c = c_base + dc;
                const int gk = k0 + c;
                const InT* col_ptr = (gk < k) ? (B + (size_t)gk * ldb) : nullptr;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = r_base + e;
                    const int gn = bn + r;
                    uint16_t val = 0;
                    if (col_ptr && gn < n) val = to_bits(col_ptr[gn]);
                    sB[r][c] = val;
                }
            }
        }

        __syncthreads();

        // Compute 2 K-steps of 16 (BK = 32)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + tid4 * 2;

            uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + group;
                const int r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_off]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_off]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_off + 8]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_off + 8]);
            }

            uint32_t b_frag[4][2];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cn = wn + ni * 8 + group;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[cn][k_off]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[cn][k_off + 8]);
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16<InT>(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }

        __syncthreads();
    }

    // Store accumulators to column-major C[row + col * ldc]
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wm + mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wn + ni * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            if (r0 < m) {
                if (c0 < n) {
                    float v = alpha * acc[mi][ni][0];
                    if (beta != 0.0f) v += beta * to_f32(C[(size_t)r0 + (size_t)c0 * ldc]);
                    C[(size_t)r0 + (size_t)c0 * ldc] = from_f32<OutT>(v);
                }
                if (c1 < n) {
                    float v = alpha * acc[mi][ni][1];
                    if (beta != 0.0f) v += beta * to_f32(C[(size_t)r0 + (size_t)c1 * ldc]);
                    C[(size_t)r0 + (size_t)c1 * ldc] = from_f32<OutT>(v);
                }
            }
            if (r1 < m) {
                if (c0 < n) {
                    float v = alpha * acc[mi][ni][2];
                    if (beta != 0.0f) v += beta * to_f32(C[(size_t)r1 + (size_t)c0 * ldc]);
                    C[(size_t)r1 + (size_t)c0 * ldc] = from_f32<OutT>(v);
                }
                if (c1 < n) {
                    float v = alpha * acc[mi][ni][3];
                    if (beta != 0.0f) v += beta * to_f32(C[(size_t)r1 + (size_t)c1 * ldc]);
                    C[(size_t)r1 + (size_t)c1 * ldc] = from_f32<OutT>(v);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 1A: Small-M Tensor-Core MMA GEMM (BM=16, BN=32, BK=32, 2 warps = 64 threads)
// Targets UniRig's 16,704 calls of m=16, n=1024, k=1024 (zero wasted M rows, 2x more blocks!).
// ============================================================================

template <typename InT, typename OutT, bool TransA, bool TransB>
__global__ void __launch_bounds__(64) gemm_mma_b16_small_m_kernel(
    int m, int n, int k,
    float alpha,
    const InT* __restrict__ A, int lda,
    const InT* __restrict__ B, int ldb,
    float beta,
    OutT* __restrict__ C, int ldc
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int BK_PAD = 40;

    __shared__ uint16_t sA[BM][BK_PAD];
    __shared__ uint16_t sB[BN][BK_PAD];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;  // 0..63
    const int warp_id = tid >> 5; // 0 or 1
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp_id * 16;  // each warp computes 16 x 16 = 1 x 2 m16n8 tiles

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int k0 = 0; k0 < k; k0 += BK) {
        // Load A: 16 x 32 = 512 elements, 64 threads -> 8 elements/thread
        if constexpr (TransA) {
            const int r = tid >> 2;       // 0..15
            const int c = (tid & 3) << 3; // 0, 8, 16, 24
            const int gr = bm + r;
            const int gk = k0 + c;
            if (gr < m && gk + 8 <= k && ((reinterpret_cast<uintptr_t>(A + (size_t)gr * lda + gk) & 15) == 0)) {
                *reinterpret_cast<uint4*>(&sA[r][c]) = *reinterpret_cast<const uint4*>(A + (size_t)gr * lda + gk);
            } else {
                const InT* rp = (gr < m) ? (A + (size_t)gr * lda) : nullptr;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sA[r][c + e] = (rp && gk + e < k) ? to_bits(rp[gk + e]) : 0;
            }
        } else {
            // A[row + p * lda]: 64 threads = 32 k-cols x 2 halves of 8 M-rows
            const int c = tid >> 1;       // 0..31 (K)
            const int r0 = (tid & 1) << 3;// 0 or 8 (M)
            const int gk = k0 + c;
            const InT* cp = (gk < k) ? (A + (size_t)gk * lda) : nullptr;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int gr = bm + r0 + e;
                sA[r0 + e][c] = (cp && gr < m) ? to_bits(cp[gr]) : 0;
            }
        }

        // Load B: 32 x 32 = 1024 elements, 64 threads -> 16 elements/thread
        if constexpr (!TransB) {
            const int r_base = tid >> 2;       // 0..15
            const int c = (tid & 3) << 3;      // 0, 8, 16, 24
#pragma unroll
            for (int dr = 0; dr < 32; dr += 16) {
                const int r = r_base + dr;
                const int gn = bn + r;
                const int gk = k0 + c;
                if (gn < n && gk + 8 <= k && ((reinterpret_cast<uintptr_t>(B + (size_t)gn * ldb + gk) & 15) == 0)) {
                    *reinterpret_cast<uint4*>(&sB[r][c]) = *reinterpret_cast<const uint4*>(B + (size_t)gn * ldb + gk);
                } else {
                    const InT* cp = (gn < n) ? (B + (size_t)gn * ldb) : nullptr;
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        sB[r][c + e] = (cp && gk + e < k) ? to_bits(cp[gk + e]) : 0;
                }
            }
        } else {
            const int c = tid >> 1;
            const int r_base = (tid & 1) << 4;
            const int gk = k0 + c;
            const InT* cp = (gk < k) ? (B + (size_t)gk * ldb) : nullptr;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const int gn = bn + r_base + e;
                sB[r_base + e][c] = (cp && gn < n) ? to_bits(cp[gn]) : 0;
            }
        }

        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + tid4 * 2;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[group][k_off]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[group + 8][k_off]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[group][k_off + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[group + 8][k_off + 8]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int cn = wn + ni * 8 + group;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[cn][k_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[cn][k_off + 8]);
                mma_m16n8k16<InT>(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int r0 = bm + group;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = bn + wn + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        if (r0 < m) {
            if (c0 < n) {
                float v = alpha * acc[ni][0];
                if (beta != 0.0f) v += beta * to_f32(C[(size_t)r0 + (size_t)c0 * ldc]);
                C[(size_t)r0 + (size_t)c0 * ldc] = from_f32<OutT>(v);
            }
            if (c1 < n) {
                float v = alpha * acc[ni][1];
                if (beta != 0.0f) v += beta * to_f32(C[(size_t)r0 + (size_t)c1 * ldc]);
                C[(size_t)r0 + (size_t)c1 * ldc] = from_f32<OutT>(v);
            }
        }
        if (r1 < m) {
            if (c0 < n) {
                float v = alpha * acc[ni][2];
                if (beta != 0.0f) v += beta * to_f32(C[(size_t)r1 + (size_t)c0 * ldc]);
                C[(size_t)r1 + (size_t)c0 * ldc] = from_f32<OutT>(v);
            }
            if (c1 < n) {
                float v = alpha * acc[ni][3];
                if (beta != 0.0f) v += beta * to_f32(C[(size_t)r1 + (size_t)c1 * ldc]);
                C[(size_t)r1 + (size_t)c1 * ldc] = from_f32<OutT>(v);
            }
        }
    }
}

// ============================================================================
// KERNEL 1B: Fast GEMV for FP16/BF16 when n <= 4 (e.g. structure/shape/texture flow t_emb)
// ============================================================================

template <typename InT, typename OutT, bool TransA, bool TransB>
__global__ void __launch_bounds__(256) gemv_b16_kernel(
    int m, int n, int k,
    float alpha,
    const InT* __restrict__ A, int lda,
    const InT* __restrict__ B, int ldb,
    float beta,
    OutT* __restrict__ C, int ldc
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int col = blockIdx.y;
    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int p = lane; p < k; p += 32) {
        const float a = TransA ? to_f32(A[(size_t)p + (size_t)row * lda])
                               : to_f32(A[(size_t)row + (size_t)p * lda]);
        const float b = TransB ? to_f32(B[(size_t)col + (size_t)p * ldb])
                               : to_f32(B[(size_t)p + (size_t)col * ldb]);
        sum = fmaf(a, b, sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
    }
    if (lane == 0) {
        float v = alpha * sum;
        if (beta != 0.0f) v += beta * to_f32(C[(size_t)row + (size_t)col * ldc]);
        C[(size_t)row + (size_t)col * ldc] = from_f32<OutT>(v);
    }
}

// ============================================================================
// KERNEL 2A: TF32 Tensor-Core MMA GEMM (64x64x16, 4 warps = 128 threads)
// Used when CUBLAS_COMPUTE_32F_FAST_TF32 is requested (e.g. UniMate CUDA graphs!).
// ============================================================================

template <bool TransA, bool TransB>
__global__ void __launch_bounds__(128) gemm_mma_tf32_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* __restrict__ C, int ldc
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int BK_PAD = 20;  // 20 u32s = 80 bytes -> bank-conflict-free!

    __shared__ uint32_t sA[BM][BK_PAD];
    __shared__ uint32_t sB[BN][BK_PAD];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int wm = (warp_id >> 1) * 32;
    const int wn = (warp_id & 1) * 32;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[mi][ni][e] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += BK) {
        // Load A: 64 x 16 = 1024 floats, 128 threads -> 8 floats/thread
        if constexpr (TransA) {
            const int r_base = tid >> 2;        // 0..31
            const int c_base = (tid & 3) << 2;  // 0, 4, 8, 12
#pragma unroll
            for (int dr = 0; dr < 64; dr += 32) {
                const int r = r_base + dr;
                const int gr = bm + r;
                const int gk = k0 + c_base;
                if (gr < m && gk + 4 <= k && ((reinterpret_cast<uintptr_t>(A + (size_t)gr * lda + gk) & 15) == 0)) {
                    float4 v = *reinterpret_cast<const float4*>(A + (size_t)gr * lda + gk);
                    sA[r][c_base + 0] = f32_to_tf32(v.x);
                    sA[r][c_base + 1] = f32_to_tf32(v.y);
                    sA[r][c_base + 2] = f32_to_tf32(v.z);
                    sA[r][c_base + 3] = f32_to_tf32(v.w);
                } else {
                    const float* rp = (gr < m) ? (A + (size_t)gr * lda) : nullptr;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        sA[r][c_base + e] = (rp && gk + e < k) ? f32_to_tf32(rp[gk + e]) : 0u;
                }
            }
        } else {
            const int c = tid >> 3;             // 0..15
            const int r_base = (tid & 7) << 3;  // 0..56
            const int gk = k0 + c;
            const float* cp = (gk < k) ? (A + (size_t)gk * lda) : nullptr;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int gr = bm + r_base + e;
                sA[r_base + e][c] = (cp && gr < m) ? f32_to_tf32(cp[gr]) : 0u;
            }
        }

        // Load B: 64 x 16 -> sB[n][k]
        if constexpr (!TransB) {
            const int r_base = tid >> 2;
            const int c_base = (tid & 3) << 2;
#pragma unroll
            for (int dr = 0; dr < 64; dr += 32) {
                const int r = r_base + dr;
                const int gn = bn + r;
                const int gk = k0 + c_base;
                if (gn < n && gk + 4 <= k && ((reinterpret_cast<uintptr_t>(B + (size_t)gn * ldb + gk) & 15) == 0)) {
                    float4 v = *reinterpret_cast<const float4*>(B + (size_t)gn * ldb + gk);
                    sB[r][c_base + 0] = f32_to_tf32(v.x);
                    sB[r][c_base + 1] = f32_to_tf32(v.y);
                    sB[r][c_base + 2] = f32_to_tf32(v.z);
                    sB[r][c_base + 3] = f32_to_tf32(v.w);
                } else {
                    const float* cp = (gn < n) ? (B + (size_t)gn * ldb) : nullptr;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        sB[r][c_base + e] = (cp && gk + e < k) ? f32_to_tf32(cp[gk + e]) : 0u;
                }
            }
        } else {
            const int c = tid >> 3;
            const int r_base = (tid & 7) << 3;
            const int gk = k0 + c;
            const float* cp = (gk < k) ? (B + (size_t)gk * ldb) : nullptr;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int gn = bn + r_base + e;
                sB[r_base + e][c] = (cp && gn < n) ? f32_to_tf32(cp[gn]) : 0u;
            }
        }

        __syncthreads();

        // 2 K-steps of 8 (BK = 16)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 8 + tid4;
            uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + group;
                const int r1 = r0 + 8;
                a_frag[mi][0] = sA[r0][k_off];
                a_frag[mi][1] = sA[r1][k_off];
                a_frag[mi][2] = sA[r0][k_off + 4];
                a_frag[mi][3] = sA[r1][k_off + 4];
            }
            uint32_t b_frag[4][2];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cn = wn + ni * 8 + group;
                b_frag[ni][0] = sB[cn][k_off];
                b_frag[ni][1] = sB[cn][k_off + 4];
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k8_tf32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wm + mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wn + ni * 8 + tid4 * 2;
            const int c1 = c0 + 1;
            if (r0 < m) {
                if (c0 < n) {
                    float* dst = C + (size_t)r0 + (size_t)c0 * ldc;
                    *dst = (beta != 0.0f) ? (alpha * acc[mi][ni][0] + beta * (*dst)) : (alpha * acc[mi][ni][0]);
                }
                if (c1 < n) {
                    float* dst = C + (size_t)r0 + (size_t)c1 * ldc;
                    *dst = (beta != 0.0f) ? (alpha * acc[mi][ni][1] + beta * (*dst)) : (alpha * acc[mi][ni][1]);
                }
            }
            if (r1 < m) {
                if (c0 < n) {
                    float* dst = C + (size_t)r1 + (size_t)c0 * ldc;
                    *dst = (beta != 0.0f) ? (alpha * acc[mi][ni][2] + beta * (*dst)) : (alpha * acc[mi][ni][2]);
                }
                if (c1 < n) {
                    float* dst = C + (size_t)r1 + (size_t)c1 * ldc;
                    *dst = (beta != 0.0f) ? (alpha * acc[mi][ni][3] + beta * (*dst)) : (alpha * acc[mi][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2: High-Performance Tiled F32 GEMM (64x64x16, 16x16 threads, 4x4 reg tile)
// Supports Split-K via gridDim.z > 1 (when gridDim.z > 1, C is pre-scaled and we atomicAdd).
// ============================================================================

__global__ void scale_c_f32_kernel(float* __restrict__ C, int m, int n, int ldc, float beta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m * n;
    if (idx >= total) return;
    const int row = idx % m;
    const int col = idx / m;
    float* p = C + (size_t)row + (size_t)col * ldc;
    *p = (beta == 0.0f) ? 0.0f : (*p * beta);
}

template <bool TransA, bool TransB, bool SplitK>
__global__ void __launch_bounds__(256) gemm_f32_tiled_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* __restrict__ C, int ldc
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;

    __shared__ float sA[BK][BM + 4];
    __shared__ float sB[BK][BN + 4];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;  // 0..255
    const int tx = tid & 15;      // 0..15 -> 4 rows in M
    const int ty = tid >> 4;      // 0..15 -> 4 cols in N

    int k_start = 0;
    int k_end = k;
    if constexpr (SplitK) {
        const int splits = gridDim.z;
        const int sz = ((k + splits - 1) / splits + BK - 1) & ~(BK - 1);
        k_start = blockIdx.z * sz;
        k_end = min(k, k_start + sz);
        if (k_start >= k_end) return;
    }

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        // Load A: 64 x 16 = 1024 floats, 256 threads -> 4 floats/thread
        if constexpr (TransA) {
            // A[p + row * lda], K-contiguous: 16 threads along K, 16 along M (4x)
            const int kp = tid & 15;
            const int mr0 = tid >> 4;
#pragma unroll
            for (int d = 0; d < 64; d += 16) {
                const int mr = mr0 + d;
                const int gr = bm + mr;
                const int gk = k0 + kp;
                sA[kp][mr] = (gr < m && gk < k_end) ? A[(size_t)gk + (size_t)gr * lda] : 0.0f;
            }
        } else {
            // A[row + p * lda], M-contiguous: 64 threads along M, 4 along K (4x)
            const int mr = tid & 63;
            const int kp0 = tid >> 6;
#pragma unroll
            for (int d = 0; d < 16; d += 4) {
                const int kp = kp0 + d;
                const int gr = bm + mr;
                const int gk = k0 + kp;
                sA[kp][mr] = (gr < m && gk < k_end) ? A[(size_t)gr + (size_t)gk * lda] : 0.0f;
            }
        }

        // Load B: 16 x 64 = 1024 floats, 256 threads -> 4 floats/thread
        if constexpr (!TransB) {
            // B[p + col * ldb], K-contiguous: 16 threads along K, 16 along N (4x)
            const int kp = tid & 15;
            const int nc0 = tid >> 4;
#pragma unroll
            for (int d = 0; d < 64; d += 16) {
                const int nc = nc0 + d;
                const int gn = bn + nc;
                const int gk = k0 + kp;
                sB[kp][nc] = (gn < n && gk < k_end) ? B[(size_t)gk + (size_t)gn * ldb] : 0.0f;
            }
        } else {
            // B[col + p * ldb], N-contiguous: 64 threads along N, 4 along K (4x)
            const int nc = tid & 63;
            const int kp0 = tid >> 6;
#pragma unroll
            for (int d = 0; d < 16; d += 4) {
                const int kp = kp0 + d;
                const int gn = bn + nc;
                const int gk = k0 + kp;
                sB[kp][nc] = (gn < n && gk < k_end) ? B[(size_t)gn + (size_t)gk * ldb] : 0.0f;
            }
        }

        __syncthreads();

#pragma unroll
        for (int p = 0; p < BK; ++p) {
            float a_reg[4];
            float b_reg[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = sA[p][tx * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = sB[p][ty * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = bn + ty * 4 + j;
        if (gc >= n) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = bm + tx * 4 + i;
            if (gr >= m) continue;
            float* dst = C + (size_t)gr + (size_t)gc * ldc;
            if constexpr (SplitK) {
                atomicAdd(dst, alpha * acc[i][j]);
            } else {
                float v = alpha * acc[i][j];
                if (beta != 0.0f) v += beta * (*dst);
                *dst = v;
            }
        }
    }
}

// ============================================================================
// KERNEL 3: Fast Skinny-N F32 GEMM (n <= 16, e.g. UniRig m1024 n15 k1024/4096)
// Each warp computes 1 row of M across all n <= 16 columns, reading A ONCE along K!
// ============================================================================

template <bool TransA, bool TransB>
__global__ void __launch_bounds__(256) gemm_f32_skinny_n_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* __restrict__ C, int ldc
) {
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= m) return;

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

    if constexpr (TransA && !TransB) {
        if ((k & 3) == 0 && (lda & 3) == 0 && (ldb & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(A) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(B) & 15) == 0)) {
            const float4* a4 = reinterpret_cast<const float4*>(A + (size_t)row * lda);
            const int k4 = k >> 2;
            const int ldb4 = ldb >> 2;
            const float4* b4 = reinterpret_cast<const float4*>(B);
            for (int p = lane; p < k4; p += 32) {
                const float4 av = a4[p];
                for (int j = 0; j < n; ++j) {
                    const float4 bv = b4[p + (size_t)j * ldb4];
                    float s = acc[j];
                    s = fmaf(av.x, bv.x, s);
                    s = fmaf(av.y, bv.y, s);
                    s = fmaf(av.z, bv.z, s);
                    s = fmaf(av.w, bv.w, s);
                    acc[j] = s;
                }
            }
        } else {
            for (int p = lane; p < k; p += 32) {
                const float a = A[(size_t)p + (size_t)row * lda];
                for (int j = 0; j < n; ++j) {
                    acc[j] = fmaf(a, B[(size_t)p + (size_t)j * ldb], acc[j]);
                }
            }
        }
    } else {
        for (int p = lane; p < k; p += 32) {
            const float a = TransA ? A[(size_t)p + (size_t)row * lda]
                                   : A[(size_t)row + (size_t)p * lda];
            for (int j = 0; j < n; ++j) {
                const float b = TransB ? B[(size_t)j + (size_t)p * ldb]
                                       : B[(size_t)p + (size_t)j * ldb];
                acc[j] = fmaf(a, b, acc[j]);
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        float sum = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, off);
        }
        if (lane == 0) {
            float* dst = C + (size_t)row + (size_t)j * ldc;
            float v = alpha * sum;
            if (beta != 0.0f) v += beta * (*dst);
            *dst = v;
        }
    }
}

// ============================================================================
// KERNEL 4: Batched SGEMM (pointer-array and strided-batched)
// Specialized fast path for n == 1, TransA == true (100% of UniRig batched calls!)
// ============================================================================

__global__ void __launch_bounds__(256) sgemm_batched_gemv_tn_kernel(
    int m, int k,
    float alpha,
    const float* const* __restrict__ Aarray, int lda,
    const float* const* __restrict__ Barray,
    float beta,
    float* const* __restrict__ Carray,
    int batchCount
) {
    const int b = blockIdx.y;
    if (b >= batchCount) return;

    const float* __restrict__ A = Aarray[b];
    const float* __restrict__ B = Barray[b];
    float* __restrict__ C = Carray[b];

    // Cache B vector in shared memory when k <= 1024
    __shared__ float sB[1024];
    const bool cached = (k <= 1024);
    if (cached) {
        for (int p = threadIdx.x; p < k; p += blockDim.x) {
            sB[p] = B[p];
        }
        __syncthreads();
    }

    const int half_id = threadIdx.x >> 4;  // 0..15
    const int hlane = threadIdx.x & 15;    // 0..15
    const int row = blockIdx.x * 16 + half_id;
    if (row >= m) return;

    const float* a_row = A + (size_t)row * lda;
    float sum = 0.0f;
    if (cached && (k & 3) == 0 && (lda & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(a_row) & 15) == 0)) {
        const float4* a4 = reinterpret_cast<const float4*>(a_row);
        const float4* b4 = reinterpret_cast<const float4*>(sB);
        const int k4 = k >> 2;
        for (int p = hlane; p < k4; p += 16) {
            const float4 av = a4[p];
            const float4 bv = b4[p];
            sum = fmaf(av.x, bv.x, sum);
            sum = fmaf(av.y, bv.y, sum);
            sum = fmaf(av.z, bv.z, sum);
            sum = fmaf(av.w, bv.w, sum);
        }
    } else if (cached) {
        for (int p = hlane; p < k; p += 16) {
            sum = fmaf(a_row[p], sB[p], sum);
        }
    } else {
        for (int p = hlane; p < k; p += 16) {
            sum = fmaf(a_row[p], B[p], sum);
        }
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off, 16);
    }
    if (hlane == 0) {
        float v = alpha * sum;
        if (beta != 0.0f) v += beta * C[row];
        C[row] = v;
    }
}

template <bool TransA, bool TransB, bool Strided>
__global__ void __launch_bounds__(256) sgemm_batched_tiled_kernel(
    int m, int n, int k,
    float alpha,
    const float* const* __restrict__ Aarray, const float* __restrict__ Abase, int lda, long long strideA,
    const float* const* __restrict__ Barray, const float* __restrict__ Bbase, int ldb, long long strideB,
    float beta,
    float* const* __restrict__ Carray, float* __restrict__ Cbase, int ldc, long long strideC,
    int batchCount
) {
    const int b = blockIdx.z;
    if (b >= batchCount) return;

    const float* __restrict__ A = Strided ? (Abase + (size_t)b * strideA) : Aarray[b];
    const float* __restrict__ B = Strided ? (Bbase + (size_t)b * strideB) : Barray[b];
    float* __restrict__ C = Strided ? (Cbase + (size_t)b * strideC) : Carray[b];

    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 16;
    __shared__ float sA[BK][BM + 4];
    __shared__ float sB[BK][BN + 4];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;  // 0..255
    const int tx = tid & 15;      // 0..15 -> 2 rows in M
    const int ty = tid >> 4;      // 0..15 -> 2 cols in N

    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};

    for (int k0 = 0; k0 < k; k0 += BK) {
        // 32 x 16 = 512 elements, 256 threads -> 2 elements/thread
        for (int e = 0; e < 2; ++e) {
            const int idx = tid + e * 256;
            const int r = idx & 31;
            const int p = idx >> 5;
            const int gr = bm + r;
            const int gn = bn + r;
            const int gk = k0 + p;
            sA[p][r] = (gr < m && gk < k)
                ? (TransA ? A[(size_t)gk + (size_t)gr * lda] : A[(size_t)gr + (size_t)gk * lda])
                : 0.0f;
            sB[p][r] = (gn < n && gk < k)
                ? (TransB ? B[(size_t)gn + (size_t)gk * ldb] : B[(size_t)gk + (size_t)gn * ldb])
                : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < BK; ++p) {
            const float a0 = sA[p][tx * 2 + 0];
            const float a1 = sA[p][tx * 2 + 1];
            const float b0 = sB[p][ty * 2 + 0];
            const float b1 = sB[p][ty * 2 + 1];
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    for (int j = 0; j < 2; ++j) {
        const int gc = bn + ty * 2 + j;
        if (gc >= n) continue;
        for (int i = 0; i < 2; ++i) {
            const int gr = bm + tx * 2 + i;
            if (gr >= m) continue;
            float* dst = C + (size_t)gr + (size_t)gc * ldc;
            float v = alpha * acc[i][j];
            if (beta != 0.0f) v += beta * (*dst);
            *dst = v;
        }
    }
}

// ============================================================================
// Dispatchers
// ============================================================================

inline cudaStream_t handle_stream(cublasHandle_t h) {
    if (!h) return nullptr;
    return reinterpret_cast<const BlasHandle*>(h)->stream;
}

template <typename InT, typename OutT>
cublasStatus_t launch_gemm_b16(
    cudaStream_t stream,
    bool ta, bool tb,
    int m, int n, int k,
    float alpha,
    const void* A, int lda,
    const void* B, int ldb,
    float beta,
    void* C, int ldc
) {
    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;
    const auto* a_ptr = static_cast<const InT*>(A);
    const auto* b_ptr = static_cast<const InT*>(B);
    auto* c_ptr = static_cast<OutT*>(C);

    // Use GEMV fast path for n <= 4
    if (n <= 4) {
        dim3 grid((m + 7) / 8, n);
        dim3 block(256);
        if (ta && !tb) gemv_b16_kernel<InT, OutT, true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else if (!ta && !tb) gemv_b16_kernel<InT, OutT, false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else if (ta && tb) gemv_b16_kernel<InT, OutT, true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else gemv_b16_kernel<InT, OutT, false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    // Small-M MMA fast path (m <= 16, n >= 64)
    if (m <= 16 && n >= 64) {
        dim3 grid(1, (n + 31) / 32);
        dim3 block(64);
        if (ta && !tb) gemm_mma_b16_small_m_kernel<InT, OutT, true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else if (!ta && !tb) gemm_mma_b16_small_m_kernel<InT, OutT, false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else if (ta && tb) gemm_mma_b16_small_m_kernel<InT, OutT, true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        else gemm_mma_b16_small_m_kernel<InT, OutT, false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    dim3 grid((m + 63) / 64, (n + 63) / 64);
    dim3 block(128);
    if (ta && !tb) gemm_mma_b16_kernel<InT, OutT, true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
    else if (!ta && !tb) gemm_mma_b16_kernel<InT, OutT, false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
    else if (ta && tb) gemm_mma_b16_kernel<InT, OutT, true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
    else gemm_mma_b16_kernel<InT, OutT, false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t launch_gemm_f32(
    cudaStream_t stream,
    bool ta, bool tb,
    int m, int n, int k,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    bool allow_tf32 = false
) {
    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;

    // Skinny-N fast path (n <= 16)
    if (n <= 16) {
        dim3 grid((m + 7) / 8);
        dim3 block(256);
        if (ta && !tb) gemm_f32_skinny_n_kernel<true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else if (!ta && !tb) gemm_f32_skinny_n_kernel<false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else if (ta && tb) gemm_f32_skinny_n_kernel<true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else gemm_f32_skinny_n_kernel<false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    const int gm = (m + 63) / 64;
    const int gn = (n + 63) / 64;

    // TF32 Tensor-Core MMA fast path when requested (4x SIMT F32 throughput!)
    if (allow_tf32 && k >= 32) {
        dim3 grid(gm, gn);
        dim3 block(128);
        if (ta && !tb) gemm_mma_tf32_kernel<true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else if (!ta && !tb) gemm_mma_tf32_kernel<false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else if (ta && tb) gemm_mma_tf32_kernel<true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        else gemm_mma_tf32_kernel<false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    // Split-K when M*N tiles underutilize GPU SMs and K is large (e.g., m384 n256 k10368)
    int splits = 1;
    if (gm * gn <= 64 && k >= 2048) {
        splits = (k >= 6144) ? 8 : 4;
    }

    if (splits > 1) {
        const int total = m * n;
        scale_c_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(C, m, n, ldc, beta);
        dim3 grid(gm, gn, splits);
        dim3 block(256);
        if (ta && !tb) gemm_f32_tiled_kernel<true, false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, 0.0f, C, ldc);
        else if (!ta && !tb) gemm_f32_tiled_kernel<false, false, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, 0.0f, C, ldc);
        else if (ta && tb) gemm_f32_tiled_kernel<true, true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, 0.0f, C, ldc);
        else gemm_f32_tiled_kernel<false, true, true><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, 0.0f, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    dim3 grid(gm, gn);
    dim3 block(256);
    if (ta && !tb) gemm_f32_tiled_kernel<true, false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    else if (!ta && !tb) gemm_f32_tiled_kernel<false, false, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    else if (ta && tb) gemm_f32_tiled_kernel<true, true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    else gemm_f32_tiled_kernel<false, true, false><<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

float read_scalar(const void* ptr, cublasComputeType_t compute) {
    if (!ptr) return 0.0f;
    if (compute == CUBLAS_COMPUTE_16F || compute == CUBLAS_COMPUTE_16F_PEDANTIC) {
        return __half2float(*static_cast<const __half*>(ptr));
    }
    if (compute == CUBLAS_COMPUTE_64F || compute == CUBLAS_COMPUTE_64F_PEDANTIC) {
        return static_cast<float>(*static_cast<const double*>(ptr));
    }
    return *static_cast<const float*>(ptr);
}

cublasStatus_t dispatch_gemm_ex(
    cudaStream_t stream,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    float alpha,
    const void* A, cudaDataType Atype, int lda,
    const void* B, cudaDataType Btype, int ldb,
    float beta,
    void* C, cudaDataType Ctype, int ldc,
    cublasComputeType_t computeType = CUBLAS_COMPUTE_32F
) {
    const bool ta = (transa != CUBLAS_OP_N);
    const bool tb = (transb != CUBLAS_OP_N);
    const bool allow_tf32 = (computeType == CUBLAS_COMPUTE_32F_FAST_TF32);

    if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
        return launch_gemm_f32(stream, ta, tb, m, n, k, alpha,
            static_cast<const float*>(A), lda, static_cast<const float*>(B), ldb,
            beta, static_cast<float*>(C), ldc, allow_tf32);
    }
    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F) {
        if (Ctype == CUDA_R_16F) return launch_gemm_b16<__half, __half>(stream, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        if (Ctype == CUDA_R_32F) return launch_gemm_b16<__half, float>(stream, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF) {
        if (Ctype == CUDA_R_16BF) return launch_gemm_b16<__nv_bfloat16, __nv_bfloat16>(stream, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        if (Ctype == CUDA_R_32F) return launch_gemm_b16<__nv_bfloat16, float>(stream, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    std::fprintf(stderr, "[qf-gemm] unsupported dtype combo A=%d B=%d C=%d\n", (int)Atype, (int)Btype, (int)Ctype);
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

}  // namespace qf_blas

// ============================================================================
// Exported C API: 10 Legacy cuBLAS + 15 cuBLASLt symbols
// ============================================================================

extern "C" {

cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = reinterpret_cast<cublasHandle_t>(new qf_blas::BlasHandle());
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle) {
    delete reinterpret_cast<qf_blas::BlasHandle*>(handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    reinterpret_cast<qf_blas::BlasHandle*>(handle)->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    reinterpret_cast<qf_blas::BlasHandle*>(handle)->math_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasGetProperty(libraryPropertyType type, int* value) {
    if (!value) return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
        case MAJOR_VERSION: *value = 13; break;
        case MINOR_VERSION: *value = 1; break;
        case PATCH_LEVEL:   *value = 0; break;
        default:            *value = 0; break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSgemm_v2(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* alpha, const float* A, int lda,
    const float* B, int ldb,
    const float* beta, float* C, int ldc
) {
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    return qf_blas::launch_gemm_f32(
        qf_blas::handle_stream(handle),
        transa != CUBLAS_OP_N, transb != CUBLAS_OP_N,
        m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
}

cublasStatus_t CUBLASWINAPI cublasSgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* const Aarray[], int lda,
    const float* const Barray[], int ldb,
    const float* beta,
    float* const Carray[], int ldc,
    int batchCount
) {
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    cudaStream_t stream = qf_blas::handle_stream(handle);
    const bool ta = (transa != CUBLAS_OP_N);
    const bool tb = (transb != CUBLAS_OP_N);

    if (ta && !tb && n == 1) {
        dim3 grid((m + 15) / 16, batchCount);
        qf_blas::sgemm_batched_gemv_tn_kernel<<<grid, 256, 0, stream>>>(
            m, k, *alpha, Aarray, lda, Barray, *beta, Carray, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    dim3 grid((m + 31) / 32, (n + 31) / 32, batchCount);
    if (ta && !tb)
        qf_blas::sgemm_batched_tiled_kernel<true, false, false><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, Aarray, nullptr, lda, 0, Barray, nullptr, ldb, 0, *beta, Carray, nullptr, ldc, 0, batchCount);
    else if (!ta && !tb)
        qf_blas::sgemm_batched_tiled_kernel<false, false, false><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, Aarray, nullptr, lda, 0, Barray, nullptr, ldb, 0, *beta, Carray, nullptr, ldc, 0, batchCount);
    else if (ta && tb)
        qf_blas::sgemm_batched_tiled_kernel<true, true, false><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, Aarray, nullptr, lda, 0, Barray, nullptr, ldb, 0, *beta, Carray, nullptr, ldc, 0, batchCount);
    else
        qf_blas::sgemm_batched_tiled_kernel<false, true, false><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, Aarray, nullptr, lda, 0, Barray, nullptr, ldb, 0, *beta, Carray, nullptr, ldc, 0, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* A, int lda, long long int strideA,
    const float* B, int ldb, long long int strideB,
    const float* beta,
    float* C, int ldc, long long int strideC,
    int batchCount
) {
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    cudaStream_t stream = qf_blas::handle_stream(handle);
    const bool ta = (transa != CUBLAS_OP_N);
    const bool tb = (transb != CUBLAS_OP_N);
    dim3 grid((m + 31) / 32, (n + 31) / 32, batchCount);
    if (ta && !tb)
        qf_blas::sgemm_batched_tiled_kernel<true, false, true><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, nullptr, A, lda, strideA, nullptr, B, ldb, strideB, *beta, nullptr, C, ldc, strideC, batchCount);
    else if (!ta && !tb)
        qf_blas::sgemm_batched_tiled_kernel<false, false, true><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, nullptr, A, lda, strideA, nullptr, B, ldb, strideB, *beta, nullptr, C, ldc, strideC, batchCount);
    else if (ta && tb)
        qf_blas::sgemm_batched_tiled_kernel<true, true, true><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, nullptr, A, lda, strideA, nullptr, B, ldb, strideB, *beta, nullptr, C, ldc, strideC, batchCount);
    else
        qf_blas::sgemm_batched_tiled_kernel<false, true, true><<<grid, 256, 0, stream>>>(
            m, n, k, *alpha, nullptr, A, lda, strideA, nullptr, B, ldb, strideB, *beta, nullptr, C, ldc, strideC, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasGemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType Atype, int lda,
    const void* B, cudaDataType Btype, int ldb,
    const void* beta,
    void* C, cudaDataType Ctype, int ldc,
    cublasComputeType_t computeType, cublasGemmAlgo_t /*algo*/
) {
    const float a_val = qf_blas::read_scalar(alpha, computeType);
    const float b_val = qf_blas::read_scalar(beta, computeType);
    return qf_blas::dispatch_gemm_ex(
        qf_blas::handle_stream(handle), transa, transb, m, n, k,
        a_val, A, Atype, lda, B, Btype, ldb, b_val, C, Ctype, ldc, computeType);
}

cublasStatus_t CUBLASWINAPI cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType Atype, int lda, long long int strideA,
    const void* B, cudaDataType Btype, int ldb, long long int strideB,
    const void* beta,
    void* C, cudaDataType Ctype, int ldc, long long int strideC,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t /*algo*/
) {
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    const float a_val = qf_blas::read_scalar(alpha, computeType);
    const float b_val = qf_blas::read_scalar(beta, computeType);
    if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
        return cublasSgemmStridedBatched(
            handle, transa, transb, m, n, k, &a_val,
            static_cast<const float*>(A), lda, strideA,
            static_cast<const float*>(B), ldb, strideB,
            &b_val, static_cast<float*>(C), ldc, strideC, batchCount);
    }
    auto elem_bytes = [](cudaDataType t) -> size_t {
        if (t == CUDA_R_16F || t == CUDA_R_16BF) return 2;
        if (t == CUDA_R_32F || t == CUDA_R_32I) return 4;
        return 1;
    };
    const size_t sa = elem_bytes(Atype), sb = elem_bytes(Btype), sc = elem_bytes(Ctype);
    cudaStream_t stream = qf_blas::handle_stream(handle);
    for (int b = 0; b < batchCount; ++b) {
        auto st = qf_blas::dispatch_gemm_ex(
            stream, transa, transb, m, n, k, a_val,
            static_cast<const char*>(A) + (size_t)b * strideA * sa, Atype, lda,
            static_cast<const char*>(B) + (size_t)b * strideB * sb, Btype, ldb,
            b_val,
            static_cast<char*>(C) + (size_t)b * strideC * sc, Ctype, ldc);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ---------------- cuBLASLt (15 symbols) ----------------

cublasStatus_t CUBLASWINAPI cublasLtCreate(cublasLtHandle_t* lightHandle) {
    if (!lightHandle) return CUBLAS_STATUS_INVALID_VALUE;
    *lightHandle = reinterpret_cast<cublasLtHandle_t>(new qf_blas::LtHandle());
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtDestroy(cublasLtHandle_t lightHandle) {
    delete reinterpret_cast<qf_blas::LtHandle*>(lightHandle);
    return CUBLAS_STATUS_SUCCESS;
}

const char* CUBLASWINAPI cublasLtGetStatusName(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
        default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

size_t CUBLASWINAPI cublasLtGetVersion(void) {
    return 130100;
}

cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutCreate(
    cublasLtMatrixLayout_t* matLayout, cudaDataType type, uint64_t rows, uint64_t cols, int64_t ld
) {
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    auto* l = new qf_blas::LtLayout();
    l->type = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    *matLayout = reinterpret_cast<cublasLtMatrixLayout_t>(l);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    delete reinterpret_cast<qf_blas::LtLayout*>(matLayout);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescCreate(
    cublasLtMatmulDesc_t* matmulDesc, cublasComputeType_t computeType, cudaDataType_t scaleType
) {
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* d = new qf_blas::LtMatmulDesc();
    d->compute = computeType;
    d->scale = scaleType;
    *matmulDesc = reinterpret_cast<cublasLtMatmulDesc_t>(d);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    delete reinterpret_cast<qf_blas::LtMatmulDesc*>(matmulDesc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescSetAttribute(
    cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes
) {
    if (!matmulDesc || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    auto* d = reinterpret_cast<qf_blas::LtMatmulDesc*>(matmulDesc);
    if (attr == CUBLASLT_MATMUL_DESC_TRANSA && sizeInBytes >= sizeof(cublasOperation_t)) {
        std::memcpy(&d->transa, buf, sizeof(cublasOperation_t));
    } else if (attr == CUBLASLT_MATMUL_DESC_TRANSB && sizeInBytes >= sizeof(cublasOperation_t)) {
        std::memcpy(&d->transb, buf, sizeof(cublasOperation_t));
    } else if (attr == CUBLASLT_MATMUL_DESC_EPILOGUE && sizeInBytes >= sizeof(cublasLtEpilogue_t)) {
        std::memcpy(&d->epilogue, buf, sizeof(cublasLtEpilogue_t));
    } else if (attr == CUBLASLT_MATMUL_DESC_BIAS_POINTER && sizeInBytes >= sizeof(const void*)) {
        std::memcpy(&d->bias_ptr, buf, sizeof(const void*));
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    *pref = reinterpret_cast<cublasLtMatmulPreference_t>(new qf_blas::LtPreference());
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    delete reinterpret_cast<qf_blas::LtPreference*>(pref);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes
) {
    if (!pref || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    auto* p = reinterpret_cast<qf_blas::LtPreference*>(pref);
    if (attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && sizeInBytes >= sizeof(size_t)) {
        std::memcpy(&p->max_workspace, buf, sizeof(size_t));
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t /*lightHandle*/,
    cublasLtMatmulDesc_t /*operationDesc*/,
    cublasLtMatrixLayout_t /*Adesc*/, cublasLtMatrixLayout_t /*Bdesc*/,
    cublasLtMatrixLayout_t /*Cdesc*/, cublasLtMatrixLayout_t /*Ddesc*/,
    cublasLtMatmulPreference_t /*preference*/,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int* returnAlgoCount
) {
    if (!returnAlgoCount) return CUBLAS_STATUS_INVALID_VALUE;
    if (requestedAlgoCount <= 0 || !heuristicResultsArray) {
        *returnAlgoCount = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
    std::memset(&heuristicResultsArray[0], 0, sizeof(cublasLtMatmulHeuristicResult_t));
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].workspaceSize = 0;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulAlgoConfigGetAttribute(
    const cublasLtMatmulAlgo_t* /*algo*/,
    cublasLtMatmulAlgoConfigAttributes_t /*attr*/,
    void* buf, size_t sizeInBytes, size_t* sizeWritten
) {
    if (buf && sizeInBytes > 0) std::memset(buf, 0, sizeInBytes);
    if (sizeWritten) *sizeWritten = sizeInBytes;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmul(
    cublasLtHandle_t /*lightHandle*/,
    cublasLtMatmulDesc_t computeDesc,
    const void* alpha,
    const void* A, cublasLtMatrixLayout_t Adesc,
    const void* B, cublasLtMatrixLayout_t Bdesc,
    const void* beta,
    const void* C, cublasLtMatrixLayout_t /*Cdesc*/,
    void* D, cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t* /*algo*/,
    void* /*workspace*/, size_t /*workspaceSizeInBytes*/,
    cudaStream_t stream
) {
    if (!computeDesc || !Adesc || !Bdesc || !Ddesc) return CUBLAS_STATUS_INVALID_VALUE;
    const auto* d = reinterpret_cast<const qf_blas::LtMatmulDesc*>(computeDesc);
    const auto* la = reinterpret_cast<const qf_blas::LtLayout*>(Adesc);
    const auto* lb = reinterpret_cast<const qf_blas::LtLayout*>(Bdesc);
    const auto* ld = reinterpret_cast<const qf_blas::LtLayout*>(Ddesc);

    const int m = static_cast<int>(ld->rows);
    const int n = static_cast<int>(ld->cols);
    const int k = static_cast<int>(d->transa == CUBLAS_OP_N ? la->cols : la->rows);
    const float a_val = qf_blas::read_scalar(alpha, d->compute);
    const float b_val = qf_blas::read_scalar(beta, d->compute);

    if (C && D && C != D && b_val != 0.0f) {
        const size_t elem = (ld->type == CUDA_R_16F || ld->type == CUDA_R_16BF) ? 2 : 4;
        cudaMemcpyAsync(D, C, (size_t)ld->ld * ld->cols * elem, cudaMemcpyDeviceToDevice, stream);
    }

    return qf_blas::dispatch_gemm_ex(
        stream, d->transa, d->transb, m, n, k,
        a_val, A, la->type, static_cast<int>(la->ld),
        B, lb->type, static_cast<int>(lb->ld),
        b_val, D, ld->type, static_cast<int>(ld->ld));
}

}  // extern "C"
