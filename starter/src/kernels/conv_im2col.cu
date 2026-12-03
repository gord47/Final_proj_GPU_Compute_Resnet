// conv_im2col.cu - explicit im2col lowering followed by a naive GEMM with the fused epilogue (Tier 1 reference).
//   A[M][Kdim]  with M = B*OH*OW (one row per output pixel) and Kdim = k*k*C in (kh, kw, ci) order,
//   W[N][Kdim]  is the weight blob as stored ([co][kh][kw][ci]), so out[m][n] = sum_k A[m][k] * W[n][k].
// Both kernels are one-thread-per-element and read global memory only. The GEMM is MMULT v0 from L3;
// your SMEM-tiled / register-tiled GEMM drops in here first, and implicit GEMM (Tier 2) removes A altogether.
#include "kernels.h"
#include <algorithm>
//#define GEMM
template <typename T>
__global__ void im2col_kernel(ConvParams p, const T* __restrict__ in, T* __restrict__ A) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * Kdim) return;
    long long m = i / Kdim, kk = i % Kdim;
    int ci = (int)(kk % p.C);
    int kw = (int)((kk / p.C) % p.k);
    int kh = (int)(kk / ((long long)p.C * p.k));
    int ox = (int)(m % p.OW);
    int oy = (int)((m / p.OW) % p.OH);
    int b = (int)(m / ((long long)p.OW * p.OH));
    int iy = oy * p.s + kh - p.p, ix = ox * p.s + kw - p.p;
    bool valid = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W);
    A[i] = valid ? in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci] : from_f32<T>(0.0f);
}
#ifdef GEMM
template <typename T>
__global__ void gemm_naive_epilogue_kernel(long long M, int N, long long Kdim, const T* __restrict__ A, const T* __restrict__ W,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out, Epi epi) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int n = (int)(i % N);
    long long m = i / N;
    const T* a = A + m * Kdim;
    const T* w = W + (long long)n * Kdim;
    float acc = to_f32(bias[n]);
    for (long long kk = 0; kk < Kdim; ++kk) acc += to_f32(a[kk]) * to_f32(w[kk]);
    if (epi == Epi::AddRelu) acc += to_f32(skip[i]);
    if (epi != Epi::None) acc = fmaxf(acc, 0.0f);
    out[i] = from_f32<T>(acc);
}
template <typename T>
void launch_conv_im2col(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    LAUNCH(gemm_naive_epilogue_kernel<T>, grid1d(M * p.K), dim3(kDefaultBlock), M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}
#else
template <typename T>
__global__ void gemm_tiled_epilogue_kernel(long long M, int N, long long Kdim,
    const T* __restrict__ A,
    const T* __restrict__ W,
    const T* __restrict__ bias,
    const T* __restrict__ skip,
    T* __restrict__ out,
    Epi epi) {
    constexpr int TILE_SIZE = 32;
    // +1 padding spreads the rows of each tile across shared-memory banks
    __shared__ float tileA[TILE_SIZE][TILE_SIZE + 1];
    __shared__ float tileW[TILE_SIZE][TILE_SIZE + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int n = blockIdx.x * TILE_SIZE + tx;
    const long long numTiles = (Kdim + TILE_SIZE - 1) / TILE_SIZE;
    const long long m_stride = (long long)gridDim.y * TILE_SIZE;
    // Grid-stride loop along M ensures correctness even if M > 65535 * TILE_SIZE
    for (long long m_base = (long long)blockIdx.y * TILE_SIZE; m_base < M; m_base += m_stride) {
        const long long m = m_base + ty;
        float acc = 0.0f;
        for (long long t = 0; t < numTiles; ++t) {
            //Coalesced load of A[m][t * TILE_SIZE + tx]
            const long long kA = t * TILE_SIZE + tx;
            if (m < M && kA < Kdim) {
                tileA[ty][tx] = to_f32(A[m * Kdim + kA]);
            }
            else {
                tileA[ty][tx] = 0.0f;
            }
            //Coalesced load of W[blockIdx.x * TILE_SIZE + ty][t * TILE_SIZE + tx]
            //Stored as it is read(no transpose)
            const int w_row = blockIdx.x * TILE_SIZE + ty;
            const long long kW = t * TILE_SIZE + tx;
            if (w_row < N && kW < Kdim) {
                tileW[ty][tx] = to_f32(W[(long long)w_row * Kdim + kW]);
            }
            else {
                tileW[ty][tx] = 0.0f;
            }
            __syncthreads();

            //Partial dot product across the tile
            for (int kk = 0; kk < TILE_SIZE; ++kk) {
                acc += tileA[ty][kk] * tileW[tx][kk];
            }
            __syncthreads();
        }
        //Fused epilogue (bias + optional skip + optional ReLU)
        if (m < M && n < N) {
            const long long out_idx = m * (long long)N + n;
            acc += to_f32(bias[n]);
            if (epi == Epi::AddRelu) {
                acc += to_f32(skip[out_idx]);
            }
            if (epi != Epi::None) {
                acc = fmaxf(acc, 0.0f);
            }
            out[out_idx] = from_f32<T>(acc);
        }
    }
}
template <typename T>
void launch_conv_im2col(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out, T* scratchA) {
    long long Kdim = (long long)p.k * p.k * p.C;
    long long M = (long long)p.B * p.OH * p.OW;
    LAUNCH(im2col_kernel<T>, grid1d(M * Kdim), dim3(kDefaultBlock), p, in, scratchA);
    CUDA_CHECK(cudaGetLastError());
    constexpr int TILE = 32;                      // must equal the kernel's TILE_SIZE default
    dim3 block(TILE, TILE);
    dim3 grid((unsigned)((p.K + TILE - 1) / TILE),
        (unsigned)std::min<long long>((M + TILE - 1) / TILE, 65535));
    LAUNCH(gemm_tiled_epilogue_kernel<T>, grid, block, M, p.K, Kdim, (const T*)scratchA, w, bias, skip, out, p.epi);
    CUDA_CHECK(cudaGetLastError());
}
#endif
template void launch_conv_im2col<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
#endif