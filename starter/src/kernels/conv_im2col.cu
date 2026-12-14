// conv_im2col.cu - convolution kernels for the ResNet-18 engine.  `--conv im2col` runs the newest tier (Tier 3).
//
//   Tier 1 (TIER1_IM2COL): explicit im2col buffer A[M][Kdim] (M = B*OH*OW, Kdim = k*k*C, order (kh,kw,ci)) + SMEM-tiled GEMM
//                          against W[N][Kdim] (the weight blob as stored, [co][kh][kw][ci]).
//   Tier 2 (TIER2_IGEMM) : implicit GEMM: the A tile is gathered straight from the input, one output per thread.
//   Tier 3 (default)     : the Tier 2 kernel + register tiling (4 x 4 outputs per thread) + float4 global loads
//                          + conflict-free shared stores. Changes are marked [T3-1] .. [T3-3] in the kernel.
//
// Tier 2 and Tier 3 share the names conv_igemm_kernel / launch_conv_igemm. Define TIER2_IGEMM to build the Tier 2
// version instead of Tier 3. Define TIER1_IM2COL to build Tier 1 (and point the dispatch in executor.cu at
// launch_conv_im2col). Anything not selected is not compiled.
//#define TIER1_IM2COL
//#define TIER2_IGEMM

#include "kernels.h"
#include <algorithm>
#include <cstdint>
#include <type_traits>

// ====================================================== Tier 1 ======================================================
#ifdef TIER1_IM2COL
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
    constexpr int TILE_SIZE = 16;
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
        for (int t = 0; t < numTiles; ++t) {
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
#pragma unroll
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
    constexpr int TILE = 16;                      // must equal the kernel's TILE_SIZE default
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
#endif  // TIER1_IM2COL

// ============================================== Tier 2 / Tier 3 (implicit GEMM) ==============================================
#ifdef TIER2_IGEMM
// ---------------------------------------------------- Tier 2 ----------------------------------------------------
template <typename T, int TILE, Epi epi>
__global__ void __launch_bounds__(TILE* TILE)
conv_igemm_kernel(ConvParams p,
    const T* __restrict__ in,
    const T* __restrict__ w,      // [K][k*k*C]
    const T* __restrict__ bias,
    const T* skip,                // not restrict: may alias out
    T* out)
{
    // +1 padding keeps tileW[tx][kk] reads conflict-free
    constexpr int W_SHIFT = TILE + 4;
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileW[TILE][TILE + W_SHIFT];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int Kg = p.k * p.k * p.C;
    const int M = p.B * p.OH * p.OW;

    const int m = blockIdx.x * TILE + ty;       // this thread's output pixel (also its A-tile row)
    const int n = blockIdx.y * TILE + tx;       // this thread's output channel

    // ---- row part of the gather: computed once ----
    int iy0 = -(1 << 29), ix0 = 0;              // sentinel: always out of bounds when m >= M
    long long base = 0;
    if (m < M) {
        const int ox = m % p.OW, t = m / p.OW;
        const int oy = t % p.OH, b = t / p.OH;
        iy0 = oy * p.s - p.p;
        ix0 = ox * p.s - p.p;
        base = (long long)b * p.H * p.W * p.C;
    }

    // ---- column part: (kh, kw, ci) for kk = tx, advanced by TILE each step ----
    int ci = tx % p.C;
    int kw = (tx / p.C) % p.k;
    int kh = tx / (p.C * p.k);

    // W tile row loaded by this thread
    const int w_row = blockIdx.y * TILE + ty;

    float acc = 0.0f;

    for (int k0 = 0; k0 < Kg; k0 += TILE) {
        const bool kValid = (k0 + tx) < Kg;

        // A tile: implicit im2col gather (coalesced along ci)
        const int iy = iy0 + kh, ix = ix0 + kw;
        float a = 0.0f;
        if (kValid && (unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W)
            a = to_f32(in[base + ((long long)iy * p.W + ix) * p.C + ci]);
        tileA[ty][tx] = a;

        // W tile: dense, coalesced along kk
        tileW[ty][tx] = (kValid && w_row < p.K)
            ? to_f32(w[(long long)w_row * Kg + k0 + tx]) : 0.0f;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TILE; kk += 4) {
            const float4 a4 = *reinterpret_cast<const float4*>(&tileA[ty][kk]);
            const float4 w4 = *reinterpret_cast<const float4*>(&tileW[tx][kk]);
            acc = fmaf(a4.x, w4.x, acc);
            acc = fmaf(a4.y, w4.y, acc);
            acc = fmaf(a4.z, w4.z, acc);
            acc = fmaf(a4.w, w4.w, acc);
        }
        __syncthreads();

        // advance (kh, kw, ci) by TILE
        ci += TILE;
        while (ci >= p.C) { ci -= p.C; if (++kw == p.k) { kw = 0; ++kh; } }
    }

    // ---- fused epilogue: bias + (skip) + (ReLU) ----
    if (m < M && n < p.K) {
        const long long idx = (long long)m * p.K + n;
        float v = acc + to_f32(bias[n]);
        if constexpr (epi == Epi::AddRelu) v += to_f32(skip[idx]);
        if constexpr (epi != Epi::None)    v = fmaxf(v, 0.0f);
        out[idx] = from_f32<T>(v);
    }
}

template <typename T, int TILE>
static void launch_conv_igemm_impl(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    const long long M = (long long)p.B * p.OH * p.OW;
    dim3 block(TILE, TILE);
    dim3 grid((unsigned)((M + TILE - 1) / TILE), (unsigned)((p.K + TILE - 1) / TILE));
    switch (p.epi) {
    case Epi::None:    conv_igemm_kernel<T, TILE, Epi::None> << <grid, block >> > (p, in, w, bias, skip, out); break;
    case Epi::Relu:    conv_igemm_kernel<T, TILE, Epi::Relu> << <grid, block >> > (p, in, w, bias, skip, out); break;
    case Epi::AddRelu: conv_igemm_kernel<T, TILE, Epi::AddRelu> << <grid, block >> > (p, in, w, bias, skip, out); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_igemm(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    if (M >= 4096 && p.K >= 64) launch_conv_igemm_impl<T, 32>(p, in, w, bias, skip, out);
    else                        launch_conv_igemm_impl<T, 16>(p, in, w, bias, skip, out);
}

#else
// ---------------------------------------------------- Tier 3 ----------------------------------------------------
// This is the Tier 2 kernel plus three changes. Search for [T3-1], [T3-2], [T3-3] to see each one.
//
//   [T3-1] Register tiling / thread coarsening: every thread computes R x R = 4 x 4 outputs (T2: 1 output), so a block
//          of 16 x 16 threads computes a 64 x 64 piece of the output. Each value read from shared memory is used 4 times.
//   [T3-2] float4 global loads: a thread loads 4 consecutive k values at once (one 16-byte load). This needs
//          C % 4 == 0 (4 consecutive k = 4 channels of one pixel), fp32 and 16-byte aligned pointers, so the stem
//          (C = 3) uses 4 ordinary loads instead (VEC = false). Everything else in the kernel is the same for both.
//   [T3-3] Shared-memory stores without bank conflicts: which tile row a thread loads is chosen so that two rows
//          written at the same time are 4 rows apart (4 rows * 20 floats = 80 words -> banks 16 apart).
template <typename T, bool VEC, Epi epi>
__global__ void __launch_bounds__(256)
conv_igemm_kernel(ConvParams p,
    const T* __restrict__ in,
    const T* __restrict__ w,      // [K][k*k*C]
    const T* __restrict__ bias,
    const T* skip,                // not restrict: may alias out
    T* out)
{
    static_assert(!VEC || std::is_same<T, float>::value, "float4 loads are fp32 only");
    constexpr int TILE = 16;            // threads per block side, and k values per step (as in Tier 2)
    constexpr int R = 4;             // [T3-1] each thread computes R x R outputs
    constexpr int BLK = TILE * R;      // [T3-1] the block computes BLK x BLK = 64 x 64 outputs
    constexpr int LD = TILE + 4;      // padded row length: makes the float4 reads in the compute loop conflict-free
    __shared__ __align__(16) float tileA[BLK][LD];      // [T3-1] 64 rows (T2: 16)
    __shared__ __align__(16) float tileW[BLK][LD];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;     // 0..255
    const int Kg = p.k * p.k * p.C; //width of a patch window
    const int M = p.B * p.OH * p.OW; //total output pixels in batch

    const int m0 = blockIdx.y * BLK;    // first output pixel of this block   (grid.y = pixels)
    const int n0 = blockIdx.x * BLK;    // first output channel of this block (grid.x = channels)

    // ---- which part of the tiles does this thread LOAD? ----
    // A tile is 64 rows x 16 k, W tile is 64 rows x 16 k. 256 threads, so each thread loads 4 k values of one row, for A and for W.
    const int kb = 4 * (tid % 4);                                                 // [T3-2] first of this thread's 4 k values
    const int lr = ((tid >> 3) & 3) + 4 * ((tid >> 2) & 1) + 8 * (tid >> 5);      // [T3-3] this thread's tile row, 0..63

    // ---- row part of the gather: computed once (same as T2, now for tile row lr) ----
    const int mrow = m0 + lr;
    int iy0 = -(1 << 29), ix0 = 0;      // sentinel: always out of bounds when mrow >= M
    long long base = 0;
    if (mrow < M) {
        const int ox = mrow % p.OW, t = mrow / p.OW; //ox - x coordinate in output image, t = total widths of OW present in M
        const int oy = t % p.OH, b = t / p.OH; //oy - y coordinate in output image, b - which batch image
        iy0 = oy * p.s - p.p; //iy0,ix0 - starting position of a filter for the output (oy,ox), p.s - stride, p.p - padding
        ix0 = ox * p.s - p.p;
        base = (long long)b * p.H * p.W * p.C; //base from where image b within the batch starts
    }

    // ---- column part: (kh, kw, ci) for k = kb, advanced by TILE each step (as in T2, but starts at kb instead of tx) ----
    int ci = kb % p.C; //the position inside the cell's group of C channels, kb - first column accessed by thread(each thread loads 4 adjacent cols 0,4,8,12)
    int kw = (kb / p.C) % p.k; //which cell along the window row
    int kh = kb / (p.C * p.k); //which row inside the window. Note: m_row is row within the total output pixels

    const int w_row = n0 + lr;          // W tile row loaded by this thread

    float acc[R][R] = {};               // [T3-1] R x R accumulators (T2: one)

    for (int k0 = 0; k0 < Kg; k0 += TILE) {

        // ---------------- load the A tile: implicit im2col gather ----------------
        if constexpr (VEC) {            // [T3-2] one 16-byte load = 4 channels of one input pixel
            const int iy = iy0 + kh, ix = ix0 + kw;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 + kb < Kg && (unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W)
                a = *reinterpret_cast<const float4*>(in + base + ((long long)iy * p.W + ix) * p.C + ci);
            *reinterpret_cast<float4*>(&tileA[lr][kb]) = a;
        }
        else {                        // 4 ordinary loads (the 4 k values may cross pixels), same math as T2
            float a[4];
            int c = ci, x = kw, y = kh;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int iy = iy0 + y, ix = ix0 + x;
                a[e] = 0.0f;
                if (k0 + kb + e < Kg && (unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W)
                    a[e] = to_f32(in[base + ((long long)iy * p.W + ix) * p.C + c]);
                if (++c == p.C) { c = 0; if (++x == p.k) { x = 0; ++y; } }      // next k: same carry as below
            }
            *reinterpret_cast<float4*>(&tileA[lr][kb]) = make_float4(a[0], a[1], a[2], a[3]);
        }

        // ---------------- load the W tile: dense ----------------
        if constexpr (VEC) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (w_row < p.K && k0 + kb < Kg)
                v = *reinterpret_cast<const float4*>(w + (long long)w_row * Kg + k0 + kb);
            *reinterpret_cast<float4*>(&tileW[lr][kb]) = v;
        }
        else {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                v[e] = (w_row < p.K && k0 + kb + e < Kg) ? to_f32(w[(long long)w_row * Kg + k0 + kb + e]) : 0.0f;
            *reinterpret_cast<float4*>(&tileW[lr][kb]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();

        // ---------------- compute ----------------
#pragma unroll
        for (int kk = 0; kk < TILE; kk += 4) {
            // [T3-1] read R rows of A and R rows of W once ...
            float4 a4[R], w4[R];
#pragma unroll
            for (int i = 0; i < R; ++i) a4[i] = *reinterpret_cast<const float4*>(&tileA[ty + TILE * i][kk]);
#pragma unroll
            for (int j = 0; j < R; ++j) w4[j] = *reinterpret_cast<const float4*>(&tileW[tx + TILE * j][kk]);
            // ... and use every A row with every W row: R*R*4 multiply-adds
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    acc[i][j] = fmaf(a4[i].x, w4[j].x, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].y, w4[j].y, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].z, w4[j].z, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].w, w4[j].w, acc[i][j]);
                }
        }
        __syncthreads();

        // advance (kh, kw, ci) by TILE
        ci += TILE;
        while (ci >= p.C) { ci -= p.C; if (++kw == p.k) { kw = 0; ++kh; } }
    }

    // ---- fused epilogue: bias + (skip) + (ReLU), for each of the R x R outputs ----
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int m = m0 + ty + TILE * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int n = n0 + tx + TILE * j;
            if (n >= p.K) continue;
            const long long idx = (long long)m * p.K + n;
            float v = acc[i][j] + to_f32(bias[n]);
            if constexpr (epi == Epi::AddRelu) v += to_f32(skip[idx]);
            if constexpr (epi != Epi::None)    v = fmaxf(v, 0.0f);
            out[idx] = from_f32<T>(v);
        }
    }
}

// ---- host side ----------------------------------------------------------------------------------------------------
template <typename T, bool VEC>
static void launch_conv_igemm_impl(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    constexpr int BLK = 64;                                        // block tile (see kernel)
    const long long M = (long long)p.B * p.OH * p.OW;
    dim3 grid((p.K + BLK - 1) / BLK,                               // x: groups of 64 output channels
        (unsigned)((M + BLK - 1) / BLK));                    // y: groups of 64 output pixels
    dim3 block(16, 16);                                            // 256 threads
    switch (p.epi) {
    case Epi::None:    conv_igemm_kernel<T, VEC, Epi::None> << <grid, block >> > (p, in, w, bias, skip, out); break;
    case Epi::Relu:    conv_igemm_kernel<T, VEC, Epi::Relu> << <grid, block >> > (p, in, w, bias, skip, out); break;
    case Epi::AddRelu: conv_igemm_kernel<T, VEC, Epi::AddRelu> << <grid, block >> > (p, in, w, bias, skip, out); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// [T3-2] use the float4 loader when it is legal for this layer (fp32, C % 4 == 0, 16-byte aligned in / w); the stem (C = 3) is not
template <typename T>
void launch_conv_igemm(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    if constexpr (std::is_same<T, float>::value) {
        const bool vec = (p.C % 4 == 0)
            && ((reinterpret_cast<uintptr_t>(in) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(w) & 15) == 0);
        if (vec) { launch_conv_igemm_impl<T, true>(p, in, w, bias, skip, out); return; }
    }
    launch_conv_igemm_impl<T, false>(p, in, w, bias, skip, out);
}

#endif  // TIER2_IGEMM

template void launch_conv_igemm<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif