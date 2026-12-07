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

template <typename T, int BM, int BN, int BK, int TM, int TN, Epi epi>
__global__ void __launch_bounds__((BM/TM) * (BN/TN)) gemm_impl_conv(
    ConvParams p,
    const T* __restrict__ in,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    const T* skip,
    T* out)
{
    constexpr int TX = BN / TN, TY = BM / TM, NT = TX * TY; // threads per tile calculation
    constexpr int rowsPerPass = NT / BK; // number of rows processed per pass
    static_assert(NT % BK == 0, "NT must be divisible by BK");
    static_assert(BM % rowsPerPass == 0, "BM must be divisible by rowsPerPass");
    static_assert(BM % rowsPerPass == 0 && BN % rowsPerPass == 0, "tile not divisible by rowsPerPass");
    constexpr int A_ITERS = BM / rowsPerPass; // number of iterations over A
    constexpr int B_ITERS = BN / rowsPerPass; // number of iterations over B

    __shared__ float As[BK][BM + 1]; // +1 to avoid bank conflicts
    __shared__ float Bs[BK][BN + 1]; // +1 to avoid bank conflicts

    const int tid = threadIdx.x;
    const int Kg = p.k * p.k * p.C; // K dimension
    const int M = p.B * p.OH * p.OW; // M dimension
    const int m0 = blockIdx.x * BM; // starting row of the tile
    const int n0 = blockIdx.y * BN; // starting column of the tile

    const int k1 = tid % BK; // K index for this thread
    const int r1 = tid / BK; // row index for this thread

    long long a_base[A_ITERS];
    int a_iy[A_ITERS], a_ix[A_ITERS];
    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        int m = m0 + r1 + i * rowsPerPass;
        if (m < M) {
            int ox = m % p.OW, t = m / p.OW;
            int oy = t % p.OH, b = t / p.OH;
            a_iy[i] = oy * p.s - p.p;
            a_ix[i] = ox * p.s - p.p;
            a_base[i] = (long long)b * p.H * p.W * p.C;
        } else {
            a_iy[i] = -(1 << 29); a_ix[i] = 0; a_base[i] = 0; //out of bound setting
        }
    }

    int ci = k1 % p.C;
    int kw = (k1 / p.C) % p.k;
    int kh = k1 / (p.C * p.k);

    const int tr = tid / TX, tc = tid % TX;
    float acc[TM][TN];
    // initialize accumulators to zero
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    for (int k0 = 0; k0 < Kg; k0 += BK) {
        const bool kValid = (k0 + k1) < Kg;

        #pragma unroll
        for (int r = 0; r < A_ITERS; ++r) {
            int iy = a_iy[r] + kh, ix = a_ix[r] + kw;
            float val = 0.0f;
            if (kValid && (unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W) {
                val = to_f32(in[a_base[r] + ((long long)iy * p.W + ix) * p.C + ci]);
            }
            As[k1][r1 + r * rowsPerPass] = val;
        }
        #pragma unroll
        for (int r = 0; r < B_ITERS; ++r) {
            int n = n0 + r1 + r * rowsPerPass;
            Bs[k1][r1 + r * rowsPerPass] = (n < p.K && kValid) ? to_f32(w[(long long)n * Kg + k0 + k1]) : 0.0f;
        }

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                a[i] = As[k][tr + i * TY];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                b[j] = Bs[k][tc + j * TX];
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();

        ci += BK;
        while (ci >= p.C) {
            ci -= p.C;
            kw += 1;
            if (kw >= p.k) {
                kw = 0;
                ++kh;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        int n = n0 + tc + j * TX;
        if(n >= p.K) continue;
        float bias_val = to_f32(bias[n]);
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int m = m0 + tr + i * TY;
            if(m >= M) continue;
            long long out_idx = m * (long long)p.K + n;
            float val = acc[i][j] + bias_val;
            if constexpr (epi == Epi::AddRelu) val += to_f32(skip[out_idx]);
            if constexpr (epi != Epi::None)    val = fmaxf(val, 0.f);
            out[out_idx] = from_f32<T>(val);
        }
    }
}
template <typename T, int BM, int BN, int BK, int TM, int TN>
void launch_conv_im2col_impl(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 block((BM / TM) * (BN / TN));
    dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + BN - 1) / BN));
    switch (p.epi) { 
      case Epi::None:    gemm_impl_conv<T,BM,BN,BK,TM,TN,Epi::None>   <<<grid,block,0>>>(p,in,w,bias,skip,out); break;
      case Epi::Relu:    gemm_impl_conv<T,BM,BN,BK,TM,TN,Epi::Relu>   <<<grid,block,0>>>(p,in,w,bias,skip,out); break;
      case Epi::AddRelu: gemm_impl_conv<T,BM,BN,BK,TM,TN,Epi::AddRelu><<<grid,block,0>>>(p,in,w,bias,skip,out); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_conv_igemm(const ConvParams& p, const T* in, const T* w, const T* bias,
                       const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    if (M >= 8192 && p.K >= 128) launch_conv_im2col_impl<T, 128, 128, 16, 8, 8>(p, in, w, bias, skip, out);
    else if (p.K <= 64) launch_conv_im2col_impl<T, 128,  64, 16, 8, 4>(p, in, w, bias, skip, out);
    else launch_conv_im2col_impl<T,  64,  64, 16, 4, 4>(p, in, w, bias, skip, out);
}

template void launch_conv_im2col<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*, float*);
template void launch_conv_igemm<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_im2col<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*, half*);
template void launch_conv_igemm<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
