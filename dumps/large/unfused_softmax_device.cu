#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void main_kernel(half_t* __restrict__ O, const half_t* __restrict__ X);
extern "C" __global__ void __launch_bounds__(256, 1) main_kernel(half_t* __restrict__ O, const half_t* __restrict__ X) {
  extern __shared__ __align__(1024) half_t X_s[];
  float X_f[16];
  float row_max[2];
  float row_sum[2];
  half_t O_cast[16];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(uint4*)(X_s + ((i * 2048) + (((int)threadIdx.x) * 8))) = *(uint4*)(X + (((((int)blockIdx.x) * 4096) + (i * 2048)) + (((int)threadIdx.x) * 8)));
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    half_t X_s_local_cast[8];
    *(uint4*)(X_s_local_cast + 0) = *(uint4*)(X_s + ((i_1 * 2048) + (((int)threadIdx.x) * 8)));
    for (int vec = 0; vec < 2; ++vec) {
      float4 __1;
      uint2 v_ = *(uint2*)(X_s_local_cast + (vec * 4));
      ((float2*)(&__1))[0] = __half22float2(((half2*)(&v_))[0]);
      ((float2*)(&__1))[1] = __half22float2(((half2*)(&v_))[1]);
      *(float4*)(X_f + ((i_1 * 8) + (vec * 4))) = __1;
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    row_max[i_2] = -CUDART_INF_F;
    #pragma unroll
    for (int rv = 0; rv < 8; ++rv) {
      row_max[i_2] = max(row_max[i_2], X_f[((i_2 * 8) + rv)]);
    }
    row_max[i_2] = tl::AllReduce<tl::MaxOp, 32, 1, 0, tl::NamedBarrier<256>>::run(row_max[i_2]);
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 16; ++i_3) {
    X_f[i_3] = expf((X_f[i_3] - row_max[(i_3 >> 3)]));
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    row_sum[i_4] = 0x0p+0f/*0.000000e+00*/;
    #pragma unroll
    for (int rv_1 = 0; rv_1 < 8; ++rv_1) {
      row_sum[i_4] = (row_sum[i_4] + X_f[((i_4 * 8) + rv_1)]);
    }
    row_sum[i_4] = tl::AllReduce<tl::SumOp, 32, 1, 0, tl::NamedBarrier<256>>::run(row_sum[i_4]);
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 16; ++i_5) {
    X_f[i_5] = (X_f[i_5] / row_sum[(i_5 >> 3)]);
  }
  #pragma unroll
  for (int i_6 = 0; i_6 < 4; ++i_6) {
    uint2 __2;
    float4 v__1 = *(float4*)(X_f + (i_6 * 4));
    ((half2*)(&__2))[0] = __float22half2_rn(((float2*)(&v__1))[0]);
    ((half2*)(&__2))[1] = __float22half2_rn(((float2*)(&v__1))[1]);
    *(uint2*)(O_cast + (i_6 * 4)) = __2;
  }
  #pragma unroll
  for (int i_7 = 0; i_7 < 2; ++i_7) {
    *(uint4*)(O + (((((int)blockIdx.x) * 4096) + (i_7 * 2048)) + (((int)threadIdx.x) * 8))) = *(uint4*)(O_cast + (i_7 * 8));
  }
}

