// Track B CUDA C++ kernels:
//   1. gated_rmsnorm (D=128)
//   2. conv1d_decode (K=4, vectorized 64-bit state & weight access)
//   3. conv1d_prefill (K=4, register-shifted causal conv + exact conv_state)
//   4. gdn_decode (H=16, D=128, split-K 2-warp register-resident state update)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>

// -----------------------------------------------------------------------------
// 1. gated_rmsnorm: y = weight * x / sqrt(mean(x^2) + eps) * silu(z), D = 128
// -----------------------------------------------------------------------------
__global__ void gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    float eps
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;

    const size_t base = (size_t)row * 128 + lane * 4;
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(x + base);
    const uint2 z_u2 = *reinterpret_cast<const uint2*>(z + base);
    const float4 w_f4 = __ldg(reinterpret_cast<const float4*>(w + lane * 4));

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u2);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_u2);

    float2 xf0 = __bfloat1622float2(x2[0]);
    float2 xf1 = __bfloat1622float2(x2[1]);
    float2 zf0 = __bfloat1622float2(z2[0]);
    float2 zf1 = __bfloat1622float2(z2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float2 o0, o1;
    o0.x = w_f4.x * xf0.x * r * (zf0.x / (1.0f + expf(-zf0.x)));
    o0.y = w_f4.y * xf0.y * r * (zf0.y / (1.0f + expf(-zf0.y)));
    o1.x = w_f4.z * xf1.x * r * (zf1.x / (1.0f + expf(-zf1.x)));
    o1.y = w_f4.w * xf1.y * r * (zf1.y / (1.0f + expf(-zf1.y)));

    uint2 out_u2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    out2[0] = __floats2bfloat162_rn(o0.x, o0.y);
    out2[1] = __floats2bfloat162_rn(o1.x, o1.y);
    *reinterpret_cast<uint2*>(y + base) = out_u2;
}

extern "C" int gated_rmsnorm_launch(
    const void* x, const void* z, const void* w, void* y,
    int n_rows, float eps, void* stream
) {
    const int rows_per_block = (n_rows <= 64) ? 1 : 4;
    dim3 block(32 * rows_per_block);
    dim3 grid((n_rows + rows_per_block - 1) / rows_per_block);
    gated_rmsnorm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z,
        (const float*)w, (__nv_bfloat16*)y, n_rows, eps
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 2. conv1d_decode: K = 4, one thread per (b, c) with 64-bit state/weight I/O
// -----------------------------------------------------------------------------
__global__ void conv1d_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int B, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const size_t sc_idx = ((size_t)b * C + c) * 4;
    const uint2 st_u2 = *reinterpret_cast<const uint2*>(conv_state + sc_idx);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
    const __nv_bfloat16 x_val = x[(size_t)b * C + c];

    const __nv_bfloat16* st_bf = reinterpret_cast<const __nv_bfloat16*>(&st_u2);
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_u2);

    // Shift left by 1 and append x_val in exact bf16
    uint2 new_st_u2;
    __nv_bfloat16* new_st_bf = reinterpret_cast<__nv_bfloat16*>(&new_st_u2);
    new_st_bf[0] = st_bf[1];
    new_st_bf[1] = st_bf[2];
    new_st_bf[2] = st_bf[3];
    new_st_bf[3] = x_val;
    *reinterpret_cast<uint2*>(conv_state + sc_idx) = new_st_u2;

    float acc = __bfloat162float(new_st_bf[0]) * __bfloat162float(w_bf[0])
              + __bfloat162float(new_st_bf[1]) * __bfloat162float(w_bf[1])
              + __bfloat162float(new_st_bf[2]) * __bfloat162float(w_bf[2])
              + __bfloat162float(new_st_bf[3]) * __bfloat162float(w_bf[3]);

    float silu = acc / (1.0f + expf(-acc));
    y[(size_t)b * C + c] = __float2bfloat16_rn(silu);
}

extern "C" int conv1d_decode_launch(
    const void* x, void* conv_state, const void* weight, void* y,
    int B, int C, void* stream
) {
    const int threads = 256;
    dim3 block(threads);
    dim3 grid((C + threads - 1) / threads, B);
    conv1d_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (__nv_bfloat16*)conv_state,
        (const __nv_bfloat16*)weight, (__nv_bfloat16*)y, B, C
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 3. conv1d_prefill: K = 4, register-shifted over TILE_T timesteps per thread
// -----------------------------------------------------------------------------
template <int TILE_T>
__global__ void conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int B, int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int b = blockIdx.z;
    if (c >= C || t0 >= T || b >= B) return;

    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_u2);
    const float w0 = __bfloat162float(w_bf[0]);
    const float w1 = __bfloat162float(w_bf[1]);
    const float w2 = __bfloat162float(w_bf[2]);
    const float w3 = __bfloat162float(w_bf[3]);

    const size_t b_off = (size_t)b * T * C + c;
    float xm3 = (t0 >= 3) ? __bfloat162float(x[b_off + (size_t)(t0 - 3) * C]) : 0.0f;
    float xm2 = (t0 >= 2) ? __bfloat162float(x[b_off + (size_t)(t0 - 2) * C]) : 0.0f;
    float xm1 = (t0 >= 1) ? __bfloat162float(x[b_off + (size_t)(t0 - 1) * C]) : 0.0f;

    const int t_end = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;
    for (int t = t0; t < t_end; ++t) {
        const size_t idx = b_off + (size_t)t * C;
        const float x0 = __bfloat162float(x[idx]);
        const float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        const float silu = acc / (1.0f + expf(-acc));
        y[idx] = __float2bfloat16_rn(silu);
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }
}

__global__ void conv1d_prefill_state_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    int B, int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const size_t b_off = (size_t)b * T * C + c;
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
    uint2 st_u2;
    __nv_bfloat16* st_bf = reinterpret_cast<__nv_bfloat16*>(&st_u2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = T - 4 + j;
        st_bf[j] = (t >= 0) ? x[b_off + (size_t)t * C] : zero;
    }
    *reinterpret_cast<uint2*>(conv_state + ((size_t)b * C + c) * 4) = st_u2;
}

extern "C" int conv1d_prefill_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, void* stream
) {
    const int threads = 256;
    const int TILE_T = 8;
    dim3 block(threads);
    dim3 grid((C + threads - 1) / threads, (T + TILE_T - 1) / TILE_T, B);
    conv1d_prefill_kernel<TILE_T><<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)y, B, T, C
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 sgrid((C + threads - 1) / threads, B);
    conv1d_prefill_state_kernel<<<sgrid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (__nv_bfloat16*)conv_state, B, T, C
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 4. gdn_decode: H = 16, D = 128, 2 warps (64 threads) per (b, h, v_tile)
//    4 v_tiles of 32 columns each -> 64 blocks even at B=1.
//    Each thread holds 64 fp32 entries of S[k, v] in registers (read 1x, write 1x).
// -----------------------------------------------------------------------------
template <bool FROM_QZBA>
__global__ void gdn_decode_kernel_impl(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __half* __restrict__ qzba,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int B, int H, int D, int qzba_stride, int b_off, int a_off
) {
    const int v_tile = blockIdx.x;   // 0..3 (32 columns per tile)
    const int h = blockIdx.y;        // 0..15
    const int b = blockIdx.z;        // 0..B-1
    const int tid = threadIdx.x;     // 0..63 (2 warps)
    const int warp_id = tid >> 5;    // 0 or 1 (k-half)
    const int lane = tid & 31;       // 0..31 (full-warp coalesced v_col)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_reduce[32];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int C = 3 * H * D;
    const size_t qkv_base = (size_t)b * C;
    const __nv_bfloat16* q_ptr = qkv + qkv_base + (size_t)h * D;
    const __nv_bfloat16* k_ptr = qkv + qkv_base + (size_t)(H + h) * D;
    const __nv_bfloat16* v_ptr = qkv + qkv_base + (size_t)(2 * H + h) * D;

    // Step 1: 64 threads load q and k (2 elements each) and L2-normalize
    float q0 = __bfloat162float(q_ptr[tid]);
    float q1 = __bfloat162float(q_ptr[tid + 64]);
    float k0 = __bfloat162float(k_ptr[tid]);
    float k1 = __bfloat162float(k_ptr[tid + 64]);

    float q_ss = q0 * q0 + q1 * q1;
    float k_ss = k0 * k0 + k1 * k1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
        k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
    }
    if (lane == 0) {
        s_reduce[warp_id] = q_ss;
        s_reduce[warp_id + 2] = k_ss;
    }
    if (tid == 0) {
        float a_val, b_val;
        if constexpr (FROM_QZBA) {
            a_val = __half2float(qzba[(size_t)b * qzba_stride + a_off + h]);
            b_val = __half2float(qzba[(size_t)b * qzba_stride + b_off + h]);
        } else {
            a_val = __bfloat162float(a_in[(size_t)b * H + h]);
            b_val = __bfloat162float(b_in[(size_t)b * H + h]);
        }
        const float x_sp = a_val + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
        s_decay = expf(-expf(A_log[h]) * sp);
        s_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    const float q_norm = rsqrtf(s_reduce[0] + s_reduce[1] + 1e-6f) * (1.0f / sqrtf(128.0f));
    const float k_norm = rsqrtf(s_reduce[2] + s_reduce[3] + 1e-6f);
    s_q[tid]      = q0 * q_norm;
    s_q[tid + 64] = q1 * q_norm;
    s_k[tid]      = k0 * k_norm;
    s_k[tid + 64] = k1 * k_norm;
    __syncthreads();

    const float decay = s_decay;
    const float beta = s_beta;
    const int v_col = v_tile * 32 + lane;
    const int k_start = warp_id * 64;
    float* S_col = state + (((size_t)b * H + h) * D + k_start) * D + v_col;

    // Step 2: Load 64 fp32 state entries into registers, decay, and compute partial kv
    float s_reg[64];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float s_val = S_col[(size_t)i * D] * decay;
        s_reg[i] = s_val;
        kv_part += s_val * s_k[k_start + i];
    }
    if (warp_id == 1) s_reduce[lane] = kv_part;
    __syncthreads();

    if (warp_id == 0) {
        const float kv_total = kv_part + s_reduce[lane];
        const float v_val = __bfloat162float(v_ptr[v_col]);
        s_reduce[lane] = (v_val - kv_total) * beta;
    }
    __syncthreads();
    const float delta = s_reduce[lane];

    // Step 3: Update state in registers, write back once, accumulate partial output
    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float s_new = s_reg[i] + s_k[k_start + i] * delta;
        S_col[(size_t)i * D] = s_new;
        o_part += s_new * s_q[k_start + i];
    }
    if (warp_id == 1) s_reduce[lane] = o_part;
    __syncthreads();

    if (warp_id == 0) {
        out[((size_t)b * H + h) * D + v_col] = __float2bfloat16_rn(o_part + s_reduce[lane]);
    }
}

template <bool FROM_QZBA>
__global__ void gdn_decode_vec4_kernel_impl(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __half* __restrict__ qzba,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int B, int H, int D, int qzba_stride, int b_off, int a_off
) {
    // Grid: (H, B), Block: 256 threads (8 warps).
    // Each warp owns 16 k-rows (w*16 .. w*16+15) and ALL 128 v-cols (lane*4 .. lane*4+3) via float4!
    // Each thread holds 16 float4 = 64 fp32 registers of S[k, v], read 1x, write 1x (LDG.128 / STG.128).
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;    // 0..255
    const int w = tid >> 5;         // 0..7 (k-slice of 16 rows)
    const int lane = tid & 31;      // 0..31 (4 v-cols per lane -> 128 cols per warp)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8][128];
    __shared__ float s_norm[16];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int C = 3 * H * D;
    const size_t qkv_base = (size_t)b * C;
    const __nv_bfloat16* q_ptr = qkv + qkv_base + (size_t)h * D;
    const __nv_bfloat16* k_ptr = qkv + qkv_base + (size_t)(H + h) * D;
    const __nv_bfloat16* v_ptr = qkv + qkv_base + (size_t)(2 * H + h) * D;

    if (tid < 128) {
        const float qv = __bfloat162float(q_ptr[tid]);
        const float kv = __bfloat162float(k_ptr[tid]);
        float q_ss = qv * qv;
        float k_ss = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
            k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
        }
        if (lane == 0) {
            s_norm[w] = q_ss;
            s_norm[w + 4] = k_ss;
        }
        s_q[tid] = qv;
        s_k[tid] = kv;
    }
    if (tid == 0) {
        float a_val, b_val;
        if constexpr (FROM_QZBA) {
            a_val = __half2float(qzba[(size_t)b * qzba_stride + a_off + h]);
            b_val = __half2float(qzba[(size_t)b * qzba_stride + b_off + h]);
        } else {
            a_val = __bfloat162float(a_in[(size_t)b * H + h]);
            b_val = __bfloat162float(b_in[(size_t)b * H + h]);
        }
        const float x_sp = a_val + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
        s_decay = expf(-expf(A_log[h]) * sp);
        s_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    if (tid < 128) {
        const float q_sum = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3];
        const float k_sum = s_norm[4] + s_norm[5] + s_norm[6] + s_norm[7];
        s_q[tid] *= rsqrtf(q_sum + 1e-6f) * (1.0f / sqrtf(128.0f));
        s_k[tid] *= rsqrtf(k_sum + 1e-6f);
    }
    __syncthreads();

    const float decay = s_decay;
    const float beta = s_beta;
    const int k_start = w * 16;
    const int v_base = lane * 4;
    float* S_ptr = state + (((size_t)b * H + h) * D + k_start) * D + v_base;

    float4 s_reg[16];
    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float4 sv = *reinterpret_cast<const float4*>(S_ptr + (size_t)i * D);
        sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
        s_reg[i] = sv;
        const float kk = s_k[k_start + i];
        kv0 += sv.x * kk; kv1 += sv.y * kk; kv2 += sv.z * kk; kv3 += sv.w * kk;
    }
    *reinterpret_cast<float4*>(&s_red[w][v_base]) = make_float4(kv0, kv1, kv2, kv3);
    __syncthreads();

    float d0, d1, d2, d3;
    {
        float tk0 = 0.0f, tk1 = 0.0f, tk2 = 0.0f, tk3 = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            const float4 p = *reinterpret_cast<const float4*>(&s_red[ww][v_base]);
            tk0 += p.x; tk1 += p.y; tk2 += p.z; tk3 += p.w;
        }
        d0 = (__bfloat162float(v_ptr[v_base + 0]) - tk0) * beta;
        d1 = (__bfloat162float(v_ptr[v_base + 1]) - tk1) * beta;
        d2 = (__bfloat162float(v_ptr[v_base + 2]) - tk2) * beta;
        d3 = (__bfloat162float(v_ptr[v_base + 3]) - tk3) * beta;
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float kk = s_k[k_start + i];
        const float qq = s_q[k_start + i];
        float4 sv = s_reg[i];
        sv.x += kk * d0; sv.y += kk * d1; sv.z += kk * d2; sv.w += kk * d3;
        *reinterpret_cast<float4*>(S_ptr + (size_t)i * D) = sv;
        o0 += sv.x * qq; o1 += sv.y * qq; o2 += sv.z * qq; o3 += sv.w * qq;
    }
    *reinterpret_cast<float4*>(&s_red[w][v_base]) = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (w == 0) {
        float to0 = 0.0f, to1 = 0.0f, to2 = 0.0f, to3 = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            const float4 p = *reinterpret_cast<const float4*>(&s_red[ww][v_base]);
            to0 += p.x; to1 += p.y; to2 += p.z; to3 += p.w;
        }
        uint2 out_u2;
        __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        o2p[0] = __floats2bfloat162_rn(to0, to1);
        o2p[1] = __floats2bfloat162_rn(to2, to3);
        *reinterpret_cast<uint2*>(out + ((size_t)b * H + h) * D + v_base) = out_u2;
    }
}

extern "C" int gdn_decode_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias, void* state, void* out,
    int B, int H, int D, void* stream
) {
    if (B >= 16) {
        dim3 block(256);
        dim3 grid(H, B);
        gdn_decode_vec4_kernel_impl<false><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
            nullptr, (const float*)A_log, (const float*)dt_bias,
            (float*)state, (__nv_bfloat16*)out, B, H, D, 0, 0, 0
        );
    } else {
        dim3 block(64);
        dim3 grid(4, H, B);
        gdn_decode_kernel_impl<false><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
            nullptr, (const float*)A_log, (const float*)dt_bias,
            (float*)state, (__nv_bfloat16*)out, B, H, D, 0, 0, 0
        );
    }
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 5. rmsnorm_zc: x / rms(x) * (1 + w), bf16 x, w, y; templated over D (128, 256, 1024)
// -----------------------------------------------------------------------------
template <int D, int THREADS>
__global__ void rmsnorm_zc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;   // THREADS = D / 4 (32 for 128, 64 for 256, 256 for 1024)
    if (row >= n_rows) return;

    const size_t base = (size_t)row * D + tid * 4;
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(x + base);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w + tid * 4));
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);

    float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    float r;
    if constexpr (THREADS == 32) {
        r = rsqrtf(ss * (1.0f / (float)D) + eps);
    } else {
        constexpr int NWARPS = THREADS / 32;
        __shared__ float s_warp[NWARPS];
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_warp[warp_id] = ss;
        __syncthreads();
        if (warp_id == 0) {
            float total = (lane < NWARPS) ? s_warp[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
            if (lane == 0) s_warp[0] = rsqrtf(total * (1.0f / (float)D) + eps);
        }
        __syncthreads();
        r = s_warp[0];
    }

    uint2 out_u2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    out2[0] = __floats2bfloat162_rn(xf0.x * r * (1.0f + wf0.x), xf0.y * r * (1.0f + wf0.y));
    out2[1] = __floats2bfloat162_rn(xf1.x * r * (1.0f + wf1.x), xf1.y * r * (1.0f + wf1.y));
    *reinterpret_cast<uint2*>(y + base) = out_u2;
}

extern "C" int rmsnorm_zc_launch(
    const void* x, const void* w, void* y,
    int n_rows, int D, float eps, void* stream
) {
    if (D == 1024) {
        rmsnorm_zc_kernel<1024, 256><<<n_rows, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n_rows, eps
        );
    } else if (D == 256) {
        rmsnorm_zc_kernel<256, 64><<<n_rows, 64, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n_rows, eps
        );
    } else if (D == 128) {
        rmsnorm_zc_kernel<128, 32><<<n_rows, 32, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n_rows, eps
        );
    } else {
        return 1;
    }
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 7. tri_inv_64: batched 64x64 unit-lower-triangular inversion with on-the-fly decay
//    A_raw [N, 64, 64] fp16, gc [N, 64] fp32 -> A_inv = (I + tril(A_raw * decay, -1))^{-1} fp16
//    Phase 1: fp32 16x16 diag blocks; Phase 2 & 3: WMMA Tensor-Core merges (22.8 KB SMEM).
// -----------------------------------------------------------------------------
__global__ void tri_inv_64_kernel(
    const __half* __restrict__ A_raw,
    const float* __restrict__ gc,
    __half* __restrict__ A_inv,
    int N
) {
    using namespace nvcuda;
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int w = tid >> 5;        // 0..3
    const int lane = tid & 31;

    __shared__ float s_gc[64];
    __shared__ __half sL[64][72];
    __shared__ __half sM[64][72];
    __shared__ float sF[32][32];

    if (tid < 64) {
        s_gc[tid] = gc[(size_t)n * 64 + tid];
    }
    __syncthreads();

    const size_t block_base = (size_t)n * 4096;
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        float lv = 0.0f;
        if (r > c) {
            lv = __half2float(A_raw[block_base + idx]) * __expf(s_gc[r] - s_gc[c]);
        }
        sL[r][c] = __float2half_rn(lv);
        sM[r][c] = __float2half_rn(0.0f);
    }

    // Phase 1: Invert 4 diagonal 16x16 blocks in fp32 inside sF[32][32]
    const int bx = (w >> 1) * 16;
    const int by = (w & 1) * 16;
    const int off = w * 16;
    if (lane < 16) {
        for (int r = 0; r < 16; ++r) {
            sF[bx + r][by + lane] = (r == lane) ? 1.0f : 0.0f;
        }
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float acc = 0.0f;
                for (int j = lane; j < r; ++j) {
                    acc -= __half2float(sL[off + r][off + j]) * sF[bx + j][by + lane];
                }
                sF[bx + r][by + lane] = acc;
            }
        }
    }
    __syncthreads();

    if (lane < 16) {
        for (int r = 0; r < 16; ++r) {
            sM[off + r][off + lane] = __float2half_rn(sF[bx + r][by + lane]);
        }
    }
    __syncthreads();

    // Phase 2: WMMA 16x16 off-diagonal blocks M_{1,0} (w=0) and M_{3,2} (w=1)
    if (w < 2) {
        const int r0 = (w * 2 + 1) * 16;
        const int c0 = (w * 2) * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        wmma::load_matrix_sync(a_f, &sL[r0][c0], 72);
        wmma::load_matrix_sync(b_f, &sM[c0][c0], 72);
        wmma::mma_sync(acc, a_f, b_f, acc);
        wmma::store_matrix_sync(&sF[w * 16][0], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r = tid >> 2;          // 0..31
        const int c4 = (tid & 3) * 4;    // 0,4,8,12
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sM[r][32 + c4 + j] = __float2half_rn(sF[r][c4 + j]);
        }
    }
    __syncthreads();

    if (w < 2) {
        const int r0 = (w * 2 + 1) * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        wmma::load_matrix_sync(a_f, &sM[r0][r0], 72);
        wmma::load_matrix_sync(b_f, &sM[w * 16][32], 72);
        wmma::mma_sync(acc, a_f, b_f, acc);
        wmma::store_matrix_sync(&sF[w * 16][0], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r_loc = tid >> 2;
        const int c4 = (tid & 3) * 4;
        const int dst_r = (r_loc < 16) ? (16 + r_loc) : (48 + (r_loc - 16));
        const int dst_c = (r_loc < 16) ? c4 : (32 + c4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sM[dst_r][dst_c + j] = __float2half_rn(-sF[r_loc][c4 + j]);
        }
    }
    __syncthreads();

    // Phase 3: WMMA 32x32 Schur complement M_lo = -M_bot @ (L_lo @ M_top) across 4 warps
    {
        const int mw = w >> 1;
        const int nw = w & 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(a_f, &sL[32 + mw * 16][ks * 16], 72);
            wmma::load_matrix_sync(b_f, &sM[ks * 16][nw * 16], 72);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&sF[mw * 16][nw * 16], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r = tid >> 2;
        const int c4 = (tid & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sM[r][32 + c4 + j] = __float2half_rn(sF[r][c4 + j]);
            sM[r][48 + c4 + j] = __float2half_rn(sF[r][16 + c4 + j]);
        }
    }
    __syncthreads();
    {
        const int mw = w >> 1;
        const int nw = w & 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(a_f, &sM[32 + mw * 16][32 + ks * 16], 72);
            wmma::load_matrix_sync(b_f, &sM[ks * 16][32 + nw * 16], 72);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&sF[mw * 16][nw * 16], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();

    // Write lower-triangular A_inv as coalesced __half2 stores (zero above diagonal)
    const __half zero_h = __float2half_rn(0.0f);
    for (int idx2 = tid * 2; idx2 < 4096; idx2 += 256) {
        const int r = idx2 >> 6;
        const int c = idx2 & 63;
        __half2 out2;
        __half* p = reinterpret_cast<__half*>(&out2);
        if (r >= 32 && c < 32) {
            p[0] = __float2half_rn(-sF[r - 32][c]);
            p[1] = __float2half_rn(-sF[r - 32][c + 1]);
        } else {
            p[0] = (r >= c) ? sM[r][c] : zero_h;
            p[1] = (r >= c + 1) ? sM[r][c + 1] : zero_h;
        }
        *reinterpret_cast<__half2*>(A_inv + block_base + idx2) = out2;
    }
}

extern "C" int tri_inv_64_launch(
    const void* A_raw, const void* gc, void* A_inv,
    int N, void* stream
) {
    tri_inv_64_kernel<<<N, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)A_raw, (const float*)gc, (__half*)A_inv, N
    );
    return (int)cudaGetLastError();
}

// Fuses lower-triangular Gram matrix A_raw = kb @ k^T (10/16 16x16 WMMA blocks)
// directly into tri_inv_64 SMEM, eliminating A_raw HBM writes & reads.
__global__ void fused_kkt_tri_inv_64_kernel(
    const __half* __restrict__ k_h,
    const float* __restrict__ beta_all,
    const float* __restrict__ gc,
    __half* __restrict__ A_inv,
    int N
) {
    using namespace nvcuda;
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int w = tid >> 5;        // 0..3
    const int lane = tid & 31;

    __shared__ float s_gc[64];
    __shared__ float s_beta[64];
    __shared__ union {
        struct {
            __half sKb[64][72];
            __half sK[64][72];
        } kkt;
        struct {
            __half sL[64][72];
            __half sM[64][72];
        } inv;
    } sm;
    __shared__ float sF[32][32];

    if (tid < 64) {
        s_gc[tid] = gc[(size_t)n * 64 + tid];
        s_beta[tid] = beta_all[(size_t)n * 64 + tid];
    }
    __syncthreads();

    // 10 lower-triangular 16x16 blocks distributed across 4 warps (max 3 blocks/warp)
    const int rb[3] = {
        w,
        (w == 0) ? 1 : (w == 1 ? 2 : 3),
        (w == 0) ? 2 : (w == 1 ? 3 : 3)
    };
    const int cb[3] = {
        w,
        (w == 0) ? 0 : (w == 1 ? 1 : 1),
        (w == 0) ? 0 : (w == 1 ? 0 : 2)
    };
    const int cnt = (w < 3) ? 3 : 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_kkt[3];
    #pragma unroll
    for (int m = 0; m < 3; ++m) wmma::fill_fragment(acc_kkt[m], 0.0f);

    const size_t d_base = (size_t)n * 64 * 128;
    for (int d0 = 0; d0 < 128; d0 += 64) {
        for (int rp = 0; rp < 64; rp += 16) {
            const int rr = rp + (tid >> 3);
            const int cc = (tid & 7) * 8;
            const uint4 ku4 = *reinterpret_cast<const uint4*>(k_h + d_base + (size_t)rr * 128 + d0 + cc);
            *reinterpret_cast<uint4*>(&sm.kkt.sK[rr][cc]) = ku4;
            const float bv = s_beta[rr];
            const __half2* k2 = reinterpret_cast<const __half2*>(&ku4);
            uint4 kbu4;
            __half2* kb2 = reinterpret_cast<__half2*>(&kbu4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(k2[j]);
                kb2[j] = __floats2half2_rn(kf.x * bv, kf.y * bv);
            }
            *reinterpret_cast<uint4*>(&sm.kkt.sKb[rr][cc]) = kbu4;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_f;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            for (int m = 0; m < cnt; ++m) {
                wmma::load_matrix_sync(a_f, &sm.kkt.sKb[rb[m] * 16][ds * 16], 72);
                wmma::load_matrix_sync(b_f, &sm.kkt.sK[cb[m] * 16][ds * 16], 72);
                wmma::mma_sync(acc_kkt[m], a_f, b_f, acc_kkt[m]);
            }
        }
        __syncthreads();
    }

    // Zero sm.inv.sL and sm.inv.sM
    const __half zero_h = __float2half_rn(0.0f);
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6, c = idx & 63;
        sm.inv.sL[r][c] = zero_h;
        sm.inv.sM[r][c] = zero_h;
    }

    auto flush_kkt_slot = [&](int slot, int r_blk, int c_blk, bool active_copy) __attribute__((always_inline)) {
        __syncthreads();
        if (active_copy) {
            const int sr = (slot >> 1) * 16, sc = (slot & 1) * 16;
            for (int i = 0; i < 8; ++i) {
                const int el = lane + i * 32;
                const int rl = el >> 4, cl = el & 15;
                const int r = r_blk * 16 + rl;
                const int c = c_blk * 16 + cl;
                if (r > c) {
                    sm.inv.sL[r][c] = __float2half_rn(sF[sr + rl][sc + cl] * __expf(s_gc[r] - s_gc[c]));
                }
            }
        }
        __syncthreads();
    };

    // Flush 10 blocks via sF[32][32] (Round 1: 4 diags, Round 2: 3 blocks, Round 3: 3 blocks)
    wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc_kkt[0], 32, wmma::mem_row_major);
    flush_kkt_slot(w, w, w, true);

    if (w < 3) wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc_kkt[1], 32, wmma::mem_row_major);
    flush_kkt_slot(w, rb[1], cb[1], w < 3);

    if (w < 3) wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc_kkt[2], 32, wmma::mem_row_major);
    flush_kkt_slot(w, rb[2], cb[2], w < 3);

    // Phase 1: Invert 4 diagonal 16x16 blocks in fp32 inside sF[32][32]
    const int bx = (w >> 1) * 16;
    const int by = (w & 1) * 16;
    const int off = w * 16;
    if (lane < 16) {
        for (int r = 0; r < 16; ++r) {
            sF[bx + r][by + lane] = (r == lane) ? 1.0f : 0.0f;
        }
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float acc = 0.0f;
                for (int j = lane; j < r; ++j) {
                    acc -= __half2float(sm.inv.sL[off + r][off + j]) * sF[bx + j][by + lane];
                }
                sF[bx + r][by + lane] = acc;
            }
        }
    }
    __syncthreads();

    if (lane < 16) {
        for (int r = 0; r < 16; ++r) {
            sm.inv.sM[off + r][off + lane] = __float2half_rn(sF[bx + r][by + lane]);
        }
    }
    __syncthreads();

    // Phase 2: WMMA 16x16 off-diagonal blocks M_{1,0} (w=0) and M_{3,2} (w=1)
    if (w < 2) {
        const int r0 = (w * 2 + 1) * 16;
        const int c0 = (w * 2) * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        wmma::load_matrix_sync(a_f, &sm.inv.sL[r0][c0], 72);
        wmma::load_matrix_sync(b_f, &sm.inv.sM[c0][c0], 72);
        wmma::mma_sync(acc, a_f, b_f, acc);
        wmma::store_matrix_sync(&sF[w * 16][0], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r = tid >> 2;
        const int c4 = (tid & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sm.inv.sM[r][32 + c4 + j] = __float2half_rn(sF[r][c4 + j]);
        }
    }
    __syncthreads();

    if (w < 2) {
        const int r0 = (w * 2 + 1) * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        wmma::load_matrix_sync(a_f, &sm.inv.sM[r0][r0], 72);
        wmma::load_matrix_sync(b_f, &sm.inv.sM[w * 16][32], 72);
        wmma::mma_sync(acc, a_f, b_f, acc);
        wmma::store_matrix_sync(&sF[w * 16][0], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r_loc = tid >> 2;
        const int c4 = (tid & 3) * 4;
        const int dst_r = (r_loc < 16) ? (16 + r_loc) : (48 + (r_loc - 16));
        const int dst_c = (r_loc < 16) ? c4 : (32 + c4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sm.inv.sM[dst_r][dst_c + j] = __float2half_rn(-sF[r_loc][c4 + j]);
        }
    }
    __syncthreads();

    // Phase 3: WMMA 32x32 Schur complement
    {
        const int mw = w >> 1;
        const int nw = w & 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(a_f, &sm.inv.sL[32 + mw * 16][ks * 16], 72);
            wmma::load_matrix_sync(b_f, &sm.inv.sM[ks * 16][nw * 16], 72);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&sF[mw * 16][nw * 16], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    {
        const int r = tid >> 2;
        const int c4 = (tid & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sm.inv.sM[r][32 + c4 + j] = __float2half_rn(sF[r][c4 + j]);
            sm.inv.sM[r][48 + c4 + j] = __float2half_rn(sF[r][16 + c4 + j]);
        }
    }
    __syncthreads();
    {
        const int mw = w >> 1;
        const int nw = w & 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::load_matrix_sync(a_f, &sm.inv.sM[32 + mw * 16][32 + ks * 16], 72);
            wmma::load_matrix_sync(b_f, &sm.inv.sM[ks * 16][32 + nw * 16], 72);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&sF[mw * 16][nw * 16], acc, 32, wmma::mem_row_major);
    }
    __syncthreads();

    const size_t block_base = (size_t)n * 4096;
    for (int idx2 = tid * 2; idx2 < 4096; idx2 += 256) {
        const int r = idx2 >> 6;
        const int c = idx2 & 63;
        __half2 out2;
        __half* p = reinterpret_cast<__half*>(&out2);
        if (r >= 32 && c < 32) {
            p[0] = __float2half_rn(-sF[r - 32][c]);
            p[1] = __float2half_rn(-sF[r - 32][c + 1]);
        } else {
            p[0] = (r >= c) ? sm.inv.sM[r][c] : zero_h;
            p[1] = (r >= c + 1) ? sm.inv.sM[r][c + 1] : zero_h;
        }
        *reinterpret_cast<__half2*>(A_inv + block_base + idx2) = out2;
    }
}

extern "C" int fused_kkt_tri_inv_64_launch(
    const void* k_h, const void* beta_all, const void* gc, void* A_inv,
    int N, void* stream
) {
    fused_kkt_tri_inv_64_kernel<<<N, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)k_h, (const float*)beta_all, (const float*)gc, (__half*)A_inv, N
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 8. chunk_fwd_h_wmma: CUDA Tensor-Core recurrence over chunks (CHUNK=64, D=128)
//    Grid: (2, BH), Block: 256 threads (8 warps). Each block handles V_BLOCK=64 (halves w/kd reads).
//    S [128, 64] stays in 4 accumulator<16x16x16, float> fragments per warp (32 regs/thread).
// -----------------------------------------------------------------------------
__global__ void chunk_fwd_h_wmma_kernel(
    const __half* __restrict__ uw,
    const __half* __restrict__ k_h,
    const float* __restrict__ gc_all,
    const float* __restrict__ gc_last,
    __half* __restrict__ h_all,
    __half* __restrict__ vn_out,
    float* __restrict__ state_out,
    int T_pad, int n_chunks
) {
    using namespace nvcuda;
    const int v_tile = blockIdx.x;   // 0..1
    const int bh = blockIdx.y;       // 0..BH-1
    const int v_base = v_tile * 64;
    const int tid = threadIdx.x;     // 0..255
    const int w = tid >> 5;          // 0..7

    __shared__ union {
        __half w[64][136];
        float f[64][64];
    } u;
    __shared__ __half sS[128][72];
    __shared__ __half sV[64][72];
    __shared__ float s_egd[64];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> S_frag[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) wmma::fill_fragment(S_frag[v], 0.0f);

    for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
        const size_t chunk_id = (size_t)bh * n_chunks + c_idx;
        const size_t h_base = chunk_id * 128 * 128 + v_base;
        const float gc_l = gc_last[chunk_id];
        if (tid < 64) {
            s_egd[tid] = __expf(gc_l - gc_all[chunk_id * 64 + tid]);
        }

        // 1a. Store top half of S_frag (warps 0..3 -> k=0..63) to u.f, h_all, sS
        if (w < 4) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                wmma::store_matrix_sync(&u.f[w * 16][v * 16], S_frag[v], 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 3;         // 0..63
            const int c8 = (idx & 7) * 8;   // 0,8..56
            uint4 pack;
            __half2* p2 = reinterpret_cast<__half2*>(&pack);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p2[j] = __floats2half2_rn(u.f[r][c8 + 2 * j], u.f[r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(&sS[r][c8]) = pack;
            *reinterpret_cast<uint4*>(h_all + h_base + (size_t)r * 128 + c8) = pack;
        }
        __syncthreads();

        // 1b. Store bottom half of S_frag (warps 4..7 -> k=64..127)
        if (w >= 4) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                wmma::store_matrix_sync(&u.f[(w - 4) * 16][v * 16], S_frag[v], 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) * 8;
            uint4 pack;
            __half2* p2 = reinterpret_cast<__half2*>(&pack);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p2[j] = __floats2half2_rn(u.f[r][c8 + 2 * j], u.f[r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(&sS[64 + r][c8]) = pack;
            *reinterpret_cast<uint4*>(h_all + h_base + (size_t)(64 + r) * 128 + c8) = pack;
        }
        __syncthreads();

        // 2. Load w [64, 128] into u.w using 4 uint4 loads per thread
        const __half* uw_ptr = uw + chunk_id * 64 * 256;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&u.w[r][c8]) =
                *reinterpret_cast<const uint4*>(uw_ptr + (size_t)r * 256 + 128 + c8);
        }
        __syncthreads();

        // 3. Compute w @ S [64, 64] (8 warps x 2 [16,16] tiles each)
        {
            const int m = w >> 1;          // 0..3
            const int n0 = (w & 1) * 2;    // 0 or 2
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> ws_acc[2];
            wmma::fill_fragment(ws_acc[0], 0.0f);
            wmma::fill_fragment(ws_acc[1], 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_w;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_s0, b_s1;
            #pragma unroll
            for (int k_step = 0; k_step < 8; ++k_step) {
                wmma::load_matrix_sync(a_w, &u.w[m * 16][k_step * 16], 136);
                wmma::load_matrix_sync(b_s0, &sS[k_step * 16][(n0 + 0) * 16], 72);
                wmma::load_matrix_sync(b_s1, &sS[k_step * 16][(n0 + 1) * 16], 72);
                wmma::mma_sync(ws_acc[0], a_w, b_s0, ws_acc[0]);
                wmma::mma_sync(ws_acc[1], a_w, b_s1, ws_acc[1]);
            }
            __syncthreads();
            wmma::store_matrix_sync(&u.f[m * 16][(n0 + 0) * 16], ws_acc[0], 64, wmma::mem_row_major);
            wmma::store_matrix_sync(&u.f[m * 16][(n0 + 1) * 16], ws_acc[1], 64, wmma::mem_row_major);
        }
        __syncthreads();

        // 4. vn = u - u.f, write to sV and vn_out; then load k_h * s_egd into u.w
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) * 8;
            const uint4 u_pack = *reinterpret_cast<const uint4*>(uw_ptr + (size_t)r * 256 + v_base + c8);
            const __half2* u2 = reinterpret_cast<const __half2*>(&u_pack);
            uint4 vn_pack;
            __half2* vn2 = reinterpret_cast<__half2*>(&vn_pack);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 uf = __half22float2(u2[j]);
                vn2[j] = __floats2half2_rn(uf.x - u.f[r][c8 + 2 * j], uf.y - u.f[r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(&sV[r][c8]) = vn_pack;
            *reinterpret_cast<uint4*>(vn_out + chunk_id * 64 * 128 + (size_t)r * 128 + v_base + c8) = vn_pack;
        }
        __syncthreads();
        {
            const __half* kh_ptr = k_h + ((size_t)bh * T_pad + (size_t)c_idx * 64) * 128;
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = tid + iter * 256;
                const int r = idx >> 4;
                const int c8 = (idx & 15) * 8;
                const float egd = s_egd[r];
                const uint4 kp = *reinterpret_cast<const uint4*>(kh_ptr + (size_t)r * 128 + c8);
                const __half2* k2 = reinterpret_cast<const __half2*>(&kp);
                uint4 kdp;
                __half2* kd2 = reinterpret_cast<__half2*>(&kdp);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(k2[j]);
                    kd2[j] = __floats2half2_rn(kf.x * egd, kf.y * egd);
                }
                *reinterpret_cast<uint4*>(&u.w[r][c8]) = kdp;
            }
        }
        __syncthreads();

        // 5. Update S_frag = S_frag * exp(gc_last) + kd^T @ vn
        const float cd = __expf(gc_l);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            #pragma unroll
            for (int e = 0; e < S_frag[v].num_elements; ++e) S_frag[v].x[e] *= cd;
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_kdT;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_vn;
            #pragma unroll
            for (int t_step = 0; t_step < 4; ++t_step) {
                wmma::load_matrix_sync(a_kdT, &u.w[t_step * 16][w * 16], 136);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    wmma::load_matrix_sync(b_vn, &sV[t_step * 16][v * 16], 72);
                    wmma::mma_sync(S_frag[v], a_kdT, b_vn, S_frag[v]);
                }
            }
        }
        __syncthreads();
    }

    // Store final fp32 state_out [BH, 128, 128]
    float* st_ptr = state_out + (size_t)bh * 128 * 128 + v_base;
    if (w < 4) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            wmma::store_matrix_sync(&u.f[w * 16][v * 16], S_frag[v], 64, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 3;
        const int c8 = (idx & 7) * 8;
        *reinterpret_cast<float4*>(st_ptr + (size_t)r * 128 + c8 + 0) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 0]);
        *reinterpret_cast<float4*>(st_ptr + (size_t)r * 128 + c8 + 4) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 4]);
    }
    __syncthreads();
    if (w >= 4) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            wmma::store_matrix_sync(&u.f[(w - 4) * 16][v * 16], S_frag[v], 64, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 3;
        const int c8 = (idx & 7) * 8;
        *reinterpret_cast<float4*>(st_ptr + (size_t)(64 + r) * 128 + c8 + 0) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 0]);
        *reinterpret_cast<float4*>(st_ptr + (size_t)(64 + r) * 128 + c8 + 4) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 4]);
    }
}

// V_BLOCK=32 variant for small BH (e.g. B=1, BH=16 -> 64 CTAs saturating all 58 L4 SMs!)
__global__ void chunk_fwd_h_wmma_v32_kernel(
    const __half* __restrict__ uw,
    const __half* __restrict__ k_h,
    const float* __restrict__ gc_all,
    const float* __restrict__ gc_last,
    __half* __restrict__ h_all,
    __half* __restrict__ vn_out,
    float* __restrict__ state_out,
    int T_pad, int n_chunks
) {
    using namespace nvcuda;
    const int v_tile = blockIdx.x;   // 0..3
    const int bh = blockIdx.y;       // 0..BH-1
    const int v_base = v_tile * 32;
    const int tid = threadIdx.x;     // 0..255 (8 warps)
    const int w = tid >> 5;          // 0..7

    __shared__ union {
        __half w[64][136];
        float f[128][32];
    } u;
    __shared__ __half sS[128][40];
    __shared__ __half sV[64][40];
    __shared__ float s_egd[64];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> S_frag[2];
    wmma::fill_fragment(S_frag[0], 0.0f);
    wmma::fill_fragment(S_frag[1], 0.0f);

    for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
        const size_t chunk_id = (size_t)bh * n_chunks + c_idx;
        const size_t h_base = chunk_id * 128 * 128 + v_base;
        const float gc_l = gc_last[chunk_id];
        if (tid < 64) {
            s_egd[tid] = __expf(gc_l - gc_all[chunk_id * 64 + tid]);
        }

        // 1. All 8 warps store S_frag[0..1] (full [128, 32] in ONE pass!)
        wmma::store_matrix_sync(&u.f[w * 16][0], S_frag[0], 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&u.f[w * 16][16], S_frag[1], 32, wmma::mem_row_major);
        __syncthreads();
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 2;         // 0..127
            const int c8 = (idx & 3) * 8;   // 0,8,16,24
            uint4 pack;
            __half2* p2 = reinterpret_cast<__half2*>(&pack);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p2[j] = __floats2half2_rn(u.f[r][c8 + 2 * j], u.f[r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(&sS[r][c8]) = pack;
            *reinterpret_cast<uint4*>(h_all + h_base + (size_t)r * 128 + c8) = pack;
        }
        __syncthreads();

        // 2. Load w [64, 128] into u.w
        const __half* uw_ptr = uw + chunk_id * 64 * 256;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&u.w[r][c8]) =
                *reinterpret_cast<const uint4*>(uw_ptr + (size_t)r * 256 + 128 + c8);
        }
        __syncthreads();

        // 3. w @ S [64, 32] (8 warps x 1 [16,16] tile each)
        {
            const int m = w >> 1;   // 0..3
            const int n = w & 1;    // 0..1
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> ws_acc;
            wmma::fill_fragment(ws_acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_w;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_s;
            #pragma unroll
            for (int k_step = 0; k_step < 8; ++k_step) {
                wmma::load_matrix_sync(a_w, &u.w[m * 16][k_step * 16], 136);
                wmma::load_matrix_sync(b_s, &sS[k_step * 16][n * 16], 40);
                wmma::mma_sync(ws_acc, a_w, b_s, ws_acc);
            }
            __syncthreads();
            wmma::store_matrix_sync(&u.f[m * 16][n * 16], ws_acc, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // 4. vn = u - u.f -> sV & vn_out; load k_h * s_egd -> u.w
        {
            const int r = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const uint4 u_pack = *reinterpret_cast<const uint4*>(uw_ptr + (size_t)r * 256 + v_base + c8);
            const __half2* u2 = reinterpret_cast<const __half2*>(&u_pack);
            uint4 vn_pack;
            __half2* vn2 = reinterpret_cast<__half2*>(&vn_pack);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 uf = __half22float2(u2[j]);
                vn2[j] = __floats2half2_rn(uf.x - u.f[r][c8 + 2 * j], uf.y - u.f[r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(&sV[r][c8]) = vn_pack;
            *reinterpret_cast<uint4*>(vn_out + chunk_id * 64 * 128 + (size_t)r * 128 + v_base + c8) = vn_pack;
        }
        __syncthreads();
        {
            const __half* kh_ptr = k_h + ((size_t)bh * T_pad + (size_t)c_idx * 64) * 128;
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = tid + iter * 256;
                const int r = idx >> 4;
                const int c8 = (idx & 15) * 8;
                const float egd = s_egd[r];
                const uint4 kp = *reinterpret_cast<const uint4*>(kh_ptr + (size_t)r * 128 + c8);
                const __half2* k2 = reinterpret_cast<const __half2*>(&kp);
                uint4 kdp;
                __half2* kd2 = reinterpret_cast<__half2*>(&kdp);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(k2[j]);
                    kd2[j] = __floats2half2_rn(kf.x * egd, kf.y * egd);
                }
                *reinterpret_cast<uint4*>(&u.w[r][c8]) = kdp;
            }
        }
        __syncthreads();

        // 5. S_frag = S_frag * exp(gc_l) + kd^T @ vn
        const float cd = __expf(gc_l);
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            #pragma unroll
            for (int e = 0; e < S_frag[v].num_elements; ++e) S_frag[v].x[e] *= cd;
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_kdT;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_vn;
            #pragma unroll
            for (int t_step = 0; t_step < 4; ++t_step) {
                wmma::load_matrix_sync(a_kdT, &u.w[t_step * 16][w * 16], 136);
                wmma::load_matrix_sync(b_vn, &sV[t_step * 16][0], 40);
                wmma::mma_sync(S_frag[0], a_kdT, b_vn, S_frag[0]);
                wmma::load_matrix_sync(b_vn, &sV[t_step * 16][16], 40);
                wmma::mma_sync(S_frag[1], a_kdT, b_vn, S_frag[1]);
            }
        }
        __syncthreads();
    }

    float* st_ptr = state_out + (size_t)bh * 128 * 128 + v_base;
    wmma::store_matrix_sync(&u.f[w * 16][0], S_frag[0], 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&u.f[w * 16][16], S_frag[1], 32, wmma::mem_row_major);
    __syncthreads();
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 2;
        const int c8 = (idx & 3) * 8;
        *reinterpret_cast<float4*>(st_ptr + (size_t)r * 128 + c8 + 0) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 0]);
        *reinterpret_cast<float4*>(st_ptr + (size_t)r * 128 + c8 + 4) = *reinterpret_cast<const float4*>(&u.f[r][c8 + 4]);
    }
}

extern "C" int chunk_fwd_h_wmma_launch(
    const void* uw, const void* k_h, const void* gc_all, const void* gc_last,
    void* h_all, void* vn_out, void* state_out,
    int BH, int T_pad, int n_chunks, void* stream
) {
    dim3 block(256);
    if (BH <= 32) {
        dim3 grid(4, BH);
        chunk_fwd_h_wmma_v32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __half*)uw, (const __half*)k_h, (const float*)gc_all, (const float*)gc_last,
            (__half*)h_all, (__half*)vn_out, (float*)state_out,
            T_pad, n_chunks
        );
    } else {
        dim3 grid(2, BH);
        chunk_fwd_h_wmma_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __half*)uw, (const __half*)k_h, (const float*)gc_all, (const float*)gc_last,
            (__half*)h_all, (__half*)vn_out, (float*)state_out,
            T_pad, n_chunks
        );
    }
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 9. fused_prep_decay_64: fuses prepare_gdn_prefill + _chunk_decay_prep into 1 pass.
//    Zero intermediate v_h, g_f, beta_f HBM buffers. Grid: (n_chunks, BH), Block: 128.
// -----------------------------------------------------------------------------
template <bool FROM_QZBA>
__global__ void fused_prep_decay_64_kernel_impl(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __half* __restrict__ qzba,
    int qzba_stride, int b_off, int a_off,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ qd_out,
    __half* __restrict__ rhs_out,
    float* __restrict__ beta_all,
    float* __restrict__ gc_all,
    float* __restrict__ gc_last,
    int B, int T, int T_pad, int n_chunks, int H, int D
) {
    const int c_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh % H;
    const size_t chunk_id = (size_t)bh * n_chunks + c_idx;
    const int tid = threadIdx.x;     // 0..127
    const int w = tid >> 5;          // 0..3
    const int lane = tid & 31;       // 0..31

    __shared__ float s_g31;
    __shared__ float s_gc[64];
    __shared__ float s_eg[64];
    __shared__ float s_b[64];
    __shared__ float s_beg[64];

    float val = 0.0f;
    float beta_v = 0.0f;
    if (tid < 64) {
        const int t = c_idx * 64 + tid;
        if (t < T) {
            float a_val, b_val;
            if constexpr (FROM_QZBA) {
                const size_t q_row = ((size_t)b * T + t) * qzba_stride;
                a_val = __half2float(qzba[q_row + a_off + h]);
                b_val = __half2float(qzba[q_row + b_off + h]);
            } else {
                a_val = __bfloat162float(a_in[((size_t)b * T + t) * H + h]);
                b_val = __bfloat162float(b_in[((size_t)b * T + t) * H + h]);
            }
            const float x_sp = a_val + dt_bias[h];
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            val = -expf(A_log[h]) * sp;
            beta_v = 1.0f / (1.0f + expf(-b_val));
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += up;
        }
        if (tid == 31) s_g31 = val;
    }
    __syncthreads();

    if (tid < 64) {
        if (w == 1) val += s_g31;
        s_gc[tid] = val;
    }
    __syncthreads();

    if (tid < 64) {
        const float gc_l = s_gc[63];
        const float eg = __expf(val);
        s_eg[tid] = eg;
        s_b[tid] = beta_v;
        s_beg[tid] = beta_v * eg;
        beta_all[chunk_id * 64 + tid] = beta_v;
        gc_all[chunk_id * 64 + tid] = val;
        if (tid == 63) gc_last[chunk_id] = gc_l;
    }
    __syncthreads();

    const int C_in = 3 * H * D;
    const uint2 zero_u2 = make_uint2(0, 0);
    for (int t_loc = w; t_loc < 64; t_loc += 4) {
        const int t = c_idx * 64 + t_loc;
        const size_t out_base = ((size_t)bh * T_pad + t) * D + lane * 4;
        const size_t rhs_base = (chunk_id * 64 + t_loc) * (2 * D) + lane * 4;
        if (t >= T) {
            *reinterpret_cast<uint2*>(q_out + out_base) = zero_u2;
            *reinterpret_cast<uint2*>(k_out + out_base) = zero_u2;
            *reinterpret_cast<uint2*>(qd_out + out_base) = zero_u2;
            *reinterpret_cast<uint2*>(rhs_out + rhs_base) = zero_u2;
            *reinterpret_cast<uint2*>(rhs_out + rhs_base + D) = zero_u2;
            continue;
        }

        const size_t in_base = ((size_t)b * T + t) * C_in + (size_t)h * D + lane * 4;
        const uint2 q_u2 = *reinterpret_cast<const uint2*>(qkv + in_base);
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(qkv + in_base + (size_t)H * D);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(qkv + in_base + (size_t)(2 * H) * D);

        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_u2);

        float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
        float2 vf0 = __bfloat1622float2(v2[0]), vf1 = __bfloat1622float2(v2[1]);

        float q_ss = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        float k_ss = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
            k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
        }

        const float q_norm = rsqrtf(q_ss + 1e-6f) * (1.0f / sqrtf(128.0f));
        const float k_norm = rsqrtf(k_ss + 1e-6f);

        const float q0 = qf0.x * q_norm, q1 = qf0.y * q_norm, q2v = qf1.x * q_norm, q3v = qf1.y * q_norm;
        const float k0 = kf0.x * k_norm, k1 = kf0.y * k_norm, k2v = kf1.x * k_norm, k3v = kf1.y * k_norm;

        const float eg = s_eg[t_loc];
        const float bv = s_b[t_loc];
        const float beg = s_beg[t_loc];

        uint2 p;
        __half2* p2 = reinterpret_cast<__half2*>(&p);

        p2[0] = __floats2half2_rn(q0, q1); p2[1] = __floats2half2_rn(q2v, q3v);
        *reinterpret_cast<uint2*>(q_out + out_base) = p;

        p2[0] = __floats2half2_rn(k0, k1); p2[1] = __floats2half2_rn(k2v, k3v);
        *reinterpret_cast<uint2*>(k_out + out_base) = p;

        p2[0] = __floats2half2_rn(q0 * eg, q1 * eg); p2[1] = __floats2half2_rn(q2v * eg, q3v * eg);
        *reinterpret_cast<uint2*>(qd_out + out_base) = p;

        p2[0] = __floats2half2_rn(vf0.x * bv, vf0.y * bv); p2[1] = __floats2half2_rn(vf1.x * bv, vf1.y * bv);
        *reinterpret_cast<uint2*>(rhs_out + rhs_base) = p;

        p2[0] = __floats2half2_rn(k0 * beg, k1 * beg); p2[1] = __floats2half2_rn(k2v * beg, k3v * beg);
        *reinterpret_cast<uint2*>(rhs_out + rhs_base + D) = p;
    }
}

extern "C" int fused_prep_decay_64_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias,
    void* q_out, void* k_out, void* qd_out,
    void* rhs_out, void* beta_all, void* gc_all, void* gc_last,
    int B, int T, int T_pad, int n_chunks, int H, int D, void* stream
) {
    dim3 block(128);
    dim3 grid(n_chunks, B * H);
    fused_prep_decay_64_kernel_impl<false><<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
        nullptr, 0, 0, 0,
        (const float*)A_log, (const float*)dt_bias,
        (__half*)q_out, (__half*)k_out, (__half*)qd_out,
        (__half*)rhs_out, (float*)beta_all, (float*)gc_all, (float*)gc_last,
        B, T, T_pad, n_chunks, H, D
    );
    return (int)cudaGetLastError();
}

extern "C" int fused_prep_decay_64_qzba_launch(
    const void* qkv, const void* qzba, int qzba_stride, int b_off, int a_off,
    const void* A_log, const void* dt_bias,
    void* q_out, void* k_out, void* qd_out,
    void* rhs_out, void* beta_all, void* gc_all, void* gc_last,
    int B, int T, int T_pad, int n_chunks, int H, int D, void* stream
) {
    dim3 block(128);
    dim3 grid(n_chunks, B * H);
    fused_prep_decay_64_kernel_impl<true><<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, nullptr, nullptr,
        (const __half*)qzba, qzba_stride, b_off, a_off,
        (const float*)A_log, (const float*)dt_bias,
        (__half*)q_out, (__half*)k_out, (__half*)qd_out,
        (__half*)rhs_out, (float*)beta_all, (float*)gc_all, (float*)gc_last,
        B, T, T_pad, n_chunks, H, D
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 10. causal_decay_fp16 + cast_transpose_o: fast CUDA prefill final ops
// -----------------------------------------------------------------------------
__global__ void causal_decay_fp16_kernel(
    const __half* __restrict__ qk_raw,
    const float* __restrict__ gc_all,
    __half* __restrict__ attn_out,
    int N
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;  // 0..127
    __shared__ float s_gc[64];
    if (tid < 64) s_gc[tid] = gc_all[(size_t)n * 64 + tid];
    __syncthreads();

    const size_t base = (size_t)n * 4096;
    for (int idx2 = tid * 2; idx2 < 4096; idx2 += 256) {
        const int r = idx2 >> 6;
        const int c = idx2 & 63;
        const __half2 qk2 = *reinterpret_cast<const __half2*>(qk_raw + base + idx2);
        const float2 qkf = __half22float2(qk2);
        const float d0 = (r >= c) ? __expf(s_gc[r] - s_gc[c]) : 0.0f;
        const float d1 = (r >= c + 1) ? __expf(s_gc[r] - s_gc[c + 1]) : 0.0f;
        *reinterpret_cast<__half2*>(attn_out + base + idx2) = __floats2half2_rn(qkf.x * d0, qkf.y * d1);
    }
}

extern "C" int causal_decay_fp16_launch(
    const void* qk_raw, const void* gc_all, void* attn_out, int N, void* stream
) {
    causal_decay_fp16_kernel<<<N, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)qk_raw, (const float*)gc_all, (__half*)attn_out, N
    );
    return (int)cudaGetLastError();
}

// Fuses lower-triangular q @ k^T (10/16 16x16 WMMA blocks) + causal decay mask
// in SMEM -> attn_out [N, 64, 64] fp16, eliminating qk_raw HBM writes & reads.
__global__ void fused_causal_qk_64_kernel(
    const __half* __restrict__ q_h,
    const __half* __restrict__ k_h,
    const float* __restrict__ gc_all,
    __half* __restrict__ attn_out,
    int N
) {
    using namespace nvcuda;
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int w = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gc[64];
    __shared__ union {
        struct {
            __half sQ[64][72];
            __half sK[64][72];
        } qk;
        __half sOut[64][64];
    } sm;
    __shared__ float sF[32][32];

    if (tid < 64) s_gc[tid] = gc_all[(size_t)n * 64 + tid];

    const int rb[3] = {
        w,
        (w == 0) ? 1 : (w == 1 ? 2 : 3),
        (w == 0) ? 2 : (w == 1 ? 3 : 3)
    };
    const int cb[3] = {
        w,
        (w == 0) ? 0 : (w == 1 ? 1 : 1),
        (w == 0) ? 0 : (w == 1 ? 0 : 2)
    };
    const int cnt = (w < 3) ? 3 : 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[3];
    #pragma unroll
    for (int m = 0; m < 3; ++m) wmma::fill_fragment(acc[m], 0.0f);

    const size_t d_base = (size_t)n * 64 * 128;
    for (int d0 = 0; d0 < 128; d0 += 64) {
        for (int rp = 0; rp < 64; rp += 16) {
            const int rr = rp + (tid >> 3);
            const int cc = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(&sm.qk.sQ[rr][cc]) =
                *reinterpret_cast<const uint4*>(q_h + d_base + (size_t)rr * 128 + d0 + cc);
            *reinterpret_cast<uint4*>(&sm.qk.sK[rr][cc]) =
                *reinterpret_cast<const uint4*>(k_h + d_base + (size_t)rr * 128 + d0 + cc);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_f;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            for (int m = 0; m < cnt; ++m) {
                wmma::load_matrix_sync(a_f, &sm.qk.sQ[rb[m] * 16][ds * 16], 72);
                wmma::load_matrix_sync(b_f, &sm.qk.sK[cb[m] * 16][ds * 16], 72);
                wmma::mma_sync(acc[m], a_f, b_f, acc[m]);
            }
        }
        __syncthreads();
    }

    const __half zero_h = __float2half_rn(0.0f);
    for (int idx = tid; idx < 4096; idx += 128) {
        sm.sOut[idx >> 6][idx & 63] = zero_h;
    }

    auto flush_attn = [&](int slot, int r_blk, int c_blk, bool active_copy) __attribute__((always_inline)) {
        __syncthreads();
        if (active_copy) {
            const int sr = (slot >> 1) * 16, sc = (slot & 1) * 16;
            for (int i = 0; i < 8; ++i) {
                const int el = lane + i * 32;
                const int rl = el >> 4, cl = el & 15;
                const int r = r_blk * 16 + rl;
                const int c = c_blk * 16 + cl;
                if (r >= c) {
                    sm.sOut[r][c] = __float2half_rn(sF[sr + rl][sc + cl] * __expf(s_gc[r] - s_gc[c]));
                }
            }
        }
        __syncthreads();
    };

    wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc[0], 32, wmma::mem_row_major);
    flush_attn(w, w, w, true);
    if (w < 3) wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc[1], 32, wmma::mem_row_major);
    flush_attn(w, rb[1], cb[1], w < 3);
    if (w < 3) wmma::store_matrix_sync(&sF[(w >> 1) * 16][(w & 1) * 16], acc[2], 32, wmma::mem_row_major);
    flush_attn(w, rb[2], cb[2], w < 3);

    const size_t out_base = (size_t)n * 4096;
    for (int idx8 = tid * 8; idx8 < 4096; idx8 += 128 * 8) {
        *reinterpret_cast<uint4*>(attn_out + out_base + idx8) =
            *reinterpret_cast<const uint4*>(&sm.sOut[idx8 >> 6][idx8 & 63]);
    }
}

extern "C" int fused_causal_qk_64_launch(
    const void* q_h, const void* k_h, const void* gc_all, void* attn_out, int N, void* stream
) {
    fused_causal_qk_64_kernel<<<N, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)q_h, (const __half*)k_h, (const float*)gc_all, (__half*)attn_out, N
    );
    return (int)cudaGetLastError();
}

__global__ void cast_transpose_o_kernel(
    const __half* __restrict__ o_h,
    __nv_bfloat16* __restrict__ o_out,
    int B, int T, int T_pad, int H, int D
) {
    const int t = blockIdx.x * 4 + threadIdx.y;
    const int bh = blockIdx.y;
    if (t >= T) return;
    const int b = bh / H;
    const int h = bh % H;
    const int lane = threadIdx.x;  // 0..31, 4 elements per lane (D=128)

    const size_t in_idx = ((size_t)bh * T_pad + t) * D + lane * 4;
    const size_t out_idx = (((size_t)b * T + t) * H + h) * D + lane * 4;

    const uint2 in_u2 = *reinterpret_cast<const uint2*>(o_h + in_idx);
    const __half2* h2 = reinterpret_cast<const __half2*>(&in_u2);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);

    uint2 out_u2;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    b2[0] = __floats2bfloat162_rn(f0.x, f0.y);
    b2[1] = __floats2bfloat162_rn(f1.x, f1.y);
    *reinterpret_cast<uint2*>(o_out + out_idx) = out_u2;
}

extern "C" int cast_transpose_o_launch(
    const void* o_h, void* o_out, int B, int T, int T_pad, int H, int D, void* stream
) {
    dim3 block(32, 4);
    dim3 grid((T + 3) / 4, B * H);
    cast_transpose_o_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)o_h, (__nv_bfloat16*)o_out, B, T, T_pad, H, D
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 11. FastBackbone E2E fused fp16 kernels + Split-K GQA Flash-Decode
// -----------------------------------------------------------------------------
__global__ void swiglu_fp16_kernel(
    const __half* __restrict__ gu,
    __half* __restrict__ out,
    int n_rows, int inter
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;  // 0..255
    const size_t in_row = (size_t)r * (2 * inter);
    const size_t out_row = (size_t)r * inter;
    for (int c8 = tid * 8; c8 < inter; c8 += 256 * 8) {
        const uint4 g_u4 = *reinterpret_cast<const uint4*>(gu + in_row + c8);
        const uint4 u_u4 = *reinterpret_cast<const uint4*>(gu + in_row + inter + c8);
        const __half2* g2 = reinterpret_cast<const __half2*>(&g_u4);
        const __half2* u2 = reinterpret_cast<const __half2*>(&u_u4);
        uint4 o_u4;
        __half2* o2 = reinterpret_cast<__half2*>(&o_u4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __half22float2(g2[j]);
            const float2 uf = __half22float2(u2[j]);
            const float s0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
            const float s1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
            o2[j] = __floats2half2_rn(s0, s1);
        }
        *reinterpret_cast<uint4*>(out + out_row + c8) = o_u4;
    }
}

extern "C" int swiglu_fp16_launch(
    const void* gu, void* out, int n_rows, int inter, void* stream
) {
    swiglu_fp16_kernel<<<n_rows, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)gu, (__half*)out, n_rows, inter
    );
    return (int)cudaGetLastError();
}

template <int D, int THREADS>
__global__ void rmsnorm_zc_fp16_kernel(
    const __half* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ y,
    int n_rows, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= n_rows) return;

    const size_t base = (size_t)row * D + tid * 4;
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(x + base);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w + tid * 4));
    const __half2* x2 = reinterpret_cast<const __half2*>(&x_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);

    float2 xf0 = __half22float2(x2[0]), xf1 = __half22float2(x2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    float r;
    if constexpr (THREADS == 32) {
        r = rsqrtf(ss * (1.0f / (float)D) + eps);
    } else {
        constexpr int NWARPS = THREADS / 32;
        __shared__ float s_warp[NWARPS];
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_warp[warp_id] = ss;
        __syncthreads();
        if (warp_id == 0) {
            float total = (lane < NWARPS) ? s_warp[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
            if (lane == 0) s_warp[0] = rsqrtf(total * (1.0f / (float)D) + eps);
        }
        __syncthreads();
        r = s_warp[0];
    }

    uint2 out_u2;
    __half2* out2 = reinterpret_cast<__half2*>(&out_u2);
    out2[0] = __floats2half2_rn(xf0.x * r * (1.0f + wf0.x), xf0.y * r * (1.0f + wf0.y));
    out2[1] = __floats2half2_rn(xf1.x * r * (1.0f + wf1.x), xf1.y * r * (1.0f + wf1.y));
    *reinterpret_cast<uint2*>(y + base) = out_u2;
}

extern "C" int rmsnorm_zc_fp16_launch(
    const void* x, const void* w, void* y, int n_rows, int D, float eps, void* stream
) {
    if (D == 1024) {
        rmsnorm_zc_fp16_kernel<1024, 256><<<n_rows, 256, 0, (cudaStream_t)stream>>>(
            (const __half*)x, (const __nv_bfloat16*)w, (__half*)y, n_rows, eps
        );
    } else if (D == 256) {
        rmsnorm_zc_fp16_kernel<256, 64><<<n_rows, 64, 0, (cudaStream_t)stream>>>(
            (const __half*)x, (const __nv_bfloat16*)w, (__half*)y, n_rows, eps
        );
    } else {
        return 1;
    }
    return (int)cudaGetLastError();
}

// Fuses h = h + dx (in-place on h) + y = rmsnorm_zc(h, w, eps) for D=1024 (256 threads)
__global__ void add_rmsnorm_zc_fp16_kernel(
    __half* __restrict__ h,
    const __half* __restrict__ dx,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ y,
    int n_rows, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    if (row >= n_rows) return;

    const size_t base = (size_t)row * 1024 + tid * 4;
    const uint2 h_u2 = *reinterpret_cast<const uint2*>(h + base);
    const uint2 dx_u2 = *reinterpret_cast<const uint2*>(dx + base);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w + tid * 4));

    const __half2* h2 = reinterpret_cast<const __half2*>(&h_u2);
    const __half2* dx2 = reinterpret_cast<const __half2*>(&dx_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);

    float2 hf0 = __half22float2(h2[0]), hf1 = __half22float2(h2[1]);
    float2 dxf0 = __half22float2(dx2[0]), dxf1 = __half22float2(dx2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    const float s0 = hf0.x + dxf0.x, s1 = hf0.y + dxf0.y;
    const float s2 = hf1.x + dxf1.x, s3 = hf1.y + dxf1.y;

    uint2 h_out_u2;
    __half2* ho2 = reinterpret_cast<__half2*>(&h_out_u2);
    ho2[0] = __floats2half2_rn(s0, s1);
    ho2[1] = __floats2half2_rn(s2, s3);
    *reinterpret_cast<uint2*>(h + base) = h_out_u2;

    float ss = s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    __shared__ float s_warp[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
        if (lane == 0) s_warp[0] = rsqrtf(total * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float r = s_warp[0];

    uint2 y_u2;
    __half2* yo2 = reinterpret_cast<__half2*>(&y_u2);
    yo2[0] = __floats2half2_rn(s0 * r * (1.0f + wf0.x), s1 * r * (1.0f + wf0.y));
    yo2[1] = __floats2half2_rn(s2 * r * (1.0f + wf1.x), s3 * r * (1.0f + wf1.y));
    *reinterpret_cast<uint2*>(y + base) = y_u2;
}

extern "C" int add_rmsnorm_zc_fp16_launch(
    void* h, const void* dx, const void* w, void* y, int n_rows, float eps, void* stream
) {
    add_rmsnorm_zc_fp16_kernel<<<n_rows, 256, 0, (cudaStream_t)stream>>>(
        (__half*)h, (const __half*)dx, (const __nv_bfloat16*)w, (__half*)y, n_rows, eps
    );
    return (int)cudaGetLastError();
}

// Prefill helper: splits qzba [N_tok, 8224] fp16 -> contiguous bf16 qkv, z, b, a in 1 pass
__global__ void split_qzba_prefill_kernel(
    const __half* __restrict__ qzba,
    __nv_bfloat16* __restrict__ qkv_out,
    __nv_bfloat16* __restrict__ z_out,
    __nv_bfloat16* __restrict__ b_out,
    __nv_bfloat16* __restrict__ a_out,
    int N_tok, int C, int Z_dim, int H
) {
    const int tok = blockIdx.x;
    if (tok >= N_tok) return;
    const int tid = threadIdx.x;  // 0..255
    const int stride = C + Z_dim + 2 * H;
    const __half* row = qzba + (size_t)tok * stride;

    for (int i4 = tid * 4; i4 < C; i4 += 256 * 4) {
        const uint2 hu = *reinterpret_cast<const uint2*>(row + i4);
        const __half2* h2 = reinterpret_cast<const __half2*>(&hu);
        const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        uint2 bu;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&bu);
        b2[0] = __floats2bfloat162_rn(f0.x, f0.y);
        b2[1] = __floats2bfloat162_rn(f1.x, f1.y);
        *reinterpret_cast<uint2*>(qkv_out + (size_t)tok * C + i4) = bu;
    }
    for (int i4 = tid * 4; i4 < Z_dim; i4 += 256 * 4) {
        const uint2 hu = *reinterpret_cast<const uint2*>(row + C + i4);
        const __half2* h2 = reinterpret_cast<const __half2*>(&hu);
        const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        uint2 bu;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&bu);
        b2[0] = __floats2bfloat162_rn(f0.x, f0.y);
        b2[1] = __floats2bfloat162_rn(f1.x, f1.y);
        *reinterpret_cast<uint2*>(z_out + (size_t)tok * Z_dim + i4) = bu;
    }
    if (tid < H) {
        b_out[(size_t)tok * H + tid] = __float2bfloat16_rn(__half2float(row[C + Z_dim + tid]));
        a_out[(size_t)tok * H + tid] = __float2bfloat16_rn(__half2float(row[C + Z_dim + H + tid]));
    }
}

extern "C" int split_qzba_prefill_launch(
    const void* qzba, void* qkv_out, void* z_out, void* b_out, void* a_out,
    int N_tok, int C, int Z_dim, int H, void* stream
) {
    split_qzba_prefill_kernel<<<N_tok, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)qzba, (__nv_bfloat16*)qkv_out, (__nv_bfloat16*)z_out,
        (__nv_bfloat16*)b_out, (__nv_bfloat16*)a_out, N_tok, C, Z_dim, H
    );
    return (int)cudaGetLastError();
}

// Zero-copy strided GDN decode chain reading directly from qzba [B, 8224] fp16
__global__ void conv1d_decode_strided_fp16_kernel(
    const __half* __restrict__ qzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ q1_out,
    int B, int C, int qzba_stride
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const size_t sc_idx = ((size_t)b * C + c) * 4;
    const uint2 st_u2 = *reinterpret_cast<const uint2*>(conv_state + sc_idx);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
    const float x_val = __half2float(qzba[(size_t)b * qzba_stride + c]);
    const __nv_bfloat16 x_bf = __float2bfloat16_rn(x_val);

    const __nv_bfloat16* st_bf = reinterpret_cast<const __nv_bfloat16*>(&st_u2);
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_u2);

    uint2 new_st_u2;
    __nv_bfloat16* new_st_bf = reinterpret_cast<__nv_bfloat16*>(&new_st_u2);
    new_st_bf[0] = st_bf[1];
    new_st_bf[1] = st_bf[2];
    new_st_bf[2] = st_bf[3];
    new_st_bf[3] = x_bf;
    *reinterpret_cast<uint2*>(conv_state + sc_idx) = new_st_u2;

    float acc = __bfloat162float(new_st_bf[0]) * __bfloat162float(w_bf[0])
              + __bfloat162float(new_st_bf[1]) * __bfloat162float(w_bf[1])
              + __bfloat162float(new_st_bf[2]) * __bfloat162float(w_bf[2])
              + __bfloat162float(new_st_bf[3]) * __bfloat162float(w_bf[3]);
    q1_out[(size_t)b * C + c] = __float2bfloat16_rn(acc / (1.0f + expf(-acc)));
}

// gdn_decode_strided_fp16_kernel unified into gdn_decode_kernel_impl<true> above.

__global__ void gated_rmsnorm_strided_fp16_kernel(
    const __nv_bfloat16* __restrict__ o_in,
    const __half* __restrict__ qzba,
    const float* __restrict__ w,
    __half* __restrict__ y_out,
    int B, int H, int qzba_stride, int z_off, float eps
) {
    const int n_rows = B * H;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const int b = row / H;
    const int h = row % H;

    const size_t o_base = (size_t)row * 128 + lane * 4;
    const size_t z_base = (size_t)b * qzba_stride + z_off + (size_t)h * 128 + lane * 4;

    const uint2 o_u2 = *reinterpret_cast<const uint2*>(o_in + o_base);
    const uint2 z_u2 = *reinterpret_cast<const uint2*>(qzba + z_base);
    const float4 w_f4 = __ldg(reinterpret_cast<const float4*>(w + lane * 4));

    const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&o_u2);
    const __half2* z2 = reinterpret_cast<const __half2*>(&z_u2);
    float2 of0 = __bfloat1622float2(o2[0]), of1 = __bfloat1622float2(o2[1]);
    float2 zf0 = __half22float2(z2[0]), zf1 = __half22float2(z2[1]);

    float ss = of0.x * of0.x + of0.y * of0.y + of1.x * of1.x + of1.y * of1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint2 out_u2;
    __half2* out2 = reinterpret_cast<__half2*>(&out_u2);
    out2[0] = __floats2half2_rn(
        w_f4.x * of0.x * r * (zf0.x / (1.0f + expf(-zf0.x))),
        w_f4.y * of0.y * r * (zf0.y / (1.0f + expf(-zf0.y)))
    );
    out2[1] = __floats2half2_rn(
        w_f4.z * of1.x * r * (zf1.x / (1.0f + expf(-zf1.x))),
        w_f4.w * of1.y * r * (zf1.y / (1.0f + expf(-zf1.y)))
    );
    *reinterpret_cast<uint2*>(y_out + o_base) = out_u2;
}

extern "C" int gdn_decode_step_fp16_launch(
    const void* qzba, void* conv_state, const void* conv_w,
    void* q1_buf, const void* A_log, const void* dt_bias,
    void* ssm_state, void* o_buf, const void* norm_w, void* y_out,
    int B, int C, int H, int D, int qzba_stride, int z_off, int b_off, int a_off,
    float eps, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    {
        dim3 block(256);
        dim3 grid((C + 255) / 256, B);
        conv1d_decode_strided_fp16_kernel<<<grid, block, 0, st>>>(
            (const __half*)qzba, (__nv_bfloat16*)conv_state, (const __nv_bfloat16*)conv_w,
            (__nv_bfloat16*)q1_buf, B, C, qzba_stride
        );
    }
    {
        if (B >= 16) {
            dim3 block(256);
            dim3 grid(H, B);
            gdn_decode_vec4_kernel_impl<true><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)q1_buf, nullptr, nullptr, (const __half*)qzba,
                (const float*)A_log, (const float*)dt_bias, (float*)ssm_state,
                (__nv_bfloat16*)o_buf, B, H, D, qzba_stride, b_off, a_off
            );
        } else {
            dim3 block(64);
            dim3 grid(4, H, B);
            gdn_decode_kernel_impl<true><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)q1_buf, nullptr, nullptr, (const __half*)qzba,
                (const float*)A_log, (const float*)dt_bias, (float*)ssm_state,
                (__nv_bfloat16*)o_buf, B, H, D, qzba_stride, b_off, a_off
            );
        }
    }
    {
        const int n_rows = B * H;
        const int rows_per_blk = (n_rows <= 64) ? 1 : 4;
        dim3 block(32 * rows_per_blk);
        dim3 grid((n_rows + rows_per_blk - 1) / rows_per_blk);
        gated_rmsnorm_strided_fp16_kernel<<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)o_buf, (const __half*)qzba, (const float*)norm_w,
            (__half*)y_out, B, H, qzba_stride, z_off, eps
        );
    }
    return (int)cudaGetLastError();
}

// Attn decode Step A: rmsnorm(q, k) + partial RoPE(0..63) + write k_cache & v_cache at pos
// Grid: (n_q_heads + n_kv_heads = 10, B), Block: 64 threads (D=256, 4 elems/thread)
__global__ void attn_prep_rope_cache_fp16_kernel(
    const __half* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const __half* __restrict__ cos_table,
    const __half* __restrict__ sin_table,
    const int64_t* __restrict__ pos_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int B, int max_len, float eps
) {
    const int head_id = blockIdx.x;  // 0..7 = q, 8..9 = k/v
    const int b = blockIdx.y;
    const int tid = threadIdx.x;     // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid * 4;
    const int pos = (int)(*pos_ptr);

    // qkv row [B, 5120]: q_raw [0..4095] (8 heads * 2 * 256), k [4096..4607], v [4608..5119]
    const size_t qkv_b = (size_t)b * 5120;
    const __half* in_ptr;
    const __nv_bfloat16* nw_ptr;
    if (head_id < 8) {
        in_ptr = qkv + qkv_b + (size_t)head_id * 512;
        nw_ptr = q_norm;
    } else {
        const int kv_h = head_id - 8;
        in_ptr = qkv + qkv_b + 4096 + (size_t)kv_h * 256;
        nw_ptr = k_norm;
        // Concurrently copy v [256] into v_cache[b, kv_h, pos, :]
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(qkv + qkv_b + 4608 + (size_t)kv_h * 256 + d0);
        *reinterpret_cast<uint2*>(v_cache + (((size_t)b * 2 + kv_h) * max_len + pos) * 256 + d0) = v_u2;
    }

    const uint2 x_u2 = *reinterpret_cast<const uint2*>(in_ptr + d0);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(nw_ptr + d0));
    const __half2* x2 = reinterpret_cast<const __half2*>(&x_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);
    float2 xf0 = __half22float2(x2[0]), xf1 = __half22float2(x2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp_id] = ss;
    __syncthreads();
    const float r = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 256.0f) + eps);

    float n0 = xf0.x * r * (1.0f + wf0.x);
    float n1 = xf0.y * r * (1.0f + wf0.y);
    float n2 = xf1.x * r * (1.0f + wf1.x);
    float n3 = xf1.y * r * (1.0f + wf1.y);

    // Partial RoPE on first 64 dims (tid 0..15 in warp 0)
    if (warp_id == 0) {
        const float o0 = __shfl_xor_sync(0xffffffffu, n0, 8);
        const float o1 = __shfl_xor_sync(0xffffffffu, n1, 8);
        const float o2 = __shfl_xor_sync(0xffffffffu, n2, 8);
        const float o3 = __shfl_xor_sync(0xffffffffu, n3, 8);
        if (tid < 16) {
            const uint2 cu2 = *reinterpret_cast<const uint2*>(cos_table + (size_t)pos * 64 + d0);
            const uint2 su2 = *reinterpret_cast<const uint2*>(sin_table + (size_t)pos * 64 + d0);
            const __half2* c2 = reinterpret_cast<const __half2*>(&cu2);
            const __half2* s2 = reinterpret_cast<const __half2*>(&su2);
            const float2 cf0 = __half22float2(c2[0]), cf1 = __half22float2(c2[1]);
            const float2 sf0 = __half22float2(s2[0]), sf1 = __half22float2(s2[1]);
            const float sgn = (tid < 8) ? -1.0f : 1.0f;
            n0 = n0 * cf0.x + sgn * o0 * sf0.x;
            n1 = n1 * cf0.y + sgn * o1 * sf0.y;
            n2 = n2 * cf1.x + sgn * o2 * sf1.x;
            n3 = n3 * cf1.y + sgn * o3 * sf1.y;
        }
    }

    uint2 out_u2;
    __half2* o2 = reinterpret_cast<__half2*>(&out_u2);
    o2[0] = __floats2half2_rn(n0, n1);
    o2[1] = __floats2half2_rn(n2, n3);
    if (head_id < 8) {
        *reinterpret_cast<uint2*>(q_out + ((size_t)b * 8 + head_id) * 256 + d0) = out_u2;
    } else {
        const int kv_h = head_id - 8;
        *reinterpret_cast<uint2*>(k_cache + (((size_t)b * 2 + kv_h) * max_len + pos) * 256 + d0) = out_u2;
    }
}

// Attn decode Step B: 4-warp Split-K GQA Flash-Decode with simultaneous K+V prefetch
__global__ void gqa_flash_decode_split_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int64_t* __restrict__ pos_ptr,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int B, int max_len, int n_splits, float scale
) {
    const int split = blockIdx.x;
    const int kv_h = blockIdx.y;   // 0..1
    const int b = blockIdx.z;
    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int w = tid >> 5;        // 0..3
    const int lane = tid & 31;     // 0..31, 8 elements per lane (D=256)
    const int d8 = lane * 8;

    const int seq_len = (int)(*pos_ptr) + 1;
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int t0 = split * chunk;
    const int t1 = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    const int ml_idx = ((b * 2 + kv_h) * n_splits + split) * 4;
    if (t0 >= t1) {
        if (tid < 4) {
            partial_m[ml_idx + tid] = -1e30f;
            partial_l[ml_idx + tid] = 0.0f;
        }
        return;
    }

    __shared__ float s_m[4][4];
    __shared__ float s_l[4][4];
    __shared__ float s_o[4][4][256];

    float q_reg[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 qu4 = *reinterpret_cast<const uint4*>(q_in + ((size_t)b * 8 + kv_h * 4 + g) * 256 + d8);
        const __half2* q2 = reinterpret_cast<const __half2*>(&qu4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 qf = __half22float2(q2[j]);
            q_reg[g][2 * j + 0] = qf.x;
            q_reg[g][2 * j + 1] = qf.y;
        }
    }

    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
    }

    const __half* k_base = k_cache + ((size_t)b * 2 + kv_h) * max_len * 256 + d8;
    const __half* v_base = v_cache + ((size_t)b * 2 + kv_h) * max_len * 256 + d8;

    for (int t = t0 + w; t < t1; t += 4) {
        // Issue BOTH K and V 128-bit streaming loads BEFORE reductions for 2x MLP
        const uint4 ku4 = __ldcs(reinterpret_cast<const uint4*>(k_base + (size_t)t * 256));
        const uint4 vu4 = __ldcs(reinterpret_cast<const uint4*>(v_base + (size_t)t * 256));

        const __half2* k2 = reinterpret_cast<const __half2*>(&ku4);
        float k_reg[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 kf = __half22float2(k2[j]);
            k_reg[2 * j + 0] = kf.x;
            k_reg[2 * j + 1] = kf.y;
        }

        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sc[g] += q_reg[g][j] * k_reg[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sc[g] += __shfl_xor_sync(0xffffffffu, sc[g], off);
            sc[g] *= scale;
        }

        const __half2* v2 = reinterpret_cast<const __half2*>(&vu4);
        float v_reg[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf = __half22float2(v2[j]);
            v_reg[2 * j + 0] = vf.x;
            v_reg[2 * j + 1] = vf.y;
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float m_new = fmaxf(m[g], sc[g]);
            const float alpha = __expf(m[g] - m_new);
            const float p = __expf(sc[g] - m_new);
            m[g] = m_new;
            l[g] = l[g] * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * alpha + p * v_reg[j];
        }
    }

    if (lane < 4) {
        s_m[w][lane] = m[lane];
        s_l[w][lane] = l[lane];
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<float4*>(&s_o[w][g][d8 + 0]) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        *reinterpret_cast<float4*>(&s_o[w][g][d8 + 4]) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
    }
    __syncthreads();

    if (w == 0) {
        const size_t o_base = (size_t)ml_idx * 256 + d8;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float m_max = s_m[0][g];
            #pragma unroll
            for (int ww = 1; ww < 4; ++ww) m_max = fmaxf(m_max, s_m[ww][g]);
            float l_tot = 0.0f;
            float out_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                const float lw = s_l[ww][g];
                if (lw > 0.0f) {
                    const float a = __expf(s_m[ww][g] - m_max);
                    l_tot += lw * a;
                    const float4 f0 = *reinterpret_cast<const float4*>(&s_o[ww][g][d8 + 0]);
                    const float4 f1 = *reinterpret_cast<const float4*>(&s_o[ww][g][d8 + 4]);
                    out_r[0] += f0.x * a; out_r[1] += f0.y * a; out_r[2] += f0.z * a; out_r[3] += f0.w * a;
                    out_r[4] += f1.x * a; out_r[5] += f1.y * a; out_r[6] += f1.z * a; out_r[7] += f1.w * a;
                }
            }
            if (lane == 0) {
                partial_m[ml_idx + g] = m_max;
                partial_l[ml_idx + g] = l_tot;
            }
            float* o_dst = partial_o + o_base + (size_t)g * 256;
            *reinterpret_cast<float4*>(o_dst + 0) = make_float4(out_r[0], out_r[1], out_r[2], out_r[3]);
            *reinterpret_cast<float4*>(o_dst + 4) = make_float4(out_r[4], out_r[5], out_r[6], out_r[7]);
        }
    }
}

// Attn decode Step C: Merge splits + apply sigmoid(gate) directly from qkv -> out [B, 2048] fp16
__global__ void gqa_flash_reduce_gate_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __half* __restrict__ qkv,
    __half* __restrict__ out,
    int B, int n_splits
) {
    const int q_h = blockIdx.x;    // 0..7
    const int b = blockIdx.y;
    const int kv_h = q_h >> 2;
    const int g = q_h & 3;
    const int lane = threadIdx.x;  // 0..31, 8 elements per lane
    const int d8 = lane * 8;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = partial_m[(((b * 2 + kv_h) * n_splits + s) * 4 + g)];
        m_max = fmaxf(m_max, ms);
    }

    float l_tot = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < n_splits; ++s) {
        const int idx = ((b * 2 + kv_h) * n_splits + s) * 4 + g;
        const float ls = partial_l[idx];
        if (ls > 0.0f) {
            const float alpha = __expf(partial_m[idx] - m_max);
            l_tot += ls * alpha;
            const float* op = partial_o + (size_t)idx * 256 + d8;
            const float4 f0 = *reinterpret_cast<const float4*>(op + 0);
            const float4 f1 = *reinterpret_cast<const float4*>(op + 4);
            acc[0] += f0.x * alpha; acc[1] += f0.y * alpha; acc[2] += f0.z * alpha; acc[3] += f0.w * alpha;
            acc[4] += f1.x * alpha; acc[5] += f1.y * alpha; acc[6] += f1.z * alpha; acc[7] += f1.w * alpha;
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const uint4 gu4 = *reinterpret_cast<const uint4*>(qkv + (size_t)b * 5120 + (size_t)q_h * 512 + 256 + d8);
    const __half2* g2 = reinterpret_cast<const __half2*>(&gu4);
    uint4 out_u4;
    __half2* o2 = reinterpret_cast<__half2*>(&out_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(g2[j]);
        const float sig0 = 1.0f / (1.0f + expf(-gf.x));
        const float sig1 = 1.0f / (1.0f + expf(-gf.y));
        o2[j] = __floats2half2_rn(acc[2 * j + 0] * inv_l * sig0, acc[2 * j + 1] * inv_l * sig1);
    }
    *reinterpret_cast<uint4*>(out + (size_t)b * 2048 + (size_t)q_h * 256 + d8) = out_u4;
}

extern "C" int gqa_flash_decode_launch(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_table, const void* sin_table, const void* pos_ptr,
    void* q_buf, void* k_cache, void* v_cache,
    void* partial_m, void* partial_l, void* partial_o, void* out,
    int B, int max_len, int n_splits, float eps, float scale, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    {
        dim3 block(64);
        dim3 grid(10, B);
        attn_prep_rope_cache_fp16_kernel<<<grid, block, 0, st>>>(
            (const __half*)qkv, (const __nv_bfloat16*)q_norm, (const __nv_bfloat16*)k_norm,
            (const __half*)cos_table, (const __half*)sin_table, (const int64_t*)pos_ptr,
            (__half*)q_buf, (__half*)k_cache, (__half*)v_cache, B, max_len, eps
        );
    }
    {
        dim3 block(128);
        dim3 grid(n_splits, 2, B);
        gqa_flash_decode_split_kernel<<<grid, block, 0, st>>>(
            (const __half*)q_buf, (const __half*)k_cache, (const __half*)v_cache,
            (const int64_t*)pos_ptr, (float*)partial_m, (float*)partial_l, (float*)partial_o,
            B, max_len, n_splits, scale
        );
    }
    {
        dim3 block(32);
        dim3 grid(8, B);
        gqa_flash_reduce_gate_kernel<<<grid, block, 0, st>>>(
            (const float*)partial_m, (const float*)partial_l, (const float*)partial_o,
            (const __half*)qkv, (__half*)out, B, n_splits
        );
    }
    return (int)cudaGetLastError();
}

// Zero-copy prefill conv1d reading directly from qzba [B, T, qzba_stride] fp16
// and saving exact bf16 conv_state [B, C, 4] inside the last timestep tile.
template <int TILE_T>
__global__ void conv1d_prefill_qzba_fp16_kernel(
    const __half* __restrict__ qzba,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ conv_state,
    int B, int T, int C, int qzba_stride
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int b = blockIdx.z;
    if (c >= C || t0 >= T || b >= B) return;

    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_u2);
    const float w0 = __bfloat162float(w_bf[0]);
    const float w1 = __bfloat162float(w_bf[1]);
    const float w2 = __bfloat162float(w_bf[2]);
    const float w3 = __bfloat162float(w_bf[3]);

    const size_t x_base = (size_t)b * T * qzba_stride + c;
    const size_t y_base = (size_t)b * T * C + c;
    float xm3 = (t0 >= 3) ? __half2float(qzba[x_base + (size_t)(t0 - 3) * qzba_stride]) : 0.0f;
    float xm2 = (t0 >= 2) ? __half2float(qzba[x_base + (size_t)(t0 - 2) * qzba_stride]) : 0.0f;
    float xm1 = (t0 >= 1) ? __half2float(qzba[x_base + (size_t)(t0 - 1) * qzba_stride]) : 0.0f;

    const int t_end = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;
    for (int t = t0; t < t_end; ++t) {
        const float x0 = __half2float(qzba[x_base + (size_t)t * qzba_stride]);
        const float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        const float silu = acc / (1.0f + expf(-acc));
        y[y_base + (size_t)t * C] = __float2bfloat16_rn(silu);
        if (t == T - 1) {
            uint2 st_u2;
            __nv_bfloat162* st2 = reinterpret_cast<__nv_bfloat162*>(&st_u2);
            st2[0] = __floats2bfloat162_rn(xm3, xm2);
            st2[1] = __floats2bfloat162_rn(xm1, x0);
            *reinterpret_cast<uint2*>(conv_state + ((size_t)b * C + c) * 4) = st_u2;
        }
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }
}

extern "C" int conv1d_prefill_qzba_fp16_launch(
    const void* qzba, const void* weight, void* y, void* conv_state,
    int B, int T, int C, int qzba_stride, void* stream
) {
    const int threads = 256;
    const int TILE_T = 8;
    dim3 block(threads);
    dim3 grid((C + threads - 1) / threads, (T + TILE_T - 1) / TILE_T, B);
    conv1d_prefill_qzba_fp16_kernel<TILE_T><<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)qzba, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)y, (__nv_bfloat16*)conv_state, B, T, C, qzba_stride
    );
    return (int)cudaGetLastError();
}

// Fuses cast_transpose_o (o_h [B*H, T_pad, D] fp16 -> [B, T, H, D])
// + gated_rmsnorm reading z directly from qzba [B, T, qzba_stride] fp16 -> y_out [B, T, H*D] fp16
__global__ void cast_transpose_gated_rmsnorm_fp16_kernel(
    const __half* __restrict__ o_h,
    const __half* __restrict__ qzba,
    const float* __restrict__ w,
    __half* __restrict__ y_out,
    int B, int T, int T_pad, int H, int qzba_stride, int z_off, float eps
) {
    const int t = blockIdx.x * 4 + threadIdx.y;
    const int bh = blockIdx.y;
    if (t >= T) return;
    const int b = bh / H;
    const int h = bh % H;
    const int lane = threadIdx.x;  // 0..31, 4 elements per lane (D=128)

    const size_t in_idx = ((size_t)bh * T_pad + t) * 128 + lane * 4;
    const size_t z_idx = ((size_t)b * T + t) * qzba_stride + z_off + (size_t)h * 128 + lane * 4;
    const size_t out_idx = (((size_t)b * T + t) * H + h) * 128 + lane * 4;

    const uint2 o_u2 = *reinterpret_cast<const uint2*>(o_h + in_idx);
    const uint2 z_u2 = *reinterpret_cast<const uint2*>(qzba + z_idx);
    const float4 w_f4 = __ldg(reinterpret_cast<const float4*>(w + lane * 4));

    const __half2* o2 = reinterpret_cast<const __half2*>(&o_u2);
    const __half2* z2 = reinterpret_cast<const __half2*>(&z_u2);
    const float2 xf0 = __half22float2(o2[0]), xf1 = __half22float2(o2[1]);
    const float2 zf0 = __half22float2(z2[0]), zf1 = __half22float2(z2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint2 out_u2;
    __half2* out2 = reinterpret_cast<__half2*>(&out_u2);
    out2[0] = __floats2half2_rn(
        w_f4.x * xf0.x * r * (zf0.x / (1.0f + expf(-zf0.x))),
        w_f4.y * xf0.y * r * (zf0.y / (1.0f + expf(-zf0.y)))
    );
    out2[1] = __floats2half2_rn(
        w_f4.z * xf1.x * r * (zf1.x / (1.0f + expf(-zf1.x))),
        w_f4.w * xf1.y * r * (zf1.y / (1.0f + expf(-zf1.y)))
    );
    *reinterpret_cast<uint2*>(y_out + out_idx) = out_u2;
}

extern "C" int cast_transpose_gated_rmsnorm_fp16_launch(
    const void* o_h, const void* qzba, const void* w, void* y_out,
    int B, int T, int T_pad, int H, int qzba_stride, int z_off, float eps, void* stream
) {
    dim3 block(32, 4);
    dim3 grid((T + 3) / 4, B * H);
    cast_transpose_gated_rmsnorm_fp16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)o_h, (const __half*)qzba, (const float*)w, (__half*)y_out,
        B, T, T_pad, H, qzba_stride, z_off, eps
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 12. W8A16 Group-128 GEMV (B <= 8) and WMMA Small-Batch GEMM (B > 8)
//     W_q: [N, K] int8, scales: [N, K/128] fp16, x: [B, K] fp16 -> out [B, N] fp16
// -----------------------------------------------------------------------------
__global__ void w8a16_gemv_g128_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ W_q,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    int B, int N, int K
) {
    const int tid = threadIdx.x;    // 0..127 (4 warps)
    const int w = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 4 + w;

    __shared__ __half s_x[3584];
    const __half* x_b = x + (size_t)b * K;
    for (int i8 = tid * 8; i8 < K; i8 += 128 * 8) {
        *reinterpret_cast<uint4*>(&s_x[i8]) = *reinterpret_cast<const uint4*>(x_b + i8);
    }
    __syncthreads();

    if (row >= N) return;

    const int n_groups = K >> 7;
    const int8_t* w_row = W_q + (size_t)row * K;
    const __half* s_row = scales + (size_t)row * n_groups;
    const int grp_in_step = lane >> 3;  // 0..3

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int k = k0 + lane * 16;
        const int4 w4 = *reinterpret_cast<const int4*>(w_row + k);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&w4);
        const float sc = __half2float(__ldg(&s_row[(k0 >> 7) + grp_in_step]));

        const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[k + 0]);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[k + 8]);
        const __half2* x2_lo = reinterpret_cast<const __half2*>(&x_lo);
        const __half2* x2_hi = reinterpret_cast<const __half2*>(&x_hi);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __half22float2(x2_lo[j]);
            dot += (float)wb[2 * j] * xf.x + (float)wb[2 * j + 1] * xf.y;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __half22float2(x2_hi[j]);
            dot += (float)wb[8 + 2 * j] * xf.x + (float)wb[8 + 2 * j + 1] * xf.y;
        }
        acc += dot * sc;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[(size_t)b * N + row] = __float2half_rn(acc);
    }
}

template <int SPLIT_K>
__global__ void w8a16_wmma_g128_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ W_q,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    float* __restrict__ partial,
    int B, int N, int K
) {
    using namespace nvcuda;
    const int tid = threadIdx.x;    // 0..127 (4 warps: 2 M x 2 N, 2 N-tiles/warp)
    const int w = tid >> 5;         // 0..3
    const int m_w = w >> 1;         // 0..1
    const int n_w = w & 1;          // 0..1
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 32;
    const int sk = blockIdx.z;

    __shared__ union {
        struct {
            __half sX[32][72];
            __half sW[64][72];
        } tile;
        float sOut[32][64];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    const int n_groups = K >> 7;
    const int r = tid >> 2;           // 0..31
    const int c16 = (tid & 3) * 16;   // 0, 16, 32, 48
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);
    const __half2 sub1152 = __floats2half2_rn(-1152.0f, -1152.0f);

    const int k_groups_per_split = (n_groups + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * k_groups_per_split * 128;
    const int k_end = min(K, (sk + 1) * k_groups_per_split * 128);
    const bool valid_m = (m0 + r < B);

    auto load_w_half = [&](int row_n, int s_row, int k0) __attribute__((always_inline)) {
        if (row_n < N) {
            const int4 w4 = *reinterpret_cast<const int4*>(W_q + (size_t)row_n * K + k0 + c16);
            const __half sc_h = __ldg(&scales[(size_t)row_n * n_groups + (k0 >> 7)]);
            const __half2 sc2 = __half2half2(sc_h);
            const unsigned int* w32 = reinterpret_cast<const unsigned int*>(&w4);
            uint4 h_lo, h_hi;
            __half2* p_lo = reinterpret_cast<__half2*>(&h_lo);
            __half2* p_hi = reinterpret_cast<__half2*>(&h_hi);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned int u0 = w32[j] ^ 0x80808080u;
                const unsigned int t0 = __byte_perm(u0, 0x64646464u, 0x5140u);
                const unsigned int t1 = __byte_perm(u0, 0x64646464u, 0x7362u);
                p_lo[2 * j + 0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&t0), sub1152), sc2);
                p_lo[2 * j + 1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&t1), sub1152), sc2);

                const unsigned int u1 = w32[j + 2] ^ 0x80808080u;
                const unsigned int s0 = __byte_perm(u1, 0x64646464u, 0x5140u);
                const unsigned int s1 = __byte_perm(u1, 0x64646464u, 0x7362u);
                p_hi[2 * j + 0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&s0), sub1152), sc2);
                p_hi[2 * j + 1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&s1), sub1152), sc2);
            }
            *reinterpret_cast<uint4*>(&smem.tile.sW[s_row][c16 + 0]) = h_lo;
            *reinterpret_cast<uint4*>(&smem.tile.sW[s_row][c16 + 8]) = h_hi;
        } else {
            *reinterpret_cast<uint4*>(&smem.tile.sW[s_row][c16 + 0]) = zero_u4;
            *reinterpret_cast<uint4*>(&smem.tile.sW[s_row][c16 + 8]) = zero_u4;
        }
    };

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if (valid_m) {
            const __half* xp = x + (size_t)(m0 + r) * K + k0 + c16;
            *reinterpret_cast<uint4*>(&smem.tile.sX[r][c16 + 0]) = *reinterpret_cast<const uint4*>(xp + 0);
            *reinterpret_cast<uint4*>(&smem.tile.sX[r][c16 + 8]) = *reinterpret_cast<const uint4*>(xp + 8);
        } else {
            *reinterpret_cast<uint4*>(&smem.tile.sX[r][c16 + 0]) = zero_u4;
            *reinterpret_cast<uint4*>(&smem.tile.sX[r][c16 + 8]) = zero_u4;
        }

        load_w_half(n0 + r, r, k0);
        load_w_half(n0 + 32 + r, 32 + r, k0);
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_f;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_f0, b_f1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma::load_matrix_sync(a_f, &smem.tile.sX[m_w * 16][ks * 16], 72);
            wmma::load_matrix_sync(b_f0, &smem.tile.sW[n_w * 16][ks * 16], 72);
            wmma::mma_sync(acc0, a_f, b_f0, acc0);
            wmma::load_matrix_sync(b_f1, &smem.tile.sW[32 + n_w * 16][ks * 16], 72);
            wmma::mma_sync(acc1, a_f, b_f1, acc1);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.sOut[m_w * 16][n_w * 16], acc0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.sOut[m_w * 16][32 + n_w * 16], acc1, 64, wmma::mem_row_major);
    __syncthreads();

    if (valid_m && n0 + c16 < N) {
        if constexpr (SPLIT_K == 1) {
            uint4 out0, out1;
            __half2* o0 = reinterpret_cast<__half2*>(&out0);
            __half2* o1 = reinterpret_cast<__half2*>(&out1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __floats2half2_rn(smem.sOut[r][c16 + 2 * j], smem.sOut[r][c16 + 2 * j + 1]);
                o1[j] = __floats2half2_rn(smem.sOut[r][c16 + 8 + 2 * j], smem.sOut[r][c16 + 8 + 2 * j + 1]);
            }
            __half* dst = out + (size_t)(m0 + r) * N + n0 + c16;
            *reinterpret_cast<uint4*>(dst + 0) = out0;
            *reinterpret_cast<uint4*>(dst + 8) = out1;
        } else {
            float* p_dst = partial + ((size_t)(sk * B + m0 + r) * N + n0 + c16);
            *reinterpret_cast<float4*>(p_dst + 0) = *reinterpret_cast<const float4*>(&smem.sOut[r][c16 + 0]);
            *reinterpret_cast<float4*>(p_dst + 4) = *reinterpret_cast<const float4*>(&smem.sOut[r][c16 + 4]);
            *reinterpret_cast<float4*>(p_dst + 8) = *reinterpret_cast<const float4*>(&smem.sOut[r][c16 + 8]);
            *reinterpret_cast<float4*>(p_dst + 12) = *reinterpret_cast<const float4*>(&smem.sOut[r][c16 + 12]);
        }
    }
}

template <int SPLIT_K>
__global__ void w8a16_splitk_reduce_kernel(
    const float* __restrict__ partial,
    __half* __restrict__ out,
    int B, int N
) {
    const int n8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int b = blockIdx.y;
    if (n8 >= N || b >= B) return;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t stride = (size_t)B * N;
    const size_t base = (size_t)b * N + n8;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        const float* sp = partial + (size_t)s * stride + base;
        const float4 f0 = *reinterpret_cast<const float4*>(sp + 0);
        const float4 f1 = *reinterpret_cast<const float4*>(sp + 4);
        sum[0] += f0.x; sum[1] += f0.y; sum[2] += f0.z; sum[3] += f0.w;
        sum[4] += f1.x; sum[5] += f1.y; sum[6] += f1.z; sum[7] += f1.w;
    }
    uint4 out_u4;
    __half2* o2 = reinterpret_cast<__half2*>(&out_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2half2_rn(sum[2 * j], sum[2 * j + 1]);
    }
    *reinterpret_cast<uint4*>(out + base) = out_u4;
}

extern "C" int w8a16_linear_g128_launch(
    const void* x, const void* W_q, const void* scales, void* out, void* splitk_buf,
    int B, int N, int K, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (B <= 4) {
        dim3 block(128);
        dim3 grid((N + 3) / 4, B);
        w8a16_gemv_g128_kernel<<<grid, block, 0, st>>>(
            (const __half*)x, (const int8_t*)W_q, (const __half*)scales, (__half*)out, B, N, K
        );
    } else if (splitk_buf != nullptr && N <= 2048 && K >= 1024) {
        constexpr int SK = 4;
        dim3 block(128);
        dim3 grid((N + 63) / 64, (B + 31) / 32, SK);
        w8a16_wmma_g128_kernel<SK><<<grid, block, 0, st>>>(
            (const __half*)x, (const int8_t*)W_q, (const __half*)scales,
            (__half*)out, (float*)splitk_buf, B, N, K
        );
        dim3 rblock(128);
        dim3 rgrid((N / 8 + 127) / 128, B);
        w8a16_splitk_reduce_kernel<SK><<<rgrid, rblock, 0, st>>>(
            (const float*)splitk_buf, (__half*)out, B, N
        );
    } else {
        dim3 block(128);
        dim3 grid((N + 63) / 64, (B + 31) / 32, 1);
        w8a16_wmma_g128_kernel<1><<<grid, block, 0, st>>>(
            (const __half*)x, (const int8_t*)W_q, (const __half*)scales,
            (__half*)out, nullptr, B, N, K
        );
    }
    return (int)cudaGetLastError();
}
