// Track B CUDA C++ kernels:
//   1. gated_rmsnorm (D=128)
//   2. conv1d_decode (K=4, vectorized 64-bit state & weight access)
//   3. conv1d_prefill (K=4, register-shifted causal conv + exact conv_state)
//   4. gdn_decode (H=16, D=128, split-K 2-warp register-resident state update)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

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
__global__ void gdn_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int B, int H, int D
) {
    const int v_tile = blockIdx.x;   // 0..3 (32 columns per tile)
    const int h = blockIdx.y;        // 0..15
    const int b = blockIdx.z;        // 0..B-1
    const int tid = threadIdx.x;     // 0..63
    const int warp_id = tid >> 5;    // 0 or 1 (k-half)
    const int lane = tid & 31;       // 0..31 (column within v_tile)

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
    for (int off = 16; off > 0; off >>= 1) {
        q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
        k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
    }
    if (lane == 0) {
        s_reduce[warp_id] = q_ss;
        s_reduce[warp_id + 2] = k_ss;
    }
    if (tid == 0) {
        const float a_val = __bfloat162float(a_in[(size_t)b * H + h]);
        const float b_val = __bfloat162float(b_in[(size_t)b * H + h]);
        const float x_sp = a_val + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
        const float g = -expf(A_log[h]) * sp;
        s_decay = expf(g);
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

    if (warp_id == 1) {
        s_reduce[lane] = kv_part;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float kv_total = kv_part + s_reduce[lane];
        const float v_val = __bfloat162float(v_ptr[v_col]);
        s_reduce[lane] = (v_val - kv_total) * beta;   // delta[v_col]
    }
    __syncthreads();

    const float delta = s_reduce[lane];
    __syncthreads();

    // Step 3: Update state in registers, write back once, accumulate partial output
    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float s_new = s_reg[i] + s_k[k_start + i] * delta;
        S_col[(size_t)i * D] = s_new;
        o_part += s_new * s_q[k_start + i];
    }

    if (warp_id == 1) {
        s_reduce[lane] = o_part;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float o_total = o_part + s_reduce[lane];
        out[((size_t)b * H + h) * D + v_col] = __float2bfloat16_rn(o_total);
    }
}

extern "C" int gdn_decode_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias, void* state, void* out,
    int B, int H, int D, void* stream
) {
    dim3 block(64);
    dim3 grid(4, H, B);
    gdn_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
        (const float*)A_log, (const float*)dt_bias, (float*)state, (__nv_bfloat16*)out,
        B, H, D
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 5. prepare_gdn_prefill: fuse split + l2norm + scale + g/beta + pad + transpose
//    Outputs [B, H, T_pad, D] fp16 for q, k, v and [B, H, T_pad] fp32 for g, beta
// -----------------------------------------------------------------------------
__global__ void prepare_gdn_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int B, int T, int T_pad, int H, int D
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x;   // 0..31, 4 elements per lane (D=128)

    const size_t out_base = (((size_t)b * H + h) * T_pad + t) * D + lane * 4;
    const size_t gb_idx = ((size_t)b * H + h) * T_pad + t;

    if (t >= T) {
        const uint2 zero_u2 = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(q_out + out_base) = zero_u2;
        *reinterpret_cast<uint2*>(k_out + out_base) = zero_u2;
        *reinterpret_cast<uint2*>(v_out + out_base) = zero_u2;
        if (lane == 0) {
            g_out[gb_idx] = 0.0f;
            beta_out[gb_idx] = 0.0f;
        }
        return;
    }

    const int C = 3 * H * D;
    const size_t in_base = ((size_t)b * T + t) * C + (size_t)h * D + lane * 4;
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
    for (int off = 16; off > 0; off >>= 1) {
        q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
        k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
    }

    const float q_norm = rsqrtf(q_ss + 1e-6f) * (1.0f / sqrtf(128.0f));
    const float k_norm = rsqrtf(k_ss + 1e-6f);

    uint2 qo_u2, ko_u2, vo_u2;
    __half2* qo2 = reinterpret_cast<__half2*>(&qo_u2);
    __half2* ko2 = reinterpret_cast<__half2*>(&ko_u2);
    __half2* vo2 = reinterpret_cast<__half2*>(&vo_u2);

    qo2[0] = __floats2half2_rn(qf0.x * q_norm, qf0.y * q_norm);
    qo2[1] = __floats2half2_rn(qf1.x * q_norm, qf1.y * q_norm);
    ko2[0] = __floats2half2_rn(kf0.x * k_norm, kf0.y * k_norm);
    ko2[1] = __floats2half2_rn(kf1.x * k_norm, kf1.y * k_norm);
    vo2[0] = __floats2half2_rn(vf0.x, vf0.y);
    vo2[1] = __floats2half2_rn(vf1.x, vf1.y);

    *reinterpret_cast<uint2*>(q_out + out_base) = qo_u2;
    *reinterpret_cast<uint2*>(k_out + out_base) = ko_u2;
    *reinterpret_cast<uint2*>(v_out + out_base) = vo_u2;

    if (lane == 0) {
        const float a_val = __bfloat162float(a_in[((size_t)b * T + t) * H + h]);
        const float b_val = __bfloat162float(b_in[((size_t)b * T + t) * H + h]);
        const float x_sp = a_val + dt_bias[h];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        g_out[gb_idx] = -expf(A_log[h]) * sp;
        beta_out[gb_idx] = 1.0f / (1.0f + expf(-b_val));
    }
}

extern "C" int prepare_gdn_prefill_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias,
    void* q_out, void* k_out, void* v_out, void* g_out, void* beta_out,
    int B, int T, int T_pad, int H, int D, void* stream
) {
    dim3 block(32);
    dim3 grid(T_pad, H, B);
    prepare_gdn_prefill_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
        (const float*)A_log, (const float*)dt_bias,
        (__half*)q_out, (__half*)k_out, (__half*)v_out, (float*)g_out, (float*)beta_out,
        B, T, T_pad, H, D
    );
    return (int)cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 6. rmsnorm_zc: x / rms(x) * (1 + w), bf16 x, w, y; supports D=128 and D=1024
// -----------------------------------------------------------------------------
__global__ void rmsnorm_zc_128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows, float eps
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;

    const size_t base = (size_t)row * 128 + lane * 4;
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(x + base);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w + lane * 4));
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);

    float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint2 out_u2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    out2[0] = __floats2bfloat162_rn(xf0.x * r * (1.0f + wf0.x), xf0.y * r * (1.0f + wf0.y));
    out2[1] = __floats2bfloat162_rn(xf1.x * r * (1.0f + wf1.x), xf1.y * r * (1.0f + wf1.y));
    *reinterpret_cast<uint2*>(y + base) = out_u2;
}

__global__ void rmsnorm_zc_1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;   // 0..255 (8 warps, 4 elements each = 1024)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (row >= n_rows) return;

    const size_t base = (size_t)row * 1024 + tid * 4;
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(x + base);
    const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w + tid * 4));
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u2);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);

    float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float ss = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp_id] = ss;
    __syncthreads();

    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
        if (lane == 0) s_warp[0] = rsqrtf(total * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float r = s_warp[0];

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
        dim3 block(256);
        dim3 grid(n_rows);
        rmsnorm_zc_1024_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n_rows, eps
        );
    } else {
        const int rpb = (n_rows <= 64) ? 1 : 4;
        dim3 block(32 * rpb);
        dim3 grid((n_rows + rpb - 1) / rpb);
        rmsnorm_zc_128_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n_rows, eps
        );
    }
    return (int)cudaGetLastError();
}
