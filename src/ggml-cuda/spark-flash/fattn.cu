#include "../convert.cuh"
#include "../fattn.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#define FLASH_NAMESPACE ggml_spark_flash
#include "flash.h"
#include "flash_fwd_kernel.h"

namespace ggml_spark_flash_impl {
constexpr int heads = 56;
constexpr int channels = 128;
constexpr int row_size = heads * channels;
constexpr size_t scratch_bytes_per_token = 2 * row_size * sizeof(half) + heads * sizeof(float);
constexpr size_t max_scratch_bytes = 512 * 1024 * 1024;

using ggml_spark_flash::Flash_fwd_params;
using kernel_traits = Flash_fwd_kernel_traits<channels, 128, 64, 4, false, false, cutlass::half_t>;

__global__ void flash_forward(
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __grid_constant__
#endif
        const Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Dropout, causal/local masks, ALiBi, aligned sequence lengths, softcap,
    // and returning softmax are disabled. The head dimension is tile-aligned.
    ggml_spark_flash::compute_attn<kernel_traits, false, false, false, false, false, true, false, false>(params);
#endif
}

__global__ void pack_q(const float * src, half * dst, int64_t count, int64_t token_stride, int64_t head_stride) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const int64_t token = i / row_size;
        const int64_t head = i / channels % heads;
        dst[i] = __float2half_rn(src[token * token_stride + head * head_stride + i % channels]);
    }
}

bool valid_shape(const ggml_tensor * t, ggml_type type, int64_t tokens) {
    return t->type == type && t->ne[0] == channels && t->ne[1] == tokens && t->ne[2] == heads && t->ne[3] == 1;
}

bool valid_kv(const ggml_tensor * t, int64_t tokens) {
    return valid_shape(t, GGML_TYPE_F16, tokens) && t->nb[0] == sizeof(half) &&
           t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && uintptr_t(t->data) % 16 == 0;
}

bool ensure_workspace(ggml_backend_cuda_context & ctx, size_t bytes) {
    if (ctx.h3_flash_workspace_size >= bytes) {
        return true;
    }
    if (ctx.h3_flash_workspace) {
        CUDA_CHECK(cudaFree(ctx.h3_flash_workspace));
        ctx.h3_flash_workspace = nullptr;
        ctx.h3_flash_workspace_size = 0;
    }
    const auto status = cudaMalloc(&ctx.h3_flash_workspace, bytes);
    if (status == cudaErrorMemoryAllocation) {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
            CUDA_CHECK(pending);
        }
        return false;
    }
    CUDA_CHECK(status);
    ctx.h3_flash_workspace_size = bytes;
    return true;
}
} // namespace ggml_spark_flash_impl

bool ggml_cuda_try_h3_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace ggml_spark_flash_impl;
    if (ctx.curr_stream_no != 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_DGX_SPARK) {
        return false;
    }
    const char * enable = std::getenv("GGML_CUDA_H3_FLASH_ATTN");
    if (enable && std::strcmp(enable, "0") == 0) {
        return false;
    }
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int64_t tokens = q->ne[1];
    if (dst->src[3] || dst->src[4] || tokens < 256 ||
        uint64_t(tokens) > max_scratch_bytes / scratch_bytes_per_token ||
        !valid_shape(q, GGML_TYPE_F32, tokens) || q->nb[0] != sizeof(float) || q->nb[1] % sizeof(float) != 0 ||
        q->nb[2] % sizeof(float) != 0 || !valid_kv(k, tokens) || !valid_kv(v, tokens) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    float op_params[3];
    std::memcpy(op_params, dst->op_params, sizeof(op_params));
    const float scale_log2 = op_params[0] * 1.4426950408889634f;
    if (!(op_params[0] > 0.0f) || !std::isnormal(scale_log2) || op_params[1] != 0.0f || op_params[2] != 0.0f) {
        return false;
    }
    auto stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (kernel_traits::kSmemSize > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    CUDA_CHECK(cudaFuncSetAttribute(flash_forward, cudaFuncAttributeMaxDynamicSharedMemorySize, kernel_traits::kSmemSize));
    if (!ensure_workspace(ctx, tokens * scratch_bytes_per_token)) {
        return false;
    }

    const int64_t count = tokens * row_size;
    auto * q_half = static_cast<half *>(ctx.h3_flash_workspace);
    auto * output = q_half + count;
    constexpr int threads = 256;
    pack_q<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const float *>(q->data), q_half, count, q->nb[1] / sizeof(float), q->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());

    Flash_fwd_params params{};
    params.q_ptr = q_half;
    params.k_ptr = k->data;
    params.v_ptr = v->data;
    params.o_ptr = output;
    params.softmax_lse_ptr = output + count;
    params.q_row_stride = params.o_row_stride = row_size;
    params.q_head_stride = params.o_head_stride = channels;
    params.k_row_stride = k->nb[1] / sizeof(half);
    params.v_row_stride = v->nb[1] / sizeof(half);
    params.k_head_stride = k->nb[2] / sizeof(half);
    params.v_head_stride = v->nb[2] / sizeof(half);
    params.b = 1;
    params.h = params.h_k = heads;
    params.h_h_k_ratio = 1;
    params.d = params.d_rounded = channels;
    params.seqlen_q = params.seqlen_k = tokens;
    params.scale_softmax = params.scale_softmax_rp_dropout = op_params[0];
    params.scale_softmax_log2 = scale_log2;
    params.p_dropout = params.rp_dropout = 1.0f;
    params.window_size_left = params.window_size_right = -1;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;

    const dim3 grid((tokens + kernel_traits::kBlockM - 1) / kernel_traits::kBlockM, 1, heads);
    flash_forward<<<grid, kernel_traits::kNThreads, kernel_traits::kSmemSize, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
    ggml_get_to_fp32_cuda(GGML_TYPE_F16)(output, static_cast<float *>(dst->data), count, stream);
    CUDA_CHECK(cudaGetLastError());

    static std::once_flag reported;
    std::call_once(reported, [tokens] { GGML_LOG_INFO("Spark FlashAttention active: tokens=%lld\n", (long long) tokens); });
    return true;
}
