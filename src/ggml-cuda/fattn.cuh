#include "common.cuh"

#ifdef GGML_CUDA_H3_FLASH_ATTN
bool ggml_cuda_try_h3_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
int ggml_cuda_try_h3_flash_attn_fusion(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i);
#endif

#ifdef GGML_CUDA_CUDNN_SDPA
bool ggml_cuda_try_cudnn_sdpa(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);
