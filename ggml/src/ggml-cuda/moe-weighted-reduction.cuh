#include "common.cuh"

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

// the reduction with the ADD of two expert halves (experts2, can be null) and the gated shared expert
// (dst = reduction + shexp*sigmoid(gate), both null when not folded) in the same kernel
void ggml_cuda_op_moe_weighted_reduction_ext(ggml_backend_cuda_context & ctx,
                                             const ggml_tensor *         experts,
                                             const ggml_tensor *         experts2,
                                             const ggml_tensor *         expert_scale,
                                             const ggml_tensor *         weights,
                                             const ggml_tensor *         shexp,
                                             const ggml_tensor *         gate,
                                             ggml_tensor *               dst);
