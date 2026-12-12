#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

// The reduction above with its neighbours folded in, each step rounded as the op it stands for:
//   experts2: the routed experts are experts + experts2 (the ADD of the GPU and the CPU halves of a split MoE)
//   shexp:    dst = reduction + shexp * sigmoid(gate[token]) (the gated shared expert and the ADD after it)
template <bool two_src, bool tail>
static __global__ void moe_weighted_reduction_ext_f32(const float * __restrict__ experts,
                                                      const float * __restrict__ experts2,
                                                      const float * __restrict__ expert_scale,
                                                      const float * __restrict__ weights,
                                                      const float * __restrict__ shexp,
                                                      const float * __restrict__ gate,
                                                      float * __restrict__ dst,
                                                      const int64_t n_embd,
                                                      const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const auto expert = [&](const uint64_t row) -> float {
        if constexpr (two_src) {
            return __fadd_rn(experts[row * n_embd + col], experts2[row * n_embd + col]);
        } else {
            return experts[row * n_embd + col];
        }
    };

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (expert(first_row) * first_scale) * weights[first_row];

    for (int e = 1; e < n_expert_used; ++e) {
        const uint64_t row   = first_row + e;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (expert(row) * scale) * weights[row];
    }

    if constexpr (tail) {
        const float g = 1.0f / (1.0f + expf(-gate[token]));
        sum = __fadd_rn(sum, __fmul_rn(shexp[token * n_embd + col], g));
    }
    dst[token * n_embd + col] = sum;
}

void ggml_cuda_op_moe_weighted_reduction_ext(ggml_backend_cuda_context & ctx,
                                             const ggml_tensor *         experts,
                                             const ggml_tensor *         experts2,
                                             const ggml_tensor *         expert_scale,
                                             const ggml_tensor *         weights,
                                             const ggml_tensor *         shexp,
                                             const ggml_tensor *         gate,
                                             ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 && ggml_is_contiguous(experts));
    GGML_ASSERT(experts2 == nullptr || (experts2->type == GGML_TYPE_F32 && ggml_is_contiguous(experts2) &&
                ggml_are_same_shape(experts, experts2)));
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || (expert_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(expert_scale)));
    GGML_ASSERT((shexp == nullptr) == (gate == nullptr));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];

    if (shexp) {
        GGML_ASSERT(shexp->type == GGML_TYPE_F32 && ggml_is_contiguous(shexp) && ggml_nelements(shexp) == n_embd * n_tokens);
        GGML_ASSERT(gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && ggml_nelements(gate) == n_tokens);
    }

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    cudaStream_t stream = ctx.stream();

    const float * e1 = (const float *) experts->data;
    const float * e2 = experts2 ? (const float *) experts2->data : nullptr;
    const float * es = expert_scale ? (const float *) expert_scale->data : nullptr;
    const float * w  = (const float *) weights->data;
    const float * sh = shexp ? (const float *) shexp->data : nullptr;
    const float * g  = gate ? (const float *) gate->data : nullptr;
    float *       d  = (float *) dst->data;

    if (e2 && sh) {
        moe_weighted_reduction_ext_f32<true, true><<<blocks, threads, 0, stream>>>(e1, e2, es, w, sh, g, d, n_embd, (int) n_expert_used);
    } else if (e2) {
        moe_weighted_reduction_ext_f32<true, false><<<blocks, threads, 0, stream>>>(e1, e2, es, w, sh, g, d, n_embd, (int) n_expert_used);
    } else if (sh) {
        moe_weighted_reduction_ext_f32<false, true><<<blocks, threads, 0, stream>>>(e1, e2, es, w, sh, g, d, n_embd, (int) n_expert_used);
    } else {
        moe_weighted_reduction_ext_f32<false, false><<<blocks, threads, 0, stream>>>(e1, e2, es, w, sh, g, d, n_embd, (int) n_expert_used);
    }
    CUDA_CHECK(cudaGetLastError());
}
