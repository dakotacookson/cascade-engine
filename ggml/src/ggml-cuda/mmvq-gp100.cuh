// From qr0n/p100-llama-cpp (https://github.com/qr0n/p100-llama-cpp), used under the MIT License:
//
// Copyright (c) 2026 qr0n
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
// to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of
// the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
// THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
// CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

#pragma once

#include "common.cuh"

// GP100 (sm_60) fp16 matrix-vector path for batch-size-1 K-quant matmuls. See mmvq-gp100.cu.
// fusion: nullptr, or a plain gate/up/SWIGLU fusion (src0 = ffn_up, fusion->gate = ffn_gate, dst = the GLU output)
bool ggml_cuda_gp100_mmvq_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);

// Fused RMS_NORM * weight for a single row that also fills the GP100 activation cache for the matmuls that
// consume it. Returns false (nothing launched) when not applicable.
// multi_row: several rows (a batched decode's sequences) are allowed; the caller sets it only when a matmul reads mul
bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, bool multi_row);

// Gated per-head RMS norm, out = silu(z) * (rms_norm(x) * w) over rows of D = x->ne[0] (64/128/256), writing out
// and the activation cache keyed to `key` (the tensor the consuming matmul takes as src1). Only for shapes
// ggml_cuda_gp100_gated_norm_supported(D, nelements) accepts.
bool ggml_cuda_gp100_gated_norm_supported(int64_t D, int64_t K);
void ggml_cuda_gp100_gated_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * z,
                                ggml_tensor * out, const ggml_tensor * key, float eps);
