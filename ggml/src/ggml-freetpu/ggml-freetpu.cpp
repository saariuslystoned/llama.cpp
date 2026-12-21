#include "ggml-freetpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freetpu.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t  FREETPU_BUFFER_ALIGNMENT  = 64;
constexpr int64_t FREETPU_MUL_MAT_MIN_BATCH = 16;
// Worst-case INT8 dot product (127 * 127 * K) must stay within int32_t accumulator range.
constexpr int64_t FREETPU_MUL_MAT_MAX_K     = std::numeric_limits<int32_t>::max() / (127 * 127);

static std::atomic<uint64_t> g_next_weight_version{1};

struct ggml_backend_freetpu_registered_buffer {
    const void * base    = nullptr;
    size_t       size    = 0;
    uint64_t     version = 0;
};

struct ggml_backend_freetpu_buffer_context {
    void *                data         = nullptr;
    size_t                alloc_size   = 0;
    size_t                logical_size = 0;
    bool                  owned        = true;
    std::atomic<uint64_t> weight_version{g_next_weight_version.fetch_add(1, std::memory_order_relaxed)};
};

struct ggml_backend_freetpu_context;

static std::mutex                                  g_active_contexts_mu;
static std::vector<ggml_backend_freetpu_context *> g_active_contexts;

struct ggml_backend_freetpu_context {
    freetpu_context_t * freetpu_ctx = nullptr;

    // Reusable scratch buffers for dynamic F32 -> Q8_0 weight quantization and Q8_0 src1 dequant.
    std::vector<uint8_t> q8_b;
    std::vector<float>   f32_a;

    std::unordered_map<const void *, ggml_backend_freetpu_registered_buffer> registered_weight_buffers;

    ~ggml_backend_freetpu_context() {
        {
            std::lock_guard<std::mutex> lock(g_active_contexts_mu);
            g_active_contexts.erase(
                std::remove(g_active_contexts.begin(), g_active_contexts.end(), this),
                g_active_contexts.end());
        }
        if (freetpu_ctx != nullptr) {
            for (const auto & kv : registered_weight_buffers) {
                freetpu_gemm_unregister_immutable_weights(freetpu_ctx, kv.second.base, kv.second.size);
            }
            registered_weight_buffers.clear();
            freetpu_context_destroy(freetpu_ctx);
            freetpu_ctx = nullptr;
        }
    }
};

static bool ggml_backend_freetpu_is_own_buffer(ggml_backend_buffer_t buffer) {
    return buffer != nullptr && buffer->buft == ggml_backend_freetpu_buffer_type();
}

static void ggml_backend_freetpu_bump_buffer_version(ggml_backend_buffer_t buffer) {
    if (!ggml_backend_freetpu_is_own_buffer(buffer)) {
        return;
    }
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    if (ctx != nullptr) {
        ctx->weight_version.store(
            g_next_weight_version.fetch_add(1, std::memory_order_relaxed),
            std::memory_order_release);
    }
}

static void ggml_backend_freetpu_ensure_immutable_weights(
        ggml_backend_freetpu_context * ctx,
        const ggml_tensor *            tensor) {
    if (ctx == nullptr || ctx->freetpu_ctx == nullptr || tensor == nullptr) {
        return;
    }

    const ggml_tensor * base_tensor = tensor;
    while (base_tensor->view_src != nullptr) {
        base_tensor = base_tensor->view_src;
    }

    ggml_backend_buffer_t buf = base_tensor->buffer != nullptr ? base_tensor->buffer : tensor->buffer;
    if (!ggml_backend_freetpu_is_own_buffer(buf) ||
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return;
    }

    const auto * bctx = static_cast<const ggml_backend_freetpu_buffer_context *>(buf->context);
    if (bctx == nullptr || bctx->data == nullptr || bctx->logical_size == 0) {
        return;
    }

    const uint64_t version = bctx->weight_version.load(std::memory_order_acquire);
    auto it = ctx->registered_weight_buffers.find(bctx->data);
    if (it != ctx->registered_weight_buffers.end() &&
        it->second.size == bctx->logical_size &&
        it->second.version == version) {
        return;
    }

    if (freetpu_gemm_register_immutable_weights(
            ctx->freetpu_ctx, bctx->data, bctx->logical_size, version) == FREETPU_OK) {
        ctx->registered_weight_buffers[bctx->data] = { bctx->data, bctx->logical_size, version };
    }
}

// =========================================================================
// Buffer Interface
// =========================================================================

static void ggml_backend_freetpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->data != nullptr && ctx->logical_size > 0) {
            std::lock_guard<std::mutex> lock(g_active_contexts_mu);
            for (ggml_backend_freetpu_context * fctx : g_active_contexts) {
                if (fctx == nullptr || fctx->freetpu_ctx == nullptr) {
                    continue;
                }
                auto it = fctx->registered_weight_buffers.find(ctx->data);
                if (it != fctx->registered_weight_buffers.end()) {
                    freetpu_gemm_unregister_immutable_weights(
                        fctx->freetpu_ctx, it->second.base, it->second.size);
                    fctx->registered_weight_buffers.erase(it);
                }
            }
        }
        if (ctx->owned && ctx->data != nullptr) {
            ggml_aligned_free(ctx->data, ctx->alloc_size);
        }
        delete ctx;
    }
}

static void * ggml_backend_freetpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    return ctx != nullptr ? ctx->data : nullptr;
}

static void ggml_backend_freetpu_buffer_memset_tensor(
        ggml_backend_buffer_t buffer,
        ggml_tensor *         tensor,
        uint8_t               value,
        size_t                offset,
        size_t                size) {
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
    ggml_backend_freetpu_bump_buffer_version(buffer);
}

static void ggml_backend_freetpu_buffer_set_tensor(
        ggml_backend_buffer_t buffer,
        ggml_tensor *         tensor,
        const void *          data,
        size_t                offset,
        size_t                size) {
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
    ggml_backend_freetpu_bump_buffer_version(buffer);
}

static void ggml_backend_freetpu_buffer_get_tensor(
        ggml_backend_buffer_t buffer,
        const ggml_tensor *   tensor,
        void *                data,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void ggml_backend_freetpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    if (ctx != nullptr && ctx->data != nullptr && ctx->alloc_size > 0) {
        std::memset(ctx->data, value, ctx->alloc_size);
    }
    ggml_backend_freetpu_bump_buffer_version(buffer);
}

static void ggml_backend_freetpu_buffer_reset(ggml_backend_buffer_t buffer) {
    ggml_backend_freetpu_bump_buffer_version(buffer);
}

static const ggml_backend_buffer_i ggml_backend_freetpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_freetpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_freetpu_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_freetpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_freetpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_freetpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_freetpu_buffer_clear,
    /* .reset           = */ ggml_backend_freetpu_buffer_reset,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

// =========================================================================
// Buffer Type Interface
// =========================================================================

static const char * ggml_backend_freetpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "FreeTPU";
}

static ggml_backend_buffer_t ggml_backend_freetpu_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft,
        size_t                     size) {
    const size_t alloc_size = size == 0 ? FREETPU_BUFFER_ALIGNMENT : size;
    void * data = ggml_aligned_malloc(alloc_size);
    if (data == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, alloc_size);
        return nullptr;
    }
    auto * ctx = new ggml_backend_freetpu_buffer_context();
    ctx->data         = data;
    ctx->alloc_size   = alloc_size;
    ctx->logical_size = size;
    ctx->owned        = true;
    return ggml_backend_buffer_init(buft, ggml_backend_freetpu_buffer_i, ctx, size);
}

static size_t ggml_backend_freetpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return FREETPU_BUFFER_ALIGNMENT;
}

static bool ggml_backend_freetpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

// =========================================================================
// Compute (MUL_MAT: F32 and Q8_0)
// =========================================================================

static ggml_status ggml_backend_freetpu_compute_mul_mat_f32(
        ggml_backend_freetpu_context * ctx,
        ggml_tensor *                  dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t N = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t M = static_cast<uint32_t>(src1->ne[1]);

    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const ggml_type_traits * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    GGML_ASSERT(q8_traits != nullptr && q8_traits->from_float_ref != nullptr);
    GGML_ASSERT(q8_traits->blck_size == FREETPU_QK8_0 && q8_traits->type_size == sizeof(freetpu_block_q8_0_t));

    const int64_t n_weights = static_cast<int64_t>(N) * K;
    ctx->q8_b.resize(ggml_row_size(GGML_TYPE_Q8_0, n_weights));

    int64_t last_i02 = -1;
    int64_t last_i03 = -1;

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        const int64_t i03 = i13 / r3;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i02 = i12 / r2;

            const auto * src1_ptr = reinterpret_cast<const float *>(
                static_cast<const char *>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3]);
            auto * dst_ptr = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);

            if (i02 != last_i02 || i03 != last_i03) {
                const auto * src0_ptr = reinterpret_cast<const float *>(
                    static_cast<const char *>(src0->data) + i02 * src0->nb[2] + i03 * src0->nb[3]);
                q8_traits->from_float_ref(src0_ptr, ctx->q8_b.data(), n_weights);
                last_i02 = i02;
                last_i03 = i03;
            }

            freetpu_invoke_stats_t stats{};
            const freetpu_status_t st = freetpu_gemm_matmul_f32_q8_0(
                ctx->freetpu_ctx,
                src1_ptr,
                ctx->q8_b.data(),
                dst_ptr,
                M, K, N,
                &stats);
            if (st != FREETPU_OK) {
                const char * err = freetpu_context_last_error(ctx->freetpu_ctx);
                GGML_LOG_ERROR("ggml-freetpu: freetpu_gemm_matmul_f32_q8_0(M=%u,K=%u,N=%u) failed: %s (%s)\n",
                               M, K, N, freetpu_status_string(st), err != nullptr ? err : "");
                return GGML_STATUS_FAILED;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freetpu_compute_mul_mat_q8_0(
        ggml_backend_freetpu_context * ctx,
        ggml_tensor *                  dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    ggml_backend_freetpu_ensure_immutable_weights(ctx, src0);

    const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t N = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t M = static_cast<uint32_t>(src1->ne[1]);

    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const ggml_type_traits * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    GGML_ASSERT(q8_traits != nullptr && q8_traits->to_float != nullptr);
    GGML_ASSERT(q8_traits->blck_size == FREETPU_QK8_0 && q8_traits->type_size == sizeof(freetpu_block_q8_0_t));

    if (src1->type == GGML_TYPE_Q8_0) {
        ctx->f32_a.resize(static_cast<size_t>(M) * K);
    }

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        const int64_t i03 = i13 / r3;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i02 = i12 / r2;

            const char * src0_ptr = static_cast<const char *>(src0->data) + i02 * src0->nb[2] + i03 * src0->nb[3];
            const char * src1_ptr = static_cast<const char *>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3];
            auto *       dst_ptr  = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);

            const float * a_f32 = nullptr;
            if (src1->type == GGML_TYPE_F32) {
                a_f32 = reinterpret_cast<const float *>(src1_ptr);
            } else {
                for (uint32_t m = 0; m < M; ++m) {
                    q8_traits->to_float(src1_ptr + static_cast<size_t>(m) * src1->nb[1],
                                        ctx->f32_a.data() + static_cast<size_t>(m) * K,
                                        K);
                }
                a_f32 = ctx->f32_a.data();
            }

            freetpu_invoke_stats_t stats{};
            const freetpu_status_t st = freetpu_gemm_matmul_f32_q8_0(
                ctx->freetpu_ctx,
                a_f32,
                src0_ptr,
                dst_ptr,
                M, K, N,
                &stats);
            if (st != FREETPU_OK) {
                const char * err = freetpu_context_last_error(ctx->freetpu_ctx);
                GGML_LOG_ERROR("ggml-freetpu: freetpu_gemm_matmul_f32_q8_0(Q8_0, M=%u,K=%u,N=%u) failed: %s (%s)\n",
                               M, K, N, freetpu_status_string(st), err != nullptr ? err : "");
                return GGML_STATUS_FAILED;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freetpu_compute_mul_mat(
        ggml_backend_freetpu_context * ctx,
        ggml_tensor *                  dst) {
    if (dst->src[0]->type == GGML_TYPE_Q8_0) {
        return ggml_backend_freetpu_compute_mul_mat_q8_0(ctx, dst);
    }
    return ggml_backend_freetpu_compute_mul_mat_f32(ctx, dst);
}

// =========================================================================
// Backend Interface
// =========================================================================

static const char * ggml_backend_freetpu_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "FreeTPU";
}

static void ggml_backend_freetpu_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_freetpu_context *>(backend->context);
    delete ctx;
    delete backend;
}

static bool ggml_backend_freetpu_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    const size_t    sa = ggml_nbytes(a);
    const size_t    sb = ggml_nbytes(b);
    if (sa == 0 || sb == 0) {
        return a0 == b0;
    }
    return (a0 < b0 + sb) && (b0 < a0 + sa);
}

static bool ggml_backend_freetpu_is_batchable_q8_0_mm(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    if (src0 == nullptr || src1 == nullptr || src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    return ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(node);
}

static bool ggml_backend_freetpu_same_src1(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == b) {
        return true;
    }
    if (a == nullptr || b == nullptr || a->data == nullptr || a->data != b->data || a->type != b->type) {
        return false;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) {
            return false;
        }
    }
    return true;
}

static ggml_status ggml_backend_freetpu_compute_mul_mat_q8_0_batch(
        ggml_backend_freetpu_context * ctx,
        ggml_tensor * const *          nodes,
        size_t                         n_nodes) {
    if (n_nodes == 1) {
        return ggml_backend_freetpu_compute_mul_mat_q8_0(ctx, nodes[0]);
    }
    const ggml_tensor * src1 = nodes[0]->src[1];
    const uint32_t K = static_cast<uint32_t>(nodes[0]->src[0]->ne[0]);
    const uint32_t M = static_cast<uint32_t>(src1->ne[1]);

    const float * a_f32 = nullptr;
    if (src1->type == GGML_TYPE_F32) {
        a_f32 = reinterpret_cast<const float *>(src1->data);
    } else {
        const ggml_type_traits * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        GGML_ASSERT(q8_traits != nullptr && q8_traits->to_float != nullptr);
        ctx->f32_a.resize(static_cast<size_t>(M) * K);
        for (uint32_t m = 0; m < M; ++m) {
            q8_traits->to_float(static_cast<const char *>(src1->data) + static_cast<size_t>(m) * src1->nb[1],
                                ctx->f32_a.data() + static_cast<size_t>(m) * K,
                                K);
        }
        a_f32 = ctx->f32_a.data();
    }

    freetpu_gemm_f32_quant_job_t jobs[8]{};
    GGML_ASSERT(n_nodes <= 8);
    for (size_t j = 0; j < n_nodes; ++j) {
        ggml_backend_freetpu_ensure_immutable_weights(ctx, nodes[j]->src[0]);
        jobs[j].b_nk       = nodes[j]->src[0]->data;
        jobs[j].c_mn       = reinterpret_cast<float *>(nodes[j]->data);
        jobs[j].n_dim      = static_cast<uint32_t>(nodes[j]->src[0]->ne[1]);
        jobs[j].activation = FREETPU_ACT_NONE;
        freetpu_gemm_f32_quant_job_set_type(&jobs[j], FREETPU_QUANT_Q8_0);
    }

    freetpu_invoke_stats_t stats{};
    const freetpu_status_t st = freetpu_gemm_matmul_f32_quant_batch(
        ctx->freetpu_ctx, a_f32, M, K, jobs, static_cast<uint32_t>(n_nodes), &stats);
    if (st != FREETPU_OK) {
        const char * err = freetpu_context_last_error(ctx->freetpu_ctx);
        GGML_LOG_ERROR("ggml-freetpu: freetpu_gemm_matmul_f32_quant_batch(n=%zu,M=%u,K=%u) failed: %s (%s)\n",
                       n_nodes, M, K, freetpu_status_string(st), err != nullptr ? err : "");
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freetpu_graph_compute(
        ggml_backend_t backend,
        ggml_cgraph *  cgraph) {
    auto * ctx = static_cast<ggml_backend_freetpu_context *>(backend->context);
    if (ctx == nullptr || ctx->freetpu_ctx == nullptr) {
        return GGML_STATUS_FAILED;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                break;

            case GGML_OP_MUL_MAT: {
                if (ggml_backend_freetpu_is_batchable_q8_0_mm(node)) {
                    ggml_tensor * batch[8];
                    size_t n_batch = 1;
                    batch[0] = node;
                    int last_i = i;
                    const ggml_tensor * src1 = node->src[1];
                    bool overlap = ggml_backend_freetpu_tensors_overlap(node, src1) ||
                                   ggml_backend_freetpu_tensors_overlap(node, node->src[0]);
                    if (!overlap) {
                        for (int j = i + 1; j < cgraph->n_nodes && n_batch < 8; ++j) {
                            ggml_tensor * cand = cgraph->nodes[j];
                            if (ggml_is_empty(cand) || (cand->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                continue;
                            }
                            if (cand->op == GGML_OP_NONE || cand->op == GGML_OP_RESHAPE ||
                                cand->op == GGML_OP_VIEW || cand->op == GGML_OP_TRANSPOSE ||
                                cand->op == GGML_OP_PERMUTE) {
                                continue;
                            }
                            if (!ggml_backend_freetpu_is_batchable_q8_0_mm(cand) ||
                                !ggml_backend_freetpu_same_src1(src1, cand->src[1]) ||
                                cand->src[0]->ne[0] != node->src[0]->ne[0]) {
                                break;
                            }
                            bool cand_alias = ggml_backend_freetpu_tensors_overlap(cand, src1) ||
                                              ggml_backend_freetpu_tensors_overlap(cand, cand->src[0]);
                            for (size_t k = 0; !cand_alias && k < n_batch; ++k) {
                                cand_alias = ggml_backend_freetpu_tensors_overlap(batch[k], cand) ||
                                             ggml_backend_freetpu_tensors_overlap(batch[k], cand->src[0]);
                            }
                            if (cand_alias) {
                                break;
                            }
                            batch[n_batch++] = cand;
                            last_i = j;
                        }
                    }
                    const ggml_status st = ggml_backend_freetpu_compute_mul_mat_q8_0_batch(ctx, batch, n_batch);
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    i = last_i;
                    break;
                }
                const ggml_status st = ggml_backend_freetpu_compute_mul_mat(ctx, node);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                break;
            }

            default:
                GGML_LOG_ERROR("ggml-freetpu: unsupported op %s\n", ggml_op_name(node->op));
                return GGML_STATUS_FAILED;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i ggml_backend_freetpu_i = {
    /* .get_name                = */ ggml_backend_freetpu_get_name,
    /* .free                    = */ ggml_backend_freetpu_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_freetpu_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_freetpu_guid(void) {
    static ggml_guid guid = {
        0x46, 0x52, 0x45, 0x45, 0x54, 0x50, 0x55, 0x01,
        0x47, 0x47, 0x4d, 0x4c, 0x42, 0x41, 0x43, 0x4b
    };
    return &guid;
}

// =========================================================================
// Device Interface
// =========================================================================

static const char * ggml_backend_freetpu_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "FreeTPU";
}

static const char * ggml_backend_freetpu_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "FreeTPU Accelerator (libfreetpu)";
}

static void ggml_backend_freetpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_freetpu_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_freetpu_device_get_props(
        ggml_backend_dev_t       dev,
        ggml_backend_dev_props * props) {
    props->name        = ggml_backend_freetpu_device_get_name(dev);
    props->description = ggml_backend_freetpu_device_get_description(dev);
    props->type        = ggml_backend_freetpu_device_get_type(dev);
    ggml_backend_freetpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_freetpu_device_init_backend(
        ggml_backend_dev_t dev,
        const char *       params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_freetpu_init();
}

static ggml_backend_buffer_type_t ggml_backend_freetpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_freetpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_freetpu_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev,
        void *             ptr,
        size_t             size,
        size_t             max_tensor_size) {
    GGML_UNUSED(max_tensor_size);
    if (ptr == nullptr) {
        return nullptr;
    }
    auto * ctx = new ggml_backend_freetpu_buffer_context();
    ctx->data         = ptr;
    ctx->alloc_size   = size;
    ctx->logical_size = size;
    ctx->owned        = false;
    return ggml_backend_buffer_init(ggml_backend_dev_buffer_type(dev), ggml_backend_freetpu_buffer_i, ctx, size);
}

static bool ggml_backend_freetpu_device_supports_op(
        ggml_backend_dev_t  dev,
        const ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;

        case GGML_OP_MUL_MAT: {
            if (ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr) {
                return false;
            }

            // Let Hadamard transforms use the exact O(N log N) CPU FWHT path.
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                return false;
            }

            // Tensor G5 EdgeTPU systolic array is INT8; reject ops requiring higher precision on src1.
            switch (ggml_prec_get_src(op, 1)) {
                case GGML_PREC_UNDEFINED:
                case GGML_PREC_Q8:
                case GGML_PREC_Q4:
                    break;
                default:
                    return false;
            }

            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];

            if (op->type != GGML_TYPE_F32) {
                return false;
            }

            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
                return false;
            }

            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) {
                return false;
            }

            if (src0->ne[0] != src1->ne[0]) {
                return false;
            }

            if (src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
                src1->ne[2] % src0->ne[2] != 0 ||
                src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }

            if (src0->ne[1] > std::numeric_limits<uint32_t>::max() ||
                src1->ne[1] > std::numeric_limits<uint32_t>::max()) {
                return false;
            }

            if (src0->type == GGML_TYPE_Q8_0) {
                if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_Q8_0) {
                    return false;
                }
                if (src0->ne[0] > std::numeric_limits<uint32_t>::max() ||
                    (src0->ne[0] % FREETPU_QK8_0) != 0) {
                    return false;
                }
                return true;
            }

            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
                return false;
            }

            if (src0->ne[0] > FREETPU_MUL_MAT_MAX_K ||
                (src0->ne[0] % FREETPU_QK8_0) != 0) {
                return false;
            }

            // Offload small F32 batches to CPU where per-call quantization/dispatch overhead dominates.
            if (src1->ne[1] < FREETPU_MUL_MAT_MIN_BATCH) {
                return false;
            }

            return true;
        }

        default:
            return false;
    }
}

static bool ggml_backend_freetpu_device_supports_buft(
        ggml_backend_dev_t         dev,
        ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_freetpu_device_i = {
    /* .get_name             = */ ggml_backend_freetpu_device_get_name,
    /* .get_description      = */ ggml_backend_freetpu_device_get_description,
    /* .get_memory           = */ ggml_backend_freetpu_device_get_memory,
    /* .get_type             = */ ggml_backend_freetpu_device_get_type,
    /* .get_props            = */ ggml_backend_freetpu_device_get_props,
    /* .init_backend         = */ ggml_backend_freetpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freetpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_freetpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_freetpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freetpu_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// =========================================================================
// Registry Interface
// =========================================================================

static const char * ggml_backend_freetpu_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "FreeTPU";
}

static size_t ggml_backend_freetpu_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return freetpu_is_available() ? 1 : 0;
}

static ggml_backend_dev_t ggml_backend_freetpu_reg_get_device(ggml_backend_reg_t reg, size_t index);

static const ggml_backend_reg_i ggml_backend_freetpu_reg_i = {
    /* .get_name         = */ ggml_backend_freetpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_freetpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_freetpu_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

static ggml_backend_reg g_ggml_backend_freetpu_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ ggml_backend_freetpu_reg_i,
    /* .context     = */ nullptr,
};

static ggml_backend_device g_ggml_backend_freetpu_device = {
    /* .iface   = */ ggml_backend_freetpu_device_i,
    /* .reg     = */ &g_ggml_backend_freetpu_reg,
    /* .context = */ nullptr,
};

static ggml_backend_dev_t ggml_backend_freetpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_UNUSED(reg);
    GGML_ASSERT(index == 0);
    return &g_ggml_backend_freetpu_device;
}

} // namespace

// =========================================================================
// Public C API
// =========================================================================

ggml_backend_buffer_type_t ggml_backend_freetpu_buffer_type(void) {
    static ggml_backend_buffer_type ggml_backend_freetpu_buft = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_freetpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freetpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_freetpu_buffer_type_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_freetpu_buffer_type_is_host,
        },
        /* .device  = */ &g_ggml_backend_freetpu_device,
        /* .context = */ nullptr,
    };
    return &ggml_backend_freetpu_buft;
}

ggml_backend_t ggml_backend_freetpu_init(void) {
    freetpu_config_t    cfg         = freetpu_config_default();
    freetpu_context_t * freetpu_ctx = nullptr;
    const freetpu_status_t st       = freetpu_context_create(&cfg, &freetpu_ctx);
    if (st != FREETPU_OK || freetpu_ctx == nullptr) {
        GGML_LOG_ERROR("ggml-freetpu: freetpu_context_create failed: %s\n", freetpu_status_string(st));
        return nullptr;
    }

    const freetpu_status_t est = freetpu_gemm_register_builtin_emitter(freetpu_ctx, nullptr);
    if (est != FREETPU_OK) {
        const char * err = freetpu_context_last_error(freetpu_ctx);
        GGML_LOG_ERROR("ggml-freetpu: freetpu_gemm_register_builtin_emitter failed: %s (%s)\n",
                       freetpu_status_string(est), err != nullptr ? err : "");
        freetpu_context_destroy(freetpu_ctx);
        return nullptr;
    }

    GGML_LOG_WARN("%s: FreeTPU dynamically quantizes F32 MUL_MAT to INT8, which causes noticeable quality loss; "
                  "prefer Q8_0 models. Read more: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/FreeTPU.md\n", __func__);

    auto * ctx       = new ggml_backend_freetpu_context();
    ctx->freetpu_ctx = freetpu_ctx;
    {
        std::lock_guard<std::mutex> lock(g_active_contexts_mu);
        g_active_contexts.push_back(ctx);
    }

    auto * backend = new ggml_backend{
        /* .guid    = */ ggml_backend_freetpu_guid(),
        /* .iface   = */ ggml_backend_freetpu_i,
        /* .device  = */ &g_ggml_backend_freetpu_device,
        /* .context = */ ctx,
    };
    return backend;
}

bool ggml_backend_is_freetpu(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_freetpu_guid());
}

ggml_backend_reg_t ggml_backend_freetpu_reg(void) {
    return &g_ggml_backend_freetpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freetpu_reg)
