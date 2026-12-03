#include "ggml-freesched-dmabuf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef GGML_HAVE_FREESCHED
#include "freesched.h"
#endif

namespace {

struct dmabuf_entry {
    void *               cpu_ptr    = nullptr;
    size_t               size       = 0;
    int                  dmabuf_fd  = -1;
#ifdef GGML_HAVE_FREESCHED
    fs_dmabuf_t *        fs_buf     = nullptr;
#endif
    void *               ob_ctx     = nullptr;
    ggml_fs_tpu_unmap_fn unmap_fn   = nullptr;
    uint64_t             ob_iova    = 0;
    bool                 in_tpu     = false;
    uint64_t             handoffs   = 0;
};

struct dmabuf_registry {
    std::mutex mu;
#ifdef GGML_HAVE_FREESCHED
    fs_context_t * fs_ctx = nullptr;
#endif
    std::vector<dmabuf_entry *> entries;
    std::vector<uint64_t>       handoff_ns;
    std::atomic<uint64_t> dmabuf_allocs{0};
    std::atomic<uint64_t> dmabuf_bytes{0};
    std::atomic<uint64_t> upfront_iova_maps{0};
    std::atomic<uint64_t> hot_loop_iova_maps{0};
    std::atomic<uint64_t> zero_copy_handoffs{0};
    std::atomic<uint64_t> fallback_copies{0};
    std::atomic<uint64_t> vk_ops{0};
    std::atomic<uint64_t> tpu_ops{0};
    bool atexit_registered = false;
};

dmabuf_registry & reg() {
    static dmabuf_registry r;
    return r;
}

bool env_flag_set(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

void ensure_fs_ctx_locked(dmabuf_registry & r) {
    if (!r.atexit_registered) {
        r.atexit_registered = true;
        std::atexit(ggml_fs_dmabuf_print_stats);
    }
#ifdef GGML_HAVE_FREESCHED
    if (r.fs_ctx == nullptr) {
        fs_config_t cfg = fs_config_default();
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
        cfg.profile   = FS_PROFILE_PIXEL10_LAGUNA;
        cfg.mock_mode = 0;
#else
        cfg.profile   = FS_PROFILE_HOST_MOCK;
        cfg.mock_mode = 1;
#endif
        if (fs_context_create(&cfg, &r.fs_ctx) != FS_OK) {
            r.fs_ctx = nullptr;
        }
    }
#endif
}

} // namespace

bool ggml_fs_dmabuf_enabled(void) {
    static const bool enabled = env_flag_set("GGML_VK_FREESCHED_DMABUF") || env_flag_set("GGML_FREESCHED_HYBRID");
    return enabled;
}

bool ggml_fs_hybrid_enabled(void) {
    static const bool enabled = env_flag_set("GGML_FREESCHED_HYBRID");
    return enabled;
}

bool ggml_fs_phase_split_enabled(void) {
    static const bool enabled = env_flag_set("GGML_FREESCHED_PHASE_SPLIT");
    return enabled;
}

static thread_local int64_t g_cur_batch_tokens = 0;

void ggml_fs_set_cur_batch_tokens(int64_t n_tokens) {
    g_cur_batch_tokens = n_tokens;
}

int64_t ggml_fs_cur_batch_tokens(void) {
    return g_cur_batch_tokens;
}

void ggml_fs_dmabuf_prepare_vk(void) {
    if (!ggml_fs_dmabuf_enabled()) {
        return;
    }
    auto & r = reg();
    std::vector<void *> to_return;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (dmabuf_entry * e : r.entries) {
            if (e->in_tpu) {
                to_return.push_back(e);
            }
        }
    }
    for (void * h : to_return) {
        ggml_fs_dmabuf_handoff(h, 0);
    }
}

bool ggml_fs_core_on_tpu_enabled(void) {
    static const bool enabled = env_flag_set("GGML_FREESCHED_CORE_ON_TPU");
    return enabled;
}

int64_t ggml_fs_prefill_m_threshold(void) {
    static const int64_t thresh = []() -> int64_t {
        const char * v = std::getenv("GGML_FREESCHED_PREFILL_M");
        if (v && v[0] != '\0') {
            const long long parsed = std::atoll(v);
            if (parsed > 0) {
                return static_cast<int64_t>(parsed);
            }
        }
        return 32;
    }();
    return thresh;
}

size_t ggml_fs_dmabuf_max_bytes(void) {
    static const size_t max_b = []() -> size_t {
        const char * v = std::getenv("GGML_FREESCHED_DMABUF_MAX_MB");
        if (v && v[0] != '\0') {
            const long long mb = std::atoll(v);
            if (mb > 0) {
                return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
            }
        }
        return 1024ULL * 1024ULL * 1024ULL;
    }();
    return max_b;
}

bool ggml_fs_dmabuf_alloc(size_t size, void ** out_cpu_ptr, int * out_fd, void ** out_handle) {
    if (size == 0 || !out_cpu_ptr || !out_fd || !out_handle) {
        return false;
    }
#ifdef GGML_HAVE_FREESCHED
    auto & r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    ensure_fs_ctx_locked(r);
    if (!r.fs_ctx) {
        return false;
    }
    fs_dmabuf_t * fs_buf = nullptr;
    const fs_status_t st = fs_buffer_alloc(r.fs_ctx, size, FS_DEV_GPU_VK, FS_BUF_NO_POOL, &fs_buf);
    if (st != FS_OK || !fs_buf || fs_buf->dmabuf_fd < 0 || !fs_buf->host_ptr) {
        if (fs_buf) {
            fs_buffer_release(r.fs_ctx, fs_buf);
        }
        return false;
    }
    auto * e       = new dmabuf_entry();
    e->cpu_ptr     = fs_buf->host_ptr;
    e->size        = size;
    e->dmabuf_fd   = fs_buf->dmabuf_fd;
    e->fs_buf      = fs_buf;
    e->in_tpu      = false;
    r.entries.push_back(e);
    r.dmabuf_allocs.fetch_add(1, std::memory_order_relaxed);
    r.dmabuf_bytes.fetch_add(size, std::memory_order_relaxed);

    *out_cpu_ptr = e->cpu_ptr;
    *out_fd      = e->dmabuf_fd;
    *out_handle  = e;
    return true;
#else
    (void) size;
    (void) out_cpu_ptr;
    (void) out_fd;
    (void) out_handle;
    return false;
#endif
}

void ggml_fs_dmabuf_free(void * handle) {
    if (!handle) {
        return;
    }
    auto * e = static_cast<dmabuf_entry *>(handle);
    auto & r = reg();
    void *               ob_ctx   = nullptr;
    ggml_fs_tpu_unmap_fn unmap_fn = nullptr;
    uint64_t             ob_iova  = 0;
#ifdef GGML_HAVE_FREESCHED
    fs_dmabuf_t * fs_buf = nullptr;
    fs_context_t * fs_ctx = nullptr;
#endif
    {
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = std::find(r.entries.begin(), r.entries.end(), e);
        if (it != r.entries.end()) {
            r.entries.erase(it);
        }
        ob_ctx   = e->ob_ctx;
        unmap_fn = e->unmap_fn;
        ob_iova  = e->ob_iova;
#ifdef GGML_HAVE_FREESCHED
        fs_buf = e->fs_buf;
        fs_ctx = r.fs_ctx;
#endif
    }
    if (ob_iova != 0 && unmap_fn != nullptr && ob_ctx != nullptr) {
        unmap_fn(ob_ctx, ob_iova);
    }
#ifdef GGML_HAVE_FREESCHED
    if (fs_buf && fs_ctx) {
        fs_buffer_release(fs_ctx, fs_buf);
    }
#endif
    delete e;
}

bool ggml_fs_dmabuf_lookup(const void * ptr,
                           size_t       len,
                           int *        out_fd,
                           size_t *     out_buf_size,
                           size_t *     out_offset,
                           uint64_t *   out_iova,
                           void **      out_handle) {
    if (!ptr) {
        return false;
    }
    auto & r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    for (dmabuf_entry * e : r.entries) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(e->cpu_ptr);
        if (p >= base && p < base + e->size && (p - base) + len <= e->size) {
            if (out_fd)       *out_fd       = e->dmabuf_fd;
            if (out_buf_size) *out_buf_size = e->size;
            if (out_offset)   *out_offset   = static_cast<size_t>(p - base);
            if (out_iova)     *out_iova     = e->ob_iova;
            if (out_handle)   *out_handle   = e;
            return true;
        }
    }
    return false;
}

bool ggml_fs_dmabuf_ensure_tpu_iova(void *               handle,
                                    void *               ob_ctx,
                                    ggml_fs_tpu_map_fn   map_fn,
                                    ggml_fs_tpu_unmap_fn unmap_fn,
                                    uint64_t *           out_iova) {
    if (!handle || !ob_ctx || !map_fn) {
        return false;
    }
    auto * e = static_cast<dmabuf_entry *>(handle);
    auto & r = reg();
    int    fd   = -1;
    size_t size = 0;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (e->ob_iova != 0 && e->ob_ctx == ob_ctx) {
            if (out_iova) *out_iova = e->ob_iova;
            return true;
        }
        fd   = e->dmabuf_fd;
        size = e->size;
    }
    if (fd < 0 || size == 0) {
        return false;
    }
    const uint64_t iova = map_fn(ob_ctx, fd, size);
    if (iova == 0) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (e->ob_iova == 0) {
            e->ob_ctx   = ob_ctx;
            e->unmap_fn = unmap_fn;
            e->ob_iova  = iova;
            r.upfront_iova_maps.fetch_add(1, std::memory_order_relaxed);
        } else if (e->ob_iova != iova && unmap_fn != nullptr) {
            unmap_fn(ob_ctx, iova);
        }
        if (out_iova) *out_iova = e->ob_iova;
    }
    return true;
}

void ggml_fs_dmabuf_handoff(void * handle, int to_tpu) {
    if (!handle) {
        return;
    }
    auto * e = static_cast<dmabuf_entry *>(handle);
    auto & r = reg();
    const bool want_tpu = (to_tpu != 0);
    std::lock_guard<std::mutex> lk(r.mu);
    if (e->in_tpu == want_tpu) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
#ifdef GGML_HAVE_FREESCHED
    if (r.fs_ctx && e->fs_buf) {
        const fs_dev_t from_dev = e->fs_buf->owner_dev;
        const fs_dev_t to_dev   = want_tpu ? FS_DEV_TPU : FS_DEV_GPU_VK;
        if (!want_tpu) {
            fs_buffer_dma_sync(r.fs_ctx, e->fs_buf, FS_DMA_SYNC_END | FS_DMA_SYNC_RW);
        }
        if (from_dev != to_dev) {
            fs_buffer_handoff(r.fs_ctx, e->fs_buf, from_dev, to_dev, nullptr);
        }
        if (want_tpu) {
            fs_buffer_dma_sync(r.fs_ctx, e->fs_buf, FS_DMA_SYNC_START | FS_DMA_SYNC_RW);
        }
    }
#endif
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t dt_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    e->in_tpu = want_tpu;
    e->handoffs++;
    r.zero_copy_handoffs.fetch_add(1, std::memory_order_relaxed);
    if (r.handoff_ns.size() < 65536) {
        r.handoff_ns.push_back(dt_ns);
    }
}

bool ggml_fs_dmabuf_is_in_tpu(void * handle) {
    if (!handle) {
        return false;
    }
    auto * e = static_cast<dmabuf_entry *>(handle);
    auto & r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    return e->in_tpu;
}

void ggml_fs_dmabuf_cpu_sync(void * handle, bool write, bool start) {
    if (!handle) {
        return;
    }
#ifdef GGML_HAVE_FREESCHED
    auto * e = static_cast<dmabuf_entry *>(handle);
    auto & r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    if (e->in_tpu) {
        return;
    }
    if (r.fs_ctx && e->fs_buf) {
        const uint32_t dir  = write ? FS_DMA_SYNC_WRITE : FS_DMA_SYNC_READ;
        const uint32_t edge = start ? FS_DMA_SYNC_START : FS_DMA_SYNC_END;
        fs_buffer_dma_sync(r.fs_ctx, e->fs_buf, edge | dir);
    }
#else
    (void) write;
    (void) start;
#endif
}

void ggml_fs_dmabuf_detach_tpu(void * ob_ctx) {
    if (!ob_ctx) {
        return;
    }
    auto & r = reg();
    std::vector<std::pair<ggml_fs_tpu_unmap_fn, uint64_t>> to_unmap;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (dmabuf_entry * e : r.entries) {
            if (e->ob_ctx == ob_ctx && e->ob_iova != 0) {
                if (e->unmap_fn) {
                    to_unmap.emplace_back(e->unmap_fn, e->ob_iova);
                }
                e->ob_ctx   = nullptr;
                e->unmap_fn = nullptr;
                e->ob_iova  = 0;
            }
        }
    }
    for (auto & p : to_unmap) {
        p.first(ob_ctx, p.second);
    }
}

void ggml_fs_dmabuf_record_fallback_copy(void) {
    reg().fallback_copies.fetch_add(1, std::memory_order_relaxed);
}

void ggml_fs_dmabuf_record_vk_op(uint64_t n) {
    reg().vk_ops.fetch_add(n, std::memory_order_relaxed);
}

void ggml_fs_dmabuf_record_tpu_op(uint64_t n) {
    reg().tpu_ops.fetch_add(n, std::memory_order_relaxed);
}

void ggml_fs_dmabuf_print_stats(void) {
    if (!ggml_fs_dmabuf_enabled()) {
        return;
    }
    auto & r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    double p50_us  = 0.0;
    double mean_us = 0.0;
    if (!r.handoff_ns.empty()) {
        std::vector<uint64_t> sorted = r.handoff_ns;
        std::sort(sorted.begin(), sorted.end());
        p50_us = static_cast<double>(sorted[sorted.size() / 2]) / 1000.0;
        uint64_t sum = 0;
        for (uint64_t v : sorted) sum += v;
        mean_us = (static_cast<double>(sum) / static_cast<double>(sorted.size())) / 1000.0;
    }
    std::fprintf(stderr,
        "ggml-freesched: dmabuf_allocs=%llu dmabuf_bytes=%llu upfront_iova_maps=%llu "
        "hot_loop_iova_maps=%llu zero_copy_handoffs=%llu fallback_copies=%llu "
        "handoff_p50_us=%.3f handoff_mean_us=%.3f vk_ops=%llu tpu_ops=%llu\n",
        (unsigned long long) r.dmabuf_allocs.load(std::memory_order_relaxed),
        (unsigned long long) r.dmabuf_bytes.load(std::memory_order_relaxed),
        (unsigned long long) r.upfront_iova_maps.load(std::memory_order_relaxed),
        (unsigned long long) r.hot_loop_iova_maps.load(std::memory_order_relaxed),
        (unsigned long long) r.zero_copy_handoffs.load(std::memory_order_relaxed),
        (unsigned long long) r.fallback_copies.load(std::memory_order_relaxed),
        p50_us,
        mean_us,
        (unsigned long long) r.vk_ops.load(std::memory_order_relaxed),
        (unsigned long long) r.tpu_ops.load(std::memory_order_relaxed));
}
