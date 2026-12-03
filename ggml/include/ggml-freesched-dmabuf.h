#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t (*ggml_fs_tpu_map_fn)(void * ob_ctx, int dmabuf_fd, size_t size);
typedef void     (*ggml_fs_tpu_unmap_fn)(void * ob_ctx, uint64_t iova);

bool    ggml_fs_dmabuf_enabled(void);
bool    ggml_fs_hybrid_enabled(void);
bool    ggml_fs_phase_split_enabled(void);
bool    ggml_fs_core_on_tpu_enabled(void);
int64_t ggml_fs_prefill_m_threshold(void);
size_t  ggml_fs_dmabuf_max_bytes(void);
void    ggml_fs_set_cur_batch_tokens(int64_t n_tokens);
int64_t ggml_fs_cur_batch_tokens(void);
void    ggml_fs_dmabuf_prepare_vk(void);
bool    ggml_fs_dmabuf_is_in_tpu(void * handle);

bool    ggml_fs_dmabuf_alloc(size_t size, void ** out_cpu_ptr, int * out_fd, void ** out_handle);
void    ggml_fs_dmabuf_free(void * handle);

bool    ggml_fs_dmabuf_lookup(const void * ptr,
                              size_t       len,
                              int *        out_fd,
                              size_t *     out_buf_size,
                              size_t *     out_offset,
                              uint64_t *   out_iova,
                              void **      out_handle);

bool    ggml_fs_dmabuf_ensure_tpu_iova(void *               handle,
                                       void *               ob_ctx,
                                       ggml_fs_tpu_map_fn   map_fn,
                                       ggml_fs_tpu_unmap_fn unmap_fn,
                                       uint64_t *           out_iova);

void    ggml_fs_dmabuf_handoff(void * handle, int to_tpu);
void    ggml_fs_dmabuf_cpu_sync(void * handle, bool write, bool start);
void    ggml_fs_dmabuf_detach_tpu(void * ob_ctx);
void    ggml_fs_dmabuf_record_fallback_copy(void);
void    ggml_fs_dmabuf_record_vk_op(uint64_t n);
void    ggml_fs_dmabuf_record_tpu_op(uint64_t n);
void    ggml_fs_dmabuf_print_stats(void);

#ifdef __cplusplus
}
#endif
