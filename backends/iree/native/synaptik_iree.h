#ifndef SYNAPTIK_IREE_H
#define SYNAPTIK_IREE_H

#include <stdint.h>

#if defined(_WIN32)
#define SYN_IREE_EXPORT __declspec(dllexport)
#else
#define SYN_IREE_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Context/executable access is externally synchronized. Buffers are retained HAL
 * views, including scalars; their lifetime is independent of the producing VM.
 * Transfers and execution complete before returning. Error strings are owned. */
SYN_IREE_EXPORT void* syn_iree_context_create(const char* driver, int32_t workers, char** error);
SYN_IREE_EXPORT void syn_iree_context_release(void* context);
SYN_IREE_EXPORT void* syn_iree_executable_load(void* context, const char* vmfb_path, char** error);
SYN_IREE_EXPORT void syn_iree_executable_release(void* executable);
SYN_IREE_EXPORT void* syn_iree_buffer_upload(void* context, int32_t dtype, int64_t rank, const int64_t* dimensions, const void* data, int64_t byte_length, char** error);
SYN_IREE_EXPORT void syn_iree_buffer_download(void* context, void* buffer, void* data, int64_t byte_length, char** error);
SYN_IREE_EXPORT void syn_iree_buffer_release(void* buffer);
SYN_IREE_EXPORT int64_t syn_iree_buffer_byte_length(void* buffer);
SYN_IREE_EXPORT int32_t syn_iree_buffer_dtype(void* buffer);
SYN_IREE_EXPORT int64_t syn_iree_buffer_rank(void* buffer);
SYN_IREE_EXPORT int64_t syn_iree_buffer_dimension(void* buffer, int64_t axis);
SYN_IREE_EXPORT void syn_iree_execute(void* executable, const void* const* inputs, int64_t input_count, void** outputs, int64_t output_count, char** error);
SYN_IREE_EXPORT void syn_iree_error_free(char* error);

#ifdef __cplusplus
}
#endif
#endif
