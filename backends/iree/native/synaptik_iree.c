#include "synaptik_iree.h"

#include <limits.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/hal/drivers/local_task/task_device.h"
#include "iree/hal/local/loaders/registration/init.h"
#include "iree/modules/hal/types.h"
#include "iree/runtime/api.h"
#include "iree/task/api.h"

/* Signedness is explicit at this boundary. IREE returns signless integer views
 * for ordinary StableHLO signed integer tensors, so decode those as INT*. */
static const iree_hal_element_type_t element_types[] = {
    IREE_HAL_ELEMENT_TYPE_BOOL_8,
    IREE_HAL_ELEMENT_TYPE_SINT_8, IREE_HAL_ELEMENT_TYPE_SINT_16,
    IREE_HAL_ELEMENT_TYPE_SINT_32, IREE_HAL_ELEMENT_TYPE_SINT_64,
    IREE_HAL_ELEMENT_TYPE_UINT_8, IREE_HAL_ELEMENT_TYPE_UINT_16,
    IREE_HAL_ELEMENT_TYPE_UINT_32, IREE_HAL_ELEMENT_TYPE_UINT_64,
    IREE_HAL_ELEMENT_TYPE_FLOAT_16, IREE_HAL_ELEMENT_TYPE_BFLOAT_16,
    IREE_HAL_ELEMENT_TYPE_FLOAT_32, IREE_HAL_ELEMENT_TYPE_FLOAT_64,
};

typedef struct {
  iree_runtime_instance_t* instance;
  iree_hal_device_t* device;
} syn_context_t;

typedef struct {
  iree_runtime_session_t* session;
  iree_runtime_call_t call;
  bool call_initialized;
  iree_host_size_t input_count;
  iree_host_size_t output_count;
} syn_executable_t;

static void finish(iree_status_t status, char** error) {
  if (iree_status_is_ok(status)) return;
  if (error) {
    iree_allocator_t allocator = iree_allocator_system();
    iree_host_size_t length = 0;
    if (!iree_status_to_string(status, &allocator, error, &length)) {
      const char* message = iree_status_code_string(iree_status_code(status));
      size_t size = strlen(message) + 1;
      *error = malloc(size);
      if (*error) memcpy(*error, message, size);
    }
  }
  iree_status_ignore(status);
}

static iree_status_t invalid(const char* message) {
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", message);
}

void syn_iree_error_free(char* error) {
  iree_allocator_free(iree_allocator_system(), error);
}

void syn_iree_context_release(void* context) {
  syn_context_t* ctx = context;
  if (!ctx) return;
  iree_hal_device_release(ctx->device);
  iree_runtime_instance_release(ctx->instance);
  free(ctx);
}

static iree_status_t create_cpu_device(int32_t workers, iree_hal_device_t** out_device) {
  iree_allocator_t allocator = iree_allocator_system();
  iree_task_executor_options_t options;
  iree_task_executor_options_initialize(&options);
  iree_task_topology_t topology;
  iree_task_topology_initialize_from_group_count((iree_host_size_t)workers, &topology);
  iree_task_executor_t* executor = NULL;
  iree_status_t status = iree_task_executor_create(options, &topology, allocator, &executor);
  iree_task_topology_deinitialize(&topology);
  IREE_RETURN_IF_ERROR(status);

  iree_hal_executable_loader_t* loaders[8] = {NULL};
  iree_host_size_t loader_count = 0;
  status = iree_hal_create_all_available_executable_loaders(
      NULL, IREE_ARRAYSIZE(loaders), &loader_count, loaders, allocator);
  iree_hal_allocator_t* device_allocator = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_allocator_create_heap(IREE_SV("local"), allocator, allocator, &device_allocator);
  }
  iree_async_proactor_pool_t* proactors = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_async_proactor_pool_create(iree_numa_node_count(), NULL,
        iree_async_proactor_pool_options_default(), allocator, &proactors);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_task_device_params_t params;
    iree_hal_task_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params = iree_hal_device_create_params_default();
    create_params.proactor_pool = proactors;
    status = iree_hal_task_device_create(IREE_SV("local-task"), &params, 1, &executor,
        loader_count, loaders, device_allocator, &create_params, allocator, out_device);
  }
  iree_async_proactor_pool_release(proactors);
  iree_hal_allocator_release(device_allocator);
  for (iree_host_size_t i = 0; i < loader_count; ++i) iree_hal_executable_loader_release(loaders[i]);
  iree_task_executor_release(executor);
  if (iree_status_is_ok(status)) {
    int64_t actual_workers = 0;
    status = iree_hal_device_query_i64(*out_device, IREE_SV("hal.dispatch"), IREE_SV("concurrency"), &actual_workers);
    if (iree_status_is_ok(status) && actual_workers != workers)
      status = iree_make_status(IREE_STATUS_INTERNAL, "IREE CPU worker count differs from the requested count");
  }
  return status;
}

void* syn_iree_context_create(const char* driver, int32_t workers, char** error) {
  if (error) *error = NULL;
  if (!driver || (strcmp(driver, "local-task") && strcmp(driver, "metal"))) {
    finish(invalid("driver must be local-task or metal"), error);
    return NULL;
  }
  if (workers < 0 || workers > IREE_TASK_TOPOLOGY_MAX_GROUP_COUNT ||
      (workers != 0 && strcmp(driver, "local-task"))) {
    finish(invalid("worker count is out of range or requested for a non-CPU device"), error);
    return NULL;
  }
  syn_context_t* ctx = calloc(1, sizeof(*ctx));
  if (!ctx) {
    finish(iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "allocating context"), error);
    return NULL;
  }
  iree_runtime_instance_options_t options;
  iree_runtime_instance_options_initialize(&options);
  iree_runtime_instance_options_use_all_available_drivers(&options);
  iree_status_t status = iree_runtime_instance_create(
      &options, iree_allocator_system(), &ctx->instance);
  if (iree_status_is_ok(status)) {
    /* This API selects only the requested driver's default device. An absent
     * Metal driver/device is an error, never a request to try CPU instead. */
    status = workers == 0
        ? iree_runtime_instance_try_create_default_device(
              ctx->instance, iree_make_cstring_view(driver), &ctx->device)
        : create_cpu_device(workers, &ctx->device);
  }
  if (!iree_status_is_ok(status)) {
    syn_iree_context_release(ctx);
    finish(status, error);
    return NULL;
  }
  return ctx;
}

void syn_iree_executable_release(void* executable) {
  syn_executable_t* exe = executable;
  if (!exe) return;
  if (exe->call_initialized) iree_runtime_call_deinitialize(&exe->call);
  iree_runtime_session_release(exe->session);
  free(exe);
}

static iree_status_t validate_signature(syn_executable_t* exe,
                                         iree_vm_function_t function) {
  iree_vm_function_signature_t signature = iree_vm_function_signature(&function);
  IREE_RETURN_IF_ERROR(iree_vm_function_call_count_arguments_and_results(
      &signature, &exe->input_count, &exe->output_count));
  iree_string_view_t arguments, results;
  IREE_RETURN_IF_ERROR(iree_vm_function_call_get_cconv_fragments(
      &signature, &arguments, &results));
  for (iree_host_size_t i = 0; i < arguments.size; ++i) {
    if (arguments.data[i] != 'r' && arguments.data[i] != 'v')
      return invalid("main inputs must be buffer views, not scalar VM values");
  }
  for (iree_host_size_t i = 0; i < results.size; ++i) {
    if (results.data[i] != 'r' && results.data[i] != 'v')
      return invalid("main outputs must be buffer views, not scalar VM values");
  }
  return iree_ok_status();
}

void* syn_iree_executable_load(void* context, const char* vmfb_path, char** error) {
  if (error) *error = NULL;
  if (!context || !vmfb_path) {
    finish(invalid("context and VMFB path are required"), error);
    return NULL;
  }
  syn_context_t* ctx = context;
  syn_executable_t* exe = calloc(1, sizeof(*exe));
  if (!exe) {
    finish(iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "allocating executable"), error);
    return NULL;
  }
  iree_runtime_session_options_t options;
  iree_runtime_session_options_initialize(&options);
  iree_status_t status = iree_runtime_session_create_with_device(
      ctx->instance, &options, ctx->device, iree_allocator_system(), &exe->session);
  if (iree_status_is_ok(status)) {
    status = iree_runtime_session_append_bytecode_module_from_file(exe->session, vmfb_path);
  }
  iree_vm_function_t function = {0};
  if (iree_status_is_ok(status)) {
    iree_vm_context_t* vm = iree_runtime_session_context(exe->session);
    /* The appended user module is last; do not assume its symbol is @module. */
    iree_vm_module_t* module = iree_vm_context_module_at(vm, iree_vm_context_module_count(vm) - 1);
    status = iree_vm_module_lookup_function_by_name(module,
        IREE_VM_FUNCTION_LINKAGE_EXPORT, iree_make_cstring_view("main"), &function);
  }
  if (iree_status_is_ok(status)) status = validate_signature(exe, function);
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_initialize(exe->session, function, &exe->call);
    exe->call_initialized = iree_status_is_ok(status);
  }
  if (!iree_status_is_ok(status)) {
    syn_iree_executable_release(exe);
    finish(status, error);
    return NULL;
  }
  return exe;
}

static iree_status_t validate_upload(int32_t dtype, int64_t rank,
    const int64_t* dimensions, const void* data, int64_t byte_length) {
  if (dtype < 0 || dtype >= (int32_t)IREE_ARRAYSIZE(element_types)) return invalid("unsupported dtype");
  if (rank < 0 || (uint64_t)rank > SIZE_MAX / sizeof(iree_hal_dim_t) ||
      (rank && !dimensions) || byte_length < 0 || (byte_length && !data))
    return invalid("invalid upload shape or data span");
  uint64_t elements = 1;
  bool empty = false;
  for (int64_t i = 0; i < rank; ++i) {
    if (dimensions[i] < 0) return invalid("negative tensor dimension");
    if (!dimensions[i]) empty = true;
  }
  if (empty) elements = 0;
  for (int64_t i = 0; i < rank && !empty; ++i) {
    if (elements > INT64_MAX / (uint64_t)dimensions[i]) return invalid("tensor size overflow");
    elements *= (uint64_t)dimensions[i];
  }
  uint64_t width = iree_hal_element_dense_byte_count(element_types[dtype]);
  if (elements > INT64_MAX / width || elements * width != (uint64_t)byte_length)
    return invalid("upload byte length does not match tensor shape and dtype");
  return iree_ok_status();
}

void* syn_iree_buffer_upload(void* context, int32_t dtype, int64_t rank,
    const int64_t* dimensions, const void* data, int64_t byte_length, char** error) {
  if (error) *error = NULL;
  iree_status_t status = context ? validate_upload(dtype, rank, dimensions, data, byte_length)
                               : invalid("context is required");
  iree_hal_buffer_view_t* view = NULL;
  if (iree_status_is_ok(status)) {
    _Static_assert(sizeof(iree_hal_dim_t) == sizeof(int64_t), "64-bit HAL dimensions required");
    syn_context_t* ctx = context;
    iree_hal_buffer_params_t params = {0};
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
    status = iree_hal_buffer_view_allocate_buffer_copy(ctx->device,
        iree_hal_device_allocator(ctx->device), (iree_host_size_t)rank,
        (const iree_hal_dim_t*)dimensions, element_types[dtype],
        IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
        iree_make_const_byte_span(data, (iree_host_size_t)byte_length), &view);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_view_release(view);
    finish(status, error);
    return NULL;
  }
  return view;
}

void syn_iree_buffer_download(void* context, void* buffer, void* data,
    int64_t byte_length, char** error) {
  if (error) *error = NULL;
  if (!context || !buffer || byte_length < 0 || (byte_length && !data) ||
      (uint64_t)byte_length != iree_hal_buffer_view_byte_length(buffer)) {
    finish(invalid("download requires an exact-length destination span"), error);
    return;
  }
  if (!byte_length) return;
  syn_context_t* ctx = context;
  finish(iree_hal_device_transfer_d2h(ctx->device,
      iree_hal_buffer_view_buffer(buffer), 0, data, (iree_device_size_t)byte_length,
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()), error);
}

void syn_iree_buffer_release(void* buffer) { iree_hal_buffer_view_release(buffer); }
int64_t syn_iree_buffer_byte_length(void* buffer) {
  return buffer ? (int64_t)iree_hal_buffer_view_byte_length(buffer) : -1;
}
int64_t syn_iree_buffer_rank(void* buffer) {
  return buffer ? (int64_t)iree_hal_buffer_view_shape_rank(buffer) : -1;
}
int64_t syn_iree_buffer_dimension(void* buffer, int64_t axis) {
  if (!buffer || axis < 0 || (uint64_t)axis >= iree_hal_buffer_view_shape_rank(buffer)) return -1;
  return (int64_t)iree_hal_buffer_view_shape_dim(buffer, (iree_host_size_t)axis);
}
int32_t syn_iree_buffer_dtype(void* buffer) {
  if (!buffer) return -1;
  iree_hal_element_type_t type = iree_hal_buffer_view_element_type(buffer);
  switch (type) {
    case IREE_HAL_ELEMENT_TYPE_INT_8: return 1;
    case IREE_HAL_ELEMENT_TYPE_INT_16: return 2;
    case IREE_HAL_ELEMENT_TYPE_INT_32: return 3;
    case IREE_HAL_ELEMENT_TYPE_INT_64: return 4;
    default:
      for (int32_t i = 0; i < (int32_t)IREE_ARRAYSIZE(element_types); ++i)
        if (element_types[i] == type) return i;
      return -1;
  }
}

static iree_status_t validate_output(iree_hal_buffer_view_t* view) {
  if (!view) return invalid("main returned a non-buffer-view value");
  if (syn_iree_buffer_dtype(view) < 0 ||
      iree_hal_buffer_view_encoding_type(view) != IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR ||
      iree_hal_buffer_view_byte_length(view) > INT64_MAX)
    return invalid("main returned unsupported tensor metadata");
  iree_host_size_t rank = iree_hal_buffer_view_shape_rank(view);
  uint64_t elements = 1;
  bool empty = false;
  for (iree_host_size_t i = 0; i < rank; ++i) {
    iree_hal_dim_t dim = iree_hal_buffer_view_shape_dim(view, i);
    if (dim > INT64_MAX) return invalid("output dimension exceeds int64");
    if (!dim) empty = true;
  }
  if (empty) elements = 0;
  for (iree_host_size_t i = 0; i < rank && !empty; ++i) {
    uint64_t dim = iree_hal_buffer_view_shape_dim(view, i);
    if (elements > INT64_MAX / dim) return invalid("output tensor size overflow");
    elements *= dim;
  }
  uint64_t width = iree_hal_buffer_view_element_size(view);
  if (!width || elements > INT64_MAX / width ||
      elements * width != iree_hal_buffer_view_byte_length(view))
    return invalid("output shape and byte length disagree");
  return iree_ok_status();
}

void syn_iree_execute(void* executable, const void* const* inputs,
    int64_t input_count, void** outputs, int64_t output_count, char** error) {
  if (error) *error = NULL;
  if (output_count >= 0 && (uint64_t)output_count <= SIZE_MAX / sizeof(void*) && outputs)
    memset(outputs, 0, (size_t)output_count * sizeof(void*));
  syn_executable_t* exe = executable;
  if (!exe || input_count < 0 || output_count < 0 ||
      (uint64_t)input_count != exe->input_count || (uint64_t)output_count != exe->output_count ||
      (input_count && !inputs) || (output_count && !outputs)) {
    finish(invalid("invocation input/output counts do not match main"), error);
    return;
  }
  iree_runtime_call_reset(&exe->call);
  iree_status_t status = iree_ok_status();
  for (int64_t i = 0; i < input_count && iree_status_is_ok(status); ++i) {
    status = inputs[i] ? iree_runtime_call_inputs_push_back_buffer_view(
        &exe->call, (iree_hal_buffer_view_t*)inputs[i]) : invalid("null input buffer");
  }
  if (iree_status_is_ok(status)) status = iree_runtime_call_invoke(&exe->call, 0);
  iree_vm_list_t* results = iree_runtime_call_outputs(&exe->call);
  if (iree_status_is_ok(status) && iree_vm_list_size(results) != (uint64_t)output_count)
    status = invalid("main returned an unexpected output count");
  /* Validate all results before retaining any. Scalars remain rank-zero views.
   * The compiler uses the synchronous ABI, whose wrapper awaits HAL completion. */
  for (int64_t i = 0; i < output_count && iree_status_is_ok(status); ++i)
    status = validate_output(iree_vm_list_get_buffer_view_assign(results, (iree_host_size_t)i));
  if (iree_status_is_ok(status)) {
    for (int64_t i = 0; i < output_count; ++i)
      outputs[i] = iree_vm_list_get_buffer_view_retain(results, (iree_host_size_t)i);
  }
  iree_runtime_call_reset(&exe->call);
  finish(status, error);
}
