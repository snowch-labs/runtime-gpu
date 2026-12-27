// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (sections 1.2, 1.3,
// 2 and 12.3).
//
// The C interface of the driver layer: the driver functions Numba (through
// ctypes) and a C++ course (through Emscripten exports) call, and the lab's
// gpgpusim_* helpers. Every function returns an int result code (section
// 2.1) except gpgpusim_printf_take. The names of types are this file's own.
// On wasm32 every parameter below is one 32-bit slot.
#ifndef SIM_DRIVER_H
#define SIM_DRIVER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Result codes (spec 2.1, from Numba's enums.py).
enum sim_result {
  SIM_SUCCESS = 0,
  SIM_INVALID_VALUE = 1,
  SIM_OUT_OF_MEMORY = 2,
  SIM_NOT_INITIALIZED = 3,
  SIM_DEINITIALIZED = 4,
  SIM_NO_DEVICE = 100,
  SIM_INVALID_DEVICE = 101,
  SIM_INVALID_IMAGE = 200,
  SIM_INVALID_CONTEXT = 201,
  SIM_CONTEXT_ALREADY_CURRENT = 202,
  SIM_NO_BINARY_FOR_GPU = 209,
  SIM_PEER_ACCESS_UNSUPPORTED = 217,
  SIM_INVALID_PTX = 218,
  SIM_INVALID_HANDLE = 400,
  SIM_NOT_FOUND = 500,
  SIM_NOT_READY = 600,
  SIM_LAUNCH_OUT_OF_RESOURCES = 701,
  SIM_PEER_ACCESS_ALREADY_ENABLED = 704,
  SIM_PEER_ACCESS_NOT_ENABLED = 705,
  SIM_PRIMARY_CONTEXT_ACTIVE = 708,
  SIM_CONTEXT_IS_DESTROYED = 709,
  SIM_HOST_MEMORY_ALREADY_REGISTERED = 712,
  SIM_HOST_MEMORY_NOT_REGISTERED = 713,
  SIM_LAUNCH_FAILED = 719,
  SIM_COOPERATIVE_LAUNCH_TOO_LARGE = 720,
  SIM_NOT_PERMITTED = 800,
  SIM_NOT_SUPPORTED = 801,
  SIM_UNKNOWN = 999
};

// A device address: unsigned and 32 bits wide on wasm32 (Numba: c_size_t).
typedef size_t sim_devptr;

// Opaque handles.
typedef struct sim_context_rec *sim_context;
typedef struct sim_module_rec *sim_module;
typedef struct sim_function_rec *sim_function;
typedef struct sim_stream_rec *sim_stream;
typedef struct sim_event_rec *sim_event;
typedef struct sim_link_rec *sim_link;

// Callbacks.
typedef void (*sim_stream_callback)(sim_stream stream, int status,
                                    void *user_data);
typedef size_t (*sim_block_to_smem)(int block_size);

// The 64-byte IPC handle, passed by value (one pointer slot on wasm32).
typedef struct {
  char reserved[64];
} sim_ipc_handle;

// Initialisation and device queries.
int gpu_init(unsigned int flags);
int gpu_driver_get_version(int *version);
int gpu_device_get_count(int *count);
int gpu_device_get(int *device, int ordinal);
int gpu_device_get_name(char *name, int length, int device);
int gpu_device_get_attribute(int *value, int attribute, int device);
int gpu_device_compute_capability(int *major, int *minor, int device);
int gpu_device_get_uuid(unsigned char *uuid, int device);
int gpu_device_can_access_peer(int *result, int device, int peer);

// Primary contexts.
int gpu_device_primary_ctx_get_state(int device, unsigned int *flags, int *active);
int gpu_device_primary_ctx_release(int device);
int gpu_device_primary_ctx_reset(int device);
int gpu_device_primary_ctx_retain(sim_context *context, int device);
int gpu_device_primary_ctx_set_flags(int device, unsigned int flags);

// Context stack.
int gpu_ctx_create(sim_context *context, unsigned int flags, int device);
int gpu_ctx_get_device(int *device);
int gpu_ctx_get_current(sim_context *context);
int gpu_ctx_set_current(sim_context context);
int gpu_ctx_push_current(sim_context context);
int gpu_ctx_pop_current(sim_context *context);
int gpu_ctx_destroy(sim_context context);
int gpu_ctx_synchronize(void);
int gpu_ctx_enable_peer_access(sim_context peer, unsigned int flags);

// Modules and functions.
int gpu_module_load_data(sim_module *module, const void *image);
int gpu_module_load_data_ex(sim_module *module, const void *image,
                       unsigned int num_options, int *options, void **values);
int gpu_module_unload(sim_module module);
int gpu_module_get_function(sim_function *function, sim_module module,
                        const char *name);
int gpu_module_get_global(sim_devptr *address, size_t *bytes, sim_module module,
                      const char *name);
int gpu_func_set_cache_config(sim_function function, unsigned int config);
int gpu_func_get_attribute(int *value, int attribute, sim_function function);

// Memory.
int gpu_mem_alloc(sim_devptr *address, size_t bytes);
int gpu_mem_alloc_managed(sim_devptr *address, size_t bytes, unsigned int flags);
int gpu_mem_free(sim_devptr address);
int gpu_mem_get_info(size_t *free_bytes, size_t *total_bytes);
int gpu_mem_get_address_range(sim_devptr *base, size_t *size, sim_devptr address);
int gpu_pointer_get_attribute(void *data, unsigned int attribute,
                          sim_devptr address);
int gpu_memset_bytes(sim_devptr target, unsigned char value, size_t count);
int gpu_memset_bytes_async(sim_devptr target, unsigned char value, size_t count,
                    sim_stream stream);
int gpu_memcpy_host_to_device(sim_devptr target, const void *source, size_t bytes);
int gpu_memcpy_host_to_device_async(sim_devptr target, const void *source, size_t bytes,
                      sim_stream stream);
int gpu_memcpy_device_to_device(sim_devptr target, sim_devptr source, size_t bytes);
int gpu_memcpy_device_to_device_async(sim_devptr target, sim_devptr source, size_t bytes,
                      sim_stream stream);
int gpu_memcpy_device_to_host(void *target, sim_devptr source, size_t bytes);
int gpu_memcpy_device_to_host_async(void *target, sim_devptr source, size_t bytes,
                      sim_stream stream);
// The _v2 names a C++ course requires; the same functions as the plain names.
int gpu_mem_alloc_v2(sim_devptr *address, size_t bytes);
int gpu_mem_free_v2(sim_devptr address);
int gpu_memset_bytes_v2(sim_devptr target, unsigned char value, size_t count);
int gpu_memcpy_host_to_device_v2(sim_devptr target, const void *source, size_t bytes);
int gpu_memcpy_device_to_host_v2(void *target, sim_devptr source, size_t bytes);

// Host memory.
int gpu_mem_host_alloc(void **host, size_t bytes, unsigned int flags);
int gpu_mem_free_host(void *host);
int gpu_mem_host_register(void *host, size_t bytes, unsigned int flags);
int gpu_mem_host_unregister(void *host);
int gpu_mem_host_get_device_pointer(sim_devptr *address, void *host,
                              unsigned int flags);
int gpu_mem_host_get_flags(unsigned int *flags, void *host);

// Streams.
int gpu_stream_create(sim_stream *stream, unsigned int flags);
int gpu_stream_destroy(sim_stream stream);
int gpu_stream_synchronize(sim_stream stream);
int gpu_stream_add_callback(sim_stream stream, sim_stream_callback callback,
                        void *user_data, unsigned int flags);
int gpu_stream_wait_event(sim_stream stream, sim_event event, unsigned int flags);

// Launches.
int gpu_launch_kernel(sim_function function, unsigned int grid_x,
                   unsigned int grid_y, unsigned int grid_z,
                   unsigned int block_x, unsigned int block_y,
                   unsigned int block_z, unsigned int shared_bytes,
                   sim_stream stream, void **params, void **extra);
int gpu_launch_cooperative_kernel(sim_function function, unsigned int grid_x,
                              unsigned int grid_y, unsigned int grid_z,
                              unsigned int block_x, unsigned int block_y,
                              unsigned int block_z, unsigned int shared_bytes,
                              sim_stream stream, void **params);

// Events.
int gpu_event_create(sim_event *event, unsigned int flags);
int gpu_event_destroy(sim_event event);
int gpu_event_elapsed_time(float *milliseconds, sim_event start, sim_event end);
int gpu_event_query(sim_event event);
int gpu_event_record(sim_event event, sim_stream stream);
int gpu_event_synchronize(sim_event event);

// Occupancy.
int gpu_occupancy_max_active_blocks_per_multiprocessor(int *blocks,
                                                sim_function function,
                                                int block_size,
                                                size_t dynamic_smem);
int gpu_occupancy_max_active_blocks_per_multiprocessor_with_flags(
    int *blocks, sim_function function, int block_size, size_t dynamic_smem,
    unsigned int flags);
int gpu_occupancy_max_potential_block_size(int *min_grid, int *block_size,
                                     sim_function function,
                                     sim_block_to_smem smem_for_block,
                                     size_t dynamic_smem, int limit);
int gpu_occupancy_max_potential_block_size_with_flags(
    int *min_grid, int *block_size, sim_function function,
    sim_block_to_smem smem_for_block, size_t dynamic_smem, int limit,
    unsigned int flags);

// IPC (not supported).
int gpu_ipc_get_mem_handle(sim_ipc_handle *handle, sim_devptr address);
int gpu_ipc_open_mem_handle(sim_devptr *address, sim_ipc_handle handle,
                       unsigned int flags);
int gpu_ipc_close_mem_handle(sim_devptr address);

// Linker (not supported).
int gpu_link_create(unsigned int num_options, int *options, void **values,
                 sim_link *link);
int gpu_link_add_data(sim_link link, int input_type, void *data, size_t bytes,
                  const char *name, unsigned int num_options, int *options,
                  void **values);
int gpu_link_add_file(sim_link link, int input_type, const char *path,
                  unsigned int num_options, int *options, void **values);
int gpu_link_complete(sim_link link, void **image, size_t *bytes);
int gpu_link_destroy(sim_link link);

// Profiler.
int gpu_profiler_start(void);
int gpu_profiler_stop(void);

// Lab helpers (section 1.3).
const char *gpgpusim_printf_take(void);
int gpgpusim_set_device_uuid(int slot, const void *bytes16);
int gpgpusim_set_visible_devices(int count, int first, int second,
                                 unsigned int links);

// Counts of each warp (patch 0022). Mode 0 is off, 1 counts the launches that
// follow, 2 also asks GPGPU-Sim's timing model for its number of requests.
// take() gives the counts since the last take() as JSON, and forgets them.
int gpgpusim_counts_mode(int mode);
const char *gpgpusim_counts_take(void);

// Launches in GPGPU-Sim's timing model, with a limit of cycles (spec 4.7).
// take() gives a JSON list of the timed launches since the last take(),
// with patch 0023's record of each, and empties it.
int gpgpusim_timing_mode(int mode, unsigned int limit);
const char *gpgpusim_timing_take(void);

#ifdef __cplusplus
}
#endif

#endif
