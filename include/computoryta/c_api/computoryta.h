/*
 * Computoryta C ABI (c_api) — 안정적인 C 인터페이스. Nova · C# · Python 등에서 FFI 로 부른다.
 *
 * 규칙
 *   - 모든 객체는 불투명 핸들이다. cpty_create_* / cpty_get_* 로 얻은 핸들은 같은 이름의 cpty_destroy_* 로 놓는다.
 *     핸들끼리는 내부 참조 계수로 서로를 살려 둔다 — 어떤 순서로 destroy 해도 안전하다
 *     (예: Buffer 를 쓰는 제출이 끝나기 전에 cpty_destroy_buffer 해도 메모리는 제출이 끝난 뒤 해제된다).
 *   - 모든 함수는 cpty_result 를 돌려준다 (CPTY_OK = 0). 실패 시 같은 스레드에서
 *     cpty_get_last_error_message 로 자세한 메시지를 얻는다.
 *   - C++ 예외는 경계를 넘지 않는다. STL 타입은 노출하지 않는다. 정수는 고정 크기다.
 *   - 입력 구조체의 첫 필드 struct_size 에 sizeof(구조체) 를 넣는다 (구조체 버전 관리). 나중 버전에서
 *     필드가 뒤에 추가되어도 옛 크기를 넘긴 호출자는 그대로 동작한다.
 *   - 문자열은 UTF-8, NUL 종료. 출력 문자열은 호출자 버퍼에 복사된다 (소유권 이전 없음).
 *   - 호출 규약: CPTY_CALL (Windows x86-64 · ARM64 · Linux · macOS 의 기본 C 규약).
 *   - 스레드 안전: 서로 다른 핸들은 여러 스레드에서 동시에 써도 된다. 같은 command list 핸들에
 *     동시에 기록하지 않는다. 나머지 (context · device · buffer · kernel · event) 는 동시 사용 가능.
 */
#ifndef COMPUTORYTA_C_API_H
#define COMPUTORYTA_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define CPTY_CALL __cdecl
#if defined(CPTY_BUILDING_LIBRARY)
#define CPTY_API __declspec(dllexport)
#else
#define CPTY_API __declspec(dllimport)
#endif
#else
#define CPTY_CALL
#if defined(CPTY_BUILDING_LIBRARY)
#define CPTY_API __attribute__((visibility("default")))
#else
#define CPTY_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ABI 버전: 호환되지 않는 변경 때만 올린다. cpty_get_abi_version() 과 비교한다. */
#define CPTY_ABI_VERSION 1u

#define CPTY_WHOLE_SIZE UINT64_MAX
#define CPTY_INFINITE UINT64_MAX

typedef int32_t cpty_result;
/* 값은 computoryta::ErrorCode 와 같다 */
#define CPTY_OK 0
#define CPTY_ERROR_INVALID_ARGUMENT 1
#define CPTY_ERROR_INVALID_HANDLE 2
#define CPTY_ERROR_OUT_OF_RANGE 3
#define CPTY_ERROR_OVERFLOW 4
#define CPTY_ERROR_UNSUPPORTED 5
#define CPTY_ERROR_NOT_FOUND 6
#define CPTY_ERROR_OUT_OF_MEMORY 7
#define CPTY_ERROR_DEVICE_LOST 8
#define CPTY_ERROR_TIMEOUT 9
#define CPTY_ERROR_INVALID_STATE 10
#define CPTY_ERROR_BACKEND 11
#define CPTY_ERROR_CYCLE_DETECTED 12
#define CPTY_ERROR_CANCELLED 13
#define CPTY_ERROR_DEPENDENCY_FAILED 14
#define CPTY_ERROR_INTERNAL 15

typedef struct cpty_context_t* cpty_context;
typedef struct cpty_device_t* cpty_device;
typedef struct cpty_buffer_t* cpty_buffer;
typedef struct cpty_kernel_t* cpty_kernel;
typedef struct cpty_command_list_t* cpty_command_list;
typedef struct cpty_event_t* cpty_event;

/* ---------------------------------------------------------------------------------------- 열거 값 */
#define CPTY_BACKEND_CPU 0u
#define CPTY_BACKEND_D3D12 1u
#define CPTY_BACKEND_VULKAN 2u
#define CPTY_BACKEND_METAL 3u

#define CPTY_BACKEND_MASK_CPU 0x1u
#define CPTY_BACKEND_MASK_D3D12 0x2u
#define CPTY_BACKEND_MASK_VULKAN 0x4u
#define CPTY_BACKEND_MASK_METAL 0x8u
#define CPTY_BACKEND_MASK_ALL 0xFu

#define CPTY_DEVICE_TYPE_UNKNOWN 0u
#define CPTY_DEVICE_TYPE_CPU 1u
#define CPTY_DEVICE_TYPE_DISCRETE_GPU 2u
#define CPTY_DEVICE_TYPE_INTEGRATED_GPU 3u
#define CPTY_DEVICE_TYPE_SOFTWARE_GPU 4u

#define CPTY_DEVICE_PREFERENCE_DEFAULT 0u
#define CPTY_DEVICE_PREFERENCE_HIGH_PERFORMANCE_GPU 1u
#define CPTY_DEVICE_PREFERENCE_LOW_POWER_GPU 2u
#define CPTY_DEVICE_PREFERENCE_CPU 3u
#define CPTY_DEVICE_PREFERENCE_SOFTWARE_GPU 4u

#define CPTY_MEMORY_DEVICE_LOCAL 0u
#define CPTY_MEMORY_UPLOAD 1u
#define CPTY_MEMORY_READBACK 2u
#define CPTY_MEMORY_SHARED 3u

#define CPTY_BUFFER_USAGE_STORAGE 0x1u
#define CPTY_BUFFER_USAGE_COPY_SRC 0x2u
#define CPTY_BUFFER_USAGE_COPY_DST 0x4u
#define CPTY_BUFFER_USAGE_INDIRECT 0x8u
#define CPTY_BUFFER_USAGE_DEFAULT 0x7u

#define CPTY_SHADER_NONE 0u
#define CPTY_SHADER_DXIL 1u
#define CPTY_SHADER_DXBC 2u
#define CPTY_SHADER_SPIRV 3u
#define CPTY_SHADER_METAL_LIBRARY 4u
#define CPTY_SHADER_HLSL 5u

#define CPTY_BUILTIN_FILL_U32 0u
#define CPTY_BUILTIN_VECTOR_ADD_F32 1u
#define CPTY_BUILTIN_VECTOR_MUL_F32 2u
#define CPTY_BUILTIN_SAXPY_F32 3u
#define CPTY_BUILTIN_MATMUL_F32 4u
#define CPTY_BUILTIN_REDUCE_SUM_F32 5u
#define CPTY_BUILTIN_CONV3X3_F32 6u

#define CPTY_EVENT_PENDING 0u
#define CPTY_EVENT_RUNNING 1u
#define CPTY_EVENT_COMPLETED 2u
#define CPTY_EVENT_FAILED 3u
#define CPTY_EVENT_CANCELLED 4u

/* cpty_context_desc.flags */
#define CPTY_CONTEXT_INCLUDE_SOFTWARE_ADAPTERS 0x1u
#define CPTY_CONTEXT_ENABLE_DEBUG_LAYER 0x2u
#define CPTY_CONTEXT_ENABLE_PROFILING 0x4u

/* cpty_device_info.capability_flags */
#define CPTY_CAP_ASYNC_EXECUTION 0x1u
#define CPTY_CAP_HOST_VISIBLE_DEVICE_MEMORY 0x2u
#define CPTY_CAP_UNIFIED_MEMORY 0x4u
#define CPTY_CAP_TIMESTAMP_QUERIES 0x8u
#define CPTY_CAP_INDIRECT_DISPATCH 0x10u
#define CPTY_CAP_CANCEL_QUEUED 0x20u
#define CPTY_CAP_CANCEL_RUNNING 0x40u
#define CPTY_CAP_FP16 0x80u
#define CPTY_CAP_FP64 0x100u
#define CPTY_CAP_INT64 0x200u
#define CPTY_CAP_WAVE_OPS 0x400u

/* ---------------------------------------------------------------------------------------- 구조체 */
typedef struct cpty_version {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} cpty_version;

typedef struct cpty_context_desc {
    uint32_t struct_size;
    uint32_t backends;            /* CPTY_BACKEND_MASK_* (CPU 는 항상 포함) */
    uint32_t flags;               /* CPTY_CONTEXT_* */
    uint32_t cpu_worker_threads;  /* UINT32_MAX = 자동 */
    void* external_d3d12_device;  /* ID3D12Device* (선택) */
} cpty_context_desc;

typedef struct cpty_backend_status {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t compiled;            /* 0 · 1 */
    uint32_t available;           /* 0 · 1 */
    uint32_t device_count;
    char reason[256];
} cpty_backend_status;

typedef struct cpty_device_info {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t type;
    uint32_t index;
    char name[256];
    char vendor[64];
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t luid;
    uint64_t dedicated_memory_bytes;
    uint64_t shared_memory_bytes;
    uint32_t compute_units;
    uint32_t capability_flags;    /* CPTY_CAP_* */
    uint32_t max_workgroup_size[3];
    uint32_t max_workgroup_invocations;
    uint32_t max_dispatch_groups[3];
    uint32_t max_bound_buffers;
    uint32_t max_constant_bytes;
    uint32_t min_buffer_alignment;
    uint64_t max_buffer_bytes;
    uint64_t timestamp_frequency_hz;
} cpty_device_info;

typedef struct cpty_buffer_desc {
    uint32_t struct_size;
    uint32_t memory;              /* CPTY_MEMORY_* */
    uint64_t size_bytes;
    uint32_t usage;               /* CPTY_BUFFER_USAGE_* */
    uint32_t alignment;           /* 0 = 기본 */
    const char* debug_name;       /* 선택 */
} cpty_buffer_desc;

typedef struct cpty_cpu_buffer {
    void* data;
    uint64_t size_bytes;
} cpty_cpu_buffer;

typedef struct cpty_cpu_kernel_args {
    const cpty_cpu_buffer* buffers;
    uint32_t buffer_count;
    uint32_t constant_bytes;
    const void* constants;
    uint32_t group_count[3];
    uint32_t workgroup_size[3];
} cpty_cpu_kernel_args;

/* [group_begin, group_end) 의 선형 그룹을 처리한다. 여러 스레드에서 동시에 불린다. */
typedef void(CPTY_CALL* cpty_cpu_kernel_fn)(const cpty_cpu_kernel_args* args, uint64_t group_begin, uint64_t group_end, void* user_data);

typedef struct cpty_kernel_desc {
    uint32_t struct_size;
    const char* name;
    uint32_t buffer_count;
    uint32_t constant_bytes;
    uint32_t workgroup_size[3];
    uint32_t shader_format;       /* CPTY_SHADER_* (GPU 구현) */
    const void* shader_code;      /* 복사된다 */
    uint64_t shader_code_size;
    const char* entry_point;      /* HLSL 만, NULL = "main" */
    cpty_cpu_kernel_fn cpu_function; /* CPU 구현 (선택) */
    void* cpu_user_data;          /* 커널이 살아 있는 동안 유효해야 한다 */
} cpty_kernel_desc;

typedef struct cpty_buffer_binding {
    cpty_buffer buffer;
    uint64_t offset;
    uint64_t size;                /* CPTY_WHOLE_SIZE = 끝까지 */
} cpty_buffer_binding;

typedef struct cpty_timings {
    uint32_t struct_size;
    uint32_t has_device_time;     /* device_ns 가 유효한가 */
    uint64_t queue_wait_ns;
    uint64_t execution_ns;
    uint64_t total_ns;
    uint64_t device_ns;
    uint64_t bytes_uploaded;
    uint64_t bytes_downloaded;
    uint64_t bytes_copied;
    uint32_t dispatch_count;
    uint32_t reserved;
} cpty_timings;

typedef void(CPTY_CALL* cpty_event_callback)(cpty_result result, void* user_data);

/* ---------------------------------------------------------------------------------------- 버전 · 오류 */
CPTY_API uint32_t CPTY_CALL cpty_get_abi_version(void);
CPTY_API void CPTY_CALL cpty_get_version(cpty_version* out);
CPTY_API const char* CPTY_CALL cpty_result_string(cpty_result result); /* 정적 문자열 */
/* 이 스레드의 마지막 오류 메시지를 buffer 에 복사 (잘리면 NUL 종료). required 는 NUL 포함 필요 크기 (선택). */
CPTY_API cpty_result CPTY_CALL cpty_get_last_error_message(char* buffer, uint32_t capacity, uint32_t* required);

/* ---------------------------------------------------------------------------------------- 컨텍스트 · 장치 */
CPTY_API uint32_t CPTY_CALL cpty_get_backend_count(void);
CPTY_API uint32_t CPTY_CALL cpty_get_compiled_backends(void); /* CPTY_BACKEND_MASK_* */
CPTY_API cpty_result CPTY_CALL cpty_create_context(const cpty_context_desc* desc, cpty_context* out_context); /* desc NULL = 기본 */
CPTY_API cpty_result CPTY_CALL cpty_destroy_context(cpty_context context);
CPTY_API cpty_result CPTY_CALL cpty_get_backend_status(cpty_context context, uint32_t backend, cpty_backend_status* out);
/* devices 가 NULL 이면 count 만. capacity 보다 많으면 capacity 개 복사하고 count 에 전체 수. */
CPTY_API cpty_result CPTY_CALL cpty_enumerate_devices(cpty_context context, cpty_device_info* devices, uint32_t capacity, uint32_t* count);
CPTY_API cpty_result CPTY_CALL cpty_get_device(cpty_context context, uint32_t index, cpty_device* out_device);
CPTY_API cpty_result CPTY_CALL cpty_select_device(cpty_context context, uint32_t preference, uint32_t allow_cpu_fallback, cpty_device* out_device);
CPTY_API cpty_result CPTY_CALL cpty_destroy_device(cpty_device device);
CPTY_API cpty_result CPTY_CALL cpty_get_device_info(cpty_device device, cpty_device_info* out);
CPTY_API cpty_result CPTY_CALL cpty_device_wait_idle(cpty_device device);

/* ---------------------------------------------------------------------------------------- Buffer */
CPTY_API cpty_result CPTY_CALL cpty_create_buffer(cpty_device device, const cpty_buffer_desc* desc, cpty_buffer* out_buffer);
CPTY_API cpty_result CPTY_CALL cpty_destroy_buffer(cpty_buffer buffer);
CPTY_API cpty_result CPTY_CALL cpty_get_buffer_size(cpty_buffer buffer, uint64_t* out_size);
/* 동기 쓰기 · 읽기: 호스트에서 보이는 Buffer 는 직접, DeviceLocal 은 장치 기본 큐로 전송하고 끝날 때까지 기다린다. */
CPTY_API cpty_result CPTY_CALL cpty_write_buffer(cpty_buffer buffer, uint64_t offset, const void* data, uint64_t size);
CPTY_API cpty_result CPTY_CALL cpty_read_buffer(cpty_buffer buffer, uint64_t offset, void* out, uint64_t size);
/* 호스트에서 보이는 Buffer (Upload · Readback · Shared · CPU 장치) 만 */
CPTY_API cpty_result CPTY_CALL cpty_map_buffer(cpty_buffer buffer, void** out_pointer);
CPTY_API cpty_result CPTY_CALL cpty_unmap_buffer(cpty_buffer buffer);

/* ---------------------------------------------------------------------------------------- 커널 */
CPTY_API cpty_result CPTY_CALL cpty_create_kernel(cpty_device device, const cpty_kernel_desc* desc, cpty_kernel* out_kernel);
CPTY_API cpty_result CPTY_CALL cpty_create_builtin_kernel(cpty_device device, uint32_t builtin, cpty_kernel* out_kernel);
CPTY_API cpty_result CPTY_CALL cpty_destroy_kernel(cpty_kernel kernel);

/* ---------------------------------------------------------------------------------------- 명령 · 제출 */
CPTY_API cpty_result CPTY_CALL cpty_create_command_list(cpty_device device, cpty_command_list* out_list);
CPTY_API cpty_result CPTY_CALL cpty_destroy_command_list(cpty_command_list list);
CPTY_API cpty_result CPTY_CALL cpty_cmd_reset(cpty_command_list list);
CPTY_API cpty_result CPTY_CALL cpty_cmd_copy_buffer(cpty_command_list list, cpty_buffer src, uint64_t src_offset, cpty_buffer dst, uint64_t dst_offset, uint64_t size);
CPTY_API cpty_result CPTY_CALL cpty_cmd_fill_buffer(cpty_command_list list, cpty_buffer dst, uint64_t offset, uint64_t size, uint32_t value);
CPTY_API cpty_result CPTY_CALL cpty_cmd_write_buffer(cpty_command_list list, cpty_buffer dst, uint64_t offset, const void* data, uint64_t size); /* data 는 즉시 복사 */
/* out 은 해당 제출의 event 가 끝날 때까지 살아 있어야 한다 */
CPTY_API cpty_result CPTY_CALL cpty_cmd_read_buffer(cpty_command_list list, cpty_buffer src, uint64_t offset, void* out, uint64_t size);
CPTY_API cpty_result CPTY_CALL cpty_cmd_dispatch(cpty_command_list list, cpty_kernel kernel, const cpty_buffer_binding* bindings, uint32_t binding_count,
    const void* constants, uint32_t constant_bytes, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z);
CPTY_API cpty_result CPTY_CALL cpty_cmd_dispatch_indirect(cpty_command_list list, cpty_kernel kernel, const cpty_buffer_binding* bindings, uint32_t binding_count,
    const void* constants, uint32_t constant_bytes, cpty_buffer args, uint64_t args_offset);
CPTY_API cpty_result CPTY_CALL cpty_cmd_barrier(cpty_command_list list);

/* 장치 기본 큐에 제출한다. waits 의 event 가 모두 끝난 뒤 시작. out_event 는 선택 (NULL 이면 받지 않음). */
CPTY_API cpty_result CPTY_CALL cpty_submit(cpty_device device, cpty_command_list list, const cpty_event* waits, uint32_t wait_count, cpty_event* out_event);

/* ---------------------------------------------------------------------------------------- Event */
/* timeout_ns: CPTY_INFINITE = 무한. 끝나면 제출 결과, 시간 초과면 CPTY_ERROR_TIMEOUT. */
CPTY_API cpty_result CPTY_CALL cpty_wait(cpty_event event, uint64_t timeout_ns);
CPTY_API cpty_result CPTY_CALL cpty_wait_all(const cpty_event* events, uint32_t count);
/* 먼저 끝난 event 의 위치를 out_index 에 */
CPTY_API cpty_result CPTY_CALL cpty_wait_any(const cpty_event* events, uint32_t count, uint32_t* out_index);
CPTY_API cpty_result CPTY_CALL cpty_event_status(cpty_event event, uint32_t* out_status);
/* 시작 전이면 취소 (CPTY_OK), 이미 시작했으면 CPTY_ERROR_INVALID_STATE, 백엔드가 지원하지 않으면 CPTY_ERROR_UNSUPPORTED */
CPTY_API cpty_result CPTY_CALL cpty_event_cancel(cpty_event event);
/* 완료 콜백 (이미 끝났으면 즉시 이 스레드에서). 콜백은 완료 스레드에서 불린다 — 오래 막지 않는다. */
CPTY_API cpty_result CPTY_CALL cpty_event_set_callback(cpty_event event, cpty_event_callback callback, void* user_data);
/* 프로파일링이 켜진 컨텍스트에서만 CPTY_OK. 그 밖 CPTY_ERROR_NOT_FOUND */
CPTY_API cpty_result CPTY_CALL cpty_event_get_timings(cpty_event event, cpty_timings* out);
CPTY_API cpty_result CPTY_CALL cpty_destroy_event(cpty_event event);

#ifdef __cplusplus
}
#endif

#endif /* COMPUTORYTA_C_API_H */
