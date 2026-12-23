// C ABI 구현 — C++ API 위의 얇은 계층. 예외는 경계를 넘지 않는다.
#include <computoryta/c_api/computoryta.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

namespace {

// 핸들 종류 검사용 표식 (잘못된 종류의 핸들 · 이미 destroy 한 핸들을 가능한 한 잡는다)
enum : u32 {
    kContextMagic = 0x43505443u, // CPTC
    kDeviceMagic = 0x43505444u,
    kBufferMagic = 0x43505442u,
    kKernelMagic = 0x4350544Bu,
    kListMagic = 0x4350544Cu,
    kEventMagic = 0x43505445u,
};

thread_local std::string t_lastError;

cpty_result fail(ErrorCode code, std::string message) {
    t_lastError = std::move(message);
    return static_cast<cpty_result>(code);
}
cpty_result fail(const ComputeError& e) { return fail(e.code, e.message); }
cpty_result result(const Status& s) {
    if (s) {
        return CPTY_OK;
    }
    return fail(s.error());
}

template <class Fn>
cpty_result guard(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return fail(ErrorCode::OutOfMemory, "out of host memory");
    } catch (const std::exception& e) {
        return fail(ErrorCode::Internal, std::string("internal exception: ") + e.what());
    } catch (...) {
        return fail(ErrorCode::Internal, "unknown internal exception");
    }
}

void copyString(char* dst, usize cap, std::string_view src) {
    if (cap == 0) {
        return;
    }
    const usize n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

// struct_size 검사: 0 이거나 알려진 첫 필드보다 작으면 거부
template <class T>
bool sizeOk(const T* p, usize minSize) {
    return p != nullptr && p->struct_size >= minSize;
}

} // namespace

struct cpty_context_t {
    u32 magic = kContextMagic;
    ComputeContext context;
};
struct cpty_device_t {
    u32 magic = kDeviceMagic;
    ComputeDevice device;
};
struct cpty_buffer_t {
    u32 magic = kBufferMagic;
    ComputeBuffer buffer;
    ComputeDevice device;
};
struct cpty_kernel_t {
    u32 magic = kKernelMagic;
    ComputeKernel kernel;
};
struct cpty_command_list_t {
    u32 magic = kListMagic;
    ComputeCommandList list;
};
struct cpty_event_t {
    u32 magic = kEventMagic;
    ComputeEvent event;
};

namespace {

template <class H>
bool valid(const H* h, u32 magic) {
    return h != nullptr && h->magic == magic;
}

#define CPTY_CHECK(h, magic, what)                                                                  \
    do {                                                                                            \
        if (!valid(h, magic)) {                                                                     \
            return fail(ErrorCode::InvalidHandle, std::string(what) + ": invalid or destroyed handle"); \
        }                                                                                           \
    } while (0)

#define CPTY_CHECK_OUT(p, what)                                                         \
    do {                                                                                \
        if ((p) == nullptr) {                                                           \
            return fail(ErrorCode::InvalidArgument, std::string(what) + ": null output pointer"); \
        }                                                                               \
    } while (0)

void fillDeviceInfo(const ComputeDeviceInfo& d, cpty_device_info* out) {
    const u32 size = out->struct_size;
    cpty_device_info full{};
    full.struct_size = size;
    full.backend = static_cast<u32>(d.backend);
    full.type = static_cast<u32>(d.type);
    full.index = d.index;
    copyString(full.name, sizeof(full.name), d.name);
    copyString(full.vendor, sizeof(full.vendor), d.vendor);
    full.vendor_id = d.vendorId;
    full.device_id = d.deviceId;
    full.luid = d.luid;
    full.dedicated_memory_bytes = d.dedicatedMemoryBytes;
    full.shared_memory_bytes = d.sharedMemoryBytes;
    full.compute_units = d.computeUnits;
    const auto& c = d.caps;
    u32 f = 0;
    f |= c.asyncExecution ? CPTY_CAP_ASYNC_EXECUTION : 0;
    f |= c.hostVisibleDeviceMemory ? CPTY_CAP_HOST_VISIBLE_DEVICE_MEMORY : 0;
    f |= c.unifiedMemory ? CPTY_CAP_UNIFIED_MEMORY : 0;
    f |= c.timestampQueries ? CPTY_CAP_TIMESTAMP_QUERIES : 0;
    f |= c.indirectDispatch ? CPTY_CAP_INDIRECT_DISPATCH : 0;
    f |= c.cancelQueued ? CPTY_CAP_CANCEL_QUEUED : 0;
    f |= c.cancelRunning ? CPTY_CAP_CANCEL_RUNNING : 0;
    f |= c.fp16 ? CPTY_CAP_FP16 : 0;
    f |= c.fp64 ? CPTY_CAP_FP64 : 0;
    f |= c.int64 ? CPTY_CAP_INT64 : 0;
    f |= c.waveOps ? CPTY_CAP_WAVE_OPS : 0;
    full.capability_flags = f;
    for (int i = 0; i < 3; ++i) {
        full.max_workgroup_size[i] = c.maxWorkgroupSize[static_cast<usize>(i)];
        full.max_dispatch_groups[i] = c.maxDispatchGroups[static_cast<usize>(i)];
    }
    full.max_workgroup_invocations = c.maxWorkgroupInvocations;
    full.max_bound_buffers = c.maxBoundBuffers;
    full.max_constant_bytes = c.maxConstantBytes;
    full.min_buffer_alignment = c.minBufferAlignment;
    full.max_buffer_bytes = c.maxBufferBytes;
    full.timestamp_frequency_hz = c.timestampFrequencyHz;
    // 호출자가 아는 크기만큼만 쓴다 (옛 구조체와 호환)
    std::memcpy(out, &full, std::min<usize>(size, sizeof(full)));
}

ComputeBufferView viewOf(const cpty_buffer_binding& b) {
    return b.buffer->buffer.view(b.offset, b.size == CPTY_WHOLE_SIZE ? ComputeBufferView::kWholeSize : b.size);
}

cpty_result bindings(const cpty_buffer_binding* in, u32 count, std::vector<ComputeBufferView>& out) {
    if (count > 0 && in == nullptr) {
        return fail(ErrorCode::InvalidArgument, "bindings is null but binding_count > 0");
    }
    out.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        if (!valid(in[i].buffer, kBufferMagic)) {
            return fail(ErrorCode::InvalidHandle, "binding " + std::to_string(i) + ": invalid buffer handle");
        }
        out.push_back(viewOf(in[i]));
    }
    return CPTY_OK;
}

bool hostVisible(const cpty_buffer_t& b) {
    return b.buffer.memory() != ComputeMemoryUsage::DeviceLocal || b.device.info().backend == ComputeBackend::Cpu;
}

std::span<const std::byte> constantSpan(const void* p, u32 n) {
    return n == 0 || p == nullptr ? std::span<const std::byte>{} : std::span(static_cast<const std::byte*>(p), n);
}

} // namespace

extern "C" {

CPTY_API uint32_t CPTY_CALL cpty_get_abi_version(void) { return CPTY_ABI_VERSION; }

CPTY_API void CPTY_CALL cpty_get_version(cpty_version* out) {
    if (out != nullptr) {
        const VersionInfo v = libraryVersion();
        out->major = v.major;
        out->minor = v.minor;
        out->patch = v.patch;
    }
}

CPTY_API const char* CPTY_CALL cpty_result_string(cpty_result r) {
    if (r < 0 || r > CPTY_ERROR_INTERNAL) {
        return "UnknownResult";
    }
    // toString 은 정적 문자열 리터럴을 가리키는 string_view (NUL 종료)
    return toString(static_cast<ErrorCode>(r)).data();
}

CPTY_API cpty_result CPTY_CALL cpty_get_last_error_message(char* buffer, uint32_t capacity, uint32_t* required) {
    if (required != nullptr) {
        *required = static_cast<u32>(t_lastError.size() + 1);
    }
    if (buffer != nullptr) {
        copyString(buffer, capacity, t_lastError);
    }
    return CPTY_OK;
}

CPTY_API uint32_t CPTY_CALL cpty_get_backend_count(void) { return kComputeBackendCount; }
CPTY_API uint32_t CPTY_CALL cpty_get_compiled_backends(void) { return static_cast<u32>(ComputeContext::compiledBackends()); }

CPTY_API cpty_result CPTY_CALL cpty_create_context(const cpty_context_desc* desc, cpty_context* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK_OUT(out, "cpty_create_context");
        *out = nullptr;
        ComputeContextDesc d;
        if (desc != nullptr) {
            if (!sizeOk(desc, offsetof(cpty_context_desc, external_d3d12_device))) {
                return fail(ErrorCode::InvalidArgument, "cpty_create_context: desc->struct_size too small");
            }
            d.backends = static_cast<BackendMask>(desc->backends) | BackendMask::Cpu;
            d.includeSoftwareAdapters = (desc->flags & CPTY_CONTEXT_INCLUDE_SOFTWARE_ADAPTERS) != 0;
            d.enableDebugLayer = (desc->flags & CPTY_CONTEXT_ENABLE_DEBUG_LAYER) != 0;
            d.enableProfiling = (desc->flags & CPTY_CONTEXT_ENABLE_PROFILING) != 0;
            d.cpuWorkerThreads = desc->cpu_worker_threads == 0 ? ~u32{0} : desc->cpu_worker_threads;
            if (desc->struct_size >= sizeof(cpty_context_desc)) {
                d.externalD3D12Device = desc->external_d3d12_device;
            }
        }
        auto ctx = ComputeContext::create(d);
        if (!ctx) {
            return fail(ctx.error());
        }
        *out = new cpty_context_t{kContextMagic, std::move(*ctx)};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_context(cpty_context c) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(c, kContextMagic, "cpty_destroy_context");
        c->magic = 0;
        delete c;
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_get_backend_status(cpty_context c, uint32_t backend, cpty_backend_status* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(c, kContextMagic, "cpty_get_backend_status");
        if (!sizeOk(out, sizeof(cpty_backend_status))) {
            return fail(ErrorCode::InvalidArgument, "cpty_get_backend_status: out is null or struct_size too small");
        }
        for (const BackendStatus& s : c->context.backendStatus()) {
            if (static_cast<u32>(s.backend) == backend) {
                out->backend = backend;
                out->compiled = s.compiled ? 1 : 0;
                out->available = s.available ? 1 : 0;
                out->device_count = s.deviceCount;
                copyString(out->reason, sizeof(out->reason), s.reason);
                return CPTY_OK;
            }
        }
        return fail(ErrorCode::InvalidArgument, "cpty_get_backend_status: unknown backend " + std::to_string(backend));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_enumerate_devices(cpty_context c, cpty_device_info* devices, uint32_t capacity, uint32_t* count) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(c, kContextMagic, "cpty_enumerate_devices");
        CPTY_CHECK_OUT(count, "cpty_enumerate_devices");
        const auto list = c->context.devices();
        *count = static_cast<u32>(list.size());
        if (devices == nullptr) {
            return CPTY_OK;
        }
        const u32 n = std::min<u32>(capacity, static_cast<u32>(list.size()));
        for (u32 i = 0; i < n; ++i) {
            if (devices[i].struct_size < offsetof(cpty_device_info, name)) {
                return fail(ErrorCode::InvalidArgument, "cpty_enumerate_devices: devices[i].struct_size must be set");
            }
            fillDeviceInfo(list[i], &devices[i]);
        }
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_get_device(cpty_context c, uint32_t index, cpty_device* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(c, kContextMagic, "cpty_get_device");
        CPTY_CHECK_OUT(out, "cpty_get_device");
        *out = nullptr;
        auto d = c->context.device(index);
        if (!d) {
            return fail(d.error());
        }
        *out = new cpty_device_t{kDeviceMagic, std::move(*d)};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_select_device(cpty_context c, uint32_t preference, uint32_t allowCpuFallback, cpty_device* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(c, kContextMagic, "cpty_select_device");
        CPTY_CHECK_OUT(out, "cpty_select_device");
        *out = nullptr;
        if (preference > CPTY_DEVICE_PREFERENCE_SOFTWARE_GPU) {
            return fail(ErrorCode::InvalidArgument, "cpty_select_device: unknown preference");
        }
        DeviceSelector s;
        s.preference = static_cast<DevicePreference>(preference);
        s.allowCpuFallback = allowCpuFallback != 0;
        auto d = c->context.selectDevice(s);
        if (!d) {
            return fail(d.error());
        }
        *out = new cpty_device_t{kDeviceMagic, std::move(*d)};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_device(cpty_device d) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_destroy_device");
        d->magic = 0;
        delete d;
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_get_device_info(cpty_device d, cpty_device_info* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_get_device_info");
        if (!sizeOk(out, offsetof(cpty_device_info, name))) {
            return fail(ErrorCode::InvalidArgument, "cpty_get_device_info: out is null or struct_size not set");
        }
        fillDeviceInfo(d->device.info(), out);
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_device_wait_idle(cpty_device d) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_device_wait_idle");
        return result(d->device.waitIdle());
    });
}

// ------------------------------------------------------------------------------------------------ Buffer
CPTY_API cpty_result CPTY_CALL cpty_create_buffer(cpty_device d, const cpty_buffer_desc* desc, cpty_buffer* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_create_buffer");
        CPTY_CHECK_OUT(out, "cpty_create_buffer");
        *out = nullptr;
        if (!sizeOk(desc, offsetof(cpty_buffer_desc, debug_name))) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_buffer: desc is null or struct_size too small");
        }
        if (desc->memory > CPTY_MEMORY_SHARED) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_buffer: unknown memory type");
        }
        ComputeBufferDesc bd;
        bd.sizeBytes = desc->size_bytes;
        bd.memory = static_cast<ComputeMemoryUsage>(desc->memory);
        bd.usage = static_cast<ComputeBufferUsage>(desc->usage);
        bd.alignment = desc->alignment;
        if (desc->struct_size >= sizeof(cpty_buffer_desc) && desc->debug_name != nullptr) {
            bd.debugName = desc->debug_name;
        }
        auto b = d->device.createBuffer(bd);
        if (!b) {
            return fail(b.error());
        }
        *out = new cpty_buffer_t{kBufferMagic, std::move(*b), d->device};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_buffer(cpty_buffer b) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_destroy_buffer");
        b->magic = 0;
        delete b;
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_get_buffer_size(cpty_buffer b, uint64_t* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_get_buffer_size");
        CPTY_CHECK_OUT(out, "cpty_get_buffer_size");
        *out = b->buffer.size();
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_write_buffer(cpty_buffer b, uint64_t offset, const void* data, uint64_t size) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_write_buffer");
        if (size > 0 && data == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_write_buffer: data is null");
        }
        const auto bytes = std::span(static_cast<const std::byte*>(data), static_cast<usize>(size));
        if (hostVisible(*b)) {
            return result(b->buffer.write(offset, bytes));
        }
        ComputeCommandList cl = b->device.createCommandList();
        Status s = cl.writeBuffer(b->buffer, offset, bytes);
        if (!s) {
            return fail(s.error());
        }
        return result(b->device.defaultQueue().submitAndWait(cl));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_read_buffer(cpty_buffer b, uint64_t offset, void* out, uint64_t size) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_read_buffer");
        if (size > 0 && out == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_read_buffer: out is null");
        }
        const auto bytes = std::span(static_cast<std::byte*>(out), static_cast<usize>(size));
        if (hostVisible(*b)) {
            return result(b->buffer.read(offset, bytes));
        }
        ComputeCommandList cl = b->device.createCommandList();
        Status s = cl.readBuffer(b->buffer, offset, bytes);
        if (!s) {
            return fail(s.error());
        }
        return result(b->device.defaultQueue().submitAndWait(cl));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_map_buffer(cpty_buffer b, void** out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_map_buffer");
        CPTY_CHECK_OUT(out, "cpty_map_buffer");
        *out = nullptr;
        auto m = b->buffer.map();
        if (!m) {
            return fail(m.error());
        }
        *out = m->data();
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_unmap_buffer(cpty_buffer b) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(b, kBufferMagic, "cpty_unmap_buffer");
        return result(b->buffer.unmap());
    });
}

// ------------------------------------------------------------------------------------------------ 커널
CPTY_API cpty_result CPTY_CALL cpty_create_kernel(cpty_device d, const cpty_kernel_desc* desc, cpty_kernel* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_create_kernel");
        CPTY_CHECK_OUT(out, "cpty_create_kernel");
        *out = nullptr;
        if (!sizeOk(desc, sizeof(cpty_kernel_desc))) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_kernel: desc is null or struct_size too small");
        }
        if (desc->shader_format > CPTY_SHADER_HLSL) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_kernel: unknown shader format");
        }
        if (desc->shader_code_size > 0 && desc->shader_code == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_kernel: shader_code is null");
        }
        ComputeKernelDesc kd;
        kd.name = desc->name != nullptr ? desc->name : "";
        kd.bufferCount = desc->buffer_count;
        kd.constantBytes = desc->constant_bytes;
        kd.workgroupSize = {desc->workgroup_size[0], desc->workgroup_size[1], desc->workgroup_size[2]};
        kd.shaderFormat = static_cast<ShaderFormat>(desc->shader_format);
        if (desc->shader_code_size > 0) {
            kd.shaderCode = std::span(static_cast<const std::byte*>(desc->shader_code), static_cast<usize>(desc->shader_code_size));
        }
        if (desc->entry_point != nullptr) {
            kd.entryPoint = desc->entry_point;
        }
        if (desc->cpu_function != nullptr) {
            kd.cpuFunction = [fn = desc->cpu_function, user = desc->cpu_user_data](const CpuKernelArgs& a, u64 g0, u64 g1) {
                std::array<cpty_cpu_buffer, 32> local{};
                std::vector<cpty_cpu_buffer> heap;
                cpty_cpu_buffer* bufs = local.data();
                if (a.buffers.size() > local.size()) {
                    heap.resize(a.buffers.size());
                    bufs = heap.data();
                }
                for (usize i = 0; i < a.buffers.size(); ++i) {
                    bufs[i] = {a.buffers[i].data, a.buffers[i].sizeBytes};
                }
                cpty_cpu_kernel_args ca{};
                ca.buffers = bufs;
                ca.buffer_count = static_cast<u32>(a.buffers.size());
                ca.constant_bytes = static_cast<u32>(a.constants.size());
                ca.constants = a.constants.data();
                for (usize i = 0; i < 3; ++i) {
                    ca.group_count[i] = a.groupCount[i];
                    ca.workgroup_size[i] = a.workgroupSize[i];
                }
                fn(&ca, g0, g1, user);
            };
        }
        auto k = d->device.createKernel(kd);
        if (!k) {
            return fail(k.error());
        }
        *out = new cpty_kernel_t{kKernelMagic, std::move(*k)};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_create_builtin_kernel(cpty_device d, uint32_t builtin, cpty_kernel* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_create_builtin_kernel");
        CPTY_CHECK_OUT(out, "cpty_create_builtin_kernel");
        *out = nullptr;
        if (builtin >= kBuiltinKernelCount) {
            return fail(ErrorCode::InvalidArgument, "cpty_create_builtin_kernel: unknown built-in kernel");
        }
        auto k = d->device.createBuiltinKernel(static_cast<BuiltinKernel>(builtin));
        if (!k) {
            return fail(k.error());
        }
        *out = new cpty_kernel_t{kKernelMagic, std::move(*k)};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_kernel(cpty_kernel k) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(k, kKernelMagic, "cpty_destroy_kernel");
        k->magic = 0;
        delete k;
        return CPTY_OK;
    });
}

// ------------------------------------------------------------------------------------------------ 명령
CPTY_API cpty_result CPTY_CALL cpty_create_command_list(cpty_device d, cpty_command_list* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_create_command_list");
        CPTY_CHECK_OUT(out, "cpty_create_command_list");
        *out = new cpty_command_list_t{kListMagic, d->device.createCommandList()};
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_command_list(cpty_command_list l) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_destroy_command_list");
        l->magic = 0;
        delete l;
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_reset(cpty_command_list l) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_reset");
        l->list.reset();
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_copy_buffer(cpty_command_list l, cpty_buffer src, uint64_t srcOffset, cpty_buffer dst, uint64_t dstOffset, uint64_t size) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_copy_buffer");
        CPTY_CHECK(src, kBufferMagic, "cpty_cmd_copy_buffer (src)");
        CPTY_CHECK(dst, kBufferMagic, "cpty_cmd_copy_buffer (dst)");
        return result(l->list.copyBuffer(src->buffer, srcOffset, dst->buffer, dstOffset, size));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_fill_buffer(cpty_command_list l, cpty_buffer dst, uint64_t offset, uint64_t size, uint32_t value) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_fill_buffer");
        CPTY_CHECK(dst, kBufferMagic, "cpty_cmd_fill_buffer");
        return result(l->list.fillBuffer(dst->buffer.view(offset, size == CPTY_WHOLE_SIZE ? ComputeBufferView::kWholeSize : size), value));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_write_buffer(cpty_command_list l, cpty_buffer dst, uint64_t offset, const void* data, uint64_t size) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_write_buffer");
        CPTY_CHECK(dst, kBufferMagic, "cpty_cmd_write_buffer");
        if (size > 0 && data == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_cmd_write_buffer: data is null");
        }
        return result(l->list.writeBuffer(dst->buffer, offset, std::span(static_cast<const std::byte*>(data), static_cast<usize>(size))));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_read_buffer(cpty_command_list l, cpty_buffer src, uint64_t offset, void* out, uint64_t size) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_read_buffer");
        CPTY_CHECK(src, kBufferMagic, "cpty_cmd_read_buffer");
        if (size > 0 && out == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_cmd_read_buffer: out is null");
        }
        return result(l->list.readBuffer(src->buffer, offset, std::span(static_cast<std::byte*>(out), static_cast<usize>(size))));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_dispatch(cpty_command_list l, cpty_kernel k, const cpty_buffer_binding* b, uint32_t count, const void* constants,
    uint32_t constantBytes, uint32_t x, uint32_t y, uint32_t z) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_dispatch");
        CPTY_CHECK(k, kKernelMagic, "cpty_cmd_dispatch (kernel)");
        std::vector<ComputeBufferView> views;
        if (const cpty_result r = bindings(b, count, views); r != CPTY_OK) {
            return r;
        }
        return result(l->list.dispatch(k->kernel, views, constantSpan(constants, constantBytes), DispatchSize{x, y, z}));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_dispatch_indirect(cpty_command_list l, cpty_kernel k, const cpty_buffer_binding* b, uint32_t count, const void* constants,
    uint32_t constantBytes, cpty_buffer args, uint64_t argsOffset) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_dispatch_indirect");
        CPTY_CHECK(k, kKernelMagic, "cpty_cmd_dispatch_indirect (kernel)");
        CPTY_CHECK(args, kBufferMagic, "cpty_cmd_dispatch_indirect (args)");
        std::vector<ComputeBufferView> views;
        if (const cpty_result r = bindings(b, count, views); r != CPTY_OK) {
            return r;
        }
        return result(l->list.dispatchIndirect(k->kernel, views, constantSpan(constants, constantBytes), args->buffer.view(argsOffset, 12)));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_cmd_barrier(cpty_command_list l) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(l, kListMagic, "cpty_cmd_barrier");
        return result(l->list.barrier());
    });
}

CPTY_API cpty_result CPTY_CALL cpty_submit(cpty_device d, cpty_command_list l, const cpty_event* waits, uint32_t waitCount, cpty_event* outEvent) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(d, kDeviceMagic, "cpty_submit");
        CPTY_CHECK(l, kListMagic, "cpty_submit (list)");
        if (outEvent != nullptr) {
            *outEvent = nullptr;
        }
        if (waitCount > 0 && waits == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_submit: waits is null but wait_count > 0");
        }
        SubmitInfo info;
        for (u32 i = 0; i < waitCount; ++i) {
            CPTY_CHECK(waits[i], kEventMagic, "cpty_submit (wait event)");
            info.waitEvents.push_back(waits[i]->event);
        }
        // 핸들을 먼저 만든다 — 제출 뒤 할당 실패로 event 를 잃지 않게
        auto* handle = outEvent != nullptr ? new cpty_event_t{} : nullptr;
        ComputeEvent ev = d->device.defaultQueue().submit(l->list, info);
        if (handle != nullptr) {
            handle->event = ev;
            *outEvent = handle;
        }
        // 기록 · 검증 단계의 즉시 실패는 여기서 보고한다 (실행 실패는 cpty_wait 가 보고)
        if (ev.poll() == EventStatus::Failed) {
            return result(ev.wait());
        }
        return CPTY_OK;
    });
}

// ------------------------------------------------------------------------------------------------ Event
CPTY_API cpty_result CPTY_CALL cpty_wait(cpty_event e, uint64_t timeoutNs) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_wait");
        if (timeoutNs == CPTY_INFINITE) {
            return result(e->event.wait());
        }
        const auto capped = std::min<u64>(timeoutNs, static_cast<u64>(std::chrono::nanoseconds::max().count()));
        return result(e->event.waitFor(std::chrono::nanoseconds(static_cast<i64>(capped))));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_wait_all(const cpty_event* events, uint32_t count) {
    return guard([&]() -> cpty_result {
        if (count > 0 && events == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_wait_all: events is null");
        }
        std::vector<ComputeEvent> list;
        for (u32 i = 0; i < count; ++i) {
            CPTY_CHECK(events[i], kEventMagic, "cpty_wait_all");
            list.push_back(events[i]->event);
        }
        return result(waitAll(list));
    });
}

CPTY_API cpty_result CPTY_CALL cpty_wait_any(const cpty_event* events, uint32_t count, uint32_t* outIndex) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK_OUT(outIndex, "cpty_wait_any");
        if (count > 0 && events == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_wait_any: events is null");
        }
        std::vector<ComputeEvent> list;
        for (u32 i = 0; i < count; ++i) {
            CPTY_CHECK(events[i], kEventMagic, "cpty_wait_any");
            list.push_back(events[i]->event);
        }
        auto r = waitAny(list);
        if (!r) {
            return fail(r.error());
        }
        *outIndex = static_cast<u32>(*r);
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_event_status(cpty_event e, uint32_t* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_event_status");
        CPTY_CHECK_OUT(out, "cpty_event_status");
        *out = static_cast<u32>(e->event.poll());
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_event_cancel(cpty_event e) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_event_cancel");
        return result(e->event.cancel());
    });
}

CPTY_API cpty_result CPTY_CALL cpty_event_set_callback(cpty_event e, cpty_event_callback cb, void* user) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_event_set_callback");
        if (cb == nullptr) {
            return fail(ErrorCode::InvalidArgument, "cpty_event_set_callback: callback is null");
        }
        e->event.onComplete([cb, user](const Status& s) noexcept { cb(s ? CPTY_OK : static_cast<cpty_result>(s.error().code), user); });
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_event_get_timings(cpty_event e, cpty_timings* out) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_event_get_timings");
        if (!sizeOk(out, sizeof(cpty_timings))) {
            return fail(ErrorCode::InvalidArgument, "cpty_event_get_timings: out is null or struct_size too small");
        }
        auto t = e->event.timings();
        if (!t) {
            return fail(ErrorCode::NotFound, "cpty_event_get_timings: no timings (profiling disabled or event not finished)");
        }
        out->has_device_time = t->deviceNs ? 1 : 0;
        out->queue_wait_ns = t->queueWaitNs;
        out->execution_ns = t->executionNs;
        out->total_ns = t->totalNs;
        out->device_ns = t->deviceNs.value_or(0);
        out->bytes_uploaded = t->bytesUploaded;
        out->bytes_downloaded = t->bytesDownloaded;
        out->bytes_copied = t->bytesCopied;
        out->dispatch_count = t->dispatchCount;
        out->reserved = 0;
        return CPTY_OK;
    });
}

CPTY_API cpty_result CPTY_CALL cpty_destroy_event(cpty_event e) {
    return guard([&]() -> cpty_result {
        CPTY_CHECK(e, kEventMagic, "cpty_destroy_event");
        e->magic = 0;
        delete e;
        return CPTY_OK;
    });
}

} // extern "C"
