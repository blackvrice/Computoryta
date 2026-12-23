// Direct3D 12 Compute 백엔드.
//
// 장치      DXGI 어댑터 열거 (선택: WARP) · 외부 ID3D12Device 채택 (Graphoryta 상호운용)
// Buffer    DeviceLocal = DEFAULT 힙 (UAV) · Upload = UPLOAD 힙 · Readback = READBACK 힙
//           Shared = CUSTOM 힙 (WRITE_BACK · L0) — CacheCoherentUMA 장치에서만
// 커널      커널마다 루트 시그니처: [b0 루트 상수 (constantBytes/4)] + 루트 UAV u0..u(n-1)
//           DXIL · DXBC 바이트코드 → PSO. HLSL 은 선택 기능 (d3dcompiler_47 동적 로드, cs_5_1)
// 큐        COMPUTE 명령 큐 + 펜스. 제출 스레드가 명령 목록을 기록 · 실행하고, 완료 스레드가 펜스를
//           기다려 읽기 결과를 복사 · 시간을 계산 · Event 를 끝낸다.
// 배리어    명령마다 자원 상태를 추적해 전이 · UAV 배리어를 자동으로 넣고, 명령 목록 끝에서 모든
//           자원을 COMMON 으로 되돌린다 (제출 사이에 상태가 이어지지 않는다).
#include <windows.h>

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <unordered_map>

#include "../../core/Internal.hpp"
#include "D3D12Shaders.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {
namespace {

using Microsoft::WRL::ComPtr;

constexpr u32 kMaxBoundBuffers = 16;
constexpr u32 kMaxConstantBytes = 128;
constexpr u32 kRootSignatureDwords = 64;
constexpr u64 kMaxInFlight = 64;                     // 큐당 동시에 GPU 에 있는 제출 수 (타임스탬프 슬롯 수)
constexpr u64 kFillBlockBytes = u64{4} << 20;        // fill 패턴 블록
constexpr u64 kStagingMinBytes = u64{64} << 10;
constexpr u64 kStagingPoolCapBytes = u64{128} << 20;

[[nodiscard]] std::string narrow(const wchar_t* w) {
    if (w == nullptr || *w == 0) {
        return {};
    }
    const int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) {
        return {};
    }
    std::string s(static_cast<usize>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), len, nullptr, nullptr);
    return s;
}

[[nodiscard]] bool isDeviceLostHr(HRESULT hr) noexcept {
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DEVICE_HUNG ||
           hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR;
}

[[nodiscard]] ComputeError hrError(std::string_view what, HRESULT hr) {
    ErrorCode code = ErrorCode::BackendError;
    if (hr == E_OUTOFMEMORY) {
        code = ErrorCode::OutOfMemory;
    } else if (isDeviceLostHr(hr)) {
        code = ErrorCode::DeviceLost;
    }
    return ComputeError{code, std::format("D3D12: {} failed (HRESULT 0x{:08X})", what, static_cast<u32>(hr))};
}

[[nodiscard]] std::string_view vendorName(u32 id) noexcept {
    switch (id) {
    case 0x10DE: return "NVIDIA";
    case 0x1002:
    case 0x1022: return "AMD";
    case 0x8086: return "Intel";
    case 0x1414: return "Microsoft";
    case 0x5143: return "Qualcomm";
    case 0x106B: return "Apple";
    default: return "";
    }
}

[[nodiscard]] u64 luidToU64(LUID l) noexcept { return (static_cast<u64>(static_cast<u32>(l.HighPart)) << 32) | l.LowPart; }
[[nodiscard]] LUID u64ToLuid(u64 v) noexcept {
    LUID l;
    l.LowPart = static_cast<DWORD>(v & 0xFFFFFFFFu);
    l.HighPart = static_cast<LONG>(static_cast<u32>(v >> 32));
    return l;
}

[[nodiscard]] constexpr u64 alignUp(u64 v, u64 a) noexcept { return (v + a - 1) & ~(a - 1); }

D3D12_HEAP_PROPERTIES heapProps(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES p{};
    p.Type = type;
    p.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    p.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    p.CreationNodeMask = 1;
    p.VisibleNodeMask = 1;
    return p;
}

D3D12_RESOURCE_DESC bufferDesc(u64 size, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Alignment = 0;
    d.Width = std::max<u64>(size, 4);
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = flags;
    return d;
}

// ---------------------------------------------------------------------------------------------- 런타임 HLSL 컴파일 (선택)
#if COMPUTORYTA_RUNTIME_SHADER_COMPILER
struct RuntimeCompiler {
    HMODULE module = nullptr;
    pD3DCompile compile = nullptr;
    std::string error;

    static RuntimeCompiler& get() {
        static RuntimeCompiler c = [] {
            RuntimeCompiler r;
            r.module = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (r.module == nullptr) {
                r.error = "d3dcompiler_47.dll could not be loaded from System32";
                return r;
            }
            r.compile = reinterpret_cast<pD3DCompile>(reinterpret_cast<void*>(GetProcAddress(r.module, "D3DCompile")));
            if (r.compile == nullptr) {
                r.error = "D3DCompile not found in d3dcompiler_47.dll";
            }
            return r;
        }();
        return c;
    }
};
#endif

// ---------------------------------------------------------------------------------------------- 장치 · Buffer · 커널
struct D3D12Queue;

// 루트 시그니처 + PSO (같은 바이트코드 · 바인딩 배치면 커널끼리 공유 — 커널 캐시)
struct Pipeline {
    ComPtr<ID3D12RootSignature> rootSignature;
    ComPtr<ID3D12PipelineState> pso;
    std::vector<std::byte> code;
    u32 bufferCount = 0;
    u32 constantDwords = 0;
};

struct D3D12Device final : DeviceCore {
    ComPtr<ID3D12Device> device;
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12CommandSignature> dispatchSignature;
    bool external = false;

    std::mutex pipelineMutex;
    std::unordered_map<u64, std::vector<std::weak_ptr<Pipeline>>> pipelineCache;

    mutable std::mutex nativeMutex;
    std::weak_ptr<D3D12Queue> firstQueue;

    ComputeResult<std::shared_ptr<BufferImpl>> createBuffer(const ComputeBufferDesc& desc) override;
    ComputeResult<std::shared_ptr<KernelImpl>> createKernel(const ComputeKernelDesc& desc) override;
    ComputeResult<std::shared_ptr<KernelImpl>> createBuiltinKernel(BuiltinKernel kernel) override;
    ComputeResult<std::shared_ptr<QueueImpl>> createQueue() override;
    bool isLost() const noexcept override { return device->GetDeviceRemovedReason() != S_OK; }
    NativeHandles nativeHandles() const noexcept override;
    void queryMemoryBudget(DeviceMemoryStats& s) const override {
        ComPtr<IDXGIAdapter3> a3;
        if (SUCCEEDED(adapter.As(&a3))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO local{};
            // LOCAL 세그먼트: 전용 메모리 (UMA 장치에서는 시스템 메모리 중 GPU 예산)
            if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) {
                s.budgetBytes = local.Budget;
                s.osUsageBytes = local.CurrentUsage;
            }
        }
    }

    ComputeResult<std::shared_ptr<Pipeline>> pipelineFor(std::span<const std::byte> code, u32 uavCount, u32 constantDwords);
};

struct D3D12Buffer final : BufferImpl {
    ComPtr<ID3D12Resource> resource;
    std::byte* mapped = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS gpuVa = 0;
    bool tracked = false; // 상태 전이 대상 (DEFAULT · CUSTOM 힙). UPLOAD · READBACK 힙은 상태가 고정

    using BufferImpl::BufferImpl;
    ~D3D12Buffer() override {
        if (mapped != nullptr) {
            resource->Unmap(0, nullptr);
        }
        device->trackFree(desc.sizeBytes);
    }
    std::byte* hostPointer() noexcept override { return mapped; }
    NativeBufferHandle native() noexcept override { return {ComputeBackend::D3D12, resource.Get(), 0, desc.sizeBytes}; }
};

struct D3D12Kernel final : KernelImpl {
    std::shared_ptr<Pipeline> pipeline;
    using KernelImpl::KernelImpl;
};

[[nodiscard]] u64 fnv1a(std::span<const std::byte> data, u64 seed) noexcept {
    u64 h = 1469598103934665603ull ^ seed;
    for (std::byte b : data) {
        h ^= static_cast<u8>(b);
        h *= 1099511628211ull;
    }
    return h;
}

ComputeResult<std::shared_ptr<Pipeline>> D3D12Device::pipelineFor(std::span<const std::byte> code, u32 uavCount, u32 constantDwords) {
    const u64 key = fnv1a(code, (u64{uavCount} << 32) | constantDwords);
    std::lock_guard lock(pipelineMutex);
    auto& bucket = pipelineCache[key];
    std::erase_if(bucket, [](const std::weak_ptr<Pipeline>& w) { return w.expired(); });
    for (const auto& w : bucket) {
        if (auto p = w.lock(); p && p->bufferCount == uavCount && p->constantDwords == constantDwords && p->code.size() == code.size() &&
                                std::equal(code.begin(), code.end(), p->code.begin())) {
            return p;
        }
    }

    std::vector<D3D12_ROOT_PARAMETER> params;
    if (constantDwords > 0) {
        D3D12_ROOT_PARAMETER p{};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants.ShaderRegister = 0;
        p.Constants.RegisterSpace = 0;
        p.Constants.Num32BitValues = constantDwords;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params.push_back(p);
    }
    for (u32 i = 0; i < uavCount; ++i) {
        D3D12_ROOT_PARAMETER p{};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p.Descriptor.ShaderRegister = i;
        p.Descriptor.RegisterSpace = 0;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params.push_back(p);
    }
    D3D12_ROOT_SIGNATURE_DESC rs{};
    rs.NumParameters = static_cast<UINT>(params.size());
    rs.pParameters = params.empty() ? nullptr : params.data();
    rs.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err);
    if (FAILED(hr)) {
        std::string msg = err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : "";
        return makeError(ErrorCode::BackendError, std::format("D3D12: root signature serialization failed: {}", msg));
    }
    auto p = std::make_shared<Pipeline>();
    hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&p->rootSignature));
    if (FAILED(hr)) {
        return std::unexpected(hrError("CreateRootSignature", hr));
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = p->rootSignature.Get();
    pd.CS.pShaderBytecode = code.data();
    pd.CS.BytecodeLength = code.size();
    hr = device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p->pso));
    if (FAILED(hr)) {
        if (hr == E_INVALIDARG) {
            return makeError(ErrorCode::InvalidArgument,
                std::format("D3D12: CreateComputePipelineState rejected the shader (HRESULT 0x{:08X}) — bytecode invalid or unsigned, or the shader "
                            "uses registers outside the layout (u0..u{} + b0[{} dwords])",
                    static_cast<u32>(hr), uavCount == 0 ? 0 : uavCount - 1, constantDwords));
        }
        return std::unexpected(hrError("CreateComputePipelineState", hr));
    }
    p->code.assign(code.begin(), code.end());
    p->bufferCount = uavCount;
    p->constantDwords = constantDwords;
    bucket.push_back(p);
    return p;
}

ComputeResult<std::shared_ptr<BufferImpl>> D3D12Device::createBuffer(const ComputeBufferDesc& desc) {
    D3D12_HEAP_PROPERTIES hp{};
    D3D12_RESOURCE_STATES initial = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
    bool map = false;
    bool tracked = false;
    switch (desc.memory) {
    case ComputeMemoryUsage::DeviceLocal:
        hp = heapProps(D3D12_HEAP_TYPE_DEFAULT);
        flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        tracked = true;
        break;
    case ComputeMemoryUsage::Upload:
        hp = heapProps(D3D12_HEAP_TYPE_UPLOAD);
        initial = D3D12_RESOURCE_STATE_GENERIC_READ;
        map = true;
        break;
    case ComputeMemoryUsage::Readback:
        hp = heapProps(D3D12_HEAP_TYPE_READBACK);
        initial = D3D12_RESOURCE_STATE_COPY_DEST;
        map = true;
        break;
    case ComputeMemoryUsage::Shared:
        hp = heapProps(D3D12_HEAP_TYPE_CUSTOM);
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        map = true;
        tracked = true;
        break;
    }
    auto b = std::make_shared<D3D12Buffer>(shared_from_this(), desc);
    const D3D12_RESOURCE_DESC rd = bufferDesc(desc.sizeBytes, flags);
    HRESULT hr = device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial, nullptr, IID_PPV_ARGS(&b->resource));
    if (FAILED(hr)) {
        // 소멸자의 trackFree 와 짝을 맞춘다
        trackAlloc(desc.sizeBytes);
        return std::unexpected(hrError(std::format("CreateCommittedResource ({} bytes)", desc.sizeBytes), hr));
    }
    trackAlloc(desc.sizeBytes);
    if (!desc.debugName.empty()) {
        std::wstring w(desc.debugName.begin(), desc.debugName.end());
        b->resource->SetName(w.c_str());
    }
    if (map) {
        D3D12_RANGE none{0, 0};
        void* p = nullptr;
        hr = b->resource->Map(0, desc.memory == ComputeMemoryUsage::Readback ? nullptr : &none, &p);
        if (FAILED(hr)) {
            return std::unexpected(hrError("ID3D12Resource::Map", hr));
        }
        b->mapped = static_cast<std::byte*>(p);
    }
    b->gpuVa = b->resource->GetGPUVirtualAddress();
    b->tracked = tracked;
    return std::shared_ptr<BufferImpl>(std::move(b));
}

ComputeResult<std::shared_ptr<KernelImpl>> D3D12Device::createKernel(const ComputeKernelDesc& desc) {
    if (desc.bufferCount > kMaxBoundBuffers || desc.constantBytes > kMaxConstantBytes) {
        return makeError(ErrorCode::InvalidArgument, std::format("createKernel: D3D12 supports at most {} buffers and {} constant bytes", kMaxBoundBuffers, kMaxConstantBytes));
    }
    if (desc.constantBytes % 4 != 0) {
        return makeError(ErrorCode::InvalidArgument, "createKernel: constantBytes must be a multiple of 4");
    }
    const u32 constantDwords = desc.constantBytes / 4;
    if (constantDwords + 2 * desc.bufferCount > kRootSignatureDwords) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("createKernel: root signature budget exceeded ({} constant dwords + 2 x {} buffers > {})", constantDwords, desc.bufferCount, kRootSignatureDwords));
    }
    std::span<const std::byte> code = desc.shaderCode;
    ShaderFormat format = desc.shaderFormat;
    std::vector<std::byte> compiled;
    switch (desc.shaderFormat) {
    case ShaderFormat::Dxil:
    case ShaderFormat::Dxbc:
        if (code.empty()) {
            return makeError(ErrorCode::InvalidArgument, std::format("createKernel: '{}' has an empty shader bytecode", desc.name));
        }
        break;
    case ShaderFormat::Hlsl: {
#if COMPUTORYTA_RUNTIME_SHADER_COMPILER
        auto& rc = RuntimeCompiler::get();
        if (rc.compile == nullptr) {
            return makeError(ErrorCode::Unsupported, std::format("createKernel: runtime HLSL compilation unavailable: {}", rc.error));
        }
        ComPtr<ID3DBlob> out;
        ComPtr<ID3DBlob> err;
        const HRESULT hr = rc.compile(code.data(), code.size(), desc.name.c_str(), nullptr, nullptr, desc.entryPoint.c_str(), "cs_5_1",
            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &out, &err);
        if (FAILED(hr)) {
            std::string msg = err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : "";
            return makeError(ErrorCode::InvalidArgument, std::format("createKernel: HLSL compilation of '{}' failed: {}", desc.name, msg));
        }
        const auto* p = static_cast<const std::byte*>(out->GetBufferPointer());
        compiled.assign(p, p + out->GetBufferSize());
        code = compiled;
        format = ShaderFormat::Dxbc;
        break;
#else
        return makeError(ErrorCode::Unsupported, "createKernel: runtime HLSL compilation is disabled in this build (COMPUTORYTA_ENABLE_RUNTIME_SHADER_COMPILER=OFF)");
#endif
    }
    case ShaderFormat::None:
        return makeError(ErrorCode::Unsupported, std::format("createKernel: '{}' has no GPU implementation (shaderFormat None) — D3D12 cannot run CPU functions", desc.name));
    case ShaderFormat::SpirV:
    case ShaderFormat::MetalLibrary:
        return makeError(ErrorCode::Unsupported, std::format("createKernel: D3D12 cannot load {} shaders", toString(desc.shaderFormat)));
    }
    auto pipeline = pipelineFor(code, desc.bufferCount, constantDwords);
    if (!pipeline) {
        return std::unexpected(pipeline.error());
    }
    auto k = std::make_shared<D3D12Kernel>(shared_from_this());
    k->name = desc.name;
    k->bufferCount = desc.bufferCount;
    k->constantBytes = desc.constantBytes;
    k->workgroupSize = desc.workgroupSize;
    k->shaderFormat = format;
    k->cpuFunction = desc.cpuFunction;
    k->pipeline = std::move(*pipeline);
    return std::shared_ptr<KernelImpl>(std::move(k));
}

ComputeResult<std::shared_ptr<KernelImpl>> D3D12Device::createBuiltinKernel(BuiltinKernel kernel) {
    const ShaderFormat f = builtinD3D12ShaderFormat();
    if (f == ShaderFormat::None) {
        return makeError(ErrorCode::Unsupported,
            std::format("built-in kernel '{}' is unavailable on D3D12: no HLSL compiler (dxc/fxc) was found when this library was built", toString(kernel)));
    }
    ComputeKernelDesc d = builtinCpuKernelDesc(kernel);
    d.shaderFormat = f;
    d.shaderCode = builtinD3D12Shader(kernel);
    return createKernel(d);
}

// ---------------------------------------------------------------------------------------------- 스테이징 풀
struct Staging {
    ComPtr<ID3D12Resource> resource;
    std::byte* ptr = nullptr;
    u64 size = 0;
};

class StagingPool {
public:
    StagingPool(ID3D12Device* device, D3D12_HEAP_TYPE type) : m_device(device), m_type(type) {}

    ComputeResult<Staging> acquire(u64 bytes) {
        {
            std::lock_guard lock(m_mutex);
            auto best = m_free.end();
            for (auto it = m_free.begin(); it != m_free.end(); ++it) {
                if (it->size >= bytes && (best == m_free.end() || it->size < best->size)) {
                    best = it;
                }
            }
            if (best != m_free.end()) {
                Staging s = std::move(*best);
                m_free.erase(best);
                m_pooledBytes -= s.size;
                return s;
            }
        }
        Staging s;
        s.size = std::max(kStagingMinBytes, std::bit_ceil(bytes));
        const D3D12_HEAP_PROPERTIES hp = heapProps(m_type);
        const D3D12_RESOURCE_DESC rd = bufferDesc(s.size, D3D12_RESOURCE_FLAG_NONE);
        const D3D12_RESOURCE_STATES st = m_type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST;
        HRESULT hr = m_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&s.resource));
        if (FAILED(hr)) {
            return std::unexpected(hrError(std::format("staging buffer allocation ({} bytes)", s.size), hr));
        }
        void* p = nullptr;
        D3D12_RANGE none{0, 0};
        hr = s.resource->Map(0, m_type == D3D12_HEAP_TYPE_UPLOAD ? &none : nullptr, &p);
        if (FAILED(hr)) {
            return std::unexpected(hrError("staging Map", hr));
        }
        s.ptr = static_cast<std::byte*>(p);
        return s;
    }

    void release(Staging s) {
        if (!s.resource) {
            return;
        }
        std::lock_guard lock(m_mutex);
        if (m_pooledBytes + s.size > kStagingPoolCapBytes) {
            return; // 풀이 가득 참 — 자원을 해제한다
        }
        m_pooledBytes += s.size;
        m_free.push_back(std::move(s));
    }

private:
    ID3D12Device* m_device;
    D3D12_HEAP_TYPE m_type;
    std::mutex m_mutex;
    std::vector<Staging> m_free;
    u64 m_pooledBytes = 0;
};

// ---------------------------------------------------------------------------------------------- 큐
struct PendingRead {
    std::byte* target = nullptr;
    u64 offset = 0;
    u64 size = 0;
};

struct InFlight {
    u64 fenceValue = 0;
    std::shared_ptr<Submission> sub;
    ComPtr<ID3D12CommandAllocator> allocator;
    Staging upload;
    Staging readback;
    std::vector<ComPtr<ID3D12Resource>> temporaries;
    std::vector<PendingRead> reads;
    std::optional<u64> timestampOffset;
    SubmissionTimings timings;
    Clock::time_point executeStart{};
};

// 명령 목록 기록 중 자원 상태 추적
class StateTracker {
public:
    explicit StateTracker(ID3D12GraphicsCommandList* list) : m_list(list) {}

    // resource 를 state 로 사용한다. write = 이 명령이 쓴다.
    void use(ID3D12Resource* r, D3D12_RESOURCE_STATES state, bool write) {
        auto [it, inserted] = m_states.try_emplace(r, Entry{D3D12_RESOURCE_STATE_COMMON, false});
        Entry& e = it->second;
        if (e.state != state) {
            transition(r, e.state, state);
            e.state = state;
        } else if (e.written) {
            if (state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                b.UAV.pResource = r;
                m_pending.push_back(b);
            } else {
                // 같은 쓰기 상태에서 다시 접근 — COMMON 을 거쳐 앞의 쓰기를 끝낸다
                transition(r, state, D3D12_RESOURCE_STATE_COMMON);
                transition(r, D3D12_RESOURCE_STATE_COMMON, state);
            }
        }
        e.written = write;
        (void)inserted;
    }
    void flush() {
        if (!m_pending.empty()) {
            m_list->ResourceBarrier(static_cast<UINT>(m_pending.size()), m_pending.data());
            m_pending.clear();
        }
    }
    // 전체 배리어: 모든 자원을 COMMON 으로 (앞의 모든 접근 완료)
    void fullBarrier() {
        for (auto& [r, e] : m_states) {
            if (e.state != D3D12_RESOURCE_STATE_COMMON) {
                transition(r, e.state, D3D12_RESOURCE_STATE_COMMON);
                e.state = D3D12_RESOURCE_STATE_COMMON;
            } else if (e.written) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                b.UAV.pResource = nullptr;
                m_pending.push_back(b);
            }
            e.written = false;
        }
        flush();
    }

private:
    struct Entry {
        D3D12_RESOURCE_STATES state;
        bool written;
    };
    void transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        m_pending.push_back(b);
    }

    ID3D12GraphicsCommandList* m_list;
    std::unordered_map<ID3D12Resource*, Entry> m_states;
    std::vector<D3D12_RESOURCE_BARRIER> m_pending;
};

[[nodiscard]] D3D12Buffer& d3d(const ResolvedView& v) noexcept { return static_cast<D3D12Buffer&>(*v.buffer); }

struct D3D12Queue final : QueueImpl {
    D3D12Device& dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12QueryHeap> queryHeap;
    u64 timestampFrequency = 0;
    u64 nextValue = 1;
    bool listOpen = false;
    HANDLE submitEvent = nullptr;
    HANDLE completeEvent = nullptr;
    std::unique_ptr<StagingPool> uploadPool;
    std::unique_ptr<StagingPool> readbackPool;

    std::mutex allocatorMutex;
    std::deque<std::pair<u64, ComPtr<ID3D12CommandAllocator>>> allocators; // (사용 끝 펜스 값, 할당자)

    std::thread completionThread;
    std::mutex completionMutex;
    std::condition_variable completionCv;
    std::deque<InFlight> inflight;
    bool completionStop = false;

    explicit D3D12Queue(std::shared_ptr<DeviceCore> core) : QueueImpl(core), dev(static_cast<D3D12Device&>(*core)) {}

    ~D3D12Queue() override {
        shutdown(); // 남은 제출을 모두 execute
        {
            std::lock_guard lock(completionMutex);
            completionStop = true;
        }
        completionCv.notify_all();
        if (completionThread.joinable()) {
            completionThread.join();
        }
        if (submitEvent != nullptr) {
            CloseHandle(submitEvent);
        }
        if (completeEvent != nullptr) {
            CloseHandle(completeEvent);
        }
    }

    Status init() {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        HRESULT hr = dev.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateCommandQueue", hr));
        }
        queue->SetName(L"Computoryta compute queue");
        hr = dev.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateFence", hr));
        }
        ComPtr<ID3D12CommandAllocator> alloc;
        hr = dev.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateCommandAllocator", hr));
        }
        hr = dev.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateCommandList", hr));
        }
        list->Close();
        allocators.emplace_back(0, std::move(alloc));
        if (dev.info.caps.timestampQueries) {
            UINT64 freq = 0;
            if (SUCCEEDED(queue->GetTimestampFrequency(&freq)) && freq != 0) {
                D3D12_QUERY_HEAP_DESC hd{};
                hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
                hd.Count = static_cast<UINT>(2 * kMaxInFlight);
                if (SUCCEEDED(dev.device->CreateQueryHeap(&hd, IID_PPV_ARGS(&queryHeap)))) {
                    timestampFrequency = freq;
                }
            }
        }
        submitEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        completeEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (submitEvent == nullptr || completeEvent == nullptr) {
            return makeError(ErrorCode::BackendError, "D3D12: CreateEvent failed");
        }
        uploadPool = std::make_unique<StagingPool>(dev.device.Get(), D3D12_HEAP_TYPE_UPLOAD);
        readbackPool = std::make_unique<StagingPool>(dev.device.Get(), D3D12_HEAP_TYPE_READBACK);
        completionThread = std::thread([this] { completionLoop(); });
        return ok();
    }

    // 펜스가 value 에 이를 때까지 (장치 손실이면 false)
    bool waitFence(u64 value, HANDLE ev) {
        while (fence->GetCompletedValue() < value) {
            if (FAILED(fence->SetEventOnCompletion(value, ev))) {
                return false;
            }
            if (WaitForSingleObject(ev, 250) == WAIT_TIMEOUT && dev.isLost()) {
                return false;
            }
        }
        // 장치가 제거되면 GetCompletedValue 는 UINT64_MAX 를 돌려준다
        return !dev.isLost();
    }

    ComputeResult<ComPtr<ID3D12CommandAllocator>> acquireAllocator() {
        const u64 done = fence->GetCompletedValue();
        {
            std::lock_guard lock(allocatorMutex);
            if (!allocators.empty() && allocators.front().first <= done) {
                auto a = std::move(allocators.front().second);
                allocators.pop_front();
                return a;
            }
        }
        ComPtr<ID3D12CommandAllocator> a;
        const HRESULT hr = dev.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateCommandAllocator", hr));
        }
        return a;
    }

    void releaseAllocator(u64 value, ComPtr<ID3D12CommandAllocator> a) {
        if (!a) {
            return;
        }
        std::lock_guard lock(allocatorMutex);
        allocators.emplace_back(value, std::move(a));
    }

    // D3D12 힙 역할 검사 (UPLOAD 힙은 GPU 에서 읽기만, READBACK 힙은 복사 대상만)
    static Status checkRoles(const Command& c) {
        auto memOf = [](const ResolvedView& v) { return v.buffer->desc.memory; };
        auto bad = [](std::string_view what, const ResolvedView& v) {
            return makeError(ErrorCode::InvalidArgument,
                std::format("D3D12: {} cannot use buffer '{}' with memory {} (Upload buffers are GPU-read-only copy sources; Readback buffers "
                            "are copy destinations only — use map()/read() on the host)",
                    what, v.buffer->desc.debugName, v.buffer->desc.memory == ComputeMemoryUsage::Upload ? "Upload" : "Readback"));
        };
        switch (c.type) {
        case CommandType::CopyBuffer:
            if (memOf(c.src) == ComputeMemoryUsage::Readback) return bad("copyBuffer source", c.src);
            if (memOf(c.dst) == ComputeMemoryUsage::Upload) return bad("copyBuffer destination", c.dst);
            break;
        case CommandType::FillBuffer:
        case CommandType::WriteBuffer:
            if (memOf(c.dst) == ComputeMemoryUsage::Upload || memOf(c.dst) == ComputeMemoryUsage::Readback) {
                return bad(c.type == CommandType::FillBuffer ? "fillBuffer" : "writeBuffer", c.dst);
            }
            break;
        case CommandType::ReadBuffer:
            if (memOf(c.src) == ComputeMemoryUsage::Readback) return bad("readBuffer", c.src);
            break;
        case CommandType::Dispatch:
        case CommandType::DispatchIndirect:
            for (const auto& b : c.bindings) {
                if (memOf(b) == ComputeMemoryUsage::Upload || memOf(b) == ComputeMemoryUsage::Readback) {
                    return bad("dispatch binding", b);
                }
                if (b.offset % 4 != 0) {
                    return makeError(ErrorCode::InvalidArgument, std::format("D3D12: dispatch binding offset {} must be a multiple of 4", b.offset));
                }
            }
            if (c.type == CommandType::DispatchIndirect) {
                if (memOf(c.src) == ComputeMemoryUsage::Readback) return bad("dispatchIndirect arguments", c.src);
                if (c.src.offset % 4 != 0) {
                    return makeError(ErrorCode::InvalidArgument, "D3D12: dispatchIndirect argument offset must be a multiple of 4");
                }
            }
            break;
        case CommandType::Barrier: break;
        }
        return ok();
    }

    void execute(const std::shared_ptr<Submission>& sub) override {
        InFlight f;
        f.executeStart = Clock::now();
        f.sub = sub;
        Status s = guarded([&]() -> Status { return record(f); });
        if (!s) {
            if (listOpen) {
                list->Close();
                listOpen = false;
            }
            releaseAllocator(0, std::move(f.allocator));
            uploadPool->release(std::move(f.upload));
            readbackPool->release(std::move(f.readback));
            if (dev.isLost()) {
                sub->event->finish(EventStatus::Failed, ComputeError{ErrorCode::DeviceLost, std::format("D3D12 device '{}' was removed", dev.info.name)});
            } else {
                sub->event->finish(s);
            }
            return;
        }
        {
            std::lock_guard lock(completionMutex);
            inflight.push_back(std::move(f));
        }
        completionCv.notify_one();
    }

    Status record(InFlight& f) {
        const auto& cmds = *f.sub->commands;
        if (dev.isLost()) {
            return makeError(ErrorCode::DeviceLost, std::format("D3D12 device '{}' was removed", dev.info.name));
        }
        // 제출 수 조절 (타임스탬프 슬롯 · 메모리)
        const u64 value = nextValue;
        if (value > kMaxInFlight && !waitFence(value - kMaxInFlight, submitEvent)) {
            return makeError(ErrorCode::DeviceLost, std::format("D3D12 device '{}' was removed", dev.info.name));
        }

        // 1. 검증 · 스테이징 크기
        u64 uploadBytes = 0;
        u64 readbackBytes = 0;
        for (const Command& c : cmds) {
            COMPUTORYTA_TRY(checkRoles(c));
            if (c.type == CommandType::WriteBuffer) {
                uploadBytes = alignUp(uploadBytes, 16) + c.data.size();
            } else if (c.type == CommandType::FillBuffer) {
                uploadBytes = alignUp(uploadBytes, 16) + std::min(c.dst.size, kFillBlockBytes);
            } else if (c.type == CommandType::ReadBuffer) {
                readbackBytes = alignUp(readbackBytes, 16) + c.src.size;
            }
        }
        const bool timestamps = profiling.load(std::memory_order_relaxed) && queryHeap;
        if (timestamps) {
            readbackBytes = alignUp(readbackBytes, 16) + 16;
        }
        if (uploadBytes > 0) {
            auto st = uploadPool->acquire(uploadBytes);
            if (!st) {
                return std::unexpected(st.error());
            }
            f.upload = std::move(*st);
        }
        if (readbackBytes > 0) {
            auto st = readbackPool->acquire(readbackBytes);
            if (!st) {
                return std::unexpected(st.error());
            }
            f.readback = std::move(*st);
        }

        // 2. 기록
        auto alloc = acquireAllocator();
        if (!alloc) {
            return std::unexpected(alloc.error());
        }
        f.allocator = std::move(*alloc);
        HRESULT hr = f.allocator->Reset();
        if (FAILED(hr)) {
            return std::unexpected(hrError("ID3D12CommandAllocator::Reset", hr));
        }
        hr = list->Reset(f.allocator.Get(), nullptr);
        if (FAILED(hr)) {
            return std::unexpected(hrError("ID3D12GraphicsCommandList::Reset", hr));
        }
        listOpen = true;
        const UINT slot = static_cast<UINT>((value % kMaxInFlight) * 2);
        if (timestamps) {
            list->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot);
        }

        StateTracker st(list.Get());
        u64 up = 0;
        u64 rb = 0;
        ID3D12RootSignature* boundRoot = nullptr;
        ID3D12PipelineState* boundPso = nullptr;
        auto useView = [&](const ResolvedView& v, D3D12_RESOURCE_STATES state, bool write) {
            D3D12Buffer& b = d3d(v);
            if (b.tracked) {
                st.use(b.resource.Get(), state, write);
            }
        };

        for (const Command& c : cmds) {
            switch (c.type) {
            case CommandType::CopyBuffer: {
                D3D12Buffer& src = d3d(c.src);
                D3D12Buffer& dst = d3d(c.dst);
                if (src.resource.Get() == dst.resource.Get()) {
                    // 같은 자원 안의 복사: 임시 Buffer 를 거친다 (한 자원이 COPY_SOURCE · COPY_DEST 를 동시에 가질 수 없다)
                    ComPtr<ID3D12Resource> tmp;
                    const D3D12_HEAP_PROPERTIES hp = heapProps(D3D12_HEAP_TYPE_DEFAULT);
                    const D3D12_RESOURCE_DESC rd = bufferDesc(c.src.size, D3D12_RESOURCE_FLAG_NONE);
                    hr = dev.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&tmp));
                    if (FAILED(hr)) {
                        return std::unexpected(hrError("temporary copy buffer", hr));
                    }
                    useView(c.src, D3D12_RESOURCE_STATE_COPY_SOURCE, false);
                    st.use(tmp.Get(), D3D12_RESOURCE_STATE_COPY_DEST, true);
                    st.flush();
                    list->CopyBufferRegion(tmp.Get(), 0, src.resource.Get(), c.src.offset, c.src.size);
                    st.use(tmp.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, false);
                    useView(c.dst, D3D12_RESOURCE_STATE_COPY_DEST, true);
                    st.flush();
                    list->CopyBufferRegion(dst.resource.Get(), c.dst.offset, tmp.Get(), 0, c.src.size);
                    f.temporaries.push_back(std::move(tmp));
                } else {
                    useView(c.src, D3D12_RESOURCE_STATE_COPY_SOURCE, false);
                    useView(c.dst, D3D12_RESOURCE_STATE_COPY_DEST, true);
                    st.flush();
                    list->CopyBufferRegion(dst.resource.Get(), c.dst.offset, src.resource.Get(), c.src.offset, c.src.size);
                }
                f.timings.bytesCopied += c.src.size;
                break;
            }
            case CommandType::FillBuffer: {
                up = alignUp(up, 16);
                const u64 block = std::min(c.dst.size, kFillBlockBytes);
                auto* p = reinterpret_cast<u32*>(f.upload.ptr + up);
                std::fill(p, p + block / 4, c.fillValue);
                useView(c.dst, D3D12_RESOURCE_STATE_COPY_DEST, true);
                st.flush();
                for (u64 done = 0; done < c.dst.size; done += block) {
                    const u64 n = std::min(block, c.dst.size - done);
                    list->CopyBufferRegion(d3d(c.dst).resource.Get(), c.dst.offset + done, f.upload.resource.Get(), up, n);
                }
                up += block;
                break;
            }
            case CommandType::WriteBuffer: {
                up = alignUp(up, 16);
                std::memcpy(f.upload.ptr + up, c.data.data(), c.data.size());
                useView(c.dst, D3D12_RESOURCE_STATE_COPY_DEST, true);
                st.flush();
                list->CopyBufferRegion(d3d(c.dst).resource.Get(), c.dst.offset, f.upload.resource.Get(), up, c.data.size());
                up += c.data.size();
                f.timings.bytesUploaded += c.data.size();
                break;
            }
            case CommandType::ReadBuffer: {
                rb = alignUp(rb, 16);
                useView(c.src, D3D12_RESOURCE_STATE_COPY_SOURCE, false);
                st.flush();
                list->CopyBufferRegion(f.readback.resource.Get(), rb, d3d(c.src).resource.Get(), c.src.offset, c.src.size);
                f.reads.push_back({c.readTarget, rb, c.src.size});
                rb += c.src.size;
                f.timings.bytesDownloaded += c.src.size;
                break;
            }
            case CommandType::Dispatch:
            case CommandType::DispatchIndirect: {
                const auto& k = static_cast<const D3D12Kernel&>(*c.kernel);
                for (const auto& b : c.bindings) {
                    useView(b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
                }
                if (c.type == CommandType::DispatchIndirect) {
                    useView(c.src, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, false);
                }
                st.flush();
                if (boundRoot != k.pipeline->rootSignature.Get()) {
                    boundRoot = k.pipeline->rootSignature.Get();
                    list->SetComputeRootSignature(boundRoot);
                }
                if (boundPso != k.pipeline->pso.Get()) {
                    boundPso = k.pipeline->pso.Get();
                    list->SetPipelineState(boundPso);
                }
                UINT param = 0;
                if (k.pipeline->constantDwords > 0) {
                    std::array<u32, kMaxConstantBytes / 4> consts{};
                    std::memcpy(consts.data(), c.constants.data(), std::min<usize>(c.constants.size(), sizeof(consts)));
                    list->SetComputeRoot32BitConstants(param++, k.pipeline->constantDwords, consts.data(), 0);
                }
                for (const auto& b : c.bindings) {
                    list->SetComputeRootUnorderedAccessView(param++, d3d(b).gpuVa + b.offset);
                }
                if (c.type == CommandType::Dispatch) {
                    list->Dispatch(c.groups.x, c.groups.y, c.groups.z);
                } else {
                    list->ExecuteIndirect(dev.dispatchSignature.Get(), 1, d3d(c.src).resource.Get(), c.src.offset, nullptr, 0);
                }
                ++f.timings.dispatchCount;
                break;
            }
            case CommandType::Barrier:
                st.fullBarrier();
                break;
            }
        }
        st.fullBarrier(); // 모든 자원을 COMMON 으로
        if (timestamps) {
            rb = alignUp(rb, 16);
            list->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot + 1);
            list->ResolveQueryData(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot, 2, f.readback.resource.Get(), rb);
            f.timestampOffset = rb;
        }
        hr = list->Close();
        listOpen = false;
        if (FAILED(hr)) {
            return std::unexpected(hrError("ID3D12GraphicsCommandList::Close", hr));
        }

        // 3. 실행
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        hr = queue->Signal(fence.Get(), value);
        if (FAILED(hr)) {
            return std::unexpected(hrError("ID3D12CommandQueue::Signal", hr));
        }
        nextValue = value + 1;
        f.fenceValue = value;
        return ok();
    }

    void completionLoop() {
        for (;;) {
            InFlight* f = nullptr;
            {
                std::unique_lock lock(completionMutex);
                completionCv.wait(lock, [&] { return completionStop || !inflight.empty(); });
                if (inflight.empty()) {
                    return; // stop 이고 남은 것이 없다
                }
                f = &inflight.front();
            }
            const bool alive = waitFence(f->fenceValue, completeEvent);
            const auto end = Clock::now();
            // Event 는 맨 마지막에 끝낸다: wait() 가 돌아온 시점에 이 제출의 Buffer · Kernel 참조와 스테이징이 이미 놓여 있어야 한다
            const std::shared_ptr<EventState> event = f->sub->event;
            f->sub->commands.reset(); // 기록은 펜스 신호 전에 끝났다 — 큐 스레드는 더 이상 스냅샷을 읽지 않는다
            EventStatus status = EventStatus::Completed;
            ComputeError failure{};
            std::optional<SubmissionTimings> timings;
            if (!alive) {
                status = EventStatus::Failed;
                failure = ComputeError{ErrorCode::DeviceLost, std::format("D3D12 device '{}' was removed during execution", dev.info.name)};
            } else {
                for (const PendingRead& r : f->reads) {
                    std::memcpy(r.target, f->readback.ptr + r.offset, static_cast<usize>(r.size));
                }
                if (profiling.load(std::memory_order_relaxed)) {
                    SubmissionTimings t = f->timings;
                    t.queueWaitNs = nanosSince(f->sub->submitTime, f->executeStart);
                    t.executionNs = nanosSince(f->executeStart, end);
                    t.totalNs = nanosSince(f->sub->submitTime, end);
                    if (f->timestampOffset && timestampFrequency != 0) {
                        u64 ts[2];
                        std::memcpy(ts, f->readback.ptr + *f->timestampOffset, sizeof(ts));
                        if (ts[1] >= ts[0]) {
                            t.deviceNs = static_cast<u64>(static_cast<double>(ts[1] - ts[0]) * 1e9 / static_cast<double>(timestampFrequency));
                        }
                    }
                    timings = t;
                }
            }
            releaseAllocator(f->fenceValue, std::move(f->allocator));
            uploadPool->release(std::move(f->upload));
            readbackPool->release(std::move(f->readback));
            {
                std::lock_guard lock(completionMutex);
                inflight.pop_front(); // 스냅샷 (Buffer · Kernel 참조) 은 여기서 놓는다
            }
            event->finish(status, std::move(failure), std::move(timings));
        }
    }
};

ComputeResult<std::shared_ptr<QueueImpl>> D3D12Device::createQueue() {
    if (isLost()) {
        return makeError(ErrorCode::DeviceLost, std::format("D3D12 device '{}' was removed", info.name));
    }
    auto q = std::make_shared<D3D12Queue>(shared_from_this());
    COMPUTORYTA_TRY(q->init());
    q->start();
    registerQueue(q);
    {
        std::lock_guard lock(nativeMutex);
        if (firstQueue.expired()) {
            firstQueue = q;
        }
    }
    return std::shared_ptr<QueueImpl>(std::move(q));
}

NativeHandles D3D12Device::nativeHandles() const noexcept {
    NativeHandles h{ComputeBackend::D3D12, device.Get(), nullptr, adapter.Get()};
    std::lock_guard lock(nativeMutex);
    if (auto q = firstQueue.lock()) {
        h.queue = q->queue.Get();
    }
    return h;
}

// ---------------------------------------------------------------------------------------------- 공급자
void fillCaps(ID3D12Device* device, ComputeDeviceInfo& d, bool software) {
    auto& c = d.caps;
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
    arch.NodeIndex = 0;
    bool uma = false;
    bool coherentUma = false;
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)))) {
        uma = arch.UMA != FALSE;
        coherentUma = arch.CacheCoherentUMA != FALSE;
    }
    d.type = software ? DeviceType::SoftwareGpu : (uma ? DeviceType::IntegratedGpu : DeviceType::DiscreteGpu);
    D3D12_FEATURE_DATA_D3D12_OPTIONS o{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
    D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT va{};
    const bool haveO = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o)));
    const bool haveO1 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1)));
    const bool haveO4 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4)));
    const bool haveVa = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &va, sizeof(va)));
    c.asyncExecution = true;
    c.unifiedMemory = uma;
    c.hostVisibleDeviceMemory = coherentUma; // Shared = CUSTOM 힙 WRITE_BACK · L0
    c.indirectDispatch = true;
    c.cancelQueued = true;
    c.cancelRunning = false;
    // 내장 커널 · 사용자 커널이 쓰는 기능만 보고한다 (빌드한 셰이더 모델에서 실제로 쓸 수 있는가)
    c.fp64 = haveO && o.DoublePrecisionFloatShaderOps != FALSE;
    c.int64 = haveO1 && o1.Int64ShaderOps != FALSE;
    c.waveOps = haveO1 && o1.WaveOps != FALSE;
    c.waveLaneCountMin = haveO1 ? o1.WaveLaneCountMin : 0;
    c.waveLaneCountMax = haveO1 ? o1.WaveLaneCountMax : 0;
    c.fp16 = haveO4 && o4.Native16BitShaderOpsSupported != FALSE;
    c.maxWorkgroupSize = {D3D12_CS_THREAD_GROUP_MAX_X, D3D12_CS_THREAD_GROUP_MAX_Y, D3D12_CS_THREAD_GROUP_MAX_Z};
    c.maxWorkgroupInvocations = D3D12_CS_THREAD_GROUP_MAX_THREADS_PER_GROUP;
    c.maxDispatchGroups = {D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION,
        D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION};
    c.maxBoundBuffers = kMaxBoundBuffers;
    c.maxConstantBytes = kMaxConstantBytes;
    u64 vaLimit = u64{1} << 32;
    if (haveVa && va.MaxGPUVirtualAddressBitsPerResource >= 32 && va.MaxGPUVirtualAddressBitsPerResource < 64) {
        vaLimit = u64{1} << va.MaxGPUVirtualAddressBitsPerResource;
    }
    const u64 mem = uma ? std::max(d.sharedMemoryBytes, d.dedicatedMemoryBytes) : d.dedicatedMemoryBytes;
    c.maxBufferBytes = mem != 0 ? std::min(vaLimit, mem) : vaLimit;
    c.minBufferAlignment = 4;

    // 타임스탬프: COMPUTE 큐의 주파수를 실제로 조회한다
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    ComPtr<ID3D12CommandQueue> q;
    if (SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)))) {
        UINT64 freq = 0;
        if (SUCCEEDED(q->GetTimestampFrequency(&freq)) && freq != 0) {
            c.timestampQueries = true;
            c.timestampFrequencyHz = freq;
        }
    }
}

struct D3D12Provider final : BackendProvider {
    ComPtr<IDXGIFactory4> factory;
    ComPtr<ID3D12Device> externalDevice;
    u64 externalLuid = 0;
    bool debugLayer = false;

    ComputeBackend backend() const noexcept override { return ComputeBackend::D3D12; }

    BackendStatus probe(const ComputeContextDesc& desc, std::vector<ComputeDeviceInfo>& out) override {
        BackendStatus s;
        std::string notes;
        UINT factoryFlags = 0;
        if (desc.enableDebugLayer) {
            ComPtr<ID3D12Debug> dbg;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
                dbg->EnableDebugLayer();
                debugLayer = true;
                factoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
                notes += "; debug layer on";
            } else {
                notes += "; debug layer requested but not installed (Graphics Tools)";
            }
        }
        HRESULT hr = CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&factory));
        if (FAILED(hr) && factoryFlags != 0) {
            hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
        }
        if (FAILED(hr)) {
            s.reason = std::format("CreateDXGIFactory2 failed (HRESULT 0x{:08X})", static_cast<u32>(hr));
            return s;
        }
        if (desc.externalD3D12Device != nullptr) {
            externalDevice = static_cast<ID3D12Device*>(desc.externalD3D12Device);
            externalLuid = luidToU64(externalDevice->GetAdapterLuid());
        }

        std::vector<ComPtr<IDXGIAdapter1>> adapters;
        ComPtr<IDXGIFactory6> f6;
        if (SUCCEEDED(factory.As(&f6))) {
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> a;
                if (FAILED(f6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)))) {
                    break;
                }
                adapters.push_back(std::move(a));
            }
        } else {
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> a;
                if (FAILED(factory->EnumAdapters1(i, &a))) {
                    break;
                }
                adapters.push_back(std::move(a));
            }
        }
        bool haveSoftware = false;
        for (auto& a : adapters) {
            DXGI_ADAPTER_DESC1 ad{};
            a->GetDesc1(&ad);
            haveSoftware |= (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        }
        if (desc.includeSoftwareAdapters && !haveSoftware) {
            ComPtr<IDXGIAdapter1> warp;
            if (SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
                adapters.push_back(std::move(warp));
            }
        }

        u32 backendIndex = 0;
        std::vector<u64> seen;
        for (auto& a : adapters) {
            DXGI_ADAPTER_DESC1 ad{};
            if (FAILED(a->GetDesc1(&ad))) {
                continue;
            }
            const u64 luid = luidToU64(ad.AdapterLuid);
            const bool software = (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            const bool isExternal = externalDevice && luid == externalLuid;
            if ((software && !desc.includeSoftwareAdapters && !isExternal) || std::ranges::find(seen, luid) != seen.end()) {
                continue;
            }
            ComPtr<ID3D12Device> dev;
            if (isExternal) {
                dev = externalDevice;
            } else if (FAILED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) {
                continue;
            }
            seen.push_back(luid);
            ComputeDeviceInfo d;
            d.backend = ComputeBackend::D3D12;
            d.backendIndex = backendIndex++;
            d.name = narrow(ad.Description);
            d.vendorId = ad.VendorId;
            d.deviceId = ad.DeviceId;
            d.vendor = std::string(vendorName(ad.VendorId));
            d.luid = luid;
            d.dedicatedMemoryBytes = ad.DedicatedVideoMemory;
            d.sharedMemoryBytes = ad.SharedSystemMemory;
            fillCaps(dev.Get(), d, software);
            out.push_back(std::move(d));
        }
        if (externalDevice && std::ranges::find(seen, externalLuid) == seen.end()) {
            notes += "; external device's adapter was not found by DXGI and was ignored";
        }
        s.available = backendIndex > 0;
        s.deviceCount = backendIndex;
        const ShaderFormat f = builtinD3D12ShaderFormat();
        const std::string builtins = f == ShaderFormat::None ? std::string("built-in kernels unavailable (no shader compiler at build time)")
                                                             : std::format("built-in kernels: {}", toString(f));
        if (s.available) {
            s.reason = std::format("{} adapter(s); {}{}", backendIndex, builtins, notes);
        } else {
            s.reason = std::format("no D3D12 adapter with feature level 11_0{}{}", desc.includeSoftwareAdapters ? "" : " (software adapters excluded)", notes);
        }
        return s;
    }

    ComputeResult<std::shared_ptr<DeviceCore>> createDevice(const ComputeDeviceInfo& info, const ComputeContextDesc&) override {
        if (!factory) {
            return makeError(ErrorCode::Unsupported, "D3D12: backend not initialized");
        }
        auto d = std::make_shared<D3D12Device>();
        d->info = info;
        ComPtr<IDXGIAdapter1> adapter;
        HRESULT hr = factory->EnumAdapterByLuid(u64ToLuid(info.luid), IID_PPV_ARGS(&adapter));
        if (FAILED(hr)) {
            return std::unexpected(hrError("EnumAdapterByLuid", hr));
        }
        d->adapter = adapter;
        if (externalDevice && info.luid == externalLuid) {
            d->device = externalDevice;
            d->external = true;
        } else {
            hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d->device));
            if (FAILED(hr)) {
                return std::unexpected(hrError("D3D12CreateDevice", hr));
            }
        }
        D3D12_INDIRECT_ARGUMENT_DESC arg{};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC sd{};
        sd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        sd.NumArgumentDescs = 1;
        sd.pArgumentDescs = &arg;
        hr = d->device->CreateCommandSignature(&sd, nullptr, IID_PPV_ARGS(&d->dispatchSignature));
        if (FAILED(hr)) {
            return std::unexpected(hrError("CreateCommandSignature", hr));
        }
        return std::shared_ptr<DeviceCore>(std::move(d));
    }
};

} // namespace

std::unique_ptr<BackendProvider> createD3D12Provider() { return std::make_unique<D3D12Provider>(); }

} // namespace detail
COMPUTORYTA_NAMESPACE_END
