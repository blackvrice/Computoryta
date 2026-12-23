#pragma once
// 연산 컨텍스트 (device) — 백엔드 초기화 · 장치 탐색 · 선택 · 종료.
//
//   ComputeResult<ComputeContext> ctx = ComputeContext::create();
//   for (const auto& s : ctx->backendStatus()) std::println("{}: {}", toString(s.backend), s.available ? "OK" : s.reason);
//   ComputeDevice gpu = *ctx->selectDevice({.preference = DevicePreference::HighPerformanceGpu});  // GPU 없으면 CPU (allowCpuFallback)
//   ComputeDevice cpu = ctx->cpuDevice();
//
// - CPU 장치는 항상 있다 (devices()[0]).
// - GPU 장치 목록은 create 시 한 번 탐색한다. 장치 객체는 처음 요청할 때 만들고 캐시한다 (같은 index → 같은 장치).
// - 복수 장치를 독립적으로 쓸 수 있다: 장치마다 자기 큐 · 메모리 · 커널 캐시를 가진다.
// - 컨텍스트가 사라져도 이미 받은 장치 핸들은 유효하다 (참조 계수).
// 스레드 안전: 모든 함수는 여러 스레드에서 동시에 호출해도 된다.

#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <computoryta/core/Error.hpp>
#include <computoryta/cpu/CpuExecutor.hpp>
#include <computoryta/device/ComputeDevice.hpp>
#include <computoryta/device/DeviceInfo.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct ContextImpl;
}

struct ComputeContextDesc {
    BackendMask backends = BackendMask::All;  // 시도할 백엔드 (빌드에 없는 백엔드는 상태에 "not compiled")
    bool includeSoftwareAdapters = false;     // WARP 등 소프트웨어 GPU 도 목록에 넣는다
    bool enableDebugLayer = false;            // D3D12 Debug Layer (설치되어 있을 때)
    bool enableProfiling = false;             // 제출 측정 · GPU 타임스탬프 (COMPUTORYTA_ENABLE_PROFILING 빌드에서만)
    u32 cpuWorkerThreads = ~u32{0};           // CPU 장치 · 실행기의 작업자 수 (~0 = 자동)
    void* externalD3D12Device = nullptr;      // Graphoryta 등이 만든 ID3D12Device* 를 공유 (AddRef 해 붙잡는다)
};

enum class DevicePreference : u32 {
    Default = 0,            // 하드웨어 GPU (Discrete > Integrated) → CPU
    HighPerformanceGpu = 1, // 전용 메모리가 가장 큰 GPU
    LowPowerGpu = 2,        // Integrated 우선
    Cpu = 3,
    SoftwareGpu = 4,        // WARP 등 (includeSoftwareAdapters 필요)
};

struct DeviceSelector {
    DevicePreference preference = DevicePreference::Default;
    std::optional<ComputeBackend> backend; // 지정하면 그 백엔드 장치만
    bool allowCpuFallback = true;          // 맞는 GPU 가 없으면 CPU 장치
};

class ComputeContext {
public:
    ComputeContext() = default;
    explicit ComputeContext(std::shared_ptr<detail::ContextImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] static ComputeResult<ComputeContext> create(const ComputeContextDesc& desc = {});
    // 이 바이너리에 컴파일된 백엔드 (런타임 탐색 없이)
    [[nodiscard]] static BackendMask compiledBackends() noexcept;

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] std::span<const ComputeDeviceInfo> devices() const noexcept;
    [[nodiscard]] std::span<const BackendStatus> backendStatus() const noexcept;
    [[nodiscard]] u32 gpuDeviceCount() const noexcept;

    [[nodiscard]] ComputeResult<ComputeDevice> device(u32 index);
    [[nodiscard]] ComputeResult<ComputeDevice> selectDevice(const DeviceSelector& selector = {});
    [[nodiscard]] ComputeDevice cpuDevice();
    [[nodiscard]] CpuExecutor& cpuExecutor() noexcept;
    [[nodiscard]] bool profilingEnabled() const noexcept;

    [[nodiscard]] const std::shared_ptr<detail::ContextImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::ContextImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
