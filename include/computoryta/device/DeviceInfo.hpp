#pragma once
// 백엔드 · 장치 정보 · 기능 (device).
//
//   for (const ComputeDeviceInfo& d : context.devices())
//       std::println("{} [{}] {} MiB", d.name, toString(d.backend), d.dedicatedMemoryBytes >> 20);
//
// 값은 실제로 조회한 결과다. 알 수 없는 값은 0 이고, 기능 플래그는 구현 · 검증된 경로가 있을 때만 true.

#include <array>
#include <string>
#include <string_view>

#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

// ★ 값은 C ABI 와 같다.
enum class ComputeBackend : u32 {
    Cpu = 0,
    D3D12 = 1,
    Vulkan = 2,
    Metal = 3,
};
inline constexpr u32 kComputeBackendCount = 4;

enum class BackendMask : u32 {
    None = 0,
    Cpu = 1u << 0,
    D3D12 = 1u << 1,
    Vulkan = 1u << 2,
    Metal = 1u << 3,
    AllGpu = D3D12 | Vulkan | Metal,
    All = Cpu | AllGpu,
};
COMPUTORYTA_FLAGS(BackendMask)

[[nodiscard]] constexpr BackendMask toMask(ComputeBackend b) noexcept { return static_cast<BackendMask>(1u << static_cast<u32>(b)); }

[[nodiscard]] constexpr std::string_view toString(ComputeBackend b) noexcept {
    switch (b) {
    case ComputeBackend::Cpu: return "CPU";
    case ComputeBackend::D3D12: return "D3D12";
    case ComputeBackend::Vulkan: return "Vulkan";
    case ComputeBackend::Metal: return "Metal";
    }
    return "Unknown";
}

enum class DeviceType : u32 {
    Unknown = 0,
    Cpu = 1,
    DiscreteGpu = 2,
    IntegratedGpu = 3,
    SoftwareGpu = 4, // 예: Microsoft Basic Render Driver (WARP)
};

[[nodiscard]] constexpr std::string_view toString(DeviceType t) noexcept {
    switch (t) {
    case DeviceType::Unknown: return "Unknown";
    case DeviceType::Cpu: return "CPU";
    case DeviceType::DiscreteGpu: return "DiscreteGPU";
    case DeviceType::IntegratedGpu: return "IntegratedGPU";
    case DeviceType::SoftwareGpu: return "SoftwareGPU";
    }
    return "Unknown";
}

// 백엔드 빌드 · 런타임 상태. available == false 면 reason 에 이유가 적힌다.
struct BackendStatus {
    ComputeBackend backend = ComputeBackend::Cpu;
    bool compiled = false;   // 이 바이너리에 백엔드 코드가 들어 있는가
    bool available = false;  // 런타임 초기화 · 장치 탐색이 성공했는가
    u32 deviceCount = 0;
    std::string reason;
};

struct ComputeCapabilities {
    bool asyncExecution = false;          // submit 이 호출 스레드를 막지 않음
    bool hostVisibleDeviceMemory = false; // ComputeMemoryUsage::Shared 지원 (UMA · 캐시 일관)
    bool unifiedMemory = false;           // 장치가 호스트와 물리 메모리를 공유 (UMA)
    bool timestampQueries = false;        // 장치 측 실행 시간 측정
    bool indirectDispatch = false;
    bool cancelQueued = false;            // 시작 전 제출의 취소
    bool cancelRunning = false;           // 실행 중 제출의 취소 (0.1.0 의 백엔드는 모두 false)
    bool fp16 = false;
    bool fp64 = false;
    bool int64 = false;
    bool waveOps = false;
    u32 waveLaneCountMin = 0;
    u32 waveLaneCountMax = 0;
    std::array<u32, 3> maxWorkgroupSize{0, 0, 0};
    u32 maxWorkgroupInvocations = 0;
    std::array<u32, 3> maxDispatchGroups{0, 0, 0};
    u32 maxBoundBuffers = 0;
    u32 maxConstantBytes = 0;
    u64 maxBufferBytes = 0;
    u32 minBufferAlignment = 0;
    u64 timestampFrequencyHz = 0;         // 0 = 측정 불가
};

struct ComputeDeviceInfo {
    ComputeBackend backend = ComputeBackend::Cpu;
    DeviceType type = DeviceType::Unknown;
    u32 index = 0;          // ComputeContext::devices() 안의 위치
    u32 backendIndex = 0;   // 백엔드 안의 어댑터 순번
    std::string name;
    std::string vendor;
    u32 vendorId = 0;
    u32 deviceId = 0;
    u64 luid = 0;           // Windows 어댑터 LUID (다른 API 와 같은 장치인지 비교용), 그 밖 0
    u64 dedicatedMemoryBytes = 0;
    u64 sharedMemoryBytes = 0;
    u32 computeUnits = 0;   // CPU: 논리 코어, GPU: 알 수 없으면 0
    ComputeCapabilities caps;
};

COMPUTORYTA_NAMESPACE_END
