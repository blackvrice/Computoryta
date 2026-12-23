#pragma once
// 연산 성능 측정 (profiling).
//
//   ComputeProfiler profiler;
//   {
//       ScopedProfile p(&profiler, "blur", {.elements = n, .bytes = n * 8});   // CPU 구간
//       blur(...);
//   }
//   profileSubmission(&profiler, "gpu_add", event, {.elements = n});        // 제출 완료 시 측정값 (GPU 타임스탬프 포함)
//   for (const ProfileSummary& s : profiler.summary()) std::println("{} {} ns", s.name, s.averageNs);
//
// 비활성화: COMPUTORYTA_ENABLE_PROFILING=OFF 빌드에서는 ScopedProfile · profileSubmission 이 빈 인라인 함수가 되고,
//           큐는 타임스탬프를 기록하지 않는다 (런타임 오버헤드 없음). 켜진 빌드에서도 profiler == nullptr 이면 분기 하나뿐.
// 스레드 안전: ComputeProfiler 의 모든 함수는 동시에 호출해도 된다 (내부 잠금).

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <computoryta/core/Config.hpp>
#include <computoryta/core/Types.hpp>
#include <computoryta/device/DeviceInfo.hpp>
#include <computoryta/simd/SimdFeatures.hpp>
#include <computoryta/synchronization/ComputeEvent.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

struct ProfileTags {
    u64 elements = 0;
    u64 bytes = 0;                                     // 처리한 메모리 바이트 (대역폭 계산용)
    ComputeBackend backend = ComputeBackend::Cpu;
    std::optional<SimdBackend> simd;
};

struct ProfileRecord {
    std::string name;
    ComputeBackend backend = ComputeBackend::Cpu;
    std::optional<SimdBackend> simd;
    u64 totalNs = 0;
    u64 cpuNs = 0;                 // 호스트 실행 시간
    std::optional<u64> gpuNs;      // 장치 타임스탬프
    u64 queueWaitNs = 0;
    u64 transferBytes = 0;         // 업로드 + 다운로드
    u64 elements = 0;
    u64 bytes = 0;
    u32 kernelCount = 0;
};

struct ProfileSummary {
    std::string name;
    u64 count = 0;
    u64 totalNs = 0;
    u64 minNs = 0;
    u64 maxNs = 0;
    f64 averageNs = 0.0;
    std::optional<f64> averageGpuNs;
    f64 elementsPerSecond = 0.0;   // 처리량 (총 원소 / 총 시간)
    f64 bytesPerSecond = 0.0;      // 메모리 대역폭
    u64 kernelCount = 0;
};

class ComputeProfiler {
public:
    void record(ProfileRecord record);
    [[nodiscard]] std::vector<ProfileRecord> records() const;
    [[nodiscard]] std::vector<ProfileSummary> summary() const;
    [[nodiscard]] std::string toCsv() const;
    void clear();

private:
    mutable std::mutex m_mutex;
    std::vector<ProfileRecord> m_records;
};

#if COMPUTORYTA_PROFILING_ENABLED
class ScopedProfile {
public:
    ScopedProfile(ComputeProfiler* profiler, const char* name, ProfileTags tags = {}) noexcept
        : m_profiler(profiler), m_name(name), m_tags(tags) {
        if (m_profiler != nullptr) {
            m_start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedProfile() {
        if (m_profiler != nullptr) {
            const auto ns = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m_start).count());
            ProfileRecord r;
            r.name = m_name;
            r.backend = m_tags.backend;
            r.simd = m_tags.simd;
            r.totalNs = ns;
            r.cpuNs = ns;
            r.elements = m_tags.elements;
            r.bytes = m_tags.bytes;
            m_profiler->record(std::move(r));
        }
    }
    ScopedProfile(const ScopedProfile&) = delete;
    ScopedProfile& operator=(const ScopedProfile&) = delete;

private:
    ComputeProfiler* m_profiler;
    const char* m_name;
    ProfileTags m_tags;
    std::chrono::steady_clock::time_point m_start{};
};

// 제출이 끝나면 SubmissionTimings 를 기록한다 (Event 의 완료 콜백).
void profileSubmission(ComputeProfiler* profiler, std::string name, const ComputeEvent& event, ProfileTags tags = {});
#else
class ScopedProfile {
public:
    ScopedProfile(ComputeProfiler*, const char*, ProfileTags = {}) noexcept {}
};
inline void profileSubmission(ComputeProfiler*, std::string, const ComputeEvent&, ProfileTags = {}) {}
#endif

COMPUTORYTA_NAMESPACE_END
