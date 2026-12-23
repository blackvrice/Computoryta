#pragma once
// 내부 구현 공용 선언 — 백엔드 인터페이스와 핸들 뒤의 상태 객체. 공개 헤더가 아니다.
//
// 소유 관계 (순환 없음)
//   ComputeDevice → DeviceImpl ─┬→ DeviceCore (백엔드: ID3D12Device · CPU 실행기 …)
//                               └→ 기본 QueueImpl · 커널 레지스트리
//   ComputeBuffer → BufferImpl → DeviceCore
//   ComputeKernel → KernelImpl → DeviceCore
//   ComputeQueue  → QueueImpl  → DeviceCore     (DeviceCore 는 큐를 weak_ptr 로만 안다)
//   제출 (Submission) → 명령 스냅샷 → BufferImpl · KernelImpl   (사용 중 해제 방지)

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <computoryta/buffer/ComputeBuffer.hpp>
#include <computoryta/core/Config.hpp>
#include <computoryta/core/Error.hpp>
#include <computoryta/cpu/CpuExecutor.hpp>
#include <computoryta/device/ComputeContext.hpp>
#include <computoryta/device/ComputeDevice.hpp>
#include <computoryta/device/DeviceInfo.hpp>
#include <computoryta/interop/NativeHandles.hpp>
#include <computoryta/kernel/ComputeKernel.hpp>
#include <computoryta/queue/ComputeCommandList.hpp>
#include <computoryta/queue/ComputeQueue.hpp>
#include <computoryta/synchronization/ComputeEvent.hpp>
#include <computoryta/synchronization/ComputeFence.hpp>

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

using Clock = std::chrono::steady_clock;

[[nodiscard]] inline u64 nanosSince(Clock::time_point t0, Clock::time_point t1 = Clock::now()) noexcept {
    return t1 <= t0 ? 0 : static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

// ---------------------------------------------------------------------------------------------- Event · Fence
struct EventState {
    std::mutex mutex;
    std::condition_variable cv;
    EventStatus status = EventStatus::Pending;
    ComputeError error;
    std::vector<ComputeEvent::Callback> callbacks;
    std::optional<SubmissionTimings> timings;
    std::function<bool()> cancelHook; // 대기열에서 빼는 데 성공하면 true (큐가 설정)
    bool settled = false;             // 끝났고 완료 콜백까지 모두 돌았다 — ComputeEvent::wait 는 이것을 기다린다

    // 사용자 대기 조건: 콜백까지 끝남. 단, 이 Event 의 콜백 안에서 부른 wait 는 끝남만 확인한다 (교착 방지)
    [[nodiscard]] bool waitSatisfied() const noexcept;

    void setRunning();
    // 한 번만 효과가 있다. 콜백은 잠금 밖에서 호출한다.
    void finish(EventStatus final, ComputeError err = {}, std::optional<SubmissionTimings> t = std::nullopt);
    void finish(const Status& s, std::optional<SubmissionTimings> t = std::nullopt) {
        if (s) {
            finish(EventStatus::Completed, {}, std::move(t));
        } else {
            finish(EventStatus::Failed, s.error(), std::move(t));
        }
    }
    [[nodiscard]] Status result() const; // 잠금을 잡은 상태에서
};

struct FenceState {
    std::mutex mutex;
    std::condition_variable cv;
    u64 value = 0;
    void signal(u64 v);
    bool waitUntil(u64 v, std::optional<Clock::time_point> deadline);
};

// ---------------------------------------------------------------------------------------------- 장치 · 리소스
struct DeviceCore;

struct BufferImpl {
    std::shared_ptr<DeviceCore> device;
    ComputeBufferDesc desc;
    std::mutex mapMutex;
    bool mapped = false;

    BufferImpl(std::shared_ptr<DeviceCore> dev, ComputeBufferDesc d) : device(std::move(dev)), desc(std::move(d)) {}
    virtual ~BufferImpl();
    BufferImpl(const BufferImpl&) = delete;
    BufferImpl& operator=(const BufferImpl&) = delete;

    // 호스트에서 접근 가능한 포인터 (CPU 장치 · 호스트에서 보이는 GPU 메모리), 그 밖 nullptr
    [[nodiscard]] virtual std::byte* hostPointer() noexcept = 0;
    [[nodiscard]] virtual NativeBufferHandle native() noexcept = 0;
};

struct KernelImpl {
    std::shared_ptr<DeviceCore> device;
    std::string name;
    u32 bufferCount = 0;
    u32 constantBytes = 0;
    std::array<u32, 3> workgroupSize{1, 1, 1};
    ShaderFormat shaderFormat = ShaderFormat::None;
    CpuKernelFunction cpuFunction;

    explicit KernelImpl(std::shared_ptr<DeviceCore> dev) : device(std::move(dev)) {}
    virtual ~KernelImpl() = default;
    KernelImpl(const KernelImpl&) = delete;
    KernelImpl& operator=(const KernelImpl&) = delete;
};

// 기록된 명령 (백엔드 중립, 검증 완료)
struct ResolvedView {
    std::shared_ptr<BufferImpl> buffer;
    u64 offset = 0;
    u64 size = 0;
};

struct Command {
    CommandType type = CommandType::Barrier;
    ResolvedView src;                 // Copy · Read · DispatchIndirect 의 args
    ResolvedView dst;                 // Copy · Fill · Write
    u32 fillValue = 0;
    std::vector<std::byte> data;      // Write
    std::byte* readTarget = nullptr;  // Read
    std::shared_ptr<KernelImpl> kernel;
    std::vector<ResolvedView> bindings;
    std::vector<std::byte> constants;
    DispatchSize groups;
};

using CommandSnapshot = std::shared_ptr<const std::vector<Command>>;

struct CommandListImpl {
    std::shared_ptr<DeviceCore> device;
    std::shared_ptr<std::vector<Command>> commands = std::make_shared<std::vector<Command>>();

    explicit CommandListImpl(std::shared_ptr<DeviceCore> dev) : device(std::move(dev)) {}
    std::vector<Command>& mutableCommands(); // 제출 스냅샷이 공유 중이면 복사 (COW)
};

// ---------------------------------------------------------------------------------------------- 큐
struct Submission {
    enum class Kind { Commands, SignalFence, WaitFence };
    Kind kind = Kind::Commands;
    CommandSnapshot commands;
    std::shared_ptr<EventState> event;
    std::vector<ComputeEvent> waits;
    std::shared_ptr<FenceState> fence;
    u64 fenceValue = 0;
    Clock::time_point submitTime{};
    const char* label = nullptr;
    std::atomic<bool> cancelled{false};
};

// 모든 백엔드 큐의 공통 부분: 제출 대기열 + 제출 스레드 (의존 Event · Fence 대기 → execute).
struct QueueImpl : std::enable_shared_from_this<QueueImpl> {
    std::shared_ptr<DeviceCore> device;

    explicit QueueImpl(std::shared_ptr<DeviceCore> dev);
    virtual ~QueueImpl();
    QueueImpl(const QueueImpl&) = delete;
    QueueImpl& operator=(const QueueImpl&) = delete;

    void start();     // 파생 생성자 끝에서 호출 (제출 스레드 시작)
    void shutdown();  // 파생 소멸자 처음에 호출 (남은 제출을 모두 처리하고 스레드 종료)

    ComputeEvent submit(const ComputeCommandList& commands, const SubmitInfo& info);
    ComputeEvent signal(const ComputeFence& fence, u64 value);
    Status wait(const ComputeFence& fence, u64 value);
    Status waitIdle();

    // 백엔드: 명령을 실행한다. 완료 (성공 · 실패) 시 반드시 sub.event->finish 를 부른다.
    // CPU 는 동기적으로 끝내고, GPU 는 장치에 넘긴 뒤 반환하고 완료 스레드가 finish 한다.
    virtual void execute(const std::shared_ptr<Submission>& sub) = 0;
    [[nodiscard]] virtual bool supportsCancelQueued() const noexcept { return true; }

    std::atomic<bool> profiling{false};

private:
    void loop();
    std::shared_ptr<Submission> enqueue(std::shared_ptr<Submission> sub);

    std::thread m_thread;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::deque<std::shared_ptr<Submission>> m_pending;
    bool m_stopping = false;
    bool m_started = false;
    std::shared_ptr<EventState> m_lastEvent; // 마지막으로 execute 한 제출 (Signal 순서용)
    std::vector<std::shared_ptr<EventState>> m_inflight;
};

// 백엔드 장치 핵심 객체
struct DeviceCore : std::enable_shared_from_this<DeviceCore> {
    ComputeDeviceInfo info;
    bool profiling = false;

    // 메모리 통계 (Buffer 생성 · 소멸 시 갱신)
    std::atomic<u64> allocatedBytes{0};
    std::atomic<u64> peakBytes{0};
    std::atomic<u64> bufferCount{0};
    std::atomic<u64> totalAllocations{0};
    void trackAlloc(u64 bytes) noexcept;
    void trackFree(u64 bytes) noexcept;

    // 이 장치의 큐들 (waitIdle)
    std::mutex queuesMutex;
    std::vector<std::weak_ptr<QueueImpl>> queues;
    void registerQueue(const std::shared_ptr<QueueImpl>& q);

    virtual ~DeviceCore() = default;
    virtual ComputeResult<std::shared_ptr<BufferImpl>> createBuffer(const ComputeBufferDesc& desc) = 0;
    virtual ComputeResult<std::shared_ptr<KernelImpl>> createKernel(const ComputeKernelDesc& desc) = 0;
    virtual ComputeResult<std::shared_ptr<KernelImpl>> createBuiltinKernel(BuiltinKernel kernel) = 0;
    virtual ComputeResult<std::shared_ptr<QueueImpl>> createQueue() = 0;
    [[nodiscard]] virtual bool isLost() const noexcept { return false; }
    [[nodiscard]] virtual NativeHandles nativeHandles() const noexcept { return {info.backend, nullptr, nullptr, nullptr}; }
    virtual void queryMemoryBudget(DeviceMemoryStats&) const {}
};

struct DeviceImpl {
    std::shared_ptr<DeviceCore> core;
    std::mutex mutex;
    std::shared_ptr<QueueImpl> defaultQueue;
    std::map<std::string, ComputeKernel, std::less<>> registry;
    std::array<std::shared_ptr<KernelImpl>, kBuiltinKernelCount> builtins{};
};

// ---------------------------------------------------------------------------------------------- 백엔드 공급자
struct BackendProvider {
    virtual ~BackendProvider() = default;
    [[nodiscard]] virtual ComputeBackend backend() const noexcept = 0;
    // 장치를 탐색해 out 에 추가 (index 는 호출자가 채운다)
    virtual BackendStatus probe(const ComputeContextDesc& desc, std::vector<ComputeDeviceInfo>& out) = 0;
    virtual ComputeResult<std::shared_ptr<DeviceCore>> createDevice(const ComputeDeviceInfo& info, const ComputeContextDesc& desc) = 0;
};

std::unique_ptr<BackendProvider> createCpuProvider(std::shared_ptr<CpuExecutor> executor);
#if COMPUTORYTA_HAS_D3D12
std::unique_ptr<BackendProvider> createD3D12Provider();
#endif

struct ContextImpl {
    ComputeContextDesc desc;
    std::shared_ptr<CpuExecutor> executor;
    std::vector<std::unique_ptr<BackendProvider>> providers; // ComputeBackend 값 순
    std::vector<ComputeDeviceInfo> devices;
    std::vector<BackendProvider*> deviceProvider;            // devices 와 같은 순
    std::vector<BackendStatus> statuses;
    std::mutex mutex;
    std::vector<std::shared_ptr<DeviceImpl>> deviceCache;
};

// ---------------------------------------------------------------------------------------------- 공용 도우미
// 명령 실행 중 호스트 포인터로 Buffer 구간에 접근 (CPU 장치 · 호스트에서 보이는 메모리)
[[nodiscard]] inline std::byte* hostSpan(const ResolvedView& v) noexcept {
    std::byte* base = v.buffer->hostPointer();
    return base == nullptr ? nullptr : base + v.offset;
}

// 예외를 경계에서 Status 로
template <class Fn>
Status guarded(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return makeError(ErrorCode::OutOfMemory, "out of host memory");
    } catch (const std::exception& e) {
        return makeError(ErrorCode::Internal, std::string("internal exception: ") + e.what());
    } catch (...) {
        return makeError(ErrorCode::Internal, "unknown internal exception");
    }
}

[[nodiscard]] ComputeKernelDesc builtinCpuKernelDesc(BuiltinKernel kernel);

} // namespace detail
COMPUTORYTA_NAMESPACE_END
