#pragma once
// 비동기 제출의 완료 상태 (synchronization).
//
//   ComputeEvent ev = queue.submit(cmd);                 // 즉시 반환
//   ev.onComplete([](const Status& s) { ... });          // 완료 스레드에서 호출 (이미 끝났으면 호출 스레드에서 즉시)
//   if (ev.poll() == EventStatus::Pending) { ... }
//   if (auto s = ev.waitFor(std::chrono::milliseconds(100)); !s && s.error().code == ErrorCode::Timeout) { ... }
//   COMPUTORYTA_TRY(ev.wait());                          // 실패한 제출이면 그 오류
//
//   waitAll(events) · waitAny(events, timeout)
//
// 취소: cancel() 은 아직 시작하지 않은 제출만 취소한다 (caps.cancelQueued). 실행 중이거나 GPU 에 넘어간 제출은
//       Unsupported 를 돌려준다 — GPU 작업은 제출 뒤 즉시 취소할 수 있다고 가정하지 않는다.
// 스레드 안전: 모든 함수는 여러 스레드에서 동시에 호출해도 된다. 콜백 안에서 같은 Event 를 wait 해도 된다.

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct EventState;
}

enum class EventStatus : u32 {
    Pending = 0,   // 대기열에 있음
    Running = 1,   // 장치에서 실행 중
    Completed = 2, // 성공
    Failed = 3,    // 오류 (wait() 가 돌려줌)
    Cancelled = 4,
};

[[nodiscard]] constexpr bool isFinished(EventStatus s) noexcept {
    return s == EventStatus::Completed || s == EventStatus::Failed || s == EventStatus::Cancelled;
}

// 제출 하나의 측정값 (나노초). 프로파일링이 꺼져 있거나 측정할 수 없는 항목은 std::nullopt.
struct SubmissionTimings {
    u64 queueWaitNs = 0;               // submit → 실행 시작
    u64 executionNs = 0;               // 실행 시작 → 완료 (호스트 시계)
    u64 totalNs = 0;                   // submit → 완료
    std::optional<u64> deviceNs;       // GPU 타임스탬프로 잰 장치 실행 시간 (지원 장치 + 프로파일링 켬)
    u64 bytesUploaded = 0;
    u64 bytesDownloaded = 0;
    u64 bytesCopied = 0;
    u32 dispatchCount = 0;
};

class ComputeEvent {
public:
    using Clock = std::chrono::steady_clock;
    using Callback = std::function<void(const Status&)>;

    ComputeEvent() = default;
    explicit ComputeEvent(std::shared_ptr<detail::EventState> state) noexcept : m_state(std::move(state)) {}

    // 이미 완료된 (또는 실패한) Event — 즉시 돌려줄 결과가 있는 API 용
    [[nodiscard]] static ComputeEvent completed();
    [[nodiscard]] static ComputeEvent failed(ComputeError error);

    [[nodiscard]] bool valid() const noexcept { return m_state != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] EventStatus poll() const noexcept;
    Status wait() const;
    Status waitFor(std::chrono::nanoseconds timeout) const;
    Status waitUntil(Clock::time_point deadline) const;

    // 완료 시 한 번 호출. 이미 끝났으면 호출 스레드에서 즉시. 콜백은 예외를 던지지 않는다 (던지면 무시된다).
    // 보장: wait() · waitFor() 는 등록된 콜백이 모두 끝난 뒤 돌아온다. poll() 은 콜백 실행 중에도 끝남을 보고할 수 있다.
    void onComplete(Callback callback) const;

    Status cancel() const;

    [[nodiscard]] std::optional<SubmissionTimings> timings() const;

    [[nodiscard]] const std::shared_ptr<detail::EventState>& state() const noexcept { return m_state; }

private:
    std::shared_ptr<detail::EventState> m_state;
};

// 모두 끝날 때까지 (timeout 이 있으면 그때까지). 실패한 Event 가 있으면 첫 번째 실패의 오류.
Status waitAll(std::span<const ComputeEvent> events,
    std::optional<std::chrono::nanoseconds> timeout = std::nullopt);
// 하나라도 끝나면 그 위치. 시간 초과면 Timeout. 빈 목록은 InvalidArgument.
ComputeResult<usize> waitAny(std::span<const ComputeEvent> events,
    std::optional<std::chrono::nanoseconds> timeout = std::nullopt);

COMPUTORYTA_NAMESPACE_END
