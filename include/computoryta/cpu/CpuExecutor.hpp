#pragma once
// CPU 작업자 풀 (cpu). 내부적으로 Axiontela Task::JobSystem 을 쓴다 (공개 헤더에는 노출하지 않는다).
//
//   CpuExecutor exec;                          // 하드웨어 스레드 - 1 개의 작업자 (호출 스레드도 일한다)
//   exec.forRange(n, {}, [&](usize b, usize e) { for (usize i = b; i < e; ++i) out[i] = f(in[i]); });
//   CpuExecutor& shared = CpuExecutor::shared();   // 프로세스 기본 풀 (처음 쓸 때 생성)
//
// 분할 정책
//   - 작업 크기가 sequentialThreshold 미만이면 호출 스레드에서 한 번에 실행한다 (스레드 비용 > 이득).
//   - 자동 청크 크기는 원소 수에만 의존한다 (작업자 수와 무관) → parallel_reduce 결과가 기계마다 같다.
//   - 청크는 작업자들이 원자 카운터로 동적으로 가져간다 → 하이브리드 CPU (P/E 코어) 에서 부하가 고르게 나뉜다.
//   - 중첩 병렬 호출 (작업자 안에서 다시 forRange) 을 지원한다: 호출자는 자기가 가져간 청크와 이미 시작된 청크만
//     기다리므로 교착하지 않고, 새 스레드를 만들지 않는다 (풀 크기 고정).
// 스레드 안전: 모든 함수는 여러 스레드에서 동시에 호출해도 된다. fn 은 예외를 던지지 않는다 (던지면 terminate).

#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

// 소유하지 않는 호출 가능 객체 참조 (C++26 std::function_ref 의 축소판). 호출 중에만 유효.
template <class Sig>
class FunctionRef;

template <class R, class... Args>
class FunctionRef<R(Args...)> {
public:
    template <class F>
        requires(!std::is_same_v<std::remove_cvref_t<F>, FunctionRef> && std::is_invocable_r_v<R, F&, Args...>)
    FunctionRef(F&& f) noexcept // NOLINT(google-explicit-constructor)
        : m_obj(const_cast<void*>(static_cast<const void*>(std::addressof(f)))),
          m_call([](void* o, Args... a) -> R { return (*static_cast<std::remove_reference_t<F>*>(o))(std::forward<Args>(a)...); }) {}

    R operator()(Args... a) const { return m_call(m_obj, std::forward<Args>(a)...); }

private:
    void* m_obj;
    R (*m_call)(void*, Args...);
};

struct PartitionPolicy {
    usize chunkSize = 0;           // 0 = 자동 (원소 수 기준)
    usize minChunkSize = 1024;     // 자동 청크의 최소 크기
    usize sequentialThreshold = 0; // 0 = 자동 (2 * minChunkSize). 원소 수가 이보다 작으면 순차
    u32 maxConcurrency = 0;        // 0 = 풀 전체. 1 이면 순차
};

struct CpuExecutorDesc {
    u32 workerThreads = ~u32{0}; // ~0 = 자동 (하드웨어 스레드 - 1). 0 = 작업자 없음 (모든 작업을 호출 스레드에서)
};

struct CpuExecutorStats {
    u64 parallelRuns = 0;
    u64 sequentialRuns = 0;
    u64 nestedSequentialRuns = 0;
    u64 chunksExecuted = 0;
};

class CpuExecutor {
public:
    explicit CpuExecutor(const CpuExecutorDesc& desc = {});
    ~CpuExecutor();
    CpuExecutor(const CpuExecutor&) = delete;
    CpuExecutor& operator=(const CpuExecutor&) = delete;

    [[nodiscard]] static CpuExecutor& shared();

    [[nodiscard]] u32 workerCount() const noexcept;
    [[nodiscard]] u32 concurrency() const noexcept { return workerCount() + 1; }
    [[nodiscard]] static u32 hardwareThreads() noexcept;
    [[nodiscard]] static u32 physicalCores() noexcept; // 0 = 알 수 없음
    [[nodiscard]] static u32 cacheLineBytes() noexcept;
    [[nodiscard]] bool isWorkerThread() const noexcept;

    // 정책에 따른 청크 크기 · 수 (결정론적 — 작업자 수와 무관)
    [[nodiscard]] static usize chunkSizeFor(usize count, const PartitionPolicy& policy) noexcept;
    [[nodiscard]] static usize chunkCountFor(usize count, const PartitionPolicy& policy) noexcept;

    // [0, count) 를 청크로 나눠 fn(begin, end) 를 병렬 실행하고 끝날 때까지 기다린다.
    void forRange(usize count, const PartitionPolicy& policy, FunctionRef<void(usize, usize)> fn);
    // 청크 번호가 필요한 경우: fn(chunkIndex, begin, end). 청크 경계 = chunkSizeFor(count, policy).
    void forChunks(usize count, const PartitionPolicy& policy, FunctionRef<void(usize, usize, usize)> fn);
    // 서로 독립인 작업들을 병렬 실행하고 기다린다.
    void invoke(std::span<const FunctionRef<void()>> tasks);
    // 기다리지 않는 작업 (큐 · 그래프 내부용). 실행기 파괴 시 남은 작업을 모두 실행한 뒤 멈춘다.
    void spawn(std::function<void()> task);

    [[nodiscard]] CpuExecutorStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
