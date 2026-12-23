// CpuExecutor — Axiontela Task::JobSystem 위의 분할 · 동적 청크 실행
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <axiontela/system/SystemInfo.hpp>
#include <axiontela/task/JobSystem.hpp>

#include <computoryta/cpu/CpuExecutor.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace {
// 지금 이 스레드가 어떤 실행기의 작업자 작업을 실행 중인가
thread_local const void* t_workerOf = nullptr;

struct DepthGuard {
    const void* prevOwner;
    explicit DepthGuard(const void* owner) : prevOwner(t_workerOf) {
        if (owner != nullptr) {
            t_workerOf = owner;
        }
    }
    ~DepthGuard() {
        t_workerOf = prevOwner;
    }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
};

u32 detectHardwareThreads() noexcept {
    u32 n = 0;
    try {
        n = axiontela::system::cpuInfo().logicalCores;
    } catch (...) {
        n = 0;
    }
    if (n == 0) {
        n = std::thread::hardware_concurrency();
    }
    return n == 0 ? 1 : n;
}
} // namespace

struct CpuExecutor::Impl {
    std::unique_ptr<axiontela::JobSystem> jobs;
    axiontela::JobGroup detached;
    u32 workers = 0;
    std::atomic<u64> parallelRuns{0};
    std::atomic<u64> sequentialRuns{0};
    std::atomic<u64> nestedRuns{0};
    std::atomic<u64> chunks{0};

    ~Impl() {
        detached.wait();
        jobs.reset(); // 남은 작업 실행 후 스레드 종료
    }
};

CpuExecutor::CpuExecutor(const CpuExecutorDesc& desc) : m_impl(std::make_unique<Impl>()) {
    u32 workers = desc.workerThreads;
    if (workers == ~u32{0}) {
        const u32 hw = hardwareThreads();
        workers = hw > 1 ? hw - 1 : 0; // 호출 스레드도 일하므로 하나 뺀다 (과다 구독 방지)
    }
    workers = std::min<u32>(workers, axiontela::JobSystem::kMaxWorkers);
    m_impl->jobs = std::make_unique<axiontela::JobSystem>(workers);
    m_impl->workers = m_impl->jobs->workerCount();
}

CpuExecutor::~CpuExecutor() = default;

CpuExecutor& CpuExecutor::shared() {
    static CpuExecutor instance;
    return instance;
}

u32 CpuExecutor::workerCount() const noexcept { return m_impl->workers; }

u32 CpuExecutor::hardwareThreads() noexcept {
    static const u32 n = detectHardwareThreads();
    return n;
}

u32 CpuExecutor::physicalCores() noexcept {
    static const u32 n = [] {
        try {
            return axiontela::system::cpuInfo().physicalCores;
        } catch (...) {
            return u32{0};
        }
    }();
    return n;
}

u32 CpuExecutor::cacheLineBytes() noexcept {
    static const u32 n = [] {
        u32 v = 0;
        try {
            v = axiontela::system::cpuInfo().cacheLineBytes;
        } catch (...) {
            v = 0;
        }
        return v == 0 ? 64u : v;
    }();
    return n;
}

bool CpuExecutor::isWorkerThread() const noexcept { return t_workerOf == m_impl.get(); }

usize CpuExecutor::chunkSizeFor(usize count, const PartitionPolicy& policy) noexcept {
    if (policy.chunkSize != 0) {
        return policy.chunkSize;
    }
    const usize minChunk = std::max<usize>(1, policy.minChunkSize);
    // 원소 수에만 의존: 대략 64 조각, 64 원소 (캐시 라인 · SIMD 폭의 배수) 단위로 올림
    usize c = (count + 63) / 64;
    c = (c + 63) & ~usize{63};
    return std::max(minChunk, c);
}

usize CpuExecutor::chunkCountFor(usize count, const PartitionPolicy& policy) noexcept {
    if (count == 0) {
        return 0;
    }
    const usize size = chunkSizeFor(count, policy);
    return (count + size - 1) / size;
}

namespace {
// 병렬 실행 하나의 공유 상태 (힙). 호출자는 "가져간 청크가 모두 끝날 때" 까지만 기다리고, 아직 시작하지 않은
// 작업자 작업은 기다리지 않는다 — 늦게 시작한 작업은 남은 청크가 없음을 보고 fn 을 건드리지 않고 끝난다.
// 그래서 작업자 안에서의 중첩 병렬 호출도 교착하지 않는다 (Axiontela 0.1.0 의 JobGroup::wait 는 다른 작업을 돕지 않는다).
struct RunState {
    std::atomic<usize> next{0};
    std::atomic<usize> remaining{0};
    usize chunks = 0;
    usize size = 0;
    usize count = 0;
    const FunctionRef<void(usize, usize, usize)>* fn = nullptr; // 호출자가 기다리는 동안만 유효
    std::mutex mutex;
    std::condition_variable cv;
    axiontela::JobGroup group; // 작업자 작업의 소속 (기다리지 않음 — 수명은 shared_ptr 이 보장)

    usize runChunks() {
        usize done = 0;
        for (;;) {
            const usize c = next.fetch_add(1, std::memory_order_relaxed);
            if (c >= chunks) {
                break;
            }
            const usize b = c * size;
            (*fn)(c, b, std::min(count, b + size));
            ++done;
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard lock(mutex);
                cv.notify_all();
            }
        }
        return done;
    }
};
} // namespace

void CpuExecutor::forChunks(usize count, const PartitionPolicy& policy, FunctionRef<void(usize, usize, usize)> fn) {
    if (count == 0) {
        return;
    }
    const usize size = chunkSizeFor(count, policy);
    const usize chunks = (count + size - 1) / size;
    const usize threshold = policy.sequentialThreshold != 0 ? policy.sequentialThreshold : 2 * std::max<usize>(1, policy.minChunkSize);
    if (m_impl->workers == 0 || chunks <= 1 || count < threshold || policy.maxConcurrency == 1) {
        m_impl->sequentialRuns.fetch_add(1, std::memory_order_relaxed);
        for (usize c = 0; c < chunks; ++c) {
            const usize b = c * size;
            fn(c, b, std::min(count, b + size));
        }
        m_impl->chunks.fetch_add(chunks, std::memory_order_relaxed);
        return;
    }
    if (isWorkerThread()) {
        m_impl->nestedRuns.fetch_add(1, std::memory_order_relaxed);
    }
    m_impl->parallelRuns.fetch_add(1, std::memory_order_relaxed);
    u32 tasks = static_cast<u32>(std::min<usize>(chunks, static_cast<usize>(m_impl->workers) + 1));
    if (policy.maxConcurrency != 0) {
        tasks = std::min(tasks, policy.maxConcurrency);
    }
    auto st = std::make_shared<RunState>();
    st->chunks = chunks;
    st->size = size;
    st->count = count;
    st->remaining.store(chunks, std::memory_order_relaxed);
    st->fn = &fn;
    Impl* impl = m_impl.get();
    for (u32 t = 1; t < tasks; ++t) {
        m_impl->jobs->submit(st->group, [st, impl] {
            DepthGuard guard(impl);
            impl->chunks.fetch_add(st->runChunks(), std::memory_order_relaxed);
        });
    }
    {
        DepthGuard guard(nullptr);
        m_impl->chunks.fetch_add(st->runChunks(), std::memory_order_relaxed);
    }
    std::unique_lock lock(st->mutex);
    st->cv.wait(lock, [&] { return st->remaining.load(std::memory_order_acquire) == 0; });
}

void CpuExecutor::forRange(usize count, const PartitionPolicy& policy, FunctionRef<void(usize, usize)> fn) {
    forChunks(count, policy, [&fn](usize, usize b, usize e) { fn(b, e); });
}

void CpuExecutor::invoke(std::span<const FunctionRef<void()>> tasks) {
    PartitionPolicy p;
    p.chunkSize = 1;
    p.sequentialThreshold = 2;
    forChunks(tasks.size(), p, [&tasks](usize c, usize, usize) { tasks[c](); });
}

void CpuExecutor::spawn(std::function<void()> task) {
    Impl* impl = m_impl.get();
    m_impl->jobs->submit(m_impl->detached, [task = std::move(task), impl] {
        DepthGuard guard(impl);
        task();
    });
}

CpuExecutorStats CpuExecutor::stats() const noexcept {
    CpuExecutorStats s;
    s.parallelRuns = m_impl->parallelRuns.load(std::memory_order_relaxed);
    s.sequentialRuns = m_impl->sequentialRuns.load(std::memory_order_relaxed);
    s.nestedSequentialRuns = m_impl->nestedRuns.load(std::memory_order_relaxed);
    s.chunksExecuted = m_impl->chunks.load(std::memory_order_relaxed);
    return s;
}

COMPUTORYTA_NAMESPACE_END
