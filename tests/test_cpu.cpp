// CPU 병렬 연산 — 실행기 · parallel_* 알고리즘 · 분할 정책 · 중첩 · 결정론
#include <algorithm>
#include <atomic>
#include <numeric>
#include <random>
#include <set>
#include <thread>

#include <computoryta/Computoryta.hpp>

#include "TestFramework.hpp"

using namespace computoryta;

namespace {
CpuExecutor& exec() {
    static CpuExecutor e(CpuExecutorDesc{4});
    return e;
}
} // namespace

TEST_CASE("executor: hardware detection and worker count") {
    CHECK(CpuExecutor::hardwareThreads() >= 1);
    CHECK(CpuExecutor::cacheLineBytes() >= 32);
    CHECK(exec().workerCount() == 4);
    CHECK(exec().concurrency() == 5);
    CpuExecutor none(CpuExecutorDesc{0});
    CHECK(none.workerCount() == 0);
    std::atomic<int> sum{0};
    none.forRange(10000, {}, [&](usize b, usize e) { sum += static_cast<int>(e - b); });
    CHECK(sum == 10000);
    std::printf("    hardware threads %u, physical cores %u, cache line %u\n", CpuExecutor::hardwareThreads(), CpuExecutor::physicalCores(),
        CpuExecutor::cacheLineBytes());
}

TEST_CASE("partitioning: chunk size policy is deterministic and covers the range") {
    PartitionPolicy p;
    CHECK(CpuExecutor::chunkSizeFor(100, p) >= 100); // 작은 작업은 한 청크
    CHECK(CpuExecutor::chunkCountFor(100, p) == 1);
    CHECK(CpuExecutor::chunkCountFor(0, p) == 0);
    const usize n = 10'000'000;
    const usize cs = CpuExecutor::chunkSizeFor(n, p);
    CHECK(cs >= p.minChunkSize);
    CHECK(CpuExecutor::chunkCountFor(n, p) == (n + cs - 1) / cs);
    PartitionPolicy manual;
    manual.chunkSize = 777;
    CHECK(CpuExecutor::chunkSizeFor(n, manual) == 777);
    // forChunks 가 모든 원소를 정확히 한 번 덮는다
    std::vector<std::atomic<u8>> hit(123457);
    PartitionPolicy small;
    small.chunkSize = 1000;
    small.sequentialThreshold = 1;
    exec().forChunks(hit.size(), small, [&](usize c, usize b, usize e) {
        CHECK(b == c * 1000);
        for (usize i = b; i < e; ++i) {
            hit[i].fetch_add(1);
        }
    });
    CHECK(std::all_of(hit.begin(), hit.end(), [](const std::atomic<u8>& v) { return v.load() == 1; }));
}

TEST_CASE("small work runs sequentially on the calling thread") {
    const auto before = exec().stats();
    const auto caller = std::this_thread::get_id();
    bool sameThread = true;
    exec().forRange(100, {}, [&](usize, usize) { sameThread &= std::this_thread::get_id() == caller; });
    CHECK(sameThread);
    CHECK(exec().stats().sequentialRuns > before.sequentialRuns);
    PartitionPolicy one;
    one.maxConcurrency = 1;
    exec().forRange(1'000'000, one, [&](usize, usize) { sameThread &= std::this_thread::get_id() == caller; });
    CHECK(sameThread);
}

TEST_CASE("large work uses worker threads") {
    std::mutex m;
    std::set<std::thread::id> ids;
    PartitionPolicy p;
    p.chunkSize = 64;
    exec().forRange(64 * 400, p, [&](usize, usize) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        std::lock_guard lock(m);
        ids.insert(std::this_thread::get_id());
    });
    CHECK(ids.size() > 1);
}

TEST_CASE("parallel_for / for_each / for_range") {
    std::vector<u32> v(1'000'003, 0);
    parallel_for(exec(), 0, v.size(), [&](usize i) { v[i] = static_cast<u32>(i * 3); });
    bool ok = true;
    for (usize i = 0; i < v.size(); ++i) {
        ok &= v[i] == i * 3;
    }
    CHECK(ok);
    parallel_for_each(exec(), std::span(v), [](u32& x) { x += 1; });
    CHECK(v[10] == 31);
    std::atomic<u64> total{0};
    parallel_for_range(exec(), v.size(), [&](usize b, usize e) { total += e - b; });
    CHECK(total == v.size());
    parallel_for(exec(), 5, 5, [&](usize) { CHECK(false); }); // 빈 범위
}

TEST_CASE("parallel_transform: unary, binary and size errors") {
    std::vector<f32> a(100000), b(100000), out(100000);
    std::iota(a.begin(), a.end(), 0.0f);
    std::fill(b.begin(), b.end(), 2.0f);
    CHECK_OK(parallel_transform(exec(), std::span<const f32>(a), std::span(out), [](f32 x) { return x * 2.0f; }));
    CHECK(out[12345] == 24690.0f);
    CHECK_OK(parallel_transform(exec(), std::span<const f32>(a), std::span<const f32>(b), std::span(out), [](f32 x, f32 y) { return x - y; }));
    CHECK(out[7] == 5.0f);
    std::vector<f32> tiny(3);
    CHECK_ERR(parallel_transform(exec(), std::span<const f32>(a), std::span(tiny), [](f32 x) { return x; }), ErrorCode::InvalidArgument);
}

TEST_CASE("parallel_reduce: correct and deterministic across thread counts") {
    const usize n = 3'000'001;
    std::vector<f64> v(n);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<f64> d(-1.0, 1.0);
    for (auto& x : v) {
        x = d(rng);
    }
    auto run = [&](CpuExecutor& ex) {
        return parallel_reduce(
            ex, n, 0.0,
            [&](usize b, usize e) {
                f64 s = 0.0;
                for (usize i = b; i < e; ++i) {
                    s += v[i];
                }
                return s;
            },
            [](f64 x, f64 y) { return x + y; });
    };
    CpuExecutor one(CpuExecutorDesc{0});
    CpuExecutor many(CpuExecutorDesc{7});
    const f64 r1 = run(one);
    const f64 r2 = run(many);
    const f64 r3 = run(exec());
    CHECK(r1 == r2); // 청크 경계가 원소 수에만 의존하므로 비트 단위로 같다
    CHECK(r2 == r3);
    f64 ref = 0.0;
    for (f64 x : v) {
        ref += x;
    }
    CHECK(cpty_test::near(r1, ref, 1e-9, 1e-9));
    const u64 cnt = parallel_reduce(exec(), usize{0}, u64{5}, [](usize, usize) { return u64{1}; }, std::plus<>{});
    CHECK(cnt == 5);
}

TEST_CASE("parallel_scan: inclusive and exclusive match std::") {
    std::vector<i64> in(1'234'567);
    for (usize i = 0; i < in.size(); ++i) {
        in[i] = static_cast<i64>(i % 13) - 6;
    }
    std::vector<i64> out(in.size()), ref(in.size());
    CHECK_OK(parallel_scan(exec(), std::span<const i64>(in), std::span(out), i64{0}, std::plus<>{}, ScanType::Inclusive));
    std::inclusive_scan(in.begin(), in.end(), ref.begin());
    CHECK(out == ref);
    CHECK_OK(parallel_scan(exec(), std::span<const i64>(in), std::span(out), i64{100}, std::plus<>{}, ScanType::Exclusive));
    std::exclusive_scan(in.begin(), in.end(), ref.begin(), i64{100});
    CHECK(out == ref);
    // 제자리 스캔
    std::vector<i64> inplace = in;
    CHECK_OK(parallel_scan(exec(), std::span<const i64>(inplace), std::span(inplace), i64{0}, std::plus<>{}));
    std::inclusive_scan(in.begin(), in.end(), ref.begin());
    CHECK(inplace == ref);
}

TEST_CASE("parallel_sort and parallel_stable_sort") {
    std::vector<u32> v(2'000'000);
    std::mt19937 rng(7);
    for (auto& x : v) {
        x = static_cast<u32>(rng());
    }
    auto ref = v;
    std::sort(ref.begin(), ref.end());
    parallel_sort(exec(), std::span(v));
    CHECK(v == ref);
    parallel_sort(exec(), std::span(v), std::greater<>{});
    CHECK(std::is_sorted(v.begin(), v.end(), std::greater<>{}));
    // 안정 정렬: 같은 키의 원래 순서 유지
    std::vector<std::pair<u32, u32>> pairs(500000);
    for (u32 i = 0; i < pairs.size(); ++i) {
        pairs[i] = {rng() % 100, i};
    }
    parallel_stable_sort(exec(), std::span(pairs), [](const auto& a, const auto& b) { return a.first < b.first; });
    bool stable = true;
    for (usize i = 1; i < pairs.size(); ++i) {
        stable &= pairs[i - 1].first < pairs[i].first || (pairs[i - 1].first == pairs[i].first && pairs[i - 1].second < pairs[i].second);
    }
    CHECK(stable);
    std::vector<u32> empty;
    parallel_sort(exec(), std::span(empty));
}

TEST_CASE("parallel_invoke and parallel_batch") {
    std::atomic<int> a{0}, b{0}, c{0};
    parallel_invoke(exec(), [&] { a = 1; }, [&] { b = 2; }, [&] { c = 3; });
    CHECK(a == 1);
    CHECK(b == 2);
    CHECK(c == 3);
    std::vector<int> items(1003, 1);
    std::atomic<usize> batches{0};
    std::atomic<usize> seen{0};
    CHECK_OK(parallel_batch(exec(), std::span(items), 100, [&](std::span<int> batch, usize idx) {
        batches++;
        seen += batch.size();
        if (idx == 10) {
            CHECK(batch.size() == 3);
        }
    }));
    CHECK(batches == 11);
    CHECK(seen == 1003);
    CHECK_ERR(parallel_batch(exec(), std::span(items), 0, [](std::span<int>, usize) {}), ErrorCode::InvalidArgument);
}

TEST_CASE("nested parallelism completes without deadlock") {
    std::atomic<u64> total{0};
    PartitionPolicy p;
    p.chunkSize = 1;
    p.sequentialThreshold = 1;
    exec().forRange(32, p, [&](usize b, usize e) {
        for (usize i = b; i < e; ++i) {
            PartitionPolicy inner;
            inner.chunkSize = 256;
            exec().forRange(10000, inner, [&](usize ib, usize ie) { total += ie - ib; });
        }
    });
    CHECK(total == 32u * 10000u);
}

TEST_CASE("spawn: fire-and-forget tasks run") {
    std::atomic<int> n{0};
    for (int i = 0; i < 100; ++i) {
        exec().spawn([&] { n.fetch_add(1); });
    }
    for (int i = 0; i < 2000 && n.load() < 100; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(n.load() == 100);
}

TEST_CASE("false sharing: PaddedSlot is cache-line sized") {
    static_assert(sizeof(PaddedSlot<f32>) == 64);
    static_assert(alignof(PaddedSlot<f64>) == 64);
}

CPTY_TEST_MAIN
