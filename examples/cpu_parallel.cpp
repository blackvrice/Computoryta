// 샘플: CPU 병렬 처리 — parallel_for · reduce · scan · sort · invoke · batch
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    CpuExecutor& ex = CpuExecutor::shared();
    std::printf("executor: %u workers + caller\n", ex.workerCount());

    const usize n = 10'000'000;
    std::vector<f32> data(n);
    parallel_for(ex, 0, n, [&](usize i) { data[i] = std::sin(static_cast<f32>(i) * 0.001f); });

    const f64 sum = parallel_reduce(
        ex, n, 0.0,
        [&](usize b, usize e) {
            f64 s = 0.0;
            for (usize i = b; i < e; ++i) {
                s += data[i];
            }
            return s;
        },
        [](f64 a, f64 b) { return a + b; });
    std::printf("sum of sin(i/1000) over %zu elements = %.6f\n", n, sum);

    std::vector<u32> counts(1'000'000, 1), prefix(counts.size());
    if (auto s = parallel_scan(ex, std::span<const u32>(counts), std::span(prefix), 0u, std::plus<>{}, ScanType::Exclusive); !s) {
        std::printf("scan failed: %s\n", s.error().message.c_str());
        return 1;
    }
    std::printf("exclusive scan: prefix[999999] = %u\n", prefix.back());

    std::vector<u32> keys(5'000'000);
    std::mt19937 rng(1);
    for (auto& k : keys) {
        k = static_cast<u32>(rng());
    }
    const auto t0 = std::chrono::steady_clock::now();
    parallel_sort(ex, std::span(keys));
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("parallel_sort of %zu keys: %.1f ms, sorted=%d\n", keys.size(), ms, std::is_sorted(keys.begin(), keys.end()));

    f64 a = 0.0, b = 0.0;
    parallel_invoke(ex, [&] { a = std::accumulate(data.begin(), data.begin() + n / 2, 0.0); }, [&] { b = std::accumulate(data.begin() + n / 2, data.end(), 0.0); });
    std::printf("parallel_invoke halves: %.6f + %.6f\n", a, b);

    std::atomic<usize> batches{0};
    (void)parallel_batch(ex, std::span(data), 65536, [&](std::span<f32> batch, usize) {
        for (f32& x : batch) {
            x *= 2.0f;
        }
        ++batches;
    });
    std::printf("parallel_batch processed %zu batches\n", batches.load());

    PartitionPolicy custom;
    custom.chunkSize = 4096; // 수동 청크 크기
    parallel_for_range(ex, n, [&](usize lo, usize hi) {
        for (usize i = lo; i < hi; ++i) {
            data[i] += 1.0f;
        }
    }, custom);
    const auto st = ex.stats();
    std::printf("stats: %llu parallel runs, %llu sequential runs (small work), %llu chunks\n", static_cast<unsigned long long>(st.parallelRuns),
        static_cast<unsigned long long>(st.sequentialRuns), static_cast<unsigned long long>(st.chunksExecuted));
    return 0;
}
