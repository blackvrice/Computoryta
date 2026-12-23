#pragma once
// CPU 병렬 알고리즘 (cpu). 모두 CpuExecutor 위에서 동작하고, 끝날 때까지 기다린다.
//
//   CpuExecutor& ex = CpuExecutor::shared();
//   parallel_for(ex, 0, n, [&](usize i) { out[i] = in[i] * 2; });
//   parallel_for_each(ex, std::span(items), [](Item& it) { it.update(); });
//   parallel_transform(ex, std::span(in), std::span(out), [](float x) { return x * x; });
//   double s = parallel_reduce(ex, n, 0.0, [&](usize b, usize e) { double t = 0; for (...) t += a[i]; return t; }, std::plus<>{});
//   parallel_scan(ex, std::span(in), std::span(out), 0, std::plus<>{}, ScanType::Exclusive);
//   parallel_sort(ex, std::span(v));
//   parallel_invoke(ex, [&] { a(); }, [&] { b(); });
//   parallel_batch(ex, std::span(items), 64, [](std::span<Item> batch, usize batchIndex) { ... });
//
// 결정론: parallel_reduce · parallel_scan 은 청크 경계가 작업자 수와 무관하고 청크 순서대로 결합하므로,
//         결합 연산이 결합 법칙을 만족하면 실행할 때마다 · 기계마다 같은 결과다 (부동소수점은 같은 청크 정책일 때).
// parallel_sort 는 안정 정렬이 아니다 (parallel_stable_sort 는 안정).
// 크기 불일치는 Status 오류 (InvalidArgument). fn 은 예외를 던지지 않는다.

#include <algorithm>
#include <functional>
#include <iterator>
#include <new>
#include <span>
#include <vector>

#include <computoryta/core/Error.hpp>
#include <computoryta/cpu/CpuExecutor.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

enum class ScanType : u32 { Inclusive = 0, Exclusive = 1 };

// 거짓 공유를 막는 캐시 라인 정렬 슬롯 (청크별 부분 결과)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // 의도된 패딩
#endif
template <class T>
struct alignas(64) PaddedSlot {
    T value{};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

template <class Fn>
void parallel_for(CpuExecutor& ex, usize begin, usize end, Fn&& fn, const PartitionPolicy& policy = {}) {
    if (end <= begin) {
        return;
    }
    ex.forRange(end - begin, policy, [&](usize b, usize e) {
        for (usize i = b; i < e; ++i) {
            fn(begin + i);
        }
    });
}

// fn(begin, end) 형태 — 내부 루프를 사용자가 쓴다 (SIMD 커널과 함께 쓰기 좋다)
template <class Fn>
void parallel_for_range(CpuExecutor& ex, usize count, Fn&& fn, const PartitionPolicy& policy = {}) {
    if (count == 0) {
        return;
    }
    ex.forRange(count, policy, [&](usize b, usize e) { fn(b, e); });
}

template <class T, class Fn>
void parallel_for_each(CpuExecutor& ex, std::span<T> items, Fn&& fn, const PartitionPolicy& policy = {}) {
    ex.forRange(items.size(), policy, [&](usize b, usize e) {
        for (usize i = b; i < e; ++i) {
            fn(items[i]);
        }
    });
}

template <class In, class Out, class Fn>
Status parallel_transform(CpuExecutor& ex, std::span<const In> in, std::span<Out> out, Fn&& fn, const PartitionPolicy& policy = {}) {
    if (out.size() < in.size()) {
        return makeError(ErrorCode::InvalidArgument, "parallel_transform: output smaller than input");
    }
    ex.forRange(in.size(), policy, [&](usize b, usize e) {
        for (usize i = b; i < e; ++i) {
            out[i] = fn(in[i]);
        }
    });
    return ok();
}

template <class A, class B, class Out, class Fn>
Status parallel_transform(CpuExecutor& ex, std::span<const A> a, std::span<const B> b, std::span<Out> out, Fn&& fn,
    const PartitionPolicy& policy = {}) {
    if (a.size() != b.size() || out.size() < a.size()) {
        return makeError(ErrorCode::InvalidArgument, "parallel_transform: size mismatch");
    }
    ex.forRange(a.size(), policy, [&](usize lo, usize hi) {
        for (usize i = lo; i < hi; ++i) {
            out[i] = fn(a[i], b[i]);
        }
    });
    return ok();
}

// map(begin, end) → T 를 청크마다 계산하고 청크 순서대로 combine(acc, part) 으로 결합한다.
template <class T, class Map, class Combine>
T parallel_reduce(CpuExecutor& ex, usize count, T init, Map&& map, Combine&& combine, const PartitionPolicy& policy = {}) {
    if (count == 0) {
        return init;
    }
    const usize chunks = CpuExecutor::chunkCountFor(count, policy);
    if (chunks <= 1) {
        return combine(std::move(init), map(usize{0}, count));
    }
    std::vector<PaddedSlot<T>> parts(chunks);
    ex.forChunks(count, policy, [&](usize c, usize b, usize e) { parts[c].value = map(b, e); });
    T acc = std::move(init);
    for (auto& p : parts) {
        acc = combine(std::move(acc), std::move(p.value));
    }
    return acc;
}

// 두 단계 블록 스캔: (1) 청크별 합 (2) 청크 접두 합 (순차) (3) 청크별 스캔. op 는 결합 법칙을 만족해야 한다.
template <class T, class Op>
Status parallel_scan(CpuExecutor& ex, std::span<const T> in, std::span<T> out, T init, Op op,
    ScanType type = ScanType::Inclusive, const PartitionPolicy& policy = {}) {
    if (out.size() < in.size()) {
        return makeError(ErrorCode::InvalidArgument, "parallel_scan: output smaller than input");
    }
    const usize n = in.size();
    if (n == 0) {
        return ok();
    }
    auto scanChunk = [&](usize b, usize e, T carry) {
        for (usize i = b; i < e; ++i) {
            if (type == ScanType::Inclusive) {
                carry = op(carry, in[i]);
                out[i] = carry;
            } else {
                const T x = in[i]; // in 과 out 이 같은 메모리여도 안전하게
                out[i] = carry;
                carry = op(carry, x);
            }
        }
    };
    const usize chunks = CpuExecutor::chunkCountFor(n, policy);
    if (chunks <= 1) {
        scanChunk(0, n, init);
        return ok();
    }
    std::vector<PaddedSlot<T>> sums(chunks);
    ex.forChunks(n, policy, [&](usize c, usize b, usize e) {
        T s = in[b];
        for (usize i = b + 1; i < e; ++i) {
            s = op(s, in[i]);
        }
        sums[c].value = s;
    });
    std::vector<T> offsets(chunks);
    T carry = init;
    for (usize c = 0; c < chunks; ++c) {
        offsets[c] = carry;
        carry = op(carry, sums[c].value);
    }
    ex.forChunks(n, policy, [&](usize c, usize b, usize e) { scanChunk(b, e, offsets[c]); });
    return ok();
}

namespace detail {
// 정렬된 청크들을 짝지어 병합하는 단계를 반복한다 (각 단계의 병합은 병렬).
template <class T, class Comp>
void mergeSortedRuns(CpuExecutor& ex, std::span<T> data, std::vector<usize> bounds, Comp& comp) {
    std::vector<T> scratch(data.size());
    std::span<T> src = data;
    std::span<T> dst(scratch);
    while (bounds.size() > 2) {
        const usize runs = bounds.size() - 1;
        const usize pairs = (runs + 1) / 2;
        std::vector<usize> next;
        next.reserve(pairs + 1);
        for (usize p = 0; p < pairs; ++p) {
            next.push_back(bounds[2 * p]);
        }
        next.push_back(bounds.back());
        PartitionPolicy one;
        one.chunkSize = 1;
        one.sequentialThreshold = 2;
        ex.forRange(pairs, one, [&](usize pb, usize pe) {
            for (usize p = pb; p < pe; ++p) {
                const usize lo = bounds[2 * p];
                const usize mid = (2 * p + 1 < bounds.size()) ? bounds[2 * p + 1] : bounds.back();
                const usize hi = (2 * p + 2 < bounds.size()) ? bounds[2 * p + 2] : bounds.back();
                auto first = src.begin() + static_cast<std::ptrdiff_t>(lo);
                auto middle = src.begin() + static_cast<std::ptrdiff_t>(mid);
                auto last = src.begin() + static_cast<std::ptrdiff_t>(hi);
                auto out = dst.begin() + static_cast<std::ptrdiff_t>(lo);
                // std::merge 는 안정 병합이다 (같은 값이면 앞 run 이 먼저) — 안정 · 불안정 정렬 모두 이것으로 충분
                std::merge(std::make_move_iterator(first), std::make_move_iterator(middle), std::make_move_iterator(middle),
                    std::make_move_iterator(last), out, comp);
            }
        });
        bounds = std::move(next);
        std::swap(src, dst);
    }
    if (src.data() != data.data()) {
        std::move(src.begin(), src.end(), data.begin());
    }
}

template <class T, class Comp>
void parallelSortImpl(CpuExecutor& ex, std::span<T> data, Comp comp, bool stable, const PartitionPolicy& policy) {
    const usize n = data.size();
    PartitionPolicy p = policy;
    if (p.chunkSize == 0) {
        // 작업자 수만큼의 큰 청크 — 정렬은 병합 단계 비용 때문에 청크를 잘게 나누지 않는다
        const usize workers = ex.concurrency();
        p.chunkSize = std::max<usize>(p.minChunkSize, (n + workers - 1) / workers);
    }
    const usize chunks = CpuExecutor::chunkCountFor(n, p);
    if (chunks <= 1 || ex.concurrency() <= 1) {
        if (stable) {
            std::stable_sort(data.begin(), data.end(), comp);
        } else {
            std::sort(data.begin(), data.end(), comp);
        }
        return;
    }
    const usize size = CpuExecutor::chunkSizeFor(n, p);
    ex.forChunks(n, p, [&](usize, usize b, usize e) {
        auto first = data.begin() + static_cast<std::ptrdiff_t>(b);
        auto last = data.begin() + static_cast<std::ptrdiff_t>(e);
        if (stable) {
            std::stable_sort(first, last, comp);
        } else {
            std::sort(first, last, comp);
        }
    });
    std::vector<usize> bounds;
    for (usize b = 0; b < n; b += size) {
        bounds.push_back(b);
    }
    bounds.push_back(n);
    mergeSortedRuns(ex, data, std::move(bounds), comp);
}
} // namespace detail

template <class T, class Comp = std::less<>>
void parallel_sort(CpuExecutor& ex, std::span<T> data, Comp comp = {}, const PartitionPolicy& policy = {}) {
    detail::parallelSortImpl(ex, data, comp, false, policy);
}

template <class T, class Comp = std::less<>>
void parallel_stable_sort(CpuExecutor& ex, std::span<T> data, Comp comp = {}, const PartitionPolicy& policy = {}) {
    detail::parallelSortImpl(ex, data, comp, true, policy);
}

template <class... Fns>
void parallel_invoke(CpuExecutor& ex, Fns&&... fns) {
    const FunctionRef<void()> tasks[] = {FunctionRef<void()>(fns)...};
    ex.invoke(std::span<const FunctionRef<void()>>(tasks, sizeof...(Fns)));
}

// 고정 크기 묶음 처리: fn(span<T> batch, batchIndex). 마지막 묶음은 더 작을 수 있다.
template <class T, class Fn>
Status parallel_batch(CpuExecutor& ex, std::span<T> items, usize batchSize, Fn&& fn) {
    if (batchSize == 0) {
        return makeError(ErrorCode::InvalidArgument, "parallel_batch: batchSize must be > 0");
    }
    const usize batches = (items.size() + batchSize - 1) / batchSize;
    PartitionPolicy p;
    p.chunkSize = 1;
    p.sequentialThreshold = 2;
    ex.forRange(batches, p, [&](usize b, usize e) {
        for (usize i = b; i < e; ++i) {
            const usize lo = i * batchSize;
            fn(items.subspan(lo, std::min(batchSize, items.size() - lo)), i);
        }
    });
    return ok();
}

COMPUTORYTA_NAMESPACE_END
