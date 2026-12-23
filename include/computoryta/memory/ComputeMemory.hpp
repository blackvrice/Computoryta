#pragma once
// 호스트 메모리 할당 · Buffer 메모리 풀 (memory).
//
//   ComputeAllocator& a = ComputeAllocator::host();
//   auto p = a.allocate(1 << 20, 64);  ...  a.deallocate(*p, 1 << 20, 64);
//   auto v = AlignedArray<float>::create(n);   // 64바이트 정렬 RAII 배열 (SIMD aligned load 경로)
//
//   ComputeMemoryPool pool(device);
//   ComputeBuffer tmp = *pool.acquire({.sizeBytes = 1000});   // 크기 등급 (2의 거듭제곱) 으로 올림
//   // tmp 의 마지막 핸들이 사라지면 (실행 중인 제출이 끝난 뒤) 풀로 돌아가 재사용된다
//
// 스레드 안전: ComputeAllocator · ComputeMemoryPool 의 모든 함수는 동시에 호출해도 된다.

#include <atomic>
#include <memory>
#include <new>
#include <span>

#include <computoryta/buffer/ComputeBuffer.hpp>
#include <computoryta/core/Error.hpp>
#include <computoryta/device/ComputeDevice.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

struct AllocatorStats {
    u64 currentBytes = 0;
    u64 peakBytes = 0;
    u64 allocations = 0;
    u64 deallocations = 0;
};

class ComputeAllocator {
public:
    // 정렬된 호스트 메모리 (기본 할당기 — 사용량을 추적한다)
    [[nodiscard]] static ComputeAllocator& host() noexcept;

    // alignment 는 2의 거듭제곱 (0 = 64). 실패 시 OutOfMemory, 잘못된 정렬은 InvalidArgument.
    [[nodiscard]] ComputeResult<void*> allocate(u64 sizeBytes, u64 alignment = 64);
    void deallocate(void* ptr, u64 sizeBytes, u64 alignment = 64) noexcept;
    [[nodiscard]] AllocatorStats stats() const noexcept;

private:
    std::atomic<u64> m_current{0};
    std::atomic<u64> m_peak{0};
    std::atomic<u64> m_allocs{0};
    std::atomic<u64> m_frees{0};
};

// 64바이트 정렬 · 값 초기화된 고정 길이 배열 (복사 불가 · 이동 가능)
template <class T>
class AlignedArray {
public:
    AlignedArray() = default;
    // 실패 (메모리 부족 · 잘못된 정렬 · 크기 오버플로) 는 오류로 돌려준다 — 예외를 던지지 않는다.
    [[nodiscard]] static ComputeResult<AlignedArray> create(usize count, usize alignment = 64) {
        AlignedArray a;
        if (count == 0) {
            return a;
        }
        u64 bytes = 0;
        if (!checkedMul(count, sizeof(T), bytes)) {
            return makeError(ErrorCode::Overflow, "AlignedArray: size overflow");
        }
        auto p = ComputeAllocator::host().allocate(bytes, alignment);
        if (!p) {
            return std::unexpected(p.error());
        }
        a.m_data = static_cast<T*>(*p);
        a.m_count = count;
        a.m_align = alignment;
        for (usize i = 0; i < count; ++i) {
            new (a.m_data + i) T{};
        }
        return a;
    }
    ~AlignedArray() { reset(); }
    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    AlignedArray(AlignedArray&& o) noexcept : m_data(o.m_data), m_count(o.m_count), m_align(o.m_align) {
        o.m_data = nullptr;
        o.m_count = 0;
    }
    AlignedArray& operator=(AlignedArray&& o) noexcept {
        if (this != &o) {
            reset();
            m_data = o.m_data;
            m_count = o.m_count;
            m_align = o.m_align;
            o.m_data = nullptr;
            o.m_count = 0;
        }
        return *this;
    }

    [[nodiscard]] T* data() noexcept { return m_data; }
    [[nodiscard]] const T* data() const noexcept { return m_data; }
    [[nodiscard]] usize size() const noexcept { return m_count; }
    [[nodiscard]] T& operator[](usize i) noexcept { return m_data[i]; }
    [[nodiscard]] const T& operator[](usize i) const noexcept { return m_data[i]; }
    [[nodiscard]] std::span<T> span() noexcept { return {m_data, m_count}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {m_data, m_count}; }
    [[nodiscard]] T* begin() noexcept { return m_data; }
    [[nodiscard]] T* end() noexcept { return m_data + m_count; }

private:
    void reset() noexcept {
        if (m_data != nullptr) {
            for (usize i = 0; i < m_count; ++i) {
                m_data[i].~T();
            }
            ComputeAllocator::host().deallocate(m_data, static_cast<u64>(m_count) * sizeof(T), m_align);
            m_data = nullptr;
            m_count = 0;
        }
    }
    T* m_data = nullptr;
    usize m_count = 0;
    usize m_align = 64;
};

struct MemoryPoolStats {
    u64 hits = 0;           // 풀에서 재사용
    u64 misses = 0;         // 새로 할당
    u64 pooledBuffers = 0;  // 지금 풀에 쉬고 있는 Buffer
    u64 pooledBytes = 0;
};

namespace detail {
struct MemoryPoolState;
}

class ComputeMemoryPool {
public:
    struct Options {
        u64 maxPooledBytes = 256ull << 20; // 이보다 많이 쌓이면 돌아온 Buffer 를 해제한다
        u64 minSizeClass = 256;
    };

    explicit ComputeMemoryPool(ComputeDevice device, Options options);
    explicit ComputeMemoryPool(ComputeDevice device) : ComputeMemoryPool(std::move(device), Options{}) {}
    ~ComputeMemoryPool(); // 풀에 쉬는 Buffer 를 해제한다. 밖에 나가 있는 Buffer 는 돌아올 때 그냥 해제된다
    ComputeMemoryPool(const ComputeMemoryPool&) = delete;
    ComputeMemoryPool& operator=(const ComputeMemoryPool&) = delete;

    // 반환 Buffer 의 size() 는 요청 크기 이상 (크기 등급)
    [[nodiscard]] ComputeResult<ComputeBuffer> acquire(const ComputeBufferDesc& desc);
    void trim();             // 쉬는 Buffer 모두 해제
    [[nodiscard]] MemoryPoolStats stats() const;

private:
    std::shared_ptr<detail::MemoryPoolState> m_state;
};

COMPUTORYTA_NAMESPACE_END
