// ComputeAllocator (정렬 호스트 메모리) · ComputeMemoryPool (Buffer 재사용)
#include <bit>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <tuple>

#include <computoryta/memory/ComputeMemory.hpp>

#include "../core/Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN

ComputeAllocator& ComputeAllocator::host() noexcept {
    static ComputeAllocator instance;
    return instance;
}

ComputeResult<void*> ComputeAllocator::allocate(u64 sizeBytes, u64 alignment) {
    if (alignment == 0) {
        alignment = 64;
    }
    if (!std::has_single_bit(alignment)) {
        return makeError(ErrorCode::InvalidArgument, "allocate: alignment must be a power of two");
    }
    if (sizeBytes == 0) {
        return makeError(ErrorCode::InvalidArgument, "allocate: size must be > 0");
    }
    if (sizeBytes > (u64{1} << 48)) {
        return makeError(ErrorCode::OutOfMemory, "allocate: size exceeds the addressable limit");
    }
    void* p = ::operator new(static_cast<usize>(sizeBytes), std::align_val_t(static_cast<usize>(alignment)), std::nothrow);
    if (p == nullptr) {
        return makeError(ErrorCode::OutOfMemory, "allocate: out of host memory");
    }
    const u64 now = m_current.fetch_add(sizeBytes, std::memory_order_relaxed) + sizeBytes;
    u64 peak = m_peak.load(std::memory_order_relaxed);
    while (now > peak && !m_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    m_allocs.fetch_add(1, std::memory_order_relaxed);
    return p;
}

void ComputeAllocator::deallocate(void* ptr, u64 sizeBytes, u64 alignment) noexcept {
    if (ptr == nullptr) {
        return;
    }
    if (alignment == 0) {
        alignment = 64;
    }
    ::operator delete(ptr, std::align_val_t(static_cast<usize>(alignment)));
    m_current.fetch_sub(sizeBytes, std::memory_order_relaxed);
    m_frees.fetch_add(1, std::memory_order_relaxed);
}

AllocatorStats ComputeAllocator::stats() const noexcept {
    return {m_current.load(std::memory_order_relaxed), m_peak.load(std::memory_order_relaxed), m_allocs.load(std::memory_order_relaxed),
        m_frees.load(std::memory_order_relaxed)};
}

// ---------------------------------------------------------------------------------------------- 메모리 풀
namespace detail {

struct MemoryPoolState : std::enable_shared_from_this<MemoryPoolState> {
    using Key = std::tuple<u32, u32, u64>; // memory, usage, size class
    ComputeDevice device;
    ComputeMemoryPool::Options options;
    std::mutex mutex;
    std::multimap<Key, std::shared_ptr<BufferImpl>> free;
    u64 pooledBytes = 0;
    u64 hits = 0;
    u64 misses = 0;
    bool alive = true;

};

} // namespace detail

ComputeMemoryPool::ComputeMemoryPool(ComputeDevice device, Options options) : m_state(std::make_shared<detail::MemoryPoolState>()) {
    m_state->device = std::move(device);
    m_state->options = options;
}

ComputeMemoryPool::~ComputeMemoryPool() {
    std::lock_guard lock(m_state->mutex);
    m_state->alive = false;
    m_state->free.clear();
    m_state->pooledBytes = 0;
}

ComputeResult<ComputeBuffer> ComputeMemoryPool::acquire(const ComputeBufferDesc& desc) {
    if (!m_state->device) {
        return makeError(ErrorCode::InvalidHandle, "ComputeMemoryPool: empty device");
    }
    if (desc.sizeBytes == 0) {
        return makeError(ErrorCode::InvalidArgument, "acquire: sizeBytes must be > 0");
    }
    u64 cls = std::max<u64>(m_state->options.minSizeClass, desc.sizeBytes);
    if (cls > (u64{1} << 62)) {
        return makeError(ErrorCode::Overflow, "acquire: size too large");
    }
    cls = std::bit_ceil(cls);
    const detail::MemoryPoolState::Key key{static_cast<u32>(desc.memory), static_cast<u32>(desc.usage), cls};

    std::shared_ptr<detail::BufferImpl> impl;
    {
        std::lock_guard lock(m_state->mutex);
        auto it = m_state->free.find(key);
        if (it != m_state->free.end()) {
            impl = std::move(it->second);
            m_state->free.erase(it);
            m_state->pooledBytes -= cls;
            ++m_state->hits;
        } else {
            ++m_state->misses;
        }
    }
    if (!impl) {
        ComputeBufferDesc d = desc;
        d.sizeBytes = cls;
        auto b = m_state->device.createBuffer(d);
        if (!b) {
            return std::unexpected(b.error());
        }
        impl = b->impl();
    }
    // 반환용 삭제자를 단 새 shared_ptr — 마지막 참조 (사용자 · 실행 중 제출) 가 사라지면 풀로 돌아온다.
    // impl 의 원래 제어 블록은 여기서 소유권을 넘긴다 (다른 참조가 없음을 확인).
    if (impl.use_count() != 1) {
        return ComputeBuffer(std::move(impl)); // 다른 곳이 붙잡고 있으면 풀 관리 없이 그대로
    }
    std::weak_ptr<detail::MemoryPoolState> weak = m_state;
    // 원래 제어 블록에서 원시 포인터를 떼어 내기 위해 별칭 대신 소유권 이전용 래퍼를 쓴다
    struct Holder {
        std::shared_ptr<detail::BufferImpl> keep;
    };
    auto holder = std::make_shared<Holder>(Holder{std::move(impl)});
    detail::BufferImpl* raw = holder->keep.get();
    std::shared_ptr<detail::BufferImpl> pooled(raw, [weak, holder](detail::BufferImpl*) mutable {
        auto state = weak.lock();
        if (state) {
            std::lock_guard lock(state->mutex);
            if (state->alive && state->pooledBytes + holder->keep->desc.sizeBytes <= state->options.maxPooledBytes) {
                state->pooledBytes += holder->keep->desc.sizeBytes;
                const auto& d = holder->keep->desc;
                state->free.emplace(detail::MemoryPoolState::Key{static_cast<u32>(d.memory), static_cast<u32>(d.usage), d.sizeBytes},
                    std::move(holder->keep));
            }
        }
        holder.reset(); // 풀에 넣지 않았으면 여기서 해제
    });
    return ComputeBuffer(std::move(pooled));
}

void ComputeMemoryPool::trim() {
    std::multimap<detail::MemoryPoolState::Key, std::shared_ptr<detail::BufferImpl>> drop;
    {
        std::lock_guard lock(m_state->mutex);
        drop.swap(m_state->free);
        m_state->pooledBytes = 0;
    }
}

MemoryPoolStats ComputeMemoryPool::stats() const {
    std::lock_guard lock(m_state->mutex);
    return {m_state->hits, m_state->misses, static_cast<u64>(m_state->free.size()), m_state->pooledBytes};
}

COMPUTORYTA_NAMESPACE_END
