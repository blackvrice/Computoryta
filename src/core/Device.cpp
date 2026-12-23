// ComputeBuffer · ComputeKernel · ComputeDevice (백엔드 중립 부분)
#include <cstring>
#include <format>

#include <computoryta/core/Version.hpp>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN

VersionInfo libraryVersion() noexcept { return kHeaderVersion; }

namespace detail {

BufferImpl::~BufferImpl() = default;

void DeviceCore::trackAlloc(u64 bytes) noexcept {
    const u64 now = allocatedBytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    u64 peak = peakBytes.load(std::memory_order_relaxed);
    while (now > peak && !peakBytes.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    bufferCount.fetch_add(1, std::memory_order_relaxed);
    totalAllocations.fetch_add(1, std::memory_order_relaxed);
}

void DeviceCore::trackFree(u64 bytes) noexcept {
    allocatedBytes.fetch_sub(bytes, std::memory_order_relaxed);
    bufferCount.fetch_sub(1, std::memory_order_relaxed);
}

void DeviceCore::registerQueue(const std::shared_ptr<QueueImpl>& q) {
    std::lock_guard lock(queuesMutex);
    std::erase_if(queues, [](const std::weak_ptr<QueueImpl>& w) { return w.expired(); });
    queues.push_back(q);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------- ComputeBuffer
u64 ComputeBuffer::size() const noexcept { return m_impl ? m_impl->desc.sizeBytes : 0; }
ComputeMemoryUsage ComputeBuffer::memory() const noexcept { return m_impl ? m_impl->desc.memory : ComputeMemoryUsage::DeviceLocal; }
ComputeBufferUsage ComputeBuffer::usage() const noexcept { return m_impl ? m_impl->desc.usage : ComputeBufferUsage::None; }
const std::string& ComputeBuffer::debugName() const noexcept {
    static const std::string empty;
    return m_impl ? m_impl->desc.debugName : empty;
}

ComputeResult<std::span<std::byte>> ComputeBuffer::map() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeBuffer: empty handle");
    }
    std::byte* p = m_impl->hostPointer();
    if (p == nullptr) {
        return makeError(ErrorCode::Unsupported, std::format("map: buffer '{}' is not host-visible (DeviceLocal) — use a command list", m_impl->desc.debugName));
    }
    std::lock_guard lock(m_impl->mapMutex);
    if (m_impl->mapped) {
        return makeError(ErrorCode::InvalidState, std::format("map: buffer '{}' is already mapped", m_impl->desc.debugName));
    }
    m_impl->mapped = true;
    return std::span<std::byte>(p, static_cast<usize>(m_impl->desc.sizeBytes));
}

Status ComputeBuffer::unmap() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeBuffer: empty handle");
    }
    std::lock_guard lock(m_impl->mapMutex);
    if (!m_impl->mapped) {
        return makeError(ErrorCode::InvalidState, "unmap: buffer is not mapped");
    }
    m_impl->mapped = false;
    return ok();
}

Status ComputeBuffer::write(u64 offsetBytes, std::span<const std::byte> data) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeBuffer: empty handle");
    }
    u64 end = 0;
    if (!checkedAdd(offsetBytes, data.size(), end)) {
        return makeError(ErrorCode::Overflow, "write: range overflows");
    }
    if (end > m_impl->desc.sizeBytes) {
        return makeError(ErrorCode::OutOfRange, std::format("write: [{}, {}) beyond buffer size {}", offsetBytes, end, m_impl->desc.sizeBytes));
    }
    auto m = map();
    if (!m) {
        return std::unexpected(m.error());
    }
    if (!data.empty()) {
        std::memcpy(m->data() + offsetBytes, data.data(), data.size());
    }
    return unmap();
}

Status ComputeBuffer::read(u64 offsetBytes, std::span<std::byte> out) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeBuffer: empty handle");
    }
    u64 end = 0;
    if (!checkedAdd(offsetBytes, out.size(), end)) {
        return makeError(ErrorCode::Overflow, "read: range overflows");
    }
    if (end > m_impl->desc.sizeBytes) {
        return makeError(ErrorCode::OutOfRange, std::format("read: [{}, {}) beyond buffer size {}", offsetBytes, end, m_impl->desc.sizeBytes));
    }
    auto m = map();
    if (!m) {
        return std::unexpected(m.error());
    }
    if (!out.empty()) {
        std::memcpy(out.data(), m->data() + offsetBytes, out.size());
    }
    return unmap();
}

// ---------------------------------------------------------------------------------------------- ComputeKernel
namespace {
const std::string& emptyString() {
    static const std::string s;
    return s;
}
} // namespace

const std::string& ComputeKernel::name() const noexcept { return m_impl ? m_impl->name : emptyString(); }
u32 ComputeKernel::bufferCount() const noexcept { return m_impl ? m_impl->bufferCount : 0; }
u32 ComputeKernel::constantBytes() const noexcept { return m_impl ? m_impl->constantBytes : 0; }
std::array<u32, 3> ComputeKernel::workgroupSize() const noexcept { return m_impl ? m_impl->workgroupSize : std::array<u32, 3>{0, 0, 0}; }
ShaderFormat ComputeKernel::shaderFormat() const noexcept { return m_impl ? m_impl->shaderFormat : ShaderFormat::None; }

// ---------------------------------------------------------------------------------------------- ComputeDevice
namespace {
const ComputeDeviceInfo& emptyInfo() {
    static const ComputeDeviceInfo info;
    return info;
}

Status validateBufferDesc(const detail::DeviceCore& core, const ComputeBufferDesc& desc) {
    if (desc.sizeBytes == 0) {
        return makeError(ErrorCode::InvalidArgument, "createBuffer: sizeBytes must be > 0");
    }
    if (core.info.caps.maxBufferBytes != 0 && desc.sizeBytes > core.info.caps.maxBufferBytes) {
        return makeError(ErrorCode::OutOfRange,
            std::format("createBuffer: {} bytes exceeds device limit {}", desc.sizeBytes, core.info.caps.maxBufferBytes));
    }
    if (desc.alignment != 0 && (desc.alignment & (desc.alignment - 1)) != 0) {
        return makeError(ErrorCode::InvalidArgument, "createBuffer: alignment must be a power of two");
    }
    if (desc.memory == ComputeMemoryUsage::Shared && !core.info.caps.hostVisibleDeviceMemory) {
        return makeError(ErrorCode::Unsupported, std::format("createBuffer: Shared memory is not supported by '{}'", core.info.name));
    }
    if (desc.usage == ComputeBufferUsage::None) {
        return makeError(ErrorCode::InvalidArgument, "createBuffer: usage must not be None");
    }
    return ok();
}

Status validateKernelDesc(const detail::DeviceCore& core, const ComputeKernelDesc& desc) {
    if (desc.constantBytes % 4 != 0) {
        return makeError(ErrorCode::InvalidArgument, "createKernel: constantBytes must be a multiple of 4");
    }
    const auto& caps = core.info.caps;
    if (desc.bufferCount > caps.maxBoundBuffers) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("createKernel: {} buffers exceeds device limit {}", desc.bufferCount, caps.maxBoundBuffers));
    }
    if (desc.constantBytes > caps.maxConstantBytes) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("createKernel: {} constant bytes exceeds device limit {}", desc.constantBytes, caps.maxConstantBytes));
    }
    u64 inv = 1;
    for (u32 i = 0; i < 3; ++i) {
        if (desc.workgroupSize[i] == 0 || desc.workgroupSize[i] > caps.maxWorkgroupSize[i]) {
            return makeError(ErrorCode::InvalidArgument, std::format("createKernel: workgroup size [{}] = {} is invalid (limit {})", i,
                                                             desc.workgroupSize[i], caps.maxWorkgroupSize[i]));
        }
        inv *= desc.workgroupSize[i];
    }
    if (inv > caps.maxWorkgroupInvocations) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("createKernel: workgroup invocations {} exceed device limit {}", inv, caps.maxWorkgroupInvocations));
    }
    return ok();
}
} // namespace

const ComputeDeviceInfo& ComputeDevice::info() const noexcept { return m_impl ? m_impl->core->info : emptyInfo(); }

ComputeResult<ComputeBuffer> ComputeDevice::createBuffer(const ComputeBufferDesc& desc) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    if (m_impl->core->isLost()) {
        return makeError(ErrorCode::DeviceLost, "createBuffer: device lost");
    }
    COMPUTORYTA_TRY(validateBufferDesc(*m_impl->core, desc));
    try {
        auto b = m_impl->core->createBuffer(desc);
        if (!b) {
            return std::unexpected(b.error());
        }
        return ComputeBuffer(std::move(*b));
    } catch (const std::bad_alloc&) {
        return makeError(ErrorCode::OutOfMemory, "createBuffer: out of host memory");
    }
}

ComputeResult<ComputeKernel> ComputeDevice::createKernel(const ComputeKernelDesc& desc) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    COMPUTORYTA_TRY(validateKernelDesc(*m_impl->core, desc));
    try {
        auto k = m_impl->core->createKernel(desc);
        if (!k) {
            return std::unexpected(k.error());
        }
        return ComputeKernel(std::move(*k));
    } catch (const std::bad_alloc&) {
        return makeError(ErrorCode::OutOfMemory, "createKernel: out of host memory");
    }
}

ComputeResult<ComputeKernel> ComputeDevice::createBuiltinKernel(BuiltinKernel kernel) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    const auto idx = static_cast<u32>(kernel);
    if (idx >= kBuiltinKernelCount) {
        return makeError(ErrorCode::InvalidArgument, "createBuiltinKernel: unknown kernel");
    }
    std::lock_guard lock(m_impl->mutex);
    if (!m_impl->builtins[idx]) { // 커널 캐시: 장치마다 한 번 만든다
        auto k = m_impl->core->createBuiltinKernel(kernel);
        if (!k) {
            return std::unexpected(k.error());
        }
        m_impl->builtins[idx] = std::move(*k);
    }
    return ComputeKernel(m_impl->builtins[idx]);
}

ComputeCommandList ComputeDevice::createCommandList() {
    if (!m_impl) {
        return {};
    }
    return ComputeCommandList(std::make_shared<detail::CommandListImpl>(m_impl->core));
}

ComputeQueue ComputeDevice::defaultQueue() {
    if (!m_impl) {
        return {};
    }
    std::lock_guard lock(m_impl->mutex);
    if (!m_impl->defaultQueue) {
        auto q = m_impl->core->createQueue();
        if (!q) {
            return {};
        }
        m_impl->defaultQueue = std::move(*q);
    }
    return ComputeQueue(m_impl->defaultQueue);
}

ComputeResult<ComputeQueue> ComputeDevice::createQueue() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    auto q = m_impl->core->createQueue();
    if (!q) {
        return std::unexpected(q.error());
    }
    return ComputeQueue(std::move(*q));
}

ComputeResult<ComputeKernel> ComputeDevice::registerKernel(const ComputeKernelDesc& desc) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    if (desc.name.empty()) {
        return makeError(ErrorCode::InvalidArgument, "registerKernel: name must not be empty");
    }
    {
        std::lock_guard lock(m_impl->mutex);
        if (m_impl->registry.contains(desc.name)) {
            return makeError(ErrorCode::InvalidArgument, std::format("registerKernel: '{}' is already registered", desc.name));
        }
    }
    auto k = createKernel(desc);
    if (!k) {
        return k;
    }
    std::lock_guard lock(m_impl->mutex);
    auto [it, inserted] = m_impl->registry.emplace(desc.name, *k);
    if (!inserted) {
        return makeError(ErrorCode::InvalidArgument, std::format("registerKernel: '{}' is already registered", desc.name));
    }
    return it->second;
}

ComputeResult<ComputeKernel> ComputeDevice::findKernel(std::string_view name) const {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    std::lock_guard lock(m_impl->mutex);
    auto it = m_impl->registry.find(name);
    if (it == m_impl->registry.end()) {
        return makeError(ErrorCode::NotFound, std::format("findKernel: '{}' is not registered", name));
    }
    return it->second;
}

Status ComputeDevice::unregisterKernel(std::string_view name) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    std::lock_guard lock(m_impl->mutex);
    auto it = m_impl->registry.find(name);
    if (it == m_impl->registry.end()) {
        return makeError(ErrorCode::NotFound, std::format("unregisterKernel: '{}' is not registered", name));
    }
    m_impl->registry.erase(it);
    return ok();
}

DeviceMemoryStats ComputeDevice::memoryStats() const {
    DeviceMemoryStats s;
    if (!m_impl) {
        return s;
    }
    const auto& c = *m_impl->core;
    s.allocatedBytes = c.allocatedBytes.load(std::memory_order_relaxed);
    s.peakAllocatedBytes = c.peakBytes.load(std::memory_order_relaxed);
    s.bufferCount = c.bufferCount.load(std::memory_order_relaxed);
    s.totalAllocations = c.totalAllocations.load(std::memory_order_relaxed);
    c.queryMemoryBudget(s);
    return s;
}

Status ComputeDevice::waitIdle() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeDevice: empty handle");
    }
    std::vector<std::shared_ptr<detail::QueueImpl>> qs;
    {
        std::lock_guard lock(m_impl->core->queuesMutex);
        for (auto& w : m_impl->core->queues) {
            if (auto q = w.lock()) {
                qs.push_back(std::move(q));
            }
        }
    }
    for (auto& q : qs) {
        COMPUTORYTA_TRY(q->waitIdle());
    }
    if (m_impl->core->isLost()) {
        return makeError(ErrorCode::DeviceLost, "waitIdle: device lost");
    }
    return ok();
}

bool ComputeDevice::isLost() const noexcept { return m_impl && m_impl->core->isLost(); }

NativeHandles ComputeDevice::nativeHandles() const noexcept { return m_impl ? m_impl->core->nativeHandles() : NativeHandles{}; }

ComputeResult<NativeBufferHandle> ComputeDevice::nativeBuffer(const ComputeBuffer& buffer) const {
    if (!m_impl || !buffer.valid()) {
        return makeError(ErrorCode::InvalidHandle, "nativeBuffer: empty handle");
    }
    if (buffer.impl()->device != m_impl->core) {
        return makeError(ErrorCode::InvalidArgument, "nativeBuffer: buffer belongs to a different device");
    }
    return buffer.impl()->native();
}

COMPUTORYTA_NAMESPACE_END
