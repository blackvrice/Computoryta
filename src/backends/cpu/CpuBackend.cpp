// CPU 백엔드 — 호스트 메모리 Buffer · CPU 함수 커널 · 제출 스레드에서 순차 실행 (dispatch 는 CpuExecutor 로 병렬)
#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>

#include <axiontela/system/SystemInfo.hpp>

#include <computoryta/memory/ComputeMemory.hpp>

#include "../../core/Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {
namespace {

struct CpuBuffer final : BufferImpl {
    std::byte* data = nullptr;
    u64 alignment = 64;

    using BufferImpl::BufferImpl;
    ~CpuBuffer() override {
        if (data != nullptr) {
            ComputeAllocator::host().deallocate(data, desc.sizeBytes, alignment);
            device->trackFree(desc.sizeBytes);
        }
    }
    std::byte* hostPointer() noexcept override { return data; }
    NativeBufferHandle native() noexcept override { return {ComputeBackend::Cpu, data, 0, desc.sizeBytes}; }
};

struct CpuDevice;

struct CpuQueue final : QueueImpl {
    std::shared_ptr<CpuExecutor> executor;

    CpuQueue(std::shared_ptr<DeviceCore> dev, std::shared_ptr<CpuExecutor> ex) : QueueImpl(std::move(dev)), executor(std::move(ex)) {}
    ~CpuQueue() override { shutdown(); }

    void execute(const std::shared_ptr<Submission>& sub) override {
        const auto start = Clock::now();
        SubmissionTimings t;
        Status s = guarded([&]() -> Status {
            for (const Command& c : *sub->commands) {
                COMPUTORYTA_TRY(run(c, t));
            }
            return ok();
        });
        const auto end = Clock::now();
        std::optional<SubmissionTimings> timings;
        if (profiling.load(std::memory_order_relaxed)) {
            t.queueWaitNs = nanosSince(sub->submitTime, start);
            t.executionNs = nanosSince(start, end);
            t.totalNs = nanosSince(sub->submitTime, end);
            timings = t;
        }
        sub->commands.reset(); // Buffer · Kernel 참조를 Event 완료 전에 놓는다 (wait() 뒤 자원 해제 보장)
        sub->event->finish(s, std::move(timings));
    }

    Status run(const Command& c, SubmissionTimings& t) {
        switch (c.type) {
        case CommandType::CopyBuffer:
            std::memmove(hostSpan(c.dst), hostSpan(c.src), static_cast<usize>(c.src.size));
            t.bytesCopied += c.src.size;
            return ok();
        case CommandType::FillBuffer: {
            auto* p = reinterpret_cast<u32*>(hostSpan(c.dst));
            std::fill(p, p + c.dst.size / 4, c.fillValue);
            return ok();
        }
        case CommandType::WriteBuffer:
            std::memcpy(hostSpan(c.dst), c.data.data(), c.data.size());
            t.bytesUploaded += c.data.size();
            return ok();
        case CommandType::ReadBuffer:
            std::memcpy(c.readTarget, hostSpan(c.src), static_cast<usize>(c.src.size));
            t.bytesDownloaded += c.src.size;
            return ok();
        case CommandType::Dispatch:
            ++t.dispatchCount;
            return dispatch(c, c.groups);
        case CommandType::DispatchIndirect: {
            u32 g[3];
            std::memcpy(g, hostSpan(c.src), sizeof(g));
            const auto& lim = device->info.caps.maxDispatchGroups;
            if (g[0] == 0 || g[1] == 0 || g[2] == 0) {
                return ok(); // GPU 와 같이: 0 그룹은 아무 일도 하지 않는다
            }
            if (g[0] > lim[0] || g[1] > lim[1] || g[2] > lim[2]) {
                return makeError(ErrorCode::InvalidArgument, "dispatchIndirect: dispatch size in args buffer exceeds device limit");
            }
            ++t.dispatchCount;
            return dispatch(c, DispatchSize{g[0], g[1], g[2]});
        }
        case CommandType::Barrier:
            return ok(); // 명령을 차례로 실행하므로 배리어가 필요 없다
        }
        return makeError(ErrorCode::Internal, "unknown command");
    }

    Status dispatch(const Command& c, DispatchSize groups) {
        const KernelImpl& k = *c.kernel;
        if (!k.cpuFunction) {
            return makeError(ErrorCode::Unsupported, std::format("kernel '{}' has no CPU implementation", k.name));
        }
        std::vector<CpuBufferBinding> bindings;
        bindings.reserve(c.bindings.size());
        for (const auto& b : c.bindings) {
            bindings.push_back({hostSpan(b), b.size});
        }
        CpuKernelArgs args;
        args.buffers = bindings;
        args.constants = c.constants;
        args.groupCount = {groups.x, groups.y, groups.z};
        args.workgroupSize = k.workgroupSize;
        const u64 total = groups.total();
        std::atomic<bool> failed{false};
        std::string failure;
        std::mutex failureMutex;
        PartitionPolicy policy;
        policy.minChunkSize = 4; // 그룹은 이미 workgroupSize 만큼의 일 — 잘게 나눠도 된다
        policy.sequentialThreshold = 8;
        executor->forRange(static_cast<usize>(total), policy, [&](usize b, usize e) {
            if (failed.load(std::memory_order_relaxed)) {
                return;
            }
            try {
                k.cpuFunction(args, b, e);
            } catch (const std::exception& ex) {
                std::lock_guard lock(failureMutex);
                if (!failed.exchange(true)) {
                    failure = ex.what();
                }
            } catch (...) {
                std::lock_guard lock(failureMutex);
                if (!failed.exchange(true)) {
                    failure = "unknown exception";
                }
            }
        });
        if (failed.load()) {
            return makeError(ErrorCode::Internal, std::format("kernel '{}' threw: {}", k.name, failure));
        }
        return ok();
    }
};

struct CpuDevice final : DeviceCore {
    std::shared_ptr<CpuExecutor> executor;

    ComputeResult<std::shared_ptr<BufferImpl>> createBuffer(const ComputeBufferDesc& desc) override {
        const u64 align = desc.alignment == 0 ? 64 : std::max<u64>(desc.alignment, 16);
        auto mem = ComputeAllocator::host().allocate(desc.sizeBytes, align);
        if (!mem) {
            return std::unexpected(mem.error());
        }
        auto b = std::make_shared<CpuBuffer>(shared_from_this(), desc);
        b->data = static_cast<std::byte*>(*mem);
        b->alignment = align;
        std::memset(b->data, 0, static_cast<usize>(desc.sizeBytes)); // 결정론: 0 으로 시작
        trackAlloc(desc.sizeBytes);
        return std::shared_ptr<BufferImpl>(std::move(b));
    }

    ComputeResult<std::shared_ptr<KernelImpl>> createKernel(const ComputeKernelDesc& desc) override {
        if (!desc.cpuFunction) {
            return makeError(ErrorCode::Unsupported,
                std::format("createKernel: '{}' has no CPU implementation (cpuFunction) — the CPU device cannot run shader code", desc.name));
        }
        auto k = std::make_shared<KernelImpl>(shared_from_this());
        k->name = desc.name;
        k->bufferCount = desc.bufferCount;
        k->constantBytes = desc.constantBytes;
        k->workgroupSize = desc.workgroupSize;
        k->shaderFormat = ShaderFormat::None;
        k->cpuFunction = desc.cpuFunction;
        return std::shared_ptr<KernelImpl>(std::move(k));
    }

    ComputeResult<std::shared_ptr<KernelImpl>> createBuiltinKernel(BuiltinKernel kernel) override {
        return createKernel(builtinCpuKernelDesc(kernel));
    }

    ComputeResult<std::shared_ptr<QueueImpl>> createQueue() override {
        auto q = std::make_shared<CpuQueue>(shared_from_this(), executor);
        q->start();
        registerQueue(q);
        return std::shared_ptr<QueueImpl>(std::move(q));
    }

    NativeHandles nativeHandles() const noexcept override { return {ComputeBackend::Cpu, nullptr, nullptr, nullptr}; }

    void queryMemoryBudget(DeviceMemoryStats& s) const override {
        if (auto m = axiontela::system::memoryInfo()) {
            s.budgetBytes = m->availablePhysicalBytes;
        }
        if (auto p = axiontela::system::processMemoryUsage()) {
            s.osUsageBytes = p->residentBytes;
        }
    }
};

struct CpuProvider final : BackendProvider {
    std::shared_ptr<CpuExecutor> executor;
    explicit CpuProvider(std::shared_ptr<CpuExecutor> ex) : executor(std::move(ex)) {}

    ComputeBackend backend() const noexcept override { return ComputeBackend::Cpu; }

    BackendStatus probe(const ComputeContextDesc&, std::vector<ComputeDeviceInfo>& out) override {
        ComputeDeviceInfo d;
        d.backend = ComputeBackend::Cpu;
        d.type = DeviceType::Cpu;
        try {
            const auto cpu = axiontela::system::cpuInfo();
            d.name = cpu.brand.empty() ? "CPU" : cpu.brand;
            d.vendor = cpu.vendor;
        } catch (...) {
            d.name = "CPU";
        }
        d.computeUnits = CpuExecutor::hardwareThreads();
        if (auto m = axiontela::system::memoryInfo()) {
            d.sharedMemoryBytes = m->totalPhysicalBytes;
        }
        auto& c = d.caps;
        c.asyncExecution = true;
        c.hostVisibleDeviceMemory = true;
        c.unifiedMemory = true;
        c.timestampQueries = false;
        c.indirectDispatch = true;
        c.cancelQueued = true;
        c.cancelRunning = false;
        c.fp16 = false; // CPU 커널은 사용자 함수 — SDK 가 반정밀 연산을 제공하지 않는다 (변환은 simd::convertF32ToF16)
        c.fp64 = true;
        c.int64 = true;
        c.maxWorkgroupSize = {65535, 65535, 65535};
        c.maxWorkgroupInvocations = 1u << 20;
        c.maxDispatchGroups = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        c.maxBoundBuffers = 32;
        c.maxConstantBytes = 4096;
        c.maxBufferBytes = d.sharedMemoryBytes != 0 ? d.sharedMemoryBytes : (u64{1} << 40);
        c.minBufferAlignment = 64;
        out.push_back(std::move(d));
        BackendStatus s;
        s.available = true;
        s.reason = std::format("{} worker threads + caller", executor->workerCount());
        return s;
    }

    ComputeResult<std::shared_ptr<DeviceCore>> createDevice(const ComputeDeviceInfo& info, const ComputeContextDesc&) override {
        auto d = std::make_shared<CpuDevice>();
        d->info = info;
        d->executor = executor;
        return std::shared_ptr<DeviceCore>(std::move(d));
    }
};

} // namespace

std::unique_ptr<BackendProvider> createCpuProvider(std::shared_ptr<CpuExecutor> executor) {
    return std::make_unique<CpuProvider>(std::move(executor));
}

} // namespace detail
COMPUTORYTA_NAMESPACE_END
