// ComputeContext — 백엔드 탐색 · 장치 선택
#include <algorithm>
#include <format>

#include <computoryta/gpu/GpuInfo.hpp>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN

BackendMask ComputeContext::compiledBackends() noexcept {
    BackendMask m = BackendMask::Cpu;
#if COMPUTORYTA_HAS_D3D12
    m |= BackendMask::D3D12;
#endif
    return m;
}

ComputeResult<ComputeContext> ComputeContext::create(const ComputeContextDesc& desc) {
    try {
        auto impl = std::make_shared<detail::ContextImpl>();
        impl->desc = desc;
#if !COMPUTORYTA_PROFILING_ENABLED
        impl->desc.enableProfiling = false; // 프로파일링을 뺀 빌드
#endif
        impl->executor = std::make_shared<CpuExecutor>(CpuExecutorDesc{desc.cpuWorkerThreads});

        // CPU 는 항상 (backends 마스크와 무관 — CPU Fallback 보장)
        impl->providers.push_back(detail::createCpuProvider(impl->executor));
#if COMPUTORYTA_HAS_D3D12
        if (hasFlag(desc.backends, BackendMask::D3D12) || desc.externalD3D12Device != nullptr) {
            impl->providers.push_back(detail::createD3D12Provider());
        }
#endif
        for (u32 b = 0; b < kComputeBackendCount; ++b) {
            const auto backend = static_cast<ComputeBackend>(b);
            auto it = std::find_if(impl->providers.begin(), impl->providers.end(),
                [&](const std::unique_ptr<detail::BackendProvider>& p) { return p->backend() == backend; });
            if (it == impl->providers.end()) {
                BackendStatus s;
                s.backend = backend;
                s.compiled = hasFlag(compiledBackends(), toMask(backend));
                s.available = false;
                if (!s.compiled) {
                    s.reason = backend == ComputeBackend::Vulkan || backend == ComputeBackend::Metal
                                   ? "not implemented in Computoryta 0.1.0 (planned for 0.2.0)"
                                   : "not compiled for this platform";
                } else {
                    s.reason = "disabled by ComputeContextDesc::backends";
                }
                impl->statuses.push_back(std::move(s));
                continue;
            }
            const usize before = impl->devices.size();
            BackendStatus s = (*it)->probe(impl->desc, impl->devices);
            s.backend = backend;
            s.compiled = true;
            for (usize i = before; i < impl->devices.size(); ++i) {
                impl->devices[i].index = static_cast<u32>(i);
                impl->deviceProvider.push_back(it->get());
            }
            s.deviceCount = static_cast<u32>(impl->devices.size() - before);
            impl->statuses.push_back(std::move(s));
        }
        impl->deviceCache.resize(impl->devices.size());
        return ComputeContext(std::move(impl));
    } catch (const std::bad_alloc&) {
        return makeError(ErrorCode::OutOfMemory, "ComputeContext::create: out of host memory");
    } catch (const std::exception& e) {
        return makeError(ErrorCode::Internal, std::string("ComputeContext::create: ") + e.what());
    }
}

std::span<const ComputeDeviceInfo> ComputeContext::devices() const noexcept {
    return m_impl ? std::span<const ComputeDeviceInfo>(m_impl->devices) : std::span<const ComputeDeviceInfo>{};
}

std::span<const BackendStatus> ComputeContext::backendStatus() const noexcept {
    return m_impl ? std::span<const BackendStatus>(m_impl->statuses) : std::span<const BackendStatus>{};
}

u32 ComputeContext::gpuDeviceCount() const noexcept {
    if (!m_impl) {
        return 0;
    }
    return static_cast<u32>(std::count_if(m_impl->devices.begin(), m_impl->devices.end(),
        [](const ComputeDeviceInfo& d) { return d.backend != ComputeBackend::Cpu; }));
}

ComputeResult<ComputeDevice> ComputeContext::device(u32 index) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeContext: empty handle");
    }
    if (index >= m_impl->devices.size()) {
        return makeError(ErrorCode::OutOfRange, std::format("device: index {} out of range ({} devices)", index, m_impl->devices.size()));
    }
    std::lock_guard lock(m_impl->mutex);
    if (!m_impl->deviceCache[index]) {
        auto core = m_impl->deviceProvider[index]->createDevice(m_impl->devices[index], m_impl->desc);
        if (!core) {
            return std::unexpected(core.error());
        }
        (*core)->info.index = index;
        (*core)->profiling = m_impl->desc.enableProfiling;
        auto impl = std::make_shared<detail::DeviceImpl>();
        impl->core = std::move(*core);
        m_impl->deviceCache[index] = std::move(impl);
    }
    return ComputeDevice(m_impl->deviceCache[index]);
}

ComputeResult<ComputeDevice> ComputeContext::selectDevice(const DeviceSelector& sel) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeContext: empty handle");
    }
    const auto& devs = m_impl->devices;
    auto score = [&](const ComputeDeviceInfo& d) -> i64 {
        if (sel.backend && d.backend != *sel.backend) {
            return -1;
        }
        switch (sel.preference) {
        case DevicePreference::Cpu: return d.backend == ComputeBackend::Cpu ? 1 : -1;
        case DevicePreference::SoftwareGpu: return d.type == DeviceType::SoftwareGpu ? 1 : -1;
        case DevicePreference::LowPowerGpu:
            if (d.type == DeviceType::IntegratedGpu) {
                return 3;
            }
            return d.type == DeviceType::DiscreteGpu ? 2 : -1;
        case DevicePreference::HighPerformanceGpu:
        case DevicePreference::Default:
            if (d.type == DeviceType::DiscreteGpu) {
                return 3'000'000 + static_cast<i64>(d.dedicatedMemoryBytes >> 20);
            }
            if (d.type == DeviceType::IntegratedGpu) {
                return 1'000'000 + static_cast<i64>(d.dedicatedMemoryBytes >> 20);
            }
            return -1;
        }
        return -1;
    };
    i64 best = -1;
    u32 bestIndex = 0;
    for (const auto& d : devs) {
        const i64 s = score(d);
        if (s > best) {
            best = s;
            bestIndex = d.index;
        }
    }
    if (best < 0) {
        if (sel.allowCpuFallback && (!sel.backend || *sel.backend == ComputeBackend::Cpu)) {
            return device(0);
        }
        if (sel.allowCpuFallback && sel.backend) {
            return device(0);
        }
        return makeError(ErrorCode::NotFound, "selectDevice: no device matches the selector");
    }
    return device(bestIndex);
}

ComputeDevice ComputeContext::cpuDevice() {
    auto d = device(0);
    return d ? *d : ComputeDevice{};
}

CpuExecutor& ComputeContext::cpuExecutor() noexcept { return m_impl ? *m_impl->executor : CpuExecutor::shared(); }

bool ComputeContext::profilingEnabled() const noexcept { return m_impl && m_impl->desc.enableProfiling; }

// ---------------------------------------------------------------------------------------------- GpuInfo
bool gpuBackendCompiled(ComputeBackend backend) noexcept {
    return backend != ComputeBackend::Cpu && hasFlag(ComputeContext::compiledBackends(), toMask(backend));
}

COMPUTORYTA_NAMESPACE_END
