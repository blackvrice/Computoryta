// 샘플: 장치 정보 — 백엔드 상태 · 장치 목록 · 기능 · SIMD 탐지 결과를 출력한다.
#include <cstdio>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    const VersionInfo v = libraryVersion();
    std::printf("Computoryta %s\n\n", v.string);

    ComputeContextDesc desc;
    desc.includeSoftwareAdapters = true; // WARP 도 보여 준다
    auto ctx = ComputeContext::create(desc);
    if (!ctx) {
        std::printf("context creation failed: %s\n", ctx.error().message.c_str());
        return 1;
    }

    std::printf("Backends\n");
    for (const BackendStatus& s : ctx->backendStatus()) {
        std::printf("  %-7s compiled=%-3s available=%-3s devices=%u  %s\n", std::string(toString(s.backend)).c_str(), s.compiled ? "yes" : "no",
            s.available ? "yes" : "no", s.deviceCount, s.reason.c_str());
    }

    std::printf("\nDevices\n");
    for (const ComputeDeviceInfo& d : ctx->devices()) {
        const auto& c = d.caps;
        std::printf("  [%u] %s\n", d.index, d.name.c_str());
        std::printf("      backend %s, type %s, vendor %s (0x%04X)\n", std::string(toString(d.backend)).c_str(), std::string(toString(d.type)).c_str(),
            d.vendor.empty() ? "?" : d.vendor.c_str(), d.vendorId);
        std::printf("      memory: dedicated %llu MiB, shared %llu MiB; compute units %u\n", static_cast<unsigned long long>(d.dedicatedMemoryBytes >> 20),
            static_cast<unsigned long long>(d.sharedMemoryBytes >> 20), d.computeUnits);
        std::printf("      async=%d shared-memory=%d unified=%d timestamps=%d (%llu Hz) indirect=%d cancel-queued=%d cancel-running=%d\n", c.asyncExecution,
            c.hostVisibleDeviceMemory, c.unifiedMemory, c.timestampQueries, static_cast<unsigned long long>(c.timestampFrequencyHz), c.indirectDispatch,
            c.cancelQueued, c.cancelRunning);
        std::printf("      fp16=%d fp64=%d int64=%d wave=%d (%u-%u lanes)\n", c.fp16, c.fp64, c.int64, c.waveOps, c.waveLaneCountMin, c.waveLaneCountMax);
        std::printf("      limits: workgroup %ux%ux%u (%u threads), dispatch %ux%ux%u groups, %u buffers, %u constant bytes, buffer <= %llu MiB\n",
            c.maxWorkgroupSize[0], c.maxWorkgroupSize[1], c.maxWorkgroupSize[2], c.maxWorkgroupInvocations, c.maxDispatchGroups[0], c.maxDispatchGroups[1],
            c.maxDispatchGroups[2], c.maxBoundBuffers, c.maxConstantBytes, static_cast<unsigned long long>(c.maxBufferBytes >> 20));
    }

    const CpuFeatures& f = cpuFeatures();
    std::printf("\nCPU (%s): %u hardware threads, %u physical cores, cache line %u B\n", std::string(f.architecture).c_str(), CpuExecutor::hardwareThreads(),
        CpuExecutor::physicalCores(), CpuExecutor::cacheLineBytes());
    std::printf("SIMD backends\n");
    for (u32 i = 0; i < kSimdBackendCount; ++i) {
        const auto b = static_cast<SimdBackend>(i);
        std::printf("  %-9s compiled=%d cpu+os=%d available=%d\n", std::string(toString(b)).c_str(), isSimdBackendCompiled(b), isSimdBackendSupportedByCpu(b),
            isSimdBackendAvailable(b));
    }
    std::printf("active SIMD backend: %s\n", std::string(toString(activeSimdBackend())).c_str());
    return 0;
}
