// 샘플: GPU 벡터 덧셈 — 내장 커널 · 명령 목록 · 비동기 제출 · 결과 확인
#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    auto ctx = ComputeContext::create();
    if (!ctx) {
        std::printf("context: %s\n", ctx.error().message.c_str());
        return 1;
    }
    auto gpu = ctx->selectDevice({DevicePreference::HighPerformanceGpu, std::nullopt, /*allowCpuFallback*/ false});
    if (!gpu) {
        std::printf("SKIPPED: no GPU device available (%s)\n", gpu.error().message.c_str());
        return 77;
    }
    std::printf("device: %s (%s)\n", gpu->info().name.c_str(), std::string(toString(gpu->backend())).c_str());
    auto add = gpu->createBuiltinKernel(BuiltinKernel::VectorAddF32);
    if (!add) {
        std::printf("SKIPPED: %s\n", add.error().message.c_str());
        return 77;
    }
    constexpr u32 n = 1 << 20;
    std::vector<f32> a(n), b(n), c(n);
    for (u32 i = 0; i < n; ++i) {
        a[i] = static_cast<f32>(i);
        b[i] = 2.0f * static_cast<f32>(i);
    }
    const ComputeBufferDesc desc{n * sizeof(f32), ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "vec"};
    auto ba = gpu->createBuffer(desc);
    auto bb = gpu->createBuffer(desc);
    auto bc = gpu->createBuffer(desc);
    if (!ba || !bb || !bc) {
        std::printf("buffer allocation failed\n");
        return 1;
    }
    ComputeCommandList cmd = gpu->createCommandList();
    if (!cmd.writeBuffer(*ba, 0, std::as_bytes(std::span(a))) || !cmd.writeBuffer(*bb, 0, std::as_bytes(std::span(b))) ||
        !cmd.dispatch(*add, {*ba, *bb, *bc}, constantsOf(n), DispatchSize::linear(n, 256)) ||
        !cmd.readBuffer(*bc, 0, std::as_writable_bytes(std::span(c)))) {
        std::printf("recording failed\n");
        return 1;
    }
    ComputeEvent ev = gpu->defaultQueue().submit(cmd); // 비동기: 여기서 다른 일을 할 수 있다
    if (auto s = ev.wait(); !s) {
        std::printf("execution failed: %s\n", s.error().message.c_str());
        return 1;
    }
    usize wrong = 0;
    for (u32 i = 0; i < n; ++i) {
        wrong += c[i] != a[i] + b[i];
    }
    std::printf("c[12345] = %.1f (expected %.1f); %zu mismatches\n", c[12345], a[12345] + b[12345], wrong);
    return wrong == 0 ? 0 : 1;
}
