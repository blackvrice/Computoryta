#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

int main() {
    using namespace computoryta;
    auto ctx = ComputeContext::create();
    if (!ctx) {
        std::printf("context: %s\n", ctx.error().message.c_str());
        return 1;
    }
    ComputeOps ops(*ctx);
    std::vector<f32> a(100000, 1.0f), b(100000, 2.0f), c(100000);
    if (auto s = ops.add(ExecutionPolicy::Auto, a, b, c); !s || c[99999] != 3.0f) {
        return 1;
    }
    std::printf("Computoryta %s consumer OK: %zu device(s), SIMD %s, add via %s\n", libraryVersion().string, ctx->devices().size(),
        std::string(toString(activeSimdBackend())).c_str(), std::string(toString(ops.lastDecision().policy)).c_str());
    return 0;
}
