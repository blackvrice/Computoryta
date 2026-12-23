// 샘플: SIMD 벡터 연산 — 자동 선택된 백엔드와 스칼라 결과 비교, 백엔드 수동 지정
#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    std::printf("best SIMD backend: %s\n", std::string(toString(bestSimdBackend())).c_str());
    const usize n = 1003; // SIMD 폭의 배수가 아님 — 꼬리 원소 처리
    std::vector<f32> a(n), b(n), out(n), ref(n);
    for (usize i = 0; i < n; ++i) {
        a[i] = static_cast<f32>(i) * 0.5f;
        b[i] = 2.0f - static_cast<f32>(i % 5);
    }
    if (auto s = simd::add(a, b, out); !s) {
        std::printf("add failed: %s\n", s.error().message.c_str());
        return 1;
    }
    (void)simd::add(a, b, ref, simd::SimdOptions{SimdBackend::Scalar, NumericMode::Default});
    std::printf("add: SIMD == scalar: %s\n", out == ref ? "yes" : "no");

    auto dotD = simd::dot(a, b);
    auto dotS = simd::dot(a, b, simd::SimdOptions{std::nullopt, NumericMode::Strict});
    std::printf("dot: default=%.3f strict(sequential)=%.3f\n", *dotD, *dotS);

    (void)simd::clamp(a, 10.0f, 100.0f, out);
    std::printf("clamp: out[0]=%.1f out[1002]=%.1f\n", out[0], out[1002]);

    std::vector<u32> mask(n);
    (void)simd::compare(a, b, CompareOp::Greater, mask);
    (void)simd::select(mask, a, b, out); // max 를 mask 로
    std::printf("select(a > b): out[3]=%.1f\n", out[3]);

    const std::array<f32, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1}; // 열 우선 이동 행렬
    std::vector<f32> pts{1, 2, 3, 1, 4, 5, 6, 1};
    std::vector<f32> moved(8);
    (void)simd::transform4(m, pts, moved);
    std::printf("transform4: (%.0f %.0f %.0f) (%.0f %.0f %.0f)\n", moved[0], moved[1], moved[2], moved[4], moved[5], moved[6]);

    std::vector<u16> half(n);
    (void)simd::convertF32ToF16(a, half);
    std::vector<f32> back(n);
    (void)simd::convertF16ToF32(half, back);
    std::printf("f32 -> f16 -> f32: a[1001]=%.2f back=%.2f\n", a[1001], back[1001]);

    for (u32 i = 0; i < kSimdBackendCount; ++i) {
        const auto bk = static_cast<SimdBackend>(i);
        auto s = simd::sum(a, simd::SimdOptions{bk, NumericMode::Default});
        if (s) {
            std::printf("  sum with %-9s = %.3f\n", std::string(toString(bk)).c_str(), *s);
        } else {
            std::printf("  sum with %-9s : %s\n", std::string(toString(bk)).c_str(), s.error().message.c_str());
        }
    }
    return 0;
}
