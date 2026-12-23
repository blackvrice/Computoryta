// SIMD — 런타임 탐지 · 디스패치 · 백엔드별 결과를 스칼라 참조와 비교 (꼬리 원소 · 비정렬 · NaN/Inf · 수치 모드)
#include <bit>
#include <cmath>
#include <limits>
#include <random>

#include <computoryta/Computoryta.hpp>

#include "TestFramework.hpp"

using namespace computoryta;
namespace s = computoryta::simd;

namespace {

std::vector<SimdBackend> kernelBackends() {
    std::vector<SimdBackend> out;
    for (u32 i = 0; i < kSimdBackendCount; ++i) {
        const auto b = static_cast<SimdBackend>(i);
        if (b == SimdBackend::Sse42 || b == SimdBackend::Sve || b == SimdBackend::Sve2) {
            continue; // 탐지 전용
        }
        if (isSimdBackendAvailable(b)) {
            out.push_back(b);
        }
    }
    return out;
}

bool sameBits(f32 a, f32 b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    return std::bit_cast<u32>(a) == std::bit_cast<u32>(b);
}

// 크기 · 시작 오프셋 (비정렬) 조합
const usize kSizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1023, 4099};
const usize kOffsets[] = {0, 1, 3};

struct Data {
    std::vector<f32> a, b, c;
};

Data makeData(usize n, u32 seed, bool special) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<f32> d(-100.0f, 100.0f);
    Data r;
    r.a.resize(n + 4);
    r.b.resize(n + 4);
    r.c.resize(n + 4);
    for (usize i = 0; i < n + 4; ++i) {
        r.a[i] = d(rng);
        r.b[i] = d(rng);
        r.c[i] = d(rng);
        if (r.b[i] == 0.0f) {
            r.b[i] = 1.0f;
        }
    }
    if (special && n >= 8) {
        const f32 inf = std::numeric_limits<f32>::infinity();
        const f32 nan = std::numeric_limits<f32>::quiet_NaN();
        r.a[1] = inf;
        r.a[2] = -inf;
        r.a[3] = nan;
        r.b[4] = nan;
        r.a[5] = -0.0f;
        r.b[6] = std::numeric_limits<f32>::denorm_min();
        r.a[7] = std::numeric_limits<f32>::max();
    }
    return r;
}

} // namespace

TEST_CASE("detection: CPU features, OS state and availability are consistent") {
    const auto& f = cpuFeatures();
    std::printf("    arch=%s sse2=%d sse4.1=%d sse4.2=%d avx=%d avx2=%d fma=%d f16c=%d avx512f=%d osxsave=%d ymm=%d zmm=%d neon=%d\n",
        std::string(f.architecture).c_str(), f.sse2, f.sse41, f.sse42, f.avx, f.avx2, f.fma, f.f16c, f.avx512f, f.osxsave, f.osYmmState, f.osZmmState,
        f.neon);
    CHECK(isSimdBackendAvailable(SimdBackend::Scalar));
    for (u32 i = 0; i < kSimdBackendCount; ++i) {
        const auto b = static_cast<SimdBackend>(i);
        if (isSimdBackendAvailable(b)) {
            CHECK(isSimdBackendCompiled(b));
            CHECK(isSimdBackendSupportedByCpu(b));
        }
        std::printf("    %-9s compiled=%d cpu=%d available=%d\n", std::string(toString(b)).c_str(), isSimdBackendCompiled(b), isSimdBackendSupportedByCpu(b),
            isSimdBackendAvailable(b));
    }
    // AVX 계열은 OS 의 YMM 상태 저장까지 확인해야 한다
    if (isSimdBackendSupportedByCpu(SimdBackend::Avx)) {
        CHECK(f.avx && f.osxsave && f.osYmmState);
    }
    if (isSimdBackendSupportedByCpu(SimdBackend::Avx512)) {
        CHECK(f.avx512f && f.osZmmState);
    }
    if (f.architecture == "x86-64") {
        CHECK(f.sse2); // x86-64 기준선
        CHECK(isSimdBackendAvailable(SimdBackend::Sse2) == isSimdBackendCompiled(SimdBackend::Sse2));
    }
    // 탐지 전용 항목은 커널이 없다 — 사용 가능하다고 하지 않는다
    CHECK(!isSimdBackendAvailable(SimdBackend::Sse42));
    CHECK(!isSimdBackendAvailable(SimdBackend::Sve));
    CHECK(!isSimdBackendAvailable(SimdBackend::Sve2));
    std::printf("    best=%s active=%s\n", std::string(toString(bestSimdBackend())).c_str(), std::string(toString(activeSimdBackend())).c_str());
}

TEST_CASE("dispatch: manual backend selection and rejection of unavailable backends") {
    const SimdBackend best = bestSimdBackend();
    CHECK(isSimdBackendAvailable(best));
    CHECK_OK(setSimdBackend(SimdBackend::Scalar));
    CHECK(activeSimdBackend() == SimdBackend::Scalar);
    for (u32 i = 0; i < kSimdBackendCount; ++i) {
        const auto b = static_cast<SimdBackend>(i);
        if (!isSimdBackendAvailable(b)) {
            CHECK_ERR(setSimdBackend(b), ErrorCode::Unsupported); // Illegal Instruction 대신 오류
            std::vector<f32> x(8, 1.0f), y(8);
            CHECK_ERR(s::add(x, x, y, s::SimdOptions{b, NumericMode::Default}), ErrorCode::Unsupported);
        }
    }
    resetSimdBackend();
    CHECK(isSimdBackendAvailable(activeSimdBackend())); // best, or COMPUTORYTA_SIMD if set
}

TEST_CASE("accuracy: element-wise ops are bit-identical to scalar on every backend") {
    const s::SimdOptions scalar{SimdBackend::Scalar, NumericMode::Default};
    for (SimdBackend b : kernelBackends()) {
        const s::SimdOptions o{b, NumericMode::Default};
        int mismatches = 0;
        for (usize n : kSizes) {
            for (usize off : kOffsets) {
                for (bool special : {false, true}) {
                    Data d = makeData(n + off, static_cast<u32>(n * 7 + off), special);
                    std::span<const f32> a(d.a.data() + off, n), bb(d.b.data() + off, n), c(d.c.data() + off, n);
                    std::vector<f32> r1(n + 1), r2(n + 1);
                    std::span<f32> o1(r1.data() + (off % 2), n), o2(r2.data() + (off % 2), n);
                    auto cmp = [&](const char* what) {
                        for (usize i = 0; i < n; ++i) {
                            if (!sameBits(o1[i], o2[i])) {
                                if (mismatches++ < 5) {
                                    std::printf("    %s %s n=%zu off=%zu i=%zu: %a vs %a\n", std::string(toString(b)).c_str(), what, n, off, i,
                                        static_cast<double>(o1[i]), static_cast<double>(o2[i]));
                                }
                                return;
                            }
                        }
                    };
#define CPTY_BIN(fn)                                \
    CHECK_OK(s::fn(a, bb, o1, scalar));             \
    CHECK_OK(s::fn(a, bb, o2, o));                  \
    cmp(#fn);
                    CPTY_BIN(add)
                    CPTY_BIN(sub)
                    CPTY_BIN(mul)
                    CPTY_BIN(div)
                    CPTY_BIN(min)
                    CPTY_BIN(max)
#undef CPTY_BIN
                    CHECK_OK(s::clamp(a, -50.0f, 25.0f, o1, scalar));
                    CHECK_OK(s::clamp(a, -50.0f, 25.0f, o2, o));
                    cmp("clamp");
                    CHECK_OK(s::abs(a, o1, scalar));
                    CHECK_OK(s::abs(a, o2, o));
                    cmp("abs");
                    CHECK_OK(s::sqrt(a, o1, scalar));
                    CHECK_OK(s::sqrt(a, o2, o));
                    cmp("sqrt");
                    CHECK_OK(s::scale(a, 1.5f, o1, scalar));
                    CHECK_OK(s::scale(a, 1.5f, o2, o));
                    cmp("scale");
                    // axpy (Default: 융합하지 않음 → 스칼라와 같다)
                    std::copy(c.begin(), c.end(), o1.begin());
                    std::copy(c.begin(), c.end(), o2.begin());
                    CHECK_OK(s::axpy(0.75f, a, o1, scalar));
                    CHECK_OK(s::axpy(0.75f, a, o2, o));
                    cmp("axpy");
                    // compare · select
                    std::vector<u32> m1(n), m2(n);
                    for (CompareOp op : {CompareOp::Less, CompareOp::LessEqual, CompareOp::Greater, CompareOp::GreaterEqual, CompareOp::Equal, CompareOp::NotEqual}) {
                        CHECK_OK(s::compare(a, bb, op, m1, scalar));
                        CHECK_OK(s::compare(a, bb, op, m2, o));
                        if (m1 != m2 && mismatches++ < 5) {
                            std::printf("    %s compare op=%u n=%zu mismatch\n", std::string(toString(b)).c_str(), static_cast<u32>(op), n);
                        }
                    }
                    CHECK_OK(s::select(m1, a, bb, o1, scalar));
                    CHECK_OK(s::select(m1, a, bb, o2, o));
                    cmp("select");
                }
            }
        }
        CHECK_MSG(mismatches == 0, "{}: {} mismatches", toString(b), mismatches);
    }
}

TEST_CASE("accuracy: fma, transform4, reductions within documented tolerance") {
    const s::SimdOptions scalar{SimdBackend::Scalar, NumericMode::Default};
    for (SimdBackend b : kernelBackends()) {
        for (NumericMode mode : {NumericMode::Strict, NumericMode::Default, NumericMode::Fast}) {
            const s::SimdOptions o{b, mode};
            for (usize n : {usize{1}, usize{3}, usize{17}, usize{1000}, usize{100003}}) {
                Data d = makeData(n, static_cast<u32>(n), false);
                std::span<const f32> a(d.a.data(), n), bb(d.b.data(), n), c(d.c.data(), n);
                // 기준: double 로 계산한 값
                double refDot = 0.0, refSum = 0.0, absDot = 0.0, absSum = 0.0;
                for (usize i = 0; i < n; ++i) {
                    refDot += static_cast<double>(a[i]) * bb[i];
                    absDot += std::fabs(static_cast<double>(a[i]) * bb[i]);
                    refSum += a[i];
                    absSum += std::fabs(static_cast<double>(a[i]));
                }
                auto dot = s::dot(a, bb, o);
                auto sum = s::sum(a, o);
                REQUIRE_OK(dot);
                REQUIRE_OK(sum);
                // 오차 한계: n · eps · Σ|x| (부동소수점 합의 표준 상한)
                const double eps = std::numeric_limits<f32>::epsilon();
                CHECK_MSG(std::fabs(*dot - refDot) <= static_cast<double>(n) * eps * absDot + 1e-30, "{} {} dot n={} {} vs {}", toString(b), static_cast<u32>(mode), n,
                    *dot, refDot);
                CHECK_MSG(std::fabs(*sum - refSum) <= static_cast<double>(n) * eps * absSum + 1e-30, "{} sum n={}", toString(b), n);
                if (mode == NumericMode::Strict) {
                    // Strict: 백엔드와 무관하게 순차 누적 — 스칼라와 비트 단위로 같다
                    auto sd = s::dot(a, bb, s::SimdOptions{SimdBackend::Scalar, NumericMode::Strict});
                    auto ss = s::sum(a, s::SimdOptions{SimdBackend::Scalar, NumericMode::Strict});
                    CHECK(sameBits(*dot, *sd));
                    CHECK(sameBits(*sum, *ss));
                }
                auto mn = s::minValue(a, o);
                auto mx = s::maxValue(a, o);
                CHECK(*mn == *std::min_element(a.begin(), a.end()));
                CHECK(*mx == *std::max_element(a.begin(), a.end()));
                // fma: Strict 는 std::fma 와 같다, 그 밖은 한 번의 반올림 차이 이내
                std::vector<f32> r(n);
                CHECK_OK(s::fma(a, bb, c, r, o));
                bool fmaOk = true;
                for (usize i = 0; i < n; ++i) {
                    const f32 exact = std::fma(a[i], bb[i], c[i]);
                    if (mode == NumericMode::Strict) {
                        fmaOk &= sameBits(r[i], exact);
                    } else {
                        const double tol = 2.0 * eps * (std::fabs(static_cast<double>(a[i]) * bb[i]) + std::fabs(static_cast<double>(c[i]))) + 1e-37;
                        fmaOk &= std::fabs(static_cast<double>(r[i]) - exact) <= tol;
                    }
                }
                CHECK_MSG(fmaOk, "{} fma mode {}", toString(b), static_cast<u32>(mode));
            }
            // transform4: 스칼라와 같은 순서 (Default/Strict 는 비트 동일, Fast 는 허용 오차)
            const std::array<f32, 16> m{1.5f, 0.25f, -2.0f, 0.0f, 3.0f, 1.0f, 0.5f, 0.0f, -1.0f, 2.0f, 1.0f, 0.0f, 10.0f, -5.0f, 2.5f, 1.0f};
            Data d = makeData(4 * 37, 99, false);
            std::vector<f32> r1(4 * 37), r2(4 * 37);
            CHECK_OK(s::transform4(m, std::span<const f32>(d.a.data(), 4 * 37), r1, scalar));
            CHECK_OK(s::transform4(m, std::span<const f32>(d.a.data(), 4 * 37), r2, o));
            bool tOk = true;
            for (usize i = 0; i < r1.size(); ++i) {
                tOk &= mode == NumericMode::Fast ? cpty_test::near(r1[i], r2[i], 1e-5, 1e-4) : sameBits(r1[i], r2[i]);
            }
            CHECK_MSG(tOk, "{} transform4 mode {}", toString(b), static_cast<u32>(mode));
        }
    }
}

TEST_CASE("conversion and memory copy match scalar on every backend") {
    const s::SimdOptions scalar{SimdBackend::Scalar, NumericMode::Default};
    const f32 inf = std::numeric_limits<f32>::infinity();
    std::vector<f32> f{0.0f, -0.0f, 0.5f, 1.5f, 2.5f, -2.5f, 65504.0f, 70000.0f, 1e-8f, -1e-5f, inf, -inf, std::numeric_limits<f32>::quiet_NaN(), 3e9f, -3e9f,
        123.456f, -7.75f, 1.0f / 3.0f, 6.0e-5f, 1e20f};
    std::vector<i32> ints{0, 1, -1, 16777217, -16777217, std::numeric_limits<i32>::max(), std::numeric_limits<i32>::min(), 42, -1000, 7, 8, 9, 10, 11, 12, 13, 14};
    std::vector<u8> bytes(37);
    for (usize i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<u8>(i * 7);
    }
    for (SimdBackend b : kernelBackends()) {
        const s::SimdOptions o{b, NumericMode::Default};
        std::vector<f32> a1(ints.size()), a2(ints.size());
        CHECK_OK(s::convertI32ToF32(ints, a1, scalar));
        CHECK_OK(s::convertI32ToF32(ints, a2, o));
        CHECK(a1 == a2);
        for (bool nearest : {false, true}) {
            std::vector<i32> i1(f.size()), i2(f.size());
            CHECK_OK(s::convertF32ToI32(f, i1, nearest, scalar));
            CHECK_OK(s::convertF32ToI32(f, i2, nearest, o));
            CHECK_MSG(i1 == i2, "{} f32->i32 nearest={}", toString(b), nearest);
        }
        std::vector<u16> h1(f.size()), h2(f.size());
        CHECK_OK(s::convertF32ToF16(f, h1, scalar));
        CHECK_OK(s::convertF32ToF16(f, h2, o));
        bool hOk = true;
        for (usize i = 0; i < f.size(); ++i) {
            // NaN 은 페이로드가 달라도 NaN 이면 같다
            const bool n1 = (h1[i] & 0x7C00) == 0x7C00 && (h1[i] & 0x03FF) != 0;
            const bool n2 = (h2[i] & 0x7C00) == 0x7C00 && (h2[i] & 0x03FF) != 0;
            hOk &= (n1 && n2) || h1[i] == h2[i];
        }
        CHECK_MSG(hOk, "{} f32->f16", toString(b));
        std::vector<f32> back1(f.size()), back2(f.size());
        CHECK_OK(s::convertF16ToF32(h1, back1, scalar));
        CHECK_OK(s::convertF16ToF32(h1, back2, o));
        bool bOk = true;
        for (usize i = 0; i < f.size(); ++i) {
            bOk &= sameBits(back1[i], back2[i]);
        }
        CHECK(bOk);
        std::vector<f32> u1(bytes.size()), u2(bytes.size());
        CHECK_OK(s::convertU8ToF32(bytes, u1, 1.0f / 255.0f, scalar));
        CHECK_OK(s::convertU8ToF32(bytes, u2, 1.0f / 255.0f, o));
        CHECK(u1 == u2);
        std::vector<std::byte> src(1000 + 13), dst(1000 + 13);
        for (usize i = 0; i < src.size(); ++i) {
            src[i] = static_cast<std::byte>(i * 31);
        }
        CHECK_OK(s::copy(std::span(src).subspan(3), std::span(dst).subspan(1, src.size() - 3), o));
        CHECK(std::equal(src.begin() + 3, src.end(), dst.begin() + 1));
    }
    // 알려진 값: f16 의 가장 가까운 짝수 반올림 · 오버플로 → inf
    std::vector<f32> v{1.0f, 65504.0f, 65520.0f, 0.0f};
    std::vector<u16> h(4);
    CHECK_OK(s::convertF32ToF16(v, h, scalar));
    CHECK(h[0] == 0x3C00);
    CHECK(h[1] == 0x7BFF);
    CHECK(h[2] == 0x7C00);
    CHECK(h[3] == 0x0000);
    // f32 → i32: NaN → 0, 범위 밖은 포화
    std::vector<f32> sat{std::numeric_limits<f32>::quiet_NaN(), 1e20f, -1e20f, 2.5f};
    std::vector<i32> si(4);
    CHECK_OK(s::convertF32ToI32(sat, si, true, scalar));
    CHECK(si[0] == 0);
    CHECK(si[1] == std::numeric_limits<i32>::max());
    CHECK(si[2] == std::numeric_limits<i32>::min());
    CHECK(si[3] == 2); // 짝수 반올림
}

TEST_CASE("validation: size mismatch, partial overlap, empty input") {
    std::vector<f32> a(16, 1.0f), b(15, 1.0f), out(16);
    CHECK_ERR(s::add(a, b, out), ErrorCode::InvalidArgument);
    CHECK_OK(s::add(a, a, a)); // 같은 위치 (제자리) 는 허용
    CHECK_ERR(s::add(std::span<const f32>(a).subspan(1, 8), std::span<const f32>(a).subspan(1, 8), std::span(a).subspan(0, 8)), ErrorCode::InvalidArgument);
    CHECK_ERR(s::minValue(std::span<const f32>{}), ErrorCode::InvalidArgument);
    auto z = s::sum(std::span<const f32>{});
    REQUIRE_OK(z);
    CHECK(*z == 0.0f);
    std::vector<f32> t(6);
    std::array<f32, 16> m{};
    CHECK_ERR(s::transform4(m, std::span<const f32>(t.data(), 6), t), ErrorCode::InvalidArgument);
}

CPTY_TEST_MAIN
