#include "TestFramework.hpp"

#include <computoryta/ops/BatchOps.hpp>

#include <array>
#include <cmath>

using namespace computoryta;

TEST_CASE("BatchOps v0.2: saxpy, dot, minmax, normalize") {
    const std::array<f32, 4> x{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<f32, 4> y{10.0f, 20.0f, 30.0f, 40.0f};
    std::array<f32, 4> out{};

    CHECK_OK(batchSaxpy(2.0f, x, y, out));
    CHECK(std::fabs(out[0] - 12.0f) < 1e-5f);
    CHECK(std::fabs(out[3] - 48.0f) < 1e-5f);

    auto dot = batchDot(x, y);
    REQUIRE_OK(dot);
    CHECK(std::fabs(*dot - 300.0) < 1e-6);

    auto mm = batchReduceMinMax(x);
    REQUIRE_OK(mm);
    CHECK(mm->minIndex == 0u);
    CHECK(mm->maxIndex == 3u);

    const std::array<f32, 2> v{3.0f, 4.0f};
    std::array<f32, 2> unit{};
    auto norm = batchNormalize(v, unit);
    REQUIRE_OK(norm);
    CHECK(std::fabs(*norm - 5.0) < 1e-6);
    CHECK(std::fabs(unit[0] - 0.6f) < 1e-5f);
    CHECK(std::fabs(unit[1] - 0.8f) < 1e-5f);
}

CPTY_TEST_MAIN
