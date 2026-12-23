#pragma once
// 의존성 없는 작은 테스트 프레임워크.
//
//   TEST_CASE("buffer write/read") { CHECK(x == 1); REQUIRE_OK(status); if (!gpu) SKIP("no GPU"); }
//
// 결과는 케이스마다 [ PASS ] · [ FAIL ] · [ SKIP ] 로 출력한다. 건너뛴 케이스는 성공으로 세지 않는다.
// 종료 코드: 실패가 있으면 1, 통과한 케이스가 없고 모두 건너뛰었으면 77 (ctest SKIP_RETURN_CODE), 그 밖 0.
// 인자: 부분 문자열을 주면 이름이 그것을 포함하는 케이스만 실행한다. --list 는 목록만.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cpty_test {

struct SkipException {
    std::string reason;
};
struct RequireFailure {};

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

struct State {
    // CHECK 를 parallel_for 본문 (여러 스레드) 에서도 쓴다
    std::atomic<int> failures{0};
    std::atomic<int> checks{0};
    std::vector<std::string> arguments;
};
inline State& state() {
    static State s;
    return s;
}

inline void reportFailure(const char* file, int line, const std::string& what) {
    ++state().failures;
    std::printf("    %s:%d: FAILED: %s\n", file, line, what.c_str());
    std::fflush(stdout);
}

inline bool hasArgument(std::string_view a) {
    for (const auto& s : state().arguments) {
        if (s == a) {
            return true;
        }
    }
    return false;
}

inline bool near(double a, double b, double rel, double absTol = 0.0) {
    if (std::isnan(a) || std::isnan(b)) {
        return std::isnan(a) && std::isnan(b);
    }
    if (std::isinf(a) || std::isinf(b)) {
        return a == b;
    }
    return std::fabs(a - b) <= std::max(absTol, rel * std::max(std::fabs(a), std::fabs(b)));
}

inline int runAll(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        state().arguments.emplace_back(argv[i]);
    }
    std::string filter;
    for (const auto& a : state().arguments) {
        if (a == "--list") {
            for (const auto& c : registry()) {
                std::printf("%s\n", c.name);
            }
            return 0;
        }
        if (!a.starts_with("--")) {
            filter = a;
        }
    }
    int passed = 0;
    int failed = 0;
    int skipped = 0;
    std::vector<std::string> skippedNames;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& c : registry()) {
        if (!filter.empty() && std::string_view(c.name).find(filter) == std::string_view::npos) {
            continue;
        }
        const int before = state().failures;
        std::string skipReason;
        bool skippedCase = false;
        const auto c0 = std::chrono::steady_clock::now();
        try {
            c.fn();
        } catch (const SkipException& s) {
            skippedCase = true;
            skipReason = s.reason;
        } catch (const RequireFailure&) {
            // 이미 보고됨
        } catch (const std::exception& e) {
            reportFailure(__FILE__, __LINE__, std::format("unexpected exception: {}", e.what()));
        } catch (...) {
            reportFailure(__FILE__, __LINE__, "unexpected unknown exception");
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        if (state().failures != before) {
            ++failed;
            std::printf("[ FAIL ] %s (%.1f ms)\n", c.name, ms);
        } else if (skippedCase) {
            ++skipped;
            skippedNames.push_back(std::format("{} — {}", c.name, skipReason));
            std::printf("[ SKIP ] %s — SKIPPED: %s\n", c.name, skipReason.c_str());
        } else {
            ++passed;
            std::printf("[ PASS ] %s (%.1f ms)\n", c.name, ms);
        }
        std::fflush(stdout);
    }
    const double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n%d passed, %d failed, %d SKIPPED (%d checks, %.0f ms)\n", passed, failed, skipped, state().checks.load(), total);
    for (const auto& s : skippedNames) {
        std::printf("  SKIPPED: %s\n", s.c_str());
    }
    if (failed > 0) {
        return 1;
    }
    if (passed == 0 && skipped > 0) {
        std::printf("ALL CASES SKIPPED — reported to CTest as skipped (exit code 77), not as passed.\n");
        return 77;
    }
    return 0;
}

} // namespace cpty_test

#define CPTY_CONCAT2(a, b) a##b
#define CPTY_CONCAT(a, b) CPTY_CONCAT2(a, b)
#define TEST_CASE(name)                                                                              \
    static void CPTY_CONCAT(cptyTest_, __LINE__)();                                                  \
    static const ::cpty_test::Registrar CPTY_CONCAT(cptyReg_, __LINE__)(name, &CPTY_CONCAT(cptyTest_, __LINE__)); \
    static void CPTY_CONCAT(cptyTest_, __LINE__)()

#define CHECK(expr)                                                                \
    do {                                                                           \
        ++::cpty_test::state().checks;                                             \
        if (!(expr)) {                                                             \
            ::cpty_test::reportFailure(__FILE__, __LINE__, #expr);                 \
        }                                                                          \
    } while (0)

#define REQUIRE(expr)                                                              \
    do {                                                                           \
        ++::cpty_test::state().checks;                                             \
        if (!(expr)) {                                                             \
            ::cpty_test::reportFailure(__FILE__, __LINE__, #expr);                 \
            throw ::cpty_test::RequireFailure{};                                   \
        }                                                                          \
    } while (0)

#define CHECK_MSG(expr, ...)                                                                         \
    do {                                                                                             \
        ++::cpty_test::state().checks;                                                               \
        if (!(expr)) {                                                                               \
            ::cpty_test::reportFailure(__FILE__, __LINE__, std::string(#expr) + " — " + std::format(__VA_ARGS__)); \
        }                                                                                            \
    } while (0)

// Status · ComputeResult 가 성공이어야 한다 (실패면 오류 메시지 출력)
#define CHECK_OK(expr)                                                                                          \
    do {                                                                                                        \
        ++::cpty_test::state().checks;                                                                          \
        auto&& cptyR_ = (expr);                                                                                 \
        if (!cptyR_) {                                                                                          \
            ::cpty_test::reportFailure(__FILE__, __LINE__, std::string(#expr) + " → " + cptyR_.error().message); \
        }                                                                                                       \
    } while (0)

#define REQUIRE_OK(expr)                                                                                        \
    do {                                                                                                        \
        ++::cpty_test::state().checks;                                                                          \
        auto&& cptyR_ = (expr);                                                                                 \
        if (!cptyR_) {                                                                                          \
            ::cpty_test::reportFailure(__FILE__, __LINE__, std::string(#expr) + " → " + cptyR_.error().message); \
            throw ::cpty_test::RequireFailure{};                                                                \
        }                                                                                                       \
    } while (0)

// 실패해야 하고, 오류 코드가 expectedCode 여야 한다.
// (매개변수 이름을 code 로 하면 아래의 .code 멤버 접근까지 치환된다 — MSVC 는 이를 받아들여 비교가 무의미해졌었다)
#define CHECK_ERR(expr, expectedCode)                                                                                   \
    do {                                                                                                        \
        ++::cpty_test::state().checks;                                                                          \
        auto&& cptyR_ = (expr);                                                                                 \
        if (cptyR_) {                                                                                           \
            ::cpty_test::reportFailure(__FILE__, __LINE__, std::string(#expr) + " unexpectedly succeeded");     \
        } else if (cptyR_.error().code != (expectedCode)) {                                                             \
            ::cpty_test::reportFailure(__FILE__, __LINE__,                                                      \
                std::format("{} → wrong error {} (expected {}): {}", #expr, static_cast<int>(cptyR_.error().code), static_cast<int>(expectedCode), cptyR_.error().message)); \
        }                                                                                                       \
    } while (0)

#define SKIP(reason) throw ::cpty_test::SkipException { std::string(reason) }

#define CPTY_TEST_MAIN                                       \
    int main(int argc, char** argv) { return ::cpty_test::runAll(argc, argv); }
