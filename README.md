# Computoryta

C++23 크로스 플랫폼 범용 고성능 연산 SDK. CPU 멀티스레드 · SIMD · GPU Compute · 비동기 실행을 하나의 인터페이스로 제공한다.
게임 엔진이나 특정 애플리케이션에 종속되지 않는다.

- 버전 **0.1.0** · 네임스페이스 `computoryta` · CMake 패키지 `Computoryta` · C ABI 접두사 `cpty_`
- 문서: [아키텍처](docs/ARCHITECTURE.md) · [검증 현황](docs/VERIFICATION.md) · [벤치마크](docs/BENCHMARKS.md) ·
  [수치 정확성](docs/NUMERICS.md) · [C ABI](docs/C_ABI.md) · [CHANGELOG](CHANGELOG.md) · [ROADMAP](ROADMAP.md)

## 0.1.0 에서 쓸 수 있는 것

| 영역 | 내용 | 상태 |
|---|---|---|
| Core API | `ComputeContext` · `ComputeDevice` · `ComputeBuffer` · `ComputeKernel` · `ComputeQueue` · `ComputeCommandList` · `ComputeEvent` · `ComputeFence` · `ComputeGraph` · `ComputeResult`/`ComputeError` | 구현 · 시험 |
| CPU 백엔드 | CPU 도 하나의 `ComputeDevice` — 같은 Buffer · Kernel · CommandList 코드가 GPU 없이 동작 (CPU Fallback) | 구현 · 시험 |
| CPU 병렬 | `parallel_for` · `parallel_for_each` · `parallel_transform` · `parallel_reduce` · `parallel_scan` · `parallel_sort` · `parallel_invoke` · `parallel_batch` · 작업 분할 정책 · 작은 작업 순차 실행 | 구현 · 시험 |
| SIMD | 런타임 탐지 (CPUID + XGETBV) · 자동/수동 백엔드 · Scalar · SSE2 · SSE4.1 · AVX · AVX2+FMA · AVX-512F · NEON | x86 경로 실행 검증 (AVX-512 · NEON 은 미실행 — VERIFICATION.md) |
| GPU: Direct3D 12 | 장치 열거 · 기능/한도 조회 · 큐 · 파이프라인 캐시 · DXIL/DXBC 커널 · Dispatch · Indirect Dispatch · 업로드/다운로드/장치 간 복사 · 자동 배리어 · Fence · GPU 타임스탬프 · 장치 손실 감지 · WARP | 구현 · NVIDIA · Intel · WARP 에서 시험 |
| GPU: Vulkan · Metal | — | **미구현** (0.2.0). 빌드 옵션을 켜면 configure 가 실패한다 |
| 내장 커널 | fill_u32 · vector add/mul · saxpy · matmul · reduce_sum · conv3x3 (CPU · GPU 같은 인터페이스) | 구현 · 시험 |
| 실행 정책 | Sequential · Parallel · SIMD · ParallelSIMD · GPU · Auto (이유 문자열을 돌려주는 비용 모델) | 구현 · 시험 |
| 비동기 | submit · poll · wait · waitFor · waitAll · waitAny · 완료 콜백 · 큐 간 Event 의존 · Fence signal/wait · 시작 전 취소 | 구현 · 시험 |
| Compute Graph | DAG · 위상 정렬 · 순환 검출 · 독립 노드 병렬 실행 · 자원 접근 선언으로 의존 자동 생성 · 실패 전파 · 재사용 | 구현 · 시험 |
| 메모리 | 메모리 유형 (DeviceLocal · Upload · Readback · Shared) · 정렬 · Map/Unmap · `ComputeMemoryPool` · 사용량 통계 | 구현 · 시험 |
| 프로파일링 | 제출별 큐 대기 · 실행 · 장치 (타임스탬프) 시간 · 복사 바이트 · `ComputeProfiler` 요약. 빌드 옵션으로 완전히 제거 가능 | 구현 · 시험 |
| C ABI | 불투명 핸들 · 구조체 버전 · ABI 버전 · 오류 코드 + 스레드별 메시지 · 예외 차단 | 구현 · C99 시험 |

## 빠른 시작

```cpp
#include <computoryta/Computoryta.hpp>
using namespace computoryta;

int main() {
    auto ctx = ComputeContext::create();          // CPU 장치 + 사용 가능한 GPU
    if (!ctx) return 1;

    // 1) 정책 단위 연산 — CPU / SIMD / GPU 를 고르거나 Auto 에 맡긴다
    ComputeOps ops(*ctx);
    std::vector<float> a(1'000'000, 1.0f), b(a.size(), 2.0f), c(a.size());
    if (!ops.add(ExecutionPolicy::Auto, a, b, c)) return 1;
    std::println("{}: {}", toString(ops.lastDecision().policy), ops.lastDecision().reason);

    // 2) 명령 목록 — CPU 장치와 GPU 장치에서 같은 코드
    auto dev = ctx->selectDevice();               // GPU 우선, 없으면 CPU
    auto kernel = dev->createBuiltinKernel(BuiltinKernel::VectorAddF32);
    ComputeBufferDesc desc{a.size() * 4, ComputeMemoryUsage::DeviceLocal};
    auto ba = dev->createBuffer(desc), bb = dev->createBuffer(desc), bc = dev->createBuffer(desc);
    auto cmd = dev->createCommandList();
    // 기록 단계에서 범위 · 사용 플래그 · 장치 일치를 검사한다 (결과는 [[nodiscard]] Status)
    if (!cmd.writeBuffer(*ba, 0, std::as_bytes(std::span(a))) || !cmd.writeBuffer(*bb, 0, std::as_bytes(std::span(b))) ||
        !cmd.dispatch(*kernel, {*ba, *bb, *bc}, constantsOf(static_cast<u32>(a.size())), DispatchSize::linear(a.size(), 256)) ||
        !cmd.readBuffer(*bc, 0, std::as_writable_bytes(std::span(c))))
        return 1;
    ComputeEvent ev = dev->defaultQueue().submit(cmd);   // 비동기
    return ev.wait() ? 0 : 1;
}
```

모든 실패 가능한 호출은 `ComputeResult<T>` (= `std::expected<T, ComputeError>`) 또는 `Status` 를 돌려준다 — 예외를 던지지 않는다.
전체 예제는 [examples/](examples) (장치 정보 · CPU 병렬 · SIMD · GPU 벡터 덧셈 · GPU 행렬 곱 · 비동기 · Compute Graph · 백엔드 비교 · C API).

## 빌드

요구 사항: CMake 3.28+, Ninja, C++23 컴파일러 (MSVC 19.40+ 로 검증, GCC 14 · Clang 19 · Apple Clang 대상 — 미검증).
Axiontela 0.1.0 (필수, 비공개 링크) 은 `axiontela.lock.json` 의 릴리스 패키지를 SHA-256 검증 후 자동으로 받는다
(`COMPUTORYTA_AXIONTELA_MODE=PACKAGE`, 기본). `SOURCE` 모드는 `../Axiontela` 체크아웃을 쓴다.

```powershell
.\build.cmd --preset windows-msvc
```
```powershell
.\build.cmd --build build/windows-msvc --config Release
```
```powershell
.\build.cmd ctest --test-dir build/windows-msvc -C Release --output-on-failure
```

`build.cmd` 는 Visual Studio 개발자 환경 (vcvars64) 을 연 뒤 cmake 를 부른다. Linux / macOS 는 `cmake --preset linux-gcc` · `macos-appleclang`.

| 옵션 | 기본 | 뜻 |
|---|---|---|
| `COMPUTORYTA_BUILD_STATIC` / `_SHARED` | ON / ON | 정적 · 공유 C++ 라이브러리 |
| `COMPUTORYTA_ENABLE_C_API` | ON | C ABI 공유 라이브러리 `computoryta_c` |
| `COMPUTORYTA_BUILD_TESTS` / `_EXAMPLES` / `_BENCHMARKS` | 최상위 프로젝트면 ON | |
| `COMPUTORYTA_ENABLE_CPU` | ON | 끌 수 없다 (Fallback 장치) |
| `COMPUTORYTA_ENABLE_SIMD` | ON | OFF 면 스칼라만 |
| `COMPUTORYTA_ENABLE_D3D12` | Windows 면 ON | 내장 커널은 Windows SDK 의 dxc (없으면 fxc) 로 빌드 시 컴파일 |
| `COMPUTORYTA_ENABLE_VULKAN` / `_METAL` | OFF | 0.1.0 에 없다 — ON 이면 configure 실패 |
| `COMPUTORYTA_ENABLE_PROFILING` | ON | OFF 면 측정 코드가 빌드에서 빠진다 |
| `COMPUTORYTA_ENABLE_RUNTIME_SHADER_COMPILER` | ON | `ShaderFormat::Hlsl` (d3dcompiler_47 을 실행 시 로드) |

## 패키지로 사용

```cmake
find_package(Computoryta 0.1 CONFIG REQUIRED)
target_link_libraries(MyApplication PRIVATE Computoryta::Computoryta)   # 또는 ::Static · ::Shared · ::C
```

바이너리 패키지 (`tools/package.cmake`): `include/` · `lib/` (정적 · import 라이브러리, Debug 는 접미사 `d`) · `bin/` (DLL) ·
`lib/cmake/Computoryta/` · `share/computoryta/shaders/` (내장 커널 DXIL + HLSL 소스) · `share/doc/Computoryta/` (LICENSE · 문서 ·
`dependencies.json`) · `deps/Axiontela/` (정적 라이브러리 소비자용) · `checksums.sha256`.

## 기존 SDK 와의 관계

- **Axiontela** — 필수 의존 (작업 시스템 · CPU 정보). 공개 헤더에 노출하지 않는다.
- **Math SDK (Mathoryta)** — 역할 분리 (알고리즘 vs 병렬 실행 · 가속). 링크 의존 없음.
- **Graphoryta** — 선택적 상호운용: 외부 `ID3D12Device` 공유 (`ComputeContextDesc::externalD3D12Device`) · `nativeHandles()`. 링크 의존 없음.
- 그 밖의 SDK 는 Computoryta 를 쓰는 쪽이다 (순환 의존 금지).

## 라이선스

[LICENSE](LICENSE)
