# 검증 현황 (0.1.0)

검증은 세 단계로 구분해 적는다. 하나라도 하지 않은 것은 "했다" 고 표시하지 않는다.

| 단계 | 뜻 |
|---|---|
| **실행 검증** | 그 플랫폼 · 하드웨어에서 빌드하고 시험을 실제로 실행해 통과했다 |
| **컴파일 검증** | 빌드만 했다 (실행하지 않았다) |
| **미검증** | 이 환경에서 빌드도 하지 못했다. 코드는 있지만 동작을 확인하지 않았다 |

## 1. 개발 환경에서 실제로 한 것 (2026-12-18)

환경: Windows 11 Pro (x86-64), Visual Studio 2022 (MSVC 19.44), CMake 3.31, Ninja Multi-Config, Windows SDK 10.0.26100 (dxc).
CPU: **Intel Core i7-14700K** (8P + 12E, 28 스레드, AVX2 + FMA · AVX-512 없음). GPU: **NVIDIA GeForce GTX 1660 SUPER** (외장, 6 GB) · **Intel UHD Graphics 770** (내장, UMA) · WARP (소프트웨어).

| 항목 | 결과 |
|---|---|
| `windows-msvc` 프리셋 Debug · Release 빌드 (`COMPUTORYTA_WARNINGS_AS_ERRORS=ON`, 정적 + 공유 + C ABI) | 경고 0, 성공 |
| CTest Debug | 18 / 18 통과 (Skipped 0) |
| CTest Release | 18 / 18 통과 (Skipped 0) |
| `test_gpu` (하드웨어 GPU 2개 각각) | 통과 — GTX 1660 SUPER · UHD 770 모두에서 모든 경우 실행 |
| `test_gpu_warp` (WARP) | 통과 — 다중 장치 경우 1개는 WARP 장치가 하나뿐이라 **SKIPPED** (출력에 표시) |
| `test_simd` · `test_simd_forced_scalar` (`COMPUTORYTA_SIMD=scalar`) | 통과 — 이 CPU 에서 사용 가능한 Scalar · SSE2 · SSE4.1 · AVX · AVX2+FMA 경로를 모두 스칼라와 비교 (AVX-512 는 CPU 미지원 — 시험은 탐지 결과 `AVX-512F compiled=1 cpu=0 available=0` 을 출력하고 그 백엔드를 비교 대상에서 뺀다) |
| 샘플 9개 (CTest `example_*`) | 모두 실행 · 통과 |
| 벤치마크 스모크 (`--quick --max 10000`) | 통과 |
| `test_core` · `test_c_api` · `test_gpu` 10회 반복 (`--repeat until-fail:10`, Debug) | 통과 (경쟁 상태 2건 수정 후 — §4) |
| 설치 → 독립 소비자 프로젝트 (`tools/test_consumer.cmake`) Debug · Release | 통과 (공유 C++ · 정적 C++ · C ABI 소비자 3개) |
| 바이너리 패키지 (`tools/package.cmake`, Debug + Release + Axiontela 동봉) | 생성 · 압축 해제한 패키지만으로 소비자 빌드 · 실행 통과 |
| 전체 벤치마크 (Release) | 실행 — 결과는 BENCHMARKS.md |

### Linux x86-64 · GCC 14 (같은 기계의 Docker 컨테이너)

환경: Docker `ubuntu:24.04` · GCC 14.2.0 · CMake 3.28.3 · Ninja Multi-Config. CPU 는 위와 같은 i7-14700K.
Axiontela 는 SOURCE 모드 (로컬 체크아웃 **0.3.0**) — 잠금 파일의 0.1.0 Linux 패키지는 받지 않았다. 컨테이너에는 GPU 가 없고, Linux GPU 백엔드 (Vulkan) 도 0.1.0 에 없다.

| 항목 | 결과 |
|---|---|
| Debug · Release 빌드 (`-Werror -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion`, 정적 + 공유 + C ABI) | 경고 0, 성공 (§4 의 수정 후) |
| CTest Debug | 14 통과 · 0 실패 · **3 SKIPPED** (`test_gpu` · `example_gpu_vector_add` · `example_gpu_matmul` — GPU 백엔드 없음, 종료 코드 77) |
| CTest Release | 14 통과 · 0 실패 · **3 SKIPPED** (같음) |
| `test_simd` (Release) | 6 통과 — 탐지 `avx2=1 fma=1 avx512f=0 zmm=0`, Scalar · SSE2 · SSE4.1 · AVX · AVX2 경로를 스칼라와 비교 |
| 설치 → 독립 소비자 프로젝트 (Release) | 통과 (3 / 3) |
| Linux 바이너리 패키지 · 벤치마크 | 만들지 않음 · 측정하지 않음 |

## 2. 플랫폼 · 하드웨어별 상태

| 대상 | 상태 | 이유 · 추후 검증 방법 |
|---|---|---|
| Windows x86-64 · MSVC | **실행 검증** | 위 표 |
| Windows x86-64 · D3D12 · NVIDIA (Turing) | **실행 검증** | GTX 1660 SUPER |
| Windows x86-64 · D3D12 · Intel 내장 (Xe-LP) | **실행 검증** | UHD 770 (UMA, `Shared` 메모리 경로 포함) |
| Windows · D3D12 · WARP | **실행 검증** | GPU 없는 CI 에서도 D3D12 코드 경로를 실행하는 수단 |
| Windows · D3D12 · AMD GPU | 미검증 | 장치 없음. AMD GPU 기계에서 `ctest -L gpu` |
| Windows x86-64 · clang-cl | 미검증 | 이 환경에 clang-cl (VS LLVM 구성 요소) 이 없다. CI `windows-clang-cl` 작업 |
| Windows ARM64 · MSVC | 미검증 | 기계 없음. CI `windows-11-arm` 작업 (NEON 경로 · D3D12 on ARM) |
| Linux x86-64 · GCC 14 | **실행 검증** (CPU 장치만) | Docker `ubuntu:24.04` 컨테이너에서 Debug · Release 빌드 · 시험 · 설치 소비자 — §1. Axiontela 는 로컬 0.3.0 체크아웃 (SOURCE) 으로 연결했다 — 잠금 파일의 0.1.0 패키지 조합은 CI `linux-gcc` 작업에서 확인 |
| Linux x86-64 · Clang 19 | 미검증 | CI `linux-clang` 작업 |
| Linux ARM64 · GCC | 미검증 | CI `ubuntu-24.04-arm` 작업 |
| macOS ARM64 · Apple Clang | 미검증 | 기계 없음. CI `macos-15` 작업 |
| SIMD: NEON | 미검증 | ARM64 기계 · CI ARM 작업 (`test_simd` 가 NEON 을 스칼라와 비교한다) |
| SIMD: SVE / SVE2 | 미구현 | 탐지 · 디스패치 자리만 있다 (0.4.0) |
| SIMD: AVX-512F | **컴파일 검증** | 커널은 빌드되지만 i7-14700K 에 AVX-512 가 없어 실행하지 못했다. 런타임 탐지가 이를 막는 것 (Illegal Instruction 없음) 은 확인했다. AVX-512 CPU (Xeon · Zen 4) 에서 `test_simd` |
| SIMD: SSE4.2 | 탐지만 | 탐지 결과를 보고하지만 별도 커널은 없다 (SSE4.1 커널을 쓴다) |
| GPU: Vulkan · Metal | 미구현 | 0.2.0. `COMPUTORYTA_ENABLE_VULKAN/METAL=ON` 은 configure 단계에서 명확히 실패한다 |
| GitHub Actions 워크플로 (`.github/workflows/ci.yml`) | **실행하지 않았다** | 이 저장소는 아직 원격에 올라가지 않았다. 첫 푸시 때 결과를 확인해야 한다 |
| 새니타이저 (ASan · UBSan · TSan) | 미검증 | 프리셋 · CI 작업만 있다. MSVC ASan (`windows-msvc-asan`) 은 로컬에서 실행 가능 — 0.1.0 에서는 돌리지 않았다 |

## 3. GPU 가 없는 CI 에서

GitHub 호스트 러너에는 GPU 가 없다. 그때 `test_gpu` 는 모든 경우를 `SKIPPED: no GPU device` 로 출력하고 종료 코드 77 을 돌려주며,
CTest 는 이를 **Skipped** 로 센다 (성공이 아니다). CI 의 "Report skipped tests" 단계가 Skipped 목록을 작업 요약에 남긴다.
Windows 러너에서는 `test_gpu_warp` 가 WARP 로 D3D12 백엔드를 실제 실행한다 — 이는 D3D12 코드 경로의 검증이지 GPU 하드웨어 검증이 아니다.

## 4. 이 환경에서 발견 · 수정한 문제

| 문제 | 발견 | 수정 |
|---|---|---|
| NVIDIA 에서 `precise` 를 줘도 saxpy 가 CPU 와 비트 단위로 다르다 | `test_gpu` (GTX 1660 SUPER) | 시험을 한 번 반올림 허용으로 바꾸고 NUMERICS.md 에 기록 |
| 이벤트 완료 후 잠깐 동안 제출이 Buffer 참조를 쥐고 있어 `waitIdle()` 직후 메모리 통계가 0 으로 돌아오지 않을 수 있었다 | Debug 의 `test_gpu_warp` 간헐 실패 | D3D12 · CPU 큐 모두 Event 를 끝내기 전에 명령 스냅샷 · 스테이징을 놓도록 순서 변경 |
| `wait()` 가 완료 콜백보다 먼저 돌아올 수 있었다 (C 시험의 콜백 횟수 검사가 간헐 실패) | Debug 의 `test_c_api` | `wait()` · `waitFor()` 는 콜백이 모두 끝난 뒤 돌아오도록 변경 (콜백 안에서 같은 Event 를 기다려도 교착하지 않음). 회귀 시험 추가 |
| Auto 가 작은 원소별 연산에서 SIMD 대신 Sequential 을 고름 (비용 모델이 동률) | 벤치마크 `auto` 행 | 동률이면 SIMD |
| 공개 헤더의 UTF-8 주석이 MSVC 소비자 (코드 페이지 949) 에서 줄을 깨뜨림 | 설치 패키지 소비자 빌드 | 모든 타깃이 `/utf-8` 을 INTERFACE 로 전파 |
| 시험 매크로 `CHECK_ERR(expr, code)` 의 매개변수 이름이 `.code` 멤버 접근까지 치환했다 — MSVC 는 이를 받아들였다 | GCC 14 빌드 오류 | 매개변수 이름 변경. 수정 후 Windows · Linux 모두 오류 코드 검사가 실제로 통과함을 확인 |
| 설치된 `ComputorytaConfig.cmake` 가 실제로 연결한 Axiontela 버전 대신 잠금 파일 버전을 요구했다 (SOURCE 모드에서 소비자의 `find_package` 실패) | Linux 소비자 시험 | 실제 연결 버전을 기록. 체크아웃 버전이 잠금 파일과 다르면 configure 경고 |
| `$<CXX_COMPILER_FRONTEND_VARIANT>` 생성식은 CMake 3.30+ 전용 (최소 버전 3.28) | CMake 3.28 configure | configure 시점 변수로 교체 |
| GCC 전용 경고 (`-Wconversion` · `-Wshadow` · `-Wmissing-field-initializers`, GCC AVX-512 내장 매크로의 부호 변환) | GCC 14 `-Werror` | 샘플 · 시험 · 벤치마크 수정, 내장 매크로는 해당 함수에서만 경고 억제 |
| GPU 장치 Buffer 를 그래프 CPU 노드에서 직접 읽으려 함 (샘플) | `example_compute_graph` | 읽기 명령을 담은 연산 노드로 변경 — 호스트 접근 불가 Buffer 는 `InvalidState` 오류로 거부된다 (의도된 동작) |
