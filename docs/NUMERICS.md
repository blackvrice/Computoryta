# 수치 정확성 · 수치 모드

Computoryta 는 **CPU 와 GPU, 또는 서로 다른 SIMD 백엔드 사이의 비트 단위 동일성을 보장하지 않는다.**
이 문서는 어떤 차이가 생길 수 있고, 무엇을 보장하며, 시험에서 어떤 허용 오차를 쓰는지 적는다.

## 1. 수치 모드 (`NumericMode`)

| 모드 | 누적 순서 (sum · dot) | FMA | 용도 |
|---|---|---|---|
| `Strict` | 스칼라와 같은 순차 순서. SIMD 백엔드도 축약은 순차로 한다 | `fma()` 연산은 `std::fma` 또는 하드웨어 FMA (한 번 반올림). 그 외 연산은 FMA 로 축약하지 않는다 | 재현성이 필요한 경우. 같은 플랫폼·컴파일러에서 백엔드와 상관없이 같은 결과 |
| `Default` | 레인별 부분합 → 마지막에 결합. 백엔드 폭 (4 · 8 · 16) 에 따라 순서가 달라진다 | `fma()` 는 FMA 가 있으면 FMA, 없으면 mul+add | 일반 용도. 결과는 마지막 몇 ulp 까지 백엔드마다 다를 수 있다 |
| `Fast` | Default 와 같다 | 축약 (dot 등) 에서도 FMA 축약을 허용 | 처리량 우선 |

- 요소별 연산 (add · sub · mul · div · min · max · clamp · abs · sqrt · compare · select) 은 IEEE 754 단일 연산이므로
  모든 CPU 백엔드에서 **같은 결과**를 낸다 (`tests/test_simd.cpp` 가 비트 단위로 비교한다).
  예외: `min`/`max` 에 NaN 이 섞인 경우 — 아래 §3.
- 축약 (sum · dot) 은 `Strict` 에서 순차 순서로 계산하므로 구현상 백엔드 간 결과가 같다. 시험은 모든 모드를 오차 상한으로 확인한다 (§6).
- `parallel_reduce` 와 병렬 정책 (`Parallel` · `ParallelSimd`) 의 축약은 청크 경계가 작업자 수에 따라 달라지므로
  같은 기계에서도 스레드 수가 바뀌면 결과가 달라질 수 있다. 재현이 필요하면 `PartitionPolicy::chunkSize` 를 고정한다.

## 2. GPU (D3D12)

- HLSL 컴파일러와 드라이버는 `a * b + c` 를 `mad` 로 합칠 수 있다. 내장 `saxpy_f32` 는 `precise` 로 이를 막도록 요청하지만,
  **NVIDIA GTX 1660 SUPER 에서 실제로 70,001 개 중 12,399 개 원소가 CPU 결과와 비트 단위로 달랐다** (드라이버가 융합한 것으로 보인다).
  따라서 융합 가능성이 있는 GPU 연산 (saxpy · matmul · conv · 축약) 은 허용 오차로 비교한다 (§6).
- `reduce_sum_f32` 는 그룹 안 트리 축약 → 그룹 부분합을 호스트에서 합산한다. 순서가 CPU 와 다르다.
- `matmul_f32` 는 16×16 타일 누적 — 누적 순서는 CPU 와 같은 k 순서지만 FMA 여부가 드라이버에 달려 있다.
- 비정규수 (denormal) 처리: D3D12 의 32비트 float 연산은 비정규수를 0 으로 내릴 수 있다 (셰이더 모델 규칙). CPU 는 기본적으로
  비정규수를 보존한다 (MXCSR FTZ/DAZ 를 바꾸지 않는다).

## 3. NaN · Infinity

- add/mul 등은 IEEE 규칙을 따른다 (NaN 전파, Inf 연산).
- `min`/`max`: SSE/AVX 의 `minps`/`maxps` 는 "둘 중 하나가 NaN 이면 두 번째 피연산자" 를 돌려준다. 스칼라 경로 (`a < b ? a : b`) 와
  NEON 경로 (`vbslq_f32(vcltq_f32(a, b), a, b)`) 도 같은 의미로 구현했다. NEON 경로는 ARM64 실기에서 검증하지 못했다 (VERIFICATION.md).
- `sqrt` 의 음수 입력은 NaN.
- `clamp(x, lo, hi)` 는 `min(max(x, lo), hi)` — NaN 입력은 위 규칙을 따른다.
- 정수 변환 (`convertF32ToI32`) 은 모든 백엔드에서 같은 규칙: NaN → 0, 2^31 이상 → `INT32_MAX`, -2^31 미만 → `INT32_MIN` (포화).
  (x86 `cvttps2dq` 의 원래 동작 — 범위 밖이면 `INT32_MIN` — 과 다르므로 SIMD 경로가 보정한다.)

## 4. f16 변환

`convertF32ToF16` 은 round-to-nearest-even. F16C 가 있는 AVX2 경로는 `_mm256_cvtps_ph(_, 0)` (nearest), 그 외는 소프트웨어 변환으로
같은 결과를 낸다. 시험: 경계값 (±0 · 0.5 · 짝수 반올림 경계 · 65504 · 오버플로 → inf · 비정규수 · NaN) 을 모든 백엔드가 스칼라와 같게 변환하는지,
f16 → f32 왕복이 같은지 확인한다 (NaN 은 페이로드와 무관하게 NaN 이면 같다고 본다).

## 5. 컴파일러 · 플랫폼

- MSVC 는 기본 `/fp:precise` — 부동소수점 식을 FMA 로 축약하지 않는다.
- GCC 는 x86-64 에서 `-mfma` 가 없으면 축약하지 않지만, **ARM64 에서는 기본 `-ffp-contract=fast`** 이다. Strict 모드의 보장을
  위해 라이브러리는 GCC/Clang 에서 `-ffp-contract=off` 로 빌드한다 (라이브러리 전체: src/CMakeLists.txt, SIMD 번역 단위: cmake/ComputorytaCompilerSettings.cmake).
  GCC/Clang 빌드는 이 환경에서 실행하지 못했다 (VERIFICATION.md).
- `-ffast-math` 로 라이브러리를 빌드하지 않는다. 소비자가 자신의 코드를 `-ffast-math` 로 빌드하는 것은 라이브러리 결과에
  영향을 주지 않는다 (헤더의 인라인 코드는 정수 · 분할 계산뿐).

## 6. 시험의 허용 오차 (tests/)

| 비교 | 기준 |
|---|---|
| 요소별 연산, SIMD 백엔드 vs 스칼라 | 비트 단위 같음 (`test_simd`) |
| `fma` Strict/Default, 백엔드 vs 스칼라 | 비트 단위 같음 · Fast 는 상대 1e-4 |
| sum / dot, 모든 모드 · 백엔드 | double 기준값과의 오차 ≤ n · ε · Σ abs(항) (누적 순서 차이의 이론적 상한) |
| 형 변환 (i32 · f16 · u8) | 비트 단위 같음 (NaN 은 NaN 이면 같음) |
| GPU vs CPU add · mul | 비트 단위 같음 — GTX 1660 SUPER · UHD 770 · WARP 에서 관찰된 결과로 시험한다. API 가 보장하는 것은 아니다 |
| GPU vs CPU saxpy | 원소마다 2ε · (abs(a·x) + abs(y)) 이내 (한 번의 반올림 차이), 비트가 다른 원소 수를 출력 |
| GPU vs CPU reduce (원소별 부분합) | 상대 1e-4 · 절대 1e-3 |
| GPU sum · dot (ComputeOps) | 정확한 값 대비 상대 1e-4 / CPU 대비 상대 1e-4 |
| GPU vs CPU matmul | 상대 1e-4 · 절대 1e-3 |
| GPU vs CPU conv3x3 | 상대 1e-5 · 절대 1e-5 |
