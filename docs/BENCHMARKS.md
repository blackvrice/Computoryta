# 벤치마크 (0.1.0)

모든 수치는 아래 환경에서 `computoryta_bench` 를 실제로 실행해 얻은 값이다. 원자료: [benchmarks/windows-x64-msvc-gtx1660super.csv](benchmarks/windows-x64-msvc-gtx1660super.csv).
다른 기계 · 드라이버 · 전원 설정에서는 다르다. CI 러너의 `--quick` 수치는 여기에 쓰지 않는다.

## 1. 환경 · 방법

| 항목 | 값 |
|---|---|
| 날짜 | 2026-12-18 |
| CPU | Intel Core i7-14700K (8P + 12E, 28 스레드), SIMD 활성 백엔드 AVX2+FMA (AVX-512 없음) |
| GPU | NVIDIA GeForce GTX 1660 SUPER (6 GB, 카드 사양 PCIe 3.0 x16 — 실제 링크 폭은 확인하지 않음), D3D12, 내장 커널 DXIL (dxc, cs_6_0) |
| OS · 컴파일러 | Windows 11 Pro · MSVC 19.44 · Release (`/O2`) · `windows-msvc` 프리셋 |
| CPU 작업자 | 27 + 호출 스레드 |
| 측정 | 예열 1회 후 행마다 0.25 s 동안 반복 (최대 200회), **중앙값**. 벽시계는 `steady_clock` (이 기계에서 분해능 100 ns — 1 µs 미만 값은 거칠다) |
| GPU 두 가지 시간 | **gpu-total** = 호스트 데이터 → 업로드 → 커널 → 다운로드 → 호스트 (`ComputeOps`, 벽시계). **gpu-kernel** = 데이터가 이미 장치에 있을 때 제출 → 완료 왕복 (벽시계) 과 `[kernel]` = GPU 타임스탬프로 잰 순수 커널 시간 |
| 크기 | 1K · 10K · 100K · 1M · 10M 원소 (matmul · conv 는 N×N 이 가장 가까운 정사각형) |
| 재현 | `build\windows-msvc\bin\Release\computoryta_bench.exe --csv out.csv` |

GB/s 는 연산이 다루는 바이트 (예: add 는 원소당 12 B) / 시간이다 — 캐시 안 크기에서는 DRAM 대역보다 크게 나온다.

## 2. 결과 (중앙값)

### Vector Addition (`out = a + b`, f32)

| 변형 | 1K | 10K | 100K | 1M | 10M |
|---|---|---|---|---|---|
| cpu-scalar | 0.70 µs | 7.20 µs | 71.5 µs | 739 µs | 18.16 ms |
| cpu-parallel | 0.10 µs | 1.30 µs | 19.7 µs | 96.6 µs | 6.77 ms |
| cpu-simd (AVX2) | 0.10 µs | 1.30 µs | 20.4 µs | 284 µs | 18.12 ms |
| cpu-par+simd | 0.20 µs | 1.40 µs | 18.7 µs | 97.9 µs | 7.06 ms |
| **gpu-total** (전송 포함) | 178 µs | 200 µs | 690 µs | 6.00 ms | 74.19 ms |
| gpu-kernel 왕복 (데이터가 장치에) | 143 µs | 140 µs | 140 µs | 178 µs | 580 µs |
| **gpu `[kernel]`** (타임스탬프) | 2.05 µs | 2.14 µs | 3.81 µs | 41.2 µs | 397 µs |
| auto → 선택 | 0.80 µs → SIMD | 2.00 µs → SIMD | 17.6 µs → ParSIMD | 104 µs → ParSIMD | 6.73 ms → ParSIMD |

Vector Multiplication 은 거의 같다 (10M: cpu-par+simd 6.61 ms · gpu-total 69.55 ms · `[kernel]` 398 µs — CSV).

### Dot Product (f32, Default 모드)

| 변형 | 1K | 10K | 100K | 1M | 10M |
|---|---|---|---|---|---|
| cpu-scalar | 0.70 µs | 7.00 µs | 70.2 µs | 705 µs | 10.53 ms |
| cpu-parallel | 0.70 µs | 7.00 µs | 41.6 µs | 116 µs | 3.65 ms |
| cpu-simd | 0.10 µs | 1.00 µs | 9.90 µs | 176 µs | 9.74 ms |
| cpu-par+simd | 0.10 µs | 1.00 µs | 37.6 µs | 71.4 µs | 3.37 ms |
| gpu-total (업로드 + mul + reduce) | 179 µs | 194 µs | 593 µs | 4.71 ms | 57.04 ms |

### Matrix Multiplication (N×N, f32)

| 변형 | N=32 | N=100 | N=316 | N=1000 | N=3162 |
|---|---|---|---|---|---|
| cpu-scalar | 18.5 µs | 565 µs | 17.52 ms | 550 ms | 22.48 s |
| cpu-parallel | 18.6 µs | 365 µs | 3.71 ms | 56.3 ms | 2.53 s |
| cpu-simd | 26.1 µs | 402 µs | 6.37 ms | 143 ms | 17.74 s |
| cpu-par+simd | 25.7 µs | 264 µs | 1.41 ms | 15.5 ms (129 GFLOP/s) | 1.66 s |
| **gpu-total** | 163 µs | 190 µs | 662 µs | 12.1 ms | 204 ms (310 GFLOP/s) |
| **gpu `[kernel]`** | 2.37 µs | 7.46 µs | 104 µs | 4.54 ms (440 GFLOP/s) | 136.8 ms (459 GFLOP/s) |
| auto → 선택 | 26.3 µs → SIMD | 268 µs → ParSIMD | 1.42 ms → ParSIMD | 10.7 ms → GPU | 204 ms → GPU |

### Parallel Reduction (sum, f32)

| 변형 | 1K | 10K | 100K | 1M | 10M |
|---|---|---|---|---|---|
| cpu-scalar | 0.70 µs | 7.00 µs | 69.9 µs | 704 µs | 7.81 ms |
| cpu-parallel | 0.70 µs | 7.00 µs | 40.9 µs | 115 µs | 1.19 ms |
| cpu-simd | 0.10 µs | 0.70 µs | 5.30 µs | 58.6 µs | 4.69 ms |
| cpu-par+simd | 0.10 µs | 0.70 µs | 13.1 µs | 61.3 µs | 743 µs |
| gpu-total | 156 µs | 168 µs | 246 µs | 2.35 ms | 24.57 ms |
| gpu `[kernel]` | 2.05 µs | 2.05 µs | 4.35 µs | 27.8 µs | 255 µs |

### Prefix Sum (inclusive, f32) — GPU scan 커널은 0.1.0 에 없다

| 변형 | 1K | 10K | 100K | 1M | 10M |
|---|---|---|---|---|---|
| cpu-scalar | 0.70 µs | 7.00 µs | 70.8 µs | 703 µs | 12.44 ms |
| cpu-parallel | 0.70 µs | 7.00 µs | 83.5 µs | 226 µs | 6.90 ms |

### Memory Copy (f32 원소, 바이트 = 8n)

| 변형 | 1K | 10K | 100K | 1M | 10M |
|---|---|---|---|---|---|
| std::memcpy | 0.10 µs | 1.20 µs | 10.0 µs | 200 µs | 6.63 ms |
| simd::copy | 0.10 µs | 1.10 µs | 10.2 µs | 192 µs | 10.75 ms |
| cpu-par+simd | 0.10 µs | 1.20 µs | 16.5 µs | 74.2 µs | 4.86 ms |

### Image Convolution (3×3, f32)

| 변형 | 32² | 100² | 316² | 1000² | 3162² |
|---|---|---|---|---|---|
| cpu-scalar | 10.1 µs | 97.3 µs | 971 µs | 9.85 ms | 98.2 ms |
| cpu-simd | 12.4 µs | 41.0 µs | 205 µs | 1.68 ms | 21.4 ms |
| cpu-par+simd | 12.1 µs | 45.0 µs | 103 µs | 259 µs | 5.30 ms |
| gpu-total | 183 µs | 199 µs | 355 µs | 3.67 ms | 34.6 ms |
| gpu `[kernel]` | 2.34 µs | 2.98 µs | 7.58 µs | 56.1 µs | 552 µs |
| auto → 선택 | 12.6 µs → SIMD | 25.8 µs → SIMD | 107 µs → ParSIMD | 262 µs → ParSIMD | 5.55 ms → ParSIMD |

### CPU ↔ GPU 전송 (DeviceLocal Buffer)

| 방향 | 1K | 10K | 100K | 1M | 10M (40 MB) |
|---|---|---|---|---|---|
| upload (호스트 시간) | 129 µs | 136 µs | 201 µs | 786 µs (5.1 GB/s) | 12.0 ms (3.3 GB/s) |
| upload `[GPU 복사]` | 4.67 µs | 7.84 µs | 38.8 µs | 347 µs | 4.84 ms |
| download (호스트 시간) | 126 µs | 145 µs | 225 µs | 1.13 ms (3.5 GB/s) | 11.5 ms (3.5 GB/s) |
| download `[GPU 복사]` | 3.74 µs | 6.50 µs | 34.0 µs | 308 µs | 4.64 ms |

### Dispatch Overhead (FillU32, 256 스레드 1 그룹)

| 장치 | 1 dispatch 왕복 | 100 dispatch 한 제출 | dispatch 당 |
|---|---|---|---|
| CPU 장치 | 18.6 µs | 30.4 µs | 0.30 µs |
| GPU | 133.7 µs (커널 1.47 µs) | 483 µs (GPU 213 µs) | 4.83 µs |

### Compute Graph (CPU 노드 4 층, 4M 원소 합)

| 노드 수 | 시간 | 최대 동시 실행 | 노드당 |
|---|---|---|---|
| 16 | 765 µs | 4 | 47.8 µs |
| 64 | 428 µs | 16 | 6.68 µs |
| 256 | 394 µs | 64 | 1.54 µs |

## 3. 관찰

- **GPU 가 항상 빠르지 않다.** 메모리 대역 한계 연산 (add · mul · dot · reduce · conv) 은 모든 크기에서 전송 포함 GPU 가 CPU 병렬보다 느렸다
  (10M add: 74 ms vs 7 ms). 순수 커널은 빠르지만 (10M add 397 µs ≈ 300 GB/s 에 해당하는 트래픽) 데이터를 호스트에서 옮기는 비용이 지배한다.
  데이터가 이미 장치에 있고 여러 커널을 이어 쓰는 경우에만 GPU 가 이득이다.
- **연산 밀도가 높은 matmul 은 N ≥ 100 부터 GPU (전송 포함) 가 빨랐다** — N=1000 에서 12.1 ms vs 15.5 ms, N=3162 에서 204 ms vs 1.66 s.
- GPU 제출 왕복의 고정 비용은 약 130 – 145 µs 다 (커널 자체는 2 µs). 작은 작업을 여러 번 제출하지 말고 한 명령 목록에 모으면 dispatch 당 4.8 µs.
- 10M 원소 (120 MB 트래픽) 에서는 모든 CPU 변형이 DRAM 대역 (~18 GB/s 실효) 에 묶여 SIMD 의 이득이 사라진다. 1M 이하는 캐시 (L2/L3) 안이라
  GB/s 수치가 DRAM 보다 크게 나온다.
- 100K 부근의 dot · reduce · prefix sum 은 병렬 오버헤드 때문에 `cpu-par+simd` 가 단일 스레드 SIMD 보다 느렸다 (dot 100K: 37.6 µs vs 9.9 µs).
  `ComputeOps` 의 병렬 분할 문턱값 조정 대상이다 (0.1.x).
- 1K 의 0.10 µs 값은 타이머 분해능 (100 ns) 에 걸린 값이라 서로 비교할 수 없다.

## 4. Auto 정책 점검

`auto` 행은 `ExecutionPolicy::Auto` 가 실제로 고른 정책과 그 시간이다. 비용 모델 기본 상수 (`PolicyEnvironment`) 는 이 측정에 맞췄다:
GPU 제출 왕복 140 µs (실측 130 – 145), 전송 3.5 GB/s (실측 3.3 – 5.1), GPU matmul 450 GFLOP/s (실측 440 – 459), 스칼라 3.5 GFLOP/s,
병렬 효율 0.35 (실측 par+simd matmul 129 GFLOP/s ≈ 3.5 × 4 × 28 × 0.33).

| 연산 · 크기 | Auto 선택 | 가장 빠른 변형 (측정) | 판정 |
|---|---|---|---|
| add · mul 1K – 10K | SIMD | SIMD / Parallel (같음) | 맞음 |
| add · mul 100K – 10M | ParallelSIMD | Parallel / ParallelSIMD | 맞음 |
| conv 전 크기 | SIMD → ParallelSIMD | 같음 | 맞음 |
| matmul N=32 | SIMD (26 µs) | scalar 18.5 µs | 빗나감 (작은 차이) |
| matmul N=100 | ParallelSIMD (268 µs) | GPU 190 µs | **빗나감** |
| matmul N=316 | ParallelSIMD (1.42 ms) | GPU 662 µs | **빗나감 (2.1배)** |
| matmul N=1000 · 3162 | GPU | GPU | 맞음 |

matmul 중간 크기에서 모델이 CPU 를 과대평가한다 (작은 N 의 CPU 병렬 효율이 0.35 보다 낮다). 0.4.0 에서 실행 시 보정으로 바꿀 계획이며,
그 전까지 성능이 중요한 곳은 정책을 직접 지정한다.

## 5. 알려진 성능 문제

| 문제 | 근거 | 계획 |
|---|---|---|
| 호스트↔장치 전송이 느리다: 10M upload 호스트 12.0 ms 중 GPU 복사는 4.84 ms (≈ 8.3 GB/s) — 나머지는 스테이징 memcpy · 대기 | 전송 표 | 0.1.x: 스테이징에 직접 쓰기 (map 기반 업로드) · 큰 전송 분할 · 겹치기 |
| gpu-total 이 업로드 + 다운로드 합보다 크다 (10M add: 74 ms vs 전송 합 ≈ 3×12 ms) | add 표 | 같은 조사 대상 (임시 Buffer 할당 · 스테이징 풀 상한 128 MB) |
| `simd::copy` 10M 이 `std::memcpy` 보다 느리다 (10.75 ms vs 6.63 ms) | copy 표 | 큰 크기에서 비시간적 저장 · `memcpy` 위임 |
| 100K 부근 병렬 축약이 단일 스레드보다 느리다 | dot · reduce 표 | 분할 문턱값 조정 |
| matmul 커널은 GPU 이론 성능의 약 10% (459 GFLOP/s) | matmul 표 | 레지스터 블로킹 커널 (0.4.0) |
