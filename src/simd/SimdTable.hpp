#pragma once
// SIMD 디스패치 테이블 (내부). 각 ISA 번역 단위 (SimdSse2.cpp …) 가 테이블 하나를 만든다.
//
// ★ ISA 번역 단위 규칙: /arch:AVX2 (-mavx2) 등으로 컴파일되므로, 다른 번역 단위와 공유되는 인라인 함수
//   (표준 라이브러리 템플릿 · 이 SDK 의 인라인 함수) 를 호출하지 않는다. 링커가 AVX 판을 골라 다른 곳에서 쓰면
//   AVX 없는 CPU 에서 Illegal Instruction 이 난다. 그래서 이 헤더는 core/Types.hpp 만 포함하고, 커널 코드는
//   SimdKernels.inl 의 익명 네임스페이스 (내부 연결) 안에 있다.

#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {

struct SimdKernelTable {
    u32 backend;            // SimdBackend 값
    u32 widthFloats;        // 레지스터 폭 (원소 수)
    bool hasFusedFma;       // fma 가 하드웨어 융합 연산

    void (*add)(const f32*, const f32*, f32*, usize);
    void (*sub)(const f32*, const f32*, f32*, usize);
    void (*mul)(const f32*, const f32*, f32*, usize);
    void (*div)(const f32*, const f32*, f32*, usize);
    void (*min)(const f32*, const f32*, f32*, usize);
    void (*max)(const f32*, const f32*, f32*, usize);
    void (*clamp)(const f32*, f32, f32, f32*, usize);
    void (*abs)(const f32*, f32*, usize);
    void (*sqrt)(const f32*, f32*, usize);
    void (*scale)(const f32*, f32, f32*, usize);
    void (*fma)(const f32*, const f32*, const f32*, f32*, usize);    // hasFusedFma 일 때만 융합
    void (*mulAdd)(const f32*, const f32*, const f32*, f32*, usize); // 항상 비융합 (a*b 반올림 후 +c)
    void (*axpy)(f32, const f32*, f32*, usize, bool fused);
    f32 (*dot)(const f32*, const f32*, usize, bool fused);
    f32 (*sum)(const f32*, usize);
    f32 (*minValue)(const f32*, usize);
    f32 (*maxValue)(const f32*, usize);
    void (*compare)(const f32*, const f32*, u32 op, u32*, usize);
    void (*select)(const u32*, const f32*, const f32*, f32*, usize);
    void (*transform4)(const f32*, const f32*, f32*, usize count, bool fused);
    void (*copy)(const void*, void*, usize bytes);
    void (*i32ToF32)(const i32*, f32*, usize);
    void (*f32ToI32)(const f32*, i32*, usize, bool round);
    void (*f32ToF16)(const f32*, u16*, usize);
    void (*f16ToF32)(const u16*, f32*, usize);
    void (*u8ToF32)(const u8*, f32*, usize, f32 scale);
};

// 각 번역 단위가 정의 (컴파일되지 않은 ISA 는 nullptr 을 돌려주는 대체 정의가 SimdDispatch.cpp 에)
const SimdKernelTable* scalarTable() noexcept;
const SimdKernelTable* sse2Table() noexcept;
const SimdKernelTable* sse41Table() noexcept;
const SimdKernelTable* avxTable() noexcept;
const SimdKernelTable* avx2Table() noexcept;
const SimdKernelTable* avx512Table() noexcept;
const SimdKernelTable* neonTable() noexcept;

} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
