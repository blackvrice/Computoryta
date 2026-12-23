// AVX (256비트) 기반 벡터 특성 (SimdAvx.cpp · SimdAvx2.cpp 가 include). AVX1 명령만 쓴다 (정수 256비트 연산 없음).
struct AvxBase {
    using R = __m256;
    static constexpr usize W = 8;
    static constexpr usize kAlign = 32;
    static constexpr bool kHasFma = false;
    static constexpr bool kHasF16 = false;

    static R loadu(const f32* p) { return _mm256_loadu_ps(p); }
    static R loada(const f32* p) { return _mm256_load_ps(p); }
    static void storeu(f32* p, R v) { _mm256_storeu_ps(p, v); }
    static void storea(f32* p, R v) { _mm256_store_ps(p, v); }
    static R set1(f32 v) { return _mm256_set1_ps(v); }
    static R add(R a, R b) { return _mm256_add_ps(a, b); }
    static R sub(R a, R b) { return _mm256_sub_ps(a, b); }
    static R mul(R a, R b) { return _mm256_mul_ps(a, b); }
    static R div(R a, R b) { return _mm256_div_ps(a, b); }
    static R min(R a, R b) { return _mm256_min_ps(a, b); }
    static R max(R a, R b) { return _mm256_max_ps(a, b); }
    static R sqrt(R a) { return _mm256_sqrt_ps(a); }
    static R abs(R a) { return _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF))); }
    static R fmadd(R a, R b, R c) { return _mm256_add_ps(_mm256_mul_ps(a, b), c); }
    static R cmp(R a, R b, u32 op) {
        switch (op) {
        case 0: return _mm256_cmp_ps(a, b, _CMP_LT_OQ);
        case 1: return _mm256_cmp_ps(a, b, _CMP_LE_OQ);
        case 2: return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
        case 3: return _mm256_cmp_ps(a, b, _CMP_GE_OQ);
        case 4: return _mm256_cmp_ps(a, b, _CMP_EQ_OQ);
        default: return _mm256_cmp_ps(a, b, _CMP_NEQ_UQ);
        }
    }
    static void storeMask(u32* p, R m) { _mm256_storeu_ps(reinterpret_cast<f32*>(p), m); } // 비트 그대로 저장
    static R loadMask(const u32* p) { return _mm256_loadu_ps(reinterpret_cast<const f32*>(p)); }
    static R maskNonZero(R m) {
        const __m128i ones = _mm_set1_epi32(-1);
        const __m128i z = _mm_setzero_si128();
        const __m128i lo = _mm_xor_si128(_mm_cmpeq_epi32(_mm_castps_si128(_mm256_castps256_ps128(m)), z), ones);
        const __m128i hi = _mm_xor_si128(_mm_cmpeq_epi32(_mm_castps_si128(_mm256_extractf128_ps(m, 1)), z), ones);
        return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_castsi128_ps(lo)), _mm_castsi128_ps(hi), 1);
    }
    static R blend(R m, R a, R b) { return _mm256_blendv_ps(b, a, m); }
    static f32 hsum(R v) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmin(R v) {
        __m128 s = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_min_ps(s, _mm_movehl_ps(s, s));
        s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmax(R v) {
        __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static R loadI32AsF32(const i32* p) { return _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }
    static void storeF32AsI32(i32* out, R x, bool round) {
        R r = _mm256_castsi256_ps(round ? _mm256_cvtps_epi32(x) : _mm256_cvttps_epi32(x));
        r = _mm256_blendv_ps(r, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)), _mm256_cmp_ps(x, _mm256_set1_ps(2147483648.0f), _CMP_GE_OQ));
        r = _mm256_andnot_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q), r);
        _mm256_storeu_ps(reinterpret_cast<f32*>(out), r);
    }
    static R loadU8AsF32(const u8* p) {
        int a;
        int b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, p + 4, 4);
        const __m128 lo = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(a)));
        const __m128 hi = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(b)));
        return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
    }
    static void f32ToF16(u16*, R) {}
    static R f16ToF32(const u16*) { return _mm256_setzero_ps(); }
    static R dupColumn(const f32* p) { return _mm256_broadcast_ps(reinterpret_cast<const __m128*>(p)); }
    template <int I>
    static R splat(R v) { return _mm256_permute_ps(v, _MM_SHUFFLE(I, I, I, I)); }
};
