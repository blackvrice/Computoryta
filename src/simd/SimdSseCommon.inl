// SSE2 기반 벡터 특성 (SimdSse2.cpp · SimdSse41.cpp 가 include). 익명 네임스페이스 안에서 include 한다.
struct SseBase {
    using R = __m128;
    static constexpr usize W = 4;
    static constexpr usize kAlign = 16;
    static constexpr bool kHasFma = false;
    static constexpr bool kHasF16 = false;

    static R loadu(const f32* p) { return _mm_loadu_ps(p); }
    static R loada(const f32* p) { return _mm_load_ps(p); }
    static void storeu(f32* p, R v) { _mm_storeu_ps(p, v); }
    static void storea(f32* p, R v) { _mm_store_ps(p, v); }
    static R set1(f32 v) { return _mm_set1_ps(v); }
    static R add(R a, R b) { return _mm_add_ps(a, b); }
    static R sub(R a, R b) { return _mm_sub_ps(a, b); }
    static R mul(R a, R b) { return _mm_mul_ps(a, b); }
    static R div(R a, R b) { return _mm_div_ps(a, b); }
    static R min(R a, R b) { return _mm_min_ps(a, b); } // a < b ? a : b
    static R max(R a, R b) { return _mm_max_ps(a, b); } // a > b ? a : b
    static R sqrt(R a) { return _mm_sqrt_ps(a); }
    static R abs(R a) { return _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF))); }
    static R fmadd(R a, R b, R c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
    static R cmp(R a, R b, u32 op) {
        switch (op) {
        case 0: return _mm_cmplt_ps(a, b);
        case 1: return _mm_cmple_ps(a, b);
        case 2: return _mm_cmpgt_ps(a, b);
        case 3: return _mm_cmpge_ps(a, b);
        case 4: return _mm_cmpeq_ps(a, b);
        default: return _mm_cmpneq_ps(a, b);
        }
    }
    static void storeMask(u32* p, R m) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_castps_si128(m)); }
    static R loadMask(const u32* p) { return _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
    static R maskNonZero(R m) {
        const __m128i z = _mm_cmpeq_epi32(_mm_castps_si128(m), _mm_setzero_si128());
        return _mm_castsi128_ps(_mm_xor_si128(z, _mm_set1_epi32(-1)));
    }
    static R blend(R m, R a, R b) { return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); }
    static f32 hsum(R v) {
        R s = _mm_add_ps(v, _mm_movehl_ps(v, v));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmin(R v) {
        R s = _mm_min_ps(v, _mm_movehl_ps(v, v));
        s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmax(R v) {
        R s = _mm_max_ps(v, _mm_movehl_ps(v, v));
        s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static R loadI32AsF32(const i32* p) { return _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
    static void storeF32AsI32(i32* out, R x, bool round) {
        __m128i r = round ? _mm_cvtps_epi32(x) : _mm_cvttps_epi32(x); // 범위 밖 · NaN → 0x80000000
        const __m128i ovf = _mm_castps_si128(_mm_cmpge_ps(x, _mm_set1_ps(2147483648.0f)));
        r = _mm_or_si128(_mm_andnot_si128(ovf, r), _mm_and_si128(ovf, _mm_set1_epi32(0x7FFFFFFF)));
        const __m128i nan = _mm_castps_si128(_mm_cmpunord_ps(x, x));
        r = _mm_andnot_si128(nan, r);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), r);
    }
    static R loadU8AsF32(const u8* p) {
        int v;
        std::memcpy(&v, p, 4);
        const __m128i z = _mm_setzero_si128();
        __m128i b = _mm_cvtsi32_si128(v);
        b = _mm_unpacklo_epi8(b, z);
        b = _mm_unpacklo_epi16(b, z);
        return _mm_cvtepi32_ps(b);
    }
    static void f32ToF16(u16*, R) {}
    static R f16ToF32(const u16*) { return _mm_setzero_ps(); }
    static R dupColumn(const f32* p) { return _mm_loadu_ps(p); }
    template <int I>
    static R splat(R v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(I, I, I, I)); }
};
