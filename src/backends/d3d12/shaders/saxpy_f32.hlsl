// BuiltinKernel::SaxpyF32 — u1 = alpha * u0 + u1. consts {u32 n, f32 alpha}, group 256.
// precise: 컴파일러가 mad 로 합치지 않도록 요청한다. 단, 일부 드라이버 (NVIDIA 에서 관찰) 는 그래도 융합하므로
// CPU 결과와 비트 단위로 같다고 보장하지 않는다 (docs/NUMERICS.md).
cbuffer Constants : register(b0) { uint n; float alpha; };
RWStructuredBuffer<float> x : register(u0);
RWStructuredBuffer<float> y : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < n) {
        precise float p = alpha * x[id.x];
        precise float r = p + y[id.x];
        y[id.x] = r;
    }
}
