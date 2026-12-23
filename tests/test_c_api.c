/* C ABI 스모크 테스트 — C 컴파일러로 빌드해 헤더가 순수 C 로 쓸 수 있는지까지 검증한다. */
#include <computoryta/c_api/computoryta.h>

#include <stdio.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(expr)                                                         \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(expr)) {                                                      \
            ++g_failures;                                                   \
            printf("    %s:%d: FAILED: %s\n", __FILE__, __LINE__, #expr);   \
        }                                                                   \
    } while (0)

#define CHECK_RESULT(expr, want)                                                                         \
    do {                                                                                                 \
        cpty_result r_ = (expr);                                                                         \
        ++g_checks;                                                                                      \
        if (r_ != (want)) {                                                                              \
            char msg_[512];                                                                              \
            cpty_get_last_error_message(msg_, sizeof msg_, NULL);                                        \
            ++g_failures;                                                                                \
            printf("    %s:%d: FAILED: %s -> %s (%s)\n", __FILE__, __LINE__, #expr, cpty_result_string(r_), msg_); \
        }                                                                                                \
    } while (0)

#define CHECK_OK(expr) CHECK_RESULT(expr, CPTY_OK)

static void CPTY_CALL double_kernel(const cpty_cpu_kernel_args* args, uint64_t g0, uint64_t g1, void* user) {
    float* data = (float*)args->buffers[0].data;
    uint32_t n = 0;
    uint64_t i;
    memcpy(&n, args->constants, 4);
    for (i = g0 * 64; i < g1 * 64 && i < n; ++i) {
        data[i] *= 2.0f;
    }
    (void)user;
}

static void CPTY_CALL on_done(cpty_result r, void* user) {
    if (r == CPTY_OK) {
        ++*(int*)user;
    }
}

static void run_on_device(cpty_device dev, const char* label) {
    enum { N = 10000 };
    static float a[N], b[N], c[N];
    cpty_buffer_desc bd;
    cpty_buffer ba = NULL, bb = NULL, bc = NULL;
    cpty_kernel add = NULL;
    cpty_command_list cl = NULL;
    cpty_event ev = NULL;
    cpty_buffer_binding bind[3];
    uint32_t n = N, status = 99, i;
    int good = 1, callbacks = 0;
    cpty_result kr;

    for (i = 0; i < N; ++i) {
        a[i] = (float)i;
        b[i] = 0.5f * (float)i;
        c[i] = 0.0f;
    }
    memset(&bd, 0, sizeof bd);
    bd.struct_size = sizeof bd;
    bd.memory = CPTY_MEMORY_DEVICE_LOCAL;
    bd.size_bytes = sizeof a;
    bd.usage = CPTY_BUFFER_USAGE_DEFAULT;
    bd.debug_name = "c-api";
    CHECK_OK(cpty_create_buffer(dev, &bd, &ba));
    CHECK_OK(cpty_create_buffer(dev, &bd, &bb));
    CHECK_OK(cpty_create_buffer(dev, &bd, &bc));
    CHECK_OK(cpty_write_buffer(ba, 0, a, sizeof a));
    CHECK_OK(cpty_write_buffer(bb, 0, b, sizeof b));

    kr = cpty_create_builtin_kernel(dev, CPTY_BUILTIN_VECTOR_ADD_F32, &add);
    if (kr == CPTY_ERROR_UNSUPPORTED) {
        printf("    [%s] SKIPPED built-in kernel path: built-in GPU kernels unavailable in this build\n", label);
    } else {
        CHECK(kr == CPTY_OK);
        CHECK_OK(cpty_create_command_list(dev, &cl));
        bind[0].buffer = ba;
        bind[0].offset = 0;
        bind[0].size = CPTY_WHOLE_SIZE;
        bind[1] = bind[0];
        bind[1].buffer = bb;
        bind[2] = bind[0];
        bind[2].buffer = bc;
        CHECK_OK(cpty_cmd_dispatch(cl, add, bind, 3, &n, 4, (N + 255) / 256, 1, 1));
        CHECK_OK(cpty_cmd_read_buffer(cl, bc, 0, c, sizeof c));
        CHECK_OK(cpty_submit(dev, cl, NULL, 0, &ev));
        CHECK_OK(cpty_event_set_callback(ev, on_done, &callbacks));
        CHECK_OK(cpty_wait(ev, CPTY_INFINITE));
        CHECK_OK(cpty_event_status(ev, &status));
        CHECK(status == CPTY_EVENT_COMPLETED);
        CHECK(callbacks == 1);
        for (i = 0; i < N; ++i) {
            good &= c[i] == a[i] + b[i];
        }
        CHECK(good);
        CHECK_OK(cpty_destroy_event(ev));
        CHECK_OK(cpty_destroy_command_list(cl));
        CHECK_OK(cpty_destroy_kernel(add));
    }
    /* 범위 밖 · 잘못된 인자 */
    CHECK_RESULT(cpty_write_buffer(ba, sizeof a - 4, a, 8), CPTY_ERROR_OUT_OF_RANGE);
    CHECK_RESULT(cpty_cmd_dispatch(NULL, NULL, NULL, 0, NULL, 0, 1, 1, 1), CPTY_ERROR_INVALID_HANDLE);
    CHECK_OK(cpty_destroy_buffer(ba));
    CHECK_OK(cpty_destroy_buffer(bb));
    CHECK_OK(cpty_destroy_buffer(bc));
}

int main(void) {
    cpty_version v;
    cpty_context ctx = NULL;
    cpty_context_desc cd;
    cpty_device cpu = NULL, gpu = NULL;
    cpty_device_info infos[8];
    cpty_backend_status bs;
    uint32_t count = 0, i, status;
    char msg[256];
    uint32_t required = 0;

    printf("Computoryta C ABI test\n");
    cpty_get_version(&v);
    CHECK(v.major == 0 && v.minor == 1 && v.patch == 0);
    CHECK(cpty_get_abi_version() == CPTY_ABI_VERSION);
    CHECK(cpty_get_backend_count() == 4);
    CHECK((cpty_get_compiled_backends() & CPTY_BACKEND_MASK_CPU) != 0);
    CHECK(strcmp(cpty_result_string(CPTY_ERROR_TIMEOUT), "Timeout") == 0);
    CHECK(strcmp(cpty_result_string(12345), "UnknownResult") == 0);

    /* 잘못된 호출: 예외 대신 오류 코드 + 메시지 */
    CHECK_RESULT(cpty_create_context(NULL, NULL), CPTY_ERROR_INVALID_ARGUMENT);
    CHECK_OK(cpty_get_last_error_message(msg, sizeof msg, &required));
    CHECK(required > 1 && strlen(msg) > 0);
    CHECK_RESULT(cpty_destroy_context(NULL), CPTY_ERROR_INVALID_HANDLE);
    memset(&cd, 0, sizeof cd);
    cd.struct_size = 4; /* 너무 작다 */
    CHECK_RESULT(cpty_create_context(&cd, &ctx), CPTY_ERROR_INVALID_ARGUMENT);

    memset(&cd, 0, sizeof cd);
    cd.struct_size = sizeof cd;
    cd.backends = CPTY_BACKEND_MASK_ALL;
    cd.flags = CPTY_CONTEXT_ENABLE_PROFILING;
    cd.cpu_worker_threads = UINT32_MAX;
    CHECK_OK(cpty_create_context(&cd, &ctx));
    if (ctx == NULL) {
        printf("FAILED: no context\n");
        return 1;
    }
    for (i = 0; i < cpty_get_backend_count(); ++i) {
        memset(&bs, 0, sizeof bs);
        bs.struct_size = sizeof bs;
        CHECK_OK(cpty_get_backend_status(ctx, i, &bs));
        printf("  backend %u compiled=%u available=%u devices=%u  %s\n", i, bs.compiled, bs.available, bs.device_count, bs.reason);
    }
    CHECK_OK(cpty_enumerate_devices(ctx, NULL, 0, &count));
    CHECK(count >= 1);
    memset(infos, 0, sizeof infos);
    for (i = 0; i < 8; ++i) {
        infos[i].struct_size = sizeof infos[i];
    }
    CHECK_OK(cpty_enumerate_devices(ctx, infos, 8, &count));
    for (i = 0; i < count && i < 8; ++i) {
        printf("  device %u: %s [backend %u, type %u] caps=0x%X\n", infos[i].index, infos[i].name, infos[i].backend, infos[i].type, infos[i].capability_flags);
    }
    CHECK(infos[0].backend == CPTY_BACKEND_CPU);

    CHECK_OK(cpty_get_device(ctx, 0, &cpu));
    CHECK_RESULT(cpty_get_device(ctx, 999, &gpu), CPTY_ERROR_OUT_OF_RANGE);
    run_on_device(cpu, "CPU");

    /* CPU 커널 콜백 */
    {
        cpty_kernel_desc kd;
        cpty_kernel k = NULL;
        cpty_buffer buf = NULL;
        cpty_buffer_desc bd;
        cpty_command_list cl = NULL;
        cpty_event ev = NULL;
        cpty_buffer_binding bind;
        cpty_timings t;
        float data[100];
        uint32_t n = 100;
        int ok = 1;
        for (i = 0; i < 100; ++i) {
            data[i] = (float)i;
        }
        memset(&kd, 0, sizeof kd);
        kd.struct_size = sizeof kd;
        kd.name = "double";
        kd.buffer_count = 1;
        kd.constant_bytes = 4;
        kd.workgroup_size[0] = 64;
        kd.workgroup_size[1] = 1;
        kd.workgroup_size[2] = 1;
        kd.cpu_function = double_kernel;
        CHECK_OK(cpty_create_kernel(cpu, &kd, &k));
        memset(&bd, 0, sizeof bd);
        bd.struct_size = sizeof bd;
        bd.size_bytes = sizeof data;
        bd.usage = CPTY_BUFFER_USAGE_DEFAULT;
        CHECK_OK(cpty_create_buffer(cpu, &bd, &buf));
        CHECK_OK(cpty_create_command_list(cpu, &cl));
        bind.buffer = buf;
        bind.offset = 0;
        bind.size = CPTY_WHOLE_SIZE;
        CHECK_OK(cpty_cmd_write_buffer(cl, buf, 0, data, sizeof data));
        CHECK_OK(cpty_cmd_dispatch(cl, k, &bind, 1, &n, 4, 2, 1, 1));
        CHECK_OK(cpty_cmd_read_buffer(cl, buf, 0, data, sizeof data));
        CHECK_OK(cpty_submit(cpu, cl, NULL, 0, &ev));
        CHECK_OK(cpty_wait_all(&ev, 1));
        {
            cpty_event two[2];
            uint32_t which = 99;
            two[0] = ev;
            two[1] = ev;
            CHECK_OK(cpty_wait_any(two, 2, &which));
            CHECK(which < 2);
            CHECK_RESULT(cpty_wait_any(two, 0, &which), CPTY_ERROR_INVALID_ARGUMENT);
        }
        for (i = 0; i < 100; ++i) {
            ok &= data[i] == 2.0f * (float)i;
        }
        CHECK(ok);
        memset(&t, 0, sizeof t);
        t.struct_size = sizeof t;
#if COMPUTORYTA_TEST_PROFILING
        CHECK_OK(cpty_event_get_timings(ev, &t));
        CHECK(t.total_ns >= t.execution_ns);
        CHECK(t.dispatch_count == 1);
#else
        CHECK_RESULT(cpty_event_get_timings(ev, &t), CPTY_ERROR_NOT_FOUND); /* 프로파일링을 뺀 빌드에는 시간이 없다 */
#endif
        /* 다른 종류의 핸들을 넘기면 INVALID_HANDLE */
        CHECK_RESULT(cpty_destroy_kernel((cpty_kernel)buf), CPTY_ERROR_INVALID_HANDLE);
        CHECK_OK(cpty_destroy_event(ev));
        CHECK_OK(cpty_destroy_command_list(cl));
        CHECK_OK(cpty_destroy_kernel(k));
        /* 컨텍스트 · 장치보다 Buffer 를 늦게 destroy 해도 안전하다 (아래에서) */
        CHECK_OK(cpty_device_wait_idle(cpu));
        status = 0;
        CHECK_OK(cpty_destroy_buffer(buf));
    }

    if (cpty_select_device(ctx, CPTY_DEVICE_PREFERENCE_HIGH_PERFORMANCE_GPU, 0, &gpu) == CPTY_OK) {
        cpty_device_info gi;
        memset(&gi, 0, sizeof gi);
        gi.struct_size = sizeof gi;
        CHECK_OK(cpty_get_device_info(gpu, &gi));
        printf("  GPU: %s\n", gi.name);
        run_on_device(gpu, gi.name);
        CHECK_OK(cpty_destroy_device(gpu));
    } else {
        printf("  SKIPPED GPU part: no hardware GPU device available\n");
    }

    CHECK_OK(cpty_destroy_device(cpu));
    CHECK_OK(cpty_destroy_context(ctx));
    (void)status;

    printf("\n%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
