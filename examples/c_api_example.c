/* 샘플: C API — 컨텍스트 · 장치 선택 · Buffer · 내장 커널 · 제출 · 대기 (순수 C) */
#include <computoryta/c_api/computoryta.h>

#include <stdio.h>
#include <string.h>

#define N 4096

static int check(cpty_result r, const char* what) {
    if (r != CPTY_OK) {
        char msg[512];
        cpty_get_last_error_message(msg, sizeof msg, NULL);
        printf("%s failed: %s (%s)\n", what, cpty_result_string(r), msg);
        return 0;
    }
    return 1;
}

int main(void) {
    static float a[N], b[N], c[N];
    cpty_version v;
    cpty_context ctx = NULL;
    cpty_device dev = NULL;
    cpty_device_info info;
    cpty_buffer_desc bd;
    cpty_buffer ba = NULL, bb = NULL, bc = NULL;
    cpty_kernel add = NULL;
    cpty_command_list cl = NULL;
    cpty_event ev = NULL;
    cpty_buffer_binding bind[3];
    uint32_t n = N, i;
    int ok = 1;

    cpty_get_version(&v);
    printf("Computoryta %u.%u.%u (C ABI %u)\n", v.major, v.minor, v.patch, cpty_get_abi_version());
    for (i = 0; i < N; ++i) {
        a[i] = (float)i;
        b[i] = 1.0f;
    }
    if (!check(cpty_create_context(NULL, &ctx), "cpty_create_context")) return 1;
    /* GPU 우선, 없으면 CPU */
    if (!check(cpty_select_device(ctx, CPTY_DEVICE_PREFERENCE_DEFAULT, 1, &dev), "cpty_select_device")) return 1;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    cpty_get_device_info(dev, &info);
    printf("device: %s\n", info.name);

    memset(&bd, 0, sizeof bd);
    bd.struct_size = sizeof bd;
    bd.memory = CPTY_MEMORY_DEVICE_LOCAL;
    bd.size_bytes = sizeof a;
    bd.usage = CPTY_BUFFER_USAGE_DEFAULT;
    ok &= check(cpty_create_buffer(dev, &bd, &ba), "create a");
    ok &= check(cpty_create_buffer(dev, &bd, &bb), "create b");
    ok &= check(cpty_create_buffer(dev, &bd, &bc), "create c");
    ok &= check(cpty_create_builtin_kernel(dev, CPTY_BUILTIN_VECTOR_ADD_F32, &add), "kernel");
    ok &= check(cpty_create_command_list(dev, &cl), "command list");
    if (!ok) return 1;
    for (i = 0; i < 3; ++i) {
        bind[i].offset = 0;
        bind[i].size = CPTY_WHOLE_SIZE;
    }
    bind[0].buffer = ba;
    bind[1].buffer = bb;
    bind[2].buffer = bc;
    ok &= check(cpty_cmd_write_buffer(cl, ba, 0, a, sizeof a), "write a");
    ok &= check(cpty_cmd_write_buffer(cl, bb, 0, b, sizeof b), "write b");
    ok &= check(cpty_cmd_dispatch(cl, add, bind, 3, &n, sizeof n, (N + 255) / 256, 1, 1), "dispatch");
    ok &= check(cpty_cmd_read_buffer(cl, bc, 0, c, sizeof c), "read c");
    ok &= check(cpty_submit(dev, cl, NULL, 0, &ev), "submit");
    ok &= check(cpty_wait(ev, CPTY_INFINITE), "wait");
    if (ok) {
        printf("c[100] = %.1f (expected 101.0)\n", c[100]);
        ok = c[100] == 101.0f && c[N - 1] == (float)N;
    }
    /* 핸들은 어떤 순서로 놓아도 된다 */
    cpty_destroy_event(ev);
    cpty_destroy_command_list(cl);
    cpty_destroy_kernel(add);
    cpty_destroy_buffer(ba);
    cpty_destroy_buffer(bb);
    cpty_destroy_buffer(bc);
    cpty_destroy_device(dev);
    cpty_destroy_context(ctx);
    return ok ? 0 : 1;
}
