#include <computoryta/c_api/computoryta.h>
#include <stdio.h>

int main(void) {
    cpty_version v;
    cpty_context ctx = NULL;
    uint32_t count = 0;
    if (cpty_get_abi_version() != CPTY_ABI_VERSION) return 1;
    cpty_get_version(&v);
    if (cpty_create_context(NULL, &ctx) != CPTY_OK) return 1;
    if (cpty_enumerate_devices(ctx, NULL, 0, &count) != CPTY_OK || count == 0) return 1;
    printf("Computoryta C ABI %u.%u.%u consumer OK: %u device(s)\n", v.major, v.minor, v.patch, count);
    cpty_destroy_context(ctx);
    return 0;
}
