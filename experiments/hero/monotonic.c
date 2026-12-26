// Device-side clock shared with the server's monotonic token trace.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>

int main(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        return 1;
    }
    return printf("%lld%09ld\n", (long long) t.tv_sec, t.tv_nsec) < 0;
}
