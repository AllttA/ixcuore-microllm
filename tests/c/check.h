/* Minimal test helpers: CHECK(cond, ...) counts failures, test_done() prints a summary and exits. */
#ifndef MICROLLM_CHECK_H
#define MICROLLM_CHECK_H
#include <stdio.h>
#include <stdlib.h>
static int check_fails, check_count;
#define CHECK(cond, ...) do{ check_count++; if(!(cond)){ check_fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static int test_done(const char *name){
    printf("%s: %d checks, %d failed\n", name, check_count, check_fails);
    return check_fails ? 1 : 0;
}
#endif
