/* IXCuore MicroLLM on the Sony PSP: benchmark and text generation.
   Writes RESULTS.TXT next to EBOOT.PBP and shows the same lines on screen; the last line is "done".
   1. VFPU against the portable scalar code on size 2 (largest logit difference, speed).
   2. The five random-weight sizes in float32 and int8: microseconds per token over 64 greedy tokens,
      a 64-token prompt through lm_forward_batch (int8), and last= (the same token as `microllm bench`
      on a desktop: both builds compute the same thing).
   3. If MODEL.BIN is in the same folder: load it, encode PROMPT.TXT (or an empty prompt) and
      generate up to 64 tokens (greedy), with load time, time to first token and tokens per second.
   The CPU runs at 333 MHz (Wi-Fi is not used, so the clock is not held at 222 MHz).
   On a PSP, press X (or HOME) to leave when it is done. */
#include "microllm/generate.h"
#include "microllm/gemv.h"
#include "microllm/lm.h"
#include "microllm/tokenizer.h"
#include <malloc.h>
#include <pspctrl.h>
#include <pspdebug.h>
#include <pspdisplay.h>
#include <pspkernel.h>
#include <psppower.h>
#include <psprtc.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

PSP_MODULE_INFO("MicroLLM", PSP_MODULE_USER, 0, 1);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER | PSP_THREAD_ATTR_VFPU);
/* All user memory except 1 MiB for the kernel's own allocations (file handles, threads). */
PSP_HEAP_THRESHOLD_SIZE_KB(1024);

static const LmConfig sizes[5] = {
    { 64, 192, 2, 4, 512, 128}, {128, 384, 4, 4, 1024, 128}, {192, 512, 6, 6, 2048, 128},
    {288, 768, 6, 6, 4096, 128}, {384, 1024, 8, 8, 4096, 128},
};
#define TOKENS 64

static char dir[256], results[300];
static volatile int quit;

static void out(const char *fmt, ...){
    char line[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if(n <= 0) return;
    if(n >= (int)sizeof(line)) n = (int)sizeof(line) - 1;
    pspDebugScreenPrintf("%s", line);
    int fd = sceIoOpen(results, PSP_O_WRONLY | PSP_O_CREAT | PSP_O_APPEND, 0777);
    if(fd >= 0){ sceIoWrite(fd, line, (SceSize)n); sceIoClose(fd); }
}

/* Largest block malloc can still give, in KiB (the heap takes the user memory at start, so the
   kernel's free-memory calls only see what is left outside it). */
static int heap_kib(void){
    int lo = 0, hi = 64 * 1024;
    while(lo < hi){
        int mid = (lo + hi + 1) / 2;
        void *p = malloc((size_t)mid * 1024);
        if(p){ free(p); lo = mid; } else hi = mid - 1;
    }
    return lo;
}

static uint64_t now_us(void){ return sceKernelGetSystemTimeWide(); }

static int exit_cb(int a, int b, void *c){ (void)a; (void)b; (void)c; quit = 1; sceKernelExitGame(); return 0; }

static int cb_thread(SceSize n, void *p){
    (void)n; (void)p;
    int id = sceKernelCreateCallback("exit", exit_cb, 0);
    sceKernelRegisterExitCallback(id);
    sceKernelSleepThreadCB();
    return 0;
}

static int decode_us(Lm *m, int *last){
    int tok = 1;
    uint64_t t0 = now_us();
    for(int pos = 0; pos < TOKENS; pos++) tok = lm_argmax(lm_forward(m, tok, pos), m->c.vocab);
    *last = tok;
    return (int)((now_us() - t0) / TOKENS);
}

static void check_vfpu(void){
    static float ref[1024];
    Lm a, b;
    if(lm_init_random(&a, &sizes[1], 8u) || lm_init_random(&b, &sizes[1], 8u)){ out("check no-memory\n"); return; }
    float worst = 0.0f;
    for(int pos = 0, tok = 1; pos < TOKENS; pos++){
        lm_use_vfpu = 0;
        memcpy(ref, lm_forward(&a, tok, pos), sizeof(ref));
        lm_use_vfpu = 1;
        const float *v = lm_forward(&b, tok, pos);
        for(int i = 0; i < 1024; i++){ float e = v[i] - ref[i]; if(e < 0) e = -e; if(e > worst) worst = e; }
        tok = lm_argmax(ref, 1024);
    }
    lm_free(&a); lm_free(&b);
    int scalar = -1, vfpu = -1, last;
    if(!lm_init_random(&a, &sizes[1], 7u)){ lm_use_vfpu = 0; scalar = decode_us(&a, &last); lm_free(&a); }
    if(!lm_init_random(&a, &sizes[1], 7u)){ lm_use_vfpu = 1; vfpu = decode_us(&a, &last); lm_free(&a); }
    out("check size=2 f32 scalar_us=%d vfpu_us=%d max_logit_diff_x1e6=%d\n", scalar, vfpu, (int)(worst * 1e6f));
}

/* int8 batch (gemm4 on the VFPU) against token by token: the logits must agree. */
static void check_batch(void){
    Lm a, b;
    if(lm_init_random_q8(&a, &sizes[0], 0, 5u) || lm_init_random_q8(&b, &sizes[0], 0, 5u)){ out("batch no-memory\n"); return; }
    int t[37];
    const float *one = 0;
    for(int i = 0; i < 37; i++){ t[i] = (37 * i + 11) % 512; one = lm_forward(&a, t[i], i); }
    const float *bat = lm_forward_batch(&b, t, 37, 0, 1);
    float worst = 0.0f;
    for(int i = 0; bat && i < 512; i++){ float e = one[i] - bat[i]; if(e < 0) e = -e; if(e > worst) worst = e; }
    out("check batch size=1 int8 tokens=37 ok=%d max_logit_diff_x1e6=%d\n", bat != 0, (int)(worst * 1e6f));
    lm_free(&a); lm_free(&b);
}

static void bench(void){
    out("size format params model_kib us_per_token tok_s10 prompt64_batch_us_per_token last\n");
    for(int s = 0; s < 5 && !quit; s++){
        for(int q = 0; q < 2 && !quit; q++){
            Lm m;
            int e = q ? lm_init_random_q8(&m, &sizes[s], 0, 7u + (unsigned)s) : lm_init_random(&m, &sizes[s], 7u + (unsigned)s);
            size_t bytes = q ? lm_bytes_q8(&sizes[s], 0) : lm_bytes(&sizes[s]);
            if(e){ out("%d %s %u %u no-memory\n", s + 1, q ? "int8" : "f32", (unsigned)lm_params(&sizes[s]), (unsigned)(bytes / 1024)); continue; }
            int last, us = decode_us(&m, &last), batch = -1;
            if(q){
                int t[64];
                for(int i = 0; i < 64; i++) t[i] = (37 * i + 11) % sizes[s].vocab;
                uint64_t t0 = now_us();
                if(lm_forward_batch(&m, t, 64, 0, 1)) batch = (int)((now_us() - t0) / 64);
            }
            out("%d %s %u %u %d %d %d %d\n", s + 1, q ? "int8" : "f32", (unsigned)lm_params(&sizes[s]), (unsigned)(bytes / 1024),
                us, us > 0 ? (int)(10000000LL / us) : 0, batch, last);
            lm_free(&m);
        }
    }
}

typedef struct { SceUID fd; unsigned char buf[16384]; int at, len; } Reader;

static int reader_read(void *ctx, void *dst, size_t n){
    Reader *r = ctx;
    unsigned char *d = dst;
    while(n){
        if(r->at == r->len){
            if(n >= sizeof(r->buf)){                  /* large reads (weights) go straight to the model */
                int got = sceIoRead(r->fd, d, (SceSize)n);
                return got == (int)n ? 0 : -1;
            }
            r->len = sceIoRead(r->fd, r->buf, sizeof(r->buf));
            r->at = 0;
            if(r->len <= 0){ r->len = 0; return -1; }
        }
        size_t k = (size_t)(r->len - r->at);
        if(k > n) k = n;
        memcpy(d, r->buf + r->at, k);
        r->at += (int)k; d += k; n -= k;
    }
    return 0;
}

static void generate(void){
    char path[300];
    snprintf(path, sizeof(path), "%sMODEL.BIN", dir);
    static Reader r;
    r.fd = sceIoOpen(path, PSP_O_RDONLY, 0);
    if(r.fd < 0){ out("generate skipped (no MODEL.BIN)\n"); return; }
    r.at = r.len = 0;
    Lm m; char **vocab; int flags;
    uint64_t t0 = now_us();
    int e = lm_load_stream(&m, reader_read, &r, &vocab, &flags);
    sceIoClose(r.fd);
    if(e){ out("generate MODEL.BIN refused: %s\n", e == -1 ? "no memory" : "not a LYRALM01/02 model"); return; }
    int load_ms = (int)((now_us() - t0) / 1000);
    static char prompt[1025];
    int plen = 0;
    snprintf(path, sizeof(path), "%sPROMPT.TXT", dir);
    SceUID fd = sceIoOpen(path, PSP_O_RDONLY, 0);
    if(fd >= 0){ plen = sceIoRead(fd, prompt, sizeof(prompt) - 1); sceIoClose(fd); if(plen < 0) plen = 0; }
    while(plen > 0 && (prompt[plen - 1] == '\n' || prompt[plen - 1] == '\r')) plen--;
    prompt[plen] = 0;
    LmTok tok = {0}; LmSession s = {0};
    int *ids = malloc(sizeof(int) * (size_t)m.c.seq);
    if(!ids || lm_tok_init(&tok, vocab, m.c.vocab) || lm_session_init(&s, &m)){
        out("generate no memory\n");
        lm_session_free(&s); lm_tok_free(&tok); free(ids);
        lm_free_vocab(vocab, m.c.vocab); lm_free(&m);
        return;
    }
    out("model %s dim=%d layers=%d vocab=%d seq=%d params=%u heap_free_kib_after_load=%d load_ms=%d\n",
        m.q8 ? "int8" : "f32", m.c.dim, m.c.layers, m.c.vocab, m.c.seq, (unsigned)lm_params(&m.c), heap_kib(), load_ms);
    t0 = now_us();
    int n = lm_tok_encode(&tok, prompt, ids, m.c.seq - 1);
    if(n < 1){ ids[0] = 1; n = 1; }
    const float *logits = lm_session_prefill(&s, ids, n, 0);
    uint64_t t_first = 0, t_end;
    int made = 0;
    static char text[4096];
    int tl = snprintf(text, sizeof(text), "%s", prompt);
    unsigned seed = 1u;
    while(logits && made < 64){
        int t = lm_sample(logits, m.c.vocab, 0.0f, 1, &seed);
        if(!t_first) t_first = now_us();
        if(t == 1) break;
        const char *p = lm_tok_piece(&tok, t);
        if(tl < (int)sizeof(text) - 1) tl += snprintf(text + tl, sizeof(text) - (size_t)tl, "%s", p);
        made++;
        logits = lm_session_push(&s, t);
    }
    t_end = now_us();
    out("text:");
    for(int i = 0; i < tl; i += 200) out("%.200s", text + i);
    out("\n");
    double decode_s = (double)(t_end - t_first) / 1e6;
    out("prompt_tokens=%d ttft_ms=%d new_tokens=%d decode_tok_s10=%d\n", n, (int)((t_first - t0) / 1000), made,
        made > 1 && decode_s > 0 ? (int)((made - 1) * 10 / decode_s) : 0);
    lm_session_free(&s); lm_tok_free(&tok); free(ids);
    lm_free_vocab(vocab, m.c.vocab); lm_free(&m);
}

#ifdef MICROLLM_DEV_RETURN
/* Development build (make DEV_RETURN=1, PRO-type custom firmware): started by another homebrew app,
   for example IXCuore OS's development link, which leaves MLLM_RET.TXT here with the path of its
   EBOOT. When done, that EBOOT is started again, so a remote benchmark needs no hands. The file is
   deleted first: if the return fails, the next start does not try again. Only a .PBP in this same
   folder is accepted. */
#include <psploadexec.h>
#include <psploadexec_kernel.h>
int sctrlKernelLoadExecVSHMs2(const char *file, struct SceKernelLoadExecVSHParam *param);   /* sctrl_stub.S */

static void return_to_caller(void){
    char ret[300], path[256];
    snprintf(ret, sizeof(ret), "%sMLLM_RET.TXT", dir);
    SceUID fd = sceIoOpen(ret, PSP_O_RDONLY, 0);
    if(fd < 0) return;
    int n = sceIoRead(fd, path, sizeof(path) - 1);
    sceIoClose(fd);
    sceIoRemove(ret);
    if(n <= 0) return;
    path[n] = 0;
    size_t d = strlen(dir), l = strlen(path);
    if(strncmp(path, dir, d) || l < d + 5 || strcmp(path + l - 4, ".PBP") || strchr(path + d, '/')){
        out("return refused: %s\n", path);
        return;
    }
    pspDebugScreenPrintf("Returning to %s\n", path + d);
    sceKernelDelayThread(500000);
    struct SceKernelLoadExecParam p = { sizeof(p), l + 1, path, 0 };
    sceKernelLoadExec(path, &p);
    struct SceKernelLoadExecVSHParam v;
    memset(&v, 0, sizeof(v));
    v.size = sizeof(v);
    v.args = l + 1;
    v.argp = path;
    v.key = "game";
    sctrlKernelLoadExecVSHMs2(path, &v);
    out("return failed\n");
}
#endif

int main(int argc, char **argv){
    pspDebugScreenInit();
    int th = sceKernelCreateThread("cb", cb_thread, 0x11, 0xFA0, 0, 0);
    if(th >= 0) sceKernelStartThread(th, 0, 0);
    snprintf(dir, sizeof(dir), "%s", argc > 0 && argv[0] ? argv[0] : "ms0:/PSP/GAME/MICROLLM/EBOOT.PBP");
    char *slash = strrchr(dir, '/');
    if(slash) slash[1] = 0; else dir[0] = 0;
    snprintf(results, sizeof(results), "%sRESULTS.TXT", dir);
    sceIoRemove(results);

    int heap = heap_kib();
    int rc = scePowerSetClockFrequency(333, 333, 166);
    ScePspDateTime t;
    sceRtcGetCurrentClockLocalTime(&t);
    out("IXCuore MicroLLM " MICROLLM_VERSION " PSP  %04u-%02u-%02u %02u:%02u\n", t.year, t.month, t.day, t.hour, t.minute);
    out("cpu_mhz=%d bus_mhz=%d clock_rc=%d heap_free_kib=%d tokens=%d\n",
        scePowerGetCpuClockFrequencyInt(), scePowerGetBusClockFrequencyInt(), rc, heap, TOKENS);
    check_vfpu();
    check_batch();
    bench();
    if(!quit) generate();
    out("done\n");
#ifdef MICROLLM_DEV_RETURN
    return_to_caller();
#endif
    pspDebugScreenPrintf("Press X to exit.\n");
    SceCtrlData pad;
    sceCtrlSetSamplingCycle(0);
    while(!quit){
        sceCtrlReadBufferPositive(&pad, 1);
        if(pad.Buttons & PSP_CTRL_CROSS) break;
        sceKernelDelayThread(50000);
    }
    sceKernelExitGame();
    return 0;
}
