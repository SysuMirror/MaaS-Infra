/* crash_trace.c - LD_PRELOAD shim: print a backtrace for SIGSEGV/SIGABRT/SIGBUS/SIGFPE and
 * std::terminate, then re-raise.  Lets us get a stack out of the engine without gdb.
 * Build: gcc -shared -fPIC -O1 -o crash_trace.so crash_trace.c -ldl
 * Use:   LD_PRELOAD=/path/crash_trace.so strata ...
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void handler(int sig) {
    void* bt[64];
    int n = backtrace(bt, 64);
    char buf[128];
    int k = snprintf(buf, sizeof(buf), "\n=== crash_trace: signal %d (%s) ===\n", sig, strsignal(sig));
    write(2, buf, (size_t) k);
    backtrace_symbols_fd(bt, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}

static void on_terminate(void) {
    void* bt[64];
    int n = backtrace(bt, 64);
    const char* msg = "\n=== crash_trace: std::terminate ===\n";
    write(2, msg, strlen(msg));
    backtrace_symbols_fd(bt, n, 2);
    signal(SIGABRT, SIG_DFL);
    raise(SIGABRT);
}

/* exit(1)/quick_exit(1)/_exit(1) 钩子：引擎"静默 exit 1"时打出调用栈（崩因定位的关键）。 */
static void trace_exit(const char* what, int code) {
    if (code != 1) return;
    void* bt[64];
    int n = backtrace(bt, 64);
    char buf[128];
    int k = snprintf(buf, sizeof(buf), "\n=== crash_trace: %s(1) ===\n", what);
    write(2, buf, (size_t) k);
    backtrace_symbols_fd(bt, n, 2);
}

void exit(int code) {
    static void (*real)(int) = NULL;
    if (!real) real = dlsym(RTLD_NEXT, "exit");
    trace_exit("exit", code);
    real(code);
    __builtin_unreachable();
}

void _exit(int code) {
    static void (*real)(int) = NULL;
    if (!real) real = dlsym(RTLD_NEXT, "_exit");
    trace_exit("_exit", code);
    real(code);
    __builtin_unreachable();
}

void quick_exit(int code) {
    static void (*real)(int) = NULL;
    if (!real) real = dlsym(RTLD_NEXT, "quick_exit");
    trace_exit("quick_exit", code);
    real(code);
    __builtin_unreachable();
}

__attribute__((constructor)) static void init(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sa.sa_flags = SA_NODEFER;
    for (int s = 0; s < 32; ++s) {
        if (s == SIGKILL || s == SIGSTOP || s == SIGCHLD || s == SIGPIPE || s == SIGCONT || s == SIGTSTP ||
            s == SIGTTIN || s == SIGTTOU)
            continue;
        sigaction(s, &sa, NULL);
    }
}
