/* qwen_ios: the listening socket of ds4-server dies (iOS reclaims it while the
 * app is suspended).  Runs the real main() of ds4_server.c in this process, as
 * the app does, with no model: only opening the engine and creating sessions
 * are replaced.  All fault injection is in this file; nothing is added to
 * ds4_server.c.  Driver, thresholds and known-bad builds: test_server_listener.py.
 *
 *   test_server_listener dead|defunct|ebadf|held|stop|term|aborted|mixed|emfile|notsock|relapse
 *
 *   test_server_listener spin            (CPU reference: a busy loop)
 *
 * prints one JSON line of measurements; the driver judges them. */
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/syscall.h>
#endif
#include "../ds4.h"

static int test_engine_open(ds4_engine **e, const ds4_engine_options *o) { (void)o; *e = NULL; return 0; }
static int test_session_create(ds4_session **s, ds4_engine *e, int ctx) { (void)e; (void)ctx; *s = NULL; return 0; }
static int test_accept(int fd, struct sockaddr *a, socklen_t *n);
static volatile int listen_calls;        /* a new listener often gets the old fd number */
static int test_listen(int fd, int backlog) { listen_calls++; return listen(fd, backlog); }
static int test_nanosleep(const struct timespec *a, struct timespec *b) {
#ifdef KNOWN_BAD_NO_WAIT
    (void)a; (void)b;
    return 0;
#else
    return nanosleep(a, b);
#endif
}

#ifndef SERVER_SOURCE
#define SERVER_SOURCE "../ds4_server.c"
#endif
#define main ds4_server_main
#define ds4_engine_open test_engine_open
#define ds4_session_create test_session_create
#define accept test_accept
#define listen test_listen
#define nanosleep test_nanosleep
#include SERVER_SOURCE
#undef main
#undef accept
#undef listen
#undef nanosleep

static int port, holder = -1, squatter = -1;
static volatile int inject_errno;        /* accept() fails with this */
static volatile int inject_errno_left;   /* that many times; < 0: until the listener is reopened */
static volatile int inject_dead, inject_held, inject_notsock, inject_relapse;
static volatile int accept_calls, server_rc = -1000;

static int bound_socket(bool do_listen) {
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)(do_listen ? port : 0))};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int fd = socket(AF_INET, SOCK_STREAM, 0), yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) || (do_listen && listen(fd, 1))) {
        perror("bound_socket");
        exit(3);
    }
    return fd;
}

#ifdef __APPLE__
/* What iOS does to a suspended app, applied to this process: every socket is
 * marked defunct.  accept() returns EBADF once, then ECONNABORTED forever; the
 * fd stays open and still has its name.  (2: disconnect all) */
static void defunct_sockets(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (syscall(SYS_pid_shutdown_sockets, getpid(), 2)) {
        perror("pid_shutdown_sockets");
        exit(3);
    }
#pragma clang diagnostic pop
}
#endif

static int open_fds(void) {
    int n = 0;
    for (int fd = 0; fd < 1024; fd++) n += fcntl(fd, F_GETFD) >= 0;
    return n;
}

/* The listener becomes a socket that never listened; the port is free. */
static void kill_listener(int fd) {
    int dead = bound_socket(false);
    if (dup2(dead, fd) != fd) exit(3);
    close(dead);
}

static int test_accept(int fd, struct sockaddr *a, socklen_t *n) {
    accept_calls++;
    if (inject_dead || inject_held) {
        kill_listener(fd);
        if (inject_held) holder = bound_socket(true);
        inject_dead = inject_held = 0;
    }
    if (inject_notsock) {                 /* closed, and the number reused by a file */
        inject_notsock = 0;
        int f = open("/dev/null", O_RDONLY);
        dup2(f, fd);
        close(f);
        squatter = fd;
    }
    if (inject_relapse) kill_listener(fd);
    if (inject_errno_left) {
        if (inject_errno_left > 0) inject_errno_left--;
        if (inject_errno_left >= 0 || listen_calls == 1) {
            errno = inject_errno;
            return -1;
        }
        inject_errno_left = 0;
    }
    return accept(fd, a, n);
}

static int dial(void) {                   /* fd, or -errno */
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct timeval tv = {1, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (connect(fd, (struct sockaddr *)&a, sizeof(a))) {
        int e = errno;
        close(fd);
        return -e;
    }
    return fd;
}

static int finish_request(int fd, const char *text) {   /* HTTP status, 0: no answer */
    char b[256];
    if (write(fd, text, strlen(text)) < 0) { close(fd); return 0; }
    ssize_t n = read(fd, b, sizeof(b) - 1);
    close(fd);
    b[n > 0 ? n : 0] = 0;
    int status = 0;
    sscanf(b, "HTTP/1.1 %d", &status);
    return status;
}

static int request_models(void) {         /* HTTP status, or -errno of connect() */
    int fd = dial();
    return fd < 0 ? fd : finish_request(fd, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
}

static double since(double t0) {          /* never below 0: -ffast-math can round it to -0.0 */
    const double d = now_sec() - t0;
    return d > 0 ? d : 0;
}

static double cpu_sec(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (double)(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + (double)(u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
}

static int tries;                         /* connects made by watch() */

/* Poll for `sec`; the time of the first 200 (-1: never) and refused connects. */
static double watch(double sec, int *refused) {
    const double t0 = now_sec();
    double ok = -1;
    while (now_sec() - t0 < sec) {
        int st = request_models();
        tries++;
        if (st == -ECONNREFUSED) (*refused)++;
        if (st == 200 && ok < 0) ok = since(t0);
        usleep(20 * 1000);
    }
    return ok;
}

static void *server_thread(void *arg) {
    (void)arg;
    char p[16];
    snprintf(p, sizeof(p), "%d", port);
    char *argv[] = {"ds4-server", "-m", "none.gguf", "-c", "4096", "--host", "127.0.0.1", "--port", p, NULL};
    server_rc = ds4_server_main(9, argv);
    return NULL;
}

static pthread_t start_server(void) {
    pthread_t t;
    server_rc = -1000;
    pthread_create(&t, NULL, server_thread, NULL);
    for (int i = 0; i < 250; i++) {
        if (request_models() == 200) return t;
        usleep(20 * 1000);
    }
    fprintf(stderr, "server did not start\n");
    exit(3);
}

static double wait_exit(void) {           /* seconds, -1: still running after 4 s */
    const double t0 = now_sec();
    while (now_sec() - t0 < 4) {
        if (server_rc != -1000) return since(t0);
        usleep(5000);
    }
    return -1;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "";
    if (!strcmp(mode, "spin")) {          /* what one busy thread gets on this machine now */
        const double t = now_sec();
        while (now_sec() - t < 3) {}
        printf("%.1f\n", 100 * cpu_sec() / (now_sec() - t));
        return 0;
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);          /* a free port */
    struct sockaddr_in a = {.sin_family = AF_INET};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t n = sizeof(a);
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) || getsockname(fd, (struct sockaddr *)&a, &n)) return 3;
    port = ntohs(a.sin_port);
    close(fd);

    pthread_t t = start_server();
    int refused = 0, refused_after = 0, inflight = -1, stop_rc = -99, stop_again = -99, second = -1, squat_ok = -1, leaked = 0;
    double exit_sec = -1, recovered = -1, released = -1;

    int half = dial();                    /* accepted before the fault, finished after it */
    if (half < 0 || write(half, "GET /v1/mod", 11) != 11) return 3;
    usleep(50 * 1000);

    if (!strcmp(mode, "defunct") || !strcmp(mode, "ebadf")) {   /* these count fds */
        inflight = finish_request(half, "els HTTP/1.1\r\nHost: x\r\n\r\n");
        half = -1;
        usleep(100 * 1000);
        leaked = -open_fds();
    }

    accept_calls = 0;
    const double c0 = cpu_sec(), t0 = now_sec();
    double window = 3;
    if (!strcmp(mode, "dead")) {
#ifdef __APPLE__
        kill_listener((int)g_listen_fd);               /* under a blocked accept(): ECONNABORTED, then EINVAL */
#else
        inject_dead = 1;                  /* Linux: a blocked accept() keeps the old socket */
        request_models();
#endif
    } else if (!strcmp(mode, "defunct") || !strcmp(mode, "ebadf")) {
        window = 0;
        for (int i = 0; i < 10; i++) {
            if (mode[0] == 'e') {         /* EBADF while the fd is still our listener */
                inject_errno = EBADF;
                inject_errno_left = 1;
                request_models();         /* the next accept() fails */
            } else {
#ifdef __APPLE__
                defunct_sockets();
#else
                return 2;
#endif
            }
            double ok = -1;
            const double t = now_sec();
            while (ok < 0 && now_sec() - t < 2.5) ok = watch(0.03, &refused) < 0 ? -1 : since(t);
            if (ok < 0) { recovered = -1; break; }
            if (ok > recovered) recovered = ok;
            usleep(100 * 1000);
        }
        usleep(200 * 1000);
        leaked += open_fds();
    } else if (!strcmp(mode, "mixed")) {  /* a run of EMFILE, then one abort: still the same listener */
        inject_errno = EMFILE;
        inject_errno_left = 4;
        request_models();
        while (inject_errno_left) usleep(1000);
        inject_errno = ECONNABORTED;
        inject_errno_left = 1;
        request_models();
        usleep(300 * 1000);
    } else if (!strcmp(mode, "held") || !strcmp(mode, "stop") || !strcmp(mode, "term")) {
        inject_held = 1;
        request_models();                 /* the next accept() injects */
        if (mode[0] != 'h') window = 0.6;
    } else if (!strcmp(mode, "aborted")) {
        inject_errno = ECONNABORTED;
        inject_errno_left = 1;
        request_models();
        usleep(300 * 1000);
        second = listen_calls == 1 && request_models() == 200;   /* one abort: same listener */
        inject_errno_left = -1;                                   /* now for good */
        request_models();
    } else if (!strcmp(mode, "emfile")) {
        inject_errno = EMFILE;
        inject_errno_left = 5;            /* ~0.75 s of failures */
        request_models();
    } else if (!strcmp(mode, "notsock")) {
        inject_notsock = 1;
        request_models();
    } else if (!strcmp(mode, "relapse")) {
        inject_relapse = 1;               /* every new listener dies at its first accept() */
        request_models();
    } else return 2;

    /* the held port accepts connects itself: no polling, only CPU */
    if (holder >= 0 || inject_held || mode[0] == 'h') usleep((useconds_t)(window * 1e6));
    else if (window > 0) recovered = watch(window, &refused);
    const double cpu = 100 * (cpu_sec() - c0) / (now_sec() - t0);
    const int calls = accept_calls;
    const int listens = listen_calls;
    if (half >= 0) inflight = finish_request(half, "els HTTP/1.1\r\nHost: x\r\n\r\n");

    if (!strcmp(mode, "held")) {
        close(holder);
        released = watch(2.5, &refused_after);
    } else if (!strcmp(mode, "relapse")) {
        inject_relapse = 0;
        released = watch(2.5, &refused_after);
    } else if (!strcmp(mode, "notsock")) {
        char c;
        squat_ok = fcntl(squatter, F_GETFD) >= 0 && read(squatter, &c, 1) == 0;   /* not closed by the server */
    }

    if (!strcmp(mode, "term")) kill(getpid(), SIGTERM);
    else stop_rc = ds4_server_request_stop(0);
    exit_sec = wait_exit();
    if (exit_sec >= 0) {
        pthread_join(t, NULL);
        stop_again = ds4_server_request_stop(0);        /* nothing runs: -1 */
        if (holder >= 0 && mode[0] != 'h') close(holder);
        if (!strcmp(mode, "stop")) {                    /* the app starts main() again */
            t = start_server();
            second = request_models() == 200 && ds4_server_request_stop(0) == 0 && wait_exit() >= 0;
        }
    }
    printf("{\"mode\":\"%s\",\"cpu\":%.1f,\"accept_calls\":%d,\"recovered\":%.3f,\"released\":%.3f,\"refused\":%d,"
           "\"listens\":%d,\"inflight\":%d,\"stop_rc\":%d,\"stop_again\":%d,\"exit_sec\":%.3f,\"rc\":%d,"
           "\"second\":%d,\"squat_ok\":%d,\"tries\":%d,\"leaked\":%d}\n",
           mode, cpu, calls, recovered, released, refused, listens, inflight, stop_rc, stop_again, exit_sec,
           server_rc, second, squat_ok, tries, leaked);
    fflush(stdout);
    _exit(0);
}
