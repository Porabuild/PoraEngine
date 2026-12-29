// Pora Engine — Thin MIT Cross-Platform Non-Blocking TCP Socket Shim (`pora_net_native`).
// Strictly isolated from Pure-Blood `pora_net` so WASM32 and VM fuzzing stay 100% FFI-free.
// Compiles cleanly under `clang -std=c23 -Wall -Wextra` on macOS, Linux, and Windows (WinSock2).
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#  if defined(__has_include) && __has_include(<winsock2.h>)
#    define WIN32_LEAN_AND_MEAN
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <windows.h>
#    define PORA_HAS_WINSOCK_HEADERS 1
#  else
     // Minimal cross-OS syntax-check declarations when verifying `-D_WIN32` on macOS/Linux hosts.
     typedef uintptr_t SOCKET;
     typedef uint16_t WORD;
     typedef unsigned long ULONG;
     typedef uint16_t ADDRESS_FAMILY;
     struct in_addr { uint32_t s_addr; };
     struct sockaddr { uint16_t sa_family; char sa_data[14]; };
     struct sockaddr_in { int16_t sin_family; uint16_t sin_port; struct in_addr sin_addr; char sin_zero[8]; };
     struct addrinfo { int ai_flags; int ai_family; int ai_socktype; int ai_protocol; size_t ai_addrlen; char *ai_canonname; struct sockaddr *ai_addr; struct addrinfo *ai_next; };
     typedef struct { WORD wVersion; WORD wHighVersion; unsigned short iMaxSockets; unsigned short iMaxUdpDg; char *lpVendorInfo; char szDescription[257]; char szSystemStatus[129]; } WSADATA;
     typedef struct { SOCKET fd; short events; short revents; } WSAPOLLFD;
#    define INVALID_SOCKET ((SOCKET)(~(SOCKET)0))
#    define SOCKET_ERROR (-1)
#    define AF_UNSPEC 0
#    define AF_INET 2
#    define SOCK_STREAM 1
#    define IPPROTO_TCP 6
#    define SOL_SOCKET 0xffff
#    define SO_REUSEADDR 0x0004
#    define SO_ERROR 0x1007
#    define TCP_NODELAY 0x0001
#    define FIONBIO 0x8004667eUL
#    define POLLRDNORM 0x0100
#    define POLLWRNORM 0x0010
#    define POLLERR 0x0001
#    define POLLHUP 0x0002
#    define WSAEWOULDBLOCK 10035
#    define WSAEINPROGRESS 10036
#    define INADDR_LOOPBACK 0x7f000001UL
     int WSAStartup(WORD, WSADATA *);
     SOCKET socket(int, int, int);
     int connect(SOCKET, const struct sockaddr *, int);
     int bind(SOCKET, const struct sockaddr *, int);
     int listen(SOCKET, int);
     SOCKET accept(SOCKET, struct sockaddr *, int *);
     int getsockname(SOCKET, struct sockaddr *, int *);
     int send(SOCKET, const char *, int, int);
     int recv(SOCKET, char *, int, int);
     int closesocket(SOCKET);
     int ioctlsocket(SOCKET, long, ULONG *);
     int setsockopt(SOCKET, int, int, const char *, int);
     int getsockopt(SOCKET, int, int, char *, int *);
     int WSAPoll(WSAPOLLFD *, ULONG, int);
     int WSAGetLastError(void);
     int getaddrinfo(const char *, const char *, const struct addrinfo *, struct addrinfo **);
     void freeaddrinfo(struct addrinfo *);
     uint64_t GetTickCount64(void);
#    ifndef htons
     uint16_t htons(uint16_t);
#    endif
#    ifndef ntohs
     uint16_t ntohs(uint16_t);
#    endif
#    ifndef htonl
     uint32_t htonl(uint32_t);
#    endif
#    define MAKEWORD(a, b) ((WORD)(((uint8_t)(a)) | ((WORD)((uint8_t)(b))) << 8))
#  endif
   typedef SOCKET pora_fd_t;
#  define PORA_INVALID_FD INVALID_SOCKET
#else
#  include <arpa/inet.h>
#  include <errno.h>
#  include <fcntl.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
   typedef int pora_fd_t;
#  define PORA_INVALID_FD (-1)
#endif

typedef struct {
    pora_fd_t fd;
    uint16_t local_port;
    uint16_t pad0;
} PoraTcpSock;

static void pora_sock_init_once(void) {
#if defined(_WIN32)
    static int s_wsa_ready = 0;
    if (!s_wsa_ready) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) == 0) {
            s_wsa_ready = 1;
        }
    }
#endif
}

static void pora_fd_close(pora_fd_t fd) {
    if (fd == PORA_INVALID_FD) return;
#if defined(_WIN32)
    closesocket(fd);
#else
    close(fd);
#endif
}

static int pora_fd_set_nonblocking(pora_fd_t fd, int nb) {
#if defined(_WIN32)
    ULONG mode = nb ? 1UL : 0UL;
    return ioctlsocket(fd, FIONBIO, &mode) == 0 ? 0 : -1;
#else
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    int next = nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return fcntl(fd, F_SETFL, next) == 0 ? 0 : -1;
#endif
}

static void pora_fd_tune_low_latency(pora_fd_t fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (int)sizeof(one));
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, (int)sizeof(one));
#endif
}

static int pora_last_would_block(void) {
#if defined(_WIN32)
    int err = WSAGetLastError();
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINPROGRESS;
#endif
}

static int pora_poll_single(pora_fd_t fd, int want_write, uint32_t timeout_ms) {
    int tmo = timeout_ms > 60000u ? 60000 : (int)timeout_ms;
#if defined(_WIN32)
    WSAPOLLFD pfd;
    pfd.fd = fd;
    pfd.events = want_write ? POLLWRNORM : POLLRDNORM;
    pfd.revents = 0;
    int rc = WSAPoll(&pfd, 1UL, tmo);
    if (rc <= 0) return rc;
    if ((pfd.revents & (POLLERR | POLLHUP)) != 0 && (pfd.revents & pfd.events) == 0) return -1;
    return 1;
#else
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = want_write ? POLLOUT : POLLIN;
    pfd.revents = 0;
    int rc = poll(&pfd, 1, tmo);
    if (rc <= 0) return rc;
    if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return -1;
    return 1;
#endif
}

uint64_t pora_sock_connect(const uint8_t *host, size_t host_len, uint16_t port, uint32_t timeout_ms) {
    if (!host || host_len == 0 || host_len >= 256 || port == 0) return 0;
    pora_sock_init_once();

    char host_buf[256];
    memcpy(host_buf, host, host_len);
    host_buf[host_len] = '\0';
    char port_buf[16];
    snprintf(port_buf, sizeof(port_buf), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host_buf, port_buf, &hints, &res) != 0 || !res) {
        return 0;
    }

    pora_fd_t connected_fd = PORA_INVALID_FD;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        pora_fd_t fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd == PORA_INVALID_FD) continue;
        pora_fd_tune_low_latency(fd);
        if (pora_fd_set_nonblocking(fd, 1) != 0) {
            pora_fd_close(fd);
            continue;
        }

        int rc = connect(fd, ai->ai_addr, (int)ai->ai_addrlen);
        if (rc == 0) {
            connected_fd = fd;
            break;
        }
        if (pora_last_would_block()) {
            int prc = pora_poll_single(fd, 1, timeout_ms > 0 ? timeout_ms : 2000u);
            if (prc > 0) {
                int so_err = 0;
#if defined(_WIN32)
                int slen = (int)sizeof(so_err);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, (char *)&so_err, &slen) == 0 && so_err == 0) {
                    connected_fd = fd;
                    break;
                }
#else
                socklen_t slen = (socklen_t)sizeof(so_err);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                    connected_fd = fd;
                    break;
                }
#endif
            }
        }
        pora_fd_close(fd);
    }
    freeaddrinfo(res);

    if (connected_fd == PORA_INVALID_FD) return 0;

    PoraTcpSock *s = (PoraTcpSock *)calloc(1, sizeof(PoraTcpSock));
    if (!s) {
        pora_fd_close(connected_fd);
        return 0;
    }
    s->fd = connected_fd;
    return (uint64_t)(uintptr_t)s;
}

int32_t pora_sock_send(uint64_t handle, const uint8_t *data, size_t len) {
    if (handle == 0 || (!data && len > 0)) return -2;
    if (len == 0) return 0;
    PoraTcpSock *s = (PoraTcpSock *)(uintptr_t)handle;
    int chunk = len > 65536u ? 65536 : (int)len;
#if defined(_WIN32)
    int n = send(s->fd, (const char *)data, chunk, 0);
    if (n == SOCKET_ERROR) {
        return pora_last_would_block() ? 0 : -1;
    }
    return (int32_t)n;
#else
    int flags = 0;
#  if defined(MSG_NOSIGNAL)
    flags = MSG_NOSIGNAL;
#  endif
    ssize_t n = send(s->fd, data, (size_t)chunk, flags);
    if (n < 0) {
        return pora_last_would_block() ? 0 : -1;
    }
    return (int32_t)n;
#endif
}

int32_t pora_sock_recv(uint64_t handle, uint8_t *out, size_t cap) {
    if (handle == 0 || !out || cap == 0) return -2;
    PoraTcpSock *s = (PoraTcpSock *)(uintptr_t)handle;
    int chunk = cap > 65536u ? 65536 : (int)cap;
#if defined(_WIN32)
    int n = recv(s->fd, (char *)out, chunk, 0);
    if (n == 0) return -1; // clean peer EOF
    if (n == SOCKET_ERROR) {
        return pora_last_would_block() ? 0 : -2;
    }
    return (int32_t)n;
#else
    ssize_t n = recv(s->fd, out, (size_t)chunk, 0);
    if (n == 0) return -1; // clean peer EOF
    if (n < 0) {
        return pora_last_would_block() ? 0 : -2;
    }
    return (int32_t)n;
#endif
}

int32_t pora_sock_poll_read(uint64_t handle, uint32_t timeout_ms) {
    if (handle == 0) return -1;
    PoraTcpSock *s = (PoraTcpSock *)(uintptr_t)handle;
    return (int32_t)pora_poll_single(s->fd, 0, timeout_ms);
}

uint32_t pora_sock_close(uint64_t handle) {
    if (handle == 0) return 0;
    PoraTcpSock *s = (PoraTcpSock *)(uintptr_t)handle;
    pora_fd_close(s->fd);
    s->fd = PORA_INVALID_FD;
    free(s);
    return 1;
}

uint64_t pora_sock_listen_local(uint16_t port) {
    pora_sock_init_once();
    pora_fd_t fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == PORA_INVALID_FD) return 0;

    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, (int)sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(fd, (const struct sockaddr *)&addr, (int)sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        pora_fd_close(fd);
        return 0;
    }

    struct sockaddr_in bound;
    memset(&bound, 0, sizeof(bound));
#if defined(_WIN32)
    int blen = (int)sizeof(bound);
    if (getsockname(fd, (struct sockaddr *)&bound, &blen) != 0) {
        pora_fd_close(fd);
        return 0;
    }
#else
    socklen_t blen = (socklen_t)sizeof(bound);
    if (getsockname(fd, (struct sockaddr *)&bound, &blen) != 0) {
        pora_fd_close(fd);
        return 0;
    }
#endif

    (void)pora_fd_set_nonblocking(fd, 1);
    PoraTcpSock *s = (PoraTcpSock *)calloc(1, sizeof(PoraTcpSock));
    if (!s) {
        pora_fd_close(fd);
        return 0;
    }
    s->fd = fd;
    s->local_port = ntohs(bound.sin_port);
    return (uint64_t)(uintptr_t)s;
}

uint16_t pora_sock_local_port(uint64_t listener_handle) {
    if (listener_handle == 0) return 0;
    PoraTcpSock *s = (PoraTcpSock *)(uintptr_t)listener_handle;
    return s->local_port;
}

uint64_t pora_sock_accept(uint64_t listener_handle, uint32_t timeout_ms) {
    if (listener_handle == 0) return 0;
    PoraTcpSock *ls = (PoraTcpSock *)(uintptr_t)listener_handle;
    if (timeout_ms > 0) {
        int prc = pora_poll_single(ls->fd, 0, timeout_ms);
        if (prc <= 0) return 0;
    }
    pora_fd_t cfd = accept(ls->fd, NULL, NULL);
    if (cfd == PORA_INVALID_FD) return 0;
    pora_fd_tune_low_latency(cfd);
    (void)pora_fd_set_nonblocking(cfd, 1);

    PoraTcpSock *cs = (PoraTcpSock *)calloc(1, sizeof(PoraTcpSock));
    if (!cs) {
        pora_fd_close(cfd);
        return 0;
    }
    cs->fd = cfd;
    return (uint64_t)(uintptr_t)cs;
}

uint64_t pora_sock_now_ms(void) {
#if defined(_WIN32)
    return (uint64_t)GetTickCount64();
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
    }
    return 0u;
#endif
}

uint32_t pora_sock_live_lobby_port(void) {
    const char *v = getenv("PORA_LIVE_LOBBY_PORT");
    if (!v || !*v) return 0u;
    unsigned long p = strtoul(v, NULL, 10);
    return (p > 0ul && p <= 65535ul) ? (uint32_t)p : 0u;
}
