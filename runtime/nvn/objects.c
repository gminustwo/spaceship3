// NVN objects, builders, and state objects (everything except command recording).
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "../kernel.h"
#include "maxwell/shader.h"
#include "nvn.h"

void renderer_sync(void);

static uint64_t next_debug_id = 1;

// ================================================================== live host objects (nvn.h)
// (a game that finalizes an object twice, or one never initialized, freed its host object twice -
// a corrupted heap. A Finalize frees only an object that's live.)
static pthread_mutex_t live_lock = PTHREAD_MUTEX_INITIALIZER;
static void **live_set;
static size_t live_cap, live_n;  // (open addressing; NULL = empty, (void *)1 = removed)
#define LIVE_GONE ((void *)1)
static size_t live_hash(void *p, size_t cap) { return (size_t)(((uintptr_t)p >> 4) * 0x9E3779B97F4A7C15ull) & (cap - 1); }
static void live_put(void *p) {
    size_t i = live_hash(p, live_cap);
    while (live_set[i] && live_set[i] != LIVE_GONE) i = (i + 1) & (live_cap - 1);
    live_set[i] = p;
}
void nvn_live_add(void *p) {
    if (!p) return;
    pthread_mutex_lock(&live_lock);
    if ((live_n + 1) * 2 > live_cap) {  // (grown and rehashed: the removed slots go)
        size_t old = live_cap;
        void **o = live_set;
        live_cap = live_cap ? live_cap * 2 : 4096;
        live_set = calloc(live_cap, sizeof *live_set);
        live_n = 0;
        for (size_t i = 0; i < old; i++)
            if (o[i] && o[i] != LIVE_GONE) live_put(o[i]), live_n++;
        free(o);
    }
    live_put(p), live_n++;
    pthread_mutex_unlock(&live_lock);
}
bool nvn_live_has(void *p) {  // (without taking it)
    if (!p) return false;
    bool found = false;
    pthread_mutex_lock(&live_lock);
    for (size_t i = live_cap ? live_hash(p, live_cap) : 0, n = 0; live_cap && live_set[i] && n < live_cap;
         i = (i + 1) & (live_cap - 1), n++)
        if (live_set[i] == p) { found = true; break; }
    pthread_mutex_unlock(&live_lock);
    return found;
}
bool nvn_live_take(void *p, const char *what, uint64_t guest) {
    if (!p) return false;
    bool found = false;
    pthread_mutex_lock(&live_lock);
    for (size_t i = live_cap ? live_hash(p, live_cap) : 0, n = 0; live_cap && live_set[i] && n < live_cap;
         i = (i + 1) & (live_cap - 1), n++)
        if (live_set[i] == p) { live_set[i] = LIVE_GONE, found = true; break; }
    pthread_mutex_unlock(&live_lock);
    if (!found) {
        static _Atomic int nlog;
        if (nlog++ < 20)
            LOG("[nvn] %s finalize at %llx: its host object %p isn't live (finalized before, or never initialized) - "
                "not freed\n", what, (unsigned long long)guest, p);
    }
    return found;
}

// ================================================================== device
// NVNdeviceInfo -> value
static uint32_t device_integer(uint32_t which) {
    static const uint32_t v[] = {
        [0] = 55, [1] = 12,            // API version: Metroid Prime Remastered needs 55.x with x > 7
        [2] = 14, [3] = 65536, [4] = 256, [5] = 8, [6] = 16, [7] = 4, [8] = 16, [9] = 32,
        [10] = 16, [11] = 4, [12] = 4, [13] = 4, [14] = 16, [15] = 32, [16] = 32,
        [17] = 256, [18] = 256,        // reserved texture / sampler descriptors
        [19] = 4, [20] = 8, [21] = 0x10000, [22] = 0x1000,
        [23] = 256, [24] = 256, [25] = 4096, [26] = 0x20000, [27] = 16,
        [28] = 1536, [29] = 1024, [30] = 64, [31] = 1536,
        [32] = 0x7FFFFFFF, [33] = 65535, [34] = 65535,
        [35] = 8, [36] = 1048576, [37] = 4096, [38] = 16, [39] = 0x10000,
        [40] = 1, [41] = 1, [42] = 1,  // min/max filtering, stencil8, ASTC
        [43] = 0x40000, [44] = 15, [45] = 2048,
        [46] = 1, [47] = 5, [48] = 1, [49] = 15,
        [50] = 256, [51] = 1, [52] = 0, [53] = 0, [54] = 0, [55] = 256, [56] = 1, [57] = 0x1000,
        [58] = 1, [59] = 1, [60] = 1, [61] = 1, [62] = 1, [63] = 1, [64] = 1,
    };
    // (Pikmin 3 Deluxe, the 32-bit one, was built against 53.312: it wants major version 53 and minor at least 312)
    if (g_guest.a32 && which <= 1) return which ? 312 : 53;
    return which < sizeof v / sizeof *v ? v[which] : 0;
}

NVN(nvnDeviceBuilderSetDefaults) { G(uint32_t, A(0), 0) = 0; }
NVN(nvnDeviceBuilderSetFlags) { G(uint32_t, A(0), 0) = (uint32_t)A(1); }
NVN(nvnDeviceBuilderGetFlags) { RET(G(uint32_t, A(0), 0)); }
NVN(nvnDeviceInitialize) {
    static bool once;
    if (!once) { once = true; backend_init(); }
    LOG("[nvn] device initialized\n");
    RET(1);
}
NVN(nvnDeviceFinalize) { (void)c; }
NVN(nvnDeviceSetDebugLabel) { (void)c; }
NVN(nvnDeviceGetInteger) { *(int32_t *)AP(2) = (int32_t)device_integer((uint32_t)A(1)); }
NVN(nvnDeviceGetCurrentTimestampInNanoseconds) {
    RET(plat_now_ns());
}
NVN(nvnDeviceGetTimestampInNanoseconds) {  // counter.timestamp: Switch GPU ticks (614.4 MHz, as the counters are written)
    RET((uint64_t)((unsigned __int128)G(uint64_t, A(1), 8) * 625 / 384));
}
NVN(nvnDeviceSetIntermediateShaderCache) { (void)c; }
NVN(nvnDeviceGetTextureHandle) { RET((A(1) & 0xFFFFF) | ((A(2) & 0xFFF) << 20)); }
NVN(nvnDeviceGetTexelFetchHandle) { RET(A(1) & 0xFFFFF); }
NVN(nvnDeviceGetImageHandle) { RET(A(1) & 0xFFFFF); }
NVN(nvnDeviceGetSeparateTextureHandle) { RET(A(1) & 0xFFFFF); }
NVN(nvnDeviceGetSeparateSamplerHandle) { RET((A(1) & 0xFFF) << 20); }
NVN(nvnDeviceInstallDebugCallback) { (void)c; }
NVN(nvnDeviceGenerateDebugDomainId) { RET(1); }
static uint32_t window_origin, depth_mode;
RT_ON_RESET(nvn_device_reset) { window_origin = depth_mode = 0; }  // (the next boot sets its own)
NVN(nvnDeviceSetWindowOriginMode) { window_origin = (uint32_t)A(1); LOG("[nvn] window origin mode %u\n", window_origin); }
uint32_t nvn_window_origin(void) { return window_origin; }
uint32_t nvn_depth_mode(void) { return depth_mode; }
NVN(nvnDeviceGetWindowOriginMode) { RET(window_origin); }
NVN(nvnDeviceSetDepthMode) { depth_mode = (uint32_t)A(1); LOG("[nvn] depth mode %u\n", depth_mode); }
NVN(nvnDeviceGetDepthMode) { RET(depth_mode); }
NVN(nvnDeviceRegisterFastClearColor) { RET(1); }
NVN(nvnDeviceRegisterFastClearColori) { RET(1); }
NVN(nvnDeviceRegisterFastClearColorui) { RET(1); }
NVN(nvnDeviceRegisterFastClearDepth) { RET(1); }
NVN(nvnDeviceApplyDeferredFinalizes) { (void)c; }
NVN(nvnDeviceFinalizeCommandHandle) { (void)c; }
NVN(nvnDeviceIsExternalDebuggerAttached) { RET(0); }
NVN(nvnDeviceWalkDebugDatabase) { (void)c; }

// ================================================================== queue
// QueueBuilder layout: device@0 flags@8 cmd@0xC compute@0x10 control@0x14 mem@0x18 memsize@0x20
//                      flush@0x28 priority@0x2C
NVN(nvnQueueBuilderSetDevice) { G(uint64_t, A(0), 0) = A(1); }
NVN(nvnQueueBuilderSetDefaults) {
    memset(AP(0), 0, 0x30);
    G(uint32_t, A(0), 0x0C) = 0x10000;
    G(uint32_t, A(0), 0x10) = 0x40000;
    G(uint32_t, A(0), 0x14) = 0x4000;
    G(uint32_t, A(0), 0x28) = 0x8000;
    G(uint32_t, A(0), 0x2C) = 1;
}
NVN(nvnQueueBuilderSetFlags) { G(uint32_t, A(0), 8) = (uint32_t)A(1); }
NVN(nvnQueueBuilderSetCommandMemorySize) { G(uint32_t, A(0), 0x0C) = (uint32_t)A(1); }
NVN(nvnQueueBuilderSetComputeMemorySize) { G(uint32_t, A(0), 0x10) = (uint32_t)A(1); }
NVN(nvnQueueBuilderSetControlMemorySize) { G(uint32_t, A(0), 0x14) = (uint32_t)A(1); }
NVN(nvnQueueBuilderSetQueueMemory) { G(uint64_t, A(0), 0x18) = A(1); G(uint64_t, A(0), 0x20) = A(2); }
NVN(nvnQueueBuilderSetCommandFlushThreshold) { G(uint32_t, A(0), 0x28) = (uint32_t)A(1); }
NVN(nvnQueueBuilderSetQueuePriority) { G(uint32_t, A(0), 0x2C) = (uint32_t)A(1); }
NVN(nvnQueueBuilderGetDevice) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnQueueBuilderGetFlags) { RET(G(uint32_t, A(0), 8)); }
NVN(nvnQueueBuilderGetCommandMemorySize) { *(int32_t *)AP(1) = G(int32_t, A(0), 0x0C); RET(1); }
NVN(nvnQueueBuilderGetComputeMemorySize) { *(int32_t *)AP(1) = G(int32_t, A(0), 0x10); RET(1); }
NVN(nvnQueueBuilderGetControlMemorySize) { *(int32_t *)AP(1) = G(int32_t, A(0), 0x14); RET(1); }
NVN(nvnQueueBuilderGetCommandFlushThreshold) { *(int32_t *)AP(1) = G(int32_t, A(0), 0x28); RET(1); }
NVN(nvnQueueBuilderGetQueuePriority) { RET(G(uint32_t, A(0), 0x2C)); }
NVN(nvnQueueBuilderGetMemorySize) { RET(0x10000); }  // required queue memory
NVN(nvnQueueBuilderGetQueueMemorySize) { RET(G(uint64_t, A(0), 0x20)); }
NVN(nvnQueueBuilderGetMemory) { RET(G(uint64_t, A(0), 0x18)); }

NVN(nvnQueueInitialize) { RET(1); }
NVN(nvnQueueFinalize) { (void)c; }
NVN(nvnQueueSetDebugLabel) { (void)c; }
NVN(nvnQueueGetError) { RET(0); }
NVN(nvnQueueGetTotalCommandMemoryUsed) { RET(0); }
NVN(nvnQueueGetTotalControlMemoryUsed) { RET(0); }
NVN(nvnQueueGetTotalComputeMemoryUsed) { RET(0); }
NVN(nvnQueueResetMemoryUsageCounts) { (void)c; }
// (debug) LARECOMP_LOG_QUEUES=<from>-<to>: in those frames (presented), each queue's submits, fences, waits, flushes and
// presents with the thread ("[queue]")
uint64_t renderer_present_count(void);
static bool qlog_on(void) {
    static long from = -1, to;
    if (from < 0) {
        const char *e = getenv("LARECOMP_LOG_QUEUES");
        from = 0, to = -1;
        if (e) from = strtol(e, (char **)&e, 10), to = *e == '-' ? strtol(e + 1, NULL, 10) : from;
    }
    long f = (long)renderer_present_count();
    return to >= from && f >= from && f <= to;
}
#define QLOG(fmt, ...) do { if (qlog_on()) LOG("[queue] frame %llu thread %p: " fmt "\n", (unsigned long long)renderer_present_count(), (void *)pthread_self(), __VA_ARGS__); } while (0)
NVN(nvnQueueSubmitCommands) {
    int n = (int)A(1);
    const uint64_t *handles = AP(2);
    QLOG("submit queue %llx, %d lists (first %llx)", (unsigned long long)A(0), n, n ? (unsigned long long)handles[0] : 0ull);
    for (int i = 0; i < n; i++) backend_execute(handles[i]);
}
void renderer_submit(void);
bool renderer_batched(void);
NVN(nvnQueueFlush) { QLOG("flush queue %llx%s", (unsigned long long)A(0), ""); if (renderer_batched()) renderer_submit(); }
NVN(nvnQueueFinish) { (void)c; if (renderer_batched()) renderer_submit(); renderer_sync(); }

static NvnSync *sync_of(uint64_t guest) {
    NvnSync *s = HOST(NvnSync, guest);
    if (!s) { s = calloc(1, sizeof *s); SET_HOST(guest, s); }
    return s;
}
uint64_t renderer_fence_seq(void);
void renderer_wait_seq(uint64_t seq);
NVN(nvnQueueFenceSync) {
    QLOG("fence queue %llx sync %llx", (unsigned long long)A(0), (unsigned long long)A(1));
    if (renderer_batched()) renderer_submit();  // (what it fences goes to the GPU now: its wait can then come)
    NvnSync *s = sync_of(A(1));
    s->signaled = 1;
    s->seq = renderer_fence_seq();
}
void nvn_sync_set_seq(uint64_t guest, uint64_t seq) { NvnSync *s = sync_of(guest); s->signaled = 1; s->seq = seq; }
NVN(nvnQueueWaitSync) { QLOG("wait (GPU) queue %llx sync %llx", (unsigned long long)A(0), (unsigned long long)A(1)); RET(1); }

// ================================================================== sync / event
NVN(nvnSyncInitialize) { void *s = calloc(1, sizeof(NvnSync)); nvn_live_add(s); SET_HOST(A(0), s); RET(1); }
NVN(nvnSyncFinalize) { NvnSync *s = HOST(NvnSync, A(0)); if (nvn_live_take(s, "sync", A(0))) free(s); SET_HOST(A(0), 0); }
NVN(nvnSyncSetDebugLabel) { (void)c; }
void renderer_flush(void);
int renderer_poll_seq(uint64_t seq);
uint64_t renderer_submitted_seq(void);
NVN(nvnSyncWait) {  // NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED (0), or TIMEOUT_EXPIRED (2) for a poll
    static int flush = -1;
    static uint64_t n;
    if (flush < 0) flush = getenv("LARECOMP_SYNC_FLUSH") ? 1 : 0;
    static int log_sync = -1;
    if (log_sync < 0) log_sync = getenv("LARECOMP_LOG_SYNC") != NULL;
    if (log_sync && n++ % 60 == 0) LOG("[nvn] SyncWait #%llu (lr %llx)\n", (unsigned long long)n, c->x[30]);
    QLOG("cpu wait sync %llx timeout %llx", (unsigned long long)A(0), (unsigned long long)A(1));
    static int whole = -1;  // LARECOMP_SYNC_ALL=1: old behaviour, wait for all submitted work
    if (whole < 0) whole = getenv("LARECOMP_SYNC_ALL") ? 1 : 0;
    // A poll (no timeout: the game's NVNUtil::is_sync_complete, each frame for its frame fences and staging buffers)
    // gets the GPU's answer now instead of a wait for it (runtime/nvn/vulkan/exec.c renderer_poll_seq): waiting held
    // the CPU until the GPU caught up, several times a frame. A fence of work not submitted yet that a thread polls
    // over and over with nothing submitted in between - it would never finish if that thread is the one to submit it -
    // is waited for as before. LARECOMP_SYNC_POLL_WAIT=1: every poll waits (the old way).
    static int poll_wait = -1;
    if (poll_wait < 0) poll_wait = getenv("LARECOMP_SYNC_POLL_WAIT") ? 1 : 0;
    if (A(1) == 0 && !flush && !whole && !poll_wait) {
        uint64_t seq = sync_of(A(0))->seq;
        int r = renderer_poll_seq(seq);
        if (r > 0) { RET(0); return; }
        if (r == 0) { RET(2); return; }
        static __thread uint64_t spin_seq, spin_sub;
        static __thread int spins;
        uint64_t sub = renderer_submitted_seq();
        if (spin_seq != seq || spin_sub != sub) spin_seq = seq, spin_sub = sub, spins = 0;
        if (++spins < 64) { RET(2); return; }
    }
    if (flush) renderer_flush();
    else if (whole) renderer_sync();
    else renderer_wait_seq(sync_of(A(0))->seq);  // only the submission that holds this fence
    RET(0);
}
NVN(nvnSyncCreateGLSync) { RET(0); }
NVN(nvnSyncInitializeFromFencedGLSync) { RET(0); }

// EventBuilder: pool@0 offset@8 ; Event: storage address (u32 value lives in guest memory)
NVN(nvnEventBuilderSetDefaults) { G(uint64_t, A(0), 0) = 0; G(uint64_t, A(0), 8) = 0; }
NVN(nvnEventBuilderSetStorage) { G(uint64_t, A(0), 0) = A(1); G(uint64_t, A(0), 8) = A(2); }
NVN(nvnEventBuilderGetStorage) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnEventBuilderGetMemoryPool) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnEventBuilderGetMemoryOffset) { RET(G(uint64_t, A(0), 8)); }
static uint64_t event_addr(uint64_t ev) { return G(uint64_t, ev, 0); }
NVN(nvnEventInitialize) {
    uint64_t pool = G(uint64_t, A(1), 0), off = G(uint64_t, A(1), 8);
    G(uint64_t, A(0), 0) = HOST(NvnPool, pool)->storage + off;
    G(uint64_t, A(0), 8) = pool;
    G(uint64_t, A(0), 16) = off;
    RET(1);
}
NVN(nvnEventFinalize) { (void)c; }
NVN(nvnEventGetValue) { RET(*(uint32_t *)(uintptr_t)event_addr(A(0))); }
NVN(nvnEventSignal) { *(uint32_t *)(uintptr_t)event_addr(A(0)) = (uint32_t)A(2); }
NVN(nvnEventGetMemoryPool) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnEventGetMemoryOffset) { RET(G(uint64_t, A(0), 16)); }

// ================================================================== memory pools
// Builder: device@0 flags@8 storage@0x10 size@0x18
NVN(nvnMemoryPoolBuilderSetDevice) { G(uint64_t, A(0), 0) = A(1); }
NVN(nvnMemoryPoolBuilderSetDefaults) { memset(AP(0), 0, 0x20); G(uint32_t, A(0), 8) = 0x9; }
NVN(nvnMemoryPoolBuilderSetFlags) { G(uint32_t, A(0), 8) = (uint32_t)A(1); }
NVN(nvnMemoryPoolBuilderSetStorage) { G(uint64_t, A(0), 0x10) = A(1); G(uint64_t, A(0), 0x18) = A(2); }
NVN(nvnMemoryPoolBuilderGetDevice) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnMemoryPoolBuilderGetFlags) { RET(G(uint32_t, A(0), 8)); }
NVN(nvnMemoryPoolBuilderGetMemory) { RET(G(uint64_t, A(0), 0x10)); }
NVN(nvnMemoryPoolBuilderGetSize) { RET(G(uint64_t, A(0), 0x18)); }

// (test) LARECOMP_LOG_POOLS=1: each pool made / finalized (where the game's pools sit in the heap: exec.c gmem_want)
static bool pool_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_LOG_POOLS") != NULL;
    return on;
}

NVN(nvnMemoryPoolInitialize) {
    NvnPool *p = calloc(1, sizeof *p);
    p->storage = G(uint64_t, A(1), 0x10);
    p->size = G(uint64_t, A(1), 0x18);
    p->flags = G(uint32_t, A(1), 8);
    backend_pool_created(p->storage, p->size, p->flags);
    if (pool_log()) LOG("[pool] init %llx +%llx flags %x\n", (unsigned long long)p->storage, (unsigned long long)p->size, p->flags);
    nvn_live_add(p);
    SET_HOST(A(0), p);
    RET(1);
}
NVN(nvnMemoryPoolFinalize) {
    NvnPool *p = HOST(NvnPool, A(0));
    if (pool_log() || getenv("LARECOMP_LOG_POOL_FINALIZE"))
        LOG("[pool] finalize guest %llx (%llx +%llx) from %llx\n", (unsigned long long)A(0), p ? (unsigned long long)p->storage : 0,
            p ? (unsigned long long)p->size : 0, (unsigned long long)(g_guest.a32 ? c->r[14] : c->x[30]));
    if (nvn_live_take(p, "memory pool", A(0))) {
        if (pool_log()) LOG("[pool] finalize %llx +%llx\n", (unsigned long long)p->storage, (unsigned long long)p->size);
        backend_pool_finalized(p->storage, p->size, p->flags);
        free(p->pages);
        free(p->cmd_shadow);  // (as the pool's own memory: the game is done with its lists)
        // The record itself stays, emptied (a few dozen bytes a pool): a texture made in it may still point at it
        // (a 32-bit game's textures are shared, never freed: texture_shared) - freed, its flags and page table were
        // whatever came to be there
        p->pages = NULL, p->cmd_shadow = NULL, p->flags &= ~(uint32_t)NVN_POOL_VIRTUAL;
    }
    SET_HOST(A(0), 0);
}
NVN(nvnMemoryPoolSetDebugLabel) { (void)c; }
NVN(nvnMemoryPoolMap) { RET(HOST(NvnPool, A(0))->storage); }
NVN(nvnMemoryPoolGetBufferAddress) { RET(HOST(NvnPool, A(0))->storage); }  // GPU address == CPU address
NVN(nvnMemoryPoolGetSize) { RET(HOST(NvnPool, A(0))->size); }
NVN(nvnMemoryPoolGetFlags) { RET(HOST(NvnPool, A(0))->flags); }
NVN(nvnMemoryPoolFlushMappedRange) {
    NvnPool *p = HOST(NvnPool, A(0));
    backend_pool_written(p->storage + A(1), A(2));
}
NVN(nvnMemoryPoolInvalidateMappedRange) { (void)c; }
// MapVirtual(virtual pool, count, requests): {physical pool*, physical offset, virtual offset, size, storage class}.
// Sparse textures (the lighting volumes) live in virtual pools; the uploader reads them through the page table.
NVN(nvnMemoryPoolMapVirtual) {
    NvnPool *v = HOST(NvnPool, A(0));
    uint64_t npages = (v->size + NVN_SPARSE_PAGE - 1) / NVN_SPARSE_PAGE;
    if (!v->pages) v->pages = calloc(npages ? npages : 1, sizeof *v->pages);
    static int log = -1;
    if (log < 0) log = getenv("LARECOMP_LOG_SPARSE") != NULL;
    for (int i = 0; i < (int)A(1); i++) {
        uint64_t r = A(2) + (uint64_t)i * 0x28;
        uint64_t phys = gptr_at(r), poff = G(uint64_t, r, 8), voff = G(uint64_t, r, 0x10), size = G(uint64_t, r, 0x18);
        NvnPool *pp = phys ? HOST(NvnPool, phys) : NULL;
        extern uint64_t vk_frame_counter(void);
        if (log) LOG("[sparse] f%llu pool %p map %llx+%llx <- %p+%llx\n", (unsigned long long)vk_frame_counter(), (void *)v, (unsigned long long)voff,
                     (unsigned long long)size, (void *)pp, (unsigned long long)poff);
        for (uint64_t o = 0; o < size; o += NVN_SPARSE_PAGE) {
            uint64_t pg = (voff + o) / NVN_SPARSE_PAGE;
            if (pg < npages) v->pages[pg] = pp && pp->storage ? pp->storage + poff + o : 0;
        }
    }
    v->map_gen++;
    RET(1);
}

// ================================================================== buffers
// Builder: device@0 pool@8 offset@0x10 size@0x18. Buffer: address@0 pool@8 offset@0x10 size@0x18 id@0x20
NVN(nvnBufferBuilderSetDevice) { G(uint64_t, A(0), 0) = A(1); }
NVN(nvnBufferBuilderSetDefaults) { memset(AP(0) + 8, 0, 0x18); }
NVN(nvnBufferBuilderSetStorage) {
    G(uint64_t, A(0), 8) = A(1); G(uint64_t, A(0), 0x10) = A(2); G(uint64_t, A(0), 0x18) = A(3);
}
NVN(nvnBufferBuilderGetDevice) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnBufferBuilderGetMemoryPool) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnBufferBuilderGetMemoryOffset) { RET(G(uint64_t, A(0), 0x10)); }
NVN(nvnBufferBuilderGetSize) { RET(G(uint64_t, A(0), 0x18)); }
NVN(nvnBufferInitialize) {
    uint64_t pool = G(uint64_t, A(1), 8), off = G(uint64_t, A(1), 0x10);
    if (!pool || !HOST(NvnPool, pool)) {  // (a pool finalized, or none: the game gets no buffer)
        static int nlog;
        if (nlog++ < 8)
            LOG("[nvn] BufferInitialize %llx: no memory pool (builder pool %llx offset %llx size %llx) from %llx\n",
                (unsigned long long)A(0), (unsigned long long)pool, (unsigned long long)off,
                (unsigned long long)G(uint64_t, A(1), 0x18), (unsigned long long)(g_guest.a32 ? c->r[14] : c->x[30]));
        if (g_guest.a32 && nlog <= 2) {  // (the code addresses on the stack: who asked)
            char line[1024];
            int n = 0;
            for (uint32_t o = 0; o < 0x200 && n < 900; o += 4) {
                uint32_t w = *(uint32_t *)g2h(c->r[13] + o);
                if (w >= 0x200000 && w < 0x2200000 + 0xb58000) n += snprintf(line + n, sizeof line - n, " sp+%x:%x", o, w);
            }
            LOG("[nvn]   stack code addresses:%s\n", line);
            extern void debug_peek32(void);
            debug_peek32();
        }
        memset(AP(0), 0, 0x28);
        RET(0);
        return;
    }
    G(uint64_t, A(0), 0) = HOST(NvnPool, pool)->storage + off;
    G(uint64_t, A(0), 8) = pool;
    G(uint64_t, A(0), 0x10) = off;
    G(uint64_t, A(0), 0x18) = G(uint64_t, A(1), 0x18);
    G(uint64_t, A(0), 0x20) = next_debug_id++;
    RET(1);
}
NVN(nvnBufferFinalize) { (void)c; }
NVN(nvnBufferSetDebugLabel) { (void)c; }
NVN(nvnBufferMap) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnBufferGetAddress) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnBufferGetMemoryPool) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnBufferGetMemoryOffset) { RET(G(uint64_t, A(0), 0x10)); }
NVN(nvnBufferGetSize) { RET(G(uint64_t, A(0), 0x18)); }
NVN(nvnBufferGetDebugID) { RET(G(uint64_t, A(0), 0x20)); }
NVN(nvnBufferFlushMappedRange) { backend_pool_written(G(uint64_t, A(0), 0) + A(1), A(2)); }
NVN(nvnBufferInvalidateMappedRange) { (void)c; }

// ================================================================== textures
// TextureBuilder: device@0 flags@8 target@0xC width@0x10 height@0x14 depth@0x18 levels@0x1C
//   format@0x20 samples@0x24 swizzle@0x28 dsmode@0x2C stride@0x30 pool@0x38 offset@0x40
//   packaged@0x48 layout@0x50 glname@0x58 layout_set@0x5C
#define TB(T, off) G(T, A(0), off)
NVN(nvnTextureBuilderSetDevice) { TB(uint64_t, 0) = A(1); }
NVN(nvnTextureBuilderSetDefaults) {
    memset(AP(0) + 8, 0, 0x58);
    TB(uint32_t, 0xC) = 1;  // 2D
    TB(uint32_t, 0x10) = TB(uint32_t, 0x14) = TB(uint32_t, 0x18) = 1;
    TB(uint32_t, 0x1C) = 1;
    TB(uint8_t, 0x28) = 2; TB(uint8_t, 0x29) = 3; TB(uint8_t, 0x2A) = 4; TB(uint8_t, 0x2B) = 5;
}
NVN(nvnTextureBuilderSetFlags) { TB(uint32_t, 8) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetTarget) { TB(uint32_t, 0xC) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetWidth) { TB(uint32_t, 0x10) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetHeight) { TB(uint32_t, 0x14) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetDepth) { TB(uint32_t, 0x18) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetSize1D) { TB(uint32_t, 0x10) = (uint32_t)A(1); TB(uint32_t, 0x14) = 1; TB(uint32_t, 0x18) = 1; }
NVN(nvnTextureBuilderSetSize2D) { TB(uint32_t, 0x10) = (uint32_t)A(1); TB(uint32_t, 0x14) = (uint32_t)A(2); TB(uint32_t, 0x18) = 1; }
NVN(nvnTextureBuilderSetSize3D) {
    TB(uint32_t, 0x10) = (uint32_t)A(1); TB(uint32_t, 0x14) = (uint32_t)A(2); TB(uint32_t, 0x18) = (uint32_t)A(3);
}
NVN(nvnTextureBuilderSetLevels) { TB(uint32_t, 0x1C) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetFormat) { TB(uint32_t, 0x20) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetSamples) { TB(uint32_t, 0x24) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetSwizzle) {
    TB(uint8_t, 0x28) = (uint8_t)A(1); TB(uint8_t, 0x29) = (uint8_t)A(2);
    TB(uint8_t, 0x2A) = (uint8_t)A(3); TB(uint8_t, 0x2B) = (uint8_t)A(4);
}
NVN(nvnTextureBuilderSetDepthStencilMode) { TB(uint32_t, 0x2C) = (uint32_t)A(1); }
NVN(nvnTextureBuilderSetStride) { TB(uint64_t, 0x30) = A(1); }
NVN(nvnTextureBuilderSetStorage) { TB(uint64_t, 0x38) = A(1); TB(uint64_t, 0x40) = A(2); }
NVN(nvnTextureBuilderSetPackagedTextureData) { TB(uint64_t, 0x48) = A(1); }
NVN(nvnTextureBuilderSetPackagedTextureLayout) {
    TB(uint64_t, 0x50) = A(1) ? *(uint64_t *)AP(1) : 0;
    TB(uint32_t, 0x5C) = A(1) != 0;  // (a layout of all zeroes is block height 1 GOB, not "no layout")
}
NVN(nvnTextureBuilderSetGLTextureName) { TB(uint32_t, 0x58) = (uint32_t)A(1); }
NVN(nvnTextureBuilderGetDevice) { RET(TB(uint64_t, 0)); }
NVN(nvnTextureBuilderGetFlags) { RET(TB(uint32_t, 8)); }
NVN(nvnTextureBuilderGetTarget) { RET(TB(uint32_t, 0xC)); }
NVN(nvnTextureBuilderGetWidth) { RET(TB(uint32_t, 0x10)); }
NVN(nvnTextureBuilderGetHeight) { RET(TB(uint32_t, 0x14)); }
NVN(nvnTextureBuilderGetDepth) { RET(TB(uint32_t, 0x18)); }
NVN(nvnTextureBuilderGetLevels) { RET(TB(uint32_t, 0x1C)); }
NVN(nvnTextureBuilderGetFormat) { RET(TB(uint32_t, 0x20)); }
NVN(nvnTextureBuilderGetSamples) { RET(TB(uint32_t, 0x24)); }
NVN(nvnTextureBuilderGetSwizzle) {
    for (int i = 0; i < 4; i++) *(uint32_t *)AP(1 + i) = TB(uint8_t, 0x28 + i);
}
NVN(nvnTextureBuilderGetDepthStencilMode) { RET(TB(uint32_t, 0x2C)); }
NVN(nvnTextureBuilderGetStride) { RET(TB(uint64_t, 0x30)); }
NVN(nvnTextureBuilderGetMemoryPool) { RET(TB(uint64_t, 0x38)); }
NVN(nvnTextureBuilderGetMemoryOffset) { RET(TB(uint64_t, 0x40)); }
NVN(nvnTextureBuilderGetPackagedTextureData) { RET(TB(uint64_t, 0x48)); }
NVN(nvnTextureBuilderGetPackagedTextureLayout) { RET(0); }
NVN(nvnTextureBuilderGetGLTextureName) { RET(TB(uint32_t, 0x58)); }
NVN(nvnTextureBuilderGetSparseTileLayout) { RET(0); }
NVN(nvnTextureBuilderGetZCullStorageSize) { RET(0); }
NVN(nvnTextureBuilderGetStorageClass) { RET(0); }
NVN(nvnTextureBuilderGetRawStorageClass) { RET(0); }

static bool target_is_array(uint32_t t) { return t == 3 || t == 4 || t == 6 || t == 8 || t == 9; }

static void builder_layout(uint64_t b, TexLayout *t) {
    uint32_t target = G(uint32_t, b, 0xC);
    t->fmt = nvn_format_info(G(uint32_t, b, 0x20));
    t->width = G(uint32_t, b, 0x10);
    t->height = target == 0 || target == 3 ? 1 : G(uint32_t, b, 0x14);
    if (target == 3) {  // 1D array: height is the layer count
        t->layers = G(uint32_t, b, 0x14);
    }
    t->depth = target == 2 ? G(uint32_t, b, 0x18) : 1;
    if (target_is_array(target) && target != 3) t->layers = G(uint32_t, b, 0x18);
    if (target == 8) t->layers = 6;
    if (!t->layers) t->layers = 1;
    t->levels = G(uint32_t, b, 0x1C) ? G(uint32_t, b, 0x1C) : 1;
    tegra_layout_init(t);
    // Packaged textures (BNTX) were swizzled offline with their own block height and depth, which can differ
    // from the driver default: NVNpackagedTextureLayout's first byte (tegra_layout_apply_packaged).
    // (A layout of 0 means 1 GOB: the HUD's 36x36 BC7 button glyphs. Taken as "none", they got the default 2 GOBs
    // and showed as fragments.)
    uint64_t pl = G(uint64_t, b, 0x50);
    bool packaged = G(uint32_t, b, 0x5C) != 0;
    if (packaged) tegra_layout_apply_packaged(t, pl);
    if (packaged && getenv("LARECOMP_LOG_PACKAGED")) {
        static int n;
        if (n++ < 4000) LOG("[nvn] packaged layout %016llx fmt %#x %ux%u lv %u -> default bh %u\n", pl, G(uint32_t, b, 0x20), t->width, t->height, t->levels, t->block_height_log2);
    }
    if (!packaged && getenv("LARECOMP_LOG_BH")) {  // (debug) default block heights: size, format, flags
        static int n;
        uint32_t hb = (t->height + t->fmt->bh - 1) / t->fmt->bh;
        if (n++ < 4000) LOG("[nvn] layout fmt %#x %ux%u (%u rows) target %u flags %#x lv %u -> bh %u\n", G(uint32_t, b, 0x20),
                            t->width, t->height, hb, target, G(uint32_t, b, 8), t->levels, t->block_height_log2);
    }
}

static bool is_linear(uint64_t b) { return (G(uint32_t, b, 8) & 0x10) || G(uint32_t, b, 0xC) == 10; }

static uint64_t builder_storage_size(uint64_t b) {
    if (G(uint32_t, b, 0xC) == 10) {  // buffer texture
        return (uint64_t)G(uint32_t, b, 0x10) * nvn_format_info(G(uint32_t, b, 0x20))->bpb;
    }
    if (is_linear(b)) return G(uint64_t, b, 0x30) * G(uint32_t, b, 0x14);
    TexLayout t = {0};
    builder_layout(b, &t);
    return tegra_total_size(&t);
}
NVN(nvnTextureBuilderGetStorageSize) { RET(builder_storage_size(A(0))); }
NVN(nvnTextureBuilderGetStorageAlignment) { RET(is_linear(A(0)) ? 32 : 512); }

static NvnTexture *texture_from_builder(uint64_t b) {
    NvnTexture *t = calloc(1, sizeof *t);
    t->target = G(uint32_t, b, 0xC);
    t->flags = G(uint32_t, b, 8);
    t->width = G(uint32_t, b, 0x10);
    t->height = G(uint32_t, b, 0x14);
    t->depth = G(uint32_t, b, 0x18);
    t->levels = G(uint32_t, b, 0x1C) ? G(uint32_t, b, 0x1C) : 1;
    t->format = G(uint32_t, b, 0x20);
    t->samples = G(uint32_t, b, 0x24);
    memcpy(t->swizzle, (void *)(uintptr_t)(b + 0x28), 4);
    t->ds_mode = G(uint32_t, b, 0x2C);
    t->stride = G(uint64_t, b, 0x30);
    uint64_t pool = G(uint64_t, b, 0x38);
    t->pool = pool ? HOST(NvnPool, pool) : NULL;
    t->pool_offset = G(uint64_t, b, 0x40);
    t->addr = t->pool ? t->pool->storage + t->pool_offset : 0;
    builder_layout(b, &t->layout);
    if (t->target == 2 && t->pool && (t->pool->flags & NVN_POOL_VIRTUAL)) tegra_layout_sparse_3d(&t->layout);
    if (t->pool && (t->pool->flags & NVN_POOL_VIRTUAL) && getenv("LARECOMP_LOG_SPARSE"))
        LOG("[sparse] texture target %u %ux%ux%u fmt %#x flags %#x levels %u at %llx\n", t->target, t->width, t->height,
            t->depth, t->format, t->flags, t->levels, (unsigned long long)t->pool_offset);
    t->debug_id = next_debug_id++;
    return t;
}

// A 32-bit game's textures are shared by what they're made of (the builder's fields, its pool as the storage address):
// an NVNtexture is plain data on the Switch, and Pikmin 3 Deluxe copies one and finalizes the original while the copy
// is used on - over a thousand a second, made and finalized again each frame. One host texture per kind, never freed:
// a copy's pointer stays good, and the number of them stays that of the different textures.
typedef struct { uint8_t key[0x58]; NvnTexture *t; } TexShare;
static TexShare *g_tshare;
static size_t g_tshare_cap, g_tshare_n;
static pthread_mutex_t g_tshare_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t tshare_hash(const uint8_t *k) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 0x58; i++) h = (h ^ k[i]) * 0x100000001b3ull;
    return h;
}
static NvnTexture *texture_shared(uint64_t b) {
    uint8_t key[0x58];
    memcpy(key, (const void *)(uintptr_t)(b + 8), sizeof key);
    uint64_t pool = G(uint64_t, b, 0x38), storage = pool && HOST(NvnPool, pool) ? HOST(NvnPool, pool)->storage : 0;
    memcpy(key + 0x30, &storage, 8);  // (builder +0x38: the pool, as the memory it stands for)
    pthread_mutex_lock(&g_tshare_lock);
    if ((g_tshare_n + 1) * 2 > g_tshare_cap) {
        size_t old = g_tshare_cap;
        TexShare *o = g_tshare;
        g_tshare_cap = old ? old * 2 : 4096;
        g_tshare = calloc(g_tshare_cap, sizeof *g_tshare);
        for (size_t i = 0; i < old; i++)
            if (o[i].t) {
                size_t j = tshare_hash(o[i].key) & (g_tshare_cap - 1);
                while (g_tshare[j].t) j = (j + 1) & (g_tshare_cap - 1);
                g_tshare[j] = o[i];
            }
        free(o);
    }
    size_t j = tshare_hash(key) & (g_tshare_cap - 1);
    while (g_tshare[j].t && memcmp(g_tshare[j].key, key, sizeof key)) j = (j + 1) & (g_tshare_cap - 1);
    NvnTexture *t = g_tshare[j].t;
    if (!t) {
        t = texture_from_builder(b);
        nvn_live_add(t);
        memcpy(g_tshare[j].key, key, sizeof key);
        g_tshare[j].t = t;
        if (++g_tshare_n % 1000 == 0) LOG("[nvn] %zu different textures\n", g_tshare_n);
    } else if (pool && HOST(NvnPool, pool)) {
        // (the same memory under a new pool: the game finalized the one the texture was made in and made another
        // there - the texture goes with the new one; the old one's page table and flags were read after it was freed,
        // crashing the Formidable Oak's first frames)
        t->pool = HOST(NvnPool, pool);
    }
    pthread_mutex_unlock(&g_tshare_lock);
    return t;
}
RT_ON_RESET(tshare_reset) { free(g_tshare); g_tshare = NULL; g_tshare_cap = g_tshare_n = 0; }

NVN(nvnTextureInitialize) {
    static int share = -1;  // (test) LARECOMP_TEX32_SHARE=0: a texture of its own each time, never freed
    if (share < 0) share = !getenv("LARECOMP_TEX32_SHARE") || atoi(getenv("LARECOMP_TEX32_SHARE")) != 0;
    if (g_guest.a32 && !share) {
        NvnTexture *t = texture_from_builder(A(1));
        nvn_live_add(t);
        SET_HOST(A(0), t);
        RET(1);
        return;
    }
    if (g_guest.a32) {
        SET_HOST(A(0), texture_shared(A(1)));
        RET(1);
        return;
    }
    NvnTexture *t = texture_from_builder(A(1));
    if (t->flags & 2)
        LOG("[nvn] video texture %p: %ux%u fmt %#x flags %#x target %u addr %llx stride %llu\n", t, t->width, t->height,
            t->format, t->flags, t->target, t->addr, t->stride);
    nvn_live_add(t);
    SET_HOST(A(0), t);
    RET(1);
}
extern NvnDescPool *g_texture_pools[64];
// The texture pool entries that still name t: emptied (a draw finding the slot sees no texture, not freed memory)
static void texture_unregister(NvnTexture *t) {
    if (t->nreg <= 4) {
        for (int i = 0; i < t->nreg; i++) {
            NvnTexEntry *e = &((NvnTexEntry *)t->reg_pool[i]->entries)[t->reg_id[i]];
            if (e->tex == t) e->tex = NULL;
        }
        return;
    }
    for (int p = 0; p < 64; p++) {
        NvnDescPool *d = g_texture_pools[p];
        for (int i = 0; d && i < d->count; i++)
            if (((NvnTexEntry *)d->entries)[i].tex == t) ((NvnTexEntry *)d->entries)[i].tex = NULL;
    }
}
NVN(nvnTextureFinalize) {
    NvnTexture *t = HOST(NvnTexture, A(0));
    if (g_guest.a32) {  // (shared: texture_shared)
        SET_HOST(A(0), 0);
        return;
    }
    if (t && nvn_live_take(t, "texture", A(0))) { texture_unregister(t); backend_texture_destroyed(t); free(t); }
    SET_HOST(A(0), 0);
}
NVN(nvnTextureSetDebugLabel) {
    NvnTexture *t = HOST(NvnTexture, A(0));
    if (t && A(1)) strncpy(t->label, (const char *)AP(1), sizeof t->label - 1);
}
#define TEX HOST(NvnTexture, A(0))
NVN(nvnTextureGetFlags) { RET(TEX->flags); }
NVN(nvnTextureGetTarget) { RET(TEX->target); }
NVN(nvnTextureGetWidth) { RET(TEX->width); }
NVN(nvnTextureGetHeight) { RET(TEX->height); }
NVN(nvnTextureGetDepth) { RET(TEX->depth); }
NVN(nvnTextureGetLevels) { RET(TEX->levels); }
NVN(nvnTextureGetFormat) { RET(TEX->format); }
NVN(nvnTextureGetSamples) { RET(TEX->samples); }
NVN(nvnTextureGetSwizzle) { for (int i = 0; i < 4; i++) *(uint32_t *)AP(1 + i) = TEX->swizzle[i]; }
NVN(nvnTextureGetDepthStencilMode) { RET(TEX->ds_mode); }
NVN(nvnTextureGetStride) { RET(TEX->stride); }
NVN(nvnTextureGetTextureAddress) { RET(TEX->addr); }
NVN(nvnTextureGetMemoryPool) { RET(0); }
NVN(nvnTextureGetMemoryOffset) { RET(TEX->pool_offset); }
NVN(nvnTextureGetStorageSize) { RET(tegra_total_size(&TEX->layout)); }
NVN(nvnTextureGetDebugID) { RET(TEX->debug_id); }
NVN(nvnTextureGetViewOffset) { RET(0); }
NVN(nvnTextureGetStorageClass) { RET(0); }
NVN(nvnTextureGetRawStorageClass) { RET(0); }
NVN(nvnTextureGetSparseTileLayout) { RET(0); }
NVN(nvnTextureGetZCullStorageSize) { RET(0); }
// Two texture objects describing the same texture. Comparing the objects' addresses said a copy
// was another texture: a game keeping a copy of each texture it registers in a descriptor pool, and registering it
// again only when it differs, freed and re-took a descriptor each time.
static bool texture_same(const NvnTexture *a, const NvnTexture *b) {
    return !memcmp(&a->layout, &b->layout, sizeof a->layout) && a->target == b->target && a->format == b->format &&
           a->flags == b->flags && a->width == b->width && a->height == b->height && a->depth == b->depth &&
           a->levels == b->levels && a->samples == b->samples && a->ds_mode == b->ds_mode &&
           !memcmp(a->swizzle, b->swizzle, 4) && a->stride == b->stride && a->addr == b->addr && a->pool == b->pool &&
           a->pool_offset == b->pool_offset;
}
NVN(nvnTextureCompare) {
    const NvnTexture *a = HOST(NvnTexture, A(0)), *b = HOST(NvnTexture, A(1));
    RET(A(0) == A(1) || a == b || (a && b && texture_same(a, b)));
}
NVN(nvnTextureFlushTexels) { (void)c; }
NVN(nvnTextureInvalidateTexels) { (void)c; }

// Texture views (our layout of the 0x28-byte guest struct)
#define TV(T, off) G(T, A(0), off)
NVN(nvnTextureViewSetDefaults) { memset(AP(0), 0, 0x28); }
NVN(nvnTextureViewSetLevels) { TV(uint32_t, 0) |= 1; TV(uint16_t, 4) = (uint16_t)A(1); TV(uint16_t, 6) = (uint16_t)A(2); }
NVN(nvnTextureViewSetLayers) { TV(uint32_t, 0) |= 2; TV(uint16_t, 8) = (uint16_t)A(1); TV(uint16_t, 10) = (uint16_t)A(2); }
NVN(nvnTextureViewSetFormat) { TV(uint32_t, 0) |= 4; TV(uint32_t, 12) = (uint32_t)A(1); }
NVN(nvnTextureViewSetSwizzle) {
    NvnTextureView *v = AP(0);
    v->setmask |= 8;
    v->swizzle[0] = (uint8_t)A(1); v->swizzle[1] = (uint8_t)A(2); v->swizzle[2] = (uint8_t)A(3); v->swizzle[3] = (uint8_t)A(4);
}
NVN(nvnTextureViewSetDepthStencilMode) { NvnTextureView *v = AP(0); v->setmask |= 16; v->ds_mode = (uint32_t)A(1); }
NVN(nvnTextureViewSetTarget) { NvnTextureView *v = AP(0); v->setmask |= 32; v->target = (uint32_t)A(1); }
NVN(nvnTextureViewGetLevels) { *(int32_t *)AP(1) = TV(uint16_t, 4); *(int32_t *)AP(2) = TV(uint16_t, 6); RET(TV(uint32_t, 0) & 1); }
NVN(nvnTextureViewGetLayers) { *(int32_t *)AP(1) = TV(uint16_t, 8); *(int32_t *)AP(2) = TV(uint16_t, 10); RET(!!(TV(uint32_t, 0) & 2)); }
NVN(nvnTextureViewGetFormat) { *(uint32_t *)AP(1) = TV(uint32_t, 12); RET(!!(TV(uint32_t, 0) & 4)); }
NVN(nvnTextureViewGetSwizzle) { NvnTextureView *v = AP(0); for (int i = 0; i < 4; i++) *(uint32_t *)AP(1 + i) = v->swizzle[i]; RET(!!(v->setmask & 8)); }
NVN(nvnTextureViewGetDepthStencilMode) { NvnTextureView *v = AP(0); *(uint32_t *)AP(1) = v->ds_mode; RET(!!(v->setmask & 16)); }
NVN(nvnTextureViewGetTarget) { NvnTextureView *v = AP(0); *(uint32_t *)AP(1) = v->target; RET(!!(v->setmask & 32)); }
NVN(nvnTextureViewCompare) { RET(memcmp(AP(0), AP(1), 0x1C) == 0); }

NVN(nvnTextureWriteTexels) {
    // (texture, view, region, data) -- linear data into block-linear storage
    NvnTexture *t = HOST(NvnTexture, A(0));
    const int32_t *r = AP(2);  // xoffset, yoffset, zoffset, width, height, depth
    LevelLayout l = tegra_level(&t->layout, 0);
    if (r && r[0] == 0 && r[1] == 0 && (uint32_t)r[3] == t->width && (uint32_t)r[4] == t->height) {
        tegra_swizzle(AP(3), (uint8_t *)(uintptr_t)t->addr + l.offset, l.wb, l.hb, r[5] > 0 ? (uint32_t)r[5] : 1,
                      t->layout.fmt->bpb, l.block_height_log2, l.block_depth_log2);
        backend_pool_written(t->addr, tegra_total_size(&t->layout));
    } else {
        LOG("[nvn] partial WriteTexels not implemented\n");
    }
}
NVN(nvnTextureWriteTexelsStrided) { LOG("[nvn] WriteTexelsStrided not implemented\n"); (void)c; }
NVN(nvnTextureReadTexels) { LOG("[nvn] ReadTexels not implemented\n"); (void)c; }
NVN(nvnTextureReadTexelsStrided) { (void)c; }

// ================================================================== samplers
// SamplerBuilder: our state lives in the guest's NVNsamplerBuilder, which is 64 bytes in NVN 55 (Metroid Prime
// Remastered keeps one on the stack right below its saved frame pointer): packed, the enums as bytes (all < 256)
typedef struct {
    uint64_t device;
    uint8_t min_filter, mag_filter, wrap[3], compare_mode, compare_func, reduction;
    float lod_min, lod_max, lod_bias, max_aniso;
    float border[4];
} SamplerBuilder;
_Static_assert(sizeof(SamplerBuilder) <= 64, "NVNsamplerBuilder is 64 bytes");
#define SB ((SamplerBuilder *)AP(0))

static void sampler_desc(const SamplerBuilder *b, NvnSamplerDesc *d) {
    memset(d, 0, sizeof *d);
    d->min_filter = b->min_filter, d->mag_filter = b->mag_filter;
    for (int i = 0; i < 3; i++) d->wrap[i] = b->wrap[i];
    d->compare_mode = b->compare_mode, d->compare_func = b->compare_func, d->reduction = b->reduction;
    d->lod_min = b->lod_min, d->lod_max = b->lod_max, d->lod_bias = b->lod_bias, d->max_aniso = b->max_aniso;
    memcpy(d->border, b->border, 16);
}

NVN(nvnSamplerBuilderSetDevice) { SB->device = A(1); }
NVN(nvnSamplerBuilderSetDefaults) {
    SamplerBuilder *b = SB;
    uint64_t dev = b->device;
    memset(b, 0, sizeof *b);
    b->device = dev;
    b->wrap[0] = b->wrap[1] = b->wrap[2] = 1;  // REPEAT
    b->lod_min = 0; b->lod_max = 1000.0f; b->max_aniso = 1.0f;
    b->compare_func = 4;
}
NVN(nvnSamplerBuilderSetMinMagFilter) { SB->min_filter = (uint8_t)A(1); SB->mag_filter = (uint8_t)A(2); }
NVN(nvnSamplerBuilderSetWrapMode) { SB->wrap[0] = (uint8_t)A(1); SB->wrap[1] = (uint8_t)A(2); SB->wrap[2] = (uint8_t)A(3); }
NVN(nvnSamplerBuilderSetLodClamp) { SB->lod_min = AF(0); SB->lod_max = AF(1); }
NVN(nvnSamplerBuilderSetLodBias) { SB->lod_bias = AF(0); }
NVN(nvnSamplerBuilderSetCompare) { SB->compare_mode = (uint8_t)A(1); SB->compare_func = (uint8_t)A(2); }
NVN(nvnSamplerBuilderSetBorderColor) { memcpy(SB->border, AP(1), 16); }
NVN(nvnSamplerBuilderSetBorderColori) { memcpy(SB->border, AP(1), 16); }
NVN(nvnSamplerBuilderSetBorderColorui) { memcpy(SB->border, AP(1), 16); }
NVN(nvnSamplerBuilderSetMaxAnisotropy) { SB->max_aniso = AF(0); }
NVN(nvnSamplerBuilderSetReductionFilter) { SB->reduction = (uint8_t)A(1); }
NVN(nvnSamplerBuilderSetLodSnap) { (void)c; }
NVN(nvnSamplerBuilderGetDevice) { RET(SB->device); }
NVN(nvnSamplerBuilderGetMinMagFilter) { *(uint32_t *)AP(1) = SB->min_filter; *(uint32_t *)AP(2) = SB->mag_filter; }
NVN(nvnSamplerBuilderGetWrapMode) { for (int i = 0; i < 3; i++) *(uint32_t *)AP(1 + i) = SB->wrap[i]; }
NVN(nvnSamplerBuilderGetLodClamp) { *(float *)AP(1) = SB->lod_min; *(float *)AP(2) = SB->lod_max; }
NVN(nvnSamplerBuilderGetLodBias) { RETF(SB->lod_bias); }
NVN(nvnSamplerBuilderGetCompare) { *(uint32_t *)AP(1) = SB->compare_mode; *(uint32_t *)AP(2) = SB->compare_func; }
NVN(nvnSamplerBuilderGetBorderColor) { memcpy(AP(1), SB->border, 16); }
NVN(nvnSamplerBuilderGetBorderColori) { memcpy(AP(1), SB->border, 16); }
NVN(nvnSamplerBuilderGetBorderColorui) { memcpy(AP(1), SB->border, 16); }
NVN(nvnSamplerBuilderGetMaxAnisotropy) { RETF(SB->max_aniso); }
NVN(nvnSamplerBuilderGetReductionFilter) { RET(SB->reduction); }
NVN(nvnSamplerBuilderGetLodSnap) { RETF(0); }

// The live samplers' descriptions. nvnSamplerCompare is handed sampler builders too: Pikmin 3 Deluxe fills one in and
// compares it with the samplers it has, to reuse an equal one (on the Switch both hold the same packed state) - a
// builder's own first bytes (its device, or the stack's leftovers) are no pointer to a description, and read as one
// they crashed loading the Formidable Oak. A pointer not in this set is a builder.
static pthread_mutex_t smp_lock = PTHREAD_MUTEX_INITIALIZER;
static uintptr_t *smp_set;  // (open addressing; 0 empty, 1 removed)
static size_t smp_cap, smp_used;
static size_t smp_slot(uintptr_t p, size_t cap) { return (size_t)((p >> 4) * 0x9E3779B97F4A7C15ull) & (cap - 1); }
static void smp_put(uintptr_t p) {
    pthread_mutex_lock(&smp_lock);
    if ((smp_used + 1) * 2 > smp_cap) {  // (grown, the removed slots dropped)
        size_t cap = smp_cap ? smp_cap * 2 : 1024;
        uintptr_t *t = calloc(cap, sizeof *t);
        smp_used = 0;
        for (size_t i = 0; i < smp_cap; i++)
            if (smp_set[i] > 1) {
                size_t k = smp_slot(smp_set[i], cap);
                while (t[k]) k = (k + 1) & (cap - 1);
                t[k] = smp_set[i], smp_used++;
            }
        free(smp_set), smp_set = t, smp_cap = cap;
    }
    size_t k = smp_slot(p, smp_cap);
    while (smp_set[k] > 1) k = (k + 1) & (smp_cap - 1);
    if (!smp_set[k]) smp_used++;
    smp_set[k] = p;
    pthread_mutex_unlock(&smp_lock);
}
static bool smp_has_locked(uintptr_t p, size_t *at) {
    if (!smp_cap || p <= 1) return false;
    for (size_t k = smp_slot(p, smp_cap), n = 0; smp_set[k] && n < smp_cap; k = (k + 1) & (smp_cap - 1), n++)
        if (smp_set[k] == p) { if (at) *at = k; return true; }
    return false;
}
// A sampler's description, or a builder's made into one (in *tmp)
static const NvnSamplerDesc *smp_or_builder(uint64_t guest, NvnSamplerDesc *tmp) {
    uintptr_t p = (uintptr_t)*(const uint64_t *)(uintptr_t)guest;
    pthread_mutex_lock(&smp_lock);
    bool live = smp_has_locked(p, NULL);
    pthread_mutex_unlock(&smp_lock);
    if (live) return (const NvnSamplerDesc *)p;
    static int said;
    if (said++ < 3) LOG("[nvn] nvnSamplerCompare given a sampler builder (%#llx): compared by its settings\n", (unsigned long long)guest);
    sampler_desc((const SamplerBuilder *)(uintptr_t)guest, tmp);
    return tmp;
}

// A sampler's description, one for each distinct one and never freed: a sampler object only points to it. On the Switch
// an NVNsampler is plain data, and Pikmin 3 Deluxe copies them: two of its sampler objects were seen pointing to one
// description. With each object owning a description freed at its finalize, a copy whose original was finalized pointed
// to freed memory that the next sampler made (on any of the game's three threads) was given - and was registered with
// that one's settings.
// The depth of field's blurred picture then came with the circle of confusion's sampler (no mipmaps) on a frame now
// and then: the near and far blur went off for that frame (Distant Tundra, about one frame in ten; more at 5120x2160).
// Pikmin 3 Deluxe has a few hundred distinct samplers.
#define SAMPLER_DESC_BYTES offsetof(NvnSamplerDesc, backend)
static pthread_mutex_t smp_intern_lock = PTHREAD_MUTEX_INITIALIZER;
static NvnSamplerDesc **smp_intern_tab;
static size_t smp_intern_cap, smp_intern_n;
static uint64_t smp_desc_hash(const NvnSamplerDesc *d) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < SAMPLER_DESC_BYTES; i++) h = (h ^ ((const uint8_t *)d)[i]) * 0x100000001B3ull;
    return h;
}
static NvnSamplerDesc *smp_intern(const NvnSamplerDesc *d) {
    pthread_mutex_lock(&smp_intern_lock);
    if ((smp_intern_n + 1) * 2 > smp_intern_cap) {
        size_t cap = smp_intern_cap ? smp_intern_cap * 2 : 256;
        NvnSamplerDesc **t = calloc(cap, sizeof *t);
        for (size_t i = 0; i < smp_intern_cap; i++)
            if (smp_intern_tab[i]) {
                size_t k = smp_desc_hash(smp_intern_tab[i]) & (cap - 1);
                while (t[k]) k = (k + 1) & (cap - 1);
                t[k] = smp_intern_tab[i];
            }
        free(smp_intern_tab), smp_intern_tab = t, smp_intern_cap = cap;
    }
    size_t k = smp_desc_hash(d) & (smp_intern_cap - 1);
    while (smp_intern_tab[k] && memcmp(smp_intern_tab[k], d, SAMPLER_DESC_BYTES)) k = (k + 1) & (smp_intern_cap - 1);
    NvnSamplerDesc *r = smp_intern_tab[k];
    bool made = !r;
    if (made) {
        r = calloc(1, sizeof *r);  // (zeroed: nvnSamplerCompare compares the description byte for byte)
        memcpy(r, d, SAMPLER_DESC_BYTES);
        smp_intern_tab[k] = r, smp_intern_n++;
    }
    pthread_mutex_unlock(&smp_intern_lock);
    if (made) smp_put((uintptr_t)r);  // (live for good: nvnSamplerCompare tells samplers from builders by it)
    return r;
}
NVN(nvnSamplerInitialize) {
    NvnSamplerDesc d;
    sampler_desc((const SamplerBuilder *)AP(1), &d);
    SET_HOST(A(0), smp_intern(&d));
    RET(1);
}
NVN(nvnSamplerFinalize) { SET_HOST(A(0), 0); }  // (the description stays: copies of the object may point to it)
NVN(nvnSamplerSetDebugLabel) { (void)c; }
#define SMP HOST(NvnSamplerDesc, A(0))
NVN(nvnSamplerGetMinMagFilter) { *(uint32_t *)AP(1) = SMP->min_filter; *(uint32_t *)AP(2) = SMP->mag_filter; }
NVN(nvnSamplerGetWrapMode) { for (int i = 0; i < 3; i++) *(uint32_t *)AP(1 + i) = SMP->wrap[i]; }
NVN(nvnSamplerGetLodClamp) { *(float *)AP(1) = SMP->lod_min; *(float *)AP(2) = SMP->lod_max; }
NVN(nvnSamplerGetLodBias) { RETF(SMP->lod_bias); }
NVN(nvnSamplerGetCompare) { *(uint32_t *)AP(1) = SMP->compare_mode; *(uint32_t *)AP(2) = SMP->compare_func; }
NVN(nvnSamplerGetBorderColor) { memcpy(AP(1), SMP->border, 16); }
NVN(nvnSamplerGetBorderColori) { memcpy(AP(1), SMP->border, 16); }
NVN(nvnSamplerGetBorderColorui) { memcpy(AP(1), SMP->border, 16); }
NVN(nvnSamplerGetMaxAnisotropy) { RETF(SMP->max_aniso); }
NVN(nvnSamplerGetReductionFilter) { RET(SMP->reduction); }
NVN(nvnSamplerCompare) {
    NvnSamplerDesc ta, tb;
    const NvnSamplerDesc *a = smp_or_builder(A(0), &ta), *b = smp_or_builder(A(1), &tb);
    RET(a == b || memcmp(a, b, SAMPLER_DESC_BYTES) == 0);
}
NVN(nvnSamplerGetDebugID) { RET(A(0)); }

// ================================================================== descriptor pools
NvnDescPool *g_texture_pools[64], *g_sampler_pools[64];
RT_ON_RESET(desc_pools_reset) { memset(g_texture_pools, 0, sizeof g_texture_pools); memset(g_sampler_pools, 0, sizeof g_sampler_pools); }

static NvnDescPool *desc_pool_init(uint64_t guest, uint64_t pool, uint64_t off, int count, size_t entry, NvnDescPool **reg) {
    NvnDescPool *d = calloc(1, sizeof *d);
    d->addr = HOST(NvnPool, pool)->storage + off;
    d->count = count;
    d->entries = calloc(count, entry);
    SET_HOST(guest, d);
    G(uint64_t, guest, 8) = pool;
    G(uint64_t, guest, 16) = off;
    G(uint32_t, guest, 24) = (uint32_t)count;
    for (int i = 0; i < 64; i++) if (!reg[i]) { reg[i] = d; break; }
    return d;
}

NVN(nvnTexturePoolInitialize) {
    desc_pool_init(A(0), A(1), A(2), (int)A(3), sizeof(NvnTexEntry), g_texture_pools);
    RET(1);
}
NVN(nvnTexturePoolFinalize) { (void)c; }
NVN(nvnTexturePoolSetDebugLabel) { (void)c; }
NVN(nvnTexturePoolGetMemoryPool) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnTexturePoolGetMemoryOffset) { RET(G(uint64_t, A(0), 16)); }
NVN(nvnTexturePoolGetSize) { RET(G(uint32_t, A(0), 24)); }
static void register_texture(Cpu *c) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    int id = (int)A(1);
    if (id < 0 || id >= d->count) return;
    NvnTexEntry *e = &((NvnTexEntry *)d->entries)[id];
    e->tex = HOST(NvnTexture, A(2));
    if (e->tex && !nvn_live_has(e->tex)) {  // (a texture the game didn't initialize here, or finalized: not registered)
        static int nlog;
        if (nlog++ < 20)
            LOG("[nvn] RegisterTexture %d: %llx isn't a live texture (%p; from %llx)\n", id, (unsigned long long)A(2),
                (void *)e->tex, (unsigned long long)c->x[30]);
        e->tex = NULL;
        return;
    }
    if (e->tex) {  // (nvnTextureFinalize clears the entry)
        NvnTexture *t = e->tex;
        bool known = false;
        for (int i = 0; i < t->nreg && i < 4; i++) known |= t->reg_pool[i] == d && t->reg_id[i] == id;
        if (!known) {
            if (t->nreg < 4) t->reg_pool[t->nreg] = d, t->reg_id[t->nreg] = id;
            t->nreg++;
        }
    }
    e->has_view = A(3) != 0;
    if (e->has_view) memcpy(&e->view, AP(3), sizeof e->view);
}
NVN(nvnTexturePoolRegisterTexture) { register_texture(c); }
NVN(nvnTexturePoolRegisterImage) { register_texture(c); }

NVN(nvnSamplerPoolInitialize) {
    desc_pool_init(A(0), A(1), A(2), (int)A(3), sizeof(NvnSamplerDesc), g_sampler_pools);
    RET(1);
}
NVN(nvnSamplerPoolFinalize) { (void)c; }
NVN(nvnSamplerPoolSetDebugLabel) { (void)c; }
NVN(nvnSamplerPoolGetMemoryPool) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnSamplerPoolGetMemoryOffset) { RET(G(uint64_t, A(0), 16)); }
NVN(nvnSamplerPoolGetSize) { RET(G(uint32_t, A(0), 24)); }
NVN(nvnSamplerPoolRegisterSampler) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    int id = (int)A(1);
    const NvnSamplerDesc *sd = HOST(NvnSamplerDesc, A(2));
    QLOG("register sampler pool %llx id %d (from a sampler object %llx: filter %u/%u lod %.2f..%.2f)", (unsigned long long)A(0), id,
         (unsigned long long)A(2), sd ? sd->min_filter : 0, sd ? sd->mag_filter : 0, sd ? sd->lod_min : 0.0, sd ? sd->lod_max : 0.0);
    if (id >= 0 && id < d->count && sd) ((NvnSamplerDesc *)d->entries)[id] = *sd;
}
NVN(nvnSamplerPoolRegisterSamplerBuilder) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    int id = (int)A(1);
    QLOG("register sampler pool %llx id %d (from a builder)", (unsigned long long)A(0), id);
    if (id >= 0 && id < d->count) sampler_desc((const SamplerBuilder *)AP(2), &((NvnSamplerDesc *)d->entries)[id]);
}

// ================================================================== programs
NVN(nvnProgramInitialize) { void *p = calloc(1, sizeof(NvnProgram)); nvn_live_add(p); SET_HOST(A(0), p); RET(1); }
NVN(nvnProgramFinalize) { NvnProgram *p = HOST(NvnProgram, A(0)); if (nvn_live_take(p, "program", A(0))) free(p); SET_HOST(A(0), 0); }
NVN(nvnProgramSetDebugLabel) { (void)c; }
NVN(nvnProgramSetSampleShading) { (void)c; }
NVN(nvnProgramSetSubroutineLinkage) { RET(1); }

// What a stage's code is (NvnShaderStage.code_hash): the code as far as the translator reads it (maxwell_code_size;
// graphics stages from their SPH, as the shader record's key), then the constants after it (c1: the translator reads
// jump tables there). The backend found its translated programs by the code's address alone, but the game loads other
// shaders where earlier ones were (575 stages at an address that had held other code, from the boot through one death
// and reload), and a program whose stages land where an earlier program's were drew with that one's translation and
// this draw's constants - wrong colors that change with them. The likely cause of issue #26: after an elevator ride or
// a death the visor's frame in colors changing every frame, rocks and trees in flat colors and noise, until a restart.
static uint64_t code_hash(uint64_t code, uint32_t stage, uint32_t const_off, uint32_t const_size) {
    const uint8_t *b = (const uint8_t *)(uintptr_t)code;
    if (const_size > 0x10000) const_size = 0x10000;  // (a constant buffer's most)
    size_t from = stage == STAGE_COMPUTE ? 0 : 0x30, n = maxwell_code_size(b, const_off ? const_off : 0x10000, (int)stage, NULL);
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n ^ ((uint64_t)const_size << 32);
    for (int part = 0; part < 2; part++) {
        size_t i = part ? const_off : from, end = part ? (size_t)const_off + const_size : n;
        if (part && (!const_off || !const_size)) break;
        for (; i + 8 <= end; i += 8) {
            uint64_t w;
            memcpy(&w, b + i, 8);
            h = (h ^ w) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        for (; i < end; i++) h = (h ^ b[i]) * 0x100000001B3ull;
    }
    return h ? h : 1;
}

static void set_shaders(Cpu *c, int stride) {
    NvnProgram *p = HOST(NvnProgram, A(0));
    int n = (int)A(1);
    const uint8_t *data = AP(2);  // NVNshaderData[n] = {u64 data (GPU addr), const void* control}
    memset(p->stages, 0, sizeof p->stages);
    p->stage_mask = 0;
    p->backend = NULL;
    if (getenv("LARECOMP_LOG_SHADERDATA")) {  // (debug) the game's NVNshaderData words
        static int nlog;
        for (int i = 0; i < n && nlog < 40; i++, nlog++) {
            const uint32_t *w = (const uint32_t *)(data + i * stride);
            LOG("[nvn] shader data %d/%d (stride %d): %08x %08x %08x %08x %08x %08x\n", i, n, stride, w[0], w[1], w[2], w[3], w[4], w[5]);
        }
    }
    for (int i = 0; i < n; i++) {
        uint64_t code = g2h(*(uint64_t *)(data + i * stride));  // (a 32-bit game's GPU addresses are 32-bit)
        const uint8_t *control = (const uint8_t *)(uintptr_t)gptr_at((uint64_t)(uintptr_t)(data + i * stride + 8));
        // stage from the Maxwell shader program header (after the 0x30-byte NVN header)
        uint32_t sph0 = *(uint32_t *)(uintptr_t)(code + 0x30);
        uint32_t stage;
        switch ((sph0 >> 10) & 0xF) {
        case 1: stage = 0; break;  // vertex
        case 5: stage = 1; break;  // fragment
        case 4: stage = 2; break;  // geometry
        case 2: stage = 3; break;  // tess control
        case 3: stage = 4; break;  // tess eval
        default: stage = 5; break; // compute (no SPH)
        }
        if (*(uint32_t *)(uintptr_t)code != 0x12345678) stage = 5;
        uint32_t const_offset = *(const uint32_t *)(control + 0x700);
        // Compute code with an NVN header of its own (magic 0x12345679, the rest zero: TTYD's are 0x100 bytes): the
        // code starts where the control section's word 0x708 says, and the constants (0x700) are counted from the
        // blob. Read from the blob's start, the header was the first instruction (TTYD's title: three compute shaders
        // failed, "unknown instruction 0 at 0x8").
        if (stage == 5 && *(uint32_t *)(uintptr_t)code == 0x12345679) {
            uint32_t at = *(const uint32_t *)(control + 0x708);
            if (at && at <= 0x1000 && !(at & 0x7F) && (!const_offset || const_offset > at)) {
                code += at;
                if (const_offset) const_offset -= at;
            }
        }
        p->stages[stage].stage = stage;
        p->stages[stage].code_addr = code;
        p->stages[stage].control = control;
        p->stages[stage].const_offset = const_offset;
        p->stages[stage].const_size = *(const uint32_t *)(control + 0x6FC);
        p->stages[stage].code_hash = code_hash(code, stage, p->stages[stage].const_offset, p->stages[stage].const_size);
        p->stage_mask |= 1u << stage;
    }
    RET(1);
}

NVN(nvnProgramSetShaders) { set_shaders(c, 16); }    // NVNshaderData {data, control}
// NVNshaderDataExt {data, control, debug hash}; NVN 53's (Pikmin 3 Deluxe's) is 16 bytes, as NVNshaderData
NVN(nvnProgramSetShadersExt) { set_shaders(c, g_guest.a32 ? 16 : 24); }

// ================================================================== window
// WindowBuilder: device@0 native@8 num@0x10 textures@0x18 interval@0x20 active@0x24
NVN(nvnWindowBuilderSetDevice) { G(uint64_t, A(0), 0) = A(1); }
NVN(nvnWindowBuilderSetDefaults) { memset(AP(0) + 8, 0, 0x20); G(uint32_t, A(0), 0x20) = 1; }
NVN(nvnWindowBuilderSetNativeWindow) { G(uint64_t, A(0), 8) = A(1); }
NVN(nvnWindowBuilderSetTextures) { G(uint32_t, A(0), 0x10) = (uint32_t)A(1); G(uint64_t, A(0), 0x18) = A(2); }
NVN(nvnWindowBuilderSetPresentInterval) { G(uint32_t, A(0), 0x20) = (uint32_t)A(1); }
NVN(nvnWindowBuilderSetNumActiveTextures) { G(uint32_t, A(0), 0x24) = (uint32_t)A(1); }
NVN(nvnWindowBuilderGetDevice) { RET(G(uint64_t, A(0), 0)); }
NVN(nvnWindowBuilderGetNativeWindow) { RET(G(uint64_t, A(0), 8)); }
NVN(nvnWindowBuilderGetNumTextures) { RET(G(uint32_t, A(0), 0x10)); }
NVN(nvnWindowBuilderGetTexture) {
    int i = (int)A(1);
    RET(i < (int)G(uint32_t, A(0), 0x10) ? gptr_i(G(uint64_t, A(0), 0x18), i) : 0);
}
NVN(nvnWindowBuilderGetPresentInterval) { RET(G(uint32_t, A(0), 0x20)); }
NVN(nvnWindowBuilderGetNumActiveTextures) { RET(G(uint32_t, A(0), 0x24)); }

NVN(nvnWindowInitialize) {
    NvnWindow *w = calloc(1, sizeof *w);
    w->num = (int)G(uint32_t, A(1), 0x10);
    if (w->num > 8) w->num = 8;
    for (int i = 0; i < w->num; i++) w->textures[i] = gptr_i(G(uint64_t, A(1), 0x18), i);
    w->interval = (int)G(uint32_t, A(1), 0x20);
    w->active = G(uint32_t, A(1), 0x24) ? (int)G(uint32_t, A(1), 0x24) : w->num;
    SET_HOST(A(0), w);
    LOG("[nvn] window with %d textures, present interval %d\n", w->num, w->interval);
    RET(1);
}
NVN(nvnWindowFinalize) { (void)c; }
NVN(nvnWindowSetDebugLabel) { (void)c; }
#define WIN HOST(NvnWindow, A(0))
NVN(nvnWindowGetNativeWindow) { RET(0); }
NVN(nvnWindowGetNumTextures) { RET(WIN->num); }
NVN(nvnWindowGetNumActiveTextures) { RET(WIN->active); }
NVN(nvnWindowSetNumActiveTextures) { WIN->active = (int)A(1); }
NVN(nvnWindowGetPresentInterval) { RET(WIN->interval); }
NVN(nvnWindowSetPresentInterval) {
    if (WIN->interval != (int)A(1))
        LOG("[nvn] present interval %d -> %d (from %llx)\n", WIN->interval, (int)A(1), (unsigned long long)c->x[30]);
    WIN->interval = (int)A(1);
}
NVN(nvnWindowSetCrop) { int *cr = WIN->crop; cr[0] = (int)A(1); cr[1] = (int)A(2); cr[2] = (int)A(3); cr[3] = (int)A(4); }
NVN(nvnWindowGetCrop) { memcpy(AP(1), WIN->crop, 16); }
NVN(nvnWindowAcquireTexture) {
    NvnWindow *w = WIN;
    if (A(1)) sync_of(A(1))->signaled = 1;
    *(int32_t *)AP(2) = w->next;
    w->next = (w->next + 1) % (w->active ? w->active : 1);
    RET(0);  // NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS
}
NVN(nvnQueueAcquireTexture) {
    NvnWindow *w = HOST(NvnWindow, A(1));
    *(int32_t *)AP(2) = w->next;
    w->next = (w->next + 1) % (w->active ? w->active : 1);
    RET(0);
}
NVN(nvnQueuePresentTexture) {
    NvnWindow *w = HOST(NvnWindow, A(1));
    int i = (int)A(2);
    QLOG("present queue %llx texture %d", (unsigned long long)A(0), i);
    extern void game_pace_present(int interval);  // runtime/hle/game.c: the frame's vsync deadline
    static int force = -1;  // (test) LARECOMP_PRESENT_INTERVAL=<n>: the pacing as if the game had asked for n
    if (force < 0) force = getenv("LARECOMP_PRESENT_INTERVAL") ? atoi(getenv("LARECOMP_PRESENT_INTERVAL")) : 0;
    extern void backend_present_crop(const int crop[4]);  // (vulkan/device.c: the part of the texture the game shows)
    backend_present_crop(w->crop);  // (the pacing - game_pace_present - in vulkan/frames.c frames_present)
    {   // the frame shown - after an in-between one when the frame rate is above the game's (vulkan/frames.c)
        extern uint64_t g_frame_lists[];
        extern int g_frame_nlists;
        extern void frames_present(NvnTexture *window, const uint64_t *lists, int n, int interval);
        int n = g_frame_nlists;
        g_frame_nlists = 0;
        if (i >= 0 && i < w->num) frames_present(HOST(NvnTexture, w->textures[i]), g_frame_lists, n, force ? force : w->interval);
    }
}

// ================================================================== small state objects
// BlendState (8): target, srcC, dstC, srcA, dstA, eqC, eqA, advanced
NVN(nvnBlendStateSetDefaults) {
    uint8_t *b = AP(0);
    b[0] = 0; b[1] = 2; b[2] = 1; b[3] = 2; b[4] = 1; b[5] = 1; b[6] = 1; b[7] = 0;
}
NVN(nvnBlendStateSetBlendTarget) { G(uint8_t, A(0), 0) = (uint8_t)A(1); }
NVN(nvnBlendStateSetBlendFunc) {
    uint8_t *b = AP(0);
    b[1] = (uint8_t)A(1); b[2] = (uint8_t)A(2); b[3] = (uint8_t)A(3); b[4] = (uint8_t)A(4);
}
NVN(nvnBlendStateSetBlendEquation) { G(uint8_t, A(0), 5) = (uint8_t)A(1); G(uint8_t, A(0), 6) = (uint8_t)A(2); }
NVN(nvnBlendStateSetAdvancedMode) { G(uint8_t, A(0), 7) = (uint8_t)A(1); }
NVN(nvnBlendStateSetAdvancedOverlap) { (void)c; }
NVN(nvnBlendStateSetAdvancedPremultipliedSrc) { (void)c; }
NVN(nvnBlendStateSetAdvancedNormalizedDst) { (void)c; }
NVN(nvnBlendStateGetBlendTarget) { RET(G(uint8_t, A(0), 0)); }
NVN(nvnBlendStateGetBlendFunc) {
    uint8_t *b = AP(0);
    for (int i = 0; i < 4; i++) *(uint32_t *)AP(1 + i) = b[1 + i];
}
NVN(nvnBlendStateGetBlendEquation) { *(uint32_t *)AP(1) = G(uint8_t, A(0), 5); *(uint32_t *)AP(2) = G(uint8_t, A(0), 6); }
NVN(nvnBlendStateGetAdvancedMode) { RET(G(uint8_t, A(0), 7)); }
NVN(nvnBlendStateGetAdvancedOverlap) { RET(0); }
NVN(nvnBlendStateGetAdvancedPremultipliedSrc) { RET(1); }
NVN(nvnBlendStateGetAdvancedNormalizedDst) { RET(1); }

// ChannelMaskState (4): 4 bits per target
NVN(nvnChannelMaskStateSetDefaults) { G(uint32_t, A(0), 0) = 0xFFFFFFFF; }
NVN(nvnChannelMaskStateSetChannelMask) {
    int t = (int)A(1);
    uint32_t m = (A(2) ? 1 : 0) | (A(3) ? 2 : 0) | (A(4) ? 4 : 0) | (A(5) ? 8 : 0);
    G(uint32_t, A(0), 0) = (G(uint32_t, A(0), 0) & ~(0xFu << (t * 4))) | (m << (t * 4));
}
NVN(nvnChannelMaskStateGetChannelMask) {
    uint32_t m = G(uint32_t, A(0), 0) >> ((int)A(1) * 4);
    for (int i = 0; i < 4; i++) *(uint8_t *)AP(2 + i) = (m >> i) & 1;
}

// ColorState (4): blend enable mask, logic op, alpha test
NVN(nvnColorStateSetDefaults) { G(uint8_t, A(0), 0) = 0; G(uint8_t, A(0), 1) = 3; G(uint8_t, A(0), 2) = 8; }
NVN(nvnColorStateSetBlendEnable) {
    uint8_t m = G(uint8_t, A(0), 0), bit = (uint8_t)(1u << A(1));
    G(uint8_t, A(0), 0) = A(2) ? (m | bit) : (m & ~bit);
}
NVN(nvnColorStateSetLogicOp) { G(uint8_t, A(0), 1) = (uint8_t)A(1); }
NVN(nvnColorStateSetAlphaTest) { G(uint8_t, A(0), 2) = (uint8_t)A(1); }
NVN(nvnColorStateGetBlendEnable) { RET((G(uint8_t, A(0), 0) >> A(1)) & 1); }
NVN(nvnColorStateGetLogicOp) { RET(G(uint8_t, A(0), 1)); }
NVN(nvnColorStateGetAlphaTest) { RET(G(uint8_t, A(0), 2)); }

// DepthStencilState (8): [0]=depthTest [1]=depthWrite [2]=depthFunc [3]=stencilTest
//   [4]=front func|back func<<4 [5..7]=ops (front fail,zfail,zpass / back) in 4-bit fields
NVN(nvnDepthStencilStateSetDefaults) {
    uint8_t *d = AP(0);
    d[0] = 0; d[1] = 1; d[2] = 2; d[3] = 0; d[4] = 0x88;
    d[5] = 0x11; d[6] = 0x11; d[7] = 0x11;
}
NVN(nvnDepthStencilStateSetDepthTestEnable) { G(uint8_t, A(0), 0) = (uint8_t)A(1); }
NVN(nvnDepthStencilStateSetDepthWriteEnable) { G(uint8_t, A(0), 1) = (uint8_t)A(1); }
NVN(nvnDepthStencilStateSetDepthFunc) { G(uint8_t, A(0), 2) = (uint8_t)A(1); }
NVN(nvnDepthStencilStateSetStencilTestEnable) { G(uint8_t, A(0), 3) = (uint8_t)A(1); }
NVN(nvnDepthStencilStateSetStencilFunc) {
    uint8_t *d = AP(0);
    int face = (int)A(1);  // 1 front, 2 back, 3 both
    if (face & 1) d[4] = (d[4] & 0xF0) | (A(2) & 0xF);
    if (face & 2) d[4] = (d[4] & 0x0F) | (uint8_t)((A(2) & 0xF) << 4);
}
NVN(nvnDepthStencilStateSetStencilOp) {
    uint8_t *d = AP(0);
    int face = (int)A(1);
    uint32_t ops = (uint32_t)((A(2) & 0xF) | (A(3) & 0xF) << 4 | (A(4) & 0xF) << 8);
    uint32_t packed = d[5] | d[6] << 8 | d[7] << 16;
    if (face & 1) packed = (packed & ~0xFFFu) | ops;
    if (face & 2) packed = (packed & 0xFFF) | ops << 12;
    d[5] = (uint8_t)packed; d[6] = (uint8_t)(packed >> 8); d[7] = (uint8_t)(packed >> 16);
}
NVN(nvnDepthStencilStateGetDepthTestEnable) { RET(G(uint8_t, A(0), 0)); }
NVN(nvnDepthStencilStateGetDepthWriteEnable) { RET(G(uint8_t, A(0), 1)); }
NVN(nvnDepthStencilStateGetDepthFunc) { RET(G(uint8_t, A(0), 2)); }
NVN(nvnDepthStencilStateGetStencilTestEnable) { RET(G(uint8_t, A(0), 3)); }
NVN(nvnDepthStencilStateGetStencilFunc) { RET((A(1) & 2) ? G(uint8_t, A(0), 4) >> 4 : G(uint8_t, A(0), 4) & 0xF); }
NVN(nvnDepthStencilStateGetStencilOp) {
    uint8_t *d = AP(0);
    uint32_t packed = d[5] | d[6] << 8 | d[7] << 16;
    if (A(1) & 2) packed >>= 12;
    for (int i = 0; i < 3; i++) *(uint32_t *)AP(2 + i) = (packed >> (4 * i)) & 0xF;
}

// MultisampleState (0x18): enable@0 samples@4 raster@8 a2c@0xC a2cdither@0xD cov2color@0xE output@0xF
NVN(nvnMultisampleStateSetDefaults) { memset(AP(0), 0, 0x18); G(uint8_t, A(0), 0) = 1; G(uint8_t, A(0), 0xD) = 1; }
NVN(nvnMultisampleStateSetMultisampleEnable) { G(uint8_t, A(0), 0) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetSamples) { G(uint32_t, A(0), 4) = (uint32_t)A(1); }
NVN(nvnMultisampleStateSetRasterSamples) { G(uint32_t, A(0), 8) = (uint32_t)A(1); }
NVN(nvnMultisampleStateSetAlphaToCoverageEnable) { G(uint8_t, A(0), 0xC) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetAlphaToCoverageDither) { G(uint8_t, A(0), 0xD) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetCoverageToColorEnable) { G(uint8_t, A(0), 0xE) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetCoverageToColorOutput) { G(uint8_t, A(0), 0xF) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetCoverageModulationMode) { G(uint8_t, A(0), 0x10) = (uint8_t)A(1); }
NVN(nvnMultisampleStateSetSampleLocations) { (void)c; }
NVN(nvnMultisampleStateSetSampleLocationsEnable) { (void)c; }
NVN(nvnMultisampleStateSetSampleLocationsGridEnable) { (void)c; }
NVN(nvnMultisampleStateGetMultisampleEnable) { RET(G(uint8_t, A(0), 0)); }
NVN(nvnMultisampleStateGetSamples) { RET(G(uint32_t, A(0), 4)); }
NVN(nvnMultisampleStateGetRasterSamples) { RET(G(uint32_t, A(0), 8)); }
NVN(nvnMultisampleStateGetAlphaToCoverageEnable) { RET(G(uint8_t, A(0), 0xC)); }
NVN(nvnMultisampleStateGetAlphaToCoverageDither) { RET(G(uint8_t, A(0), 0xD)); }
NVN(nvnMultisampleStateGetCoverageToColorEnable) { RET(G(uint8_t, A(0), 0xE)); }
NVN(nvnMultisampleStateGetCoverageToColorOutput) { RET(G(uint8_t, A(0), 0xF)); }
NVN(nvnMultisampleStateGetCoverageModulationMode) { RET(G(uint8_t, A(0), 0x10)); }
NVN(nvnMultisampleStateGetSampleLocationsEnable) { RET(0); }
NVN(nvnMultisampleStateGetSampleLocationsGrid) { (void)c; }
NVN(nvnMultisampleStateGetSampleLocationsGridEnable) { RET(0); }

// PolygonState (4): cull, front face, polygon mode, offset enables
NVN(nvnPolygonStateSetDefaults) { uint8_t *p = AP(0); p[0] = 0; p[1] = 1; p[2] = 2; p[3] = 0; }
NVN(nvnPolygonStateSetCullFace) { G(uint8_t, A(0), 0) = (uint8_t)A(1); }
NVN(nvnPolygonStateSetFrontFace) { G(uint8_t, A(0), 1) = (uint8_t)A(1); }
NVN(nvnPolygonStateSetPolygonMode) { G(uint8_t, A(0), 2) = (uint8_t)A(1); }
NVN(nvnPolygonStateSetPolygonOffsetEnables) { G(uint8_t, A(0), 3) = (uint8_t)A(1); }
NVN(nvnPolygonStateGetCullFace) { RET(G(uint8_t, A(0), 0)); }
NVN(nvnPolygonStateGetFrontFace) { RET(G(uint8_t, A(0), 1)); }
NVN(nvnPolygonStateGetPolygonMode) { RET(G(uint8_t, A(0), 2)); }
NVN(nvnPolygonStateGetPolygonOffsetEnables) { RET(G(uint8_t, A(0), 3)); }

// VertexAttribState (4): format bits 0-7, stream bits 8-12, relative offset bits 13-31
NVN(nvnVertexAttribStateSetDefaults) { G(uint32_t, A(0), 0) = 0; }
NVN(nvnVertexAttribStateSetFormat) {
    uint32_t v = G(uint32_t, A(0), 0);
    G(uint32_t, A(0), 0) = (v & 0x1F00) | (uint32_t)(A(1) & 0xFF) | (uint32_t)(A(2) << 13);
}
NVN(nvnVertexAttribStateSetStreamIndex) {
    G(uint32_t, A(0), 0) = (G(uint32_t, A(0), 0) & ~0x1F00u) | (uint32_t)((A(1) & 0x1F) << 8);
}
NVN(nvnVertexAttribStateGetFormat) {
    uint32_t v = G(uint32_t, A(0), 0);
    *(uint32_t *)AP(1) = v & 0xFF;
    *(int64_t *)AP(2) = v >> 13;
}
NVN(nvnVertexAttribStateGetStreamIndex) { RET((G(uint32_t, A(0), 0) >> 8) & 0x1F); }

// VertexStreamState (8): stride u32, divisor u32
NVN(nvnVertexStreamStateSetDefaults) { G(uint64_t, A(0), 0) = 0; }
NVN(nvnVertexStreamStateSetStride) { G(uint32_t, A(0), 0) = (uint32_t)A(1); }
NVN(nvnVertexStreamStateSetDivisor) { G(uint32_t, A(0), 4) = (uint32_t)A(1); }
NVN(nvnVertexStreamStateGetStride) { RET(G(uint32_t, A(0), 0)); }
NVN(nvnVertexStreamStateGetDivisor) { RET(G(uint32_t, A(0), 4)); }
