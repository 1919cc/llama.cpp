#include "work-queue.h"
#include "hex-utils.h"

#include <qurt.h>
#include <qurt_hvx.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_farf.h"

#define LOWEST_USABLE_QURT_PRIO (254)
// Park excess HVX workers after consecutive narrower jobs to avoid spinning with HVX locked
#define WORK_QUEUE_IDLE_PARK_OPS (4u)

typedef struct {
    htp_thread_t th;
    work_queue_t queue;
} worker_context_t;

struct work_queue_s {
    // Hot dispatch state: written by main thread, read by workers
    // seqn encodes (counter << 8) | (n_threads & 0xff)
    work_queue_func_t func;
    void *            data;
    _Atomic uint64_t  seqn;
    atomic_bool       killed;

    // Completion barrier: decremented only by participating workers (id < n)
    atomic_uint       barrier __attribute__((aligned(HEX_L2_LINE_SIZE)));

    // Per-worker wake state on its own cache line (slot id - 1 for worker id = 1..n_workers)
    atomic_uint       worker_active[HTP_MAX_NTHREADS] __attribute__((aligned(HEX_L2_LINE_SIZE)));

    // Cold metadata (owned by main thread)
    uint64_t          last_seqn;
    unsigned int      awake_workers;
    unsigned int      low_water_workers;
    unsigned int      low_water_streak;
    qurt_thread_t     thread[HTP_MAX_NTHREADS];
    worker_context_t  context[HTP_MAX_NTHREADS];
    void *            stack[HTP_MAX_NTHREADS];
    unsigned int      n_threads;
    unsigned int      n_workers;
};

static bool work_queue_calc_layout(uint32_t n_threads, uint32_t stack_size, size_t * out_stacks, size_t * out_total) {
    if (n_threads == 0 || n_threads > HTP_MAX_NTHREADS || stack_size == 0) {
        return false;
    }
    const size_t n_workers  = (size_t) (n_threads > 1 ? n_threads - 1 : 0);
    size_t       raw_stacks = 0;
    if (__builtin_mul_overflow((size_t) stack_size, n_workers, &raw_stacks)) {
        return false;
    }
    if (raw_stacks > SIZE_MAX - (HEX_L2_LINE_SIZE - 1)) {
        return false;
    }
    const size_t size_stacks = hex_align_up(raw_stacks, HEX_L2_LINE_SIZE);
    const size_t size_q      = hex_align_up(sizeof(struct work_queue_s), HEX_L2_LINE_SIZE);
    size_t       total       = 0;
    if (__builtin_add_overflow(size_stacks, size_q, &total)) {
        return false;
    }
    if (out_stacks) {
        *out_stacks = size_stacks;
    }
    if (out_total) {
        *out_total = total;
    }
    return true;
}

static inline void work_queue_maybe_park_excess(work_queue_t q, unsigned int need_workers) {
    if (need_workers < q->awake_workers) {
        if (q->low_water_streak == 0 || need_workers > q->low_water_workers) {
            q->low_water_workers = need_workers;
        }
        if (++q->low_water_streak >= WORK_QUEUE_IDLE_PARK_OPS) {
            if (q->low_water_workers < q->awake_workers) {
                for (unsigned int w = q->low_water_workers; w < q->awake_workers; w++) {
                    atomic_store_explicit(&q->worker_active[w], 0, memory_order_release);
                }
                q->awake_workers = q->low_water_workers;
            }
            q->low_water_streak  = 0;
            q->low_water_workers = 0;
        }
    } else {
        q->low_water_streak  = 0;
        q->low_water_workers = 0;
    }
}

static void work_queue_thread(void * context) {
    worker_context_t * me        = (worker_context_t *) context;
    work_queue_t       q         = me->queue;
    unsigned int       id        = (unsigned int) (me - q->context);
    atomic_uint *      my_active = &q->worker_active[id - 1];

    FARF(HIGH, "work-queue: thread %u (tid %u) started", id, me->th.tid);

    uint64_t prev_seqn = 0;

    while (!atomic_load_explicit(&q->killed, memory_order_acquire)) {
        uint64_t seqn = atomic_load_explicit(&q->seqn, memory_order_acquire);
        if (seqn == prev_seqn) {
            if (atomic_load_explicit(my_active, memory_order_acquire)) {
                hex_pause();
            } else {
                qurt_hvx_unlock();
                if (atomic_load_explicit(&q->killed, memory_order_seq_cst)) {
                    break;
                }
                qurt_futex_wait(my_active, 0);
            }
            continue;
        }

        prev_seqn = seqn;

        unsigned int n = (unsigned int) (seqn & 0xffu);
        if (id < n) {
            q->func(&me->th, n, id, q->data);
            atomic_fetch_sub_explicit(&q->barrier, 1, memory_order_release);
        }
    }

    qurt_hvx_unlock();
    FARF(HIGH, "work-queue: thread %u (tid %u) stopped", id, me->th.tid);
}

bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    if (!q) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    if (!func) {
        FARF(ERROR, "work-queue: null work function");
        return false;
    }

    if (n == 1) {
        if (q->awake_workers > 0) {
            work_queue_maybe_park_excess(q, 0);
        }
        func(&q->context[0].th, 1, 0, data);
        return true;
    }

    if (n > q->n_threads) {
        FARF(ERROR, "work-queue: invalid number of jobs %u for n-threads %u", n, q->n_threads);
        return false;
    }

    const unsigned int need_workers = n - 1;

    q->func = func;
    q->data = data;
    atomic_store_explicit(&q->barrier, need_workers, memory_order_relaxed);

    // publish job first so newly woken workers immediately observe seqn
    atomic_store_explicit(&q->seqn, (++q->last_seqn << 8) | (uint64_t) (n & 0xffu), memory_order_release);

    // wake only the additional HVX workers needed for this job, or park excess after hysteresis
    if (need_workers > q->awake_workers) {
        q->low_water_streak  = 0;
        q->low_water_workers = 0;
        for (unsigned int w = q->awake_workers; w < need_workers; w++) {
            atomic_store_explicit(&q->worker_active[w], 1, memory_order_release);
            qurt_futex_wake(&q->worker_active[w], 1);
        }
        q->awake_workers = need_workers;
    } else {
        work_queue_maybe_park_excess(q, need_workers);
    }

    // main thread runs job #0
    func(&q->context[0].th, n, 0, data);

    while (atomic_load_explicit(&q->barrier, memory_order_acquire) > 0) {
        hex_pause();
    }

    return true;
}

size_t work_queue_sizeof(uint32_t n_threads, uint32_t stack_size) {
    size_t total = 0;
    if (!work_queue_calc_layout(n_threads, stack_size, NULL, &total)) {
        return 0;
    }
    return total;
}

size_t work_queue_alignof(void) {
    return 4096;
}

work_queue_t work_queue_init(void * ptr, uint32_t n_threads, uint32_t stack_size, dma_queue_t * dma, struct htp_thread_trace * trace) {
    size_t size_stacks = 0;
    if (!ptr || !work_queue_calc_layout(n_threads, stack_size, &size_stacks, NULL)) {
        FARF(ERROR, "work-queue: invalid init params (ptr=%p n_threads=%u stack_size=%u)", ptr, n_threads, stack_size);
        return NULL;
    }

    uint32_t        n_workers = n_threads > 1 ? n_threads - 1 : 0;
    unsigned char * mem_blob  = (unsigned char *) ptr;

    work_queue_t q = (work_queue_t) (mem_blob + size_stacks);
    memset(q, 0, sizeof(struct work_queue_s));

    q->n_threads         = n_threads;
    q->n_workers         = n_workers;
    q->last_seqn         = 0;
    q->awake_workers     = 0;
    q->low_water_workers = 0;
    q->low_water_streak  = 0;

    for (unsigned int i = 0; i < n_threads; i++) {
        htp_thread_init(&q->context[i].th, dma, trace);
        q->context[i].queue = q;
    }

    for (unsigned int i = 0; i < n_workers; i++) {
        q->stack[i]  = mem_blob;
        mem_blob    += stack_size;
        q->thread[i] = 0;
    }

    atomic_init(&q->seqn,    0);
    atomic_init(&q->killed,  false);
    atomic_init(&q->barrier, 0);
    for (unsigned int i = 0; i < HTP_MAX_NTHREADS; i++) {
        atomic_init(&q->worker_active[i], 0);
    }

    // launch the workers
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);

    for (unsigned int i = 0; i < n_workers; i++) {
        qurt_thread_attr_set_stack_addr(&attr, q->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, stack_size);

        char thread_name[32];
        snprintf(thread_name, sizeof(thread_name), "work-queue:%u", i + 1);
        qurt_thread_attr_set_name(&attr, thread_name);

        // set up priority - by default, match the creating thread's prio
        int prio = qurt_thread_get_priority(qurt_thread_get_id());
        if (prio < 1) {
            prio = 1;
        }
        if (prio > LOWEST_USABLE_QURT_PRIO) {
            prio = LOWEST_USABLE_QURT_PRIO;
        }

        qurt_thread_attr_set_priority(&attr, prio);

        int err = qurt_thread_create(&q->thread[i], &attr, work_queue_thread, (void *) &q->context[i + 1]);
        if (err) {
            FARF(ERROR, "Could not launch worker threads!");
            work_queue_free(q);
            return NULL;
        }
    }

    return q;
}

void work_queue_free(work_queue_t q) {
    if (!q) {
        return;
    }

    atomic_store_explicit(&q->killed, true, memory_order_seq_cst);
    for (unsigned int i = 0; i < q->n_workers; i++) {
        atomic_store_explicit(&q->worker_active[i], 1, memory_order_seq_cst);
        qurt_futex_wake(&q->worker_active[i], 1);
    }
    q->awake_workers     = q->n_workers;
    q->low_water_streak  = 0;
    q->low_water_workers = 0;

    for (unsigned int i = 0; i < q->n_workers; i++) {
        if (q->thread[i]) {
            int status;
            (void) qurt_thread_join(q->thread[i], &status);
            q->thread[i] = 0;
        }
    }
}

void work_queue_wakeup(work_queue_t q) {
    if (!q) {
        return;
    }
    q->low_water_streak  = 0;
    q->low_water_workers = 0;
    if (q->awake_workers < q->n_workers) {
        for (unsigned int w = q->awake_workers; w < q->n_workers; w++) {
            atomic_store_explicit(&q->worker_active[w], 1, memory_order_release);
            qurt_futex_wake(&q->worker_active[w], 1);
        }
        q->awake_workers = q->n_workers;
    }
}

void work_queue_suspend(work_queue_t q) {
    if (!q) {
        return;
    }
    q->low_water_streak  = 0;
    q->low_water_workers = 0;
    if (q->awake_workers > 0) {
        for (unsigned int w = 0; w < q->awake_workers; w++) {
            atomic_store_explicit(&q->worker_active[w], 0, memory_order_release);
        }
        q->awake_workers = 0;
    }
}
