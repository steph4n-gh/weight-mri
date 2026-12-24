// Fast GF(2) MT19937 state solver for Weight MRI `rewind-hf`.
//
// Algorithm:
//   1. 32-impulse LTI representation of MT19937 (Phase 1: O(32 * N) instead of O(19968 * N)).
//   2. 64-column Block-Panel M4RI (O(66) incremental pivot search + 8x256 Gray/Walsh tables).
//   3. Exact nullspace disambiguation (1 <= d <= 10): when magnitude thresholding selects draws
//      with |w| >= 0.5 (forcing top bits 22..23-d equal to bit 23), the GF(2) system has rank
//      19937 - d; we recover all d genuine MT19937 nullspace vectors and pick the unique affine
//      candidate maximizing mean |w| on the active positions.
//   4. Fast forward-MT19937 verification up to `stop` consistent/inconsistent checks with
//      early bailout on `bad >= max_bad`.
//
// Portable C99. Compile single-threaded with:
//   cc -O3 -shared -fPIC mt_gf2.c -o libmt_gf2.dylib
// Or multi-threaded (POSIX) with:
//   cc -O3 -DMT_GF2_USE_PTHREADS -pthread -shared -fPIC mt_gf2.c -o libmt_gf2.dylib

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef MT_GF2_USE_PTHREADS
#include <pthread.h>
#endif

#define MT_N 624
#define MT_M 397
#define NV 19968       // 624 * 32
#define NW 312         // NV / 64
#define W 313          // NW + 1 (word 312 bit 0 = RHS)
#define ROW_STRIDE 314 // even for 16-byte SIMD alignment
#define MAX_NULL_DIM 10

typedef uint64_t u64;

static inline uint32_t temper(uint32_t y) {
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
}

static inline uint32_t mt_step(uint32_t x_m624, uint32_t x_m623, uint32_t x_m227) {
    uint32_t y = (x_m624 & 0x80000000u) | (x_m623 & 0x7fffffffu);
    return x_m227 ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

// Extract 624 bits starting at bit offset `n` from bit-array `gb` into 10 u64s (v[9] masked to 48 bits).
static inline void extract_624(const u64 *restrict gb, long n, u64 *restrict out) {
    size_t wi = (size_t)(n >> 6);
    unsigned sh = (unsigned)(n & 63);
    if (sh == 0) {
        for (int i = 0; i < 10; i++) out[i] = gb[wi + i];
    } else {
        unsigned rsh = 64u - sh;
        for (int i = 0; i < 10; i++) {
            out[i] = (gb[wi + i] >> sh) | (gb[wi + i + 1] << rsh);
        }
    }
    out[9] &= 0x0000FFFFFFFFFFFFULL;
}

// Build one 19,968-bit row in the z-basis at stream index `n`, plus RHS bit.
static inline void build_row(u64 *restrict row, const u64 *const *restrict G, long n, uint8_t rhs) {
    memset(row, 0, (size_t)ROW_STRIDE * sizeof(u64));
    u64 v[10];
    for (int b = 0; b < 32; b++) {
        extract_624(G[b], n, v);
        int bit_off = b * MT_N;
        int w0 = bit_off >> 6;
        unsigned sh = (unsigned)(bit_off & 63); // 0, 16, 32, or 48
        if (sh == 0) {
            for (int i = 0; i < 10; i++) row[w0 + i] = v[i];
        } else {
            unsigned rsh = 64u - sh;
            for (int i = 0; i < 10; i++) {
                row[w0 + i] |= (v[i] << sh);
                if (i < 9 || sh > 16) {
                    row[w0 + i + 1] |= (v[i] >> rsh);
                }
            }
        }
    }
    row[NW] = (u64)rhs;
}

// Convert z-basis bitvector V[0..NW-1] to MT19937 state key[0..623].
static void z_vec_to_key(const u64 *V, const uint32_t h_init[32][MT_N], uint32_t out_key[MT_N]) {
    uint32_t z[MT_N];
    memset(z, 0, sizeof(z));
    for (int b = 0; b < 32; b++) {
        int base = b * MT_N;
        for (int k = 0; k < MT_N; k++) {
            int col = base + k;
            if ((V[col >> 6] >> (col & 63)) & 1ULL) {
                z[MT_N - 1 - k] |= (1u << b);
            }
        }
    }
    static const int ds[4] = {0, 227, 454, 623};
    for (int n = 0; n < MT_N; n++) {
        uint32_t xn = 0;
        for (int di = 0; di < 4; di++) {
            int d = ds[di];
            if (d > n) break;
            uint32_t zj = z[n - d];
            while (zj) {
                int b = __builtin_ctz(zj);
                xn ^= h_init[b][d];
                zj &= zj - 1;
            }
        }
        out_key[n] = xn;
    }
}

// Sample tempered MT19937 outputs at sorted positions `pos[0..ns-1]` starting from `init_key[0..623]`.
static void sample_mt_tempered(const uint32_t init_key[MT_N], const long *pos, int ns, uint32_t *out_t) {
    if (ns <= 0) return;
    uint32_t st[MT_N];
    memcpy(st, init_key, sizeof(st));
    long max_p = pos[ns - 1];
    int pi = 0;
    long target = pos[0];
    int idx = 0;
    for (long n = 0; n <= max_p; n++) {
        uint32_t val;
        if (n < MT_N) {
            val = st[n];
        } else {
            int i_m623 = (idx + 1 == MT_N) ? 0 : idx + 1;
            int i_m227 = idx + MT_M;
            if (i_m227 >= MT_N) i_m227 -= MT_N;
            val = mt_step(st[idx], st[i_m623], st[i_m227]);
            st[idx] = val;
            idx++;
            if (idx == MT_N) idx = 0;
        }
        if (n == target) {
            out_t[pi++] = temper(val);
            if (pi >= ns) break;
            target = pos[pi];
        }
    }
}

// Build 256-entry Walsh/Gray table for 8 pivot rows (NULL => 0 row).
static void build_table_256(
    u64 *restrict T,
    int tstride,
    int tlen,
    const u64 *const pivs[8],
    int w_start
) {
    memset(T, 0, (size_t)tstride * sizeof(u64));
    for (int j = 0; j < 8; j++) {
        int span = 1 << j;
        const u64 *restrict p = pivs[j];
        if (!p) {
            memcpy(T + (size_t)span * tstride, T, (size_t)span * tstride * sizeof(u64));
        } else {
            const u64 *restrict pt = p + w_start;
            for (int m = 0; m < span; m++) {
                const u64 *restrict src = T + (size_t)m * tstride;
                u64 *restrict dst = T + (size_t)(m + span) * tstride;
                for (int i = 0; i < tlen; i++) {
                    dst[i] = src[i] ^ pt[i];
                }
            }
        }
    }
}

static inline void elim_rows_8tab(
    u64 *restrict A,
    long r_begin,
    long r_end,
    int w0,
    int tlen,
    int tstride,
    u64 piv_mask,
    u64 *const T[8]
) {
    int w_start = w0 + 1;
    const u64 *restrict T0 = T[0], *restrict T1 = T[1], *restrict T2 = T[2], *restrict T3 = T[3];
    const u64 *restrict T4 = T[4], *restrict T5 = T[5], *restrict T6 = T[6], *restrict T7 = T[7];
    for (long r = r_begin; r < r_end; r++) {
        u64 *restrict row = A + (size_t)r * ROW_STRIDE;
        u64 x = row[w0] & piv_mask;
        if (!x) continue;
        const u64 *restrict p0 = T0 + (size_t)((x      ) & 0xFFu) * tstride;
        const u64 *restrict p1 = T1 + (size_t)((x >>  8) & 0xFFu) * tstride;
        const u64 *restrict p2 = T2 + (size_t)((x >> 16) & 0xFFu) * tstride;
        const u64 *restrict p3 = T3 + (size_t)((x >> 24) & 0xFFu) * tstride;
        const u64 *restrict p4 = T4 + (size_t)((x >> 32) & 0xFFu) * tstride;
        const u64 *restrict p5 = T5 + (size_t)((x >> 40) & 0xFFu) * tstride;
        const u64 *restrict p6 = T6 + (size_t)((x >> 48) & 0xFFu) * tstride;
        const u64 *restrict p7 = T7 + (size_t)((x >> 56) & 0xFFu) * tstride;
        u64 *restrict dst = row + w_start;
        for (int i = 0; i < tlen; i++) {
            dst[i] ^= p0[i] ^ p1[i] ^ p2[i] ^ p3[i] ^ p4[i] ^ p5[i] ^ p6[i] ^ p7[i];
        }
        row[w0] = 0;
    }
}

#ifdef MT_GF2_USE_PTHREADS
typedef struct {
    u64 *A;
    long r_begin;
    long r_end;
    int w0;
    int tlen;
    int tstride;
    u64 piv_mask;
    u64 *T[8];
} ElimJob;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int n_workers;
    int epoch;
    int pending;
    int shutdown;
    ElimJob job;
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int tid;
} WorkerArg;

static void *worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ThreadPool *pool = wa->pool;
    int tid = wa->tid;
    int last_epoch = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (!pool->shutdown && pool->epoch == last_epoch) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mu);
            return NULL;
        }
        last_epoch = pool->epoch;
        ElimJob j = pool->job;
        int n_total = pool->n_workers + 1;
        pthread_mutex_unlock(&pool->mu);

        long total = j.r_end - j.r_begin;
        long chunk = (total + n_total - 1) / n_total;
        long rb = j.r_begin + (long)(tid + 1) * chunk;
        long re = rb + chunk;
        if (re > j.r_end) re = j.r_end;
        if (rb < re) {
            elim_rows_8tab(j.A, rb, re, j.w0, j.tlen, j.tstride, j.piv_mask, j.T);
        }

        pthread_mutex_lock(&pool->mu);
        pool->pending--;
        if (pool->pending == 0) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mu);
    }
}
#endif

static inline void swap_rows(u64 *a, u64 *b, int w_start) {
    if (a == b) return;
    for (int w = w_start; w < W; w++) {
        u64 tmp = a[w];
        a[w] = b[w];
        b[w] = tmp;
    }
}

static inline void xor_row_tail(u64 *restrict a, const u64 *restrict b, int w_start) {
    for (int w = w_start; w < W; w++) {
        a[w] ^= b[w];
    }
}

// Extended solver API:
//   use[n]: 0 = skip, 1 = bit 0 (negative), 2 = bit 1 (positive)
//   N: length of use[]
//   good, bad: outputs (consistent / inconsistent redundant equations checked)
//   stop: stop checking redundant equations once (*good + *bad >= stop)
//   max_bad: early-bailout threshold on *bad (<= 0 disables early bailout)
//   n_threads: thread count (1 = single-threaded; >1 uses pthreads if compiled with -DMT_GF2_USE_PTHREADS)
//   key: output uint32_t[624] MT19937 state at stream position 0
// Returns: GF(2) matrix rank (negative on allocation error).
int solve_ex(
    const uint8_t *use,
    long N,
    long *good,
    long *bad,
    int stop,
    int max_bad,
    int n_threads,
    uint32_t *key
) {
    *good = 0;
    *bad = 0;
    if (key) memset(key, 0, MT_N * sizeof(uint32_t));
    if (N <= 0 || !use) return 0;

    // 1. Collect active indices where use[n] != 0
    long n_active = 0;
    for (long n = 0; n < N; n++) {
        if (use[n]) n_active++;
    }
    if (n_active == 0) return 0;

    long *act_pos = (long *)malloc((size_t)n_active * sizeof(long));
    uint8_t *act_rhs = (uint8_t *)malloc((size_t)n_active);
    if (!act_pos || !act_rhs) {
        free(act_pos);
        free(act_rhs);
        return -1;
    }
    long ai = 0;
    for (long n = 0; n < N; n++) {
        if (use[n]) {
            act_pos[ai] = n;
            act_rhs[ai] = (uint8_t)(use[n] == 2 ? 1 : 0);
            ai++;
        }
    }

    // Feed at most NV + 64 rows into M4RI (~64 internal consistency checks -> 2^-64 false-positive rate
    // even before forward verification, and keeps M <= 20,032 regardless of stop).
    long M_cap = (long)NV + (stop > 64 ? 64 : (stop > 0 ? stop : 64));
    long M = n_active < M_cap ? n_active : M_cap;
    long max_pos_needed = act_pos[M - 1];

    // 2. Phase 1: Compute 32 MT19937 impulse responses h[b][0 .. max_pos_needed + 623]
    long T_len = max_pos_needed + MT_N;
    if (T_len < 2 * MT_N) T_len = 2 * MT_N;
    size_t g_words = (size_t)((T_len + 63) / 64) + 2;

    u64 *G_buf = (u64 *)calloc(32 * g_words, sizeof(u64));
    u64 *G[32];
    uint32_t h_init[32][MT_N];
    uint32_t ring[MT_N];
    if (!G_buf) {
        free(act_pos);
        free(act_rhs);
        return -1;
    }

    for (int b = 0; b < 32; b++) {
        G[b] = G_buf + (size_t)b * g_words;
        memset(ring, 0, sizeof(ring));
        ring[MT_N - 1] = 1u << b;
        h_init[b][0] = ring[MT_N - 1];
        if ((temper(ring[MT_N - 1]) >> 23) & 1u) {
            G[b][623 >> 6] |= 1ULL << (623 & 63);
        }
        int idx = 0;
        for (long t = MT_N; t < T_len; t++) {
            int i_m623 = (idx + 1 == MT_N) ? 0 : idx + 1;
            int i_m227 = idx + MT_M;
            if (i_m227 >= MT_N) i_m227 -= MT_N;
            uint32_t val = mt_step(ring[idx], ring[i_m623], ring[i_m227]);
            ring[idx] = val;
            if (t < 2 * MT_N - 1) {
                h_init[b][t - (MT_N - 1)] = val;
            }
            if ((temper(val) >> 23) & 1u) {
                G[b][t >> 6] |= 1ULL << (t & 63);
            }
            idx++;
            if (idx == MT_N) idx = 0;
        }
    }

    // 3. Build M x ROW_STRIDE matrix A
    u64 *A = (u64 *)malloc((size_t)M * ROW_STRIDE * sizeof(u64));
    if (!A) {
        free(G_buf);
        free(act_pos);
        free(act_rhs);
        return -1;
    }
    for (long r = 0; r < M; r++) {
        build_row(A + (size_t)r * ROW_STRIDE, (const u64 *const *)G, act_pos[r], act_rhs[r]);
    }
    free(G_buf);

    // 4. Phase 2: 64-column Block-Panel M4RI Gaussian Elimination
    int *piv_col = (int *)malloc((size_t)NV * sizeof(int));
    u64 *T_mem = (u64 *)malloc((size_t)8 * 256 * ROW_STRIDE * sizeof(u64));
    if (!piv_col || !T_mem) {
        free(piv_col);
        free(T_mem);
        free(A);
        free(act_pos);
        free(act_rhs);
        return -1;
    }

#ifdef MT_GF2_USE_PTHREADS
    int use_threads = (n_threads > 1) ? n_threads : 1;
    if (use_threads > 16) use_threads = 16;
    ThreadPool pool;
    pthread_t threads[16];
    WorkerArg wargs[16];
    if (use_threads > 1) {
        memset(&pool, 0, sizeof(pool));
        pthread_mutex_init(&pool.mu, NULL);
        pthread_cond_init(&pool.cv_work, NULL);
        pthread_cond_init(&pool.cv_done, NULL);
        pool.n_workers = use_threads - 1;
        int created = 0;
        for (int t = 0; t < pool.n_workers; t++) {
            wargs[created].pool = &pool;
            wargs[created].tid = created;
            if (pthread_create(&threads[created], NULL, worker_main, &wargs[created]) == 0) {
                created++;
            } else {
                break;
            }
        }
        pool.n_workers = created;
        use_threads = created + 1;
        if (created == 0) {
            pthread_mutex_destroy(&pool.mu);
            pthread_cond_destroy(&pool.cv_work);
            pthread_cond_destroy(&pool.cv_done);
        }
    }
#else
    (void)n_threads;
#endif

    int rank = 0;
    for (int w0 = 0; w0 < NW && rank < M; w0++) {
        // 4a. O(66) incremental pivot basis search in column word w0
        u64 basis[64];
        memset(basis, 0, sizeof(basis));
        int cnt = 0;
        int bit_of_piv[64];
        u64 piv_mask = 0;
        const u64 *piv_for_bit[64];
        memset((void *)piv_for_bit, 0, sizeof(piv_for_bit));

        for (long r = rank; r < M && cnt < 64; r++) {
            u64 x = A[(size_t)r * ROW_STRIDE + w0];
            while (x) {
                int b = __builtin_ctzll(x);
                if (basis[b]) {
                    x ^= basis[b];
                } else {
                    basis[b] = x;
                    if (r != rank + cnt) {
                        swap_rows(A + (size_t)r * ROW_STRIDE,
                                  A + (size_t)(rank + cnt) * ROW_STRIDE, w0);
                    }
                    bit_of_piv[cnt] = b;
                    piv_mask |= 1ULL << b;
                    cnt++;
                    break;
                }
            }
        }
        if (cnt == 0) continue;

        // 4b. Gauss-Jordan reduce ONLY the `cnt` pivot rows A[rank .. rank+cnt-1] against each other
        for (int i = 0; i < cnt; i++) {
            u64 *ri = A + (size_t)(rank + i) * ROW_STRIDE;
            for (int prev = 0; prev < i; prev++) {
                if (ri[w0] & (1ULL << bit_of_piv[prev])) {
                    xor_row_tail(ri, A + (size_t)(rank + prev) * ROW_STRIDE, w0);
                }
            }
            u64 bit = 1ULL << bit_of_piv[i];
            for (int prev = 0; prev < i; prev++) {
                u64 *rp = A + (size_t)(rank + prev) * ROW_STRIDE;
                if (rp[w0] & bit) {
                    xor_row_tail(rp, ri, w0);
                }
            }
            piv_col[rank + i] = w0 * 64 + bit_of_piv[i];
            piv_for_bit[bit_of_piv[i]] = ri;
        }

        rank += cnt;
        if (rank >= M) break;

        // 4c. Build 8 compact 256-entry Walsh/Gray tables for the tail [w0+1 .. W-1]
        int w_start = w0 + 1;
        int tlen = W - w_start;
        int tstride = (tlen + 1) & ~1;
        u64 *T[8];
        for (int t = 0; t < 8; t++) {
            T[t] = T_mem + (size_t)t * 256 * tstride;
            build_table_256(T[t], tstride, tlen, piv_for_bit + t * 8, w_start);
        }

        // 4d. Eliminate ALL rows A[rank .. M-1] in ONE fused pass
#ifdef MT_GF2_USE_PTHREADS
        if (use_threads > 1 && (M - rank) >= 128 && tlen >= 4) {
            pthread_mutex_lock(&pool.mu);
            pool.job.A = A;
            pool.job.r_begin = rank;
            pool.job.r_end = M;
            pool.job.w0 = w0;
            pool.job.tlen = tlen;
            pool.job.tstride = tstride;
            pool.job.piv_mask = piv_mask;
            for (int t = 0; t < 8; t++) pool.job.T[t] = T[t];
            pool.pending = pool.n_workers;
            pool.epoch++;
            pthread_cond_broadcast(&pool.cv_work);
            pthread_mutex_unlock(&pool.mu);

            long total = M - rank;
            long chunk = (total + use_threads - 1) / use_threads;
            long re = rank + chunk;
            if (re > M) re = M;
            elim_rows_8tab(A, rank, re, w0, tlen, tstride, piv_mask, T);

            pthread_mutex_lock(&pool.mu);
            while (pool.pending > 0) {
                pthread_cond_wait(&pool.cv_done, &pool.mu);
            }
            pthread_mutex_unlock(&pool.mu);
        } else
#endif
        {
            elim_rows_8tab(A, rank, M, w0, tlen, tstride, piv_mask, T);
        }
    }

#ifdef MT_GF2_USE_PTHREADS
    if (use_threads > 1) {
        pthread_mutex_lock(&pool.mu);
        pool.shutdown = 1;
        pthread_cond_broadcast(&pool.cv_work);
        pthread_mutex_unlock(&pool.mu);
        for (int t = 0; t < pool.n_workers; t++) {
            pthread_join(threads[t], NULL);
        }
        pthread_mutex_destroy(&pool.mu);
        pthread_cond_destroy(&pool.cv_work);
        pthread_cond_destroy(&pool.cv_done);
    }
#endif

    free(T_mem);

    // 5. Inspect internal redundant equations A[rank .. M-1]
    long g_cnt = 0, b_cnt = 0;
    if (stop > 0) {
        for (long r = rank; r < M; r++) {
            if (A[(size_t)r * ROW_STRIDE + NW] & 1ULL) b_cnt++;
            else g_cnt++;
            if (g_cnt + b_cnt >= stop) break;
            if (max_bad > 0 && b_cnt >= max_bad) break;
        }
    }

    // 6. Back-substitution (free vars = 0) -> particular solution out_key[0..623]
    u64 V[W];
    memset(V, 0, sizeof(V));
    V[NW] = 1ULL;
    for (int r = rank - 1; r >= 0; r--) {
        int c = piv_col[r];
        int w0 = c >> 6;
        const u64 *restrict row = A + (size_t)r * ROW_STRIDE;
        u64 acc = 0;
        for (int w = w0 + 1; w < W; w++) {
            acc ^= (row[w] & V[w]);
        }
        if (__builtin_parityll(acc)) {
            V[w0] |= 1ULL << (c & 63);
        }
    }

    uint32_t out_key[MT_N];
    z_vec_to_key(V, h_init, out_key);

    // 6b. Exact nullspace disambiguation when 1 <= d <= MAX_NULL_DIM and system is consistent (b_cnt == 0).
    //     When |w| >= thr >= 0.5 forces top bits (22..23-d) to equal bit 23 on all active positions,
    //     rank = full_rank - d; resolving the d genuine MT19937 nullspace vectors by maximizing
    //     sum |w| over active positions uniquely recovers the true MT19937 state!
    int full_rank = use[0] ? 19938 : 19937;
    int null_dim = full_rank - rank;
    if (b_cnt == 0 && null_dim >= 1 && null_dim <= MAX_NULL_DIM && M >= 19937) {
        uint8_t is_piv[NV];
        memset(is_piv, 0, sizeof(is_piv));
        for (int r = 0; r < rank; r++) is_piv[piv_col[r]] = 1;

        uint32_t deltas[MAX_NULL_DIM + 2][MT_N];
        int n_deltas = 0;
        u64 Vn[W];

        for (int fc = 0; fc < NV && n_deltas < MAX_NULL_DIM; fc++) {
            if (is_piv[fc]) continue;
            memset(Vn, 0, sizeof(Vn));
            Vn[fc >> 6] = 1ULL << (fc & 63);
            // Homogeneous back-substitution (Vn[NW] == 0); must include word w0 because fc may lie in w0!
            for (int r = rank - 1; r >= 0; r--) {
                int c = piv_col[r];
                int w0 = c >> 6;
                const u64 *restrict row = A + (size_t)r * ROW_STRIDE;
                u64 acc = 0;
                for (int w = w0; w < NW; w++) {
                    acc ^= (row[w] & Vn[w]);
                }
                if (__builtin_parityll(acc)) {
                    Vn[w0] |= 1ULL << (c & 63);
                }
            }
            uint32_t dk[MT_N];
            z_vec_to_key(Vn, h_init, dk);
            // Check whether dk affects the 19,937-bit MT19937 state (skip the 31 trivial x[0]&0x7fffffff vectors!)
            uint32_t state_or = dk[0] & 0x80000000u;
            for (int i = 1; i < MT_N; i++) state_or |= dk[i];
            if (state_or != 0) {
                memcpy(deltas[n_deltas++], dk, sizeof(dk));
            }
        }

        if (n_deltas > 0) {
            int ns = (int)(n_active < 128 ? n_active : 128);
            uint32_t base_t[128];
            uint32_t del_t[MAX_NULL_DIM][128];
            sample_mt_tempered(out_key, act_pos, ns, base_t);
            for (int i = 0; i < n_deltas; i++) {
                sample_mt_tempered(deltas[i], act_pos, ns, del_t[i]);
            }

            int best_mask = 0;
            int64_t best_score = -1;
            int total_masks = 1 << n_deltas;
            for (int mask = 0; mask < total_masks; mask++) {
                int64_t score = 0;
                for (int j = 0; j < ns; j++) {
                    uint32_t v = base_t[j];
                    int m = mask;
                    while (m) {
                        int i = __builtin_ctz(m);
                        v ^= del_t[i][j];
                        m &= m - 1;
                    }
                    int32_t centered = (int32_t)(v & 0xFFFFFFu) - 0x800000;
                    score += (centered < 0) ? -centered : centered;
                }
                if (score > best_score) {
                    best_score = score;
                    best_mask = mask;
                }
            }
            for (int i = 0; i < n_deltas; i++) {
                if ((best_mask >> i) & 1) {
                    for (int k = 0; k < MT_N; k++) out_key[k] ^= deltas[i][k];
                }
            }
        }
    }

    free(piv_col);
    free(A);

    if (use[0] == 0) {
        out_key[0] &= 0x80000000u;
    }
    if (key) {
        memcpy(key, out_key, sizeof(out_key));
    }

    // 7. Fast forward-MT19937 verification on remaining active positions act_pos[M .. n_active - 1]
    int need_more = (g_cnt + b_cnt < stop) && !(max_bad > 0 && b_cnt >= max_bad);
    if (need_more && M < n_active && rank >= 19937 - MAX_NULL_DIM) {
        uint32_t st[MT_N];
        memcpy(st, out_key, sizeof(st));
        long next_ai = M;
        long target_pos = act_pos[next_ai];
        int idx = 0;
        for (long n = 0; n < N && next_ai < n_active; n++) {
            uint32_t val;
            if (n < MT_N) {
                val = st[n];
            } else {
                int i_m623 = (idx + 1 == MT_N) ? 0 : idx + 1;
                int i_m227 = idx + MT_M;
                if (i_m227 >= MT_N) i_m227 -= MT_N;
                val = mt_step(st[idx], st[i_m623], st[i_m227]);
                st[idx] = val;
                idx++;
                if (idx == MT_N) idx = 0;
            }
            if (n == target_pos) {
                uint8_t pred = (uint8_t)((temper(val) >> 23) & 1u);
                if (pred == act_rhs[next_ai]) g_cnt++;
                else b_cnt++;
                if (g_cnt + b_cnt >= stop) break;
                if (max_bad > 0 && b_cnt >= max_bad) break;
                next_ai++;
                if (next_ai < n_active) target_pos = act_pos[next_ai];
            }
        }
    }

    free(act_pos);
    free(act_rhs);
    *good = g_cnt;
    *bad = b_cnt;
    return rank;
}

// Drop-in compatible entry point with mt2.c:
// Early bailout at max_bad = 16; uses 4 threads when compiled with -DMT_GF2_USE_PTHREADS.
int solve(const uint8_t *use, long N, long *good, long *bad, int stop, uint32_t *key) {
    return solve_ex(use, N, good, bad, stop, 16, 4, key);
}
