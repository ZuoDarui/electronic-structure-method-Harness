/*
 * LinK exchange (Ochsenfeld, White, Head-Gordon, JCP 109, 1663 (1998)) on
 * libcint four-centre integrals.
 *
 *   Kacc_ik += w (ij|kl) D_jl     Kacc_il += w (ij|kl) D_jk
 *   Kacc_jk += w (ij|kl) D_il     Kacc_jl += w (ij|kl) D_ik
 *   K = Kacc + Kacc^T
 *
 * over unique shell quartets (I>=J, K>=L, pid(KL) <= pid(IJ)), with
 * w = 1/2 for each of I==J, K==L, IJ==KL.  pid orders canonical pairs by
 * (I, J), so pid(KL) <= pid(IJ) <=> K < I or (K == I and L <= J).
 *
 * Screening (shell level, Schwarz Q and the block max |D|):
 *   Q_IJ Q_KL max(|D_IK|, |D_IL|, |D_JK|, |D_JL|) >= tau.
 * The quartets are generated, never scanned: for bra pair IJ and X in {I,J},
 * walk Dlist(X) (shells K sorted by |D_XK| Qmax_K descending) and Qlist(K)
 * (partners L sorted by Q_KL descending), breaking as soon as the bound drops
 * below tau / Q_IJ.  Every quartet that passes is found at least once (the
 * maximal D factor couples a bra shell X to a ket shell), a per-thread stamp
 * array over ket pair ids removes duplicates.  The work per bra pair is then
 * proportional to the number of significant quartets: linear scaling for a
 * density matrix that decays with distance.
 *
 * Parallelism: one task = the bra shells of one shell group (an atom).  A
 * thread accumulates a task into a private dense window (rows: AOs of the
 * bra shells, cols: AOs reachable through Dlist/Qlist), then adds the window
 * to the shared K under row-stripe locks.  No N x N per-thread copies.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct CINTOpt CINTOpt;
extern int int2e_sph(double *out, int *dims, int *shls, int *atm, int natm,
                     int *bas, int nbas, double *env, CINTOpt *opt, double *cache);

#define ANG_OF   1
#define NCTR_OF  3
#define BAS_SLOTS 8
#define STRIPE   64

static inline int shell_dim(const int *bas, int s)
{
        return (2 * bas[s * BAS_SLOTS + ANG_OF] + 1) * bas[s * BAS_SLOTS + NCTR_OF];
}

/* Largest cache size over quartets of representative shells. */
static long max_cache(int *atm, int natm, int *bas, int nbas, double *env, CINTOpt *opt)
{
        /* one representative per (l, nprim, nctr) */
        int nrep = 0, rep[256];
        for (int s = 0; s < nbas && nrep < 256; s++) {
                int dup = 0;
                for (int r = 0; r < nrep; r++) {
                        int t = rep[r];
                        if (bas[t*BAS_SLOTS+1] == bas[s*BAS_SLOTS+1] &&
                            bas[t*BAS_SLOTS+2] == bas[s*BAS_SLOTS+2] &&
                            bas[t*BAS_SLOTS+3] == bas[s*BAS_SLOTS+3]) { dup = 1; break; }
                }
                if (!dup) rep[nrep++] = s;
        }
        long best = 0;
        int shls[4];
        for (int a = 0; a < nrep; a++)
        for (int b = 0; b < nrep; b++)
        for (int c = 0; c < nrep; c++)
        for (int d = 0; d < nrep; d++) {
                shls[0] = rep[a]; shls[1] = rep[b]; shls[2] = rep[c]; shls[3] = rep[d];
                long n = int2e_sph(NULL, NULL, shls, atm, natm, bas, nbas, env, opt, NULL);
                if (n > best) best = n;
        }
        return best + 64;
}

/* q[p] = sqrt(max_ij |(ij|ij)|) for shell pairs (pi[p], pj[p]). */
void LINKschwarz(double *q, const int *pi, const int *pj, long npair,
                 int *atm, int natm, int *bas, int nbas, double *env,
                 CINTOpt *opt, int nthreads)
{
        long cache_size = max_cache(atm, natm, bas, nbas, env, opt);
        int maxd = 0;
        for (int s = 0; s < nbas; s++) if (shell_dim(bas, s) > maxd) maxd = shell_dim(bas, s);
#pragma omp parallel num_threads(nthreads)
{
        double *cache = malloc(sizeof(double) * cache_size);
        double *eri = malloc(sizeof(double) * (size_t)maxd * maxd * maxd * maxd);
        int shls[4];
#pragma omp for schedule(dynamic, 256)
        for (long p = 0; p < npair; p++) {
                int I = pi[p], J = pj[p];
                int di = shell_dim(bas, I), dj = shell_dim(bas, J);
                shls[0] = I; shls[1] = J; shls[2] = I; shls[3] = J;
                double m = 0;
                if (int2e_sph(eri, NULL, shls, atm, natm, bas, nbas, env, opt, cache)) {
                        for (int j = 0; j < dj; j++)
                        for (int i = 0; i < di; i++) {
                                double v = fabs(eri[i + di * (j + dj * (i + di * j))]);
                                if (v > m) m = v;
                        }
                }
                q[p] = sqrt(m);
        }
        free(cache); free(eri);
}
}

typedef struct { float key; float d; int k; } DEnt;

static int cmp_dent(const void *a, const void *b)
{
        float x = ((const DEnt *)a)->key, y = ((const DEnt *)b)->key;
        return (x < y) - (x > y);         /* descending */
}

/*
 * K (nao x nao, zeroed by the caller) <- exchange of the symmetric D.
 *
 * Pair data (canonical pairs I >= J, pid order = (I, J) ascending):
 *   bptr[nbas+1], bj[npair], bq[npair]   bra pairs of shell I: J <= I
 *   qptr[nbas+1], ql[], qq[], qpid[]     all partners L of shell K with
 *                                        Q_KL, sorted by Q descending
 *   qmax[nbas]                           max_L Q_KL
 * Tasks: groups [gptr[g], gptr[g+1]) of consecutive bra shells.
 * stats (out, 8 doubles): quartets, candidates, dlist entries, max window
 * doubles, seconds dlist, seconds quartets, seconds flush+symm.
 */
void LINKbuild_k(double *K, const double *D, int nao, const int *ao_loc,
                 const int *bptr, const int *bj, const double *bq,
                 const int *qptr, const int *ql, const double *qq, const int *qpid,
                 const double *qmax, const int *gptr, int ngroup, double tau,
                 int *atm, int natm, int *bas, int nbas, double *env,
                 CINTOpt *opt, int nthreads, double *stats,
                 const double *pcen, const double *pext, const double *pfac)
{
        /* Optional distance screening (pcen != NULL), QQR-like: for pair
           centres P, Q farther apart than the pair extents,
             |(ij|kl)| ~ Q_ij f_ij Q_kl f_kl / (|P - Q| - ext_ij - ext_kl),
           f = (pi / (2 zeta))^(1/4) converts a Schwarz factor into the charge
           of a Gaussian distribution of exponent zeta.  A route (X, K) only
           computes the quartet when this estimate times its |D| passes tau;
           the stamp is set only then, so another route with a larger |D|
           can still take it. */
        double t0 = omp_get_wtime();
        long npair = bptr[nbas];
        int *shell_of = malloc(sizeof(int) * nao);
        for (int s = 0; s < nbas; s++)
                for (int a = ao_loc[s]; a < ao_loc[s + 1]; a++) shell_of[a] = s;

        /* ---- density lists ---------------------------------------------- */
        int *dptr = malloc(sizeof(int) * (nbas + 1));
        DEnt **drow = malloc(sizeof(DEnt *) * nbas);
        int *dcnt = calloc(nbas, sizeof(int));
        /* reach of shell K through Qlist: AO range [qlo, qhi) */
        int *qlo = malloc(sizeof(int) * nbas), *qhi = malloc(sizeof(int) * nbas);
        for (int s = 0; s < nbas; s++) {
                int lo = ao_loc[s], hi = ao_loc[s + 1];
                for (int m = qptr[s]; m < qptr[s + 1]; m++) {
                        int L = ql[m];
                        if (ao_loc[L] < lo) lo = ao_loc[L];
                        if (ao_loc[L + 1] > hi) hi = ao_loc[L + 1];
                }
                qlo[s] = lo; qhi[s] = hi;
        }
        double qglob = 0;
        for (int s = 0; s < nbas; s++) if (qmax[s] > qglob) qglob = qmax[s];
        int *rlo = malloc(sizeof(int) * nbas), *rhi = malloc(sizeof(int) * nbas);
#pragma omp parallel num_threads(nthreads)
{
        float *dmx = malloc(sizeof(float) * nbas);
        DEnt *tmp = malloc(sizeof(DEnt) * nbas);
#pragma omp for schedule(dynamic, 4)
        for (int X = 0; X < nbas; X++) {
                for (int s = 0; s < nbas; s++) dmx[s] = 0.f;
                for (int a = ao_loc[X]; a < ao_loc[X + 1]; a++) {
                        const double *row = D + (size_t)a * nao;
                        for (int s = 0; s < nbas; s++) {
                                float m = dmx[s];
                                for (int c = ao_loc[s]; c < ao_loc[s + 1]; c++) {
                                        float v = (float)fabs(row[c]);
                                        if (v > m) m = v;
                                }
                                dmx[s] = m;
                        }
                }
                int n = 0, lo = nao, hi = 0;
                double cut = tau / (qmax[X] > 0 ? qmax[X] : 1e300);
                for (int s = 0; s < nbas; s++) {
                        double key = (double)dmx[s] * qmax[s];
                        if (key >= cut && dmx[s] > 0) {
                                tmp[n].key = (float)key; tmp[n].d = dmx[s]; tmp[n].k = s; n++;
                                if (qlo[s] < lo) lo = qlo[s];
                                if (qhi[s] > hi) hi = qhi[s];
                        }
                }
                qsort(tmp, n, sizeof(DEnt), cmp_dent);
                drow[X] = malloc(sizeof(DEnt) * (n > 0 ? n : 1));
                memcpy(drow[X], tmp, sizeof(DEnt) * n);
                dcnt[X] = n; rlo[X] = lo; rhi[X] = hi;
        }
        free(dmx); free(tmp);
}
        long dtotal = 0;
        for (int s = 0; s < nbas; s++) dtotal += dcnt[s];
        double t1 = omp_get_wtime();

        /* ---- task windows ------------------------------------------------- */
        int *wr0 = malloc(sizeof(int) * ngroup), *wr1 = malloc(sizeof(int) * ngroup);
        int *wc0 = malloc(sizeof(int) * ngroup), *wc1 = malloc(sizeof(int) * ngroup);
        size_t maxwin = 0;
        for (int g = 0; g < ngroup; g++) {
                int r0 = nao, r1 = 0, c0 = nao, c1 = 0;
                for (int I = gptr[g]; I < gptr[g + 1]; I++) {
                        for (int p = bptr[I]; p < bptr[I + 1]; p++) {
                                int J = bj[p];
                                if (ao_loc[J] < r0) r0 = ao_loc[J];
                                if (ao_loc[J + 1] > r1) r1 = ao_loc[J + 1];
                                if (rlo[J] < c0) c0 = rlo[J];
                                if (rhi[J] > c1) c1 = rhi[J];
                        }
                        if (ao_loc[I] < r0) r0 = ao_loc[I];
                        if (ao_loc[I + 1] > r1) r1 = ao_loc[I + 1];
                        if (rlo[I] < c0) c0 = rlo[I];
                        if (rhi[I] > c1) c1 = rhi[I];
                }
                if (c1 <= c0) { c0 = 0; c1 = 1; }
                if (r1 <= r0) { r0 = 0; r1 = 1; }
                wr0[g] = r0; wr1[g] = r1; wc0[g] = c0; wc1[g] = c1;
                size_t sz = (size_t)(r1 - r0) * (c1 - c0);
                if (sz > maxwin) maxwin = sz;
        }
        int nstripe = nao / STRIPE + 1;
        omp_lock_t *locks = malloc(sizeof(omp_lock_t) * nstripe);
        for (int s = 0; s < nstripe; s++) omp_init_lock(locks + s);

        long cache_size = max_cache(atm, natm, bas, nbas, env, opt);
        int maxd = 0;
        for (int s = 0; s < nbas; s++) if (shell_dim(bas, s) > maxd) maxd = shell_dim(bas, s);
        long nquartet = 0, ncand = 0, nqqr = 0;
        double tflush = 0;

#pragma omp parallel num_threads(nthreads) reduction(+:nquartet, ncand, nqqr, tflush)
{
        double *win = malloc(sizeof(double) * (maxwin > 0 ? maxwin : 1));
        double *cache = malloc(sizeof(double) * cache_size);
        size_t m4 = (size_t)maxd * maxd * maxd * maxd, m2 = (size_t)maxd * maxd;
        double *eri = malloc(sizeof(double) * m4);
        double *blk = malloc(sizeof(double) * m2 * 8);
        double *Djl = blk, *Djk = blk + m2, *Dil = blk + 2*m2, *Dik = blk + 3*m2;
        double *Kik = blk + 4*m2, *Kil = blk + 5*m2, *Kjk = blk + 6*m2, *Kjl = blk + 7*m2;
        unsigned int *mark = calloc(npair, sizeof(unsigned int));
        int shls[4];
#pragma omp for schedule(dynamic, 1)
        for (int g = 0; g < ngroup; g++) {
                int r0 = wr0[g], c0 = wc0[g];
                int ldw = wc1[g] - c0;
                memset(win, 0, sizeof(double) * (size_t)(wr1[g] - r0) * ldw);
                for (int I = gptr[g]; I < gptr[g + 1]; I++)
                for (int p = bptr[I]; p < bptr[I + 1]; p++) {
                        int J = bj[p];
                        double qij = bq[p];
                        double thr = tau / qij;
                        unsigned int stamp = (unsigned int)(p + 1);
                        int i0 = ao_loc[I], di = ao_loc[I + 1] - i0;
                        int j0 = ao_loc[J], dj = ao_loc[J + 1] - j0;
                        for (int xs = 0; xs < 2; xs++) {
                                int X = xs == 0 ? I : J;
                                if (xs == 1 && J == I) break;
                                const DEnt *dl = drow[X];
                                int nd = dcnt[X];
                                for (int e = 0; e < nd; e++) {
                                        if (dl[e].key < thr) break;
                                        int Ks = dl[e].k;
                                        double d = dl[e].d;
                                        for (int m = qptr[Ks]; m < qptr[Ks + 1]; m++) {
                                                if (d * qq[m] < thr) break;
                                                int pid = qpid[m];
                                                ncand++;
                                                if (pid > p || mark[pid] == stamp) continue;
                                                if (pcen) {
                                                        double dx = pcen[3*p] - pcen[3*pid];
                                                        double dy = pcen[3*p+1] - pcen[3*pid+1];
                                                        double dz = pcen[3*p+2] - pcen[3*pid+2];
                                                        double rr = sqrt(dx*dx + dy*dy + dz*dz)
                                                                    - pext[p] - pext[pid];
                                                        if (rr > 0) {
                                                                double f = pfac[p] * pfac[pid] / rr;
                                                                if (f < 1 && d * qq[m] * f < thr) { nqqr++; continue; }
                                                        }
                                                }
                                                mark[pid] = stamp;
                                                int Ls = ql[m];
                                                int Kc = Ks > Ls ? Ks : Ls;
                                                int Lc = Ks > Ls ? Ls : Ks;
                                                shls[0] = I; shls[1] = J; shls[2] = Kc; shls[3] = Lc;
                                                if (!int2e_sph(eri, NULL, shls, atm, natm, bas, nbas,
                                                               env, opt, cache)) continue;
                                                nquartet++;
                                                double w = 1.0;
                                                if (I == J) w *= .5;
                                                if (Kc == Lc) w *= .5;
                                                if (pid == p) w *= .5;
                                                int k0 = ao_loc[Kc], dk = ao_loc[Kc + 1] - k0;
                                                int l0 = ao_loc[Lc], dl_ = ao_loc[Lc + 1] - l0;
                                                /* gather D blocks: Djl[j*dl+l], Djk[j*dk+k],
                                                   Dil[l*di+i], Dik[k*di+i] */
                                                for (int j = 0; j < dj; j++) {
                                                        const double *row = D + (size_t)(j0 + j) * nao;
                                                        for (int l = 0; l < dl_; l++) Djl[j*dl_+l] = row[l0+l];
                                                        for (int k = 0; k < dk; k++) Djk[j*dk+k] = row[k0+k];
                                                }
                                                for (int i = 0; i < di; i++) {
                                                        const double *row = D + (size_t)(i0 + i) * nao;
                                                        for (int l = 0; l < dl_; l++) Dil[l*di+i] = row[l0+l];
                                                        for (int k = 0; k < dk; k++) Dik[k*di+i] = row[k0+k];
                                                }
                                                memset(Kik, 0, sizeof(double) * di * dk);
                                                memset(Kil, 0, sizeof(double) * di * dl_);
                                                memset(Kjk, 0, sizeof(double) * dj * dk);
                                                memset(Kjl, 0, sizeof(double) * dj * dl_);
                                                for (int l = 0; l < dl_; l++)
                                                for (int k = 0; k < dk; k++) {
                                                        double *kik = Kik + k*di, *kil = Kil + l*di;
                                                        const double *dil = Dil + l*di, *dik = Dik + k*di;
                                                        for (int j = 0; j < dj; j++) {
                                                                const double *ev = eri + (size_t)di*(j + dj*(k + dk*l));
                                                                double djl = Djl[j*dl_+l], djk = Djk[j*dk+k];
                                                                double sjk = 0, sjl = 0;
#pragma omp simd reduction(+:sjk, sjl)
                                                                for (int i = 0; i < di; i++) {
                                                                        double v = ev[i];
                                                                        kik[i] += v * djl;
                                                                        kil[i] += v * djk;
                                                                        sjk += v * dil[i];
                                                                        sjl += v * dik[i];
                                                                }
                                                                Kjk[j*dk+k] += sjk;
                                                                Kjl[j*dl_+l] += sjl;
                                                        }
                                                }
                                                /* scatter into the window */
                                                for (int i = 0; i < di; i++) {
                                                        double *wr = win + (size_t)(i0 + i - r0) * ldw - c0;
                                                        for (int k = 0; k < dk; k++) wr[k0+k] += w * Kik[k*di+i];
                                                        for (int l = 0; l < dl_; l++) wr[l0+l] += w * Kil[l*di+i];
                                                }
                                                for (int j = 0; j < dj; j++) {
                                                        double *wr = win + (size_t)(j0 + j - r0) * ldw - c0;
                                                        for (int k = 0; k < dk; k++) wr[k0+k] += w * Kjk[j*dk+k];
                                                        for (int l = 0; l < dl_; l++) wr[l0+l] += w * Kjl[j*dl_+l];
                                                }
                                        }
                                }
                        }
                }
                /* flush the window, stripe by stripe */
                double tf = omp_get_wtime();
                int r1 = wr1[g];
                for (int s0 = r0; s0 < r1; ) {
                        int st = s0 / STRIPE;
                        int s1 = (st + 1) * STRIPE; if (s1 > r1) s1 = r1;
                        omp_set_lock(locks + st);
                        for (int r = s0; r < s1; r++) {
                                double *dst = K + (size_t)r * nao + c0;
                                const double *src = win + (size_t)(r - r0) * ldw;
#pragma omp simd
                                for (int c = 0; c < ldw; c++) dst[c] += src[c];
                        }
                        omp_unset_lock(locks + st);
                        s0 = s1;
                }
                tflush += omp_get_wtime() - tf;
        }
        free(win); free(cache); free(eri); free(blk); free(mark);
}
        double t2 = omp_get_wtime();
        /* K <- Kacc + Kacc^T, tile by tile */
        const int T = 64;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int bi = 0; bi < nao; bi += T) {
                int ei = bi + T < nao ? bi + T : nao;
                for (int bj0 = 0; bj0 <= bi; bj0 += T) {
                        int ej = bj0 + T < nao ? bj0 + T : nao;
                        for (int i = bi; i < ei; i++) {
                                int jend = bj0 == bi ? i + 1 : ej;
                                for (int j = bj0; j < jend; j++) {
                                        double s = K[(size_t)i * nao + j] + K[(size_t)j * nao + i];
                                        K[(size_t)i * nao + j] = s;
                                        K[(size_t)j * nao + i] = s;
                                }
                        }
                }
        }
        double t3 = omp_get_wtime();
        for (int s = 0; s < nstripe; s++) omp_destroy_lock(locks + s);
        for (int s = 0; s < nbas; s++) free(drow[s]);
        free(locks); free(wr0); free(wr1); free(wc0); free(wc1);
        free(drow); free(dcnt); free(dptr); free(qlo); free(qhi); free(rlo); free(rhi);
        free(shell_of);
        if (stats) {
                stats[0] = (double)nquartet; stats[1] = (double)ncand;
                stats[2] = (double)dtotal; stats[3] = (double)maxwin;
                stats[4] = t1 - t0; stats[5] = t2 - t1; stats[6] = t3 - t2 + tflush / nthreads;
                stats[7] = tflush; stats[8] = (double)nqqr;
        }
        (void)qglob;
}
