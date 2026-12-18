/* kcount.c: count the shell quartets gpu4pyscf's RYS_build_k evaluates and sum model FLOPs.
 *
 * Screening (gpu4pyscf 1.9 scf/jk.py _VHFOpt.get_k -> RYS_build_k, log space):
 *   q_ij + q_kl + max(d_ik, d_il, d_jk, d_jl) > log_cutoff
 * q = log Schwarz estimate of the pair (bas_pair_cache), d = log absmax of the density block in the
 * sorted, decontracted Cartesian basis (condense('absmax', C D C^T)).
 * Unique quartets only (create_tasks.cu): bas_kl <= bas_ij with bas = ish*nbas + jsh over the tril
 * pair list (i >= j, k >= l); the quartet also needs q_ij + q_kl >= log_cutoff (dm_penalty gate is
 * implied by the density test).  Digestion: 4 K updates per integral (vik, vil, vjk, vjl), 2 if ish == jsh.
 * The quartets are generated LinK-style (never all pairs x pairs): for bra pair ij, X in {i, j},
 * Y in the list of X sorted by d_XY (descending), Z in the pair list of Y sorted by q_YZ (descending);
 * a stamp array removes duplicates (a quartet can be reached from up to 4 (X, Y) combinations).
 *
 * out[0] quartets, [1] integral FLOPs, [2] digestion FLOPs, [3] primitive quartets,
 *    [4] primitive Cartesian integrals, [5] contracted Cartesian integrals, [6] candidate visits
 * hist_n / hist_f [13]: quartets / total FLOPs by L = li + lj + lk + ll.
 */
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct { float q; int pid; int z; } partner_t;
typedef struct { float d; int y; } dent_t;

static int cmp_partner(const void *a, const void *b) {
    float x = ((const partner_t *)a)->q, y = ((const partner_t *)b)->q;
    return (x < y) - (x > y);
}
static int cmp_dent(const void *a, const void *b) {
    float x = ((const dent_t *)a)->d, y = ((const dent_t *)b)->d;
    return (x < y) - (x > y);
}

int kcount(int nsh, int npair, const int *pi, const int *pj, const float *q,
           const float *dcond, const int *lsh, const int *npsh, const double *prim_cost,
           float logcut, int nthreads, double *out, double *hist_n, double *hist_f)
{
    if (nthreads > 0) omp_set_num_threads(nthreads);
    long *poff = calloc((size_t)nsh + 1, sizeof(long));
    for (int p = 0; p < npair; p++) { poff[pi[p] + 1]++; if (pi[p] != pj[p]) poff[pj[p] + 1]++; }
    for (int s = 0; s < nsh; s++) poff[s + 1] += poff[s];
    partner_t *part = malloc(sizeof(partner_t) * (poff[nsh] > 0 ? poff[nsh] : 1));
    long *fill = calloc((size_t)nsh, sizeof(long));
    for (int p = 0; p < npair; p++) {
        int i = pi[p], j = pj[p];
        part[poff[i] + fill[i]++] = (partner_t){q[p], p, j};
        if (i != j) part[poff[j] + fill[j]++] = (partner_t){q[p], p, i};
    }
    free(fill);
    float *qmax = malloc(sizeof(float) * nsh);
    float qmaxall = -1e30f;
#pragma omp parallel for schedule(dynamic, 64)
    for (int s = 0; s < nsh; s++) {
        long n = poff[s + 1] - poff[s];
        if (n > 1) qsort(part + poff[s], n, sizeof(partner_t), cmp_partner);
        qmax[s] = n > 0 ? part[poff[s]].q : -1e30f;
    }
    for (int s = 0; s < nsh; s++) if (qmax[s] > qmaxall) qmaxall = qmax[s];

    /* density lists: Y with d_XY + qmax[Y] + qmaxall > logcut (q_ij <= qmaxall) */
    long *doff = calloc((size_t)nsh + 1, sizeof(long));
#pragma omp parallel for schedule(dynamic, 64)
    for (int x = 0; x < nsh; x++) {
        long c = 0; const float *row = dcond + (size_t)x * nsh;
        for (int y = 0; y < nsh; y++) if (row[y] + qmax[y] + qmaxall > logcut) c++;
        doff[x + 1] = c;
    }
    for (int s = 0; s < nsh; s++) doff[s + 1] += doff[s];
    dent_t *dl = malloc(sizeof(dent_t) * (doff[nsh] > 0 ? doff[nsh] : 1));
#pragma omp parallel for schedule(dynamic, 64)
    for (int x = 0; x < nsh; x++) {
        long c = doff[x]; const float *row = dcond + (size_t)x * nsh;
        for (int y = 0; y < nsh; y++) if (row[y] + qmax[y] + qmaxall > logcut) dl[c++] = (dent_t){row[y], y};
        if (doff[x + 1] - doff[x] > 1) qsort(dl + doff[x], doff[x + 1] - doff[x], sizeof(dent_t), cmp_dent);
    }

    int nf[8]; for (int l = 0; l < 8; l++) nf[l] = (l + 1) * (l + 2) / 2;
    double tq = 0, tfi = 0, tfd = 0, tpq = 0, tpi = 0, tci = 0, tv = 0;
    double hn[13] = {0}, hf[13] = {0};
#pragma omp parallel
    {
        int *stamp = malloc(sizeof(int) * (npair > 0 ? npair : 1));
        for (int p = 0; p < npair; p++) stamp[p] = -1;
        double lq = 0, lfi = 0, lfd = 0, lpq = 0, lpi = 0, lci = 0, lv = 0;
        double lhn[13] = {0}, lhf[13] = {0};
#pragma omp for schedule(dynamic, 256)
        for (int p = 0; p < npair; p++) {
            int i = pi[p], j = pj[p];
            float thr = logcut - q[p];
            long bij = (long)i * nsh + j;
            int li = lsh[i], lj = lsh[j];
            double npij = (double)npsh[i] * npsh[j];
            int nfij = nf[li] * nf[lj];
            int xs[2] = {i, j};
            int nx = (i == j) ? 1 : 2;
            for (int ix = 0; ix < nx; ix++) {
                int X = xs[ix];
                for (long e = doff[X]; e < doff[X + 1]; e++) {
                    float d = dl[e].d;
                    if (d + qmaxall <= thr) break;
                    int Y = dl[e].y;
                    if (d + qmax[Y] <= thr) continue;
                    float lim = thr - d;
                    for (long t = poff[Y]; t < poff[Y + 1]; t++) {
                        if (part[t].q <= lim) break;
                        lv += 1;
                        int pid = part[t].pid;
                        if (stamp[pid] == p) continue;
                        int k = pi[pid], l = pj[pid];
                        if ((long)k * nsh + l > bij || part[t].q + q[p] < logcut) continue;
                        stamp[pid] = p;
                        int lk = lsh[k], ll = lsh[l];
                        double npr = npij * npsh[k] * npsh[l];
                        double nfq = (double)nfij * nf[lk] * nf[ll];
                        double fi = prim_cost[((li * 5 + lj) * 5 + lk) * 5 + ll] * npr;
                        double fd = (i == j ? 4.0 : 8.0) * nfq;
                        int L = li + lj + lk + ll;
                        lq += 1; lfi += fi; lfd += fd; lpq += npr; lpi += npr * nfq; lci += nfq;
                        lhn[L] += 1; lhf[L] += fi + fd;
                    }
                }
            }
        }
#pragma omp critical
        {
            tq += lq; tfi += lfi; tfd += lfd; tpq += lpq; tpi += lpi; tci += lci; tv += lv;
            for (int L = 0; L < 13; L++) { hn[L] += lhn[L]; hf[L] += lhf[L]; }
        }
        free(stamp);
    }
    out[0] = tq; out[1] = tfi; out[2] = tfd; out[3] = tpq; out[4] = tpi; out[5] = tci; out[6] = tv;
    for (int L = 0; L < 13; L++) { hist_n[L] = hn[L]; hist_f[L] = hf[L]; }
    free(poff); free(part); free(qmax); free(doff); free(dl);
    return 0;
}
