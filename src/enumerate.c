#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int k, a[32], cnt[32], N[5];
static long long Q;
static int *idx;
static int nfeat = 0, cap = 0;
static int (*feat)[5];
static char (*rep)[32];
static long long leaves = 0;

static void leaf(void) {
    int W[5];
    leaves++;
    for (int m = 1; m <= 4; m++) {
        W[m] = N[m];
        for (int j = 0; j < m; j++) if (a[j] == a[j - m + k]) W[m]++;
    }
    long long K1 = k + 1;
    long long key = ((((long long)W[1] * K1 + W[2]) * K1 + W[3]) * K1 + W[4]) * ((long long)k * k + 1) + Q;
    if (idx[key] < 0) {
        if (nfeat == cap) {
            cap = cap ? 2 * cap : 1024;
            feat = realloc(feat, sizeof(*feat) * cap);
            rep = realloc(rep, sizeof(*rep) * cap);
        }
        idx[key] = nfeat;
        feat[nfeat][0] = W[1]; feat[nfeat][1] = W[2]; feat[nfeat][2] = W[3]; feat[nfeat][3] = W[4]; feat[nfeat][4] = (int)Q;
        for (int j = 0; j < k; j++) rep[nfeat][j] = 'a' + a[j];
        rep[nfeat][k] = 0;
        nfeat++;
    }
}

static void rec(int i, int mx) {
    if (i == k) { leaf(); return; }
    for (int v = 0; v <= mx + 1; v++) {
        a[i] = v;
        int d[5] = {0, 0, 0, 0, 0};
        for (int m = 1; m <= 4; m++) if (i - m >= 0 && a[i - m] == v) { N[m]++; d[m] = 1; }
        Q += 2 * cnt[v] + 1; cnt[v]++;
        rec(i + 1, v > mx ? v : mx);
        cnt[v]--; Q -= 2 * cnt[v] + 1;
        for (int m = 1; m <= 4; m++) N[m] -= d[m];
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s k outfile\n", argv[0]); return 1; }
    k = atoi(argv[1]);
    long long K1 = k + 1;
    long long size = K1 * K1 * K1 * K1 * ((long long)k * k + 1);
    idx = malloc(sizeof(int) * size);
    memset(idx, -1, sizeof(int) * size);
    a[0] = 0; cnt[0] = 1; Q = 1;
    rec(1, 0);
    FILE *f = fopen(argv[2], "w");
    for (int s = 0; s < nfeat; s++)
        fprintf(f, "%d %d %d %d %d %s\n", feat[s][0], feat[s][1], feat[s][2], feat[s][3], feat[s][4], rep[s]);
    fclose(f);
    fprintf(stderr, "k=%d sequences=%lld features=%d\n", k, leaves, nfeat);
    return 0;
}
