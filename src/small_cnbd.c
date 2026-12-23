#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int isprime(int n){ if(n<2) return 0; for(int d=2; d*d<=n; d++) if(n%d==0) return 0; return 1; }
static unsigned long long rs = 88172645463325252ULL;
static unsigned long long xr(void){ rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(int argc, char **argv) {
    int pmax = argc > 1 ? atoi(argv[1]) : 61;
    long long tries = argc > 2 ? atoll(argv[2]) : 2000000;
    for (int k = 5; k <= 12; k++) {
        for (int p = k; p <= pmax; p++) {
            if (!isprime(p)) continue;
            int g = 2;
            for (; g < p; g++) { int ok = 1, v = 1; for (int e = 1; e < p - 1; e++) { v = v * g % p; if (v == 1) { ok = 0; break; } } if (ok) break; }
            int lg[128]; int v = 1; for (int e = 0; e < p - 1; e++) { lg[v] = e; v = v * g % p; }
            for (int e = p - 1; e >= 2; e--) {
                if ((p - 1) % e || k % e || (k * (k - 1)) % e) continue;
                int found = 0, x[64], used[128];
                for (long long it = 0; it < tries && !found; it++) {
                    memset(used, 0, sizeof(used));
                    for (int j = 0; j < k; j++) { int r; do r = xr() % p; while (used[r]); used[r] = 1; x[j] = r; }
                    int ok = 1;
                    for (int gm = 1; gm <= 4 && ok; gm++) {
                        int cnt[64] = {0};
                        for (int j = 0; j < k; j++) cnt[lg[((x[(j + gm) % k] - x[j]) % p + p) % p] % e]++;
                        for (int c = 0; c < e; c++) if (cnt[c] != k / e) { ok = 0; break; }
                    }
                    if (!ok) continue;
                    int cnt[64] = {0};
                    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) if (i != j) cnt[lg[((x[j] - x[i]) % p + p) % p] % e]++;
                    for (int c = 0; c < e; c++) if (cnt[c] != k * (k - 1) / e) { ok = 0; break; }
                    if (ok) {
                        found = 1;
                        printf("%d %d %d %d %d", k, p, e, p * (p - 1) / e, g);
                        for (int j = 0; j < k; j++) printf(" %d", x[j]);
                        printf("\n"); fflush(stdout);
                    }
                }
                if (found) break;
            }
        }
    }
    return 0;
}
