/*
 * Times the deployed Random Forest (the SAME plain-C uav_model.h that runs on the ESP32)
 * on the Raspberry Pi gateway, over all 3,141 recorded windows.
 *
 * Build and run on the Pi (from the repository root):
 *   gcc -O2 -o model_bench revision_kit/model_bench_pi.c -I firmware/uav_classifier
 *   ./model_bench results/esp32_export/test_rows.csv 100
 * (or with the files side by side:  gcc -O2 -o model_bench model_bench_pi.c -I .  &&  ./model_bench test_rows.csv 100)
 *
 * For every window: checks that the C label equals the Python label, then times one call of
 * uav_predict() with clock_gettime(CLOCK_MONOTONIC), PASSES times (default 100), after one warm-up pass.
 * Prints median / p95 / p99 / max per call (microseconds) and writes model_bench_summary.txt.
 * These are Raspberry Pi 4 timings of the deployed model, NOT ESP32 timings.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "uav_model.h"

#define MAXROWS 4000

static float X[MAXROWS][UAV_N_FEATURES];
static int PY[MAXROWS];

static int cls_index(const char *s) {
    for (int k = 0; k < UAV_N_CLASSES; k++) if (strcmp(s, UAV_CLASS_NAMES[k]) == 0) return k;
    return -1;
}
static float enc(int col, const char *t) {
    const char **tab; int n;
    if (col == 10)      { tab = UAV_PACKET_TYPE; n = UAV_N_PACKET_TYPE; }
    else if (col == 11) { tab = UAV_FLIGHT_MODE; n = UAV_N_FLIGHT_MODE; }
    else                { tab = UAV_GPS_STATUS;  n = UAV_N_GPS_STATUS; }
    int fb = n - 1;
    for (int i = 0; i < n; i++) if (strcmp(tab[i], "UNKNOWN") == 0) fb = i;
    return uav_encode(t, tab, n, fb);
}
static int cmpd(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0);
}
static double now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "test_rows.csv";
    int passes = argc > 2 ? atoi(argv[2]) : 100;
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return 1; }
    char line[1024];
    if (!fgets(line, sizeof line, f)) return 1;        /* header: 13 features, label, run_id, python_prediction */
    int n = 0;
    while (n < MAXROWS && fgets(line, sizeof line, f)) {
        char *tok = strtok(line, ",\r\n");
        for (int c = 0; c < 16 && tok; c++, tok = strtok(NULL, ",\r\n")) {
            if (c < 10) X[n][c] = (float)atof(tok);
            else if (c < 13) X[n][c] = enc(c, tok);
            else if (c == 15) PY[n] = cls_index(tok);
        }
        n++;
    }
    fclose(f);

    int same = 0;
    volatile int sink = 0;
    for (int i = 0; i < n; i++) { int p = uav_predict(X[i], NULL); same += (p == PY[i]); sink += p; }  /* parity + warm-up */

    double *t = malloc(sizeof(double) * (size_t)n * passes);
    long m = 0;
    for (int p = 0; p < passes; p++)
        for (int i = 0; i < n; i++) {
            double a = now_us();
            sink += uav_predict(X[i], NULL);
            t[m++] = now_us() - a;
        }
    /* clock overhead (empty interval), to subtract nothing but report it */
    double ov[10000];
    for (int i = 0; i < 10000; i++) { double a = now_us(); ov[i] = now_us() - a; }
    qsort(ov, 10000, sizeof(double), cmpd);
    qsort(t, m, sizeof(double), cmpd);
    double sum = 0; for (long i = 0; i < m; i++) sum += t[i];

    char out[1024];
    snprintf(out, sizeof out,
        "Deployed Random Forest (uav_model.h, 15 trees) on this host - NOT an ESP32 timing\n"
        "Windows               : %d, C label = Python label on %d (%.4f)\n"
        "Timed calls           : %ld (%d passes, after one warm-up pass)\n"
        "uav_predict() per call: median %.3f us | p95 %.3f | p99 %.3f | max %.3f | mean %.3f us\n"
        "Clock overhead        : median %.3f us (included in the values above)\n",
        n, same, (double)same / n, m, passes,
        t[m / 2], t[(long)(0.95 * (m - 1))], t[(long)(0.99 * (m - 1))], t[m - 1], sum / m, ov[5000]);
    fputs(out, stdout);
    FILE *s = fopen("model_bench_summary.txt", "w");
    if (s) { fputs(out, s); fclose(s); }
    free(t);
    return sink == -1;
}
