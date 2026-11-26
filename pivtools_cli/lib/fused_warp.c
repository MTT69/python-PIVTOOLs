/*
 * fused_warp.c — Fused symmetric image warp for predictor-corrector PIV.
 *
 * Combines predictor upsampling + symmetric coordinate map + image warp (bicubic,
 * Lanczos-3 or Lanczos-4) into a single OpenMP-parallel pass over output pixels.
 *
 * Build (MSVC):
 *   cl /O2 /std:c11 /openmp:experimental /MT /LD fused_warp.c /Fe:libfusedwarp.dll
 */

#define _USE_MATH_DEFINES   /* M_PI on MSVC — must precede any <math.h> include */

#include "fused_warp.h"
#include "common.h"
#include "simd_warp.h"

#include <stdlib.h>
#include <math.h>
#include <omp.h>

/* ─────────────────────────────────────────────────────────────────────────── */
/* Implementation selector (scalar reference vs SIMD), mirroring the            */
/* bulkxcorr2d_set_timing_enabled flag pattern. Lets a single built .so run     */
/* either path so the test suite can assert scalar==SIMD equivalence and the    */
/* microbenchmark can A/B them. Default = SIMD. Callers read it into a local     */
/* once, before the OpenMP region — never per-iteration (volatile + thread-safe).*/
/* ─────────────────────────────────────────────────────────────────────────── */
static volatile int g_warp_impl = 1;   /* 0 = scalar reference, 1 = SIMD */
EXPORT void fused_warp_set_impl(int impl) { g_warp_impl = impl ? 1 : 0; }
EXPORT int  fused_warp_get_impl(void)     { return g_warp_impl; }

/* ─────────────────────────────────────────────────────────────────────────── */
/* Helpers                                                                     */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Branchless Keys bicubic image weights (a = -0.75, matches cv2.INTER_CUBIC) */
/*                                                                             */
/* For fractional position d in [0,1), computes the 4 weights at stencil      */
/* offsets -1, 0, +1, +2 from floor.  Eliminates branches and fabsf from      */
/* the general keys_weight() by exploiting the known |t| ranges:              */
/*   w[0]: |t| = 1+d  in [1,2)  — outer lobe                                */
/*   w[1]: |t| = d    in [0,1)  — inner lobe                                */
/*   w[2]: |t| = 1-d  in (0,1]  — inner lobe                                */
/*   w[3]: |t| = 2-d  in (1,2]  — outer lobe                                */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline void keys_weights_4(float d, float w[4]) {
    float s0 = 1.0f + d;     /* |t| for stencil offset -1 */
    float q2 = 1.0f - d;     /* |t| for stencil offset +1 */
    float s3 = 2.0f - d;     /* |t| for stencil offset +2 */

    /* Inner lobe: (1.25*|t| - 2.25)*|t|^2 + 1   [a+2=1.25, a+3=2.25] */
    w[1] = (1.25f * d  - 2.25f) * d  * d  + 1.0f;
    w[2] = (1.25f * q2 - 2.25f) * q2 * q2 + 1.0f;

    /* Outer lobe: -0.75*|t|^3 + 3.75*|t|^2 - 6*|t| + 3 */
    w[0] = ((-0.75f * s0 + 3.75f) * s0 - 6.0f) * s0 + 3.0f;
    w[3] = ((-0.75f * s3 + 3.75f) * s3 - 6.0f) * s3 + 3.0f;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Keys weights for the predictor upsampling (a = -0.5)                        */
/*                                                                             */
/* The predictor is a smooth displacement field on the coarse window grid.     */
/* Keys a = -0.5 is the member of the family that is exact on a linear field   */
/* (approximation order three; Thevenaz, Blu & Unser 2000, "Interpolation      */
/* revisited"); a = -0.75 misses a line by up to 0.047 node spacings, a        */
/* displacement error proportional to the velocity gradient. The add-back      */
/* sampler in predictor_interp.py uses the same a: change both together.       */
/* Same stencil and |t| ranges as keys_weights_4.                              */
/* ─────────────────────────────────────────────────────────────────────────── */

#define PREDICTOR_KEYS_A (-0.5f)

static inline void keys_weights_pred(float d, float w[4]) {
    const float a = PREDICTOR_KEYS_A;
    float s0 = 1.0f + d;     /* |t| for stencil offset -1 */
    float q2 = 1.0f - d;     /* |t| for stencil offset +1 */
    float s3 = 2.0f - d;     /* |t| for stencil offset +2 */

    /* Inner lobe: ((a+2)*|t| - (a+3))*|t|^2 + 1 */
    w[1] = ((a + 2.0f) * d  - (a + 3.0f)) * d  * d  + 1.0f;
    w[2] = ((a + 2.0f) * q2 - (a + 3.0f)) * q2 * q2 + 1.0f;

    /* Outer lobe: ((a*|t| - 5a)*|t| + 8a)*|t| - 4a */
    w[0] = ((a * s0 + (-5.0f * a)) * s0 + 8.0f * a) * s0 + (-4.0f * a);
    w[3] = ((a * s3 + (-5.0f * a)) * s3 + 8.0f * a) * s3 + (-4.0f * a);
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Pixels the warp has no data for                                             */
/*                                                                             */
/* A sample point outside the frame, [0, H-1] x [0, W-1], has no data: the     */
/* sample is NaN. For a point inside the frame whose stencil reaches past the  */
/* edge, the taps outside take the nearest edge pixel (replicate), so a point  */
/* at the frame edge reproduces the edge pixel. A NaN pixel in the input (a    */
/* masked pixel) reaches every output whose stencil covers it through the      */
/* weighted sum, so the output is NaN there too; this relies on IEEE NaN       */
/* propagation, which -ffast-math or /fp:fast would break (the build keeps     */
/* both off, and a test checks it). The correlator leaves NaN pixels out of    */
/* both windows.                                                               */
/* ─────────────────────────────────────────────────────────────────────────── */

/* 1 when (fy, fx) lies inside the frame. Written as a positive test so that a
   NaN coordinate also counts as outside. */
static inline int sample_point_in_frame(float fy, float fx, int H, int W) {
    return fy >= 0.0f && fy <= (float)(H - 1) && fx >= 0.0f && fx <= (float)(W - 1);
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Bicubic sample from image (no data outside the frame, see above)            */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline float bicubic_sample(const float *img, float fy, float fx, int H, int W,
                                   int use_simd) {
    /* CSE: store floorf result to avoid MSVC calling it twice */
    float fy_floor = floorf(fy);
    float fx_floor = floorf(fx);
    int iy = (int)fy_floor - 1;
    int ix = (int)fx_floor - 1;
    float dy = fy - fy_floor;
    float dx = fx - fx_floor;
    float wy[4], wx[4];
    float val = 0.0f;
    int m, n, row, col;

    keys_weights_4(dy, wy);
    keys_weights_4(dx, wx);

    /* Interior fast path (impl=1): the whole 4x4 stencil is in bounds, so the
       per-tap bounds checks are provably dead. Same tap order (m outer, n inner)
       and same products as the border path → bit-identical, just branchless. This
       is the loop the SIMD path vectorises. impl=0 forces the bounds-checked path
       everywhere — the scalar reference oracle. */
    if (use_simd && iy >= 0 && iy + 3 < H && ix >= 0 && ix + 3 < W) {
        val = bicubic_sample_interior(img, wy, wx, iy, ix, W);
    } else {
        if (!sample_point_in_frame(fy, fx, H, W)) return NAN;
        for (m = 0; m < 4; m++) {
            row = clampi(iy + m, 0, H - 1);      /* replicate the edge */
            for (n = 0; n < 4; n++) {
                col = clampi(ix + n, 0, W - 1);
                val += wy[m] * wx[n] * img[row * W + col];
            }
        }
    }
    return val;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Lanczos-a windowed sinc kernels: a = 3 (6x6 stencil) and a = 4 (8x8)        */
/*                                                                             */
/* L(x) = sinc(x) * sinc(x/a)  for |x| < a                                   */
/*       = 0                    for |x| >= a                                   */
/*       = 1                    for |x| ≈ 0                                    */
/*                                                                             */
/* The 2a taps sit at offsets -(a-1) .. +a from floor(position). The truncated */
/* sinc's weights do not sum to 1 (Lanczos-3: 0.9943 at a half-pixel), so each */
/* set is divided by its sum: a constant image comes back unchanged, and the   */
/* k-space noise floor, which assumes normalised weights, matches the warp.    */
/* Predictor upsampling uses Keys a = -0.5 (keys_weights_pred) in every image  */
/* mode: smooth displacement fields don't benefit from Lanczos's sharper        */
/* frequency response.                                                         */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline float lanczos_weight(float t, int a) {
    float at = fabsf(t);
    if (at < 1e-6f) return 1.0f;
    if (at >= (float)a) return 0.0f;
    float pi_t = (float)M_PI * at;
    float pi_t_a = pi_t / (float)a;
    return (sinf(pi_t) / pi_t) * (sinf(pi_t_a) / pi_t_a);
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Lanczos weight LUT                                                          */
/*                                                                             */
/* Precompute the 2a normalised weights at LANCZOS_LUT_SIZE + 1 uniformly      */
/* spaced fractional positions d in [0, 1]. At runtime each pixel does a table */
/* lookup + lerp instead of 4a sinf calls. Each row is normalised in double    */
/* precision; a lerp between two rows that each sum to 1 also sums to 1, so    */
/* the runtime weights stay normalised to float rounding.                      */
/*                                                                             */
/* Table size: 4097 × 2a × 4 bytes = 96 KB (a = 3) or 128 KB (a = 4), in L2.   */
/* Both tables are built once per process, on the first Lanczos warp call.     */
/* ─────────────────────────────────────────────────────────────────────────── */

/* Steps per pixel. The lerp between 1/4096 px rows departs from the exact
   weights by <= 7.4e-4 grey on 0..255 images (Lanczos-4), far below the float32
   warp round-off on real images, at a table that still fits in L2. */
#define LANCZOS_LUT_SIZE 4096
#define LANCZOS3_RADIUS 3
#define LANCZOS4_RADIUS 4

/* lut holds (LANCZOS_LUT_SIZE + 1) rows of 2 * radius floats. */
static void build_lanczos_lut(float *lut, int radius) {
    int taps = 2 * radius;
    int i, k;
    for (i = 0; i <= LANCZOS_LUT_SIZE; i++) {
        float d = (float)i / (float)LANCZOS_LUT_SIZE;
        float *row = lut + (size_t)i * taps;
        double sum = 0.0;
        for (k = 0; k < taps; k++) {
            row[k] = lanczos_weight(d - (float)(k - (radius - 1)), radius);
            sum += (double)row[k];
        }
        for (k = 0; k < taps; k++) {
            row[k] = (float)((double)row[k] / sum);
        }
    }
}

static inline void lanczos_weights_lut(float d, const float *lut, int taps, float *w) {
    float pos = d * (float)LANCZOS_LUT_SIZE;
    int idx = (int)pos;
    float frac = pos - (float)idx;
    int k;
    /* d = fy - floorf(fy) is exact and < 1 for finite fy, so idx <= LUT_SIZE - 1
       always; the guard only keeps d = 1 on the table: the last row, frac = 1. */
    if (idx >= LANCZOS_LUT_SIZE) { idx = LANCZOS_LUT_SIZE - 1; frac = 1.0f; }
    const float *lo = lut + (size_t)idx * taps;
    const float *hi = lo + taps;
    for (k = 0; k < taps; k++) {
        w[k] = lo[k] + frac * (hi[k] - lo[k]);
    }
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Lanczos sample from image, no data outside the frame (LUT-accelerated)      */
/*                                                                             */
/* radius is a literal 3 or 4 at every call site (warp_row_lanczos_radius), so */
/* after inlining the tap loops and the interior-sampler choice are fixed.     */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline float lanczos_sample(const float *img, float fy, float fx,
                                   int H, int W, const float *lut, int radius,
                                   int use_simd) {
    int taps = 2 * radius;
    float fy_floor = floorf(fy);
    float fx_floor = floorf(fx);
    int iy = (int)fy_floor - (radius - 1);   /* stencil starts at floor-(a-1) */
    int ix = (int)fx_floor - (radius - 1);
    float dy = fy - fy_floor;
    float dx = fx - fx_floor;
    float wy[2 * LANCZOS4_RADIUS], wx[2 * LANCZOS4_RADIUS];
    float val = 0.0f;
    int m, n, row, col;

    lanczos_weights_lut(dy, lut, taps, wy);
    lanczos_weights_lut(dx, lut, taps, wx);

    /* Interior fast path (impl=1): whole stencil in bounds → explicit-SIMD
       sampler (simd_warp.h). impl=0 forces the bounds-checked path — the scalar
       reference. */
    if (use_simd && iy >= 0 && iy + taps - 1 < H && ix >= 0 && ix + taps - 1 < W) {
        if (radius == LANCZOS4_RADIUS) {
            return lanczos4_sample_interior(img, wy, wx, iy, ix, W);
        }
        return lanczos3_sample_interior(img, wy, wx, iy, ix, W);
    }

    if (!sample_point_in_frame(fy, fx, H, W)) return NAN;
    for (m = 0; m < taps; m++) {
        row = clampi(iy + m, 0, H - 1);          /* replicate the edge */
        for (n = 0; n < taps; n++) {
            col = clampi(ix + n, 0, W - 1);
            val += wy[m] * wx[n] * img[row * W + col];
        }
    }
    return val;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Keys (a = -0.5) predictor interpolation with precomputed y-weights, both  */
/* fields at once.                                                             */
/*                                                                             */
/* The predictor y-index (fiy) is constant for all columns in a row, so the   */
/* caller precomputes the 4 y-weights and base row index once per row.         */
/* Only the x-weights vary per pixel — saves 8 keys_weights_pred evals/pixel. */
/* The dy and dx predictor fields are sampled at the SAME (fx, iy_base), so   */
/* the floorf/x-weights/clamped indices are computed once and both fields      */
/* accumulate in one 4×4 pass (they only differ in the base pointer). The     */
/* per-field FP op order matches the old single-field helper exactly —        */
/* bit-identical results, ~half the Phase A index/weight work.                 */
/* Uses BORDER_REPLICATE (clampi) for predictor grid boundaries.               */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline void bicubic_pred_wy_pair(
    const float *pred_a, const float *pred_b, const float *wy, int iy_base,
    float fx, int nPY, int nPX, float *out_a, float *out_b
) {
    float fx_floor = floorf(fx);
    int ix = (int)fx_floor - 1;
    float dx = fx - fx_floor;
    float wx[4];
    float val_a = 0.0f;
    float val_b = 0.0f;
    int m, n, row, col;

    keys_weights_pred(dx, wx);

    for (m = 0; m < 4; m++) {
        row = clampi(iy_base + m, 0, nPY - 1);  /* BORDER_REPLICATE */
        for (n = 0; n < 4; n++) {
            col = clampi(ix + n, 0, nPX - 1);
            float w = wy[m] * wx[n];
            int idx = row * nPX + col;
            val_a += w * pred_a[idx];
            val_b += w * pred_b[idx];
        }
    }
    *out_a = val_a;
    *out_b = val_b;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* 1D linear lookup: map pixel coordinate to fractional predictor index        */
/*                                                                             */
/* Equivalent to np.interp(pixel_coords, ctrs, arange(len(ctrs)))             */
/* with clamp (BORDER_REPLICATE) outside the centre range.                     */
/* ─────────────────────────────────────────────────────────────────────────── */

static void build_pred_index_lut(
    float *lut,          /* output: lut[N] fractional predictor indices */
    int N,               /* number of pixels (H or W) */
    const float *ctrs,   /* window centres, length nC, assumed sorted strictly ascending */
    int nC               /* number of centres */
) {
    int p, seg;
    float coord, denom, t;

    if (nC == 1) {
        /* Single centre: all pixels map to index 0 */
        for (p = 0; p < N; p++) {
            lut[p] = 0.0f;
        }
        return;
    }

    seg = 0;  /* current segment index */
    for (p = 0; p < N; p++) {
        coord = (float)p;

        /* Clamp below first centre */
        if (coord <= ctrs[0]) {
            lut[p] = 0.0f;
            continue;
        }
        /* Clamp above last centre */
        if (coord >= ctrs[nC - 1]) {
            lut[p] = (float)(nC - 1);
            continue;
        }

        /* Advance segment until we bracket coord */
        while (seg < nC - 2 && ctrs[seg + 1] < coord) {
            seg++;
        }

        /* Guard against equal consecutive centres (division by zero) */
        denom = ctrs[seg + 1] - ctrs[seg];
        if (denom < 1e-12f) {
            lut[p] = (float)seg;
            continue;
        }

        /* Linear interpolation within segment */
        t = (coord - ctrs[seg]) / denom;
        lut[p] = (float)seg + t;
    }
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Per-row warp kernels — single source of truth for the inner loop, shared by  */
/* both the single-pair and batch entry points. The Phase A (predictor interp) / */
/* B (symmetric coords) / C (image sample) arithmetic is byte-for-byte the prior  */
/* inline bodies; the only parameterisation is the image / predictor / output     */
/* base pointers, so SIMD added here lands in every call site at once.            */
/* ─────────────────────────────────────────────────────────────────────────── */

static inline void warp_row_bicubic(
    const float *img_a, const float *img_b,
    float *out_a, float *out_b,
    const float *pred_dy, const float *pred_dx,
    const float *pred_idx_x, const float *pred_wy, int pred_iy_base,
    int i, int H, int W, int nPY, int nPX, int use_simd, int round_shifts
) {
    int j;
    for (j = 0; j < W; j++) {
        float fix = pred_idx_x[j];
        int idx = i * W + j;

        /* Phase A: interpolate both predictor fields in one pass
           (y-weights precomputed by caller) */
        float dense_dy, dense_dx;
        bicubic_pred_wy_pair(pred_dy, pred_dx, pred_wy, pred_iy_base, fix, nPY, nPX,
                             &dense_dy, &dense_dx);

        /* Phase B: symmetric warp coordinates. Optional predictor rounding:
           integer half-shifts per frame -> pure pixel shift, no sub-pixel
           interpolation anywhere in the image (P_noise = 1 in the fitter). */
        float half_dy = 0.5f * dense_dy;
        float half_dx = 0.5f * dense_dx;
        if (round_shifts) {
            half_dy = roundf(half_dy);
            half_dx = roundf(half_dx);
        }

        /* Phase C: bicubic image sample */
        out_a[idx] = bicubic_sample(img_a, (float)i - half_dy, (float)j - half_dx, H, W, use_simd);
        out_b[idx] = bicubic_sample(img_b, (float)i + half_dy, (float)j + half_dx, H, W, use_simd);
    }
}

static inline void warp_row_lanczos(
    const float *img_a, const float *img_b,
    float *out_a, float *out_b,
    const float *pred_dy, const float *pred_dx,
    const float *pred_idx_x, const float *pred_wy, int pred_iy_base,
    int i, int H, int W, int nPY, int nPX,
    const float *lut, int radius, int use_simd, int round_shifts
) {
    int j;
    for (j = 0; j < W; j++) {
        float fix = pred_idx_x[j];
        int idx = i * W + j;

        /* Phase A: Keys a = -0.5 predictor interpolation, both fields in one
           pass (the predictor never uses the Lanczos image kernel) */
        float dense_dy, dense_dx;
        bicubic_pred_wy_pair(pred_dy, pred_dx, pred_wy, pred_iy_base, fix, nPY, nPX,
                             &dense_dy, &dense_dx);

        /* Phase B: symmetric warp coordinates (round_shifts: see bicubic row) */
        float half_dy = 0.5f * dense_dy;
        float half_dx = 0.5f * dense_dx;
        if (round_shifts) {
            half_dy = roundf(half_dy);
            half_dx = roundf(half_dx);
        }

        /* Phase C: Lanczos image sample (LUT weights) */
        out_a[idx] = lanczos_sample(img_a, (float)i - half_dy, (float)j - half_dx, H, W,
                                    lut, radius, use_simd);
        out_b[idx] = lanczos_sample(img_b, (float)i + half_dy, (float)j + half_dx, H, W,
                                    lut, radius, use_simd);
    }
}

/* One output row of a Lanczos warp. Branches once per row so each
   warp_row_lanczos call sees a literal radius and inlines to a fixed-tap loop. */
static inline void warp_row_lanczos_radius(
    const float *img_a, const float *img_b,
    float *out_a, float *out_b,
    const float *pred_dy, const float *pred_dx,
    const float *pred_idx_x, const float *pred_wy, int pred_iy_base,
    int i, int H, int W, int nPY, int nPX,
    const float *lut, int radius, int use_simd, int round_shifts
) {
    if (radius == LANCZOS4_RADIUS) {
        warp_row_lanczos(img_a, img_b, out_a, out_b, pred_dy, pred_dx, pred_idx_x,
                         pred_wy, pred_iy_base, i, H, W, nPY, nPX, lut,
                         LANCZOS4_RADIUS, use_simd, round_shifts);
    } else {
        warp_row_lanczos(img_a, img_b, out_a, out_b, pred_dy, pred_dx, pred_idx_x,
                         pred_wy, pred_iy_base, i, H, W, nPY, nPX, lut,
                         LANCZOS3_RADIUS, use_simd, round_shifts);
    }
}

/* interp_mode -> Lanczos radius: 1 -> 3, 2 -> 4, 0 (cubic) -> 0; any other
   mode -> -1, which both entry points return as ERROR_BAD_INTERP_MODE. */
static inline int lanczos_radius_for_mode(int interp_mode) {
    switch (interp_mode) {
    case 0: return 0;
    case 1: return LANCZOS3_RADIUS;
    case 2: return LANCZOS4_RADIUS;
    default: return -1;
    }
}

/* The two weight tables, built once per process. g_lanczos_luts_built is read and
   written only inside the named critical section, whose entry and exit flush
   memory, so every caller (OpenMP or not, from any Python thread) sees complete
   tables once it has passed ensure_lanczos_luts(). */
static float g_lanczos3_lut[(LANCZOS_LUT_SIZE + 1) * 2 * LANCZOS3_RADIUS];
static float g_lanczos4_lut[(LANCZOS_LUT_SIZE + 1) * 2 * LANCZOS4_RADIUS];
static int g_lanczos_luts_built = 0;

static void ensure_lanczos_luts(void) {
    #pragma omp critical(fused_warp_lanczos_lut_init)
    {
        if (!g_lanczos_luts_built) {
            build_lanczos_lut(g_lanczos3_lut, LANCZOS3_RADIUS);
            build_lanczos_lut(g_lanczos4_lut, LANCZOS4_RADIUS);
            g_lanczos_luts_built = 1;
        }
    }
}

/* The (already built) weight table of one radius. */
static inline const float *lanczos_lut(int radius) {
    return radius == LANCZOS4_RADIUS ? g_lanczos4_lut : g_lanczos3_lut;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Main exported function                                                      */
/* ─────────────────────────────────────────────────────────────────────────── */

EXPORT int fused_symmetric_warp(
    const float *img_a, const float *img_b,
    float *out_a, float *out_b,
    const float *pred_dy, const float *pred_dx,
    int H, int W,
    int nPY, int nPX,
    const float *ctrs_y, const float *ctrs_x,
    int interp_mode, int round_shifts
) {
    float *pred_idx_y, *pred_idx_x;

    /* Input validation: reject degenerate dimensions and null pointers */
    if (H <= 0 || W <= 0 || nPY <= 0 || nPX <= 0) return ERROR_NOMEM;
    if (!img_a || !img_b || !out_a || !out_b)       return ERROR_NOMEM;
    if (!pred_dy || !pred_dx || !ctrs_y || !ctrs_x)  return ERROR_NOMEM;
    int radius = lanczos_radius_for_mode(interp_mode);
    if (radius < 0)                                  return ERROR_BAD_INTERP_MODE;

    /* Allocate 1D lookup tables: pixel coord -> fractional predictor index */
    pred_idx_y = (float *)malloc((size_t)H * sizeof(float));
    pred_idx_x = (float *)malloc((size_t)W * sizeof(float));
    if (!pred_idx_y || !pred_idx_x) {
        free(pred_idx_y);
        free(pred_idx_x);
        return ERROR_NOMEM;
    }

    /* Build 1D lookup tables (sequential — tiny cost) */
    build_pred_index_lut(pred_idx_y, H, ctrs_y, nPY);
    build_pred_index_lut(pred_idx_x, W, ctrs_x, nPX);

    /* interp_mode branch is hoisted outside the parallel region so the
       compiler can optimize each path independently (no per-pixel branch). */
    int use_simd = g_warp_impl;  /* read once, before any OpenMP region */

    if (interp_mode == 0) {
        /* ── Bicubic image warp ───────────────────────────────────────── */
        int i;
        #pragma omp parallel for schedule(static)
        for (i = 0; i < H; i++) {
            float fiy = pred_idx_y[i];
            float fiy_floor = floorf(fiy);
            int pred_iy_base = (int)fiy_floor - 1;
            float pred_frac_dy = fiy - fiy_floor;
            float pred_wy[4];
            keys_weights_pred(pred_frac_dy, pred_wy);

            warp_row_bicubic(img_a, img_b, out_a, out_b, pred_dy, pred_dx,
                             pred_idx_x, pred_wy, pred_iy_base, i, H, W, nPY, nPX,
                             use_simd, round_shifts);
        }
    } else {
        /* ── Lanczos-3 / Lanczos-4 image warp (LUT-accelerated) ──── */
        ensure_lanczos_luts();
        const float *lanc_lut = lanczos_lut(radius);

        int i;
        #pragma omp parallel for schedule(static)
        for (i = 0; i < H; i++) {
            float fiy = pred_idx_y[i];
            float fiy_floor = floorf(fiy);
            int pred_iy_base = (int)fiy_floor - 1;
            float pred_frac_dy = fiy - fiy_floor;
            float pred_wy[4];
            keys_weights_pred(pred_frac_dy, pred_wy);

            warp_row_lanczos_radius(img_a, img_b, out_a, out_b, pred_dy, pred_dx,
                                    pred_idx_x, pred_wy, pred_iy_base, i, H, W, nPY, nPX,
                                    lanc_lut, radius, use_simd, round_shifts);
        }
    }

    free(pred_idx_y);
    free(pred_idx_x);
    return ERROR_NONE;
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Batch version: warp N image pairs in a single OpenMP-parallel pass         */
/*                                                                             */
/* Same Phase A/B/C logic as single-pair, but loops over (image, row) with    */
/* collapse(2) for fine-grained work distribution.  1D LUTs built once,       */
/* shared across all images.  Predictor can be shared (ensemble) or per-image */
/* (instantaneous) via shared_predictor flag.                                  */
/* ─────────────────────────────────────────────────────────────────────────── */

EXPORT int fused_symmetric_warp_batch(
    const float *imgs_a, const float *imgs_b,
    float *outs_a, float *outs_b,
    const float *pred_dy, const float *pred_dx,
    int N, int H, int W,
    int nPY, int nPX,
    const float *ctrs_y, const float *ctrs_x,
    int interp_mode, int shared_predictor, int round_shifts
) {
    float *pred_idx_y, *pred_idx_x;

    /* Input validation */
    if (N <= 0 || H <= 0 || W <= 0 || nPY <= 0 || nPX <= 0) return ERROR_NOMEM;
    if (!imgs_a || !imgs_b || !outs_a || !outs_b)             return ERROR_NOMEM;
    if (!pred_dy || !pred_dx || !ctrs_y || !ctrs_x)           return ERROR_NOMEM;
    int radius = lanczos_radius_for_mode(interp_mode);
    if (radius < 0)                                           return ERROR_BAD_INTERP_MODE;

    /* Build shared 1D LUTs once (same ctrs for all images) */
    pred_idx_y = (float *)malloc((size_t)H * sizeof(float));
    pred_idx_x = (float *)malloc((size_t)W * sizeof(float));
    if (!pred_idx_y || !pred_idx_x) {
        free(pred_idx_y);
        free(pred_idx_x);
        return ERROR_NOMEM;
    }
    build_pred_index_lut(pred_idx_y, H, ctrs_y, nPY);
    build_pred_index_lut(pred_idx_x, W, ctrs_x, nPX);

    /* Predictor stride: 0 if shared (ensemble), nPY*nPX if per-image (instantaneous) */
    int pred_stride = shared_predictor ? 0 : nPY * nPX;
    int use_simd = g_warp_impl;  /* read once, before the OpenMP region */

    /* Manual loop flattening: collapse(2) crashes on MSVC /openmp:experimental
     * with large iteration counts. Flatten (ni, i) → single index `ti`. */
    int total_rows = N * H;

    if (interp_mode == 0) {
        /* ── Bicubic image warp ───────────────────────────────────────────── */
        int ti;
        #pragma omp parallel for schedule(static)
        for (ti = 0; ti < total_rows; ti++) {
            int ni = ti / H;
            int i  = ti % H;

            const float *cur_pred_dy = pred_dy + (ptrdiff_t)ni * pred_stride;
            const float *cur_pred_dx = pred_dx + (ptrdiff_t)ni * pred_stride;
            const float *cur_img_a = imgs_a + (size_t)ni * H * W;
            const float *cur_img_b = imgs_b + (size_t)ni * H * W;
            float *cur_out_a = outs_a + (size_t)ni * H * W;
            float *cur_out_b = outs_b + (size_t)ni * H * W;

            float fiy = pred_idx_y[i];
            float fiy_floor = floorf(fiy);
            int pred_iy_base = (int)fiy_floor - 1;
            float pred_frac_dy = fiy - fiy_floor;
            float pred_wy[4];
            keys_weights_pred(pred_frac_dy, pred_wy);

            warp_row_bicubic(cur_img_a, cur_img_b, cur_out_a, cur_out_b,
                             cur_pred_dy, cur_pred_dx, pred_idx_x, pred_wy,
                             pred_iy_base, i, H, W, nPY, nPX, use_simd, round_shifts);
        }
    } else {
        /* ── Lanczos-3 / Lanczos-4 image warp (LUT-accelerated) ─────────── */
        ensure_lanczos_luts();
        const float *lanc_lut = lanczos_lut(radius);

        int ti;
        #pragma omp parallel for schedule(static)
        for (ti = 0; ti < total_rows; ti++) {
            int ni = ti / H;
            int i  = ti % H;

            const float *cur_pred_dy = pred_dy + (ptrdiff_t)ni * pred_stride;
            const float *cur_pred_dx = pred_dx + (ptrdiff_t)ni * pred_stride;
            const float *cur_img_a = imgs_a + (size_t)ni * H * W;
            const float *cur_img_b = imgs_b + (size_t)ni * H * W;
            float *cur_out_a = outs_a + (size_t)ni * H * W;
            float *cur_out_b = outs_b + (size_t)ni * H * W;

            float fiy = pred_idx_y[i];
            float fiy_floor = floorf(fiy);
            int pred_iy_base = (int)fiy_floor - 1;
            float pred_frac_dy = fiy - fiy_floor;
            float pred_wy[4];
            keys_weights_pred(pred_frac_dy, pred_wy);

            warp_row_lanczos_radius(cur_img_a, cur_img_b, cur_out_a, cur_out_b,
                                    cur_pred_dy, cur_pred_dx, pred_idx_x, pred_wy,
                                    pred_iy_base, i, H, W, nPY, nPX, lanc_lut, radius,
                                    use_simd, round_shifts);
        }
    }

    free(pred_idx_y);
    free(pred_idx_x);
    return ERROR_NONE;
}
