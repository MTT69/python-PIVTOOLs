#include "PIV_2d_cross_correlate.h"
#include "common.h"
#include "xcorr.h"
#include "codelet_fft.h"           /* self-owned FFTW-free transform engine */
#include "peak_locate_lm.h"        /* Fast LM solver instead of GSL */
#include "peak_locate_lm_batch.h"  /* lockstep one-window-per-lane LM fitter */
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

/* --- benchmark sub-kernel timing (flag-gated, additive) ----------------------
 * Splits the batched FFT/xcorr (codelet_*_batch) from the LM peak-fit
 * (lsqpeaklocate_lm) inside bulkxcorr2d so the codelet-vs-FFTW A/B can isolate
 * the FFT speedup from the constant peak-fit cost. The two globals accumulate
 * total thread-seconds (sum across OpenMP threads); they reconcile to wall-clock
 * only at OMP_NUM_THREADS=1. Zero cost when g_kernel_timing == 0 (production
 * default). Bound from the benchmark harness via ctypes; production never enables
 * it. */
static volatile int g_kernel_timing = 0;
static double g_t_fft = 0.0;   /* total thread-seconds in the batched FFT/xcorr */
static double g_t_fit = 0.0;   /* total thread-seconds in lsqpeaklocate_lm       */

void bulkxcorr2d_set_timing_enabled(int on) { g_kernel_timing = on ? 1 : 0; }
void bulkxcorr2d_reset_timing(void) { g_t_fft = 0.0; g_t_fit = 0.0; }
void bulkxcorr2d_get_timing(double *fft_s, double *fit_s)
{
    if (fft_s) *fft_s = g_t_fft;
    if (fit_s) *fit_s = g_t_fit;
}

/* --- peak-fit implementation selector ----------------------------------------
 * 0 = scalar per-lane lsqpeaklocate_lm (default), 1 = lockstep batch fitter
 * (lsqpeaklocate_lm_batch, one window per SIMD lane). Read ONCE at bulkxcorr2d
 * entry (fused_warp discipline) so a mid-run flip cannot tear a batch. The
 * setter REFUSES batch when the fitter is not compiled in (plain MSVC cl
 * build) — explicit failure, never a silent fallback. The batch path covers
 * the instantaneous nPeaks==1, iPeakFinder>=4 case; everything else keeps the
 * scalar per-lane loop regardless of the selector. */
static volatile int g_peakfit_impl = 0;

int bulkxcorr2d_set_peakfit_impl(int impl)
{
    if (impl && !peakfit_batch_available()) return -1;
    g_peakfit_impl = impl ? 1 : 0;
    return 0;
}
int bulkxcorr2d_get_peakfit_impl(void) { return g_peakfit_impl; }
int bulkxcorr2d_peakfit_batch_available(void) { return peakfit_batch_available(); }

/* --- windows with no-data pixels ---------------------------------------------
 * A pixel is NaN when it has no data: its warp sample point lies outside the
 * frame, or its stencil (or, on the first pass, the pixel itself) is under the
 * mask. Such a pixel is left out of BOTH windows, so the pair is correlated on
 * the support common to both frames: weight 0 in the taper, the mean and the
 * energy, and 0 in the transformed window. The plane takes the same
 * compensation nPx / (w conv w) as a full window. A window with more than the
 * caller's fraction of its pixels missing is not correlated. */

enum missing_prep_result {
    MISSING_PREP_OK = 0,      /* prepared: windows and energy norm */
    MISSING_PREP_NO_SIGNAL    /* constant or zero-energy over the support */
};

/* Prepare a window pair with at least one no-data pixel. On MISSING_PREP_OK,
 * pA and pB hold the mean-removed, tapered windows (0 at no-data pixels),
 * *fEnergyNorm is 1/sqrt(E_A E_B) over the support. The loops
 * are branch-free selects so they vectorise; an invalid pixel enters each sum
 * as a zero weight on a finite stand-in value. */
static enum missing_prep_result instant_prepare_with_missing(
    float *pA, float *pB, const float *fWindowWeightA, const float *fWindowWeightB,
    int nPxPerWindow, float *fEnergyNorm)
{
    int i;
    int iFirst = 0;
    while (pA[iFirst] != pA[iFirst] || pB[iFirst] != pB[iFirst]) ++iFirst;

    /* The exact constant-window test and the taper-weighted mean
     * sum(w*I)/sum(w), both over the valid pixels only: an invalid pixel reads
     * as the first valid value, so it neither varies nor adds weight. */
    const float fFirstA = pA[iFirst], fFirstB = pB[iFirst];
    int nVariesA = 0, nVariesB = 0;
    float fSumA = 0.0f, fSumB = 0.0f, fSumWeightA = 0.0f, fSumWeightB = 0.0f;
    #pragma omp simd reduction(|:nVariesA,nVariesB) reduction(+:fSumA,fSumB,fSumWeightA,fSumWeightB)
    for (i = 0; i < nPxPerWindow; ++i) {
        const int bValid = (pA[i] == pA[i]) & (pB[i] == pB[i]);
        const float a = bValid ? pA[i] : fFirstA, b = bValid ? pB[i] : fFirstB;
        const float wa = bValid ? fWindowWeightA[i] : 0.0f;
        const float wb = bValid ? fWindowWeightB[i] : 0.0f;
        nVariesA |= (a != fFirstA);
        nVariesB |= (b != fFirstB);
        fSumA += wa * a;
        fSumB += wb * b;
        fSumWeightA += wa;
        fSumWeightB += wb;
    }
    if (!nVariesA || !nVariesB) return MISSING_PREP_NO_SIGNAL;
    const float fMeanA = fSumA / fSumWeightA;
    const float fMeanB = fSumB / fSumWeightB;

    #pragma omp simd
    for (i = 0; i < nPxPerWindow; ++i) {
        const int bValid = (pA[i] == pA[i]) & (pB[i] == pB[i]);
        const float wa = bValid ? fWindowWeightA[i] : 0.0f;
        const float wb = bValid ? fWindowWeightB[i] : 0.0f;
        const float a = bValid ? pA[i] : fMeanA, b = bValid ? pB[i] : fMeanB;
        pA[i] = (a - fMeanA) * wa;
        pB[i] = (b - fMeanB) * wb;
    }

    float fEnergyA = 0.0f, fEnergyB = 0.0f;
    #pragma omp simd reduction(+:fEnergyA,fEnergyB)
    for (i = 0; i < nPxPerWindow; ++i) {
        fEnergyA += pA[i] * pA[i];
        fEnergyB += pB[i] * pB[i];
    }
    if (!(fEnergyA > 0.0f) || !(fEnergyB > 0.0f)) return MISSING_PREP_NO_SIGNAL;
    /* Square roots first: the energy product overflows float32 on pre-scaled
     * float images; each root does not. */
    *fEnergyNorm = 1.0f / (sqrtf(fEnergyA) * sqrtf(fEnergyB));
    return MISSING_PREP_OK;
}

/* Outputs of an instantaneous window that carries no signal (zero energy in A
 * or B after the mean is removed): exactly what a failed peak search writes
 * (NaN location, zero height and sigmas) plus zero detectability and a zero
 * dumped plane, which is what correlating it would give. `n` is the image,
 * `iWindowIdx` the window within the image. */
static void instant_write_no_signal(
    int n, int iWindowIdx, int nPeaks, int nWindowsTotal, int nPxPerWindow,
    float *fPkLocX, float *fPkLocY, float *fPkHeight, float *fSx, float *fSy, float *fSxy,
    float *fPkRatio, float *fCorrelPlane_Out)
{
    const int idx = n * nWindowsTotal + iWindowIdx;
    if (fCorrelPlane_Out != NULL)
        memset(&fCorrelPlane_Out[(size_t)idx * nPxPerWindow], 0, nPxPerWindow * sizeof(float));
    fPkRatio[idx] = 0.0f;
    for (int i = 0; i < nPeaks; ++i) {
        int out_idx = n * nPeaks * nWindowsTotal + i * nWindowsTotal + iWindowIdx;
        fPkLocX[out_idx] = NAN;
        fPkLocY[out_idx] = NAN;
        fPkHeight[out_idx] = 0.0f;
        fSx[out_idx] = 0.0f;
        fSy[out_idx] = 0.0f;
        fSxy[out_idx] = 0.0f;
    }
}

/* Post-process one finished correlation lane (instantaneous path): optional
 * raw-plane copy-out, and peak fit + output writes (the fitter applies the
 * correlation-plane weighting to its 5x5 patch internally).
 * This is the EXACT per-window post-processing of the original scalar loop,
 * factored out so the only thing the batching changed is where the FFT runs.
 * `plane` is one window's correlation surface (length nPxPerWindow). */
static void instant_postprocess_lane(
    float *plane, int idx, int n, int iWindowIdx, float fEnergyNorm,
    const float *fCorrelWeight, const int *nWindowSize,
    int nPeaks, int iPeakFinder, int nWindowsTotal, int nPxPerWindow,
    float *fPeakLoc, float *fStd,
    float *fPkLocX, float *fPkLocY, float *fPkHeight, float *fSx, float *fSy, float *fSxy,
    float *fPkRatio, float *fCorrelPlane_Out, double *t_fit)
{
    /* Since 2026-07-13 the plane is NOT pre-multiplied by fCorrelWeight:
     * peak detection runs on the RAW plane (Westerweel/PIVware semantics) and
     * the fitter applies the compensation to its 5x5 patch only. Whole-plane
     * weighting amplified plane-edge noise x2-8 and let spurious peaks win
     * the argmax. */

    /* Copy correlation plane to output (the debug dump). The dumped plane
     * is RAW — exactly what the
     * peak search sees; the fitter sees the 5x5 patch times fCorrelWeight.
     * NULL (the instantaneous default) skips the copy entirely. */
    if (fCorrelPlane_Out != NULL) {
        memcpy(&fCorrelPlane_Out[(size_t)idx * nPxPerWindow], plane, nPxPerWindow * sizeof(float));
    }

    /* Peak finder */
    if (g_kernel_timing) {
        double t_mark = omp_get_wtime();
        lsqpeaklocate_lm(plane, nWindowSize, fPeakLoc, nPeaks, iPeakFinder, fStd, fCorrelWeight);
        *t_fit += omp_get_wtime() - t_mark;
    } else {
        lsqpeaklocate_lm(plane, nWindowSize, fPeakLoc, nPeaks, iPeakFinder, fStd, fCorrelWeight);
    }

    /* Peak detectability (PIVware SNR type 2) on the raw plane — one
     * value per window, independent of nPeaks and of fit success. */
    fPkRatio[n * nWindowsTotal + iWindowIdx] = peak_detectability(plane, nWindowSize);

    for (int i = 0; i < nPeaks; ++i) {
        int out_idx = n * nPeaks * nWindowsTotal + i * nWindowsTotal + iWindowIdx;
        float peak_row = fPeakLoc[0*nPeaks + i];
        float peak_col = fPeakLoc[1*nPeaks + i];
        float peak_mag = fPeakLoc[2*nPeaks + i];

        fPkLocX[out_idx] = peak_col - nWindowSize[1]/2.0f;
        fPkLocY[out_idx] = peak_row - nWindowSize[0]/2.0f;
        fSx[out_idx] = fStd[0*nPeaks + i];
        fSy[out_idx] = fStd[1*nPeaks + i];
        fSxy[out_idx] = fStd[2*nPeaks + i];

        /* peak_mag is the raw-plane argmax height — no un-weighting
         * needed (PIVware raw-detectability convention). */
        fPkHeight[out_idx] = peak_mag * fEnergyNorm;
    }
}

/* Run the batched cross-correlation for L_real prepared lanes (packed
 * [LANES][numel]) and post-process each. slot0 = B, slot1 = A, matching the
 * original xcorr_preplanned(fWindowB, fWindowA, ...). The packed input must be
 * zero-padded to LANES on the final partial batch; only the L_real real lanes
 * are post-processed. */
static void instant_flush_batch(
    codelet_plan_b *pb, int L_real, int numel,
    const float *packB, const float *packA, float *packC,
    const int *lane_idx, const int *lane_n, const int *lane_win, const float *lane_enorm,
    const float *fCorrelWeight, const int *nWindowSize,
    int nPeaks, int iPeakFinder, int nWindowsTotal, int nPxPerWindow,
    float *fPeakLoc, float *fStd,
    float *fPkLocX, float *fPkLocY, float *fPkHeight, float *fSx, float *fSy, float *fSxy,
    float *fPkRatio, float *fCorrelPlane_Out, int peakfit_impl, double *t_fft, double *t_fit)
{
    if (g_kernel_timing) {
        double t_mark = omp_get_wtime();
        codelet_forward_batch(pb, packB, 0);     /* slot 0 = B */
        codelet_forward_batch(pb, packA, 1);     /* slot 1 = A */
        codelet_emit_xcorr_batch(pb, packC);
        *t_fft += omp_get_wtime() - t_mark;
    } else {
        codelet_forward_batch(pb, packB, 0);     /* slot 0 = B */
        codelet_forward_batch(pb, packA, 1);     /* slot 1 = A */
        codelet_emit_xcorr_batch(pb, packC);
    }

    /* Lockstep batch peak fit: all L_real lanes in one call, one window per
     * SIMD lane. Scope: instantaneous single-peak LM fits only — everything
     * else takes the unchanged per-lane scalar loop below. The caller
     * verified peakfit_batch_lanes() == codelet_lanes() <= PEAKFIT_MAX_LANES
     * at entry. Output writes replicate instant_postprocess_lane exactly
     * (nPeaks == 1 collapses its peak loop to out_idx = n*total + win). */
    if (peakfit_impl && nPeaks == 1 && iPeakFinder >= 4) {
        const int W = peakfit_batch_lanes();
        float ploc[3 * PEAKFIT_MAX_LANES], pstd[3 * PEAKFIT_MAX_LANES];

        /* Since 2026-07-13 planes stay RAW (no hoisted fCorrelWeight
         * multiply): detection on the raw plane, compensation applied by the
         * fitter to its 5x5 patch only — mirrors instant_postprocess_lane. */

        /* Debug plane dump (instantaneous): mirrors the copy-out in
         * instant_postprocess_lane — RAW planes, same idx layout. */
        if (fCorrelPlane_Out != NULL) {
            for (int l = 0; l < L_real; ++l)
                memcpy(&fCorrelPlane_Out[(size_t)lane_idx[l] * nPxPerWindow],
                       &packC[(size_t)l * numel], nPxPerWindow * sizeof(float));
        }

        if (g_kernel_timing) {
            double t_mark = omp_get_wtime();
            lsqpeaklocate_lm_batch(packC, L_real, nWindowSize, iPeakFinder, ploc, pstd, fCorrelWeight);
            *t_fit += omp_get_wtime() - t_mark;
        } else {
            lsqpeaklocate_lm_batch(packC, L_real, nWindowSize, iPeakFinder, ploc, pstd, fCorrelWeight);
        }

        for (int l = 0; l < L_real; ++l) {
            int out_idx = lane_n[l] * nWindowsTotal + lane_win[l];
            float peak_row = ploc[0 * W + l];
            float peak_col = ploc[1 * W + l];
            float peak_mag = ploc[2 * W + l];

            fPkLocX[out_idx] = peak_col - nWindowSize[1]/2.0f;
            fPkLocY[out_idx] = peak_row - nWindowSize[0]/2.0f;
            fSx[out_idx] = pstd[0 * W + l];
            fSy[out_idx] = pstd[1 * W + l];
            fSxy[out_idx] = pstd[2 * W + l];

            /* peak_mag is the raw-plane argmax height — no un-weighting
             * needed (PIVware raw-detectability convention). */
            fPkHeight[out_idx] = peak_mag * lane_enorm[l];

            /* Peak detectability (PIVware SNR type 2) on the raw plane —
             * mirrors instant_postprocess_lane. */
            fPkRatio[out_idx] = peak_detectability(&packC[(size_t)l * numel], nWindowSize);
        }
        return;
    }

    for (int l = 0; l < L_real; ++l) {
        instant_postprocess_lane(
            &packC[(size_t)l * numel], lane_idx[l], lane_n[l], lane_win[l], lane_enorm[l],
            fCorrelWeight, nWindowSize, nPeaks, iPeakFinder,
            nWindowsTotal, nPxPerWindow, fPeakLoc, fStd,
            fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out, t_fit);
    }
}

unsigned char bulkxcorr2d(
const float *fImageA_stack, const float *fImageB_stack, const float *fMask,
const int *nImageSize, int N_images,
const float *fWinCtrsX, const float *fWinCtrsY, const int *nWindows,
const float *fWindowWeightA,
const float *fWindowWeightB, const int *nWindowSize, int nPeaks, int iPeakFinder,
float *fPkLocX, float *fPkLocY, float *fPkHeight, float *fSx, float *fSy, float *fSxy,
float *fPkRatio, float *fCorrelPlane_Out, float fMaxMissingFraction, unsigned char *bDroppedNoData)
{
    int nWindowsTotal = nWindows[0] * nWindows[1];
    int nPxPerWindow = nWindowSize[0] * nWindowSize[1];
    unsigned uError = ERROR_NONE;

    /* Windows with no-data pixels: more than this many are dropped and flagged
     * in bDroppedNoData. */
    if (!(fMaxMissingFraction >= 0.0f && fMaxMissingFraction < 1.0f) || !bDroppedNoData)
        return ERROR_BAD_NO_DATA_ARGS;
    const int nMaxMissing = (int)floorf(fMaxMissingFraction * (float)nPxPerWindow);

    /* sum(w) of each taper, the denominator of the instantaneous windows'
     * taper-weighted mean. It depends only on the taper, so it is summed once
     * per call (one pass). The square and gaussian tapers are positive
     * everywhere, so the sum is always positive. */
    float fSumWeightA = 0.0f, fSumWeightB = 0.0f;
    /* The peak search's 3x3 local-maximum test must stay inside the plane. */
    if (!peak_search_fits_plane(nWindowSize)) return ERROR_WINDOW_TOO_SMALL;
    for (int i = 0; i < nPxPerWindow; ++i) {
        fSumWeightA += fWindowWeightA[i];
        fSumWeightB += fWindowWeightB[i];
    }

    float *fCorrelWeight = (float*)malloc(nPxPerWindow * sizeof(float));
    if (!fCorrelWeight) return ERROR_NOMEM;

    /* Precompute correlation plane weighting */
    uError = convolve(fWindowWeightB, fWindowWeightB, fCorrelWeight, nWindowSize);
    if (uError) { free(fCorrelWeight); return uError; }
    for (int i = 0; i < nPxPerWindow; ++i) fCorrelWeight[i] = nPxPerWindow / fCorrelWeight[i];

    int total_windows = N_images * nWindowsTotal;

    /* Peak-fit implementation: read the selector ONCE for this whole call so a
     * mid-run flip cannot tear a batch. When batch is selected, its lane count
     * MUST match the FFT engine's (the fitter consumes packC[LANES][numel])
     * and fit within the stack output arrays — hard error, never silent. */
    const int peakfit_impl = g_peakfit_impl;
    if (peakfit_impl) {
        if (!peakfit_batch_available() ||
            peakfit_batch_lanes() != codelet_lanes() ||
            peakfit_batch_lanes() > PEAKFIT_MAX_LANES) {
            fprintf(stderr, "bulkxcorr2d: peakfit impl=batch unusable "
                            "(available=%d, batch lanes=%d, fft lanes=%d)\n",
                    peakfit_batch_available(), peakfit_batch_lanes(), codelet_lanes());
            free(fCorrelWeight);
            return ERROR_NOPLAN;
        }
    }

    /* Sub-kernel timers: stack locals reduced (+) across threads, then folded into
     * the globals after the region. Kept out of the region's lexical body so the
     * file-scope globals are never referenced under default(none) (clang-cl
     * requires explicit data-sharing for any global named inside the construct).
     * The flush helpers add to the per-thread reduction copies only when timing
     * is enabled, so these stay 0 in production (zero cost). */
    double t_fft_red = 0.0, t_fit_red = 0.0;

    /* Flattened parallel loop over all windows in all images. Stage B: each
     * thread accumulates valid windows into a SIMD batch (one window per lane);
     * a full batch of LANES is cross-correlated in one call, then each lane is
     * post-processed. Each lane is computed independently of the others in the
     * batched FFT and fitter, so which windows share a batch does not change
     * any window's result. The final partial batch is zero-padded so every
     * window goes through the identical batched path (no scalar-tail numerical
     * seam). */
    #pragma omp parallel \
        default(none) \
        shared(fImageA_stack, fImageB_stack, fMask, nImageSize, N_images, \
               fWinCtrsX, fWinCtrsY, nWindows, fCorrelWeight, fWindowWeightA, fWindowWeightB, nWindowSize, \
               nPeaks, iPeakFinder, fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out, nPxPerWindow, nWindowsTotal, total_windows, peakfit_impl, \
               fSumWeightA, fSumWeightB, nMaxMissing, bDroppedNoData) \
        reduction(|:uError) reduction(+:t_fft_red,t_fit_red)
    {
        const int LANES = codelet_lanes();
        const int numel = nPxPerWindow;

        codelet_plan_b *pb = codelet_plan_create_batched(nWindowSize[0], nWindowSize[1]);
        float *packA = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packB = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packC = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *fStd     = (float*)malloc(3 * nPeaks * sizeof(float));
        float *fPeakLoc = (float*)malloc(3 * nPeaks * sizeof(float));
        int   *lane_idx = (int*)malloc(LANES * sizeof(int));
        int   *lane_n   = (int*)malloc(LANES * sizeof(int));
        int   *lane_win = (int*)malloc(LANES * sizeof(int));
        float *lane_enorm = (float*)malloc(LANES * sizeof(float));

        /* Every thread enters the worksharing loop even when its scratch could
         * not be allocated (it then skips its windows): a thread that left the
         * region early would leave the others waiting at the loop's barrier. */
        const int bReady = pb && packA && packB && packC && fStd && fPeakLoc &&
                           lane_idx && lane_n && lane_win && lane_enorm;
        if (!bReady) uError = ERROR_NOMEM;

        int batch = 0;
        int idx;  /* MSVC OpenMP needs the counter declared outside the for-init */

        #pragma omp for schedule(static)
        for (idx = 0; idx < total_windows; ++idx)
        {
            if (!bReady) continue;
            int n = idx / nWindowsTotal;            // image index
            int iWindowIdx = idx % nWindowsTotal;   // window index
            int ii = iWindowIdx % nWindows[1];
            int jj = iWindowIdx / nWindows[1];

            const float *fImageA = &fImageA_stack[(size_t)n * nImageSize[0] * nImageSize[1]];
            const float *fImageB = &fImageB_stack[(size_t)n * nImageSize[0] * nImageSize[1]];

            int mask_idx = jj * nWindows[1] + ii;
            if (mask_idx < 0 || mask_idx >= nWindowsTotal) continue;
            if (fMask[mask_idx] == 1) continue;

            int row_min = (int)floor(fWinCtrsY[jj] - ((float)nWindowSize[0]-1.0)/2.0 + 0.5);
            int col_min = (int)floor(fWinCtrsX[ii] - ((float)nWindowSize[1]-1.0)/2.0 + 0.5);
            if(row_min < 0 || col_min < 0 || row_min + nWindowSize[0] > nImageSize[0] || col_min + nWindowSize[1] > nImageSize[1]) continue;

            /* Extract this valid window into the batch's next lane. */
            float *pA = &packA[(size_t)batch * numel];
            float *pB = &packB[(size_t)batch * numel];
            for(int i = 0; i < nWindowSize[0]; ++i)
                for(int j = 0; j < nWindowSize[1]; ++j)
                {
                    int img_idx = (row_min+i)*nImageSize[1] + (col_min+j);
                    int win_idx = i*nWindowSize[1] + j;
                    pA[win_idx] = fImageA[img_idx];
                    pB[win_idx] = fImageB[img_idx];
                }

            /* 1/sqrt(E_A*E_B) scales the peak height. */
            float fEnergyNorm = 1.0f;
            int i;  /* MSVC OpenMP: counter declared outside the for-init (reused below) */
            int nMissing = 0;
            #pragma omp simd reduction(+:nMissing)
            for(i = 0; i < nPxPerWindow; ++i)
                nMissing += (pA[i] != pA[i]) | (pB[i] != pB[i]);

            if(nMissing > 0)
            {
                if (nMissing > nMaxMissing) {
                    instant_write_no_signal(n, iWindowIdx, nPeaks, nWindowsTotal, nPxPerWindow,
                        fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out);
                    bDroppedNoData[idx] = 1;
                    continue;
                }
                if (instant_prepare_with_missing(
                        pA, pB, fWindowWeightA, fWindowWeightB, nPxPerWindow,
                        &fEnergyNorm) != MISSING_PREP_OK) {
                    instant_write_no_signal(n, iWindowIdx, nPeaks, nWindowsTotal, nPxPerWindow,
                        fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out);
                    continue;
                }
            }
            else
            {
                /* A constant window (a uniform or saturated patch) carries no
                 * displacement information. It is reported as a failed peak
                 * without being correlated. The test is exact on the raw pixels:
                 * the float32 mean below misses a constant by up to an ulp, which
                 * would leave a residual copy of the taper that correlates
                 * perfectly with itself. */
                const float fFirstA = pA[0], fFirstB = pB[0];
                int nVariesA = 0, nVariesB = 0;
                #pragma omp simd reduction(|:nVariesA,nVariesB)
                for(i = 0; i < nPxPerWindow; ++i)
                {
                    nVariesA |= (pA[i] != fFirstA);
                    nVariesB |= (pB[i] != fFirstB);
                }
                if (!nVariesA || !nVariesB) {
                    instant_write_no_signal(n, iWindowIdx, nPeaks, nWindowsTotal, nPxPerWindow,
                        fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out);
                    continue;
                }

                /* Remove the taper-weighted mean sum(w*I)/sum(w), THEN taper. A
                 * uniform pedestal raises that mean by exactly the pedestal, so it
                 * cancels before the taper; tapering first would leave
                 * pedestal*(w - mean(w)), a copy of the taper that correlates with
                 * itself at zero lag. */
                float fSumA = 0.0f, fSumB = 0.0f;
                #pragma omp simd reduction(+:fSumA,fSumB)
                for(i = 0; i < nPxPerWindow; ++i)
                {
                    fSumA += fWindowWeightA[i] * pA[i];
                    fSumB += fWindowWeightB[i] * pB[i];
                }
                const float fMeanA = fSumA / fSumWeightA;
                const float fMeanB = fSumB / fSumWeightB;

                #pragma omp simd
                for(i = 0; i < nPxPerWindow; ++i)
                {
                    pA[i] = (pA[i] - fMeanA) * fWindowWeightA[i];
                    pB[i] = (pB[i] - fMeanB) * fWindowWeightB[i];
                }

                /* Its own loop, not fused into the one above: fusing changes the
                 * vectoriser's partial-sum order, so the energy (and the peak
                 * height) would differ in the last float bit between builds of
                 * the same estimator. */
                float fEnergyA = 0.0f, fEnergyB = 0.0f;
                #pragma omp simd reduction(+:fEnergyA,fEnergyB)
                for(i = 0; i < nPxPerWindow; ++i)
                {
                    fEnergyA += pA[i]*pA[i];
                    fEnergyB += pB[i]*pB[i];
                }

                /* No energy left after the mean is removed: no 1/0 may enter the
                 * peak height, so the window is reported as a failed peak. The
                 * negated test also catches a NaN energy from non-finite pixels. */
                if (!(fEnergyA > 0.0f) || !(fEnergyB > 0.0f)) {
                    instant_write_no_signal(n, iWindowIdx, nPeaks, nWindowsTotal, nPxPerWindow,
                        fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out);
                    continue;
                }
                /* Square roots first: E_A * E_B overflows float32 for energies
                 * above ~1.8e19 (pre-scaled float images); each root does not. */
                fEnergyNorm = 1.0f / (sqrtf(fEnergyA) * sqrtf(fEnergyB));
            }

            lane_idx[batch]   = idx;
            lane_n[batch]     = n;
            lane_win[batch]   = iWindowIdx;
            lane_enorm[batch] = fEnergyNorm;
            batch++;

            if (batch == LANES) {
                instant_flush_batch(pb, LANES, numel, packB, packA, packC,
                    lane_idx, lane_n, lane_win, lane_enorm,
                    fCorrelWeight, nWindowSize, nPeaks, iPeakFinder,
                    nWindowsTotal, nPxPerWindow, fPeakLoc, fStd,
                    fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out,
                    peakfit_impl, &t_fft_red, &t_fit_red);
                batch = 0;
            }
        }

        /* Tail: zero-pad the partial batch's unused lanes, process real lanes. */
        if (bReady && batch > 0 && !uError) {
            memset(&packA[(size_t)batch * numel], 0, (size_t)(LANES - batch) * numel * sizeof(float));
            memset(&packB[(size_t)batch * numel], 0, (size_t)(LANES - batch) * numel * sizeof(float));
            instant_flush_batch(pb, batch, numel, packB, packA, packC,
                lane_idx, lane_n, lane_win, lane_enorm,
                fCorrelWeight, nWindowSize, nPeaks, iPeakFinder,
                nWindowsTotal, nPxPerWindow, fPeakLoc, fStd,
                fPkLocX, fPkLocY, fPkHeight, fSx, fSy, fSxy, fPkRatio, fCorrelPlane_Out,
                peakfit_impl, &t_fft_red, &t_fit_red);
        }

        if (pb) codelet_plan_destroy_batched(pb);
        free(packA); free(packB); free(packC);
        free(fStd); free(fPeakLoc);
        free(lane_idx); free(lane_n); free(lane_win); free(lane_enorm);
    }

    free(fCorrelWeight);

    /* Fold this pass's thread-summed sub-kernel times into the globals (additive,
     * matching the original semantics). Outside the parallel region, so touching
     * the globals here is unrestricted. No-op work when timing is off. */
    if (g_kernel_timing) {
        g_t_fft += t_fft_red;
        g_t_fit += t_fit_red;
    }

    return uError;
}

/* Batched cross-correlation accumulation: run the batched xcorr for L_real
 * prepared image lanes (packed [LANES][numel], slot0=B, slot1=A) and add each
 * lane's central region into the per-window accumulator out_ptr. Final partial
 * batch must be zero-padded to LANES; only L_real real lanes are accumulated. */
static void accum_flush_batch(
    codelet_plan_b *pb, int L_real, int numel,
    const float *packB, const float *packA, float *packC,
    float *out_ptr, int out_h, int out_w, int start_y, int start_x, int W)
{
    codelet_forward_batch(pb, packB, 0);
    codelet_forward_batch(pb, packA, 1);
    codelet_emit_xcorr_batch(pb, packC);
    for (int l = 0; l < L_real; ++l) {
        const float *plane = &packC[(size_t)l * numel];
        for (int i = 0; i < out_h; ++i)
            for (int j = 0; j < out_w; ++j)
                out_ptr[i * out_w + j] += plane[(start_y + i) * W + (start_x + j)];
    }
}

/* Batched triple accumulation: AB (cross), AA, BB (autos) for L_real image
 * lanes, preserving the three distinct weightings. Inputs are pre-weighted,
 * packed [LANES][numel]: AB uses (B_AB slot0, A_AB slot1); AA uses A_auto;
 * BB uses B_auto. Each result's central region is added to its accumulator.
 *
 * Per-pair normalization (bPerPairNorm): energyAA/energyBB hold the per-lane
 * weighted window energies e = sum((W*X)^2), which equal the zero-lag values
 * of the emitted AA/BB planes (unnormalized-FFT pair cancels the 1/numel in
 * the emit). Each lane's contribution is scaled by 1/eAA, 1/eBB and
 * 1/sqrt(eAA*eBB) so every pair enters the ensemble with unit auto peaks —
 * the geometric-mean AB scaling keeps T = F_AB/sqrt(F_AA*F_BB) invariant.
 * A lane whose energy is not positive (or is NaN) carries no signal and
 * contributes nothing to any of the three planes (consistent deflation
 * cancels in T). */
static void triple_flush_batch(
    codelet_plan_b *pb, int L_real, int numel,
    const float *packAB_B, const float *packAB_A,
    const float *packAA_A, const float *packBB_B, float *packC,
    float *outAB, float *outAA, float *outBB,
    int out_h, int out_w, int start_y, int start_x, int W,
    int bPerPairNorm, const float *energyAA, const float *energyBB)
{
    /* AB: cross-correlation of the AB-weighted windows. */
    codelet_forward_batch(pb, packAB_B, 0);
    codelet_forward_batch(pb, packAB_A, 1);
    codelet_emit_xcorr_batch(pb, packC);
    for (int l = 0; l < L_real; ++l) {
        const float *plane = &packC[(size_t)l * numel];
        float s = 1.0f;
        if (bPerPairNorm) {
            if (!(energyAA[l] > 0.0f) || !(energyBB[l] > 0.0f)) continue;
            /* Square roots first: the energy product overflows float32 on
             * pre-scaled float images; each root does not. */
            s = 1.0f / (sqrtf(energyAA[l]) * sqrtf(energyBB[l]));
        }
        for (int i = 0; i < out_h; ++i)
            for (int j = 0; j < out_w; ++j)
                outAB[i * out_w + j] += s * plane[(start_y + i) * W + (start_x + j)];
    }
    /* AA: auto-correlation of the auto-weighted A windows. */
    codelet_forward_batch(pb, packAA_A, 0);
    codelet_emit_power_batch(pb, 0, packC);
    for (int l = 0; l < L_real; ++l) {
        const float *plane = &packC[(size_t)l * numel];
        float s = 1.0f;
        if (bPerPairNorm) {
            if (!(energyAA[l] > 0.0f) || !(energyBB[l] > 0.0f)) continue;
            s = 1.0f / energyAA[l];
        }
        for (int i = 0; i < out_h; ++i)
            for (int j = 0; j < out_w; ++j)
                outAA[i * out_w + j] += s * plane[(start_y + i) * W + (start_x + j)];
    }
    /* BB: auto-correlation of the auto-weighted B windows. */
    codelet_forward_batch(pb, packBB_B, 0);
    codelet_emit_power_batch(pb, 0, packC);
    for (int l = 0; l < L_real; ++l) {
        const float *plane = &packC[(size_t)l * numel];
        float s = 1.0f;
        if (bPerPairNorm) {
            if (!(energyAA[l] > 0.0f) || !(energyBB[l] > 0.0f)) continue;
            s = 1.0f / energyBB[l];
        }
        for (int i = 0; i < out_h; ++i)
            for (int j = 0; j < out_w; ++j)
                outBB[i * out_w + j] += s * plane[(start_y + i) * W + (start_x + j)];
    }
}

/**
 * Ensemble-optimized cross-correlation with internal accumulation.
 * Parallel over windows, batched over images (one image per SIMD lane).
 *
 * If nFitWindowSize is not NULL, extracts only the central region of each
 * correlation plane for accumulation. This reduces memory usage and fitting time.
 *
 * Stage B note: the original computed a per-image mean and energy that were
 * never used by the accumulation (ensemble does not mean-subtract here -- that
 * happens via background correlation in Python). Those provably-dead sums are
 * dropped; the windowing (image * weight) that feeds the FFT is unchanged, so
 * the accumulated output is identical.
 *
 * NOT yet validated end-to-end (instantaneous was the validated path); built on
 * the gate-proven batched primitives and to be validated with the user.
 */
unsigned char bulkxcorr2d_accumulate(
    const float *fImageA_stack, const float *fImageB_stack, const float *fMask,
    const int *nImageSize, int N_images,
    const float *fWinCtrsX, const float *fWinCtrsY, const int *nWindows,
    const float *fWindowWeightA, const float *fWindowWeightB,
    const int *nWindowSize,
    const int *nFitWindowSize,  /* output size, NULL = use full nWindowSize */
    float *fCorrelPlane_Sum)
{
    int nWindowsTotal = nWindows[0] * nWindows[1];
    int nPxPerWindow = nWindowSize[0] * nWindowSize[1];  /* FFT computation size */
    int nImagePixels = nImageSize[0] * nImageSize[1];
    unsigned uError = ERROR_NONE;

    /* Determine output dimensions */
    int out_h = nFitWindowSize ? nFitWindowSize[0] : nWindowSize[0];
    int out_w = nFitWindowSize ? nFitWindowSize[1] : nWindowSize[1];
    int nPxPerOutput = out_h * out_w;

    /* Extraction offsets (centered) */
    int start_y = (nWindowSize[0] - out_h) / 2;
    int start_x = (nWindowSize[1] - out_w) / 2;

    /* NOTE: Output buffer is NOT zeroed here — the caller is responsible for
     * clearing buffers before the first call.  This allows multiple calls to
     * += accumulate into the same buffer without losing previous data. */

    /* Parallel over windows; batched over images (one image per SIMD lane). */
    #pragma omp parallel \
        default(none) \
        shared(fImageA_stack, fImageB_stack, fMask, nImageSize, N_images, \
               fWinCtrsX, fWinCtrsY, nWindows, fWindowWeightA, fWindowWeightB, \
               nWindowSize, fCorrelPlane_Sum, nPxPerWindow, nWindowsTotal, nImagePixels, \
               out_h, out_w, nPxPerOutput, start_y, start_x) \
        reduction(|:uError)
    {
        const int LANES = codelet_lanes();
        const int numel = nPxPerWindow;
        const int W = nWindowSize[1];

        codelet_plan_b *pb = codelet_plan_create_batched(nWindowSize[0], nWindowSize[1]);
        float *packA = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packB = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packC = (float*)malloc((size_t)LANES * numel * sizeof(float));

        /* Every thread enters the worksharing loop even when its scratch could
         * not be allocated (it then skips its windows): a thread that left the
         * region early would leave the others waiting at the loop's barrier. */
        const int bReady = pb && packA && packB && packC;
        if (!bReady) uError = ERROR_NOMEM;

        /* Outer loop: parallel over windows */
        int iWindowIdx;  /* MSVC OpenMP needs the counter declared outside the for-init */
        #pragma omp for schedule(static)
        for (iWindowIdx = 0; iWindowIdx < nWindowsTotal; ++iWindowIdx)
        {
            if (!bReady) continue;
            int ii = iWindowIdx % nWindows[1];  /* column */
            int jj = iWindowIdx / nWindows[1];  /* row */

            if (fMask[iWindowIdx] == 1) continue;

            int row_min = (int)floor(fWinCtrsY[jj] - ((float)nWindowSize[0]-1.0f)/2.0f + 0.5f);
            int col_min = (int)floor(fWinCtrsX[ii] - ((float)nWindowSize[1]-1.0f)/2.0f + 0.5f);
            if (row_min < 0 || col_min < 0 ||
                row_min + nWindowSize[0] > nImageSize[0] ||
                col_min + nWindowSize[1] > nImageSize[1]) continue;

            /* This thread owns this window's output (offset uses nPxPerOutput). */
            float *out_ptr = &fCorrelPlane_Sum[(size_t)iWindowIdx * nPxPerOutput];

            int batch = 0;
            for (int n = 0; n < N_images; ++n)
            {
                const float *fImageA = &fImageA_stack[(size_t)n * nImagePixels];
                const float *fImageB = &fImageB_stack[(size_t)n * nImagePixels];

                float *pA = &packA[(size_t)batch * numel];
                float *pB = &packB[(size_t)batch * numel];
                for (int i = 0; i < nWindowSize[0]; ++i) {
                    for (int j = 0; j < nWindowSize[1]; ++j) {
                        int img_idx = (row_min + i) * nImageSize[1] + (col_min + j);
                        int win_idx = i * nWindowSize[1] + j;
                        /* A pixel with no data (NaN) in either frame is left
                         * out of both windows. */
                        const float a = fImageA[img_idx], b = fImageB[img_idx];
                        const int bValid = (a == a) & (b == b);
                        pA[win_idx] = bValid ? a * fWindowWeightA[win_idx] : 0.0f;
                        pB[win_idx] = bValid ? b * fWindowWeightB[win_idx] : 0.0f;
                    }
                }
                batch++;

                if (batch == LANES) {
                    accum_flush_batch(pb, LANES, numel, packB, packA, packC,
                                      out_ptr, out_h, out_w, start_y, start_x, W);
                    batch = 0;
                }
            }
            /* Tail: zero-pad unused lanes, accumulate only the real ones. */
            if (batch > 0) {
                memset(&packA[(size_t)batch * numel], 0, (size_t)(LANES - batch) * numel * sizeof(float));
                memset(&packB[(size_t)batch * numel], 0, (size_t)(LANES - batch) * numel * sizeof(float));
                accum_flush_batch(pb, batch, numel, packB, packA, packC,
                                  out_ptr, out_h, out_w, start_y, start_x, W);
            }
        }

        if (pb) codelet_plan_destroy_batched(pb);
        free(packA); free(packB); free(packC);
    }

    return uError;
}

/**
 * Fused triple cross-correlation with internal accumulation.
 *
 * Computes AB (cross-correlation), AA and BB (auto-correlations) in a
 * single pass per window per image.  FFT(A) and FFT(B) are computed
 * ONCE and reused for all three products, eliminating 4 of the 6
 * forward FFTs that the 3× bulkxcorr2d_accumulate path requires.
 *
 * For AB:   IFFT( FFT(weightA·A) · conj(FFT(weightB·B)) )
 * For AA:   IFFT( |FFT(autoW·A)|² )
 * For BB:   IFFT( |FFT(autoW·B)|² )
 *
 * The auto-correlation uses autoWeightA/autoWeightB (typically the
 * same full Hanning window for both) so the particle sigma matches.
 *
 * Output layout per plane: nWindowsTotal × nPxPerOutput  (row-major).
 * Three separate output buffers: fCorrAB_Sum, fCorrAA_Sum, fCorrBB_Sum.
 */
unsigned char bulkxcorr2d_accumulate_triple(
    const float *fImageA_stack,
    const float *fImageB_stack,
    const float *fMask,
    const int   *nImageSize,
    int          N_images,
    const float *fWinCtrsX,
    const float *fWinCtrsY,
    const int   *nWindows,
    /* AB weights (may be asymmetric for single mode) */
    const float *fWindowWeightA_AB,
    const float *fWindowWeightB_AB,
    /* AA/BB weights (always full/symmetric) */
    const float *fAutoWeightA,
    const float *fAutoWeightB,
    const int   *nWindowSize,
    const int   *nFitWindowSize,
    /* bMeanSubtract: subtract each window's weighted mean (per buffer support,
     * mean_W = sum(W*X)/sum(W)) before weighting — per-pair pedestal removal
     * ('window_mean' background method). bPerPairNorm: scale each pair's
     * contribution by its zero-lag auto energies (see triple_flush_batch). */
    int          bMeanSubtract,
    int          bPerPairNorm,
    float       *fCorrAB_Sum,
    float       *fCorrAA_Sum,
    float       *fCorrBB_Sum)
{
    int nWindowsTotal = nWindows[0] * nWindows[1];
    int nPxPerWindow  = nWindowSize[0] * nWindowSize[1];
    int nImagePixels  = nImageSize[0] * nImageSize[1];
    unsigned uError   = ERROR_NONE;

    /* Output dimensions (central extraction if nFitWindowSize != NULL) */
    int out_h = nFitWindowSize ? nFitWindowSize[0] : nWindowSize[0];
    int out_w = nFitWindowSize ? nFitWindowSize[1] : nWindowSize[1];
    int nPxPerOutput = out_h * out_w;
    int start_y = (nWindowSize[0] - out_h) / 2;
    int start_x = (nWindowSize[1] - out_w) / 2;

    /* Window element count. */
    int numel = nWindowSize[0] * nWindowSize[1];

    /* Weight sums for the weighted means (constant across windows/images).
     * No AB A-side sum: the AB A-window uses the auto-support (matched) mean. */
    float fSumW_AB_B = 0.0f, fSumW_auto_A = 0.0f, fSumW_auto_B = 0.0f;
    if (bMeanSubtract) {
        for (int i = 0; i < numel; ++i) {
            fSumW_AB_B  += fWindowWeightB_AB[i];
            fSumW_auto_A += fAutoWeightA[i];
            fSumW_auto_B += fAutoWeightB[i];
        }
    }

    /* NOTE: Output buffers are NOT zeroed here — the caller is responsible for
     * clearing buffers before the first call.  This allows multiple calls to
     * += accumulate into the same buffer without losing previous data. */

    /* Parallel over windows; batched over images (one image per SIMD lane). The
     * three distinct weightings (AB asymmetric, AA/BB auto) are preserved: each
     * image fills four pre-weighted lane buffers, and a full batch runs one
     * batched AB xcorr + AA power + BB power. */
    #pragma omp parallel \
        default(none) \
        shared(fImageA_stack, fImageB_stack, fMask, nImageSize, N_images, \
               fWinCtrsX, fWinCtrsY, nWindows, \
               fWindowWeightA_AB, fWindowWeightB_AB, fAutoWeightA, fAutoWeightB, \
               nWindowSize, fCorrAB_Sum, fCorrAA_Sum, fCorrBB_Sum, \
               nPxPerWindow, nWindowsTotal, nImagePixels, numel, \
               out_h, out_w, nPxPerOutput, start_y, start_x, \
               bMeanSubtract, bPerPairNorm, \
               fSumW_AB_B, fSumW_auto_A, fSumW_auto_B) \
        reduction(|:uError)
    {
        const int LANES = codelet_lanes();
        const int W = nWindowSize[1];

        codelet_plan_b *pb = codelet_plan_create_batched(nWindowSize[0], nWindowSize[1]);
        /* Per-image raw extraction (one image at a time before weighting). */
        float *fRawA = (float*)malloc((size_t)numel * sizeof(float));
        float *fRawB = (float*)malloc((size_t)numel * sizeof(float));
        /* Four pre-weighted lane buffers, packed [LANES][numel]. */
        float *packAB_B = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packAB_A = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packAA_A = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packBB_B = (float*)malloc((size_t)LANES * numel * sizeof(float));
        float *packC    = (float*)malloc((size_t)LANES * numel * sizeof(float));
        /* Per-lane weighted window energies (zero-lag auto values). */
        float *energyAA = (float*)malloc((size_t)LANES * sizeof(float));
        float *energyBB = (float*)malloc((size_t)LANES * sizeof(float));

        /* Every thread enters the worksharing loop even when its scratch could
         * not be allocated (it then skips its windows): a thread that left the
         * region early would leave the others waiting at the loop's barrier. */
        const int bReady = pb && fRawA && fRawB && packAB_B && packAB_A &&
                           packAA_A && packBB_B && packC && energyAA && energyBB;
        if (!bReady) uError = ERROR_NOMEM;

        /* ---- parallel over windows ------------------------------------ */
        int iWindowIdx;  /* MSVC OpenMP needs the counter declared outside the for-init */
        #pragma omp for schedule(static)
        for (iWindowIdx = 0; iWindowIdx < nWindowsTotal; ++iWindowIdx)
        {
            if (!bReady) continue;
            int ii = iWindowIdx % nWindows[1];
            int jj = iWindowIdx / nWindows[1];
            if (fMask[iWindowIdx] == 1) continue;

            int row_min = (int)floor(fWinCtrsY[jj] - ((float)nWindowSize[0]-1.0f)/2.0f + 0.5f);
            int col_min = (int)floor(fWinCtrsX[ii] - ((float)nWindowSize[1]-1.0f)/2.0f + 0.5f);
            if (row_min < 0 || col_min < 0 ||
                row_min + nWindowSize[0] > nImageSize[0] ||
                col_min + nWindowSize[1] > nImageSize[1]) continue;

            float *outAB = &fCorrAB_Sum[(size_t)iWindowIdx * nPxPerOutput];
            float *outAA = &fCorrAA_Sum[(size_t)iWindowIdx * nPxPerOutput];
            float *outBB = &fCorrBB_Sum[(size_t)iWindowIdx * nPxPerOutput];

            /* ---- batched over images ---------------------------------- */
            int batch = 0;
            for (int n = 0; n < N_images; ++n)
            {
                const float *fImageA = &fImageA_stack[(size_t)n * nImagePixels];
                const float *fImageB = &fImageB_stack[(size_t)n * nImagePixels];

                /* Extract raw pixels for this image. */
                for (int i = 0; i < nWindowSize[0]; ++i) {
                    for (int j = 0; j < nWindowSize[1]; ++j) {
                        int img_idx = (row_min + i) * nImageSize[1] + (col_min + j);
                        int win_idx = i * nWindowSize[1] + j;
                        fRawA[win_idx] = fImageA[img_idx];
                        fRawB[win_idx] = fImageB[img_idx];
                    }
                }

                /* Weighted means per buffer support (window_mean pedestal
                 * removal): mean_W = sum(W*X)/sum(W). For flat square weights
                 * this is the plain window mean (Westerweel's mean2). The AB
                 * A-side uses the AUTO-support mean (matched-mean): removing
                 * the mean over the small singlepix support carves a spectral
                 * hole of width ~1/A-rows into T = AB/sqrt(AA*BB) while the
                 * autos carve only ~1/sum-rows — the mismatch suppresses ring-1
                 * bins and biases the k-space fit (Syy under-read). Matching
                 * the supports (identical weights in std mode, so bit-identical
                 * there) leaves only the A-window's own Fejer leakage. */
                /* A pixel with no data (NaN) in either frame is left out of
                 * all four buffers and of the window means: the pair is
                 * correlated on the support common to both frames. A window
                 * with no missing pixel takes the full-window sums. */
                int nMissing = 0;
                for (int i = 0; i < numel; ++i)
                    nMissing += (fRawA[i] != fRawA[i]) | (fRawB[i] != fRawB[i]);
                /* No pixel of the window valid in both frames: the pair has no
                 * valid pixel pair at any lag. It adds nothing to the window's
                 * sums and takes no lane (its buffers would be all zero), and
                 * the window, all of it missing, is dropped as too little data
                 * by the caller. Every mean weight is positive (square or
                 * gaussian taper, all-ones single-mode sum window), so a pair
                 * with a valid pixel has positive weight sums below. */
                if (nMissing == numel) continue;

                float mAB_B = 0.0f, mAuto_A = 0.0f, mAuto_B = 0.0f;
                if (bMeanSubtract && nMissing == 0) {
                    float sAB_B = 0.0f, sAuto_A = 0.0f, sAuto_B = 0.0f;
                    for (int i = 0; i < numel; ++i) {
                        sAB_B  += fRawB[i] * fWindowWeightB_AB[i];
                        sAuto_A += fRawA[i] * fAutoWeightA[i];
                        sAuto_B += fRawB[i] * fAutoWeightB[i];
                    }
                    mAB_B  = sAB_B  / fSumW_AB_B;
                    mAuto_A = sAuto_A / fSumW_auto_A;
                    mAuto_B = sAuto_B / fSumW_auto_B;
                } else if (bMeanSubtract) {
                    float sAB_B = 0.0f, sAuto_A = 0.0f, sAuto_B = 0.0f;
                    float wAB_B = 0.0f, wAuto_A = 0.0f, wAuto_B = 0.0f;
                    for (int i = 0; i < numel; ++i) {
                        if (fRawA[i] != fRawA[i] || fRawB[i] != fRawB[i]) continue;
                        sAB_B  += fRawB[i] * fWindowWeightB_AB[i];
                        sAuto_A += fRawA[i] * fAutoWeightA[i];
                        sAuto_B += fRawB[i] * fAutoWeightB[i];
                        wAB_B  += fWindowWeightB_AB[i];
                        wAuto_A += fAutoWeightA[i];
                        wAuto_B += fAutoWeightB[i];
                    }
                    mAB_B  = sAB_B  / wAB_B;
                    mAuto_A = sAuto_A / wAuto_A;
                    mAuto_B = sAuto_B / wAuto_B;
                }

                /* Fill the four pre-weighted lane buffers (slot/weight layout
                 * matches the original: AB slot0=B_AB slot1=A_AB; AA=auto·A;
                 * BB=auto·B). */
                float *pAB_B = &packAB_B[(size_t)batch * numel];
                float *pAB_A = &packAB_A[(size_t)batch * numel];
                float *pAA_A = &packAA_A[(size_t)batch * numel];
                float *pBB_B = &packBB_B[(size_t)batch * numel];
                float eAA = 0.0f, eBB = 0.0f;
                if (nMissing == 0) {
                    for (int i = 0; i < numel; ++i) {
                        pAB_B[i] = (fRawB[i] - mAB_B) * fWindowWeightB_AB[i];
                        pAB_A[i] = (fRawA[i] - mAuto_A) * fWindowWeightA_AB[i];
                        pAA_A[i] = (fRawA[i] - mAuto_A) * fAutoWeightA[i];
                        pBB_B[i] = (fRawB[i] - mAuto_B) * fAutoWeightB[i];
                        eAA += pAA_A[i] * pAA_A[i];
                        eBB += pBB_B[i] * pBB_B[i];
                    }
                } else {
                    for (int i = 0; i < numel; ++i) {
                        if (fRawA[i] != fRawA[i] || fRawB[i] != fRawB[i]) {
                            pAB_B[i] = 0.0f; pAB_A[i] = 0.0f; pAA_A[i] = 0.0f; pBB_B[i] = 0.0f;
                            continue;
                        }
                        pAB_B[i] = (fRawB[i] - mAB_B) * fWindowWeightB_AB[i];
                        pAB_A[i] = (fRawA[i] - mAuto_A) * fWindowWeightA_AB[i];
                        pAA_A[i] = (fRawA[i] - mAuto_A) * fAutoWeightA[i];
                        pBB_B[i] = (fRawB[i] - mAuto_B) * fAutoWeightB[i];
                        eAA += pAA_A[i] * pAA_A[i];
                        eBB += pBB_B[i] * pBB_B[i];
                    }
                }
                energyAA[batch] = eAA;
                energyBB[batch] = eBB;
                batch++;

                if (batch == LANES) {
                    triple_flush_batch(pb, LANES, numel,
                        packAB_B, packAB_A, packAA_A, packBB_B, packC,
                        outAB, outAA, outBB, out_h, out_w, start_y, start_x, W,
                        bPerPairNorm, energyAA, energyBB);
                    batch = 0;
                }
            } /* end image loop */

            /* Tail: zero-pad unused lanes, accumulate only the real ones. */
            if (batch > 0) {
                size_t padoff = (size_t)batch * numel;
                size_t padlen = (size_t)(LANES - batch) * numel * sizeof(float);
                memset(&packAB_B[padoff], 0, padlen);
                memset(&packAB_A[padoff], 0, padlen);
                memset(&packAA_A[padoff], 0, padlen);
                memset(&packBB_B[padoff], 0, padlen);
                triple_flush_batch(pb, batch, numel,
                    packAB_B, packAB_A, packAA_A, packBB_B, packC,
                    outAB, outAA, outBB, out_h, out_w, start_y, start_x, W,
                    bPerPairNorm, energyAA, energyBB);
            }
        } /* end window loop */

        if (pb) codelet_plan_destroy_batched(pb);
        free(fRawA); free(fRawB);
        free(packAB_B); free(packAB_A); free(packAA_A); free(packBB_B); free(packC);
        free(energyAA); free(energyBB);
    } /* end omp parallel */

    return uError;
}


/* fminvec, find minimum element in vector */
float fminvec(const float *fVec, int n)
{
	int i;
	float ret;

	ret = fVec[0];
	for(i = 1; i < n; ++i)
		ret = MIN(ret, fVec[i]);

	return ret;
}

/* fmaxvec, find maximum element in vector */
float fmaxvec(const float *fVec, int n)
{
	int i;
	float ret;

	ret = fVec[0];
	for(i = 1; i < n; ++i)
		ret = MAX(ret, fVec[i]);

	return ret;
}
