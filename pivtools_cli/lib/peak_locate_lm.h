#ifndef PEAK_LOCATE_LM_H
#define PEAK_LOCATE_LM_H

#ifdef _WIN32
#define PEAK_EXPORT __declspec(dllexport)
#else
#define PEAK_EXPORT
#endif

/**** defines ****/
/* Peak localization window size (odd numbers only: 3, 5, 7, 9, ...)
 * 5×5 is optimal for most PIV applications
 * 7×7 provides more robustness for noisy data but is ~2x slower
 * 3×3 is faster but less accurate
 */
#define PKSIZE_X    5
#define PKSIZE_Y    5

/* Peak search region along one plane axis of n samples, inclusive plane
 * indices. The zero lag sits at index n/2, so the region is the integer lags
 * -n/4 .. +n/4 (C integer division): the quarter rule |disp| <= n/4, the same
 * reach on both sides. Every search over the region (the fitter's peak search,
 * the scalar and batch paths, peak_detectability, peak_beyond_search_region)
 * uses these two bounds. The 3x3 local-maximum test reads one sample past each
 * bound, so the region needs n/2 - n/4 >= 1 and n/2 + n/4 <= n - 2, which holds
 * for n >= 5 (peak_search_fits_plane).
 *
 * Window sizes reach the correlator only from the FFT sizes the codelet engine
 * is built for (8, 12, 16, 24, 32, 48, 64, 96, 128; the run's config check
 * refuses any other), so n is even and at least 8 in production. An odd n never
 * occurs; the lag convention (index - n/2) assumes an even n. At n = 8 a peak
 * at +n/4 lies on the fit border (index 6 of 8) and returns the failed-fit
 * sentinel, while -n/4 is fitted. */
#define PEAK_SEARCH_LO(n) ((n) / 2 - (n) / 4)
#define PEAK_SEARCH_HI(n) ((n) / 2 + (n) / 4)

/* The candidate rule of every peak search: sample (i, j) of a plane with n1
 * columns is a non-strict 3x3 local maximum of value v when no neighbour is
 * strictly larger. A plateau's samples are all candidates; the searches keep
 * the first in row-major order. One definition, so the fitter's search, the
 * batch search, peak_detectability and the large-displacement flag cannot
 * drift apart. */
static inline int peak_is_local_max_3x3(const float *xcorr, int i, int j, int n1, float v)
{
	for(int di = -1; di <= 1; ++di)
		for(int dj = -1; dj <= 1; ++dj)
			if(xcorr[(i + di) * n1 + (j + dj)] > v) return 0;
	return 1;
}

/******************************************************************************
 * Fast Levenberg-Marquardt peak localization
 *
 * Drop-in replacement for GSL-based lsqpeaklocate
 * Optimized for PIV correlation peak fitting with:
 * - No external dependencies (GSL-free)
 * - Direct Jacobian computation
 * - Fast convergence for PIV peaks
 * - Reduced iteration count
 *****************************************************************************/

/* Main peak localization function.
 * Search (since 2026-07-13, Westerweel/PIVware style): all 3x3 local maxima in
 * the quarter-rule region |disp| <= N/4 are candidates; the largest is fitted.
 * fPlaneWeight (nullable): loss-of-correlation compensation nPx/(W conv W),
 * applied ONLY to the extracted PKSIZE fit patch at its own plane coordinates —
 * detection always runs on the raw plane. NULL = no compensation.
 * Invalid results are NaN: peak_loc row/col = NaN (height 0, std_dev 0) when
 * the peak search fails (flat/border/no-local-max) OR when the LM fit fails to
 * converge (since 2026-07-06). A finite result is a trustworthy fit. */
PEAK_EXPORT void lsqpeaklocate_lm(const float *xcorr, const int *N, float *peak_loc, int nPeaks, int iFitType, float *std_dev, const float *fPlaneWeight);

/* Peak detectability (PIVware pwInterrogateDisplacement SNR type 2): ratio of
 * the tallest to the second-tallest 3x3 local maximum, over the SAME candidate
 * set as the lsqpeaklocate_lm search (quarter region, positive, non-strict
 * local max). No candidate or no second positive candidate -> 0 (PIVware
 * convention). Diagnostic only — never used as a gate in C. */
PEAK_EXPORT float peak_detectability(const float *xcorr, const int *N);

/* Large-displacement flag: 1 when some positive non-strict 3x3 local maximum
 * OUTSIDE the search region is strictly taller than the tallest one inside it,
 * else 0. "Outside" is the rest of the plane less the fit border (the
 * (PKSIZE-1)/2 samples along each plane edge, where no fit patch fits). A
 * taller peak the search cannot reach means the displacement most likely
 * exceeds the quarter-rule reach and the in-region pick is a noise peak. Equal
 * heights do not flag. Runs on the raw plane, like the search. */
PEAK_EXPORT int peak_beyond_search_region(const float *xcorr, const int *N);

/* peak_detectability and peak_beyond_search_region from one scan of the search
 * region (its tallest candidate is both the detectability's peak 1 and the
 * flag's in-region height): returns the detectability, writes the flag (0 or
 * 1) to *beyond. Bit-identical to calling the two separately. */
PEAK_EXPORT float peak_detectability_and_reach(const float *xcorr, const int *N, unsigned char *beyond);

/* 1 when an n0 x n1 plane is large enough for the search region's 3x3
 * local-maximum test to stay inside the plane on both axes, else 0. */
PEAK_EXPORT int peak_search_fits_plane(const int *N);

/* Returns 1 if this CPU can run the SIMD kernels this binary was built with.
 * Lives in the scalar TU (compiled with no arch flags on every platform) so
 * calling it is always safe, even on a CPU below the wheel's ISA floor. */
PEAK_EXPORT int pivtools_cpu_supported(void);

#endif
