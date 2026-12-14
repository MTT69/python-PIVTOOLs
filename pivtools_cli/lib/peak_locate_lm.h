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
 * the scalar and batch paths, peak_detectability) uses these two bounds. The
 * 3x3 local-maximum test reads one sample past each bound, so the region needs n/2 - n/4 >= 1 and n/2 + n/4 <= n - 2, which holds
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
 * batch search and peak_detectability cannot drift apart. */
static inline int peak_is_local_max_3x3(const float *xcorr, int i, int j, int n1, float v)
{
	for(int di = -1; di <= 1; ++di)
		for(int dj = -1; dj <= 1; ++dj)
			if(xcorr[(i + di) * n1 + (j + dj)] > v) return 0;
	return 1;
}

/* How many times the fit patch may step to a brighter compensated neighbour.
 * The compensation (nPx / (W conv W)) changes by a few percent per sample, so
 * the compensated top lies within a sample or two of the raw one; two steps
 * is the reach the rule was measured with. */
#define PEAK_RECENTRE_MAX_STEPS 2

/* Cut the PKSIZE_X x PKSIZE_Y fit patch around (*i0, *j0) from the raw plane
 * src (n0 x n1), each sample multiplied by the loss-of-correlation
 * compensation at its own plane coordinate (fPlaneWeight, nullable = none).
 *
 * The peak search runs on the raw plane, whose correlation values are reduced
 * away from the zero shift. On a broad peak the compensation can therefore
 * lift a neighbour above the sample the search chose. The three-point
 * estimator is bounded to half a sample only when its centre is the top of
 * the values it fits. With recentre != 0 (the three-point estimator is the
 * result), while a sample of the centre 3x3 is brighter than the centre the
 * patch steps onto the brightest one and is cut again from the raw plane
 * (never weighted twice), at most PEAK_RECENTRE_MAX_STEPS times and never to
 * where the patch would leave the plane. The LM fits pass recentre = 0: they
 * fit the whole patch with a free centre, and on real planes moving their
 * patch changed nothing for the better. *i0, *j0 return the centre used. One
 * definition, so the scalar and batch fitters cannot drift apart. */
static inline void peak_extract_patch(const float *src, const int *N, const float *fPlaneWeight,
                                      int recentre, int *i0, int *j0, float *sub)
{
	const int ci = (PKSIZE_X - 1) / 2, cj = (PKSIZE_Y - 1) / 2;
	for(int step = 0; ; ++step) {
		for(int i = 0; i < PKSIZE_X; ++i) {
			for(int j = 0; j < PKSIZE_Y; ++j) {
				int idx = (*i0 + i - ci) * N[1] + (*j0 + j - cj);
				sub[i * PKSIZE_Y + j] = fPlaneWeight ? src[idx] * fPlaneWeight[idx] : src[idx];
			}
		}
		if(!recentre || step == PEAK_RECENTRE_MAX_STEPS) return;
		int bi = 0, bj = 0;
		float best = sub[ci * PKSIZE_Y + cj];
		for(int di = -1; di <= 1; ++di) {
			for(int dj = -1; dj <= 1; ++dj) {
				float v = sub[(ci + di) * PKSIZE_Y + (cj + dj)];
				if(v > best) { best = v; bi = di; bj = dj; }
			}
		}
		if(bi == 0 && bj == 0) return;
		int ni = *i0 + bi, nj = *j0 + bj;
		if(ni < ci || ni >= N[0] - ci || nj < cj || nj >= N[1] - cj) return;
		*i0 = ni; *j0 = nj;
	}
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
 * detection always runs on the raw plane. For the three-point estimator the
 * patch is then centred on the brightest compensated sample
 * (peak_extract_patch). NULL = no compensation.
 * The reported height stays the raw-plane value at the searched peak.
 * Invalid results are NaN: peak_loc row/col = NaN (height 0, std_dev 0) when
 * the peak search fails (flat/border/no-local-max) OR when the LM fit fails
 * (solver breakdown, iteration cap with a large misfit, or a width on its
 * limit). A fit that converges or stalls at its best fit is a vector. */
PEAK_EXPORT void lsqpeaklocate_lm(const float *xcorr, const int *N, float *peak_loc, int nPeaks, int iFitType, float *std_dev, const float *fPlaneWeight);

/* Peak detectability (PIVware pwInterrogateDisplacement SNR type 2): ratio of
 * the tallest to the second-tallest 3x3 local maximum, over the SAME candidate
 * set as the lsqpeaklocate_lm search (quarter region, positive, non-strict
 * local max). No candidate or no second positive candidate -> 0 (PIVware
 * convention). Diagnostic only — never used as a gate in C. */
PEAK_EXPORT float peak_detectability(const float *xcorr, const int *N);

/* 1 when an n0 x n1 plane is large enough for the search region's 3x3
 * local-maximum test to stay inside the plane on both axes, else 0. */
PEAK_EXPORT int peak_search_fits_plane(const int *N);

/* Returns 1 if this CPU can run the SIMD kernels this binary was built with.
 * Lives in the scalar TU (compiled with no arch flags on every platform) so
 * calling it is always safe, even on a CPU below the wheel's ISA floor. */
PEAK_EXPORT int pivtools_cpu_supported(void);

#endif
