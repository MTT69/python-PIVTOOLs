import logging
import math
from abc import ABC, abstractmethod
from typing import Callable, List, Optional

import numpy as np

from pivtools_core.config import Config

# Fewest pad nodes per side: with two, a pixel between the outermost centre and the
# pad still has all four Keys taps (floor(t) - 1 .. floor(t) + 2) on nodes. The
# edge-pixel rule in _uniform_pad_nodes may ask for more.
MIN_PAD_NODES = 2


def _uniform_pad_nodes(
    first: float, last: float, spacing: float, extent: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pad nodes that continue a window-centre axis outward at its own spacing.

    The predictor is padded by replicate (``np.pad`` mode 'edge'); these are the
    positions of those padded nodes. Uniform spacing keeps the node-index
    interpolation (Keys a = -0.5, in ``fused_warp.c`` and in ``predictor_interp`` for
    the add-back) consistent with pixel distance: the old pad ``arange(0, ...)`` topped up with
    ``max(0, first - spacing)`` put two nodes at pixel 0 (and at ``extent - 1``),
    a ghost node inside the frame edge.

    Each side gets the fewest nodes, and at least ``MIN_PAD_NODES``, that place
    the edge pixel (0 before, ``extent - 1`` after) at least one node in from that
    end of the padded grid: every pixel then maps to an index t with
    1 <= t <= n - 2, and the pixel-to-index map is affine over the whole frame.
    Keys reads nodes floor(t) - 1 .. floor(t) + 2. For 1 <= t < n - 2 all four are
    nodes. At t = n - 2 exactly the last tap is one past the end, where its
    weight is 0 and the kernel clamps the index. Lanczos' outer taps can also
    reach past the end and are clamped to the end node, which under replicate
    padding holds the same value, so further nodes would change nothing.

    Parameters
    ----------
    first, last : float
        First and last measured window centre on this axis, in pixels.
    spacing : float
        Window spacing on this axis, in pixels.
    extent : int
        Image size on this axis (H or W), in pixels.

    Returns
    -------
    pre, post : np.ndarray
        Ascending float64 node positions before ``first`` and after ``last``.
    """
    n_pre = max(MIN_PAD_NODES, math.ceil(first / spacing) + 1)
    n_post = max(MIN_PAD_NODES, math.ceil((extent - 1 - last) / spacing) + 1)
    pre = first - spacing * np.arange(n_pre, 0, -1, dtype=np.float64)
    post = last + spacing * np.arange(1, n_post + 1, dtype=np.float64)
    return pre, post


def pass_vector_mask(
    vector_masks: Optional[List[np.ndarray]], pass_idx: int
) -> Optional[np.ndarray]:
    """The vector mask of one pass, or None when the run has no vector masks.

    Raises
    ------
    ValueError
        When vector masks were given but none for ``pass_idx``: a pass must never
        run unmasked because the list is short.
    """
    if not vector_masks:
        return None
    if pass_idx >= len(vector_masks):
        raise ValueError(
            f"vector masks were given for {len(vector_masks)} pass(es) but pass "
            f"{pass_idx + 1} has none"
        )
    return vector_masks[pass_idx]


class CrossCorrelator(ABC):
    @abstractmethod
    def correlate_batch(
        self, images: np.ndarray, config: Config, vector_masks: List[np.ndarray] = None
    ):
        pass

    def _require_one_shape_source(
        self, camera: int | None, precomputed_cache: dict | None
    ) -> None:
        """Refuse a correlator whose image shape would be ambiguous or missing.

        The window grid is built for one camera's image shape. It comes either
        from ``camera`` (detected through ``Config.image_shape_for``) or from a
        ``precomputed_cache`` built for one camera on the client, never both
        and never neither.
        """
        if (camera is None) == (precomputed_cache is None):
            raise ValueError(
                f"{type(self).__name__} needs exactly one of camera (to build its "
                "window grid from that camera's image shape) or precomputed_cache "
                "(a cache built for one camera), got "
                f"{'both' if camera is not None else 'neither'}."
            )

    def _require_frame_shape(self, images: np.ndarray) -> None:
        """Refuse a batch whose frames differ from the shape the grid was built for.

        Cameras on one rig can differ in shape, and a correlator or its cache
        belongs to one camera. Without this check a cache built for one camera
        would lay its window grid over another camera's frames.
        """
        frame_shape = tuple(images.shape[-2:])
        if frame_shape != (self.H, self.W):
            raise ValueError(
                f"{type(self).__name__} was built for {self.H} x {self.W} frames "
                f"(H x W), got a batch of {frame_shape[0]} x {frame_shape[1]}. A "
                "correlator and its cache belong to one camera's image shape; "
                "build one per camera."
            )

    @staticmethod
    def _window_weight_fun(
        wsize: tuple[int, int],
        window_type: str,
        SumWindow: tuple[int, int] = None,
    ) -> np.ndarray:
        """
        Generate a 2D cross-correlation weighting window.

        Parameters
        ----------
        wsize : tuple[int, int]
            Size of the window (rows, cols)
        window_type : str
            Type of window: 'square' or 'gaussian' (user tapers, ``WINDOW_TYPES``),
            or the single-mode masks 'bsingle' and 'singlepix'.
        SumWindow : tuple[int, int] | None
            Only used for 'bsingle' and 'singlepix' types to define the outer matrix size.

        Returns
        -------
        weight : np.ndarray
            2D array of shape wsize representing the weighting window
        """
        m, n = wsize
        weight = np.zeros((m, n), dtype=np.float32)

        if window_type == "square":
            weight[:] = 1.0

        elif window_type == "bsingle":
            if SumWindow is None:
                raise ValueError("SumWindow must be provided for 'bsingle'")
            weight = np.ones(SumWindow, dtype=np.float32)

        elif window_type == "gaussian":
            win_x = np.arange(-m / 2 + 0.5, m / 2, dtype=np.float32)
            win_y = np.arange(-n / 2 + 0.5, n / 2, dtype=np.float32)
            xm, ym = np.meshgrid(win_x, win_y, indexing="ij")
            alpha = 1.0
            weight = np.exp(
                -0.5 * ((alpha * xm / (m / 2)) ** 2 + (alpha * ym / (n / 2)) ** 2)
            )

        elif window_type == "singlepix":
            if SumWindow is None:
                raise ValueError("SumWindow must be provided for 'singlepix'")
            weight = np.zeros(SumWindow, dtype=np.float32)
            start_row = int(np.ceil((SumWindow[0] - m) / 2))
            end_row = start_row + m
            start_col = int(np.ceil((SumWindow[1] - n) / 2))
            end_col = start_col + n
            weight[start_row:end_row, start_col:end_col] = 1.0

        else:
            raise ValueError(f"Unrecognized window type '{window_type}'")

        return weight

    def _cache_window_padding_unified(
        self,
        config: Config,
        window_sizes: List[tuple],
        window_type: str,
        compute_window_fn: Callable[[int, Config], tuple],
        first_pass_ksize: tuple = (1, 1),
    ) -> None:
        """
        Unified window padding cache for both instantaneous and ensemble modes.

        Parameters
        ----------
        config : Config
            Configuration object
        window_sizes : List[tuple]
            List of (height, width) window sizes for each pass
        window_type : str
            Window taper ('square' or 'gaussian'), also used to build the
            predictor smoothing kernel.
        compute_window_fn : Callable
            Function to compute window centers:
            fn(pass_idx, config) -> (spacing_x, spacing_y, ctrs_x, ctrs_y, padding)
            where padding is (top, bottom, left, right) tuple
        first_pass_ksize : tuple
            Kernel size for first pass smoothing. (1,1) for ensemble, (0,0) for instantaneous.
        """
        self.win_ctrs_x: list[np.ndarray] = []
        self.win_ctrs_y: list[np.ndarray] = []
        self.win_spacing_x: list[int] = []
        self.win_spacing_y: list[int] = []
        self.win_ctrs_x_all: list[np.ndarray] = []
        self.win_ctrs_y_all: list[np.ndarray] = []
        self.n_pre_all: list[tuple[int, int]] = []
        self.n_post_all: list[tuple[int, int]] = []
        self.ksize_filt: list[tuple[int, int]] = []
        self.sd: list[float] = []
        self.G_smooth_predictor: list[np.ndarray] = []
        self.padding_per_pass: list[
            tuple[int, int, int, int]
        ] = []  # For single mode coordinate conversion

        H, W = self.H, self.W

        for pass_idx in range(len(window_sizes)):
            spacing_x, spacing_y, win_ctrs_x, win_ctrs_y, padding = compute_window_fn(
                pass_idx, config
            )
            self.padding_per_pass.append(padding)

            # Padded window centres: the grid continued outward at its own spacing.
            win_ctrs_x_pre, win_ctrs_x_post = _uniform_pad_nodes(
                win_ctrs_x[0], win_ctrs_x[-1], spacing_x, W
            )
            win_ctrs_x_all = np.concatenate(
                [win_ctrs_x_pre, win_ctrs_x, win_ctrs_x_post]
            )
            win_ctrs_y_pre, win_ctrs_y_post = _uniform_pad_nodes(
                win_ctrs_y[0], win_ctrs_y[-1], spacing_y, H
            )
            win_ctrs_y_all = np.concatenate(
                [win_ctrs_y_pre, win_ctrs_y, win_ctrs_y_post]
            )

            n_pre = (len(win_ctrs_y_pre), len(win_ctrs_x_pre))
            n_post = (len(win_ctrs_y_post), len(win_ctrs_x_post))

            self.win_ctrs_x.append(win_ctrs_x.astype(np.float32))
            self.win_ctrs_y.append(win_ctrs_y.astype(np.float32))
            self.win_spacing_x.append(spacing_x)
            self.win_spacing_y.append(spacing_y)
            self.win_ctrs_x_all.append(win_ctrs_x_all.astype(np.float32))
            self.win_ctrs_y_all.append(win_ctrs_y_all.astype(np.float32))
            self.n_pre_all.append(n_pre)
            self.n_post_all.append(n_post)

            if pass_idx == 0:
                self.ksize_filt.append(first_pass_ksize)
                if first_pass_ksize == (0, 0):
                    self.sd.append(0.0)
                else:
                    self.sd.append(np.sqrt(np.prod(first_pass_ksize)) / 3 * 0.65)
                self.G_smooth_predictor.append(np.ones((1, 1), dtype=np.float32))
            else:
                # MATLAB: ksize_filt = round(wsize_old ./ win_spacing_old) + 1
                # wsize_old = previous pass WINDOW SIZE, win_spacing_old = previous pass SPACING
                prev_win_size = (
                    window_sizes[pass_idx - 1][0],
                    window_sizes[pass_idx - 1][1],
                )
                prev_spacing = (
                    self.win_spacing_y[pass_idx - 1],
                    self.win_spacing_x[pass_idx - 1],
                )
                k_filt = (
                    np.round(np.array(prev_win_size) / np.array(prev_spacing)).astype(
                        int
                    )
                    + 1
                )
                k_filt_list = [int(k) for k in k_filt.tolist()]
                k_filt_tuple = (
                    k_filt_list[0] + (k_filt_list[0] % 2 == 0),
                    k_filt_list[1] + (k_filt_list[1] % 2 == 0),
                )
                self.ksize_filt.append(k_filt_tuple)
                self.sd.append(np.sqrt(np.prod(k_filt_tuple)) / 3 * 0.65)
                g_kernel = self._window_weight_fun(k_filt_tuple, window_type)
                g_kernel = g_kernel.astype(np.float32)
                g_kernel /= max(np.sum(g_kernel), 1e-12)
                self.G_smooth_predictor.append(g_kernel)

        logging.debug(f"Cached window padding for {len(window_sizes)} passes")

    def _cache_interpolation_grids_unified(
        self,
        config: Config,
        window_sizes: List[tuple],
        include_first_pass: bool = True,
    ) -> None:
        """
        Unified interpolation grid cache for both instantaneous and ensemble modes.

        Parameters
        ----------
        config : Config
            Configuration object
        window_sizes : List[tuple]
            List of window sizes (used only for iteration count)
        include_first_pass : bool
            If True, cache grids for pass 0 as well. Ensemble mode needs this,
            instantaneous mode stores None for pass 0.
        """
        H, W = self.H, self.W

        y_coords = np.arange(H, dtype=np.float32)
        x_coords = np.arange(W, dtype=np.float32)
        y_mesh, x_mesh = np.meshgrid(y_coords, x_coords, indexing="ij")
        self.im_mesh = np.stack([y_mesh, x_mesh], axis=-1)

        self.cached_dense_maps = []
        self.cached_predictor_maps = []

        for pass_idx in range(len(window_sizes)):
            if pass_idx == 0:
                if include_first_pass:
                    # Ensemble mode: cache maps for first pass using current pass coords
                    points_y = self.win_ctrs_y_all[pass_idx]
                    points_x = self.win_ctrs_x_all[pass_idx]
                else:
                    # Instantaneous mode: no predictor correction on first pass
                    self.cached_dense_maps.append(None)
                    self.cached_predictor_maps.append(None)
                    continue
            else:
                # Subsequent passes: use PREVIOUS pass coordinates
                points_y = self.win_ctrs_y_all[pass_idx - 1]
                points_x = self.win_ctrs_x_all[pass_idx - 1]

            # Dense interpolation maps (for image warping)
            map_x_1d = np.interp(x_coords, points_x, np.arange(len(points_x)))
            map_y_1d = np.interp(y_coords, points_y, np.arange(len(points_y)))
            map_y_2d, map_x_2d = np.meshgrid(
                map_y_1d.astype(np.float32), map_x_1d.astype(np.float32), indexing="ij"
            )
            self.cached_dense_maps.append((map_x_2d, map_y_2d))

            # Predictor interpolation maps (from prev pass grid to current pass grid)
            win_ctrs_x = self.win_ctrs_x[pass_idx]
            win_ctrs_y = self.win_ctrs_y[pass_idx]

            win_y, win_x = np.meshgrid(win_ctrs_y, win_ctrs_x, indexing="ij")
            ix = np.interp(win_x.ravel(), points_x, np.arange(len(points_x)))
            iy = np.interp(win_y.ravel(), points_y, np.arange(len(points_y)))
            map_x = ix.reshape(win_x.shape).astype(np.float32)
            map_y = iy.reshape(win_y.shape).astype(np.float32)

            self.cached_predictor_maps.append((map_x, map_y))

        logging.debug(f"Cached interpolation grids for {len(window_sizes)} passes")
