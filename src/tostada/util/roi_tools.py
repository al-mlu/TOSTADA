"""
Evaluation helpers on the region of interest (ROI) of an Optimization or WeightedOptimization.

All functions take the optimizer as first argument and need its ROI (call opt.build_roi or opt.ensure_roi first,
or run opt.optimize / opt.optimize_weighted). They only read the ROI attributes (kroi, KX_roi, KY_roi, T_roi, W_roi,
Qmax, Distribution) and never change the optimizer.

    import tostada as tost
    phi = tost.roi_tools.phi_S(opt, positions, weights)
    image, kw = tost.roi_tools.roi_image(opt, values)
    ax.imshow(image, **kw)

ensure_roi is the one function that changes the optimizer: it (re)builds the ROI when the settings differ from the last
build done through it.
"""
import numpy as np

from tostada.PointDistribution import PointDistribution


def S_roi(opt, positions=None, weights=None):
    """
    Structure factor S(q) = |sum_j w_j exp(i q.r_j)|^2 / N on the ROI vectors of opt, computed with Sk_jax_custom
    on the same grid the ROI was taken from.

    Parameters
    ----------
    opt : Optimization
        Optimizer with a built ROI.
    positions : ndarray (N, 2), optional
        All positions (with masked points: [free, masked]). Default : positions of opt.Distribution.
    weights : ndarray (N,), optional
        Real or complex weights. Default : all 1.

    Notes
    -----
    Sk_jax_custom uses exp(+i q.r); S(-q) is obtained with np.conj(weights). Computed in float32 (relative error ~1e-5).
    """
    pos = np.asarray(opt.Distribution.positions if positions is None else positions)[:, :2]
    dist = PointDistribution(pos, 0.0, opt.Distribution.BoxSize, weights=weights)
    grid = dist.Sk_jax_custom(kmax=opt.Qmax, batch_size_fac=1)
    return np.ravel(np.asarray(grid[2]))[np.asarray(opt.kroi)]


def phi_S(opt, positions=None, weights=None):
    """
    Target part of the objective, sum_q W (S - T)^2 / sum_q W over the ROI, without the overlap term.
    The overlap term is measured relative to a random pattern and can be negative, so only phi_S tells how well the target is met.
    Arguments as in S_roi.
    """
    S = S_roi(opt, positions, weights)
    W = np.asarray(opt.W_roi)
    return float(np.sum(W*(S - np.asarray(opt.T_roi))**2)/np.sum(W))


def roi_image(opt, values):
    """
    Place one value per ROI vector of opt into a 2D image for plotting (NaN outside the ROI).

    Returns
    -------
    image : ndarray (2M+1, 2M+1)
    imshow_kw : dict
        origin and extent, use as ax.imshow(image, **imshow_kw).
    """
    dq = 2*np.pi/float(opt.Distribution.BoxSize[0])
    ix = np.rint(np.asarray(opt.KX_roi)/dq).astype(int)
    iy = np.rint(np.asarray(opt.KY_roi)/dq).astype(int)
    M = int(np.abs(np.concatenate([ix, iy])).max())
    image = np.full((2*M + 1, 2*M + 1), np.nan)
    image[iy + M, ix + M] = np.asarray(values)
    e = (M + 0.5)*dq
    return image, dict(origin="lower", extent=(-e, e, -e, e))


def _roi_key(opt, q_f, q_f2, mode, s_trend, D0, g_trend):
    """Everything the ROI depends on; ensure_roi stores it on opt after a build and compares against it."""
    f = lambda v: None if v is None else float(v)
    return (f(q_f), f(q_f2), mode, s_trend, f(D0), g_trend, f(opt.Qmax), id(opt.Target))


def ensure_roi(opt, q_f, q_f2=None, mode="radial", s_trend="hard", D0=None, g_trend="linear", batch_size=100):
    """
    Build the ROI of opt unless it was already built through ensure_roi with exactly these settings (and the same Qmax and
    Target). Optimization.optimize builds the ROI only once per object; use this when an optimizer is reused for several runs
    with other settings (WeightedOptimization.optimize_weighted does). Returns the ROI indices (opt.kroi).
    """
    D0 = opt.D0 if D0 is None else D0
    key = _roi_key(opt, q_f, q_f2, mode, s_trend, D0, g_trend)
    if getattr(opt, "_roi", None) != key:
        opt.build_roi(q_f, q_f2=q_f2, mode=mode, s_trend=s_trend, D0=D0, g_trend=g_trend, batch_size=batch_size)
        opt._roi = key
    return opt.kroi
