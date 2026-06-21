import numpy as np


def to_gray_manual(img_bgr):
    b = img_bgr[:, :, 0].astype(np.float64)
    g = img_bgr[:, :, 1].astype(np.float64)
    r = img_bgr[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray  


def contrast_stretch_manual(gray):
    gmin, gmax = gray.min(), gray.max()
    if gmax - gmin < 1e-6:
        return gray.copy()
    return (gray - gmin) / (gmax - gmin) * 255.0


def convolve2d_manual(img, kernel):
    img = img.astype(np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode='edge')
    H, W = img.shape
    shape = (H, W, kh, kw)
    strides = (padded.strides[0], padded.strides[1], padded.strides[0], padded.strides[1])
    windows = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    return np.einsum('ijkl,kl->ij', windows, kernel)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def sobel_edges_manual(gray):
    gx = convolve2d_manual(gray, SOBEL_X)
    gy = convolve2d_manual(gray, SOBEL_Y)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mmax = mag.max()
    if mmax > 1e-6:
        mag = mag / mmax * 255.0
    return mag, gx, gy



def _dct_matrix(N):
    n = np.arange(N).reshape(1, -1)
    k = np.arange(N).reshape(-1, 1)
    C = np.cos(np.pi / N * (n + 0.5) * k)
    C[0, :] *= 1.0 / np.sqrt(2.0)
    C *= np.sqrt(2.0 / N)
    return C


def dct2_manual(block):
    N = block.shape[0]
    C = _dct_matrix(N)
    return C @ block.astype(np.float64) @ C.T


def idct2_manual(coeffs):
    N = coeffs.shape[0]
    C = _dct_matrix(N)
    return C.T @ coeffs @ C


def dct_energy_ratio(coeffs, low_size=8):
    total = np.sum(coeffs ** 2) + 1e-12
    low = np.sum(coeffs[:low_size, :low_size] ** 2)
    return low / total



def dct_compress_reconstruct(gray, keep=8):
    N = gray.shape[0]
    coeffs = dct2_manual(gray)
    mask = np.zeros_like(coeffs)
    mask[:keep, :keep] = 1.0
    coeffs_q = coeffs * mask
    recon = idct2_manual(coeffs_q)
    mse = np.mean((gray - recon) ** 2)
    psnr = 10 * np.log10((255.0 ** 2) / (mse + 1e-12))
    ratio = (keep * keep) / (N * N)  
    return recon, psnr, ratio



def histogram_manual(gray_uint8, bins=256):
    hist = np.zeros(bins, dtype=np.int64)
    np.add.at(hist, gray_uint8.flatten(), 1)
    return hist


def entropy_manual(hist):
    p = hist.astype(np.float64) / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def skewness_manual(data):
    data = data.astype(np.float64).flatten()
    mean, std = data.mean(), data.std()
    if std < 1e-6:
        return 0.0
    return float(np.mean(((data - mean) / std) ** 3))


def kurtosis_manual(data):
    data = data.astype(np.float64).flatten()
    mean, std = data.mean(), data.std()
    if std < 1e-6:
        return 0.0
    return float(np.mean(((data - mean) / std) ** 4) - 3.0)


def histogram_region_ratios(hist):
    total = hist.sum() + 1e-12
    dark = hist[:85].sum() / total
    mid = hist[85:170].sum() / total
    bright = hist[170:].sum() / total
    return float(dark), float(mid), float(bright)



FEATURE_NAMES = [
    "mean_intensity", "std_intensity", "entropy", "skewness", "kurtosis",
    "edge_density", "mean_edge_mag", "dct_low_energy_ratio",
    "dark_ratio", "mid_ratio", "bright_ratio",
]


def extract_feature_vector(gray_uint8, dct_size=32):
    gray_f = gray_uint8.astype(np.float64)

    mean_i, std_i = gray_f.mean(), gray_f.std()

    hist = histogram_manual(gray_uint8)
    ent = entropy_manual(hist)
    skew = skewness_manual(gray_f)
    kurt = kurtosis_manual(gray_f)
    dark, mid, bright = histogram_region_ratios(hist)

    mag, _, _ = sobel_edges_manual(gray_f)
    edge_density = float(np.mean(mag > 50))
    mean_edge_mag = float(mag.mean())

    small = gray_f[:: max(1, gray_f.shape[0] // dct_size), :: max(1, gray_f.shape[1] // dct_size)]
    small = small[:dct_size, :dct_size]
    coeffs = dct2_manual(small)
    low_ratio = dct_energy_ratio(coeffs, low_size=max(1, dct_size // 4))

    return np.array([mean_i, std_i, ent, skew, kurt, edge_density,
                      mean_edge_mag, low_ratio, dark, mid, bright], dtype=np.float64)
