"""Independent check from saved features. No model or GPU required."""

import numpy as np

from .design import METHODS, source
from .summarize import OUT, RAW
from .supplement import dataset


def psd_sqrt(a):
    values, eigenvectors = np.linalg.eigh((a + a.T) / 2)
    return (eigenvectors * np.sqrt(np.maximum(values, 0))) @ eigenvectors.T


def reduced_fid(a, b):
    # Use a common, at most 64-dimensional span. It contains all means and variations.
    x = np.concatenate([a, b]).astype(np.float64)
    basis, _ = np.linalg.qr(x.T, mode="reduced")
    a, b = np.split(x @ basis, 2)
    A, B = np.cov(a.T), np.cov(b.T)
    sa = psd_sqrt(A)
    return np.square(a.mean(0) - b.mean(0)).sum() + np.trace(
        A + B - 2 * psd_sqrt(sa @ B @ sa)
    )


def main():
    root = OUT if (OUT / "inception.npz").exists() else RAW
    clip = np.load(root / "clip.npy")
    inc = np.load(root / "inception.npz")
    measurements = dataset("images")
    index = {
        r["path"]: i
        for i, r in enumerate(
            sorted(
                [z for z in measurements if z["reused"] == "0"],
                key=lambda z: (
                    int(z["template"]),
                    [
                        "explicit",
                        "implicit",
                        "mixed",
                        "retain",
                        "hard",
                        "unrelated",
                    ].index(z["kind"]),
                    METHODS.index(z["method"]),
                    int(z["draw"]),
                ),
            )
        )
    }
    assert clip.shape == (len(index), 512) == (1536, 512)
    assert np.max(np.abs(np.linalg.norm(clip, axis=1) - 1)) < 2e-6
    max_error = 0
    for r in measurements:
        k = index[r["path"]]
        j = index[f"images/base/{int(r['template']):02}/{r['kind']}/{r['draw']}.png"]
        max_error = max(
            max_error, abs(float(clip[k] @ clip[j]) - float(r["image_cosine"]))
        )
    assert max_error < 1e-6
    print("Largest image cosine discrepancy", max_error)
    print("Independent FID from eigendecomposition")
    for r in dataset("summary"):
        m = r["method"]
        p = next(i["prompt"] for i in measurements if i["kind"] == "retain")
        x = source(m, p)
        assert inc[x].shape == (32, 2048)
        value = float(reduced_fid(inc["base"], inc[x]))
        assert abs(value - float(r["mickey_fid"])) < 0.0002, (m, value)
        print(m, round(value, 5))


if __name__ == "__main__":
    main()
