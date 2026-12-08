# src/models.py
"""Reliability-aware late fusion.

A small per-modality logistic-regression head predicts how *trustworthy* each
modality's prediction is for a given window, from observable signals only:

    - per-modality confidence      (max prob from the unimodal classifier)
    - cross-modality disagreement  (argmax mismatch, Jensen-Shannon divergence)
    - per-modality quality         (from src.features.quality_features on raw)

The two reliability scores weight the two unimodal probability vectors before
averaging. When the head is not fitted, both weights default to 1, which is
exactly late-average fusion.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import quality_features


def jensen_shannon(p, q, eps=1e-12):
    """Row-wise Jensen-Shannon divergence (nats) between two probability rows."""
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m), axis=1)
    kl_qm = np.sum(q * np.log(q / m), axis=1)
    return 0.5 * (kl_pm + kl_qm)


class ReliabilityFusion:
    """Reliability-weighted late fusion of two unimodal classifiers."""

    def __init__(self, clf_acc, clf_gyr, random_state=42):
        self.clf_acc = clf_acc
        self.clf_gyr = clf_gyr
        self.random_state = random_state
        self.rel_acc = None   # P(acc useful | signals)
        self.rel_gyr = None   # P(gyr useful | signals)

    # --------------------------------------------------------------- internals
    def _rel_features(self, Xa_raw, Xg_raw, Xa_feat, Xg_feat):
        pa = self.clf_acc.predict_proba(Xa_feat)
        pg = self.clf_gyr.predict_proba(Xg_feat)
        conf_a = pa.max(axis=1)
        conf_g = pg.max(axis=1)
        disagree = (pa.argmax(axis=1) != pg.argmax(axis=1)).astype(np.float64)
        js = jensen_shannon(pa, pg)
        qa = quality_features(Xa_raw)
        qg = quality_features(Xg_raw)
        return np.column_stack([conf_a, conf_g, disagree, js, qa, qg])

    # --------------------------------------------------------------- public API
    def fit(self, Xa_raw, Xg_raw, Xa_feat, Xg_feat, rel_a, rel_g):
        """Fit the two reliability heads.

        rel_a, rel_g : (N,) arrays with values in {0, 1} (1 = modality useful).
        Rows with rel_x < 0 are excluded from that head's training.
        """
        F = self._rel_features(Xa_raw, Xg_raw, Xa_feat, Xg_feat)
        rel_a = np.asarray(rel_a)
        rel_g = np.asarray(rel_g)
        mA = rel_a >= 0
        mG = rel_g >= 0
        self.rel_acc = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.rel_gyr = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.rel_acc.fit(F[mA], rel_a[mA])
        self.rel_gyr.fit(F[mG], rel_g[mG])
        return self

    def predict_proba(self, Xa_raw, Xg_raw, Xa_feat, Xg_feat):
        """Return (fused_probs, rel_a, rel_g, conflict_flag)."""
        pa = self.clf_acc.predict_proba(Xa_feat)
        pg = self.clf_gyr.predict_proba(Xg_feat)
        conflict = (pa.argmax(axis=1) != pg.argmax(axis=1)).astype(int)

        if self.rel_acc is None or self.rel_gyr is None:
            ra = np.ones(len(pa), dtype=np.float64)
            rg = np.ones(len(pg), dtype=np.float64)
        else:
            F = self._rel_features(Xa_raw, Xg_raw, Xa_feat, Xg_feat)
            ra = self.rel_acc.predict_proba(F)[:, 1]
            rg = self.rel_gyr.predict_proba(F)[:, 1]

        denom = (ra + rg)[:, None] + 1e-9
        fused = (ra[:, None] * pa + rg[:, None] * pg) / denom
        return fused, ra, rg, conflict


# --------------------------------------------------------------------- smoke test
if __name__ == "__main__":
    class _DummyClf:
        def __init__(self, k=6, seed=0):
            self.k, self.seed = k, seed

        def predict_proba(self, X):
            rng = np.random.default_rng(self.seed)
            p = rng.random((len(X), self.k))
            return p / p.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(0)
    N = 200
    Xa_raw = rng.normal(size=(N, 128, 3)).astype(np.float32)
    Xg_raw = rng.normal(size=(N, 128, 3)).astype(np.float32)
    Xa_feat = rng.normal(size=(N, 51)).astype(np.float32)
    Xg_feat = rng.normal(size=(N, 51)).astype(np.float32)

    ca, cg = _DummyClf(seed=1), _DummyClf(seed=2)
    rf = ReliabilityFusion(ca, cg)
    fused, ra, rg, conf = rf.predict_proba(Xa_raw, Xg_raw, Xa_feat, Xg_feat)

    late = 0.5 * (ca.predict_proba(Xa_feat) + cg.predict_proba(Xg_feat))
    assert fused.shape == late.shape, (fused.shape, late.shape)
    assert np.allclose(fused, late, atol=1e-9), "fallback must equal late-average"
    assert np.all(ra == 1) and np.all(rg == 1)
    assert conf.dtype == int
    print("OK  fallback == late-average  shape:", fused.shape)