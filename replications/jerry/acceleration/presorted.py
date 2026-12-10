"""Optional presorted splits for the pinned scikit-learn 1.5.2 estimator."""

from time import perf_counter

import numpy as np
import sklearn
from native import ptr
from sklearn.tree import _tree
from sklearn.utils import check_random_state


class SortedColumns:
    def __init__(self, x, lib):
        t = perf_counter()
        if (
            sklearn.__version__ != "1.5.2"
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Native splitter requires scikit-learn 1.5.2 and dense finite float32 data"
            )
        self.x, self.lib = x, lib
        self.fit_count = 0
        # Sort once per ensemble. Costs and allocations are inside every timed fit.
        n, p = x.shape
        self.order = np.empty((p, n), dtype="i4")
        self.vals = np.empty((p, n), dtype="f4")
        for feature in range(p):
            order = np.argsort(x[:, feature], kind="stable")
            self.order[feature] = order
            self.vals[feature] = x[order, feature]
        self.setup_seconds = perf_counter() - t

    def fit(self, est, x, y, sample_weight=None, **kwargs):
        self.fit_count += 1
        assert x is self.x or np.shares_memory(x, self.x)
        assert est.min_samples_leaf == 1 and est.min_samples_split == 2
        assert (
            est.max_leaf_nodes is None
            and est.ccp_alpha == 0
            and est.min_impurity_decrease == 0
        )
        assert est.criterion in ("squared_error", "friedman_mse")
        n, p = x.shape
        y = np.ascontiguousarray(np.ravel(y), dtype="f8")
        weights = (
            np.ones(n, "f8")
            if sample_weight is None
            else np.ascontiguousarray(sample_weight, "f8")
        )
        feat = list(range(p))
        constants = [0] * p
        state = int(check_random_state(est.random_state).randint(0, 2147483647))
        maxf = est.max_features if isinstance(est.max_features, int) else p
        est.n_features_in_, est.n_outputs_, est.max_features_ = p, 1, maxf
        nodes, values = [], []
        depth_seen = 0

        def draw():
            nonlocal state
            state = state or 1
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            return state & 0x7FFFFFFF

        def grow(ids, depth, known):
            nonlocal depth_seen
            depth_seen = max(depth_seen, depth)
            wv = weights[ids]
            yy = y[ids]
            W = float(wv.sum())
            s = float(wv @ yy)
            mean = s / W
            variance = float((wv @ (yy * yy)) / W - mean * mean)
            pos = len(nodes)
            # left, right, feature, threshold, impurity, positive-weight row count,
            # total weight, default missing direction
            nodes.append([-1, -1, -2, -2.0, variance, len(ids), W, 0])
            values.append(mean)
            if (
                depth >= est.max_depth
                or len(ids) < 2
                or variance <= np.finfo(float).eps
            ):
                return pos
            fi, found, drawn, visited, total = p, 0, 0, 0, known
            proposed = []
            # Mirror sklearn's random feature enumeration, including constant columns.
            while fi > total and (visited < maxf or visited <= found + drawn):
                visited += 1
                j = drawn + draw() % (fi - found - drawn)
                if j < known:
                    feat[j], feat[drawn] = feat[drawn], feat[j]
                    drawn += 1
                    continue
                j += found
                f = feat[j]
                if len(ids) == n:
                    lo, hi = self.vals[f, 0], self.vals[f, -1]
                else:
                    col = x[ids, f]
                    lo, hi = col.min(), col.max()
                if hi <= lo + np.float32(1e-7):
                    feat[j], feat[total] = feat[total], feat[j]
                    found += 1
                    total += 1
                    continue
                fi -= 1
                feat[fi], feat[j] = feat[j], feat[fi]
                proposed.append(f)
            feat[:known] = constants[:known]
            constants[known:total] = feat[known:total]
            if not proposed:
                return pos
            subs = np.array(proposed, dtype="i4")
            scores = np.empty(len(subs), "f8")
            cuts = np.empty_like(scores)
            if depth == 0:
                selected = weights
            else:
                selected = np.zeros(n, "f8")
                selected[ids] = wv
            self.lib.splits(
                ptr(self.vals),
                ptr(self.order),
                ptr(selected),
                ptr(y),
                ptr(subs),
                n,
                len(subs),
                W,
                s,
                int(est.criterion == "friedman_mse"),
                ptr(scores),
                ptr(cuts),
            )
            j = int(np.argmax(scores))
            if not np.isfinite(scores[j]):
                return pos
            f, cut = int(subs[j]), float(cuts[j])
            left = x[ids, f].astype("f8") <= cut
            if not left.any() or left.all():
                return pos
            nodes[pos][2:4] = [f, cut]
            nodes[pos][7] = int(left.sum() > (~left).sum())
            nodes[pos][0] = grow(ids[left], depth + 1, total)
            nodes[pos][1] = grow(ids[~left], depth + 1, total)
            return pos

        grow(np.flatnonzero(weights), 0, 0)
        tr = _tree.Tree(p, np.ones(1, dtype=np.intp), 1)
        records = np.array(list(map(tuple, nodes)), dtype=_tree.NODE_DTYPE)
        tr.__setstate__(
            {
                "max_depth": depth_seen,
                "node_count": len(nodes),
                "nodes": records,
                "values": np.array(values, "f8").reshape(-1, 1, 1),
            }
        )
        est.tree_ = tr
        return est
