"""Research implementation of nonlinear TT-TTR via TT-DMRG-cross."""


from __future__ import annotations


import itertools
import math


import time


from dataclasses import dataclass


from typing import Callable, Iterable, Optional


import numpy as np


import matplotlib.pyplot as plt


@dataclass
class TT:
    """
    Tensor Train object.

    cores[k].shape = (r_k, n_k, r_{k+1})
    r_0 = r_d = 1
    """
    cores: list[np.ndarray]

    def __post_init__(self):
        self.cores = [np.asarray(g, dtype=float) for g in self.cores]
        if not self.cores:
            raise ValueError("TT must have at least one core")
        if self.cores[0].shape[0] != 1 or self.cores[-1].shape[2] != 1:
            raise ValueError("TT boundary ranks must satisfy r_0=r_d=1")
        for k in range(len(self.cores) - 1):
            if self.cores[k].shape[2] != self.cores[k + 1].shape[0]:
                raise ValueError(
                    f"rank mismatch at core {k}: "
                    f"{self.cores[k].shape} vs {self.cores[k + 1].shape}"
                )

    @property
    def d(self) -> int:
        return len(self.cores)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(g.shape[1]) for g in self.cores)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple([int(self.cores[0].shape[0])] + [int(g.shape[2]) for g in self.cores])

    def eval_batch(self, indices: np.ndarray) -> np.ndarray:
        """
        TT(i_1,...,i_d) を複数 index で評価する。

        indices.shape = (num_samples, d) または (d,)
        """
        indices = np.asarray(indices, dtype=int)
        if indices.ndim == 1:
            indices = indices[None, :]
        if indices.shape[1] != self.d:
            raise ValueError("indices second dimension must equal TT dimension")

        env = np.ones((indices.shape[0], 1), dtype=float)
        for k, G in enumerate(self.cores):
            slices = np.transpose(G[:, indices[:, k], :], (1, 0, 2))
            env = np.einsum("sa,sab->sb", env, slices)
        return env[:, 0]


def tt_sum(tt: TT) -> float:
    """sum_i TT(i) を全列挙せずに計算する。"""
    v = np.ones(1, dtype=float)
    for G in tt.cores:
        v = v @ G.sum(axis=1)
    return float(v[0])


def tt_inner(a: TT, b: TT) -> float:
    """<A,B> = sum_i A(i)B(i) を全列挙せずに計算する。"""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    C = np.ones((1, 1), dtype=float)
    for Ga, Gb in zip(a.cores, b.cores):
        C = np.einsum("ab,ain,bim->nm", C, Ga, Gb)
    return float(C[0, 0])


def make_independent_mass_tt(prob_list: list[np.ndarray]) -> TT:
    """
    独立入力の joint mass tensor を rank-1 TT で作る。

    M(i_1,...,i_d)=prod_k p_k(i_k)
    """
    cores = []
    for p in prob_list:
        p = np.asarray(p, dtype=float)
        if np.any(p < 0):
            raise ValueError("probabilities must be non-negative")
        s = float(p.sum())
        if s <= 0:
            raise ValueError("probabilities must have positive sum")
        p = p / s
        cores.append(p.reshape(1, len(p), 1))
    return TT(cores)


def _rank_from_singular_values(S: np.ndarray, eps: float, max_rank: Optional[int], min_rank: int = 1) -> int:
    S = np.asarray(S, dtype=float)
    if S.size == 0:
        return min_rank
    if eps is None or eps <= 0:
        r = len(S)
    else:
        norm = float(np.linalg.norm(S))
        if norm == 0:
            r = min_rank
        else:
            tail2 = np.cumsum(S[::-1] ** 2)[::-1]
            r = len(S)
            for cand in range(min_rank, len(S) + 1):
                tail = np.sqrt(tail2[cand]) if cand < len(S) else 0.0
                if tail <= eps * norm:
                    r = cand
                    break
    if max_rank is not None:
        r = min(r, int(max_rank))
    return int(max(min_rank, r))


def tt_round(tt: TT, eps: float = 1e-12, max_rank: Optional[int] = None) -> TT:
    """SVD によって TT-rank を圧縮する。"""
    cores = [g.copy() for g in tt.cores]
    d = len(cores)
    if d == 1:
        return TT(cores)

    # left orthogonalization
    for k in range(d - 1):
        G = cores[k]
        r0, n, r1 = G.shape
        Q, R = np.linalg.qr(G.reshape(r0 * n, r1), mode="reduced")
        rq = Q.shape[1]
        cores[k] = Q.reshape(r0, n, rq)
        cores[k + 1] = np.tensordot(R, cores[k + 1], axes=(1, 0))

    # right-to-left truncation
    local_eps = eps / np.sqrt(max(d - 1, 1)) if eps is not None else None
    for k in range(d - 1, 0, -1):
        G = cores[k]
        r0, n, r1 = G.shape
        U, S, Vh = np.linalg.svd(G.reshape(r0, n * r1), full_matrices=False)
        r = _rank_from_singular_values(S, local_eps, max_rank=max_rank, min_rank=1)
        U = U[:, :r]
        S = S[:r]
        Vh = Vh[:r, :]
        cores[k] = Vh.reshape(r, n, r1)
        cores[k - 1] = np.tensordot(cores[k - 1], U * S[None, :], axes=(2, 0))
    return TT(cores)


def _as_2d_indices(indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices, dtype=int)
    if indices.ndim == 1:
        indices = indices[None, :]
    return indices


def evaluate_grid_function(values_list: list[np.ndarray], indices: np.ndarray, func: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    multi-index を実際の値 X=(x_1,...,x_d) に変換して func(X) を評価する。
    func は batch 入力 X.shape=(m,d) に対応していると高速。
    """
    indices = _as_2d_indices(indices)
    X = np.column_stack([
        np.asarray(values_list[k], dtype=float)[indices[:, k]]
        for k in range(len(values_list))
    ])

    try:
        y = np.asarray(func(X), dtype=float)
        if y.shape == (indices.shape[0],):
            return y
    except Exception:
        pass

    return np.array([float(func(x)) for x in X], dtype=float)


class CachedBlackBoxTensor:
    """
    A(i_1,...,i_d)=func(x_1[i_1],...,x_d[i_d]) を必要な点だけ評価する。
    同じ index を再評価しないよう cache する。
    """

    def __init__(self, values_list: list[np.ndarray], func: Callable[[np.ndarray], np.ndarray]):
        self.values_list = [np.asarray(v, dtype=float) for v in values_list]
        self.func = func
        self.shape = tuple(len(v) for v in self.values_list)
        self.d = len(self.shape)
        self.cache: dict[tuple[int, ...], float] = {}
        self.num_evals = 0

    def eval_many(self, indices: np.ndarray) -> np.ndarray:
        indices = _as_2d_indices(indices)
        out = np.empty(indices.shape[0], dtype=float)
        missing = {}
        for pos, idx in enumerate(indices):
            key = tuple(int(i) for i in idx)
            if key in self.cache:
                out[pos] = self.cache[key]
            else:
                missing.setdefault(key, []).append(pos)
        if missing:
            keys = list(missing)
            vals = evaluate_grid_function(self.values_list, np.asarray(keys, dtype=int), self.func)
            for key, val in zip(keys, vals):
                value = float(val)
                self.cache[key] = value
                out[missing[key]] = value
            self.num_evals += len(keys)
        return out

    def eval_block_two_site(self, left_indices: list[tuple[int, ...]], k: int, right_indices: list[tuple[int, ...]]) -> np.ndarray:
        """
        A(left, i_k, i_{k+1}, right) を行列として評価する。

        戻り値 shape = (len(left)*n_k, n_{k+1}*len(right))
        """
        n1 = self.shape[k]
        n2 = self.shape[k + 1]
        all_indices = []
        for left in left_indices:
            for i in range(n1):
                for j in range(n2):
                    for right in right_indices:
                        all_indices.append(tuple(left) + (i, j) + tuple(right))
        vals = self.eval_many(np.asarray(all_indices, dtype=int))

        B = np.empty((len(left_indices) * n1, n2 * len(right_indices)), dtype=float)
        pos = 0
        for a in range(len(left_indices)):
            for i in range(n1):
                row = a * n1 + i
                for j in range(n2):
                    for b in range(len(right_indices)):
                        col = j * len(right_indices) + b
                        B[row, col] = vals[pos]
                        pos += 1
        return B

    def eval_block_one_site_last(self, left_indices: list[tuple[int, ...]]) -> np.ndarray:
        k = self.d - 1
        n = self.shape[k]
        all_indices = []
        for left in left_indices:
            for i in range(n):
                all_indices.append(tuple(left) + (i,))
        vals = self.eval_many(np.asarray(all_indices, dtype=int))
        return vals.reshape(len(left_indices), n, 1)

    def eval_block_one_site_first(self, right_indices: list[tuple[int, ...]]) -> np.ndarray:
        n = self.shape[0]
        all_indices = []
        for i in range(n):
            for right in right_indices:
                all_indices.append((i,) + tuple(right))
        vals = self.eval_many(np.asarray(all_indices, dtype=int))
        return vals.reshape(1, n, len(right_indices))


def _greedy_independent_rows(A: np.ndarray, r: int) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    r = min(r, m, n)
    selected = []
    used = np.zeros(m, dtype=bool)
    R = A.copy()

    for _ in range(r):
        norms = np.sum(R ** 2, axis=1)
        norms[used] = -1.0
        p = int(np.argmax(norms))
        if norms[p] <= 1e-30:
            candidates = np.where(~used)[0]
            if candidates.size == 0:
                break
            p = int(candidates[0])
        selected.append(p)
        used[p] = True
        q = R[p].copy()
        nq = np.linalg.norm(q)
        if nq > 1e-30:
            q = q / nq
            R -= np.outer(R @ q, q)

    while len(selected) < r:
        candidates = np.where(~used)[0]
        if candidates.size == 0:
            break
        p = int(candidates[0])
        selected.append(p)
        used[p] = True
    return np.asarray(selected, dtype=int)


def maxvol(A: np.ndarray, tol: float = 1.05, max_iters: int = 100) -> np.ndarray:
    """
    近似 maximum-volume row selection。
    A.shape=(m,r), m>=r を仮定し，r 個の行 index を返す。
    """
    A = np.asarray(A, dtype=float)
    m, r = A.shape
    if r == 0:
        return np.array([], dtype=int)
    if m < r:
        raise ValueError("maxvol requires m >= r")
    if r == 1:
        return np.array([int(np.argmax(np.abs(A[:, 0])))], dtype=int)

    piv = _greedy_independent_rows(A, r)
    for _ in range(max_iters):
        B = A[piv, :]
        C = A @ np.linalg.pinv(B)
        absC = np.abs(C)
        flat_order = np.argsort(absC.ravel())[::-1]
        updated = False
        for flat in flat_order:
            i, j = np.unravel_index(flat, absC.shape)
            if absC[i, j] <= tol:
                return piv
            if i in piv:
                continue
            piv[j] = i
            updated = True
            break
        if not updated:
            return piv
    return piv


def _make_initial_interfaces(shape: tuple[int, ...], seed: int = 0, init_rank: int = 2, include_extremes: bool = True):
    """
    TT-DMRG-cross の初期 interface index を作る。

    I[k]: prefix index set, 各要素の長さは k
    J[k]: suffix index set, 各要素の長さは d-k

    include_extremes=True では all-low, all-high を必ず入れる。
    サイコロ和の端の bin などを拾いやすくするため。
    """
    rng = np.random.default_rng(seed)
    d = len(shape)
    I = [[] for _ in range(d + 1)]
    J = [[] for _ in range(d + 1)]
    I[0] = [tuple()]
    J[d] = [tuple()]

    for k in range(d):
        suffix_shape = shape[k:]
        candidates = []
        if include_extremes:
            candidates.append(tuple(0 for _ in suffix_shape))
            candidates.append(tuple(n - 1 for n in suffix_shape))
            candidates.append(tuple((n - 1) // 2 for n in suffix_shape))
        while len(candidates) < max(1, int(init_rank)):
            candidates.append(tuple(int(rng.integers(0, n)) for n in suffix_shape))
        # unique while preserving order
        J[k] = list(dict.fromkeys(candidates))
    J[d] = [tuple()]
    return I, J


def tt_dmrg_cross(
    values_list: list[np.ndarray],
    func: Callable[[np.ndarray], np.ndarray],
    eps: float = 1e-10,
    max_rank: int = 20,
    sweeps: int = 6,
    seed: int = 0,
    init_rank: int = 3,
    maxvol_tol: float = 1.05,
    include_extremes: bool = True,
    verbose: bool = True,
) -> tuple[TT, dict]:
    """
    2-site TT-DMRG-cross により
        A(i_1,...,i_d)=func(x_1[i_1],...,x_d[i_d])
    を TT 近似する。

    ランダムサンプリング ALS ではなく，局所 2-site block を評価して，SVD と maxvol で
    interface を更新する実装。
    """
    tensor = CachedBlackBoxTensor(values_list, func)
    shape = tensor.shape
    d = tensor.d
    if d == 1:
        idx = np.arange(shape[0], dtype=int)[:, None]
        vals = tensor.eval_many(idx)
        return TT([vals.reshape(1, shape[0], 1)]), {"num_evals": tensor.num_evals, "shape": shape, "ranks": (1, 1)}

    I, J = _make_initial_interfaces(shape, seed=seed, init_rank=init_rank, include_extremes=include_extremes)
    cores = [np.zeros((1, n, 1), dtype=float) for n in shape]

    def left_to_right_sweep():
        I[0] = [tuple()]
        for k in range(d - 1):
            left = I[k]
            right = J[k + 2]
            if len(right) == 0:
                right = [tuple(0 for _ in range(d - k - 2))]
                J[k + 2] = right

            B = tensor.eval_block_two_site(left, k, right)
            U, S, Vh = np.linalg.svd(B, full_matrices=False)
            r = _rank_from_singular_values(S, eps=eps, max_rank=max_rank, min_rank=1)
            U, S, Vh = U[:, :r], S[:r], Vh[:r, :]

            piv = maxvol(U, tol=maxvol_tol)
            n_k = shape[k]
            I[k + 1] = [tuple(left[int(p // n_k)]) + (int(p % n_k),) for p in piv]

            U_piv = U[piv, :]
            C = U @ np.linalg.pinv(U_piv)
            left_core = C.reshape(len(left), n_k, r)
            middle = U_piv @ (S[:, None] * Vh)
            right_core = middle.reshape(r, shape[k + 1], len(right))
            cores[k] = left_core
            cores[k + 1] = right_core

        cores[d - 1] = tensor.eval_block_one_site_last(I[d - 1])

    def right_to_left_sweep():
        J[d] = [tuple()]
        for k in range(d - 1, 0, -1):
            left = I[k - 1]
            right = J[k + 1]
            if len(left) == 0:
                left = [tuple(0 for _ in range(k - 1))]
                I[k - 1] = left
            if len(right) == 0:
                right = [tuple(0 for _ in range(d - k - 1))]
                J[k + 1] = right

            B = tensor.eval_block_two_site(left, k - 1, right)
            U, S, Vh = np.linalg.svd(B, full_matrices=False)
            r = _rank_from_singular_values(S, eps=eps, max_rank=max_rank, min_rank=1)
            U, S, Vh = U[:, :r], S[:r], Vh[:r, :]

            V = Vh.T
            piv = maxvol(V, tol=maxvol_tol)
            n_k = shape[k]
            J[k] = [(int(p // len(right)),) + tuple(right[int(p % len(right))]) for p in piv]

            V_piv = V[piv, :]
            C = V @ np.linalg.pinv(V_piv)
            left_factor = (U * S[None, :]) @ V_piv.T
            right_factor = C.T
            cores[k - 1] = left_factor.reshape(len(left), shape[k - 1], r)
            cores[k] = right_factor.reshape(r, n_k, len(right))

        cores[0] = tensor.eval_block_one_site_first(J[1])

    for sweep in range(1, sweeps + 1):
        left_to_right_sweep()
        right_to_left_sweep()
        tt_now = tt_round(TT([g.copy() for g in cores]), eps=eps, max_rank=max_rank)
        if verbose:
            print(
                f"[TT-DMRG-cross] sweep={sweep:02d}, "
                f"ranks={tt_now.ranks}, evals={tensor.num_evals}"
            )

    # 最後は left-to-right で整える
    left_to_right_sweep()
    tt = tt_round(TT([g.copy() for g in cores]), eps=eps, max_rank=max_rank)
    info = {"num_evals": tensor.num_evals, "shape": shape, "ranks": tt.ranks}
    if verbose:
        print(f"[TT-DMRG-cross] final ranks={tt.ranks}, evals={tensor.num_evals}")
    return tt, info


class TTTTR:
    """
    TT-DMRG-cross を使う TT-TTR ラッパー。

    values_list[k]: X_k の support
    prob_list[k]:   X_k の probability mass

    今回は独立入力を基本とし，joint mass tensor は rank-1 TT で保持する。
    """

    def __init__(self, values_list: list[Iterable[float]], prob_list: list[Iterable[float]], mass_tt: Optional[TT] = None):
        if len(values_list) != len(prob_list):
            raise ValueError("values_list and prob_list must have same length")
        if not values_list:
            raise ValueError("at least one input distribution is required")
        self.values_list = [np.asarray(v, dtype=float) for v in values_list]
        self.prob_list = []
        for v, p in zip(self.values_list, prob_list):
            p = np.asarray(p, dtype=float)
            total = p.sum()
            if v.ndim != 1 or p.ndim != 1 or v.size == 0 or v.shape != p.shape:
                raise ValueError("each support and mass must be matching nonempty vectors")
            if not np.all(np.isfinite(v)) or not np.all(np.isfinite(p)) or np.any(p < 0) or not np.isfinite(total) or total <= 0:
                raise ValueError("supports must be finite and masses nonnegative with finite positive sum")
            self.prob_list.append(p / total)
        self.shape = tuple(len(v) for v in self.values_list)
        self.mass_tt = make_independent_mass_tt(self.prob_list) if mass_tt is None else mass_tt
        if self.mass_tt.shape != self.shape:
            raise ValueError("mass_tt shape must match values_list")

    def value_tt(self, func: Callable[[np.ndarray], np.ndarray], **kwargs) -> tuple[TT, dict]:
        return tt_dmrg_cross(self.values_list, func, **kwargs)

    def expectation_from_value_tt(self, value_tt: TT) -> float:
        return tt_inner(value_tt, self.mass_tt) / tt_sum(self.mass_tt)

    def expectation(self, func: Callable[[np.ndarray], np.ndarray], **kwargs) -> tuple[float, TT, dict]:
        G_tt, info = self.value_tt(func, **kwargs)
        return self.expectation_from_value_tt(G_tt), G_tt, info

    def moment(self, func: Callable[[np.ndarray], np.ndarray], order: int = 1, **kwargs) -> tuple[float, TT, dict]:
        def f_power(X):
            return np.asarray(func(X), dtype=float) ** order
        G_tt, info = self.value_tt(f_power, **kwargs)
        return self.expectation_from_value_tt(G_tt), G_tt, info

    def histogram(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        bins: np.ndarray,
        smooth_eta: Optional[float] = None,
        normalize: bool = True,
        include_right_edge_last_bin: bool = True,
        **kwargs,
    ) -> tuple[np.ndarray, list[TT], list[dict]]:
        """
        各 bin について indicator TT を作り，mass TT と contraction する。

        hard indicator:
            I_l(i)=1{a_l <= g(x(i)) < b_l}

        smooth indicator:
            sigmoid((g-a)/eta)-sigmoid((g-b)/eta)
        """
        bins = np.asarray(bins, dtype=float)
        probs = []
        indicator_tts = []
        infos = []

        def sigmoid(z):
            z = np.clip(z, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-z))

        for ell, (a, b) in enumerate(zip(bins[:-1], bins[1:])):
            is_last = ell == len(bins) - 2

            if smooth_eta is None:
                def indicator(X, a=a, b=b, is_last=is_last):
                    y = np.asarray(func(X), dtype=float)
                    if include_right_edge_last_bin and is_last:
                        return ((a <= y) & (y <= b)).astype(float)
                    return ((a <= y) & (y < b)).astype(float)
            else:
                eta = float(smooth_eta)
                def indicator(X, a=a, b=b, eta=eta):
                    y = np.asarray(func(X), dtype=float)
                    return sigmoid((y - a) / eta) - sigmoid((y - b) / eta)

            if kwargs.get("verbose", False):
                print(f"\n----- bin {ell}: [{a:.6g}, {b:.6g}) -----")

            local_kwargs = dict(kwargs)
            base_seed = int(local_kwargs.pop("seed", 0))
            local_kwargs["seed"] = base_seed + 1009 * ell
            I_tt, info = self.value_tt(indicator, **local_kwargs)
            p = self.expectation_from_value_tt(I_tt)
            probs.append(p)
            indicator_tts.append(I_tt)
            infos.append(info)

        probs = np.asarray(probs, dtype=float)
        probs = np.clip(probs, 0.0, None)
        if normalize and probs.sum() > 0:
            probs = probs / probs.sum()
        return probs, indicator_tts, infos


def monte_carlo_samples(values_list, prob_list, func, num_samples: int = 100_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = len(values_list)
    X = np.empty((num_samples, d), dtype=float)
    for k in range(d):
        values = np.asarray(values_list[k], dtype=float)
        p = np.asarray(prob_list[k], dtype=float)
        p = p / p.sum()
        idx = rng.choice(len(values), size=num_samples, replace=True, p=p)
        X[:, k] = values[idx]
    try:
        y = np.asarray(func(X), dtype=float)
        if y.shape == (num_samples,):
            return y
    except Exception:
        pass
    return np.array([float(func(x)) for x in X], dtype=float)


def histogram_probabilities(samples: np.ndarray, bins: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(samples, bins=bins)
    probs = counts.astype(float)
    if probs.sum() > 0:
        probs /= probs.sum()
    return probs


def _iter_all_indices_in_chunks(shape: tuple[int, ...], chunk_size: int):
    """
    全 multi-index を chunk ごとに生成する。
    大きな問題では指数的に重くなるので，max_states と一緒に使う。
    """
    buf = []
    for idx in itertools.product(*[range(n) for n in shape]):
        buf.append(idx)
        if len(buf) >= chunk_size:
            yield np.asarray(buf, dtype=int)
            buf.clear()
    if buf:
        yield np.asarray(buf, dtype=int)


def histogram_from_value_tt_by_enumeration(
    value_tt: TT,
    mass_tt: TT,
    bins: np.ndarray,
    chunk_size: int = 100_000,
    max_states: int = 5_000_000,
    normalize: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    TT-DMRG-cross を 1 回だけ行って得た value_tt を使い，
    全 multi-index を走査して bin に集める。

    P_l ≈ sum_{i: bins[l] <= G_TT(i) < bins[l+1]} M_TT(i)

    重要:
      これは bin ごとに TT-DMRG-cross をしない。
      ただし，index の全走査を行うので，状態数 prod(shape) が大きいと使えない。
    """
    if value_tt.shape != mass_tt.shape:
        raise ValueError(f"shape mismatch: {value_tt.shape} vs {mass_tt.shape}")

    bins = np.asarray(bins, dtype=float)
    shape = value_tt.shape
    total_states = math.prod(map(int, shape))
    if total_states > max_states:
        raise ValueError(
            f"full enumeration would require {total_states:,} states, "
            f"which exceeds max_states={max_states:,}. "
            "Use sampling, or use per-bin indicator TT if deterministic non-enumerative aggregation is needed."
        )

    probs = np.zeros(len(bins) - 1, dtype=float)
    t0 = time.perf_counter()
    processed = 0

    max_slice = max(g.shape[0] * g.shape[2] for g in value_tt.cores + mass_tt.cores)
    chunk_size = min(chunk_size, max(1, 2_000_000 // max_slice))
    for idx_chunk in _iter_all_indices_in_chunks(shape, chunk_size=chunk_size):
        z = value_tt.eval_batch(idx_chunk)
        w = mass_tt.eval_batch(idx_chunk)
        h, _ = np.histogram(z, bins=bins, weights=w)
        probs += h
        processed += idx_chunk.shape[0]

    raw_sum = float(probs.sum())
    if normalize and raw_sum > 0:
        probs /= raw_sum

    info = {
        "method": "one_cross_then_full_enumeration",
        "total_states": total_states,
        "processed_states": processed,
        "raw_probability_sum_in_bins": raw_sum,
        "time_sec": time.perf_counter() - t0,
    }
    return probs, info


def histogram_from_value_tt_by_sampling(
    value_tt: TT,
    prob_list: list[np.ndarray],
    bins: np.ndarray,
    num_samples: int = 100_000,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """
    TT-DMRG-cross を 1 回だけ行って得た value_tt を使い，
    mass に従って index をサンプリングして bin に集める。

    これは全列挙しないが，Monte Carlo 的な近似になる。
    """
    rng = np.random.default_rng(seed)
    shape = value_tt.shape
    if len(prob_list) != len(shape):
        raise ValueError("prob_list length must match value_tt dimension")

    idx = np.empty((num_samples, len(shape)), dtype=int)
    for k, n in enumerate(shape):
        p = np.asarray(prob_list[k], dtype=float)
        p = p / p.sum()
        idx[:, k] = rng.choice(n, size=num_samples, p=p)

    z = value_tt.eval_batch(idx)
    probs = histogram_probabilities(z, bins)
    info = {
        "method": "one_cross_then_sampling",
        "num_samples": int(num_samples),
    }
    return probs, info


def run_dice_sum_example(
    num_dice: int = 8,
    biased: bool = False,
    smooth_eta: Optional[float] = None,
    eps: float = 1e-8,
    max_rank: int = 12,
    sweeps: int = 4,
    init_rank: int = 3,
    mc_small: int = 2_000,
    mc_large: int = 100_000,
    seed: int = 0,
    save_path: str = "tt_dmrg_cross_ttttr_dice.png",
):
    """サイコロ和 Z=sum_k X_k の分布を可視化する例。"""
    values_list = [np.arange(1, 7, dtype=float) for _ in range(num_dice)]

    if biased:
        # 和が 1 になる，少し偏った例
        p = np.array([0.30, 0.22, 0.17, 0.13, 0.10, 0.08], dtype=float)
    else:
        p = np.ones(6, dtype=float) / 6.0
    prob_list = [p for _ in range(num_dice)]

    dist = TTTTR(values_list, prob_list)

    def g_sum(X):
        X = np.asarray(X)
        if X.ndim == 1:
            return float(np.sum(X))
        return np.sum(X, axis=1)

    bins = np.arange(num_dice - 0.5, 6 * num_dice + 1.5, 1.0)

    print("===== build histogram by TT-DMRG-cross bin indicators =====")
    t0 = time.perf_counter()
    probs_tt, indicator_tts, infos = dist.histogram(
        g_sum,
        bins=bins,
        smooth_eta=smooth_eta,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed,
        verbose=False,
        include_extremes=True,
    )
    t_tt = time.perf_counter() - t0

    print("===== build value TT for moment check =====")
    mean_tt, value_tt, value_info = dist.expectation(
        g_sum,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed + 999,
        verbose=False,
        include_extremes=True,
    )
    second_tt, _, _ = dist.moment(
        g_sum,
        order=2,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed + 1999,
        verbose=False,
        include_extremes=True,
    )
    std_tt = float(np.sqrt(max(second_tt - mean_tt * mean_tt, 0.0)))

    t_mc_small0 = time.perf_counter()
    samples_small = monte_carlo_samples(values_list, prob_list, g_sum, num_samples=mc_small, seed=seed + 1)
    probs_mc_small = histogram_probabilities(samples_small, bins)
    t_mc_small = time.perf_counter() - t_mc_small0
    t_mc_large0 = time.perf_counter()
    samples_large = monte_carlo_samples(values_list, prob_list, g_sum, num_samples=mc_large, seed=seed + 2)
    probs_mc_large = histogram_probabilities(samples_large, bins)
    t_mc_large = time.perf_counter() - t_mc_large0

    exact = exact_histogram_small(values_list, prob_list, g_sum, bins)

    print("\n===== summary =====")
    print(f"dimension d                 : {num_dice}")
    print(f"full tensor size             : {6 ** num_dice:,}")
    print(f"mass TT ranks                : {dist.mass_tt.ranks}")
    print(f"value TT ranks               : {value_tt.ranks}")
    print(f"mean by value TT contraction : {mean_tt:.12f}")
    print(f"std  by value TT contraction : {std_tt:.12f}")
    print(f"histogram probability sum    : {probs_tt.sum():.12f}")
    print(f"TT histogram time            : {t_tt:.6f} s")
    print(f"indicator TT evals first bins: {[info['num_evals'] for info in infos[:5]]}")
    if exact is not None:
        l1 = float(np.sum(np.abs(probs_tt - exact[0])))
        linf = float(np.max(np.abs(probs_tt - exact[0])))
        print(f"exact states enumerated      : {exact[3]:,}")
        print(f"L1 error vs exact histogram  : {l1:.3e}")
        print(f"Linf error vs exact histogram: {linf:.3e}")

    plot_distribution_comparison(
        bins=bins,
        probs_tt=probs_tt,
        probs_mc_small=probs_mc_small,
        probs_mc_large=probs_mc_large,
        save_path=save_path,
        exact=exact,
        title=f"Dice sum distribution, d={num_dice}",
    )

    return {
        "bins": bins,
        "probs_tt": probs_tt,
        "probs_mc_small": probs_mc_small,
        "probs_mc_large": probs_mc_large,
        "exact": exact,
        "value_tt": value_tt,
        "indicator_tts": indicator_tts,
        "infos": infos,
        "mean_tt": mean_tt,
        "std_tt": std_tt,
    }


def _hist_moments_from_probs(probs: np.ndarray, bins: np.ndarray) -> tuple[float, float]:
    centers = 0.5 * (bins[:-1] + bins[1:])
    probs = np.asarray(probs, dtype=float)
    s = float(probs.sum())
    if s <= 0:
        return 0.0, 0.0
    p = probs / s
    mu = float(np.sum(centers * p))
    var = float(np.sum((centers - mu) ** 2 * p))
    return mu, float(np.sqrt(max(var, 0.0)))


def _normalize_hist(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, 0.0, None)
    s = float(probs.sum())
    if s > 0:
        probs = probs / s
    return probs


def exact_histogram_small(
    values_list,
    prob_list,
    func,
    bins,
    max_states: int = 100_000_000,
    chunk_size: int = 200_000,
    normalize: bool = True,
    verbose: bool = False,
):
    """
    finite grid 上の ground truth histogram を chunked full enumeration で計算する。

    以前の exact_histogram_small を置き換える版です。
    d=8, n=9 なら 9^8=43,046,721 状態なので，時間はかかりますが全列挙できます。
    返り値は旧版と同じく
        (probs, mean, std, total_states)
    です。
    """
    values_list = [np.asarray(v, dtype=float) for v in values_list]
    prob_list = [np.asarray(p, dtype=float) / np.sum(p) for p in prob_list]
    shape = np.array([len(v) for v in values_list], dtype=np.int64)
    total = math.prod(map(int, shape))
    if total > max_states:
        if verbose:
            print(
                f"[ground truth] skipped: total={total:,} exceeds max_states={max_states:,}"
            )
        return None

    bins = np.asarray(bins, dtype=float)
    probs = np.zeros(len(bins) - 1, dtype=float)
    mean = 0.0
    second = 0.0
    t0 = time.perf_counter()

    for start in range(0, total, int(chunk_size)):
        stop = min(start + int(chunk_size), total)
        flat = np.arange(start, stop, dtype=np.int64)
        idx = np.empty((stop - start, len(shape)), dtype=np.int64)
        tmp = flat.copy()
        # itertools.product と同じ辞書式順序でなくても histogram には関係ない
        for k in range(len(shape) - 1, -1, -1):
            idx[:, k] = tmp % shape[k]
            tmp //= shape[k]

        X = np.column_stack([values_list[k][idx[:, k]] for k in range(len(shape))])
        try:
            z = np.asarray(func(X), dtype=float)
            if z.shape != (idx.shape[0],):
                raise ValueError
        except Exception:
            z = np.array([float(func(x)) for x in X], dtype=float)

        w = np.ones(idx.shape[0], dtype=float)
        for k in range(len(shape)):
            w *= prob_list[k][idx[:, k]]

        h, _ = np.histogram(z, bins=bins, weights=w)
        probs += h
        mean += float(np.sum(w * z))
        second += float(np.sum(w * z * z))

        if verbose and (start == 0 or stop == total or (stop // chunk_size) % 20 == 0):
            print(f"[ground truth] processed {stop:,}/{total:,}")

    std = float(np.sqrt(max(second - mean * mean, 0.0)))
    if normalize:
        probs = _normalize_hist(probs)

    if verbose:
        print(f"[ground truth] done in {time.perf_counter() - t0:.3f} s")
    return probs, mean, std, total


def exact_dice_sum_histogram(
    num_dice: int,
    p: np.ndarray,
    bins: np.ndarray,
) -> tuple[np.ndarray, float, float, int]:
    """
    サイコロ和の ground truth を convolution で厳密計算する。
    6^d を列挙しないので d=10 でも高速。
    """
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    dist = np.array([1.0], dtype=float)  # sum 0
    for _ in range(num_dice):
        dist = np.convolve(dist, p)

    sums = np.arange(num_dice, 6 * num_dice + 1, dtype=float)
    # dist の index 0 は sum=num_dice に対応
    probs = np.zeros(len(bins) - 1, dtype=float)
    for s, pr in zip(sums, dist):
        ell = np.searchsorted(bins, s, side="right") - 1
        if ell == len(probs) and np.isclose(s, bins[-1]):
            ell = len(probs) - 1
        if 0 <= ell < len(probs):
            probs[ell] += pr
    probs = _normalize_hist(probs)
    mean = float(np.sum(sums * dist))
    std = float(np.sqrt(max(np.sum((sums - mean) ** 2 * dist), 0.0)))
    return probs, mean, std, 6 ** num_dice


def _draw_mean_std(ax, mu: float, sigma: float, color=None, label_mu: Optional[str] = None):
    ax.axvline(mu, linewidth=2.0, color=color, label=label_mu)
    ax.axvline(mu - sigma, linestyle="--", linewidth=1.4, color=color)
    ax.axvline(mu + sigma, linestyle="--", linewidth=1.4, color=color)


def _add_metric_box(ax, text: str):
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(facecolor="wheat", edgecolor="black", alpha=0.75),
    )


def plot_distribution_comparison(
    bins: np.ndarray,
    probs_tt: np.ndarray,
    probs_mc_small: np.ndarray,
    probs_mc_large: np.ndarray,
    save_path: str,
    title: str = "TT-DMRG-cross TT-TTR vs Monte Carlo",
    exact: Optional[tuple[np.ndarray, float, float, int]] = None,
    tt_label: str = "TT-TTR",
    mc_small_label: str = "MC 1,000",
    mc_large_label: str = "MC 100,000",
    xlabel: str = "value",
    ylabel: str = "Probability",
    show: bool = True,
):
    """
    1枚目の添付画像に近いレイアウトで描画する。

    左 : TT-DMRG-cross TT-TTR と ground truth
    中 : Monte Carlo small と ground truth
    右 : Monte Carlo large と ground truth
    """
    bins = np.asarray(bins, dtype=float)
    probs_tt = _normalize_hist(probs_tt)
    probs_mc_small = _normalize_hist(probs_mc_small)
    probs_mc_large = _normalize_hist(probs_mc_large)

    centers = 0.5 * (bins[:-1] + bins[1:])
    width = np.min(np.diff(bins)) * 0.9

    mu_tt, sig_tt = _hist_moments_from_probs(probs_tt, bins)
    mu_mc_small, sig_mc_small = _hist_moments_from_probs(probs_mc_small, bins)
    mu_mc_large, sig_mc_large = _hist_moments_from_probs(probs_mc_large, bins)

    if exact is not None:
        probs_gt = _normalize_hist(exact[0])
        mu_gt = float(exact[1])
        sig_gt = float(exact[2])
    else:
        probs_gt = None
        mu_gt, sig_gt = mu_tt, sig_tt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(title, fontsize=14)

    # --------------------------------------------------------
    # 1. TT-TTR
    # --------------------------------------------------------
    ax = axes[0]
    if probs_gt is not None:
        ax.bar(centers, probs_gt, width=width, alpha=0.45, color="green", label="Ground Truth")
    ax.step(centers, probs_tt, where="mid", linewidth=2.0, color="red", label=tt_label)
    _draw_mean_std(ax, mu_tt, sig_tt, color="red", label_mu=f"TT μ={mu_tt:.2f}")
    if probs_gt is not None:
        ax.axvline(mu_gt, linewidth=1.6, alpha=0.8, color="black", label=f"GT μ={mu_gt:.2f}")
    dmu = abs(mu_tt - mu_gt)
    ratio = sig_tt / (sig_gt + 1e-15)
    _add_metric_box(ax, f"Δμ = {dmu:.3g}\nσ_TT/σ_GT = {ratio:.3f}")
    ax.set_title("TT-TTR: support and mass")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # --------------------------------------------------------
    # 2. Monte Carlo small
    # --------------------------------------------------------
    ax = axes[1]
    if probs_gt is not None:
        ax.bar(centers, probs_gt, width=width, alpha=0.45, color="green", label="Ground Truth")
    ax.step(centers, probs_mc_small, where="mid", linewidth=2.0, color="blue", label=mc_small_label)
    _draw_mean_std(ax, mu_mc_small, sig_mc_small, color="blue", label_mu=f"MC μ={mu_mc_small:.2f}")
    if probs_gt is not None:
        ax.axvline(mu_gt, linewidth=1.6, alpha=0.8, color="black", label=f"GT μ={mu_gt:.2f}")
    dmu = abs(mu_mc_small - mu_gt)
    ratio = sig_mc_small / (sig_gt + 1e-15)
    _add_metric_box(ax, f"Δμ = {dmu:.3g}\nσ_MC/σ_GT = {ratio:.3f}")
    ax.set_title("Monte Carlo: 1,000 samples" if "1,000" in mc_small_label else "Monte Carlo small")
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # --------------------------------------------------------
    # 3. Monte Carlo large
    # --------------------------------------------------------
    ax = axes[2]
    if probs_gt is not None:
        ax.bar(centers, probs_gt, width=width, alpha=0.45, color="green", label="Ground Truth")
    ax.step(centers, probs_mc_large, where="mid", linewidth=2.0, color="blue", label=mc_large_label)
    _draw_mean_std(ax, mu_mc_large, sig_mc_large, color="blue", label_mu=f"MC μ={mu_mc_large:.2f}")
    if probs_gt is not None:
        ax.axvline(mu_gt, linewidth=1.6, alpha=0.8, color="black", label=f"GT μ={mu_gt:.2f}")
    dmu = abs(mu_mc_large - mu_gt)
    ratio = sig_mc_large / (sig_gt + 1e-15)
    _add_metric_box(ax, f"Δμ = {dmu:.3g}\nσ_MC/σ_GT = {ratio:.3f}")
    ax.set_title("Monte Carlo: 100,000 samples" if "100,000" in mc_large_label else "Monte Carlo large")
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    print(f"saved: {save_path}")
    return fig


def _derive_save_path(save_path, suffix: str) -> str:
    """save_path='abc.png' -> 'abc_suffix.png'

    pathlib.Path で渡された場合にも動くように，まず文字列化する。
    例: Path("TT_kinzi") / "a.png" -> "TT_kinzi/a_cdf.png"
    """
    if save_path is None:
        return f"figure_{suffix}.png"
    import os
    save_path = os.fspath(save_path)
    dot = save_path.rfind(".")
    slash = max(save_path.rfind("/"), save_path.rfind("\\\\"))
    if dot > slash:
        return save_path[:dot] + f"_{suffix}" + save_path[dot:]
    return save_path + f"_{suffix}.png"


def _prepare_monotone_cdf_for_interp(z_grid: np.ndarray, cdf: np.ndarray):
    """
    quantile interpolation 用に，CDF が同じ値で止まる部分を整理する。
    同じ CDF 値が複数ある場合，その CDF に対応する最初の z を使う。
    """
    z_grid = np.asarray(z_grid, dtype=float)
    cdf = np.asarray(cdf, dtype=float)
    cdf = np.maximum.accumulate(cdf)
    cdf = np.clip(cdf, 0.0, 1.0)

    unique_cdf = []
    unique_z = []
    last = None
    for z, f in zip(z_grid, cdf):
        if last is None or f > last + 1e-15:
            unique_cdf.append(float(f))
            unique_z.append(float(z))
            last = float(f)

    if len(unique_cdf) == 0 or unique_cdf[0] > 0.0:
        unique_cdf.insert(0, 0.0)
        unique_z.insert(0, float(z_grid[0]))
    if unique_cdf[-1] < 1.0:
        unique_cdf.append(1.0)
        unique_z.append(float(z_grid[-1]))

    return np.asarray(unique_cdf, dtype=float), np.asarray(unique_z, dtype=float)


def quantile_from_cdf_grid(z_grid: np.ndarray, cdf: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    """
    CDF の格子値から分位点関数 Q(q) を近似する。
    Q(q)=inf{z: F(z)>=q} の近似。
    """
    q_grid = np.asarray(q_grid, dtype=float)
    cdf_u, z_u = _prepare_monotone_cdf_for_interp(z_grid, cdf)
    return np.interp(q_grid, cdf_u, z_u)


def cdf_from_samples(samples: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """
    Monte Carlo samples から F(z)=P(Z<=z) を計算する。
    """
    samples = np.sort(np.asarray(samples, dtype=float))
    z_grid = np.asarray(z_grid, dtype=float)
    if samples.size == 0:
        return np.zeros_like(z_grid, dtype=float)
    return np.searchsorted(samples, z_grid, side="right") / samples.size


def cdf_from_histogram_probs(bins: np.ndarray, probs: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """
    既存 histogram しかない場合に，bin center 上の離散分布として CDF を近似する補助関数。
    できるだけ cdf_from_value_tt_by_enumeration か cdf_ground_truth_by_enumeration を使う方がよい。
    """
    centers = 0.5 * (np.asarray(bins[:-1], dtype=float) + np.asarray(bins[1:], dtype=float))
    probs = _normalize_hist(np.asarray(probs, dtype=float))
    order = np.argsort(centers)
    centers = centers[order]
    probs = probs[order]
    cum = np.cumsum(probs)
    pos = np.searchsorted(centers, z_grid, side="right") - 1
    out = np.zeros_like(np.asarray(z_grid, dtype=float))
    mask = pos >= 0
    out[mask] = cum[np.clip(pos[mask], 0, len(cum) - 1)]
    return np.clip(out, 0.0, 1.0)


def cdf_from_value_tt_by_enumeration(
    value_tt: TT,
    mass_tt: TT,
    z_grid: np.ndarray,
    chunk_size: int = 100_000,
    max_states: int = 100_000_000,
    verbose: bool = False,
) -> tuple[np.ndarray, dict]:
    """
    bin を使わずに，TT 近似された値テンソル G_TT から CDF を計算する。

        F_TT(z) = sum_i M_TT(i) 1{G_TT(i) <= z}

    注意:
      - TT-DMRG-cross はここでは実行しない。
      - value_tt を全 multi-index で評価するので，状態数 prod(shape) が大きいと重い。
      - ただし bin に質量を集めるのではなく，CDF の評価点 z_grid に対して累積確率を計算する。
    """
    if value_tt.shape != mass_tt.shape:
        raise ValueError(f"shape mismatch: {value_tt.shape} vs {mass_tt.shape}")

    z_grid = np.asarray(z_grid, dtype=float)
    shape = value_tt.shape
    total_states = math.prod(map(int, shape))
    if total_states > max_states:
        raise ValueError(
            f"CDF enumeration would require {total_states:,} states, "
            f"which exceeds max_states={max_states:,}."
        )

    cdf = np.zeros(len(z_grid), dtype=float)
    processed = 0
    total_mass = 0.0
    t0 = time.perf_counter()

    max_slice = max(g.shape[0] * g.shape[2] for g in value_tt.cores + mass_tt.cores)
    chunk_size = min(chunk_size, max(1, 2_000_000 // max_slice))
    for idx_chunk in _iter_all_indices_in_chunks(shape, chunk_size=chunk_size):
        z = value_tt.eval_batch(idx_chunk)
        w = mass_tt.eval_batch(idx_chunk)
        total_mass += float(np.sum(w))

        order = np.argsort(z)
        z_sorted = z[order]
        w_cum = np.cumsum(w[order])
        pos = np.searchsorted(z_sorted, z_grid, side="right") - 1
        mask = pos >= 0
        cdf[mask] += w_cum[np.clip(pos[mask], 0, len(w_cum) - 1)]

        processed += idx_chunk.shape[0]
        if verbose and (processed == idx_chunk.shape[0] or processed == total_states or processed % (20 * chunk_size) == 0):
            print(f"[CDF TT] processed {processed:,}/{total_states:,}")

    if total_mass > 0:
        cdf = cdf / total_mass
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))

    info = {
        "method": "cdf_from_value_tt_by_full_enumeration",
        "total_states": total_states,
        "processed_states": processed,
        "total_mass": total_mass,
        "time_sec": time.perf_counter() - t0,
    }
    return cdf, info


def cdf_ground_truth_by_enumeration(
    values_list,
    prob_list,
    func,
    z_grid: np.ndarray,
    max_states: int = 100_000_000,
    chunk_size: int = 200_000,
    verbose: bool = False,
) -> tuple[np.ndarray, dict] | None:
    """
    finite grid の ground truth CDF を，bin を使わずに chunked full enumeration で計算する。

        F_GT(z)=sum_i M(i) 1{g(x(i))<=z}
    """
    values_list = [np.asarray(v, dtype=float) for v in values_list]
    prob_list = [np.asarray(p, dtype=float) / np.sum(p) for p in prob_list]
    shape = tuple(len(v) for v in values_list)
    total_states = math.prod(map(int, shape))
    if total_states > max_states:
        if verbose:
            print(f"[CDF GT] skipped: total={total_states:,} exceeds max_states={max_states:,}")
        return None

    z_grid = np.asarray(z_grid, dtype=float)
    cdf = np.zeros(len(z_grid), dtype=float)
    total_mass = 0.0
    processed = 0
    t0 = time.perf_counter()

    for idx_chunk in _iter_all_indices_in_chunks(shape, chunk_size=chunk_size):
        X = np.column_stack([values_list[k][idx_chunk[:, k]] for k in range(len(shape))])
        try:
            z = np.asarray(func(X), dtype=float)
            if z.shape != (idx_chunk.shape[0],):
                raise ValueError
        except Exception:
            z = np.array([float(func(x)) for x in X], dtype=float)

        w = np.ones(idx_chunk.shape[0], dtype=float)
        for k in range(len(shape)):
            w *= prob_list[k][idx_chunk[:, k]]
        total_mass += float(np.sum(w))

        order = np.argsort(z)
        z_sorted = z[order]
        w_cum = np.cumsum(w[order])
        pos = np.searchsorted(z_sorted, z_grid, side="right") - 1
        mask = pos >= 0
        cdf[mask] += w_cum[np.clip(pos[mask], 0, len(w_cum) - 1)]

        processed += idx_chunk.shape[0]
        if verbose and (processed == idx_chunk.shape[0] or processed == total_states or processed % (20 * chunk_size) == 0):
            print(f"[CDF GT] processed {processed:,}/{total_states:,}")

    if total_mass > 0:
        cdf = cdf / total_mass
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))

    info = {
        "method": "ground_truth_cdf_by_full_enumeration",
        "total_states": total_states,
        "processed_states": processed,
        "total_mass": total_mass,
        "time_sec": time.perf_counter() - t0,
    }
    if verbose:
        print(f"[CDF GT] done in {info['time_sec']:.3f} s")
    return cdf, info


def exact_dice_sum_cdf(
    num_dice: int,
    p: np.ndarray,
    z_grid: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """
    サイコロ和の ground truth CDF を convolution で厳密計算する。
    bin は使わない。
    """
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    dist = np.array([1.0], dtype=float)
    for _ in range(num_dice):
        dist = np.convolve(dist, p)
    sums = np.arange(num_dice, 6 * num_dice + 1, dtype=float)
    cum = np.cumsum(dist)
    pos = np.searchsorted(sums, z_grid, side="right") - 1
    cdf = np.zeros_like(np.asarray(z_grid, dtype=float))
    mask = pos >= 0
    cdf[mask] = cum[np.clip(pos[mask], 0, len(cum) - 1)]
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
    info = {
        "method": "exact_dice_sum_cdf_by_convolution",
        "support_size": len(sums),
        "full_tensor_size": 6 ** num_dice,
    }
    return cdf, info


def approximate_w1_from_cdf(z_grid: np.ndarray, cdf_a: np.ndarray, cdf_b: np.ndarray) -> float:
    """
    1次元 Wasserstein-1 距離を CDF 差の面積で近似する。
        W1 = int |F_A(z)-F_B(z)| dz
    """
    z_grid = np.asarray(z_grid, dtype=float)
    diff = np.abs(np.asarray(cdf_a, dtype=float) - np.asarray(cdf_b, dtype=float))
    return float(np.trapz(diff, z_grid))


def plot_cdf_comparison(
    z_grid: np.ndarray,
    cdf_tt: np.ndarray,
    cdf_mc_small: np.ndarray,
    cdf_mc_large: np.ndarray,
    save_path: str,
    cdf_gt: Optional[np.ndarray] = None,
    title: str = "CDF comparison",
    xlabel: str = "value",
    show: bool = True,
):
    """
    CDF 比較図を描く。
    """
    z_grid = np.asarray(z_grid, dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.0))

    if cdf_gt is not None:
        ax.plot(z_grid, cdf_gt, color="black", linewidth=2.2, label="Ground Truth")
    ax.plot(z_grid, cdf_tt, color="red", linewidth=2.0, label="TT-TTR")
    ax.plot(z_grid, cdf_mc_small, color="blue", linewidth=1.5, linestyle="--", label="MC small")
    ax.plot(z_grid, cdf_mc_large, color="blue", linewidth=2.0, alpha=0.85, label="MC large")

    if cdf_gt is not None:
        w1_tt = approximate_w1_from_cdf(z_grid, cdf_tt, cdf_gt)
        ks_tt = float(np.max(np.abs(cdf_tt - cdf_gt)))
        text = f"W1(TT,GT) ≈ {w1_tt:.3e}\nmax |F_TT-F_GT| = {ks_tt:.3e}"
        _add_metric_box(ax, text)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    print(f"saved: {save_path}")
    return fig


def plot_quantile_comparison(
    q_grid: np.ndarray,
    z_grid: np.ndarray,
    cdf_tt: np.ndarray,
    cdf_mc_small: np.ndarray,
    cdf_mc_large: np.ndarray,
    save_path: str,
    cdf_gt: Optional[np.ndarray] = None,
    title: str = "Quantile comparison",
    ylabel: str = "value",
    show: bool = True,
):
    """
    分位点関数 Q(q) の比較図を描く。
    """
    q_grid = np.asarray(q_grid, dtype=float)
    q_tt = quantile_from_cdf_grid(z_grid, cdf_tt, q_grid)
    q_mc_small = quantile_from_cdf_grid(z_grid, cdf_mc_small, q_grid)
    q_mc_large = quantile_from_cdf_grid(z_grid, cdf_mc_large, q_grid)
    q_gt = quantile_from_cdf_grid(z_grid, cdf_gt, q_grid) if cdf_gt is not None else None

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.0))
    if q_gt is not None:
        ax.plot(q_grid, q_gt, color="black", linewidth=2.2, label="Ground Truth")
    ax.plot(q_grid, q_tt, color="red", linewidth=2.0, label="TT-TTR")
    ax.plot(q_grid, q_mc_small, color="blue", linewidth=1.5, linestyle="--", label="MC small")
    ax.plot(q_grid, q_mc_large, color="blue", linewidth=2.0, alpha=0.85, label="MC large")

    if q_gt is not None:
        q_err = float(np.max(np.abs(q_tt - q_gt)))
        q50_tt = float(quantile_from_cdf_grid(z_grid, cdf_tt, np.array([0.5]))[0])
        q50_gt = float(quantile_from_cdf_grid(z_grid, cdf_gt, np.array([0.5]))[0])
        text = f"max |Q_TT-Q_GT| ≈ {q_err:.3e}\nmedian TT/GT = {q50_tt:.3g}/{q50_gt:.3g}"
        _add_metric_box(ax, text)

    ax.set_title(title)
    ax.set_xlabel("probability q")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    print(f"saved: {save_path}")
    return fig


def make_cdf_and_quantile_plots_from_results(
    *,
    value_tt: TT,
    mass_tt: TT,
    values_list,
    prob_list,
    func,
    samples_small: np.ndarray,
    samples_large: np.ndarray,
    z_min: float,
    z_max: float,
    cdf_save_path: str,
    quantile_save_path: str,
    cdf_grid_size: int = 500,
    quantile_grid_size: int = 201,
    max_states: int = 100_000_000,
    exact_max_states: int = 100_000_000,
    chunk_size: int = 200_000,
    cdf_gt: Optional[np.ndarray] = None,
    exact_cdf_builder: Optional[Callable[[np.ndarray], tuple[np.ndarray, dict]]] = None,
    title_prefix: str = "Distribution",
    xlabel: str = "value",
    show: bool = True,
    verbose: bool = True,
):
    """
    value_tt と MC samples から CDF 図と Quantile 図を作る共通関数。
    bin は使わず，z_grid 上で CDF を評価する。
    """
    z_grid = np.linspace(float(z_min), float(z_max), int(cdf_grid_size))
    q_grid = np.linspace(0.001, 0.999, int(quantile_grid_size))

    print("===== compute CDF from TT value tensor =====")
    cdf_tt, cdf_tt_info = cdf_from_value_tt_by_enumeration(
        value_tt=value_tt,
        mass_tt=mass_tt,
        z_grid=z_grid,
        chunk_size=chunk_size,
        max_states=max_states,
        verbose=verbose,
    )

    cdf_mc_small = cdf_from_samples(samples_small, z_grid)
    cdf_mc_large = cdf_from_samples(samples_large, z_grid)

    gt_info = None
    if cdf_gt is None:
        if exact_cdf_builder is not None:
            print("===== compute ground truth CDF by special builder =====")
            cdf_gt, gt_info = exact_cdf_builder(z_grid)
        else:
            print("===== compute ground truth CDF by full enumeration =====")
            gt_result = cdf_ground_truth_by_enumeration(
                values_list=values_list,
                prob_list=prob_list,
                func=func,
                z_grid=z_grid,
                max_states=exact_max_states,
                chunk_size=chunk_size,
                verbose=verbose,
            )
            if gt_result is not None:
                cdf_gt, gt_info = gt_result

    plot_cdf_comparison(
        z_grid=z_grid,
        cdf_tt=cdf_tt,
        cdf_mc_small=cdf_mc_small,
        cdf_mc_large=cdf_mc_large,
        cdf_gt=cdf_gt,
        save_path=cdf_save_path,
        title=f"{title_prefix}: CDF comparison",
        xlabel=xlabel,
        show=show,
    )

    plot_quantile_comparison(
        q_grid=q_grid,
        z_grid=z_grid,
        cdf_tt=cdf_tt,
        cdf_mc_small=cdf_mc_small,
        cdf_mc_large=cdf_mc_large,
        cdf_gt=cdf_gt,
        save_path=quantile_save_path,
        title=f"{title_prefix}: Quantile comparison",
        ylabel=xlabel,
        show=show,
    )

    out = {
        "z_grid": z_grid,
        "q_grid": q_grid,
        "cdf_tt": cdf_tt,
        "cdf_mc_small": cdf_mc_small,
        "cdf_mc_large": cdf_mc_large,
        "cdf_gt": cdf_gt,
        "cdf_tt_info": cdf_tt_info,
        "cdf_gt_info": gt_info,
    }
    if cdf_gt is not None:
        out["w1_tt_gt"] = approximate_w1_from_cdf(z_grid, cdf_tt, cdf_gt)
        out["ks_tt_gt"] = float(np.max(np.abs(cdf_tt - cdf_gt)))
    return out


def run_dice_sum_once_cross_example(
    num_dice: int = 10,
    biased: bool = False,
    eps: float = 1e-10,
    max_rank: int = 20,
    sweeps: int = 4,
    init_rank: int = 4,
    max_states: int = 100_000_000,
    mc_small: int = 1_000,
    mc_large: int = 100_000,
    seed: int = 0,
    save_path: str = "tt_dmrg_cross_once_collect_dice_layout.png",
    make_cdf_quantile: bool = False,
    cdf_save_path: Optional[str] = None,
    quantile_save_path: Optional[str] = None,
    cdf_grid_size: int = 600,
    quantile_grid_size: int = 201,
    show: bool = True,
):
    """
    値テンソル G=sum X_k に対して TT-DMRG-cross を1回だけ行い，
    histogram，CDF，quantile plot を描画する。
    """
    values_list = [np.arange(1, 7, dtype=float) for _ in range(num_dice)]
    if biased:
        p = np.array([0.30, 0.22, 0.17, 0.13, 0.10, 0.08], dtype=float)
    else:
        p = np.ones(6, dtype=float) / 6.0
    prob_list = [p for _ in range(num_dice)]
    dist = TTTTR(values_list, prob_list)

    def g_sum(X):
        X = np.asarray(X)
        if X.ndim == 1:
            return float(np.sum(X))
        return np.sum(X, axis=1)

    bins = np.arange(num_dice - 0.5, 6 * num_dice + 1.5, 1.0)

    print("===== TT-DMRG-cross is executed only once for value tensor G =====")
    t0 = time.perf_counter()
    value_tt, value_info = dist.value_tt(
        g_sum,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed,
        verbose=True,
        include_extremes=True,
    )
    t_cross = time.perf_counter() - t0

    print("===== collect G_TT(i) into bins by enumeration =====")
    probs_tt, collect_info = histogram_from_value_tt_by_enumeration(
        value_tt=value_tt,
        mass_tt=dist.mass_tt,
        bins=bins,
        max_states=max_states,
    )

    t_mc_small0 = time.perf_counter()
    samples_small = monte_carlo_samples(values_list, prob_list, g_sum, num_samples=mc_small, seed=seed + 1)
    probs_mc_small = histogram_probabilities(samples_small, bins)
    t_mc_small = time.perf_counter() - t_mc_small0
    t_mc_large0 = time.perf_counter()
    samples_large = monte_carlo_samples(values_list, prob_list, g_sum, num_samples=mc_large, seed=seed + 2)
    probs_mc_large = histogram_probabilities(samples_large, bins)
    t_mc_large = time.perf_counter() - t_mc_large0
    exact = exact_dice_sum_histogram(num_dice, p, bins)

    print("\n===== summary =====")
    print(f"dimension d              : {num_dice}")
    print(f"full tensor size          : {6 ** num_dice:,}")
    print(f"value TT ranks            : {value_tt.ranks}")
    print(f"TT-DMRG-cross evaluations : {value_info['num_evals']:,}")
    print(f"TT-DMRG-cross time        : {t_cross:.6f} s")
    print(f"bin collection states     : {collect_info['processed_states']:,}")
    print(f"bin collection time       : {collect_info['time_sec']:.6f} s")
    print(f"MC small time             : {t_mc_small:.6f} s")
    print(f"MC large time             : {t_mc_large:.6f} s")

    plot_distribution_comparison(
        bins=bins,
        probs_tt=probs_tt,
        probs_mc_small=probs_mc_small,
        probs_mc_large=probs_mc_large,
        save_path=save_path,
        exact=exact,
        title=f"Distribution of Sum of {num_dice} Dice",
        tt_label="TT-TTR",
        mc_small_label=f"MC {mc_small:,}",
        mc_large_label=f"MC {mc_large:,}",
        xlabel="Sum value",
        ylabel="Probability",
        show=show,
    )

    cdf_quantile = None
    if make_cdf_quantile:
        if cdf_save_path is None:
            cdf_save_path = _derive_save_path(save_path, "cdf")
        if quantile_save_path is None:
            quantile_save_path = _derive_save_path(save_path, "quantile")

        def dice_cdf_builder(z_grid):
            return exact_dice_sum_cdf(num_dice, p, z_grid)

        cdf_quantile = make_cdf_and_quantile_plots_from_results(
            value_tt=value_tt,
            mass_tt=dist.mass_tt,
            values_list=values_list,
            prob_list=prob_list,
            func=g_sum,
            samples_small=samples_small,
            samples_large=samples_large,
            z_min=num_dice - 0.5,
            z_max=6 * num_dice + 0.5,
            cdf_save_path=cdf_save_path,
            quantile_save_path=quantile_save_path,
            cdf_grid_size=cdf_grid_size,
            quantile_grid_size=quantile_grid_size,
            max_states=max_states,
            exact_cdf_builder=dice_cdf_builder,
            title_prefix=f"Sum of {num_dice} dice",
            xlabel="Sum value",
            show=show,
            verbose=False,
        )

    return {
        "bins": bins,
        "probs_tt": probs_tt,
        "probs_mc_small": probs_mc_small,
        "probs_mc_large": probs_mc_large,
        "exact": exact,
        "value_tt": value_tt,
        "value_info": value_info,
        "collect_info": collect_info,
        "mc_small_time": t_mc_small,
        "mc_large_time": t_mc_large,
        "cdf_quantile": cdf_quantile,
    }


def run_nonlinear_once_cross_example(
    d: int = 8,
    n: int = 9,
    eps: float = 1e-8,
    max_rank: int = 20,
    sweeps: int = 4,
    init_rank: int = 4,
    max_states: int = 100_000_000,
    exact_max_states: int = 100_000_000,
    exact_chunk_size: int = 200_000,
    mc_small: int = 1_000,
    mc_large: int = 100_000,
    seed: int = 10,
    bins: Optional[np.ndarray] = None,
    save_path: str = "tt_dmrg_cross_once_collect_nonlinear_layout.png",
    make_cdf_quantile: bool = False,
    cdf_save_path: Optional[str] = None,
    quantile_save_path: Optional[str] = None,
    cdf_grid_size: int = 600,
    quantile_grid_size: int = 201,
    show: bool = True,
):
    """
    非線形関数でも，TT-DMRG-cross は値テンソル G に対して1回だけ行う。
    histogram に加えて，bin を使わない CDF と Quantile plot も描く。
    """
    values_list = [np.linspace(-1.0, 1.0, n) for _ in range(d)]
    prob_list = [np.ones(n, dtype=float) / n for _ in range(d)]
    dist = TTTTR(values_list, prob_list)

    def g_nonlinear(X):
        X = np.asarray(X)
        if X.ndim == 1:
            return float(np.sin(np.sum(X)) + 0.1 * np.prod(1.0 + X))
        return np.sin(np.sum(X, axis=1)) + 0.1 * np.prod(1.0 + X, axis=1)

    if bins is None:
        bins = np.linspace(-1.5, 1.5, 41)
    bins = np.asarray(bins, dtype=float)

    print("===== TT-DMRG-cross is executed only once for nonlinear value tensor G =====")
    t0 = time.perf_counter()
    value_tt, value_info = dist.value_tt(
        g_nonlinear,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed,
        verbose=True,
        include_extremes=True,
    )
    t_cross = time.perf_counter() - t0

    print("===== collect G_TT(i) into bins by enumeration =====")
    probs_tt, collect_info = histogram_from_value_tt_by_enumeration(
        value_tt=value_tt,
        mass_tt=dist.mass_tt,
        bins=bins,
        max_states=max_states,
    )

    t_mc_small0 = time.perf_counter()
    samples_small = monte_carlo_samples(values_list, prob_list, g_nonlinear, num_samples=mc_small, seed=seed + 1)
    probs_mc_small = histogram_probabilities(samples_small, bins)
    t_mc_small = time.perf_counter() - t_mc_small0
    t_mc_large0 = time.perf_counter()
    samples_large = monte_carlo_samples(values_list, prob_list, g_nonlinear, num_samples=mc_large, seed=seed + 2)
    probs_mc_large = histogram_probabilities(samples_large, bins)
    t_mc_large = time.perf_counter() - t_mc_large0

    print("===== compute nonlinear ground truth histogram by full enumeration =====")
    exact = exact_histogram_small(
        values_list,
        prob_list,
        g_nonlinear,
        bins,
        max_states=exact_max_states,
        chunk_size=exact_chunk_size,
        normalize=True,
        verbose=True,
    )

    print("\n===== summary =====")
    print(f"dimension d              : {d}")
    print(f"mode size n              : {n}")
    print(f"full tensor size          : {n ** d:,}")
    print(f"value TT ranks            : {value_tt.ranks}")
    print(f"TT-DMRG-cross evaluations : {value_info['num_evals']:,}")
    print(f"TT-DMRG-cross time        : {t_cross:.6f} s")
    print(f"bin collection states     : {collect_info['processed_states']:,}")
    print(f"bin collection time       : {collect_info['time_sec']:.6f} s")
    print(f"MC small time             : {t_mc_small:.6f} s")
    print(f"MC large time             : {t_mc_large:.6f} s")
    if exact is not None:
        print(f"ground truth states       : {exact[3]:,}")

    plot_distribution_comparison(
        bins=bins,
        probs_tt=probs_tt,
        probs_mc_small=probs_mc_small,
        probs_mc_large=probs_mc_large,
        save_path=save_path,
        exact=exact,
        title=f"Nonlinear distribution, d={d}, n={n}",
        tt_label="TT-TTR",
        mc_small_label=f"MC {mc_small:,}",
        mc_large_label=f"MC {mc_large:,}",
        xlabel="value",
        ylabel="Probability",
        show=show,
    )

    cdf_quantile = None
    if make_cdf_quantile:
        if cdf_save_path is None:
            cdf_save_path = _derive_save_path(save_path, "cdf")
        if quantile_save_path is None:
            quantile_save_path = _derive_save_path(save_path, "quantile")

        cdf_quantile = make_cdf_and_quantile_plots_from_results(
            value_tt=value_tt,
            mass_tt=dist.mass_tt,
            values_list=values_list,
            prob_list=prob_list,
            func=g_nonlinear,
            samples_small=samples_small,
            samples_large=samples_large,
            z_min=float(bins[0]),
            z_max=float(bins[-1]),
            cdf_save_path=cdf_save_path,
            quantile_save_path=quantile_save_path,
            cdf_grid_size=cdf_grid_size,
            quantile_grid_size=quantile_grid_size,
            max_states=max_states,
            exact_max_states=exact_max_states,
            chunk_size=exact_chunk_size,
            title_prefix=f"Nonlinear distribution, d={d}, n={n}",
            xlabel="value",
            show=show,
            verbose=True,
        )

    return {
        "bins": bins,
        "probs_tt": probs_tt,
        "probs_mc_small": probs_mc_small,
        "probs_mc_large": probs_mc_large,
        "exact": exact,
        "value_tt": value_tt,
        "value_info": value_info,
        "collect_info": collect_info,
        "mc_small_time": t_mc_small,
        "mc_large_time": t_mc_large,
        "cdf_quantile": cdf_quantile,
    }


def run_nonlinear_example(**kwargs):
    return run_nonlinear_once_cross_example(**kwargs)


def _stable_sinc(t: np.ndarray) -> np.ndarray:
    """
    sin(t)/t を t=0 でも安定に評価する。
    numpy.sinc(u)=sin(pi*u)/(pi*u) なので，u=t/pi とする。
    """
    t = np.asarray(t, dtype=float)
    return np.sinc(t / np.pi)


def make_named_nonlinear_function(kind: str):
    """
    いくつかの非線形関数を名前で返す。

    返り値:
        func, title

    func は batch 入力 X.shape=(m,d) と 1点入力 X.shape=(d,) の両方に対応する。

    使用できる kind:
        "original"      : sin(sum X) + 0.1 prod(1+X)
        "sinc_sum"      : sin(sum X)/(sum X)
        "sinc_mean"     : sin(mean X)/(mean X)
        "sinc_norm"     : sin(||X||_2)/||X||_2
        "min"           : min_k X_k
        "max"           : max_k X_k
        "range"         : max_k X_k - min_k X_k
        "minmax_sum"    : min_k X_k + max_k X_k
        "abs_sum"       : |sum_k X_k|
        "relu_sum"      : max(0, sum_k X_k)
        "prod"          : prod_k X_k
        "sin_prod"      : sin(sum X) + prod X
        "pairwise"      : sin(weighted sum) + adjacent pair interaction
        "local_peak"    : localized Gaussian-like peak + small oscillation
        "tanh_interaction" : tanh(weighted sum + adjacent pair interaction)
        "mixed_nonlinear"  : sin + cos + adjacent pair interaction
        "min_two_functions": min(f_1(X), f_2(X)) for two nonlinear functions
        "arrival_time"     : min(distance_1/speed_1, distance_2/speed_2)
        "arrival_winner"   : 1 if object 1 arrives earlier, otherwise 0
    """
    key = str(kind).lower().replace("-", "_")

    if key in {"original", "sin_sum_plus_prod", "default"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                return float(np.sin(np.sum(X)) + 0.1 * np.prod(1.0 + X))
            return np.sin(np.sum(X, axis=1)) + 0.1 * np.prod(1.0 + X, axis=1)
        return func, r"$\sin(\sum X_k)+0.1\prod(1+X_k)$"

    if key in {"sinc", "sinc_sum", "sinx_over_x", "sin_x_over_x"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            t = np.sum(X) if X.ndim == 1 else np.sum(X, axis=1)
            y = _stable_sinc(t)
            return float(y) if np.ndim(y) == 0 else y
        return func, r"$\sin(\sum X_k)/(\sum X_k)$"

    if key == "sinc_mean":
        def func(X):
            X = np.asarray(X, dtype=float)
            t = np.mean(X) if X.ndim == 1 else np.mean(X, axis=1)
            y = _stable_sinc(t)
            return float(y) if np.ndim(y) == 0 else y
        return func, r"$\sin(\mathrm{mean}(X))/(\mathrm{mean}(X))$"

    if key == "sinc_norm":
        def func(X):
            X = np.asarray(X, dtype=float)
            t = np.linalg.norm(X) if X.ndim == 1 else np.linalg.norm(X, axis=1)
            y = _stable_sinc(t)
            return float(y) if np.ndim(y) == 0 else y
        return func, r"$\sin(\|X\|_2)/\|X\|_2$"

    if key in {"min", "minimum"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            return float(np.min(X)) if X.ndim == 1 else np.min(X, axis=1)
        return func, r"$\min_k X_k$"

    if key in {"max", "maximum"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            return float(np.max(X)) if X.ndim == 1 else np.max(X, axis=1)
        return func, r"$\max_k X_k$"

    if key in {"range", "max_minus_min"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                return float(np.max(X) - np.min(X))
            return np.max(X, axis=1) - np.min(X, axis=1)
        return func, r"$\max_k X_k-\min_k X_k$"

    if key in {"minmax_sum", "min_plus_max"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                return float(np.min(X) + np.max(X))
            return np.min(X, axis=1) + np.max(X, axis=1)
        return func, r"$\min_k X_k+\max_k X_k$"

    if key in {"abs_sum", "absolute_sum"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            t = np.sum(X) if X.ndim == 1 else np.sum(X, axis=1)
            y = np.abs(t)
            return float(y) if np.ndim(y) == 0 else y
        return func, r"$|\sum_k X_k|$"

    if key in {"relu_sum", "positive_part_sum"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            t = np.sum(X) if X.ndim == 1 else np.sum(X, axis=1)
            y = np.maximum(t, 0.0)
            return float(y) if np.ndim(y) == 0 else y
        return func, r"$\max(0,\sum_k X_k)$"


    if key in {"pairwise", "pairwise_interaction", "sin_pairwise"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            d_local = X.shape[-1]
            a = np.linspace(0.7, 1.3, d_local)
            if X.ndim == 1:
                linear = np.sum(a * X)
                pair = np.sum(X[:-1] * X[1:])
                return float(np.sin(linear) + 0.25 * pair)
            linear = np.sum(a[None, :] * X, axis=1)
            pair = np.sum(X[:, :-1] * X[:, 1:], axis=1)
            return np.sin(linear) + 0.25 * pair
        return func, r"$\sin(\sum_k a_kX_k)+0.25\sum_k X_kX_{k+1}$"

    if key in {"local_peak", "peak", "gaussian_peak", "localized_peak"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            d_local = X.shape[-1]
            c = np.linspace(-0.4, 0.4, d_local)
            beta = 6.0
            if X.ndim == 1:
                peak = np.exp(-beta * np.sum((X - c) ** 2))
                osc = 0.1 * np.sin(np.sum(X))
                return float(peak + osc)
            peak = np.exp(-beta * np.sum((X - c[None, :]) ** 2, axis=1))
            osc = 0.1 * np.sin(np.sum(X, axis=1))
            return peak + osc
        return func, r"$\exp(-6\sum_k(X_k-c_k)^2)+0.1\sin(\sum_kX_k)$"

    if key in {"tanh_interaction", "tanh_pairwise"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            d_local = X.shape[-1]
            a = np.linspace(0.5, 1.5, d_local)
            if X.ndim == 1:
                linear = np.sum(a * X)
                pair = np.sum(X[:-1] * X[1:])
                return float(np.tanh(linear + 0.5 * pair))
            linear = np.sum(a[None, :] * X, axis=1)
            pair = np.sum(X[:, :-1] * X[:, 1:], axis=1)
            return np.tanh(linear + 0.5 * pair)
        return func, r"$\tanh(\sum_k a_kX_k+0.5\sum_kX_kX_{k+1})$"

    if key in {"mixed_nonlinear", "mixed", "sin_cos_pairwise"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            d_local = X.shape[-1]
            a = np.linspace(0.6, 1.4, d_local)
            b = np.linspace(1.3, 0.7, d_local)
            if X.ndim == 1:
                term1 = 0.6 * np.sin(np.sum(a * X))
                term2 = 0.3 * np.cos(np.sum(b * X**2))
                term3 = 0.2 * np.sum(X[:-1] * X[1:])
                return float(term1 + term2 + term3)
            term1 = 0.6 * np.sin(np.sum(a[None, :] * X, axis=1))
            term2 = 0.3 * np.cos(np.sum(b[None, :] * X**2, axis=1))
            term3 = 0.2 * np.sum(X[:, :-1] * X[:, 1:], axis=1)
            return term1 + term2 + term3
        return func, r"$0.6\sin(\sum_k a_kX_k)+0.3\cos(\sum_k b_kX_k^2)+0.2\sum_kX_kX_{k+1}$"


    if key in {"min_two_functions", "min_of_two", "two_function_min", "min_f1_f2"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            d_local = X.shape[-1]
            a = np.linspace(0.7, 1.3, d_local)
            b = np.linspace(1.3, 0.7, d_local)
            if X.ndim == 1:
                pair = np.sum(X[:-1] * X[1:])
                f1 = 0.7 * np.sin(np.sum(a * X)) + 0.20 * pair
                f2 = 0.5 * np.cos(np.sum(b * X**2)) - 0.15 * pair + 0.05 * np.prod(1.0 + 0.3 * X)
                return float(min(f1, f2))
            pair = np.sum(X[:, :-1] * X[:, 1:], axis=1)
            f1 = 0.7 * np.sin(np.sum(a[None, :] * X, axis=1)) + 0.20 * pair
            f2 = 0.5 * np.cos(np.sum(b[None, :] * X**2, axis=1)) - 0.15 * pair + 0.05 * np.prod(1.0 + 0.3 * X, axis=1)
            return np.minimum(f1, f2)
        return func, r"$\min\{f_1(X),f_2(X)\}$"

    if key in {"arrival_time", "arrival_speed", "time_to_arrival", "earliest_arrival"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.shape[-1] < 4:
                raise ValueError("arrival_time requires d >= 4")
            if X.ndim == 1:
                tail = X[4:]
                env = np.mean(tail) if tail.size > 0 else 0.0
                phase = np.sum(X)
                dist1 = 1.5 + 0.40 * X[0] + 0.15 * env
                speed1 = 1.2 + 0.45 * X[1] + 0.10 * np.sin(phase)
                dist2 = 1.4 + 0.40 * X[2] - 0.15 * env
                speed2 = 1.1 + 0.45 * X[3] + 0.10 * np.cos(phase)
                # grid_min=-1, grid_max=1 なら正値になるが，念のため下限を置く
                speed1 = max(speed1, 0.10)
                speed2 = max(speed2, 0.10)
                return float(min(dist1 / speed1, dist2 / speed2))

            tail = X[:, 4:]
            env = np.mean(tail, axis=1) if tail.shape[1] > 0 else 0.0
            phase = np.sum(X, axis=1)
            dist1 = 1.5 + 0.40 * X[:, 0] + 0.15 * env
            speed1 = 1.2 + 0.45 * X[:, 1] + 0.10 * np.sin(phase)
            dist2 = 1.4 + 0.40 * X[:, 2] - 0.15 * env
            speed2 = 1.1 + 0.45 * X[:, 3] + 0.10 * np.cos(phase)
            speed1 = np.maximum(speed1, 0.10)
            speed2 = np.maximum(speed2, 0.10)
            return np.minimum(dist1 / speed1, dist2 / speed2)
        return func, r"$\min\{D_1(X)/v_1(X),D_2(X)/v_2(X)\}$"

    if key in {"arrival_winner", "arrival_indicator", "first_arrival"}:
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.shape[-1] < 4:
                raise ValueError("arrival_winner requires d >= 4")
            if X.ndim == 1:
                tail = X[4:]
                env = np.mean(tail) if tail.size > 0 else 0.0
                phase = np.sum(X)
                dist1 = 1.5 + 0.40 * X[0] + 0.15 * env
                speed1 = max(1.2 + 0.45 * X[1] + 0.10 * np.sin(phase), 0.10)
                dist2 = 1.4 + 0.40 * X[2] - 0.15 * env
                speed2 = max(1.1 + 0.45 * X[3] + 0.10 * np.cos(phase), 0.10)
                return float((dist1 / speed1) <= (dist2 / speed2))

            tail = X[:, 4:]
            env = np.mean(tail, axis=1) if tail.shape[1] > 0 else 0.0
            phase = np.sum(X, axis=1)
            dist1 = 1.5 + 0.40 * X[:, 0] + 0.15 * env
            speed1 = np.maximum(1.2 + 0.45 * X[:, 1] + 0.10 * np.sin(phase), 0.10)
            dist2 = 1.4 + 0.40 * X[:, 2] - 0.15 * env
            speed2 = np.maximum(1.1 + 0.45 * X[:, 3] + 0.10 * np.cos(phase), 0.10)
            return ((dist1 / speed1) <= (dist2 / speed2)).astype(float)
        return func, r"$\mathbf{1}\{D_1(X)/v_1(X)\le D_2(X)/v_2(X)\}$"

    if key == "prod":
        def func(X):
            X = np.asarray(X, dtype=float)
            return float(np.prod(X)) if X.ndim == 1 else np.prod(X, axis=1)
        return func, r"$\prod_k X_k$"

    if key == "sin_prod":
        def func(X):
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                return float(np.sin(np.sum(X)) + np.prod(X))
            return np.sin(np.sum(X, axis=1)) + np.prod(X, axis=1)
        return func, r"$\sin(\sum X_k)+\prod X_k$"

    raise ValueError(
        f"unknown nonlinear kind: {kind}. "
        "Use one of: original, sinc_sum, sinc_mean, sinc_norm, min, max, "
        "range, minmax_sum, abs_sum, relu_sum, prod, sin_prod, "
        "pairwise, local_peak, tanh_interaction, mixed_nonlinear, "
        "min_two_functions, arrival_time, arrival_winner."
    )


def default_bins_for_named_nonlinear(kind: str, d: int = 8, grid_min: float = -1.0, grid_max: float = 1.0, num_bins: int = 41):
    """名前付き非線形関数に対する見やすい初期 bin を返す。"""
    key = str(kind).lower().replace("-", "_")
    if key in {"min", "minimum", "max", "maximum", "sinc_mean"}:
        return np.linspace(grid_min - 0.05, grid_max + 0.05, int(num_bins) + 1)
    if key in {"range", "max_minus_min"}:
        return np.linspace(-0.05, grid_max - grid_min + 0.05, int(num_bins) + 1)
    if key in {"minmax_sum", "min_plus_max"}:
        return np.linspace(2 * grid_min - 0.05, 2 * grid_max + 0.05, int(num_bins) + 1)
    if key in {"abs_sum", "relu_sum", "positive_part_sum"}:
        m = max(abs(grid_min), abs(grid_max)) * d
        return np.linspace(-0.05, m + 0.05, int(num_bins) + 1)
    if key in {"min_two_functions", "min_of_two", "two_function_min", "min_f1_f2"}:
        return np.linspace(-2.5, 1.5, int(num_bins) + 1)
    if key in {"arrival_time", "arrival_speed", "time_to_arrival", "earliest_arrival"}:
        return np.linspace(0.35, 3.6, int(num_bins) + 1)
    if key in {"arrival_winner", "arrival_indicator", "first_arrival"}:
        return np.linspace(-0.05, 1.05, int(num_bins) + 1)
    if key in {"prod"}:
        return np.linspace(-1.05, 1.05, int(num_bins) + 1)
    if key in {"sinc", "sinc_sum", "sinx_over_x", "sin_x_over_x", "sinc_norm"}:
        return np.linspace(-0.30, 1.05, int(num_bins) + 1)
    if key in {"local_peak", "peak", "gaussian_peak", "localized_peak"}:
        return np.linspace(-0.15, 1.15, int(num_bins) + 1)
    if key in {"tanh_interaction", "tanh_pairwise"}:
        return np.linspace(-1.05, 1.05, int(num_bins) + 1)
    if key in {"pairwise", "pairwise_interaction", "sin_pairwise"}:
        # d=8, X in [-1,1] ならおよそ [-2.5, 2.5] 程度を想定
        return np.linspace(-2.5, 2.5, int(num_bins) + 1)
    if key in {"mixed_nonlinear", "mixed", "sin_cos_pairwise"}:
        # d=8, X in [-1,1] ならおよそ [-2.5, 2.5] 程度を想定
        return np.linspace(-2.5, 2.5, int(num_bins) + 1)
    if key in {"original", "sin_sum_plus_prod", "default", "sin_prod"}:
        return np.linspace(-1.5, 1.5, int(num_bins) + 1)
    return np.linspace(-1.5, 1.5, int(num_bins) + 1)


def run_named_nonlinear_once_cross_example(
    kind: str = "sinc_sum",
    d: int = 8,
    n: int = 9,
    grid_min: float = -1.0,
    grid_max: float = 1.0,
    eps: float = 1e-8,
    max_rank: int = 30,
    sweeps: int = 6,
    init_rank: int = 5,
    max_states: int = 100_000_000,
    exact_max_states: int = 100_000_000,
    exact_chunk_size: int = 200_000,
    mc_small: int = 1_000,
    mc_large: int = 100_000,
    seed: int = 10,
    bins: Optional[np.ndarray] = None,
    num_bins: int = 41,
    save_path: Optional[str] = None,
    make_cdf_quantile: bool = False,
    cdf_save_path: Optional[str] = None,
    quantile_save_path: Optional[str] = None,
    cdf_grid_size: int = 500,
    quantile_grid_size: int = 201,
    show: bool = True,
):
    """
    任意の名前付き非線形関数を one-cross 方式で試すための共通実験関数。

    例:
        run_named_nonlinear_once_cross_example(kind="sinc_sum")
        run_named_nonlinear_once_cross_example(kind="min")
        run_named_nonlinear_once_cross_example(kind="max")
        run_named_nonlinear_once_cross_example(kind="range")

    注意:
        min/max/range は非滑らかなので，sinc 系より TT-rank が上がりやすいです。
        合わない場合は max_rank と sweeps を上げてください。
    """
    func, title_func = make_named_nonlinear_function(kind)
    key = str(kind).lower().replace("-", "_")

    values_list = [np.linspace(grid_min, grid_max, n) for _ in range(d)]
    prob_list = [np.ones(n, dtype=float) / n for _ in range(d)]
    dist = TTTTR(values_list, prob_list)

    if bins is None:
        bins = default_bins_for_named_nonlinear(kind, d=d, grid_min=grid_min, grid_max=grid_max, num_bins=num_bins)
    bins = np.asarray(bins, dtype=float)

    if save_path is None:
        save_path = f"tt_dmrg_cross_{key}_histogram.png"
    if cdf_save_path is None:
        cdf_save_path = _derive_save_path(save_path, "cdf")
    if quantile_save_path is None:
        quantile_save_path = _derive_save_path(save_path, "quantile")

    print(f"===== nonlinear kind: {kind} =====")
    print(f"function: {title_func}")
    print("===== TT-DMRG-cross is executed only once for value tensor G =====")
    t0 = time.perf_counter()
    value_tt, value_info = dist.value_tt(
        func,
        eps=eps,
        max_rank=max_rank,
        sweeps=sweeps,
        init_rank=init_rank,
        seed=seed,
        verbose=True,
        include_extremes=True,
    )
    t_cross = time.perf_counter() - t0

    print("===== collect G_TT(i) into bins by enumeration =====")
    probs_tt, collect_info = histogram_from_value_tt_by_enumeration(
        value_tt=value_tt,
        mass_tt=dist.mass_tt,
        bins=bins,
        max_states=max_states,
    )

    t_mc_small0 = time.perf_counter()
    samples_small = monte_carlo_samples(values_list, prob_list, func, num_samples=mc_small, seed=seed + 1)
    probs_mc_small = histogram_probabilities(samples_small, bins)
    t_mc_small = time.perf_counter() - t_mc_small0
    t_mc_large0 = time.perf_counter()
    samples_large = monte_carlo_samples(values_list, prob_list, func, num_samples=mc_large, seed=seed + 2)
    probs_mc_large = histogram_probabilities(samples_large, bins)
    t_mc_large = time.perf_counter() - t_mc_large0

    print("===== compute ground truth histogram by full enumeration =====")
    exact = exact_histogram_small(
        values_list,
        prob_list,
        func,
        bins,
        max_states=exact_max_states,
        chunk_size=exact_chunk_size,
        normalize=True,
        verbose=True,
    )

    print("\n===== summary =====")
    print(f"kind                       : {kind}")
    print(f"dimension d                : {d}")
    print(f"mode size n                : {n}")
    print(f"full tensor size           : {n ** d:,}")
    print(f"value TT ranks             : {value_tt.ranks}")
    print(f"TT-DMRG-cross evaluations  : {value_info['num_evals']:,}")
    print(f"TT-DMRG-cross time         : {t_cross:.6f} s")
    print(f"bin collection states      : {collect_info['processed_states']:,}")
    print(f"bin collection time        : {collect_info['time_sec']:.6f} s")
    print(f"MC small time              : {t_mc_small:.6f} s")
    print(f"MC large time              : {t_mc_large:.6f} s")
    if exact is not None:
        print(f"ground truth states        : {exact[3]:,}")
        l1 = float(np.sum(np.abs(_normalize_hist(probs_tt) - _normalize_hist(exact[0]))))
        linf = float(np.max(np.abs(_normalize_hist(probs_tt) - _normalize_hist(exact[0]))))
        print(f"L1 error vs GT histogram   : {l1:.3e}")
        print(f"Linf error vs GT histogram : {linf:.3e}")

    plot_distribution_comparison(
        bins=bins,
        probs_tt=probs_tt,
        probs_mc_small=probs_mc_small,
        probs_mc_large=probs_mc_large,
        save_path=save_path,
        exact=exact,
        title=f"Nonlinear distribution: {kind}, d={d}, n={n}",
        tt_label="TT-TTR",
        mc_small_label=f"MC {mc_small:,}",
        mc_large_label=f"MC {mc_large:,}",
        xlabel="value",
        ylabel="Probability",
        show=show,
    )

    cdf_quantile = None
    if make_cdf_quantile:
        cdf_quantile = make_cdf_and_quantile_plots_from_results(
            value_tt=value_tt,
            mass_tt=dist.mass_tt,
            values_list=values_list,
            prob_list=prob_list,
            func=func,
            samples_small=samples_small,
            samples_large=samples_large,
            z_min=float(bins[0]),
            z_max=float(bins[-1]),
            cdf_save_path=cdf_save_path,
            quantile_save_path=quantile_save_path,
            cdf_grid_size=cdf_grid_size,
            quantile_grid_size=quantile_grid_size,
            max_states=max_states,
            exact_max_states=exact_max_states,
            chunk_size=exact_chunk_size,
            title_prefix=f"Nonlinear {kind}",
            xlabel="value",
            show=show,
            verbose=True,
        )
        if "w1_tt_gt" in cdf_quantile:
            print("\n===== CDF metrics =====")
            print(f"W1 approx TT vs GT : {cdf_quantile['w1_tt_gt']:.6e}")
            print(f"KS max |F_TT-F_GT| : {cdf_quantile['ks_tt_gt']:.6e}")

    return {
        "kind": kind,
        "bins": bins,
        "probs_tt": probs_tt,
        "probs_mc_small": probs_mc_small,
        "probs_mc_large": probs_mc_large,
        "exact": exact,
        "value_tt": value_tt,
        "value_info": value_info,
        "collect_info": collect_info,
        "mc_small_time": t_mc_small,
        "mc_large_time": t_mc_large,
        "samples_small": samples_small,
        "samples_large": samples_large,
        "cdf_quantile": cdf_quantile,
        "func": func,
        "title_func": title_func,
    }


def run_named_discrete_distribution_example(**kwargs):
    """
    離散確率分布だけを描くための別名です。
    CDF / quantile は作りません。
    
    例:
        run_named_discrete_distribution_example(kind="sinc_sum")
        run_named_discrete_distribution_example(kind="min")
    """
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(**kwargs)


def run_sinc_sum_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="sinc_sum", **kwargs)


def run_min_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="min", **kwargs)


def run_max_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="max", **kwargs)


def run_range_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="range", **kwargs)


def run_pairwise_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="pairwise", **kwargs)


def run_local_peak_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="local_peak", **kwargs)


def run_tanh_interaction_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="tanh_interaction", **kwargs)


def run_mixed_nonlinear_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="mixed_nonlinear", **kwargs)


def run_min_two_functions_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="min_two_functions", **kwargs)


def run_arrival_time_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="arrival_time", **kwargs)


def run_arrival_winner_example(**kwargs):
    kwargs["make_cdf_quantile"] = False
    return run_named_nonlinear_once_cross_example(kind="arrival_winner", **kwargs)
