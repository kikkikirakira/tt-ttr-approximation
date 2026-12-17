from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Sparse TT-TTR 基本データ構造
# ============================================================

@dataclass(frozen=True)
class SparseTerm:
    """
    sparse TT core の 1 つの非ゼロ項を表す。

    各 core slice G_i の成分を

        G_i[row, col] = coeff * support[i] ** power

    として保持する。

    例：
        1       -> power=0, coeff=1
        7*s_i   -> power=1, coeff=7
        3*s_i^2 -> power=2, coeff=3
    """
    row: int
    col: int
    power: int
    coeff: float


@dataclass
class DistributionRegistry:
    """
    同じ support, mass を重複保存しないためのレジストリ。

    また，

        Cache[dist_id, alpha] = sum_i support[i]^alpha * mass[i]

    をキャッシュする。
    """
    supports: List[np.ndarray] = field(default_factory=list)
    masses: List[np.ndarray] = field(default_factory=list)
    key_to_id: Dict[str, int] = field(default_factory=dict)
    moment_cache: Dict[Tuple[int, int], float] = field(default_factory=dict)

    @staticmethod
    def _key(support: np.ndarray, mass: np.ndarray) -> str:
        s = np.ascontiguousarray(support, dtype=np.float64)
        m = np.ascontiguousarray(mass, dtype=np.float64)

        h = hashlib.blake2b(digest_size=16)
        h.update(str(s.shape).encode())
        h.update(str(m.shape).encode())
        h.update(s.tobytes())
        h.update(m.tobytes())
        return h.hexdigest()

    def register(self, support: np.ndarray, mass: np.ndarray) -> int:
        s = np.asarray(support, dtype=float)
        m = np.asarray(mass, dtype=float)

        if s.ndim != 1 or m.ndim != 1:
            raise ValueError("support と mass は 1次元配列にしてください。")
        if len(s) != len(m):
            raise ValueError("support と mass の長さが一致していません。")
        if np.any(m < 0):
            raise ValueError("mass に負の値があります。")

        key = self._key(s, m)

        if key in self.key_to_id:
            return self.key_to_id[key]

        dist_id = len(self.supports)
        self.supports.append(s.copy())
        self.masses.append(m.copy())
        self.key_to_id[key] = dist_id

        return dist_id

    def moment(self, dist_id: int, power: int) -> float:
        """
        sum_i support[i]^power * mass[i] を返す。

        power=0 のときは mass の総和になる。
        正規化された確率分布なら 1。
        """
        if power < 0:
            raise ValueError("power は 0 以上にしてください。")

        key = (dist_id, power)

        if key not in self.moment_cache:
            s = self.supports[dist_id]
            m = self.masses[dist_id]
            self.moment_cache[key] = float(np.sum((s ** power) * m))

        return self.moment_cache[key]

    @property
    def storage_size_values(self) -> int:
        """
        support と mass の実数値としての保存数。
        同じ分布は 1 回しか保存しない。
        """
        return sum(s.size + m.size for s, m in zip(self.supports, self.masses))


@dataclass
class SparsePolyCore:
    """
    TT core G^(k) を sparse polynomial entries として保存する。

    dense なら shape = (left_rank, n, right_rank) だが，
    ここでは n 個分の zero/one を並べて保存しない。

    各非ゼロ成分だけを SparseTerm として保存する。
    """
    left_rank: int
    right_rank: int
    dist_id: int
    terms: List[SparseTerm]

    @property
    def nnz(self) -> int:
        return len(self.terms)


@dataclass
class SparseTTTTR:
    """
    Sparse TT-TTR representation.

    support_cores:
        support tensor S の sparse TT core

    registry:
        support vector と mass vector の共有保存

    op_type:
        ADD, MULT, MIXED の履歴管理用。
        今回のサイコロ和では ADD。
    """
    support_cores: List[SparsePolyCore]
    registry: DistributionRegistry
    op_type: str = "ADD"

    @property
    def d(self) -> int:
        return len(self.support_cores)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(
            len(self.registry.supports[core.dist_id])
            for core in self.support_cores
        )

    @property
    def support_ranks(self) -> List[int]:
        return [self.support_cores[0].left_rank] + [
            core.right_rank for core in self.support_cores
        ]

    @property
    def sparse_terms(self) -> int:
        return sum(core.nnz for core in self.support_cores)

    @property
    def storage_report(self) -> Dict[str, int]:
        """
        Python オブジェクトの実メモリ量ではなく，
        論文の考え方に近い保存量の目安。

        SparseTerm は (row, col, power, coeff) の 4 個で数える。
        """
        cache_entries = len(self.registry.moment_cache)

        return {
            "unique_support_mass_values": self.registry.storage_size_values,
            "sparse_core_terms": self.sparse_terms,
            "cache_entries": cache_entries,
            "total_logical_entries": (
                self.registry.storage_size_values
                + 4 * self.sparse_terms
                + cache_entries
            ),
        }


# ============================================================
# Sparse TT-TTR 構成
# ============================================================

def _combine_terms(terms: List[SparseTerm], tol: float = 0.0) -> List[SparseTerm]:
    """
    同じ (row, col, power) の項をまとめる。
    Hadamard 積後の項数増加を少し抑えるために使う。
    """
    acc: Dict[Tuple[int, int, int], float] = {}

    for t in terms:
        key = (t.row, t.col, t.power)
        acc[key] = acc.get(key, 0.0) + float(t.coeff)

    out: List[SparseTerm] = []

    for (row, col, power), coeff in acc.items():
        if abs(coeff) > tol:
            out.append(
                SparseTerm(
                    row=row,
                    col=col,
                    power=power,
                    coeff=coeff,
                )
            )

    return out


def make_sparse_ttttr_sum(
    supports: List[np.ndarray],
    masses: List[np.ndarray],
    coeffs: List[float] | None = None,
) -> SparseTTTTR:
    """
    Sparse TT-TTR で

        Y = coeffs[0] X1 + ... + coeffs[d-1] Xd

    を作る。

    dense TT なら，加算 support core は

        first  : [c1*x1, 1]
        middle : [[1, 0],
                  [ck*xk, 1]]
        last   : [[1],
                  [cd*xd]]

    となる。

    sparse 版では，0 は保存しない。
    また，1 も support の長さ n 個に展開せず，
    power=0 の項として保持する。
    """
    d = len(supports)

    if coeffs is None:
        coeffs = [1.0] * d

    if len(masses) != d:
        raise ValueError("supports と masses の長さが一致していません。")
    if len(coeffs) != d:
        raise ValueError("supports と coeffs の長さが一致していません。")
    if d < 1:
        raise ValueError("少なくとも 1 次元必要です。")

    registry = DistributionRegistry()

    dist_ids = [
        registry.register(supports[k], masses[k])
        for k in range(d)
    ]

    cores: List[SparsePolyCore] = []

    if d == 1:
        # G_i = [c1 * s_i]
        cores.append(
            SparsePolyCore(
                left_rank=1,
                right_rank=1,
                dist_id=dist_ids[0],
                terms=[
                    SparseTerm(
                        row=0,
                        col=0,
                        power=1,
                        coeff=float(coeffs[0]),
                    ),
                ],
            )
        )

    else:
        # first core: [c1*x1, 1]
        cores.append(
            SparsePolyCore(
                left_rank=1,
                right_rank=2,
                dist_id=dist_ids[0],
                terms=[
                    SparseTerm(
                        row=0,
                        col=0,
                        power=1,
                        coeff=float(coeffs[0]),
                    ),
                    SparseTerm(
                        row=0,
                        col=1,
                        power=0,
                        coeff=1.0,
                    ),
                ],
            )
        )

        # middle cores: [[1, 0], [ck*xk, 1]]
        for k in range(1, d - 1):
            cores.append(
                SparsePolyCore(
                    left_rank=2,
                    right_rank=2,
                    dist_id=dist_ids[k],
                    terms=[
                        SparseTerm(
                            row=0,
                            col=0,
                            power=0,
                            coeff=1.0,
                        ),
                        SparseTerm(
                            row=1,
                            col=0,
                            power=1,
                            coeff=float(coeffs[k]),
                        ),
                        SparseTerm(
                            row=1,
                            col=1,
                            power=0,
                            coeff=1.0,
                        ),
                    ],
                )
            )

        # last core: [[1], [cd*xd]]
        cores.append(
            SparsePolyCore(
                left_rank=2,
                right_rank=1,
                dist_id=dist_ids[-1],
                terms=[
                    SparseTerm(
                        row=0,
                        col=0,
                        power=0,
                        coeff=1.0,
                    ),
                    SparseTerm(
                        row=1,
                        col=0,
                        power=1,
                        coeff=float(coeffs[-1]),
                    ),
                ],
            )
        )

    return SparseTTTTR(
        support_cores=cores,
        registry=registry,
        op_type="ADD",
    )


# ============================================================
# Sparse TT 演算
# ============================================================

def sparse_core_hadamard(A: SparsePolyCore, B: SparsePolyCore) -> SparsePolyCore:
    """
    sparse core 同士の Hadamard 積。

    dense 版の

        G[:, i, :] = kron(GA[:, i, :], GB[:, i, :])

    を，非ゼロ項だけで行う。

    support は同じ次元の同じ support vector を参照している必要がある。
    """
    if A.dist_id != B.dist_id:
        raise ValueError("Hadamard 積する core の dist_id が一致していません。")

    new_left = A.left_rank * B.left_rank
    new_right = A.right_rank * B.right_rank

    terms: List[SparseTerm] = []

    for ta in A.terms:
        for tb in B.terms:
            row = ta.row * B.left_rank + tb.row
            col = ta.col * B.right_rank + tb.col
            power = ta.power + tb.power
            coeff = ta.coeff * tb.coeff

            terms.append(
                SparseTerm(
                    row=row,
                    col=col,
                    power=power,
                    coeff=coeff,
                )
            )

    return SparsePolyCore(
        left_rank=new_left,
        right_rank=new_right,
        dist_id=A.dist_id,
        terms=_combine_terms(terms),
    )


def sparse_tt_hadamard(
    A: List[SparsePolyCore],
    B: List[SparsePolyCore],
) -> List[SparsePolyCore]:
    """
    TT 全体の Hadamard 積。
    """
    if len(A) != len(B):
        raise ValueError("TT の次元数が一致していません。")

    return [
        sparse_core_hadamard(GA, GB)
        for GA, GB in zip(A, B)
    ]


def contract_sparse_core_with_mass(
    core: SparsePolyCore,
    registry: DistributionRegistry,
) -> np.ndarray:
    """
    1つの sparse core に対して

        Gbar = sum_i G_i * mass[i]

    を計算する。

    各 sparse term は

        coeff * support[i]^power

    なので，

        sum_i coeff * support[i]^power * mass[i]
        = coeff * Cache[dist_id, power]

    で求まる。
    """
    Gbar = np.zeros((core.left_rank, core.right_rank), dtype=float)

    for t in core.terms:
        Gbar[t.row, t.col] += (
            t.coeff * registry.moment(core.dist_id, t.power)
        )

    return Gbar


def sparse_inner_with_mass(
    support_cores: List[SparsePolyCore],
    registry: DistributionRegistry,
) -> float:
    """
    <S_like, M> を計算する。

    M は独立性により rank 1 の mass tensor なので，
    各 support core を mass で contraction してから，
    行列積を取ればよい。
    """
    env = np.array([[1.0]], dtype=float)

    for core in support_cores:
        Gbar = contract_sparse_core_with_mass(core, registry)
        env = env @ Gbar

    return float(env[0, 0])


# ============================================================
# Sparse TT-TTR のモーメント計算
# ============================================================

def sparse_ttttr_moment(rv: SparseTTTTR, k: int) -> float:
    """
    TT-TTR で

        E[Y^k] = <S^k, M> / <1, M>

    を計算する。

    S^k は Hadamard power で作るが，
    dense tensor は作らず sparse terms のまま扱う。
    """
    if k < 0:
        raise ValueError("k は 0 以上にしてください。")

    denominator = 1.0
    for core in rv.support_cores:
        denominator *= rv.registry.moment(core.dist_id, 0)

    if denominator == 0:
        raise ZeroDivisionError("mass の総和が 0 です。")

    if k == 0:
        return 1.0

    S_power = rv.support_cores

    for _ in range(k - 1):
        S_power = sparse_tt_hadamard(S_power, rv.support_cores)

    numerator = sparse_inner_with_mass(S_power, rv.registry)

    return numerator / denominator


def sparse_ttttr_mean_std(rv: SparseTTTTR) -> Tuple[float, float]:
    """
    平均と標準偏差を計算する。
    """
    mu = sparse_ttttr_moment(rv, 1)
    second = sparse_ttttr_moment(rv, 2)
    var = second - mu * mu

    return mu, float(np.sqrt(max(var, 0.0)))


# ============================================================
# 可視化用：全 index 列挙
# ============================================================

def enumerate_all_indices(shape: Tuple[int, ...], chunk_size: int = 200_000):
    """
    全 multi-index を chunk ごとに列挙する。

    例：
        shape=(6,6,6) なら 216 個の index を返す。

    注意：
        高次元では指数爆発する。
    """
    total = math.prod(map(int, shape))

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        flat = np.arange(start, end, dtype=np.int64)
        multi = np.array(np.unravel_index(flat, shape)).T
        yield multi


def sparse_tt_eval_many(
    support_cores: List[SparsePolyCore],
    registry: DistributionRegistry,
    indices: np.ndarray,
    batch_size: int = 100_000,
) -> np.ndarray:
    """
    sparse support TT を多点評価する。

    storage は sparse だが，histogram 描画で support 値を取り出すために使う。
    """
    indices = np.asarray(indices, dtype=np.int64)

    if indices.ndim != 2:
        raise ValueError("indices は shape=(num_points, d) にしてください。")

    num_points, d = indices.shape

    if d != len(support_cores):
        raise ValueError("indices の次元数と TT の次元数が一致していません。")

    out = np.empty(num_points, dtype=float)

    for start in range(0, num_points, batch_size):
        end = min(start + batch_size, num_points)
        idx = indices[start:end]
        b = end - start

        v = np.ones((b, 1), dtype=float)

        for k, core in enumerate(support_cores):
            s_all = registry.supports[core.dist_id]
            s = s_all[idx[:, k]]

            new_v = np.zeros((b, core.right_rank), dtype=float)

            for t in core.terms:
                if t.power == 0:
                    vals = t.coeff
                else:
                    vals = t.coeff * (s ** t.power)

                new_v[:, t.col] += v[:, t.row] * vals

            v = new_v

        out[start:end] = v[:, 0]

    return out


def sparse_mass_eval_many(
    rv: SparseTTTTR,
    indices: np.ndarray,
    batch_size: int = 100_000,
) -> np.ndarray:
    """
    mass tensor

        M[i1,...,id] = m1[i1] * ... * md[id]

    を評価する。

    mass core は rank 1 なので，積だけでよい。
    """
    indices = np.asarray(indices, dtype=np.int64)

    if indices.ndim != 2:
        raise ValueError("indices は shape=(num_points, d) にしてください。")

    num_points, d = indices.shape

    if d != rv.d:
        raise ValueError("indices の次元数と TT-TTR の次元数が一致していません。")

    out = np.empty(num_points, dtype=float)

    for start in range(0, num_points, batch_size):
        end = min(start + batch_size, num_points)
        idx = indices[start:end]
        b = end - start

        vals = np.ones(b, dtype=float)

        for k, core in enumerate(rv.support_cores):
            m_all = rv.registry.masses[core.dist_id]
            vals *= m_all[idx[:, k]]

        out[start:end] = vals

    return out


def sparse_ttttr_histogram_by_enumeration(
    rv: SparseTTTTR,
    bins: np.ndarray,
    chunk_size: int = 200_000,
    max_total_indices: int = 1_000_000_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    論文図のように，
    support 点と mass を bin に入れてヒストグラムを作る。

    注意：
        この可視化方法は全 tensor index を列挙する。
        ただし，TT core 自体は dense np.zeros ではなく sparse 表現。
    """
    shape = rv.shape
    total = math.prod(map(int, shape))

    if total > max_total_indices:
        raise RuntimeError(
            f"tensor index が多すぎます: {total:,} 個。\n"
            f"この関数は可視化のために全indexを列挙します。\n"
            f"hist_method='dp' を使うか，num_dice を小さくしてください。"
        )

    weighted_counts = np.zeros(len(bins) - 1, dtype=float)

    for idx in enumerate_all_indices(shape, chunk_size=chunk_size):
        support_values = sparse_tt_eval_many(
            rv.support_cores,
            rv.registry,
            idx,
            batch_size=chunk_size,
        )

        mass_values = sparse_mass_eval_many(
            rv,
            idx,
            batch_size=chunk_size,
        )

        counts, _ = np.histogram(
            support_values,
            bins=bins,
            weights=mass_values,
        )

        weighted_counts += counts

    widths = np.diff(bins)
    density = weighted_counts / widths

    total_mass = np.sum(weighted_counts)
    if total_mass > 0:
        density = density / total_mass

    return density, bins


# ============================================================
# 可視化用：加算専用 DP
# ============================================================

def sum_distribution_dp(
    supports: List[np.ndarray],
    masses: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加算

        Y = X1 + ... + Xd

    専用の DP により，分布を正確に作る。

    全 tensor index は列挙しない。
    サイコロ和のように，取りうる和の種類数が少ない場合に有効。
    """
    values = np.array([0.0], dtype=float)
    probs = np.array([1.0], dtype=float)

    for s, m in zip(supports, masses):
        new: Dict[float, float] = {}

        for old_v, old_p in zip(values, probs):
            for x, p in zip(s, m):
                v = float(old_v + x)
                new[v] = new.get(v, 0.0) + float(old_p * p)

        values = np.array(sorted(new.keys()), dtype=float)
        probs = np.array([new[v] for v in values], dtype=float)

    total = probs.sum()
    if total > 0:
        probs = probs / total

    return values, probs


def histogram_from_values_probs(
    values: np.ndarray,
    probs: np.ndarray,
    bins: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    1次元の値と確率から，指定 bins の density を作る。
    """
    weighted_counts, _ = np.histogram(values, bins=bins, weights=probs)
    widths = np.diff(bins)
    density = weighted_counts / widths

    total_mass = weighted_counts.sum()
    if total_mass > 0:
        density = density / total_mass

    return density, bins


# ============================================================
# 比較用：厳密分布と Monte Carlo
# ============================================================

def exact_dice_sum_distribution(
    num_dice: int,
    one_die_mass: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    偏り付きサイコロ和の厳密分布。
    これは TT-TTR ではなく，1次元畳み込みで作る Ground Truth。
    """
    dist = np.array([1.0], dtype=float)

    one_die = np.asarray(one_die_mass, dtype=float)
    one_die = one_die / one_die.sum()

    for _ in range(num_dice):
        dist = np.convolve(dist, one_die)

    xs = np.arange(num_dice, 6 * num_dice + 1, dtype=float)

    return xs, dist


def monte_carlo_dice_sum(
    num_dice: int,
    num_samples: int,
    seed: int,
    one_die_mass: np.ndarray,
) -> np.ndarray:
    """
    偏り付きサイコロの Monte Carlo。
    """
    rng = np.random.default_rng(seed)

    support = np.arange(1, 7)
    prob = np.asarray(one_die_mass, dtype=float)
    prob = prob / prob.sum()

    return rng.choice(
        support,
        size=(num_samples, num_dice),
        replace=True,
        p=prob,
    ).sum(axis=1)


def mean_std_from_distribution(
    xs: np.ndarray,
    ps: np.ndarray,
) -> Tuple[float, float]:
    mu = float(np.sum(xs * ps))
    var = float(np.sum((xs - mu) ** 2 * ps))

    return mu, float(np.sqrt(max(var, 0.0)))


# ============================================================
# 描画
# ============================================================

def plot_sparse_ttttr_dice(
    num_dice: int = 8,
    mc_small: int = 1_000,
    mc_large: int = 100_000,
    save_path: str = "sparse_ttttr_dice.png",
    hist_method: str = "dp",
):
    """
    Sparse TT-TTR でサイコロ和を構成し，分布を描画する。

    hist_method:
        "dp"
            加算専用 DP でヒストグラムを作る。
            全 tensor index を列挙しない。

        "enumeration"
            論文の可視化脚注に近い方法。
            support 点と mass を全 tensor index から評価して binning する。
            ただし TT core は sparse 表現で保持する。
    """
    if hist_method not in {"dp", "enumeration"}:
        raise ValueError("hist_method は 'dp' または 'enumeration' にしてください。")

    # ------------------------------------------------------------
    # 入力分布：公平なサイコロ
    # ------------------------------------------------------------
    one_die_support = np.arange(1, 7, dtype=float)

    # 偏り付きサイコロの確率
    # 小さい目が出やすい例
    # 合計は 1.0
    # one_die_mass = np.array(
    #     [
    #         0.30,
    #         0.25,
    #         0.20,
    #         0.12,
    #         0.08,
    #         0.05,
    #     ],
    #     dtype=float,
    # )

    one_die_mass = np.array(
        [
            1/6,
            1/6,
            1/6,
            1/6,
            1/6,
            1/6,
        ],
        dtype=float,
    )

    # 念のため正規化
    one_die_mass = one_die_mass / one_die_mass.sum()

    print("===== biased die distribution =====")
    print(f"support    : {one_die_support}")
    print(f"mass       : {one_die_mass}")
    print(f"mass sum   : {one_die_mass.sum():.12f}")
    print(f"die mean   : {np.sum(one_die_support * one_die_mass):.12f}")
    print()

    supports = [one_die_support.copy() for _ in range(num_dice)]
    masses = [one_die_mass.copy() for _ in range(num_dice)]

    # ------------------------------------------------------------
    # Sparse TT-TTR で Y = X1 + ... + Xd を構成
    # ------------------------------------------------------------
    t0 = time.perf_counter()
    rv = make_sparse_ttttr_sum(supports, masses)
    t_ttttr_build = time.perf_counter() - t0

    print("===== Sparse TT-TTR information =====")
    print(f"num_dice d              : {num_dice}")
    print(f"full tensor indices 6^d : {6 ** num_dice:,}")
    print(f"support sparse TT ranks : {rv.support_ranks}")
    print(f"op_type                 : {rv.op_type}")
    print(f"unique distributions    : {len(rv.registry.supports)}")
    print(f"sparse core terms       : {rv.sparse_terms}")
    print(f"storage report          : {rv.storage_report}")
    print()

    # ------------------------------------------------------------
    # Ground Truth
    # ------------------------------------------------------------
    xs_gt, p_gt = exact_dice_sum_distribution(num_dice, one_die_mass)
    mu_gt, sigma_gt = mean_std_from_distribution(xs_gt, p_gt)

    # サイコロ和は整数なので幅1のbins
    bins = np.arange(num_dice - 0.5, 6 * num_dice + 1.5, 1.0)
    centers = 0.5 * (bins[:-1] + bins[1:])

    # ------------------------------------------------------------
    # Sparse TT-TTR のヒストグラム
    # ------------------------------------------------------------
    t0 = time.perf_counter()

    if hist_method == "enumeration":
        density_tt, edges = sparse_ttttr_histogram_by_enumeration(
            rv,
            bins=bins,
            chunk_size=200_000,
            # max_total_indices=5_000_000,
        )
        hist_label = "Sparse TT-TTR: support and mass"

    else:
        # 加算専用。全 tensor index を列挙しない。
        values_tt, probs_tt = sum_distribution_dp(supports, masses)
        density_tt, edges = histogram_from_values_probs(values_tt, probs_tt, bins)
        hist_label = "Sparse TT-TTR: additive DP binning"

    t_ttttr_hist = time.perf_counter() - t0

    # モーメントは sparse core + cached contraction で計算する。
    t0 = time.perf_counter()
    mu_tt, sigma_tt = sparse_ttttr_mean_std(rv)
    t_ttttr_moment = time.perf_counter() - t0

    print("===== Sparse TT-TTR moment cache =====")
    print(f"cached entries after mean/std : {len(rv.registry.moment_cache)}")
    print(f"storage report after cache    : {rv.storage_report}")
    print()

    # ------------------------------------------------------------
    # Monte Carlo
    # ------------------------------------------------------------
    t0 = time.perf_counter()
    samples_small = monte_carlo_dice_sum(
        num_dice,
        mc_small,
        seed=1,
        one_die_mass=one_die_mass,
    )
    t_mc_small_sample = time.perf_counter() - t0

    t0 = time.perf_counter()
    samples_large = monte_carlo_dice_sum(
        num_dice,
        mc_large,
        seed=2,
        one_die_mass=one_die_mass,
    )
    t_mc_large_sample = time.perf_counter() - t0

    t0 = time.perf_counter()
    mu_mc_small = float(np.mean(samples_small))
    sigma_mc_small = float(np.std(samples_small))
    t_mc_small_stat = time.perf_counter() - t0

    t0 = time.perf_counter()
    mu_mc_large = float(np.mean(samples_large))
    sigma_mc_large = float(np.std(samples_large))
    t_mc_large_stat = time.perf_counter() - t0

    # ------------------------------------------------------------
    # 精度確認
    # ------------------------------------------------------------
    max_prob_error = float(np.max(np.abs(density_tt - p_gt)))

    print("===== accuracy check =====")
    print(f"GT mean                : {mu_gt:.12f}")
    print(f"Sparse TT-TTR mean     : {mu_tt:.12f}")
    print(f"GT std                 : {sigma_gt:.12f}")
    print(f"Sparse TT-TTR std      : {sigma_tt:.12f}")
    print(f"max probability error  : {max_prob_error:.3e}")
    print(f"hist_method            : {hist_method}")
    print()

    print("===== computation time =====")
    print(f"TT-TTR build time        : {t_ttttr_build:.6f} s")
    print(f"TT-TTR histogram time    : {t_ttttr_hist:.6f} s")
    print(f"TT-TTR moment time       : {t_ttttr_moment:.6f} s")
    print(f"TT-TTR total time        : {t_ttttr_build + t_ttttr_hist + t_ttttr_moment:.6f} s")
    print()
    print(f"MC small sample time     : {t_mc_small_sample:.6f} s")
    print(f"MC small stat time       : {t_mc_small_stat:.6f} s")
    print(f"MC small total time      : {t_mc_small_sample + t_mc_small_stat:.6f} s")
    print()
    print(f"MC large sample time     : {t_mc_large_sample:.6f} s")
    print(f"MC large stat time       : {t_mc_large_stat:.6f} s")
    print(f"MC large total time      : {t_mc_large_sample + t_mc_large_stat:.6f} s")
    print()
    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"Distribution of Sum of {num_dice} Dice", fontsize=14)

    # ============================================================
    # 1. Sparse TT-TTR
    # ============================================================
    ax = axes[0]

    ax.bar(
        centers,
        p_gt,
        width=1.0,
        color="gray",
        alpha=0.35,
        label="Ground Truth",
    )

    ax.stairs(
        density_tt,
        edges,
        color="red",
        linewidth=2.0,
        label="Sparse TT-TTR",
    )

    ax.axvline(
        mu_gt,
        color="black",
        linewidth=2.0,
        label=f"GT μ={mu_gt:.2f}",
    )

    ax.axvline(
        mu_tt,
        color="red",
        linewidth=2.0,
        label=f"TT-TTR μ={mu_tt:.2f}",
    )

    ax.axvline(
        mu_tt - sigma_tt,
        color="red",
        linestyle="--",
        linewidth=1.5,
    )

    ax.axvline(
        mu_tt + sigma_tt,
        color="red",
        linestyle="--",
        linewidth=1.5,
    )

    delta_mu = mu_tt - mu_gt
    sigma_ratio = sigma_tt / sigma_gt

    ax.text(
        0.05,
        0.95,
        f"Δμ = {delta_mu:.3e}\n"
        f"σ_TT-TTR/σ_GT = {sigma_ratio:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=dict(
            facecolor="wheat",
            edgecolor="black",
            alpha=0.75,
            # boxstyle="square,pad=0.05",
        ),
    )

    ax.set_title(hist_label)
    ax.set_xlabel("Sum value")
    ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # ============================================================
    # 2. Monte Carlo small
    # ============================================================
    ax = axes[1]

    ax.bar(
        centers,
        p_gt,
        width=1.0,
        color="gray",
        alpha=0.35,
        label="Ground Truth",
    )

    ax.hist(
        samples_small,
        bins=bins,
        density=True,
        histtype="step",
        color="blue",
        linewidth=2.0,
        label=f"MC {mc_small:,}",
    )

    mu_mc = mu_mc_small
    sigma_mc = sigma_mc_small

    ax.axvline(
        mu_gt,
        color="black",
        linewidth=2.0,
        label=f"GT μ={mu_gt:.2f}",
    )

    ax.axvline(
        mu_mc,
        color="blue",
        linewidth=2.0,
        label=f"MC μ={mu_mc:.2f}",
    )

    ax.axvline(
        mu_mc - sigma_mc,
        color="blue",
        linestyle="--",
        linewidth=1.5,
    )

    ax.axvline(
        mu_mc + sigma_mc,
        color="blue",
        linestyle="--",
        linewidth=1.5,
    )

    delta_mu = mu_mc - mu_gt
    sigma_ratio = sigma_mc / sigma_gt

    ax.text(
        0.05,
        0.95,
        f"Δμ = {delta_mu:.3f}\n"
        f"σ_MC/σ_GT = {sigma_ratio:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=dict(
            facecolor="wheat",
            edgecolor="black",
            alpha=0.75,
            # boxstyle="square,pad=0.05",
        ),
    )

    ax.set_title(f"Monte Carlo: {mc_small:,} samples")
    ax.set_xlabel("Sum value")
    ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # ============================================================
    # 3. Monte Carlo large
    # ============================================================
    ax = axes[2]

    ax.bar(
        centers,
        p_gt,
        width=1.0,
        color="gray",
        alpha=0.35,
        label="Ground Truth",
    )

    ax.hist(
        samples_large,
        bins=bins,
        density=True,
        histtype="step",
        color="blue",
        linewidth=2.0,
        label=f"MC {mc_large:,}",
    )

    mu_mc = mu_mc_large
    sigma_mc = sigma_mc_large

    ax.axvline(
        mu_gt,
        color="black",
        linewidth=2.0,
        label=f"GT μ={mu_gt:.2f}",
    )

    ax.axvline(
        mu_mc,
        color="blue",
        linewidth=2.0,
        label=f"MC μ={mu_mc:.2f}",
    )

    ax.axvline(
        mu_mc - sigma_mc,
        color="blue",
        linestyle="--",
        linewidth=1.5,
    )

    ax.axvline(
        mu_mc + sigma_mc,
        color="blue",
        linestyle="--",
        linewidth=1.5,
    )

    delta_mu = mu_mc - mu_gt
    sigma_ratio = sigma_mc / sigma_gt

    ax.text(
        0.05,
        0.95,
        f"Δμ = {delta_mu:.3f}\n"
        f"σ_MC/σ_GT = {sigma_ratio:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=dict(
            facecolor="wheat",
            edgecolor="black",
            alpha=0.75,
            # boxstyle="square,pad=0.05",
        ),
    )

    ax.set_title(f"Monte Carlo: {mc_large:,} samples")
    ax.set_xlabel("Sum value")
    ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"saved: {save_path}")


# ============================================================
# 実行
# ============================================================
