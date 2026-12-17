# TT-TTR Approximation

A Python research implementation of **approximate TT-TTR for nonlinear functions of discrete random variables**, combining the tensor-train representation of probability distributions with two-site TT-DMRG-cross approximation.

Developed by Kira Imamura as part of a graduate research-laboratory internship.

[日本語の説明](docs/README.ja.md) · [Algorithm and limitations](docs/algorithm.md)

## Research motivation and contribution

### Limitation of conventional TT-TTR

The original TT-TTR approach by Kirsten et al. [1] provides compressed, exact arithmetic for addition, subtraction, and multiplication on discrete probability distributions. However, division, exponentiation, and more general nonlinear transformations need not preserve the compact tensor-train structure used by its arithmetic construction. The authors identify this as an open challenge in [Section 7.1 of the original paper](https://arxiv.org/html/2508.06303v2).

### Extension implemented in this project

This project addresses that limitation by combining TT-TTR with two-site TT-DMRG-cross. Rather than requiring an exact arithmetic-specific construction, it approximates the support (value) tensor of a general nonlinear function directly from selected evaluations on the input grid. For independent inputs, the exact rank-one mass representation is retained.

| Aspect | Conventional TT-TTR [1] | Approximate TT-TTR (this project) |
|---|---|---|
| Operations | Exact addition, subtraction, and multiplication | Approximate evaluation of general nonlinear functions, including functions involving division, trigonometric terms and minima |
| Support tensor | Constructed by arithmetic-specific rules | Approximated with two-site TT-DMRG-cross using selected function evaluations |
| TT ranks | Determined and updated by the arithmetic construction | Adaptively selected through local SVD truncation, subject to a rank cap |
| Mass tensor (independent inputs) | Exact factorized probability masses | Retains the exact rank-one representation |
| Accuracy | Exact for supported arithmetic, within floating-point precision on the discrete input grid | Function-, rank- and tolerance-dependent approximation; validated against direct enumeration |

The main contributions of this project are:

1. **Extension to nonlinear distributional arithmetic:** construct an approximate TT representation of the support tensor for a user-defined multivariate function without having to form the full dense tensor.
2. **Adaptive low-rank approximation:** implement two-site TT-DMRG-cross using SVD, Maxvol pivot selection, bidirectional sweeps and cached black-box evaluations.
3. **Numerical validation:** evaluate output distributions, statistical moments, stored tensor entries and execution time against exact finite-grid enumeration and Monte Carlo.

The project builds on existing TT-TTR and TT-cross algorithms rather than proposing those underlying methods as new. It extends the range of functions handled by the compressed support representation; it does **not** guarantee low rank or accuracy for every nonlinear function, and full-histogram aggregation still requires enumeration in the primary implementation. The exact sparse baseline included in this repository is specifically for weighted sums.

## Overview

For independent discrete inputs $X_1,\ldots,X_d$, this project estimates the output distribution of $Y=g(X_1,\ldots,X_d)$.

- **Support (value) tensor:** approximate the nonlinear function on a discrete grid by TT-DMRG-cross using cached black-box evaluations, two-site SVD, approximate maximum-volume pivot selection, and alternating sweeps.
- **Mass tensor:** represent the joint probability exactly, up to floating-point arithmetic, as a rank-one TT for independent inputs.
- **Distribution:** reuse one approximated value TT to aggregate probability into bins; compare it against exact finite-grid enumeration and Monte Carlo.
- **Moments:** compute the expected value from the inner product of the value and mass TTs without enumerating the joint grid.
- **Baseline:** sparse TT-TTR for weighted sums (exact representation in exact arithmetic), including distribution reuse and cached moments.

## Quick start

Python 3.10 or later, NumPy and Matplotlib.

```bash
git clone https://github.com/kikkikirakira/tt-ttr-approximation.git
cd tt-ttr-approximation
python -m pip install -r requirements.txt
python -m ttttr --kind sinc_sum --d 6 --n 7
```

The benchmark writes a histogram plot, bin probabilities (CSV), and metrics (JSON) in `outputs/`. The default state cap prevents inadvertent large full-grid runs.

Supported benchmark cases:

| Case | Function |
|---|---|
| `sinc_sum` | sinc of the sum (sin(t)/t, with sinc(0)=1) |
| `min` | Minimum of the input variables |
| `pairwise` | Weighted sinusoidal and adjacent pair interactions |
| `local_peak` | Localized peak plus oscillation |
| `mixed_nonlinear` | Mixed sinusoidal, quadratic and adjacent pair terms |
| `arrival_time` | Minimum of two distance/speed ratios (d ≥ 4) |
| `min_two_functions` | Minimum of two nonlinear functions |
| `dice_sum` | Sum of d fair six-sided dice |

Use `python -m ttttr --help` for rank, sweep, seed, sample-count and state-cap options.

## Use as a library

```python
import numpy as np
from ttttr import TTTTR, histogram_from_value_tt_by_enumeration

values = [np.linspace(-1, 1, 7) for _ in range(4)]
masses = [np.ones(7) / 7 for _ in values]
model = TTTTR(values, masses)

def g(x):
    return np.sinc(np.sum(x, axis=-1) / np.pi)

value_tt, info = model.value_tt(g, max_rank=20, sweeps=4, seed=10)
mean = model.expectation_from_value_tt(value_tt)
bins = np.linspace(-0.3, 1.05, 42)
probs, collect = histogram_from_value_tt_by_enumeration(
    value_tt, model.mass_tt, bins, normalize=False
)
print(mean, info["ranks"], probs.sum())
```

Each row of a batch input to `g` is one input combination. Set `normalize=False` to retain absolute bin probabilities, so probability outside the histogram bounds is not silently redistributed.

## Reproduced example

```bash
python -m ttttr --kind sinc_sum --d 6 --n 7 --samples 10000 --output examples
```

Independent uniform inputs on seven equally spaced points in [-1, 1], seed 10, four sweeps, maximum TT rank 20, SVD tolerance 1e-10.

![TT-TTR and Monte Carlo compared with exact enumeration](examples/sinc_sum_d6_n7.png)

| Metric | TT-TTR | Monte Carlo (10,000) | Exact |
|---|---:|---:|---:|
| Mean | 0.683658 | 0.679025 | 0.683658 |
| Standard deviation | 0.324432 | 0.326540 | 0.324432 |
| Histogram L1 error | 4.80e-13 | 2.87e-2 | 0 |
| Unique function-grid evaluations during construction | 19,855 | 10,000 samples* | 117,649 |

*Monte Carlo draws may repeat input combinations; this column is a sample count for MC, not a count of unique combinations.

- TT ranks: (1, 7, 8, 8, 8, 7, 1)
- Stored value + mass TT entries: **1,820**, compared with 235,298 entries for a dense value and mass tensor (~129× fewer entries).
- Construction: 0.387 s; bin aggregation: 0.229 s; direct exact enumeration: 0.056 s; Monte Carlo: 0.018 s in one local run.

These figures describe **stored tensor entries**, not peak process memory, and timings depend on the machine. The example demonstrates accurate support compression, not a guaranteed runtime advantage. The error is the sum of absolute differences in raw bin probabilities, not a pointwise error bound.

See the reproducible [JSON](examples/sinc_sum_d6_n7.json) and [CSV](examples/sinc_sum_d6_n7.csv).

## Repository layout

```text
ttttr/
  approximation.py    # TT, two-site TT-DMRG-cross, distribution routines
  sparse_sum.py       # Exact sparse weighted-sum baseline
  benchmark.py        # CLI experiment with exact and MC comparison
examples/             # Regenerated example output (CSV, JSON and PNG)
tests/                # Regression tests
docs/                 # Japanese overview and mathematical explanation
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Low TT ranks can compress the value tensor, but rank growth is function-dependent; narrow peaks, nonsmooth functions or strong long-range interactions can be difficult.
- The SVD tolerance is a local truncation threshold, not a certified global interpolation error bound.
- Full-histogram aggregation and exact validation still visit all grid combinations (product of support sizes); cached cross evaluations and high-rank TT slices also consume memory.
- Alternative routines include sampling a value TT and approximating individual bin indicators; sampling remains stochastic, and the indicator approximation requires a separate cross per bin.
- The simple benchmark assumes independent inputs; its MC, exact validation and second-moment implementation rely on that assumption.
- Bin boundaries can amplify small approximation errors; mass outside selected bins is reported explicitly by the benchmark.

## References

The implementation builds on prior TT-TTR and tensor-train cross methods; it does not claim authorship of those methods.

1. G. Kirsten, B. Bilgin, J. Petangoda, and P. Stanley-Marbell, “A tensor train approach for deterministic arithmetic operations on discrete representations of probability distributions,” arXiv:2508.06303, 2025. [Preprint](https://arxiv.org/abs/2508.06303)
2. D. Bigoni, A. P. Engsig-Karup, and Y. M. Marzouk, “Spectral tensor-train decomposition,” SIAM Journal on Scientific Computing, vol. 38, no. 4, pp. A2405–A2439, 2016.
3. D. Savostyanov and I. Oseledets, “Fast adaptive interpolation of multi-dimensional arrays in tensor train format,” 7th International Workshop on Multidimensional (nD) Systems, 2011.

## License

[MIT](LICENSE).
