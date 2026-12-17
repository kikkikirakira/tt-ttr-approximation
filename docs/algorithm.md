# Mathematical description

Let each independent discrete input have support points x_k(i_k) and normalized masses p_k(i_k), for i_k in {1,...,n_k}. The pushforward distribution of Y = g(X) has support and mass tensors

```math
A(i_1,\ldots,i_d)=g(x_1(i_1),\ldots,x_d(i_d)),
\qquad M(i_1,\ldots,i_d)=\prod_{k=1}^d p_k(i_k).
```

## Extension beyond exact arithmetic

The original TT-TTR construction supports exact addition, subtraction and multiplication of discretized random variables, but its arithmetic-specific structure is not generally preserved under nonlinear operations such as division and exponentiation (Kirsten et al., 2025, [Section 7.1](https://arxiv.org/html/2508.06303v2)).

The extension implemented here does not rely on exact TT rules for the constituent arithmetic operations of g. It instead treats the support tensor A as a black-box tensor of function values and approximates it through adaptive cross interpolation. The probability masses remain unchanged for independent input variables. Thus a function can include nonlinear transformations, provided it can be evaluated on the input grid and has a sufficiently accurate low-rank TT approximation for the chosen rank cap. This is a representation-level extension, not a guarantee of efficient exact nonlinear arithmetic.

## Tensor trains

Approximate only A, using

```math
\widetilde A(i_1,\ldots,i_d)=G_1[i_1]G_2[i_2]\cdots G_d[i_d],
\qquad G_k[i_k]\in\mathbb R^{r_{k-1}\times r_k},\quad r_0=r_d=1.
```

For independent inputs M is rank one; its cores are the individual mass vectors. The TT representations store sum_k n_k r_(k-1) r_k value entries and sum_k n_k mass entries, versus 2 product_k n_k dense entries for the two tensors. If ranks are bounded and mode sizes comparable, TT storage scales linearly in d. This statement is about TT-core storage, not peak memory.

## Two-site cross approximation

At position k, use selected left prefixes I and right suffixes J to form a matrix of local evaluations on the two free indices i_k, i_(k+1).

```math
B_{(\alpha,i_k),(i_{k+1},\beta)}=
 A(I_\alpha,i_k,i_{k+1},J_\beta).
```

1. Evaluate B through the black-box function and cache previously evaluated grid points.
2. Form a truncated SVD B ≈ U S Vᵀ; select rank using local singular-value tail tolerance and the maximum rank.
3. On a left-to-right sweep choose r representative rows of U via a greedy approximate maximum-volume algorithm. Interpolate using the selected submatrix and update the adjacent cores and left index interface.
4. On a right-to-left sweep choose representative rows of V and update the right interface analogously.
5. Repeat the specified number of sweeps, then finish with a forward sweep and TT rounding.

Maxvol is approximate row selection, not exhaustive determinant maximization. The method is an adaptive interpolation implementation, not a proof of global accuracy. The initial interfaces include extreme and central grid indices plus seeded random choices.

## Probability and moments

For bin [b_l,b_(l+1)) (the last bin includes its right endpoint):

```math
\widehat P_l = \sum_{i_1,\ldots,i_d}
 M(i_1,\ldots,i_d)\,\mathbf 1\{b_l\le\widetilde A(i_1,\ldots,i_d)<b_{l+1}\}.
```

The primary method constructs the value TT once and aggregates these weighted outputs by chunked full enumeration. The benchmark reports raw bin masses; when finite bins omit values, their sum may be less than one. This approach still has product-of-mode-sizes complexity in the aggregation stage.

For the approximated output, first and second moments can instead be computed by tensor contractions:

```math
\widehat\mu=\langle\widetilde A,M\rangle,
\qquad
\widehat{\sigma}^2=\langle\widetilde A\odot\widetilde A,M\rangle-\widehat\mu^2.
```

The benchmark's second moment contracts two copies of the value TT with independent masses. No histogram bin-center approximation is used for its moment metrics.

## Accuracy and performance

The comparison uses a finite-grid reference that evaluates g directly at every index combination. Monte Carlo samples discrete inputs from the individual masses. The benchmark reports L1 and L∞ errors in histogram probabilities, direct output moments, cross evaluation count, TT ranks, stored core entries, and computation time.

Cross-cache memory, temporary rank-dependent tensors, and enumeration time can dominate at larger dimensions. Bin probabilities may also differ even for very small pointwise interpolation errors when output values lie near a bin boundary. There is no universal superiority over Monte Carlo or direct enumeration.
