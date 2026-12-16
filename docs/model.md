# Model description {#model}

The sum of single shared effect (SuShiE) extends the sum of single effect (SuSiE)[^1] model by introducing a prior correlation estimator to account for the ancestral quantitative trait loci (QTL) effect size similarity and differences. Specifically, for $i^{\text{th}}$ of total $k \in \mathbb{N}$ ancestries, we model the molecular data $g_i \in \mathbb{R}^{n_i \times 1}$ for $n_i \in \mathbb{N}$ individuals as a linear combination of standardized genotype matrix $X_i \in \mathbb{R}^{n_i \times p}$ for $p \in \mathbb{N}$ SNPs as

$$
\begin{aligned}
g_i &= X_i \beta_i + \epsilon_i \\
\beta_i &= \sum_{l=1}^{L}\beta_{i,l} \\
\beta_{i,l} &= \gamma_l \cdot b_{i,l} \\
b_l &= \begin{bmatrix} b_{1,l} \\ \vdots \\ b_{k,l} \end{bmatrix}
      \sim \mathcal{N}(0, C_l) \\
C_{i,i',l} &=
\begin{cases}
\sigma_{i,b,l}^2 & \text{if } i = i' \\
\rho_{i,i',l} \cdot \sigma_{i,b,l} \cdot \sigma_{i',b,l} & \text{otherwise}
\end{cases} \\
\gamma_l &\sim \operatorname{Multi}(1, \pi) \\
\epsilon_i &\sim \mathcal{N}(0, \sigma^2_{i,e}I_{n_i})
\end{aligned}
$$

where $\beta_i \in \mathbb{R}^{p \times1}$ is the shared QTL effects, $\epsilon_i \in \mathbb{R}^{n_i \times 1}$ is the ancestry-specific effects and other environmental noises, $L \in \mathbb{R}$ is the number of shared effects, for $l^{\text{th}}$ single shared effect, $b_{i,l} \in \mathbb{R}$ is a scaler representing effect size, $C_l \in \mathbb{R}^{k \times k}$ is the prior covariance matrix with $\sigma^2_{i,b}$ as variance and $\rho$ as correlation, $\gamma_l$ is an binary indicator vector specifying which single SNP is the QTL, $\pi$ is the prior probability for each SNP to be QTL, and $\sigma^2_e$ is the prior variance for noises.

SuShiE runs [variational inference](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) to estimate the posterior distribution for $\beta_l$ and $\gamma_l$ for each $l^{\text{th}}$ effect. We can quantify the probability of QTL for each SNP through Posterior Inclusion Probabilities (PIPs). If the posterior distribution of $\gamma_l$ is $\text{Multi}(1, \alpha_l)$, then for each SNP $j$, we have:

$$\text{PIP}_j = 1 - \prod_{l=1}^L(1 - \alpha_{l, j})$$

For more details on the mathematical derivation and algorithm, see our [Nature Genetics paper](https://www.nature.com/articles/s41588-025-02262-7).

## LD mismatch for summary statistics {#ld-mismatch}

Summary-level SuShiE replaces each genotype matrix with the z scores $\hat{z}_i$ and an LD matrix $R_i$, which
usually comes from an external reference panel rather than the GWAS sample. When the panel does not match the
sample, the z scores carry signal that $R_i$ cannot explain, and fine-mapping can report spurious credible sets.
The LD-mismatch model (`--ld-mismatch`, or `ld_mismatch=` in Python) borrows the latent z-score layer of
RSparsePro[^2]. It treats the observed z scores as latent in-sample z scores plus isotropic noise with an
ancestry-specific variance $v_i$:

$$
\begin{aligned}
\hat{z}_i \mid z_i &\sim \mathcal{N}(z_i, v_i I_p) \\
z_i \mid b_i &\sim \mathcal{N}(R_i b_i, R_i) \\
\Rightarrow \quad \hat{z}_i \mid b_i &\sim \mathcal{N}(R_i b_i, R_i + v_i I_p)
\end{aligned}
$$

where $b_i$ is the effect vector on the z-score scale. The shared causal indicators $\gamma_l$ and the effect-size
covariance $C_l$ are unchanged, so $\rho$ is still estimated across ancestries.

SuShiE fits this model with a variational scheme of its own. Each iteration replaces the latent z scores with
their posterior mean given the current effects,
$\tilde{z}_i = R_i b_i + R_i (R_i + v_i I)^{-1} (\hat{z}_i - R_i b_i)$, runs one SuShiE sweep on $\tilde{z}_i$
with the residual variance fixed at 1, and, with `estimate`, updates $v_i$ by an EM step:
$v_i \leftarrow (\lVert \hat{z}_i - \tilde{z}_i \rVert^2 + \operatorname{tr} S_i) / p$, where
$S_i = v_i R_i (R_i + v_i I)^{-1}$ is the latent covariance given the effects. The estimate is kept within
$[10^{-4}, 10]$. Negative LD eigenvalues and eigenvalues below $10^{-6}$ of the largest are set to zero. RSparsePro
itself fits its model differently: it holds the variance fixed while it updates the latent scores, and raises it
step by step according to convergence and LD criteria. It has no EM step.

This mode is not the standard model with a mismatch term added. It fixes the residual variance at 1 and skips the
per-variant adjustment that standard summary-level SuShiE applies to the z scores, so a very small $v_i$ gives
results close to, but not the same as, `--ld-mismatch none`.

The mismatch variances are given per ancestry (`fixed`) or estimated (`estimate`), and each fit reports them
together with the inferred denoised z scores (see [LD-mismatch output](files.md#ld-mismatch)). An estimate of
$v_i = 0.04$ means an extra standard deviation of 0.2 on the z-score scale. Reference-panel differences, errors in
the summary statistics and strong associations can all raise it, so read it as a sign of disagreement between the
z scores and the LD rather than as a measure of panel quality. An estimate at the lower bound does not show that the
panel is suitable.

The `elbo` trace in the result of a mismatch fit is the effect-model objective evaluated at the posterior mean of
the latent z scores. It leaves out the likelihood of the observed z scores and the uncertainty in the latent z
scores, so it is not a bound on the likelihood of the data and need not increase. The fit stops when the effect
assignments, the latent z scores and the mismatch variances have all stopped changing, or at `--max-iter`. A
mismatch variance counts as settled when either its logarithm or its value changes by less than `--min-tol`, so a
variance drifting slowly towards the lower bound does not keep the fit running.

## Reference

[^1]: Wang, G., Sarkar, A., Carbonetto, P. and Stephens, M. (2020), A simple new approach to variable selection in regression, with application to genetic fine mapping. J. R. Stat. Soc. B, 82: 1273-1300. <https://doi.org/10.1111/rssb.12388>

[^2]: Zhang, W., Lu, T., Sladek, R., Dupuis, J. and Lettre, G. (2026), Robust fine-mapping in the presence of linkage disequilibrium mismatch. Nat. Genet. <https://doi.org/10.1038/s41588-026-02780-y>
