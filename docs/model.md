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
Following the latent z-score layer of RSparsePro[^2], the LD-mismatch model (`--ld-mismatch`, or `ld_mismatch=` in
Python) adds isotropic mismatch noise with an ancestry-specific variance $v_i$:

$$
\begin{aligned}
\hat{z}_i \mid z_i &\sim \mathcal{N}(z_i, v_i I_p) \\
z_i \mid b_i &\sim \mathcal{N}(R_i b_i, R_i) \\
\Rightarrow \quad \hat{z}_i \mid b_i &\sim \mathcal{N}(R_i b_i, R_i + v_i I_p)
\end{aligned}
$$

where $b_i$ is the effect vector on the z-score scale. The shared causal indicators $\gamma_l$ and the
effect-size covariance $C_l$ are unchanged, so $\rho$ is still estimated across ancestries.

Why does a mismatched panel cause trouble? Write the LD matrix through its eigendecomposition,
$R_i = U_i D_i U_i^\top$, with eigenvalues $d_{i,j}$. Projected onto the $j$-th eigenvector, the z scores have
variance $d_{i,j}$ under the standard model. Two variants in near-perfect LD give a direction with an eigenvalue
close to zero: the difference between their z scores. The model expects that difference to be almost exactly
zero. If an allele flip, a panel error or a slightly different LD in the GWAS sample makes it clearly non-zero,
the likelihood divides it by a tiny variance and treats it as strong evidence. The only way the model can explain
it is to give one of the two variants a large effect, often with an opposing effect next to it, and that is how
spurious credible sets appear.

The mismatch model leaves the mean, $R_i b_i$, as it is, so the effects keep their meaning. It changes only the
covariance, from $R_i$ to $R_i + v_i I_p$. Every eigendirection gains the same extra variance $v_i$: directions
the panel supports well, with $d_{i,j} \gg v_i$, barely change, while directions with almost no LD variance now
have a variance of at least $v_i$, so a disagreement there no longer looks decisive. Negative eigenvalues, common in
reference-panel LD, are set to zero first.

In practice the model works by reweighting. In each LD eigendirection, the score statistic and the eigenvalue of
the Gram matrix that SuShiE uses to update the effects are each multiplied by $d_{i,j} / (d_{i,j} + v_i)$,
compared with SuShiE run on the same z scores with the residual variance fixed at 1. Directions with little
reference-panel variation therefore contribute little to the effect estimates, and the single-effect updates
then run unchanged on the reweighted statistics. With `--ld-mismatch estimate`, $v_i$ is chosen by maximising
the variational bound (the ELBO): between effect updates, SuShiE evaluates the bound over a grid of $v_i$ between
$10^{-4}$ and $10$, refines the best value, and keeps the previous one unless the bound improves.

$v_i$ is extra variance on the z-score scale, one value for each ancestry and locus. For example, $v_i = 0.04$
corresponds to an extra standard deviation of 0.2 in the z scores. Because an error in a correlation shifts the
z scores in proportion to the effects nearby, the estimate tends to grow with signal strength, and errors in the
summary statistics raise it as well, so it is not a pure measure of panel quality. A small value does not
certify the panel either: it can be small because the signal at the locus is weak or because the errors fall
in directions the panel supports well. Check variant order, effect alleles and ancestry match before relying on
the model.

Setting $v_i$ to zero does not recover standard summary-level SuShiE. The mismatch model fixes the residual
variance at 1 and uses the z scores as given, while the standard model estimates the residual variance and
first scales each z score by $\sqrt{n_i / (n_i + \hat{z}_{i,j}^2)}$ to account for the variance the variant
explains. As $v_i$ approaches zero, the effect-update statistics approach those of SuShiE with the residual
variance fixed at 1 and unadjusted z scores, provided the z scores lie in the span of the LD matrix.

The mismatch variances are given per ancestry (`fixed`) or estimated (`estimate`). Each fit writes them to the
LD-mismatch output (see [LD-mismatch output](files.md#ld-mismatch)), and the Python result also holds the
inferred denoised z scores.

## Reference

[^1]: Wang, G., Sarkar, A., Carbonetto, P. and Stephens, M. (2020), A simple new approach to variable selection in regression, with application to genetic fine mapping. J. R. Stat. Soc. B, 82: 1273-1300. <https://doi.org/10.1111/rssb.12388>

[^2]: Zhang, W., Lu, T., Sladek, R., Dupuis, J. and Lettre, G. (2026), Robust fine-mapping in the presence of linkage disequilibrium mismatch. Nat. Genet. <https://doi.org/10.1038/s41588-026-02780-y>
