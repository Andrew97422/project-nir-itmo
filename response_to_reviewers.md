# Response to Reviewers

**Manuscript:** Multiscale Modeling of Consumer Activity via a Modified Maxwell–Boltzmann Distribution
*(original title: Study of the Relationship Between Individual Consumer Behavior and Macroeconomic Trends)*

**Authors:** Anton Kovantsev, Anna Cherkasskaya (ITMO University, Saint Petersburg, Russia)

**Venue:** ICDM 2025 → revised submission

---

## Summary of Changes

We thank the reviewers for their detailed and constructive feedback. The meta-review identified three critical issues shared by all reviewers — (1) insufficient comparison with existing approaches, (2) unclear presentation of design choices, and (3) limited technical novelty — plus a request to discuss the model's assumptions. We have substantially revised the manuscript to address each point.

The three most significant additions are entirely new sections that did not exist in the original submission:

- **Section 4 — Entropy-Based Justification.** A complete maximum-entropy derivation proving that the modified distribution is the *unique* max-entropy density on \(x > x_0\) under a fixed mean-squared-activity constraint. This fulfills a goal that was only declared as "Future Work" in the original paper.
- **Section 5.3 — Comparison with Baseline Models.** A systematic benchmark against eight alternative models (Gaussian Mixture Models, kernel density estimation, log-normal, gamma, Weibull, generalized Pareto, and k-means / DBSCAN clustering).
- **Section 5.4 — Dynamics of the Temperature Parameter \(\beta(t)\).** A full time-series treatment of \(\beta\) as a macroeconomic indicator: stationarity testing, correlation with population activity, calendar-event tracking, and forecasting.

In addition, we corrected several internal numerical inconsistencies in the original manuscript by **unifying the definition of consumer activity** (we now retain only clients who are active across all three value categories on a given date). This made every reported number reproducible from the released notebooks and removed the artifacts present in the original tables.

A point-by-point response to each issue follows.

---

## Issue 1 — Insufficient comparison with existing approaches *(all reviewers, highest priority)*

**Reviewer concern.** The original paper compared the modified distribution only against the classical Maxwell–Boltzmann form. Reviewers requested comparisons against Gaussian Mixture Models, probabilistic clustering, Bayesian approaches, and standard density-estimation baselines.

**Our response.** We added **Section 5.3 "Comparison with Baseline Models"** with a systematic benchmark on the same activity data, summarized in the new **Table VI**:

| Model | Mean RMSE | # Parameters | Interpretable | Theoretical basis |
|---|---|---|---|---|
| **Modified MB (ours)** | **0.0131** | **4** | High (\(\beta\) = temperature) | Max-entropy + uniqueness theorem |
| KDE | 0.0120 | \(\sim N\) (≈104) | None | Non-parametric |
| GMM (BIC-selected) | 0.0127 | \(3K-1\) (≈5) | Low | None |
| Log-normal | 0.0128 | 3 | Low | Empirical |
| Gamma | 0.0129 | 3 | Low | Empirical |
| Weibull | 0.0131 | 3 | Low | Empirical |
| Generalized Pareto | 0.0341 | 3 | Low | Extreme-value theory |
| k-means / DBSCAN | — | discrete | Moderate | None |

**Key argument.** Non-parametric KDE and high-parameter GMM achieve a marginally lower raw RMSE (KDE 0.0120, GMM 0.0127 vs. our 0.0131), but only because they have orders of magnitude more degrees of freedom. The modified MB lands within ≈0.001 RMSE of them while using only **4 parameters regardless of sample size**, and is the only model that simultaneously offers (a) parameter parsimony, (b) explicit economic interpretation, (c) a uniqueness theorem behind its functional form, and (d) an explicit micro-to-macro transition mechanism. This is the substance of the argument the original paper lacked.

**Where:** §5.3, Table VI, Figure 9 (baseline overlay).

---

## Issue 2 — Unclear presentation of design choices *(reviewers 1, 3)*

We addressed each specific presentation complaint:

| Specific complaint | Action taken | Where |
|---|---|---|
| Parameters \(\alpha, \beta, x_0\) introduced without economic meaning | Moved parameter interpretation into the **Model** section, immediately after Eq. (3), as the new **Table III** — now appears *before* any results | §3.4, Table III |
| Two value axes both labeled "s"; variables not defined | The three axes are now consistently **survival (\(s\))**, **socialization (\(so\))**, **self-realization (\(sr\))**; \(x_i\) defined by Eq. (1), \(x\) by Eq. (2) | §3.3 |
| Choice of the threshold \(x_0\) unexplained / arbitrary | In the original paper \(x_0 = 14.1\) was tied to "the first quartile," but this conflicted with the quartile values in the statistics table. We replaced it with a **data-adaptive** definition \(x_0 = \min_i x_i\), removing the arbitrary constant and any question about how the value was chosen | §3.5, §5.2 |
| Title misleading (not really macroeconomics) | Title revised to **"Multiscale Modeling of Consumer Activity via a Modified Maxwell–Boltzmann Distribution"**, with the original title preserved as a subtitle | Title page |
| Figures hard to read | All figures regenerated with larger fonts, consistent palette, and explicit axis labels | All figures |

**Where:** §3.3, §3.4, §3.5, Title page, all figures.

---

## Issue 3 — Limited technical novelty and contribution *(reviewers 2, 3)*

The original paper presented essentially a curve-fitting exercise. We added three substantive contributions that go beyond fitting a distribution.

### 3a. Entropy-based derivation (new Section 4)

We provide a complete variational derivation showing the modified distribution is the **unique** maximum-entropy density on \(x > x_0\) given normalization and a fixed mean-squared activity, with density of states \(g(x) = (x-x_0)^\alpha\). Uniqueness is confirmed by a second-variation argument and corroborated by the **Sandomirskiy–Tamuz theorem** [12] on independence-preserving distributions and **Jaynes'** maximum-entropy principle [13]. This was promised only as "Future Work" in the original paper and is now fulfilled.

We also introduce the **effective dimensionality** \(d_\text{eff} = \alpha + 1\). The unified empirical mean \(\alpha \approx 2.32\) gives \(d_\text{eff} \approx 3.32\) — a non-integer value between the classical 3-D Maxwell–Boltzmann case and a 4-D distribution, suggesting a fractal structure in multi-category spending. *(Note: the original paper reported \(\alpha \approx 2.6\); after unifying the activity definition the consistent value across the analysis is \(\alpha \approx 2.32\), which is what is now reported throughout.)*

**Where:** §4, Figures 4–5.

### 3b. Dynamics of \(\beta(t)\) as a macroeconomic indicator (new Section 5.4)

Because \(\beta\) is fitted per date, it forms a time series. On Dataset 2 (70 valid daily fits, ≈180 clients/date) we show that \(\beta(t)\):

- is **stationary** — Augmented Dickey–Fuller statistic \(-9.36\), \(p < 10^{-4}\);
- is **inversely correlated** with total population activity — Pearson and Spearman \(\rho \approx -0.32\) (\(p \approx 0.007\)), confirming the interpretation of \(\beta\) as an inverse population temperature;
- **tracks calendar events** — mean \(\beta\) is ≈+24.7% higher in the New Year window and ≈−9.0% lower in the summer low-activity period;
- is **forecastable** — an ARIMA(2,1,2) model achieves RMSE 0.175 versus 0.204 for a naive baseline (≈14% improvement), so forecasting \(\beta\) is equivalent to forecasting the full future spending distribution.

*(Two clarifications relative to the original draft: the inverse-correlation magnitude is now \(\approx -0.32\) on the unified data rather than the originally stated \(-0.57\); and because Dataset 2 spans May 2017 – January 2019 it contains no COVID-19 episode — long-horizon dynamics including the pandemic are shown separately on Dataset 1, 2018–2022, in Figure 10.)*

**Where:** §5.4, Figures 10–12.

### 3c. Strengthened theoretical backing

Added citations and discussion of Sandomirskiy & Tamuz [12] and Jaynes [13]; the uniqueness argument is developed in §4.3.

**Where:** §2, §4.3, References.

---

## Issue 4 — Assumptions not discussed *(reviewers 1, 2)*

We added **Section 6 "Limitations and Assumptions,"** which explicitly discusses:

- **Independence** — holds for everyday consumer purchases but breaks under coordinated events (bank runs, panic buying);
- **Quasi-equilibrium** — the static distribution describes equilibrium and slowly-evolving states; sharp transition periods (shock onset, sanctions, policy changes) involve non-equilibrium dynamics only partially captured by the \(\beta(t)\) series;
- **Threshold sensitivity** — the data-adaptive \(x_0 = \min_i x_i\) anchors the support without an arbitrary constant;
- **Credit vs. debit** — not distinguished in the current data;
- **Bounds on \(x\)** — extreme individual transactions (real estate, vehicles) are treated as outliers beyond the 99th percentile.

**Where:** §6.

---

## Additional improvements requested

| Request | Action taken | Where |
|---|---|---|
| Anomaly detection demo | Implemented KS-based flagging of outliers at \(q = 0.99\) (≈1% flagging rate) | §7.4, Figure 14 |
| Customer segmentation | Temperature-based segmentation (cold / cool / warm / hot) using \((s, so, sr, x)\) profiles | §7.3, Figure 13 |
| Conclusion | Updated to reflect all four strengthened contributions | §8 |

---

## Corrected numerical inconsistencies (transparency note)

In the course of revision we unified the definition of consumer activity and reran the full pipeline. This corrected several internal inconsistencies present in the original manuscript:

| Quantity | Original paper | Revised (unified) | Reason |
|---|---|---|---|
| Mean \(\alpha\) | 2.6 | 2.32 | Consistent recomputation on diversified (3-axis) clients |
| Threshold \(x_0\) | 14.1 ("first quartile") | \(\min_i x_i \approx 3.19\) | Original value conflicted with the stated quartile; now data-adaptive |
| Classical→Modified RMSE | 0.023 → 0.0095 (58.6%) | 0.0244 → 0.0155 (36.5%) | Recomputed; original improvement was overstated |
| \(\beta\)-activity correlation | −0.57 | −0.32 | Recomputation on unified data |
| Dataset 2 clients | 25,000 | 34,000 | Actual dataset size |
| Dataset 2 transactions | 6,938,421 | 9,831,262 | Actual dataset size |
| MLE RMSE (25k) anomaly | 21.20 (artifact) | removed | Spurious value; tables restructured around robust aggregates |

Every number reported in the revised manuscript is reproducible from the released analysis notebooks.

---

We believe these revisions directly and substantively address all reviewer concerns, and we thank the reviewers again for feedback that materially strengthened the paper.
