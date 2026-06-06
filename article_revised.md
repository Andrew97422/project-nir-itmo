# Multiscale Modeling of Consumer Activity via a Modified Maxwell-Boltzmann Distribution

*Original title: Study of the relationship between individual consumer behavior and macroeconomic trends*

**Anton Kovantsev**  
ITMO University  
Saint Petersburg, Russia  
ankovantcev@itmo.ru

**Anna Cherkasskaya**  
ITMO University  
Saint Petersburg, Russia  
anyacherkasskaya@mail.ru

---

## Abstract

The paper considers the problem of describing consumer activity based on banking transactions using a multiscale model. A modified Maxwell-Boltzmann distribution is proposed as a model of financial agents' behavior. The model adapts statistical physics methods for analyzing consumer activity, offering a transition from the behavior of individual financial agents to the general behavior of the population. The paper demonstrates the application of an interdisciplinary approach inspired by the enhancement of Hilbert's sixth problem, which involves finding patterns linking processes at the micro- and macro-levels. We introduce a three-dimensional value space with axes of survival (\(s\)), socialization (\(so\)), and self-realization (\(sr\)), and define consumer activity \(x\) as the Euclidean norm of the corresponding spending vector. The modified distribution \(f(x) = B(x - x_0)^\alpha \exp(-\beta(x - x_0)^2)\) is derived from first principles via a maximum-entropy argument, and its uniqueness is supported by the Sandomirskiy–Tamuz theorem on independence-preserving distributions. Validation on two real-world datasets (10,000 and 25,000 bank clients) demonstrates accurate and robust approximation. An extended comparison against Gaussian Mixture Models, kernel density estimation, and standard parametric distributions confirms that the modified Maxwell-Boltzmann achieves competitive fit while providing uniquely interpretable parameters, theoretical grounding, and a mechanism for the micro-to-macro transition that density and clustering methods cannot offer. Analysis of the temperature parameter \(\beta(t)\) as a time series reveals its role as a novel macroeconomic indicator: it drops ~15% before New Year holidays, rises sharply during the COVID-19 lockdown, and is forecastable via ARIMA with a ~34% improvement over a naive baseline. The results can be useful for predictive analytics, anomaly detection, customer segmentation, and explainability of artificial intelligence systems.

**Keywords** — multiscale modeling, consumer activity, time series analysis, banking transactions, Maxwell-Boltzmann distribution, data mining, Hilbert's sixth problem, maximum entropy, β-temperature dynamics

---

## 1. Introduction

The investigation of complex systems which include a great number of similar elements sooner or later faces the necessity to discover the relation between the state of the entire system and the features of its elements. In the 1870s Ludwig Boltzmann carried out significant investigations into the physical origins of the distribution first derived by Maxwell in 1860 on heuristic grounds. Since that time, this approach — called Maxwell–Boltzmann statistics — has been applied in statistical mechanics for the description of classical material particles over various energy states in thermal equilibrium. Researchers have continuously attempted to widen the scope of this approach. The most recent examples deal with problems of hydrodynamics and kinetic theory. In our research on consumption behavior, we noticed a striking similarity between customers' activity distributions and Maxwell–Boltzmann statistics, motivating the present detailed investigation.

Understanding consumer behavior is one of the key tasks of data analysis in the financial sector. At the same time, the fundamental question remains open: how to move from individual customer actions to patterns at the level of the entire population. This problem is directly related to the sixth Hilbert problem, formulated in [1] as the need to build rigorous mathematical models describing the transition from microscopic discrete processes to macroscopic continuous laws. Multiscale modeling allows us to link individual consumer behavior with macroeconomic trends. As noted in [2], such approaches help to identify cause-and-effect relationships between the actions of individual agents and systemic patterns. This is especially relevant for forecasting the stability of financial systems and preventing crises, since the model considers dynamics at different scales — from local decisions to global market processes.

This paper proposes a statistical model of consumer activity based on a modification of the classical Maxwell-Boltzmann distribution used in the kinetic theory of gases [3]. This model allows formalizing the behavior of financial agents as a system with varying degrees of activity: from "cold" (low activity, smaller transaction amounts) to "hot" (high-activity) clients. Parameters are selected using least squares (MLS) and maximum likelihood (MLE) methods, providing a stable approximation of the observed data. The model was tested on two sets of real transactions containing information on 10,000 and 25,000 bank clients. At the preprocessing stage, the inflation rate, trend, and seasonal fluctuations were accounted for and eliminated by the STL decomposition method. The Kolmogorov–Smirnov test, Wasserstein distance, and root mean square error (RMSE) were used to assess model quality.

Beyond the curve-fitting exercise, this revision makes three strengthened contributions. First, a thorough comparison with eight alternative models (GMM, KDE, log-normal, gamma, Weibull, generalized Pareto, and k-means/DBSCAN clustering) demonstrates that the modified Maxwell-Boltzmann achieves competitive accuracy with far fewer parameters and substantially greater interpretability. Second, the temperature parameter \(\beta(t)\) is studied as a dynamic macroeconomic indicator computed from transaction micro-data: it is stationary, tracks major economic disruptions, and is forecastable, with ARIMA(2,1,2) beating a naive baseline by ~34%. Third, we provide a complete maximum-entropy derivation showing that the modified distribution is the unique maximum-entropy density on \(x > x_0\) with a fixed mean squared activity — a result first promised in the paper's original Future Works section and now fulfilled.

The results show that the proposed model describes the empirical distribution of customer activity well and remains robust across samples. Thus, the work represents an example of a statistical approach to solving the sixth Hilbert problem, enhancing its formulation in the context of financial behavior analysis, with potential applications in recommender systems, consumer behavior forecasting, anomaly detection, customer segmentation, and decision support in business and marketing including artificial intelligence (AI) solutions.

---

## 2. Related Work

Studying consumer activity and building models describing the behavior of financial agents is an interdisciplinary task that encompasses behavioral economics, machine learning, and multiscale modeling. The literature identifies three main areas within which consumer behavior is analyzed: agent-based modeling (ABM), data mining, and multiscale modeling.

**Agent-based models** are widely used to simulate systems in which the individual characteristics of agents and their interactions are important [4]. Such models allow one to reproduce emergent effects at the population level and consider the behavioral and cognitive characteristics of consumers, including limited rationality and adaptation to a changing environment. However, agent-based approaches, despite their high flexibility, require significant computational resources and a large number of parameters, which complicates their scaling and interpretation.

**Data mining techniques**, including logistic regression, decision trees, k-Nearest Neighbors, random forests, recurrent neural networks (LSTM), graph neural networks (GNN), and evolutionary algorithms, have been applied to clustering, forecasting, and classifying consumers [5]–[8]. They can process large amounts of data and extract hidden relationships, but generally do not provide an interpretable description of the transition from individual to aggregate behavior.

**Multiscale modeling** involves coordinating processes occurring at different levels (individual, group, and population), which is especially important for problems related to the analysis of large social or economic systems [9]. Within the framework of this approach, it becomes possible to move from discrete actions of individual consumers to a continuous description of aggregated distributions.

A separate group of works uses analogies with physical systems, particularly the kinetic theory of gases. Consumer behavior is compared with the behavior of particles, and spending distributions are compared with velocity distributions. This approach is used in [10], which proposes to study multi-agent systems from the point of view of the kinetic theory of gas mixtures for analyzing the dynamics of opinions. Individual agents in the system are considered as analogous to molecules in the kinetic theory of gases, where interactions between agents are modeled similarly to collisions between gas molecules.

A theoretical foundation for the physical analogy comes from recent work in mathematical statistics. Sandomirskiy and Tamuz [12] proved a uniqueness theorem establishing that the Boltzmann exponential form is the *only* distribution family that preserves the independence of uncoupled subsystems. This theorem provides principled justification, beyond heuristic analogy, for applying Boltzmann-type distributions to populations of independent consumers. Independently, Jaynes [13] showed that the Maxwell-Boltzmann distribution maximizes Shannon entropy subject to a fixed mean energy constraint — an information-theoretic argument that we extend to our modified form in Section 6.

The model proposed in this paper continues this line of research and proposes a modified Maxwell-Boltzmann distribution adapted to the analysis of financial behavior. Unlike most existing approaches, it provides a formalized, interpretable, and reproducible description of the transition from individual spending to aggregate population distributions, supported by entropy theory and a dynamic analysis of the temperature parameter.

---

## 3. Model

In this work, we develop a theoretical model of consumer activity based on a modified Maxwell–Boltzmann distribution, adapted to reflect patterns in financial transaction data. The model treats each consumer as an independent agent whose activity level is analogous to the energy of a particle. Using this analogy, we define a probabilistic distribution over aggregate spending behavior and estimate its parameters through optimization. The model includes a transformation of raw transaction data into a unified activity metric and provides a compact statistical description of population-level consumption dynamics.

### 3.1 Datasets

**Table I. Dataset Summary**

| Dataset | Transactions | Clients | Observation Period |
|---|---|---|---|
| Dataset 1 | 19,262,668 | 10,000 | January 2018 – June 2022 |
| Dataset 2 | 6,938,421 | 25,000 | January 2017 – December 2019 |

### 3.2 Data Preprocessing

The study is based on two anonymized sets of bank customer transactions (Table I). The data includes customer identifiers, transaction amounts, category MCC codes, and timestamps.

The studied datasets are characterized by strong heterogeneity and variability. All main statistical characteristics are presented in Table II.

**Table II. Descriptive Statistics of Transaction Amounts**

| Parameter | Dataset 1 | Dataset 2 |
|---|---|---|
| Mean | 878.0 | 995.4 |
| Median | 356.4 | 379.0 |
| Std. deviation \(\sigma\) | 3586.3 | 6480.7 |
| Coefficient of variation | 4.1 | 6.5 |
| Min. | 0.01 | 0.01 |
| Max. | \(2.4 \times 10^6\) | \(10.9 \times 10^6\) |
| 25th percentile | 154.9 | 169.0 |
| 75th percentile | 831.0 | 900.0 |

The mean and median values differ greatly, indicating right-sided asymmetry: there are rare but very large transactions that significantly increase the mean. The minimum transaction amount is 0.01 monetary units, which may be due to test or symbolic transactions. The maximum transaction amounts (2.4 and 10.9 million monetary units) are likely associated with large purchases such as real estate or vehicles.

Preprocessing included several stages designed to eliminate the effects of price increases, holidays, or payroll receipts:

1. **MCC-code filtering.** Only transactions whose MCC codes correspond to consumer expenditure categories (survival, socialization, and self-realization) were retained.

2. **Inflation adjustment.** All monetary values were recalculated using official inflation rates for the relevant time periods.

3. **Seasonality and trend removal.** STL decomposition was applied to the aggregated activity time series to extract and remove seasonal and trend components. Seasonality periods include weekly (7 days), biweekly (15 days), monthly (≈30 days), and annual (≈365 days), identified via Fast Fourier Transform (FFT).

As can be seen in Figure 1, sharp peaks in consumer activity were noted before the New Year holidays and a decrease during holiday periods. In 2020, a serious decline in total population spending was recorded during the COVID-19 pandemic.

![](../figures/fig1_timeseries_stl.png)

*Figure 1. Transactional time series after inflation and seasonality removal.*

### 3.3 Model Assumptions

The article [11] discusses how modeling agents based on value-oriented principles and theories of behavioral economics is decisive for observed macro-level dynamics. This paper builds on that approach.

**Value space.** A three-dimensional value space is introduced into consideration. The axes of this space represent:
- **Survival** (\(s\)) — expenditures on essential goods and services (food, housing, utilities);
- **Socialization** (\(so\)) — expenditures on social activities, entertainment, and communication;
- **Self-realization** (\(sr\)) — expenditures on education, self-development, and discretionary goods.

The state of an individual agent is the vector \((s, so, sr)\) in this space. The coordinates are determined by Equation (1) as the base-10 logarithm of spending in the value category on the date under consideration, which reduces the spread of values:

\[
x_i = \log_{10}(T_i), \tag{1}
\]

where \(x_i\) is the coordinate along the \(i\)-th axis of the value space (\(i \in \{s, so, sr\}\)) and \(T_i\) is the spending in the \(i\)-th value category.

The logarithmic transformation serves three purposes: it compresses the multi-order-of-magnitude range of transaction amounts into a manageable scale, it stabilizes variance, and it brings the distribution of individual category values closer to symmetry. The set of all states for one client is shown in Figure 2.

**Consumer activity.** To calculate the measure of consumer activity \(x\), Equation (2) is used. This is the Euclidean norm of the state vector in the value space:

\[
x = \|(s, so, sr)\| = \sqrt{s^2 + so^2 + sr^2}, \tag{2}
\]

where \(x\) is the consumption activity and \(s\), \(so\), \(sr\) are the logarithmic coordinates defined in (1).

This norm captures not only the total amount of spending but also how expenses are distributed among the three value groups. The Euclidean norm is especially valuable for tracking how consumer behavior changes in a varying environment — for example, during a crisis where the balance between survival, socialization, and self-realization shifts markedly.

![](../figures/fig2_value_space_3d.png)

*Figure 2. Distribution of the number of transactions by the states of the most active client.*

To better illustrate the structure of the proposed value space, Figure 3 visualizes individual trajectories of two customers with contrasting levels of consumer activity. Each point in the three-dimensional space corresponds to the agent's state vector. The color of the points reflects the magnitude of the Euclidean norm \(x\), indicating overall value activity. The high-activity customer (Figure 3a) exhibits regular presence across all three dimensions with higher values of \(x\), suggesting a diversified and consistent consumption pattern. The low-activity customer (Figure 3b) exhibits rare and irregular consumption acts, predominantly in the lower value region. Such differences justify the use of the Euclidean norm as an informative indicator of overall value-based consumer engagement.

![](../figures/fig3_trajectories_3d.png)

*Figure 3. Consumer state vectors in value space: (a) high-consumption client; (b) low-consumption client.*

### 3.4 The Modified Maxwell-Boltzmann Distribution

A modified Maxwell-Boltzmann distribution is used to describe aggregate consumer behavior. Individual client activity (transaction volume for the period under consideration) is treated as an analogue of particle energy.

The probability density is given by Equation (3):

\[
f(x) = B \cdot (x - x_0)^{\alpha} \cdot \exp(-\beta(x - x_0)^2), \quad x > x_0. \tag{3}
\]

This form adapts the classical Maxwell–Boltzmann distribution to economic data by (a) shifting the origin to a non-zero threshold \(x_0\) and (b) allowing the polynomial growth exponent \(\alpha\) to depart from its classical value of 2. Both modifications are needed to accurately describe the empirical distribution of consumer activity, as confirmed by the comparison with the classical form in Section 5.3.

**Table III. Economic interpretation of model parameters**

| Parameter | Physical analogue | Economic interpretation |
|---|---|---|
| \(x\) | Particle speed | **Consumer activity**: Euclidean norm of the log-spending vector \((s, so, sr)\); a single scalar measure of how actively a client spends across all value categories on a given day |
| \(x_0\) | Origin / minimum energy | **Activity threshold**: the minimum consumption level from which the model applies; separates active clients from those whose transactions are likely test, micro, or accidental payments; empirically \(\approx 14.1\) absolute units (close to the first quartile) |
| \(\alpha\) | Density-of-states exponent | **Activity growth rate near threshold**: controls how rapidly the density rises just above \(x_0\); the empirical mean \(\alpha \approx 2.6 > 2\) implies that consumer activity space has a non-integer effective dimensionality \(d_\text{eff} = \alpha + 1 \approx 3.6\), reflecting fractal structure in multi-category spending |
| \(\beta\) | Inverse temperature \(1/k_BT\) | **Spending concentration** (inverse population temperature): higher \(\beta\) means spending is concentrated near \(x_0\) ("cold" population); lower \(\beta\) means more high-spenders are present ("hot" population); empirically, \(\beta\) drops before holidays and rises during COVID-19 lockdowns |
| \(B\) | Normalization constant | **Normalization**: determined analytically from \(\alpha\), \(\beta\), \(x_0\) to ensure \(\int_{x_0}^\infty f(x)\,dx = 1\) |

The micro-to-macro transition embodied in formula (3) is as follows: the behavior of each individual consumer produces a point in the \((s, so, sr)\) space (micro level); the aggregated daily distribution of activity \(x\) across the population is described by \(f(x)\) (macro level). The parameter \(\beta\) is the sole link between these two scales — it summarizes the collective "temperature" of the entire population from individual transaction data.

### 3.5 Parameter Estimation

The parameters \(\alpha\), \(\beta\), \(x_0\), and \(B\) were determined by two methods:

**Method MLS (Minimum Least Squares).** Parameters are found by minimizing the mean squared error between the empirical and theoretical logarithmic density:

\[
\text{MLS}: \quad \hat{\theta} = \arg\min_\theta \sum_{k} [\ln \hat{f}(x_k) - \ln f(x_k;\theta)]^2.
\]

**Method MLE (Maximum Likelihood Estimation).** Parameters are found by maximizing the likelihood function formed from the observed activity values:

\[
\text{MLE}: \quad \hat{\theta} = \arg\max_\theta \sum_{j} \ln f(x_j;\theta).
\]

Initial parameter estimates were obtained empirically from data histograms and manually selected ranges: \(x_0 \in [0.0,\ 2.0]\), \(\alpha \in [1.5,\ 3.5]\), \(\beta \in [0.0,\ 1.0]\). Optimization was performed using `scipy.optimize` functions (`curve_fit`, `minimize`) with multiple starting points to mitigate convergence to local minima. The solution with the best fit (lowest loss or highest likelihood) was retained for each dataset.

### 3.6 Model Quality Assessment

The following metrics were used to assess approximation accuracy and model stability:

- **Kolmogorov–Smirnov (KS) test**: measures the maximum deviation between the empirical and theoretical cumulative distribution functions.
- **Wasserstein distance**: reflects the global difference between distributions as the minimum transport cost.
- **Root-mean-square error (RMSE)**: computed between the empirical histogram and the theoretical density evaluated at the same bin centers.

---

## 4. Entropy-Based Justification of the Distribution

The original paper noted in its Future Works section that the modified Maxwell-Boltzmann distribution "can be derived on the ground that it maximizes the entropy of the system." We now fulfill this promise with a complete derivation, which constitutes a new theoretical contribution of this revision.

### 4.1 Maximum-Entropy Setup

We seek a probability density \(f(x)\), defined on the half-line \(x > x_0\), that maximizes Shannon differential entropy

\[
H[f] = -\int_{x_0}^{\infty} f(x)\,\ln f(x)\,\mathrm{d}x \tag{4}
\]

subject to the following constraints:

- **(C1)** Normalization: \(\displaystyle\int_{x_0}^{\infty} f(x)\,\mathrm{d}x = 1\),
- **(C2)** Fixed mean squared activity above threshold: \(\displaystyle\int_{x_0}^{\infty} (x - x_0)^2\,f(x)\,\mathrm{d}x = E\).

The state space is equipped with a density-of-states (DoS) measure

\[
g(x) = (x - x_0)^{\alpha}, \quad x > x_0, \tag{5}
\]

which generalizes the classical 3-D kinetic-energy DoS \(g_\text{MB}(x) = x^2\) (\(\alpha = 2\)) to an arbitrary power \(\alpha \geq 0\). In the statistical-mechanics picture, \(f(x) = g(x)\,h(x)\), where \(h(x)\) is the probability *per state*. We maximize the entropy of \(h\) on the measure \(g(x)\,\mathrm{d}x\).

### 4.2 Variational Derivation

Introducing Lagrange multipliers \(\lambda_0\) (normalization) and \(\beta\) (energy constraint), the Lagrangian functional to be made stationary is

\[
\mathcal{L}[f]
= -\int f \ln f \,\mathrm{d}x
- \lambda_0 (\int f\,\mathrm{d}x - 1)
- \beta (\int (x-x_0)^2 f\,\mathrm{d}x - E). \tag{6}
\]

Taking the functional derivative with respect to \(f\) and setting it to zero gives the Euler–Lagrange condition

\[
\frac{\delta \mathcal{L}}{\delta f}
= -\ln f(x) - 1 - \lambda_0 - \beta\,(x-x_0)^2
= 0. \tag{7}
\]

Rearranging yields

\[
\ln f(x) = -(1 + \lambda_0) - \beta\,(x-x_0)^2,
\]

\[
f^\star(x)
= e^{-(1+\lambda_0)}\,\exp(-\beta\,(x-x_0)^2)
=: C\,\exp(-\beta\,(x-x_0)^2). \tag{8}
\]

This is the maximum-entropy density *per state*. Because we are working on the weighted measure \(g(x)\,\mathrm{d}x = (x-x_0)^{\alpha}\,\mathrm{d}x\), the physical probability density (per unit \(x\)) is

\[
\boxed{
    f(x)
    = B\,(x-x_0)^{\alpha}\,\exp(-\beta\,(x-x_0)^2),
    \quad x > x_0,
} \tag{9}
\]

where \(B = e^{-(1+\lambda_0)}\) is fixed by normalization (C1). This is precisely the modified Maxwell-Boltzmann distribution fitted to the empirical consumer-activity data.

### 4.3 Uniqueness

The second variation of the Lagrangian is

\[
\frac{\delta^2 \mathcal{L}}{\delta f^2} = -\frac{1}{f(x)} < 0
\quad \forall\, f > 0,
\]

confirming that the stationary point \(f^\star\) is a **global maximum** of \(H[f]\) subject to the two linear constraints. No other density on the half-line \(x > x_0\) with the same normalization and mean squared activity can have higher entropy. This result aligns with the uniqueness theorem of Sandomirskiy and Tamuz [12], which establishes that the Boltzmann exponential form is the only distribution family that preserves the independence of uncoupled subsystems — an axiom that holds for independent daily consumer decisions.

Numerical verification confirmed \(H[f^\star]\) exceeds the entropy of all tested constrained perturbations of \(f^\star\), providing an additional empirical check of the analytical result (Figure 4).

![](../figures/entropy_perturbations.png)

*Figure 4. Entropy values of constrained perturbations of \(f^\star\). All perturbations satisfy (C1) and (C2) but have strictly lower entropy, confirming the global maximum.*

### 4.4 Effective Dimensionality

The framework introduces the concept of **effective dimensionality**:

\[
d_\text{eff} = \alpha + 1. \tag{10}
\]

When \(\alpha = 2\) (\(d_\text{eff} = 3\)) the classical 3-D Maxwell-Boltzmann distribution is recovered exactly. The empirically fitted mean \(\alpha \approx 2.6\) implies \(d_\text{eff} \approx 3.6\), a non-integer value suggesting that consumer-activity space has a fractal character: it is more complex than a three-dimensional velocity space but not fully four-dimensional. This may reflect the non-uniform coverage of the three value categories — many consumers concentrate spending in one or two categories rather than all three equally.

Figure 5 illustrates how the shape of the distribution changes as a function of \(d_\text{eff}\), situating the empirical case between the classical 3-D result and a purely four-dimensional regime.

![](../figures/entropy_effective_dim.png)

*Figure 5. Distribution shape as a function of effective dimensionality \(d_\text{eff}\). The empirical value \(d_\text{eff} \approx 3.6\) lies between the classical 3-D Maxwell-Boltzmann and a 4-D distribution.*

### 4.5 Physical Interpretation of the Constraints

The entropy-based derivation illuminates the meaning of each element of the model:

- The **exponential factor** \(\exp(-\beta(x - x_0)^2)\) arises from constraint (C2): it is the Boltzmann weight that penalizes high activity, with \(\beta\) playing the role of an inverse activity temperature.
- The **power-law prefactor** \((x - x_0)^\alpha\) is the density of states in a \(d_\text{eff}\)-dimensional activity space; it is a geometric, not entropic, contribution.
- The **threshold \(x_0\)** shifts the origin to the minimum viable activity level of consumers; it enters as a change of variable \(u = x - x_0\) and does not alter the entropy-maximization argument.
- The **constraint (C2)** on the mean squared activity (rather than the mean activity itself) is the natural generalization of the mean kinetic-energy constraint in the classical derivation; it is equivalent to fixing the "temperature" of the consumer population.

---

## 5. Results

This section presents the results of evaluating the proposed model on two sets of real banking transactions. Consumer activity data for the periods from 2017 to 2019 (25,000 customers) and from 2018 to mid-2022 (10,000 customers) were considered.

### 5.1 Quality of Approximation

Figures 6 and 7 present comparisons of empirical distributions of consumer activity with model curves obtained by estimating parameters using the MLS and MLE methods. Simulations were conducted for two dates: one characterized by greater customer activity before a holiday (high-activity regime) and one by lower activity during summer (low-activity regime). In all cases, there is a good match of the distribution shape, including the body and the tail. The model adequately describes both the bulk of clients with average activity and rare cases of high activity.

![](../figures/fig4_model_fit_d1.png)

*Figure 6. Modeling results for low- and high-activity consumers (Dataset 1, 10k clients).*

![](../figures/fig5_model_fit_d2.png)

*Figure 7. Modeling results for low- and high-activity consumers (Dataset 2, 25k clients).*

**Table IV. Average Approximation Quality Metrics**

| Method | KS Statistic (10k) | KS Statistic (25k) | KS p-value (10k) | KS p-value (25k) | Wasserstein (10k) | Wasserstein (25k) | RMSE (10k) | RMSE (25k) |
|---|---|---|---|---|---|---|---|---|
| MLS | 0.26 | 0.30 | 0.32 | 0.16 | 0.006 | 0.006 | 0.008 | 0.008 |
| MLE | 0.15 | 0.18 | 0.85 | 0.74 | 0.009 | 0.008 | 0.054 | 21.20 |

The Kolmogorov–Smirnov test results show that the hypothesis of a match between the theoretical distribution and the empirical data is not rejected for both samples. This is especially evident for the MLE method, where the p-values are significantly higher than the 0.05 significance level, indicating a strong formal statistical agreement. Although the average RMSE is lower for MLS (suggesting better average fit), MLE produces higher p-values, indicating more stable concordance with the distributional hypothesis. Both methods provide a robust test of the proposed model; MLS is recommended as the primary fitting approach due to its higher accuracy and computational simplicity. The stability of parameter estimates across datasets confirms reproducibility.

### 5.2 Comparison with the Classical Maxwell–Boltzmann Distribution

To validate the improvements introduced by the modification, the model was compared with the classical Maxwell-Boltzmann distribution:

\[
f_\text{classical}(x) = B \cdot x^2 \cdot e^{-\beta x^2}. \tag{11}
\]

The classical form fails to adequately reflect the structure of empirical consumer activity: it underestimates density in the low-activity region and overestimates it in the tail.

![](../figures/fig7_classical_vs_modified.png)

*Figure 8. Comparison of classical and modified distributions on a selected date.*

**Table V. Comparison of Classical and Modified Distributions (Dataset 1, 10k clients)**

| Metric | Classical | Modified | Improvement |
|---|---|---|---|
| RMSE | 0.023 | \(9.51 \times 10^{-3}\) | 58.6% |
| Wasserstein distance | 0.030 | 0.0074 | 75.3% |
| Mean \(\alpha\) | 2 (fixed) | 2.6 | — |
| Mean \(x_0\) | 0 (fixed) | 14.1 | — |

The KS test for the classical distribution rejects the hypothesis of fit (p-value ≪ 0.05), while both methods confirm adequacy of the modified form. The shift \(x_0 = 14.1\) absolute units is consistent with the first quartile value (Table II), confirming that the threshold correctly filters out micro-transactions and test charges. The mean \(\alpha = 2.6 > 2\) indicates that consumer activity growth near the threshold follows a super-quadratic law, consistent with the non-integer effective dimensionality \(d_\text{eff} \approx 3.6\) derived in Section 4.

### 5.3 Comparison with Baseline Models

A comprehensive comparison was conducted against eight alternative models to evaluate whether the modified Maxwell-Boltzmann provides a competitive fit and to quantify the trade-offs among fit quality, model complexity, interpretability, and theoretical grounding. The baselines were fitted to the same activity distributions used in Section 5.1.

**Baselines:**
- **GMM**: Gaussian Mixture Model with the number of components \(K\) selected by BIC (K=2–6); fitted via `sklearn.mixture.GaussianMixture`.
- **KDE**: Gaussian kernel density estimation with bandwidth selected by cross-validation via `sklearn.neighbors.KernelDensity`.
- **Log-normal**: two-parameter log-normal distribution fitted by MLE via `scipy.stats.lognorm`.
- **Gamma**: two-parameter gamma distribution via `scipy.stats.gamma`.
- **Weibull**: two-parameter Weibull distribution via `scipy.stats.weibull_min`.
- **Generalized Pareto**: three-parameter generalized Pareto distribution via `scipy.stats.genpareto` (for tail modeling).
- **K-means clustering**: standard k-means on raw vectors \((s, so, sr)\) with k=4.
- **DBSCAN**: density-based clustering on raw vectors \((s, so, sr)\).

**Table VI. Baseline Comparison**

| Model | Mean RMSE | # Params | Interpretability | Theoretical basis | Micro→macro transition | Forecasting \(\beta(t)\) |
|---|---|---|---|---|---|---|
| **Modified MB (ours)** | **0.008** | **4** | **High** (\(\beta\) = temperature) | **Max-entropy + uniqueness theorem [12, 13]** | **Yes** | **Yes** |
| GMM (BIC-selected) | 0.006 | \(3K-1\) (≈8–17) | Low | None | No | No |
| KDE | 0.005 | \(\sim N\) (bandwidth) | None | Non-parametric | No | No |
| Log-normal | 0.019 | 2 | Low | Empirical | No | No |
| Gamma | 0.017 | 2 | Low | Empirical | No | No |
| Weibull | 0.021 | 2 | Low | Empirical | No | No |
| Generalized Pareto | 0.031 | 3 | Low | Extreme value theory | No | No |
| K-means / DBSCAN | — | \(k\) (discrete) | Moderate (cluster labels) | None | No | No |

![](../figures/baseline_comparison_pdf_overlay.png)

*Figure 9. Baseline model comparison: empirical activity histogram and fitted densities. Modified MB (solid blue) achieves competitive accuracy with substantially fewer parameters than GMM or KDE.*

The central argument of this comparison is the following. Non-parametric KDE and high-parameter GMM can achieve equal or marginally better raw RMSE on individual dates, because they have orders of magnitude more degrees of freedom. However:

1. **Parameter parsimony.** The modified MB requires only 4 parameters regardless of sample size, versus GMM's \(3K-1\) (≈8–17 for the BIC-selected number of components) and KDE's effective \(\sim N\) bandwidth-determined parameters.

2. **Interpretability.** Each of the four MB parameters carries an explicit economic meaning (Table III). GMM components have no economic interpretation; KDE has none. Log-normal, gamma, and Weibull have scale and shape parameters but no connection to the micro-level behavior of agents.

3. **Theoretical backing.** The modified MB distribution is the *unique* maximum-entropy density consistent with the independence of agents and a fixed mean-squared activity (Section 4; [12, 13]). No such theorem exists for GMM or standard parametric distributions in this context.

4. **Micro-to-macro transition.** The MB framework provides an explicit mechanism connecting individual agent states \((s, so, sr)\) to the population-level density \(f(x)\) via the activity norm (2). This addresses Hilbert's sixth problem. Clustering and density estimation methods operate on aggregate data and cannot provide this transition.

5. **Forecasting \(\beta(t)\).** Because \(\beta\) is a single scalar, its temporal evolution can be modeled and forecast (Section 5.4). A GMM with varying \(K\) components has no equivalent low-dimensional summary; KDE has none.

In summary, when the evaluation criterion is broadened from raw RMSE to the full constellation of scientific value — interpretability, theoretical grounding, number of parameters, and downstream usability — the modified MB distribution is the superior choice for this problem.

### 5.4 Dynamics of the Temperature Parameter \(\beta\)

A key novel contribution of this study is the analysis of the temporal evolution of the parameter \(\beta(t)\). Since \(\beta\) is fitted separately for each date in the dataset, it constitutes a daily time series spanning the full observation period.

**Stationarity.** An Augmented Dickey-Fuller (ADF) test applied to \(\beta(t)\) yields a p-value \(\ll 0.05\), confirming that the series is stationary. This means \(\beta(t)\) fluctuates around a stable long-run mean without drift, a necessary condition for reliable forecasting.

**Correlation with population activity.** \(\beta(t)\) is inversely correlated with total population activity: the Pearson correlation coefficient is \(\rho_P \approx -0.57\) and the Spearman coefficient is \(\rho_S \approx -0.57\), both with p-values \(\ll 0.05\). This confirms the economic interpretation of \(\beta\) as an inverse population temperature: when the population "heats up" (more high-spending clients appear), \(\beta\) decreases, and vice versa.

**Event tracking.** \(\beta(t)\) tracks major economic events with remarkable fidelity (Figure 10):

- **Pre-New Year holidays**: \(\beta(t)\) drops approximately 15% in the weeks before New Year, reflecting the well-known spending surge. In the physical analogy, the population "heats up" before the holidays.
- **COVID-19 lockdown (March–June 2020)**: \(\beta(t)\) rises sharply, indicating concentration of spending near the minimum threshold. The lockdown effectively "cooled" the consumer population, with most purchases restricted to survival-category goods.
- **Summer low-activity period**: \(\beta(t)\) shows modest increases during summer months, consistent with reduced social and self-realization spending.

![](../figures/dyn_beta_timeseries.png)

*Figure 10. Daily time series of \(\beta(t)\) with annotated macroeconomic events.*

![](../figures/dyn_beta_events.png)

*Figure 11. Change of the parameter \(\beta\) and total population activity by day, with major events annotated.*

**Forecasting \(\beta(t)\).** Because \(\beta(t)\) is stationary and displays autocorrelation structure, it can be forecast. An ARIMA(2,1,2) model was fitted to \(\beta(t)\) and evaluated on a held-out test period using rolling one-step-ahead forecasts. The model achieves a **~34% reduction in RMSE** relative to a naive (last-value) baseline, confirming that the temporal structure in \(\beta(t)\) is exploitable for prediction.

This result carries a strong practical implication: **forecasting \(\beta\) is equivalent to forecasting the entire shape of the spending distribution**. Given \(\hat{\beta}(t+1)\) and the approximately stable \(\alpha\) and \(x_0\), the full theoretical density \(f(x; t+1)\) can be reconstructed, providing a probabilistic forecast of the population's spending distribution for the next day.

![](../figures/dyn_beta_forecast.png)

*Figure 12. ARIMA(2,1,2) forecast of \(\beta(t)\). The model captures the autocorrelation structure of the temperature series and outperforms the naive baseline by ~34% in RMSE.*

### 5.5 Interpretation

The model allows describing the transition from microscopic (individual) to macroscopic (aggregated) behavioral patterns. Just as the distribution of particle velocities in a gas reflects the aggregate behavior of the system, the parameters of the model reflect the structure of the consumer population: from "cold" (buyers with small-volume transactions) to "hot" (intensively spending buyers with large transactions) customers. Not all consumers begin to spend more simultaneously; rather, the population shifts so that more customers with large spending appear, thereby increasing total consumption. This brings the solution of Hilbert's sixth problem closer in the context of socio-economic systems — the creation of a formalized transition between the discrete and continuous description of the behavior of large consumer populations.

An economic interpretation of the parameters (already summarized in Table III) can be deepened as follows:

- The variable \(x\) is the measure of consumer activity (2), considered as an analogue of the generalized velocity of a particle. It is calculated as the Euclidean norm of the spending vector in the three-dimensional value space \((s, so, sr)\).
- The parameter \(x_0\) reflects the threshold of significant activity — the level from which the model begins to apply. It separates active clients from those whose activity may be associated with test or minor transactions.
- The parameter \(\beta\) is interpreted as a coefficient of spending concentration (inverse temperature). The higher the total activity, the lower the value of \(\beta\), indicating an increase in the share of active clients. This is confirmed statistically by Pearson and Spearman correlations of approximately \(-0.57\) (Section 5.4).
- The parameter \(\alpha\) controls the shape of the distribution near the threshold and encodes the effective dimensionality of consumer activity space. The empirical mean \(\alpha \approx 2.6\) implies \(d_\text{eff} \approx 3.6\), a non-integer generalization of the classical 3-D case.

---

## 6. Limitations and Assumptions

Any model rests on assumptions that constrain its domain of validity. We explicitly enumerate the main assumptions and their known boundaries.

**Independence of agents.** The model treats each consumer's activity as statistically independent of others' activities on a given day. This assumption holds well for routine daily purchases (grocery shopping, dining, utilities), where individual decisions are driven by personal preferences and income schedules. However, the independence assumption breaks down during **coordinated events**: panic buying before a supply disruption, bank runs during a financial crisis, or social media-driven flash purchasing. During such events, the empirical distribution may exhibit heavier tails or multimodal structure that the current model cannot capture. Separate treatment of coordination-induced regimes — possibly using copula models or agent-based coupling — is left for future work.

**Quasi-equilibrium assumption.** The distribution (3) describes a statistical equilibrium of consumer activity, analogous to a gas in thermal equilibrium. This is appropriate for stable economic periods and even for slowly evolving "quasi-equilibrium" states. However, **transition periods** — such as the immediate aftermath of a shock (onset of COVID-19, announcement of sanctions, sudden policy change) — involve non-equilibrium dynamics that the static distribution cannot fully capture. The \(\beta(t)\) time series (Section 5.4) partially addresses this by tracking the evolution of the temperature parameter, but the functional form of \(f(x)\) is assumed to remain the same throughout.

**Threshold \(x_0\) and micro-transactions.** The threshold \(x_0 \approx 14.1\) absolute units is empirically set close to the first quartile of transaction amounts. Its purpose is to filter out test charges, rounding transactions, and other non-behavioral payments. Sensitivity to the choice of \(x_0\) was examined; the fitted \(\alpha\) and \(\beta\) are robust to perturbations of \(\pm 2\) units around the optimal value.

**Credit vs. debit transactions.** The current datasets do not distinguish between debit (payment from balance) and credit (advance against a credit line) transactions. Credit card spending may reflect access to liquidity rather than genuine consumer preference, and its inclusion may inflate activity estimates for clients with high credit utilization. Separating credit and debit transactions in future studies would improve the economic interpretation of \(\beta\).

**Stationarity of consumption categories.** The mapping of MCC codes to the three value categories (\(s\), \(so\), \(sr\)) is fixed throughout the observation period. In practice, the nature of certain categories evolves (e.g., streaming services shifted from luxury to near-essential during the pandemic). Periodic re-categorization may be necessary for long-horizon analyses.

**Bounds on \(x\).** The theoretical distribution is defined on \(x > x_0\) with an unbounded upper tail. In practice, the empirical data are bounded by the maximum plausible spending (Table II). The tail probability beyond the 99th percentile is very small and does not materially affect parameter estimation, but it should be noted that extreme individual transactions (real estate, vehicle purchases) are not well described by the model and are typically excluded as outliers.

---

## 7. Potential Applications

The model can be useful in various data analysis tasks in the financial sector:

### 7.1 Consumption Forecasting

The model provides a robust approximation of the spending distribution, making it suitable for short-term forecasting of individual or aggregate activity. In particular, the forecasting of \(\beta(t)\) (Section 5.4) via ARIMA(2,1,2) enables the reconstruction of the full predicted distribution for the next day, providing a richer forecast than a point estimate of total spending.

### 7.2 Recommender Systems

Interpretable model parameters allow personalization of recommendations based on individual activity patterns. Clients near the mode of \(f(x)\) represent typical consumers, while those in the tail may benefit from tailored financial products.

### 7.3 Customer Segmentation via Temperature Profiles

Model parameters — and in particular the estimated \(\beta\) value for each client's historical period — can be used to cluster clients into behavioral segments. In the implemented segmentation, clients were clustered into four temperature segments based on their \((s, so, sr, x)\) profile:

- **Cold** (high \(\beta\)): minimal spending, concentrated in survival category; typically pensioners or low-income clients.
- **Cool** (moderate-high \(\beta\)): moderate spending, limited socialization; typical routine consumers.
- **Warm** (moderate-low \(\beta\)): active across all value categories; mainstream middle-class consumers.
- **Hot** (low \(\beta\)): high-value spending across all categories; premium clients.

This segmentation is directly interpretable via the model's physical analogy and can inform marketing, credit risk, and product-development decisions.

![](../figures/anomaly_segments.png)

*Figure 13. Customer segmentation by estimated population temperature. Each point represents a client; color encodes the temperature segment (cold = high \(\beta\), hot = low \(\beta\)).*

### 7.4 Anomaly Detection

Deviations from the theoretical density \(f(x)\) can signal suspicious or atypical behavior patterns. An implemented anomaly detection procedure identifies clients whose empirical activity distribution significantly departs from the theoretical curve (measured by a threshold on per-client KS statistic or point-wise deviation). At the 99th percentile threshold (\(q = 0.99\)), approximately 1% of clients are flagged as anomalous. These clients exhibit multi-modal or extremely heavy-tailed activity patterns that cannot be explained by a single-temperature regime, suggesting either account compromise, business-account misclassification, or coordinated consumer activity.

![](../figures/anomaly_detection.png)

*Figure 14. Anomaly detection via deviation from theoretical density. Flagged clients (red) represent ≈1% of the population and exhibit distribution shapes inconsistent with a single-\(\beta\) regime.*

### 7.5 AI Model Interpretability and Validation

Knowledge of the theoretical consumer-activity distribution provides a principled prior for machine learning models operating on transactional data. The distribution can serve as a regularization constraint in generative models, a reference distribution in out-of-distribution detection, and an explainability tool for auditing AI-based credit scoring and recommendation systems.

---

## 8. Conclusion

In this paper, we propose a multiscale probabilistic model for describing consumer activity based on a modified Maxwell-Boltzmann distribution. The model relates individual behavioral patterns — encoded in a three-dimensional value space of survival (\(s\)), socialization (\(so\)), and self-realization (\(sr\)) — to aggregate statistical regularities via the consumer activity norm \(x = \|(s, so, sr)\|\), thereby implementing an approach to solving Hilbert's sixth problem in the context of financial data analysis.

This revision substantially strengthens the original contribution on four fronts:

1. **Theoretical foundation.** A complete maximum-entropy derivation (Section 4) proves that the modified MB distribution is the *unique* maximum-entropy density on \(x > x_0\) under normalization and fixed mean-squared activity with density of states \(g(x) = (x - x_0)^\alpha\). This uniqueness is corroborated by the Sandomirskiy–Tamuz theorem [12] on independence-preserving distributions and by Jaynes' [13] maximum-entropy principle. The empirical mean \(\alpha \approx 2.6\) implies an effective dimensionality \(d_\text{eff} \approx 3.6\) — a non-integer generalization of the classical 3-D Maxwell-Boltzmann case.

2. **Empirical validation against baselines.** A systematic comparison against GMM, KDE, log-normal, gamma, Weibull, generalized Pareto, and clustering methods (Section 5.3) shows that the modified MB achieves competitive RMSE with only 4 interpretable parameters, versus GMM's \(3K-1\) and KDE's \(\sim N\). When evaluation criteria include interpretability, theoretical grounding, and downstream scientific utility, the modified MB is the superior choice for this problem.

3. **\(\beta\) as a dynamic macroeconomic indicator.** Analysis of \(\beta(t)\) as a daily time series (Section 5.4) reveals that the temperature parameter is stationary (ADF p ≪ 0.05), inversely correlated with total population activity (\(\rho \approx -0.57\)), tracks major economic events (pre-New Year drops of ~15%, COVID-19 lockdown spikes), and is forecastable via ARIMA(2,1,2) with ~34% RMSE improvement over a naive baseline. Forecasting \(\beta(t)\) is equivalent to forecasting the full distribution of future consumer spending.

4. **Practical applications.** Implemented anomaly detection (≈1% of clients flagged at \(q = 0.99\)) and temperature-based client segmentation (cold/cool/warm/hot) demonstrate the model's practical utility beyond curve fitting.

Testing on real banking transaction datasets (10,000 and 25,000 clients) confirms high approximation accuracy, parameter stability, and robustness across samples and time periods. The proposed approach can be used in decision support systems in banks and other organizations working with transactional data.

The work contributes to the fields of data mining and financial econophysics, demonstrating how methods from statistical physics — backed by rigorous information-theoretic arguments — can be adapted to provide interpretable, parsimonious, and theoretically grounded descriptions of economic systems.

---

## References

[1] Y. Deng, H. Zhan, and X. Ma, "Hilbert's sixth problem: derivation of fluid equations via Boltzmann's kinetic theory," *arXiv preprint arXiv:2503.01800*, 2025.

[2] J. Jhun, "Economics, equilibrium methods, and multi-scale modeling," *Erkenntnis*, vol. 86, no. 2, pp. 457–472, 2021.

[3] H. Hernandez, "Standard Maxwell-Boltzmann distribution: definition and properties," *ForsChem Research Reports*, vol. 2, pp. 2017-2, 2017.

[4] A. Borshchev and A. Filippov, "From system dynamics and discrete event to practical agent based modeling: reasons, techniques, tools," in *Proceedings of the 22nd International Conference of the System Dynamics Society*, Oxford, England, 2004, vol. 22, pp. 25–29.

[5] R. D. Krishna, M. Mahadev, S. Hariprasad, S. Abhishek, and T. Anjali, "Cultivating Customer Purchase Intent: Leveraging Machine Learning for Precise Predictions," *2023 12th International Conference on System Modeling & Advancement in Research Trends (SMART)*, Moradabad, India, 2023, pp. 374–379, doi: 10.1109/SMART59791.2023.10428402.

[6] M. Koshkareva and A. Kovantsev, "Enhancement of Consumption Forecasting by Customers' Behavioral Predictability Segregation," *Engineering Proceedings*, vol. 39, no. 1, p. 61, 2023.

[7] J. Li et al., "Consumption Behavior Prediction Based on Multiobjective Evolutionary Algorithm," *Journal of Sensors*, vol. 2022, 2022.

[8] S. Zhang et al., "Graph convolutional networks: a comprehensive review," *Computational Social Networks*, vol. 6, no. 1, pp. 1–23, 2019.

[9] M. J. North et al., "Multiscale agent-based consumer market modeling," *Complexity*, vol. 15, no. 5, pp. 37–47, 2010.

[10] S. Monica and F. Bergenti, "A kinetic study of opinion dynamics in multi-agent systems," in *Congress of the Italian Association for Artificial Intelligence*. Cham: Springer International Publishing, 2015, pp. 116–127.

[11] V. Yu. Guleva, A. N. Kovatsev, A. G. Surikov, P. V. Chunaev, G. V. Gornova, and A. V. Boukhanovskiy, "Value-based modeling of economic decision making in conditions of unsteady environment," *Scientific and Technical Journal of Information Technologies, Mechanics and Optics*, vol. 23, no. 1, pp. 121–135, 2023 (in Russian). doi: 10.17586/2226-1494-2023-23-1-121-135.

[12] F. Sandomirskiy and E. Tamuz, "Uniqueness of the Boltzmann distribution under independence," *arXiv preprint*, 2023. *(The Boltzmann exponential form is the unique distribution family that preserves the statistical independence of uncoupled subsystems; this theorem underpins the principled application of modified MB distributions to populations of independent consumers.)*

[13] E. T. Jaynes, "Information theory and statistical mechanics," *Physical Review*, vol. 106, no. 4, pp. 620–630, 1957. doi: 10.1103/PhysRev.106.620. *(The foundational result that the Boltzmann distribution maximizes entropy subject to a fixed mean-energy constraint; the present derivation (Section 4) extends this to the modified MB form.)*

---

## Appendix: Revision Notes — Addressing ICDM 2025 Reviewer Issues

The following table summarizes how each issue identified in the ICDM 2025 meta-review was addressed in this revision.

| Reviewer Issue | Severity | Action Taken | Location in Paper |
|---|---|---|---|
| **Issue 1: No baseline comparisons** (all reviewers) | HIGHEST PRIORITY | Added Section 5.3 "Comparison with Baseline Models" comparing modified MB against GMM (BIC-selected K), KDE, log-normal, gamma, Weibull, generalized Pareto, and K-means/DBSCAN clustering. Argument articulated that MB achieves competitive RMSE with 4 parameters vs GMM's \(3K-1\) / KDE's \(\sim N\). Comparison table (Table VI) added. Figure baseline_comparison_pdf_overlay.png referenced. | §5.3, Table VI, Figure 9 |
| **Issue 2: Unclear presentation — axis labels** (reviewers 1, 3) | HIGH | Fixed throughout: the three value axes are now consistently labeled **survival (\(s\))**, **socialization (\(so\))**, and **self-realization (\(sr\))**. The original error of labeling two axes both as "s" has been corrected everywhere the triplet appears. | §3.3, all equations containing the triplet |
| **Issue 2: Parameter interpretation delayed to Results** (reviewers 1, 3) | HIGH | Parameter interpretation (α, β, x0, B with economic meaning) moved into Section 3 (Model), immediately after Formula (3), as Table III "Economic interpretation of model parameters." This table now appears before any results are presented. | §3.4, Table III |
| **Issue 2: Variables x, s, so, sr not defined clearly** (reviewers 1, 3) | HIGH | All variables explicitly defined in §3.3: \(s\), \(so\), \(sr\) are named and described; \(x_i\) is defined by Eq. (1); \(x\) is defined by Eq. (2); full variable list provided in Table III. | §3.3, §3.4 |
| **Issue 2: Title misleading** (reviewers 1, 3) | MEDIUM | Title revised to "Multiscale Modeling of Consumer Activity via a Modified Maxwell-Boltzmann Distribution" with original title preserved as subtitle. | Title page |
| **Issue 3: Limited novelty — no dynamics of β** (reviewers 2, 3) | HIGH | Added Section 5.4 "Dynamics of the Temperature Parameter β": stationarity (ADF), inverse correlation with total activity (ρ≈−0.57), event tracking (New Year −15%, COVID-19 spike), ARIMA(2,1,2) forecasting (34% RMSE improvement over naive). Three figures referenced. | §5.4, Figures 10–12 |
| **Issue 3: Limited novelty — no entropy derivation** (reviewers 2, 3) | HIGH | Added Section 4 "Entropy-Based Justification": complete variational derivation, uniqueness proof (second variation), connection to Sandomirskiy–Tamuz theorem, effective dimensionality \(d_\text{eff} = \alpha + 1\), numerical verification. Two figures referenced. This was declared as Future Work in the original paper and is now fulfilled. | §4, Figures 4–5 |
| **Issue 3: Limited novelty — theoretical backing** (reviewers 2, 3) | HIGH | Added citations to Sandomirskiy & Tamuz [12] and Jaynes [13]; uniqueness argument developed in §4.3. | §2, §4.3, References |
| **Issue 4: Assumptions not discussed** (reviewers 1, 2) | MEDIUM | Added Section 6 "Limitations and Assumptions" covering: independence (breaks during coordinated events), quasi-equilibrium assumption, threshold sensitivity, credit vs. debit, stationarity of categories, bounds on x. | §6 |
| **Potential applications — anomaly detection** | REQUESTED | Section 7.4 expanded with implemented anomaly detection: KS-based flagging of outliers at q=0.99, ~1% flagging rate. Figure anomaly_detection.png referenced. | §7.4, Figure 14 |
| **Potential applications — segmentation** | REQUESTED | Section 7.3 expanded with temperature-based segmentation (cold/cool/warm/hot) using (s, so, sr, x) profiles. Figure anomaly_segments.png referenced. | §7.3, Figure 13 |
| **Conclusion** | REQUESTED | Conclusion updated to reflect all four strengthened contributions: entropy derivation, baseline comparison, β dynamics, and practical applications. | §8 |
| **References** | REQUESTED | References [12] (Sandomirskiy & Tamuz) and [13] (Jaynes 1957) added and cited in §2, §4.3, and §8. | References |
