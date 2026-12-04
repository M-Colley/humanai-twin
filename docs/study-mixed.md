# Fit a detail-level model of delayed recall

The optional analysis estimates the adjusted probability of correct unaided recall at the seven-day visit. It compares the initial personal, lexical and unaided conditions. It uses the same verified trial key and blinded adjudication rules as the paired participant summary. The model report contains aggregate results. [Study instrument and data collection](study.md) · [Analysis code](../scripts/study_mixed.py) · [Dependency lock](../scripts/study_mixed.py.lock)

## Run an analysis

```sh
uv run --locked --script scripts/study_mixed.py fit .research-output/recall-collected .research-output/scorers --adjudicator .research-output/disagreements.csv --seed 410 --draws 4000
uv run --locked --script scripts/study_mixed.py fit .research-output/recall-collected .research-output/scorers --adjudicator .research-output/disagreements.csv --seed 410 --draws 4000 --participant-slope
```

Omit `--adjudicator` to read the original `adjudicator.csv` in the scorer directory. The script-specific lock installs statsmodels and the numerical dependencies in an isolated environment. The terminal receives JSON with inclusion counts, fit diagnostics, coefficients, variance estimates and adjusted probabilities. Participant IDs, trial IDs, free responses and individual random effects remain in the private analysis process.

The paired bootstrap in `study.py analyze` measures the mean within-person difference among participants with all three resolved details in both assisted conditions at day seven. The mixed model uses all resolved day-seven details across the three conditions, including partially observed participants. Both analyses omit unresolved items. The model needs an assumption about missing outcomes, typically that the missingness is ignorable given the modeled variables and effects. Differential dropout and informative nonresponse warrant prespecified sensitivity analyses.

## Specify the model

Each adjudicated detail has a Bernoulli outcome and a logit link. The fixed terms are condition, categorical position in the initial session and exhibit set. Lexical assistance, period 1 and set A define the reference cell. The position term adjusts for period. Sequence-specific carryover would require a separate model. Every participant contributes a random intercept. Each of the nine reusable exhibit details also contributes a random intercept. The likelihood assumes conditional independence of responses given these modeled effects. Residual association among the three answers from one encounter can affect uncertainty. The item identifier combines the exhibit set and detail number. Random trial identifiers uniquely identify individual responses and serve as scoring keys.

The default model estimates independent, zero-centered Gaussian participant and item effects. The optional participant slope codes the personal condition as +0.5, the lexical condition as -0.5 and the unaided condition as 0. This specifies individual variation in the personal-minus-lexical contrast. It sets the slope and intercept correlation to zero. The two models share the same fixed effects. Each participant encountered one exhibit in each condition. The three detail responses within each exhibit provide replication within that episode. Separating a stable personal treatment response from variation specific to one participant's encounter would require repeated episodes per condition.

All fixed coefficients have independent Normal(0, 2²) priors. Each random-effect log standard deviation has a Normal(0, 0.5²) prior, so each standard deviation has prior median 1 on the logit scale. The three item effects within each named exhibit set provide limited information about item dispersion. Vary `--fixed-prior-sd` and `--log-sd-prior-sd` to examine prior sensitivity. Retain the choice of estimator, priors, slope and missingness analysis in the preregistration. [Statsmodels binomial mixed model](https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.html)

Statsmodels fits a factorized Gaussian variational posterior with L-BFGS-B. The report includes convergence, iteration count and maximum absolute objective gradient. The estimator can underestimate uncertainty when parameters are correlated. The intervals in this report are **approximate Bayesian credible intervals**. The wider study protocol asks for confidence intervals. A confirmatory study should prespecify its interval procedure and justify its operating characteristics for the planned design. [Statsmodels variational fitting](https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.fit_vb.html) · [Variational inference and approximation error](https://arxiv.org/abs/1601.00670)

## Interpret the probabilities

For each approximate posterior draw, the script predicts each condition for a new participant at each of the three periods and each of the nine administered items. It uses the posterior item intercept for each named detail. It integrates over new participant effects with 32-point Gauss-Hermite quadrature and weights the 27 period/item combinations equally. This yields a finite-item standardized probability per condition. Subtracting lexical from personal within each draw preserves the shared model components in the percentage-point contrast. The reported bounds are the 2.5th and 97.5th percentiles.

The script checks the rank of the fixed design and requires correct and incorrect outcomes. All nine target items must appear across multiple participants and conditions. At least two participants must contribute responses in both assisted conditions. The slope check also requires at least two participants with multiple resolved details in each assisted arm. A linear-programming diagnostic flags complete or quasi-separation of the fixed predictors. These checks concern estimability. Independent piloting and power or precision simulation must justify the recruitment target.

## Reproduce the synthetic fit

```sh
uv run --locked --script scripts/study_mixed.py smoke --seed 410 --draws 4000
uv run --locked --script scripts/study_mixed.py smoke --seed 410 --draws 4000 --participant-slope
```

The rehearsal creates a temporary allocation, invented responses and two artificial scorer packets. It introduces missing answers, disagreed grades, participant heterogeneity, item difficulty and two visits on day eight. It uses a generating log-odds coefficient of 0.65 for personal versus lexical assistance. The analysis resolves disagreements using the third packet. All 48 simulated participants have initial and delayed dates. The fixture supplies 405 resolved seven-day responses from 46 simulated participants and nine reusable details.

| Fit on invented data | Personal probability | Lexical probability | Personal minus lexical, percentage points | Approximate 95% credible interval, percentage points |
| --- | ---: | ---: | ---: | ---: |
| Participant and item intercepts | 0.668 | 0.608 | 5.99 | -1.56 to 13.00 |
| Intercepts and participant contrast slope | 0.667 | 0.607 | 5.95 | -1.62 to 12.98 |

Both optimizations converged with statsmodels 0.15.0. The regression tests check the fit against the fixed artificial data, repeat the seeded analysis and verify the probability calculation against known logits. These values describe the software rehearsal. No participants were recruited. [Regression tests](../tests/test_study_mixed.py)
