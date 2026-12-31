# VeccProbit: Linear-Cost Predictive Probabilities in Probit Gaussian Process Models

Predictive probabilities for probit models with Gaussian process priors,
computed as a ratio of multivariate normal probabilities following Cao,
Durante and Genton (2022)
[doi:10.1080/10618600.2022.2036614](https://doi.org/10.1080/10618600.2022.2036614)
and evaluated with the Vecchia approximation of Cao and Katzfuss (2025)
[doi:10.1080/01621459.2025.2546586](https://doi.org/10.1080/01621459.2025.2546586)
, in linear time and memory after a one-time setup. The numerator and
the denominator use the same Monte Carlo samples, which reduces the
Monte Carlo error of their ratio. Provides separation-of-variables
('VSOV') and minimax exponential tilting ('VMET') estimators,
marginal-likelihood evaluation and grid-search estimation of the
covariance hyperparameters, and optional 'OpenMP' parallelism.

## See also

Useful links:

- <https://github.com/t-momozaki/VeccProbit>

- <https://t-momozaki.github.io/VeccProbit/>

- Report bugs at <https://github.com/t-momozaki/VeccProbit/issues>

## Author

**Maintainer**: Tomotaka Momozaki <momozaki.stat@gmail.com>

Authors:

- Tomotaka Momozaki <momozaki.stat@gmail.com>
