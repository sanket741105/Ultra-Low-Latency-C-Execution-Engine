#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hft::strategy {

struct OlsResult {
    double alpha = 0.0;
    double beta = 1.0;  // Hedge ratio gamma in Z_t = Y_t - beta * X_t - alpha
    double r_squared = 0.0;
    std::vector<double> residuals;
};

struct AdfResult {
    double t_statistic = 0.0;
    double critical_1pct = -3.90;   // Engle-Granger two-step 1% critical value
    double critical_5pct = -3.34;   // Engle-Granger two-step 5% critical value
    double critical_10pct = -3.04;  // Engle-Granger two-step 10% critical value
    bool cointegrated_5pct = false;
};

/// Fits Ordinary Least Squares Y_t = alpha + beta * X_t + eps_t (Engle-Granger Step 1).
[[nodiscard]] inline OlsResult fit_ols(
    const std::vector<double>& y, const std::vector<double>& x) {
    const std::size_t n = std::min(y.size(), x.size());
    if (n < 3) {
        throw std::invalid_argument("OLS requires at least 3 observations");
    }

    const double n_d = static_cast<double>(n);
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_x += x[i];
        sum_y += y[i];
    }
    const double mean_x = sum_x / n_d;
    const double mean_y = sum_y / n_d;

    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mean_x;
        const double dy = y[i] - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }

    OlsResult res;
    res.beta = (sxx > 1e-18) ? (sxy / sxx) : 0.0;
    res.alpha = mean_y - res.beta * mean_x;

    res.residuals.resize(n);
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = y[i] - (res.alpha + res.beta * x[i]);
        res.residuals[i] = r;
        sse += r * r;
    }
    res.r_squared = (syy > 1e-18) ? (1.0 - sse / syy) : 0.0;
    return res;
}

namespace detail {

/// Solves symmetric/general linear system A * x = b via Gaussian elimination with partial pivoting.
[[nodiscard]] inline bool solve_linear_system(
    std::vector<std::vector<double>> a,
    std::vector<double> b,
    std::vector<double>& x_out) {
    const std::size_t m = b.size();
    for (std::size_t col = 0; col < m; ++col) {
        std::size_t pivot = col;
        double max_val = std::abs(a[col][col]);
        for (std::size_t row = col + 1; row < m; ++row) {
            if (std::abs(a[row][col]) > max_val) {
                max_val = std::abs(a[row][col]);
                pivot = row;
            }
        }
        if (max_val < 1e-15) {
            return false;
        }
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(b[pivot], b[col]);
        }
        const double inv_diag = 1.0 / a[col][col];
        for (std::size_t row = col + 1; row < m; ++row) {
            const double factor = a[row][col] * inv_diag;
            for (std::size_t k = col; k < m; ++k) {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    x_out.assign(m, 0.0);
    for (std::size_t i = m; i-- > 0;) {
        double sum = b[i];
        for (std::size_t k = i + 1; k < m; ++k) {
            sum -= a[i][k] * x_out[k];
        }
        x_out[i] = sum / a[i][i];
    }
    return true;
}

/// Inverts a small k x k matrix using Gauss-Jordan elimination.
[[nodiscard]] inline bool invert_matrix(
    std::vector<std::vector<double>> a,
    std::vector<std::vector<double>>& inv_out) {
    const std::size_t n = a.size();
    inv_out.assign(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) inv_out[i][i] = 1.0;

    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double max_val = std::abs(a[col][col]);
        for (std::size_t row = col + 1; row < n; ++row) {
            if (std::abs(a[row][col]) > max_val) {
                max_val = std::abs(a[row][col]);
                pivot = row;
            }
        }
        if (max_val < 1e-15) return false;
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(inv_out[pivot], inv_out[col]);
        }
        const double inv_diag = 1.0 / a[col][col];
        for (std::size_t k = 0; k < n; ++k) {
            a[col][k] *= inv_diag;
            inv_out[col][k] *= inv_diag;
        }
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = a[row][col];
            for (std::size_t k = 0; k < n; ++k) {
                a[row][k] -= factor * a[col][k];
                inv_out[row][k] -= factor * inv_out[col][k];
            }
        }
    }
    return true;
}

}  // namespace detail

/// Augmented Dickey-Fuller (ADF) unit-root test on regression residuals (Engle-Granger Step 2):
/// delta_z[t] = c + gamma * z[t-1] + sum_{k=1..lags} phi_k * delta_z[t-k] + eps[t]
[[nodiscard]] inline AdfResult adf_test(
    const std::vector<double>& residuals, std::size_t lags = 1) {
    if (residuals.size() <= lags + 10) {
        throw std::invalid_argument("Insufficient observations for ADF test");
    }

    const std::size_t start = lags + 1;
    const std::size_t num_obs = residuals.size() - start;
    const std::size_t num_params = 2 + lags;  // [intercept, z_{t-1}, delta_z_{t-1..t-lags}]

    std::vector<std::vector<double>> xtx(num_params, std::vector<double>(num_params, 0.0));
    std::vector<double> xty(num_params, 0.0);
    std::vector<double> row(num_params, 0.0);

    for (std::size_t t = start; t < residuals.size(); ++t) {
        const double y_val = residuals[t] - residuals[t - 1];
        row[0] = 1.0;
        row[1] = residuals[t - 1];
        for (std::size_t k = 1; k <= lags; ++k) {
            row[1 + k] = residuals[t - k] - residuals[t - k - 1];
        }
        for (std::size_t i = 0; i < num_params; ++i) {
            xty[i] += row[i] * y_val;
            for (std::size_t j = 0; j < num_params; ++j) {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }

    std::vector<double> beta;
    std::vector<std::vector<double>> xtx_inv;
    AdfResult res;
    if (!detail::solve_linear_system(xtx, xty, beta) || !detail::invert_matrix(xtx, xtx_inv)) {
        return res;
    }

    double rss = 0.0;
    for (std::size_t t = start; t < residuals.size(); ++t) {
        const double y_val = residuals[t] - residuals[t - 1];
        double y_hat = beta[0] + beta[1] * residuals[t - 1];
        for (std::size_t k = 1; k <= lags; ++k) {
            y_hat += beta[1 + k] * (residuals[t - k] - residuals[t - k - 1]);
        }
        const double err = y_val - y_hat;
        rss += err * err;
    }

    const double df = static_cast<double>(num_obs - num_params);
    const double sigma2 = (df > 0.0) ? (rss / df) : 0.0;
    const double se_gamma = std::sqrt(std::max(0.0, sigma2 * xtx_inv[1][1]));
    res.t_statistic = (se_gamma > 1e-18) ? (beta[1] / se_gamma) : 0.0;
    res.cointegrated_5pct = (res.t_statistic < res.critical_5pct);
    return res;
}

}  // namespace hft::strategy
