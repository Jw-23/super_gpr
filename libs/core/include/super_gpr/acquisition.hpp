#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <super_gpr/gpr.hpp>

namespace super_gpr {

struct AcquisitionValue {
    double value = 0.0;
    double mean_derivative = 0.0;
    double deviation_derivative = 0.0;
};

class AcquisitionFunction {
public:
    AcquisitionFunction() = default;
    AcquisitionFunction(const AcquisitionFunction &) = default;
    AcquisitionFunction &operator=(const AcquisitionFunction &) = default;
    AcquisitionFunction(AcquisitionFunction &&) = default;
    AcquisitionFunction &operator=(AcquisitionFunction &&) = default;
    virtual ~AcquisitionFunction() = default;
    virtual AcquisitionValue evaluate(double mean, double standard_deviation) const = 0;
    virtual bool maximize() const { return false; }
};

class LCB final : public AcquisitionFunction {
public:
    explicit LCB(double kappa = 2.0) : kappa_(kappa) {}
    // GP-UCB-style exploration schedule growing with iteration and dimension.
    // Default beta_scale=0.2 and max_kappa=3.5 follow empirical BO practice for finite budgets.
    static LCB scheduled(double iteration, double dimensions, double delta = 0.1,
                         double beta_scale = 0.2, double max_kappa = 3.5) {
        const double t = std::max(1.0, iteration);
        const double d = std::max(1.0, dimensions);
        const double safe_delta = std::max(1e-12, std::min(0.999999, delta));
        const double safe_scale = std::max(0.0, beta_scale);
        const double pi = std::acos(-1.0);
        const double beta = 2.0 * std::log(d * t * t * pi * pi / (6.0 * safe_delta));
        const double kappa = std::sqrt(std::max(0.0, safe_scale * beta));
        return LCB(max_kappa > 0.0 ? std::min(max_kappa, kappa) : kappa);
    }
    double kappa() const { return kappa_; }
    AcquisitionValue evaluate(double mean, double standard_deviation) const override {
        return {mean - kappa_ * standard_deviation, 1.0, -kappa_};
    }

private:
    double kappa_;
};

inline double normal_pdf(double z) {
    return std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
}
inline double normal_cdf(double z) {
    return 0.5 * std::erfc(-z / std::sqrt(2.0));
}

namespace detail {

// Computes log(2*pi) constant without relying on non-standard M_PI.
inline double log_two_pi() { return std::log(2.0 * std::acos(-1.0)); }

inline double log_normal_pdf(double z) { return -0.5 * (z * z + log_two_pi()); }

// Asymptotic expansion of sqrt(pi) * x * erfcx(x) for large positive x:
// 1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6) + 105/(16x^8) - ...
inline double erfcx_mills_ratio(double x) {
    const double inv_2x2 = 0.5 / (x * x);
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 8; ++k) {
        term *= -static_cast<double>(2 * k - 1) * inv_2x2;
        sum += term;
    }
    return sum;
}

// Tail series for 1 - sqrt(pi) * x * erfcx(x) for large positive x:
// 1/(2x^2) - 3/(4x^4) + 15/(8x^6) - 105/(16x^8) + ...
inline double one_minus_erfcx_mills_ratio(double x) {
    const double inv_2x2 = 0.5 / (x * x);
    double term = inv_2x2;
    double sum = term;
    for (int k = 2; k <= 9; ++k) {
        term *= -static_cast<double>(2 * k - 1) * inv_2x2;
        sum += term;
    }
    return sum;
}

// Numerically stable log Phi(z) across the entire real line (including z << -38).
inline double log_normal_cdf(double z) {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    if (z >= 0.0) {
        return std::log1p(-0.5 * std::erfc(z * inv_sqrt2));
    }
    if (z >= -20.0) {
        return std::log(0.5 * std::erfc(-z * inv_sqrt2));
    }
    const double x = -z * inv_sqrt2;
    return log_normal_pdf(z) - std::log(-z) + std::log(erfcx_mills_ratio(x));
}

// Computes phi(z) / Phi(z) stably across the entire real line (no 0/0 underflow).
inline double inverse_mills_ratio(double z) {
    if (z >= -20.0) {
        const double cdf = normal_cdf(z);
        if (cdf <= 0.0) {
            return -z;
        }
        return normal_pdf(z) / cdf;
    }
    const double x = -z / std::sqrt(2.0);
    return (-z) / erfcx_mills_ratio(x);
}

// Computes log(h(z)) = log(z * Phi(z) + phi(z)) stably without cancellation or underflow
// (Ament et al., 2023, "Unexpected Improvements to Expected Improvement").
inline double log_ei_kernel(double z) {
    if (z > -1.0) {
        const double val = z * normal_cdf(z) + normal_pdf(z);
        return std::log(std::max(val, std::numeric_limits<double>::min()));
    }
    const double x = -z / std::sqrt(2.0);
    if (x <= 12.0) {
        const double ratio = normal_cdf(z) / normal_pdf(z);
        const double factor = 1.0 + z * ratio;
        if (factor > 1e-12) {
            return log_normal_pdf(z) + std::log(factor);
        }
    }
    return log_normal_pdf(z) +
           std::log(std::max(one_minus_erfcx_mills_ratio(x), std::numeric_limits<double>::min()));
}

inline double ei_kernel(double z) {
    if (z > -1.0) {
        return std::max(0.0, z * normal_cdf(z) + normal_pdf(z));
    }
    return std::exp(log_ei_kernel(z));
}

} // namespace detail

// Improvement is defined relative to the smallest observed or incumbent target.
class ExpectedImprovement final : public AcquisitionFunction {
public:
    explicit ExpectedImprovement(double best, double xi = 0.0) : best_(best), xi_(xi) {}
    bool maximize() const override { return true; }
    AcquisitionValue evaluate(double mean, double standard_deviation) const override {
        const double improvement = best_ - mean - xi_;
        if (standard_deviation <= 0.0) {
            return {std::max(0.0, improvement), improvement > 0.0 ? -1.0 : 0.0, 0.0};
        }
        const double z = improvement / standard_deviation;
        const double cdf = normal_cdf(z);
        const double pdf = normal_pdf(z);
        return {standard_deviation * detail::ei_kernel(z), -cdf, pdf};
    }

private:
    double best_;
    double xi_;
};

// Numerically stable Log Expected Improvement (Ament et al., 2023).
class LogExpectedImprovement final : public AcquisitionFunction {
public:
    explicit LogExpectedImprovement(double best, double xi = 0.0) : best_(best), xi_(xi) {}
    bool maximize() const override { return true; }
    AcquisitionValue evaluate(double mean, double standard_deviation) const override {
        const double improvement = best_ - mean - xi_;
        constexpr double sigma_floor = 1e-12;
        if (standard_deviation <= sigma_floor) {
            const double safe_sigma = sigma_floor;
            const double z = improvement / safe_sigma;
            const double log_h = detail::log_ei_kernel(z);
            const double log_c = detail::log_normal_cdf(z);
            const double ratio = std::exp(log_c - log_h);
            return {std::log(safe_sigma) + log_h, -ratio / safe_sigma, 0.0};
        }
        const double z = improvement / standard_deviation;
        const double log_h = detail::log_ei_kernel(z);
        const double log_c = detail::log_normal_cdf(z);
        const double ratio = std::exp(log_c - log_h);
        const double value = std::log(standard_deviation) + log_h;
        const double d_mean = -ratio / standard_deviation;
        const double d_sigma = (1.0 - z * ratio) / standard_deviation;
        return {value, d_mean, d_sigma};
    }

private:
    double best_;
    double xi_;
};

class ProbabilityOfImprovement final : public AcquisitionFunction {
public:
    explicit ProbabilityOfImprovement(double best, double xi = 0.0) : best_(best), xi_(xi) {}
    bool maximize() const override { return true; }
    AcquisitionValue evaluate(double mean, double standard_deviation) const override {
        const double improvement = best_ - mean - xi_;
        if (standard_deviation <= 0.0) {
            return {improvement > 0.0 ? 1.0 : 0.0, 0.0, 0.0};
        }
        const double z = improvement / standard_deviation;
        const double density = normal_pdf(z);
        if (density == 0.0) {
            return {normal_cdf(z), 0.0, 0.0};
        }
        return {normal_cdf(z), -density / standard_deviation, -density * z / standard_deviation};
    }

private:
    double best_;
    double xi_;
};

// Numerically stable Log Probability of Improvement.
class LogProbabilityOfImprovement final : public AcquisitionFunction {
public:
    explicit LogProbabilityOfImprovement(double best, double xi = 0.0) : best_(best), xi_(xi) {}
    bool maximize() const override { return true; }
    AcquisitionValue evaluate(double mean, double standard_deviation) const override {
        const double improvement = best_ - mean - xi_;
        constexpr double sigma_floor = 1e-12;
        const double sigma = std::max(standard_deviation, sigma_floor);
        const double z = improvement / sigma;
        const double value = detail::log_normal_cdf(z);
        const double ratio = detail::inverse_mills_ratio(z);
        const double d_mean = -ratio / sigma;
        const double d_sigma = standard_deviation <= sigma_floor ? 0.0 : -z * ratio / sigma;
        return {value, d_mean, d_sigma};
    }

private:
    double best_;
    double xi_;
};

using EI = ExpectedImprovement;
using LogEI = LogExpectedImprovement;
using PI = ProbabilityOfImprovement;
using LogPI = LogProbabilityOfImprovement;

struct AcquisitionOptimizeOptions {
    bool normalize_bounds = true;
    int raw_samples = 512;
    int num_restarts = 16;
    double min_distance_tol = 0.0;
    double time_budget_ms = 0.0;
    bool skip_failed_restarts = true;
    std::uint64_t random_seed = 0;
    LBFGSBOptions optimizer;
};

namespace detail {

// Digit-permuted Halton sequence preventing high-dimensional corner/diagonal collapse.
Matrix sample_scrambled_halton_points(Eigen::Index count, Eigen::Index dimensions, std::uint64_t offset,
                                      std::uint64_t seed);
// Stratified Latin Hypercube design in [0, 1]^d.
Matrix sample_latin_hypercube(Eigen::Index count, Eigen::Index dimensions, std::uint64_t seed);
Matrix map_unit_to_bounds(const Matrix &unit_points, const Bounds &bounds);

} // namespace detail

// result.value and result.gradient use the native acquisition sign, including EI/LogEI/PI/LogPI.
GPRResult<OptimizationResult> optimize_acquisition(const GaussianProcessRegressor &model,
                                                   const AcquisitionFunction &acquisition,
                                                   const Matrix &starts, const Bounds &bounds,
                                                   const LBFGSBOptions &options = {});

// Two-stage global-to-local acquisition search: Scrambled Halton screening -> Top-K -> [0, 1]^d L-BFGS-B.
GPRResult<OptimizationResult> optimize_acquisition(const GaussianProcessRegressor &model,
                                                   const AcquisitionFunction &acquisition,
                                                   const Bounds &bounds,
                                                   const AcquisitionOptimizeOptions &options = {});

} // namespace super_gpr
