#pragma once

#include <boost/outcome/try.hpp>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <super_gpr/kernel.hpp>
#include <super_gpr/optimizer.hpp>
#include <utility>
#include <vector>

namespace super_gpr {

struct GaussianLogPrior {
    Vector mean;
    Vector standard_deviation;
};

struct GPROptions {
    double alpha = 1e-10;
    Vector sample_noise; // Per-row variances in model units. Replaces alpha.
    bool normalize_y = false;
    bool standardize_x = false;
    bool optimize = true;
    double time_budget_ms = 500.0;
    bool adaptive_jitter = false;
    int optimizer_restarts = 0;
    std::uint64_t random_seed = 0;
    LBFGSBOptions optimizer;
    GaussianLogPrior prior;
};

struct Likelihood {
    double value = -std::numeric_limits<double>::infinity();
    Vector gradient;
};

enum class Covariance { Marginal, Full };
enum class PredictionTarget { Observation, Latent };

struct Prediction {
    Vector mean;
    Vector standard_deviation;
    Matrix covariance;
};

struct PosteriorPoint {
    double mean = 0.0;
    double standard_deviation = 0.0;
    Vector mean_gradient;
    Vector standard_deviation_gradient;
};

class AcquisitionFunction;

namespace detail {

// LAPACKE uses the lower triangle of a column-major buffer.
class Cholesky {
public:
    GPRResult<void> compute(Eigen::MatrixXd matrix);
    GPRResult<void> append_row_col(const Vector &cross, double diag);
    Eigen::MatrixXd solve(Eigen::MatrixXd rhs) const;
    Eigen::MatrixXd solve_lower(Eigen::MatrixXd rhs) const;
    double log_diagonal() const;
    Eigen::MatrixXd take_inverse_lower() &&;
    Eigen::Index size() const { return factor_.rows(); }

private:
    Eigen::MatrixXd factor_;
};

class GPREngine {
public:
    explicit GPREngine(GPROptions options = {});

    bool is_fitted() const { return fitted_; }
    const GPROptions &options() const { return options_; }
    const std::vector<OptimizationResult> &optimization_results() const { return optimization_results_; }

    GPRResult<void> validate_fit_inputs(const Matrix &x, const Vector &y, const Kernel &kernel) const;
    GPRResult<bool> fit_validated(const Matrix &x, const Vector &y, Kernel &candidate_kernel);

    GPRResult<double> log_marginal_likelihood() const;
    GPRResult<double> loo_log_predictive_density() const;
    GPRResult<Likelihood> evaluate_likelihood(const Kernel &kernel) const;
    GPRResult<double> log_posterior(Point current_theta) const;
    GPRResult<Likelihood> evaluate_posterior(Point theta, const Kernel &candidate_kernel) const;

    GPRResult<Prediction> predict(const Matrix &x, bool return_covariance, PredictionTarget target,
                                  const Kernel &kernel) const;
    GPRResult<Eigen::Index> n_features_in() const;
    GPRResult<double> mean_offset() const;
    const Matrix &training_x_raw() const { return x_raw_; }
    const Vector &training_y_raw() const { return y_raw_; }
    GPRResult<void> append_observation(Point x_new, double y_new, const Kernel &kernel);

    GPRResult<void> validate_point_prediction(Eigen::Index features) const;
    GPRResult<PosteriorPoint> posterior_with_gradients(Point point, PredictionTarget target,
                                                       const Kernel &kernel) const;

private:
    GPRResult<void> standardize_inputs(const Matrix &x, const Vector &y);
    Matrix transform_x(const Matrix &x) const;
    void fill_training_covariance(const Kernel &kernel, double extra_jitter, Eigen::MatrixXd &buffer) const;
    GPRResult<void> factor_training(const Kernel &kernel, Cholesky &factor, Eigen::MatrixXd &buffer,
                                    double &used_jitter) const;
    GPRResult<Likelihood> evaluate_likelihood_with_buffer(const Kernel &kernel, Eigen::MatrixXd &buffer,
                                                          double *used_jitter = nullptr) const;
    double likelihood_value(const Cholesky &factor, const Eigen::VectorXd &weights) const;
    double prior_penalty(Point theta) const;
    void apply_prior(Point theta, Likelihood &result) const;
    GPRResult<void> optimize_kernel(Kernel &candidate_kernel);

    GPROptions options_;
    Matrix x_raw_;
    Vector y_raw_;
    Matrix x_;
    Vector y_;
    Vector x_mean_;
    Vector x_scale_;
    Eigen::VectorXd weights_;
    double mean_ = 0.0;
    double scale_ = 1.0;
    Cholesky cholesky_;
    std::vector<OptimizationResult> optimization_results_;
    double likelihood_ = 0.0;
    double used_jitter_ = 0.0;
    bool fitted_ = false;
};

} // namespace detail

class GaussianProcessRegressor {
public:
    GaussianProcessRegressor(std::nullptr_t, GPROptions = {}) = delete;
    explicit GaussianProcessRegressor(std::unique_ptr<Kernel> kernel, GPROptions options = {})
        : kernel_(std::move(kernel)), engine_(std::move(options)) {
        if (!kernel_) {
            throw std::invalid_argument("GaussianProcessRegressor requires a non-null kernel");
        }
    }
    explicit GaussianProcessRegressor(const Kernel &kernel, GPROptions options = {})
        : GaussianProcessRegressor(kernel.clone(), std::move(options)) {}

    GaussianProcessRegressor(const GaussianProcessRegressor &other)
        : kernel_(other.kernel_ ? other.kernel_->clone() : nullptr), engine_(other.engine_) {}
    GaussianProcessRegressor &operator=(const GaussianProcessRegressor &other) {
        if (this != &other) {
            kernel_ = other.kernel_ ? other.kernel_->clone() : nullptr;
            engine_ = other.engine_;
        }
        return *this;
    }
    GaussianProcessRegressor(GaussianProcessRegressor &&) noexcept = default;
    GaussianProcessRegressor &operator=(GaussianProcessRegressor &&) noexcept = default;
    ~GaussianProcessRegressor() = default;

    bool is_fitted() const { return engine_.is_fitted(); }
    GPRResult<void> fit(const Matrix &x, const Vector &y);
    GPRResult<void> append_observation(Point x_new, double y_new);

    const Kernel &kernel() const { return *kernel_; }
    const GPROptions &options() const { return engine_.options(); }
    GPRResult<double> log_marginal_likelihood() const { return engine_.log_marginal_likelihood(); }
    GPRResult<double> loo_log_predictive_density() const { return engine_.loo_log_predictive_density(); }
    const std::vector<OptimizationResult> &optimization_results() const {
        return engine_.optimization_results();
    }
    GPRResult<Likelihood> log_marginal_likelihood(Point theta) const;

    // Gaussian density in log-parameter coordinates, up to a theta-independent constant.
    GPRResult<double> log_posterior() const { return engine_.log_posterior(kernel_->theta()); }
    GPRResult<Likelihood> log_posterior(Point theta) const;

    // Posterior prediction requires a successful fit.
    GPRResult<Prediction> predict(const Matrix &x, PredictionTarget target = PredictionTarget::Observation,
                                  Covariance covariance = Covariance::Marginal) const {
        return predict(x, covariance == Covariance::Full, target);
    }
    // Compatibility with the original bool overload.
    GPRResult<Prediction> predict(const Matrix &x, bool return_covariance,
                                  PredictionTarget target = PredictionTarget::Observation) const;

    // Evaluate the current kernel in its own coordinates, without training data or normalization.
    GPRResult<Prediction> predict_prior(const Matrix &x, PredictionTarget target = PredictionTarget::Observation,
                                        Covariance covariance = Covariance::Marginal) const {
        return detail::GPREngine{}.predict(x, covariance == Covariance::Full, target, *kernel_);
    }

    GPRResult<Eigen::Index> n_features_in() const { return engine_.n_features_in(); }
    GPRResult<double> mean_offset() const { return engine_.mean_offset(); }

    GPRResult<PosteriorPoint> predict_with_gradients(
        Point point, PredictionTarget target = PredictionTarget::Observation) const;

    const detail::GPREngine &engine() const { return engine_; }

private:
    std::unique_ptr<Kernel> kernel_;
    detail::GPREngine engine_;
};

// Explicit configurations use GPROptions defaults, just like the constructor.
GPRResult<GaussianProcessRegressor> fit_gpr(const Matrix &x, const Vector &y, KernelSpec kernel,
                                           GPROptions options = {});

// Standardized Matérn 5/2 with one regularized length scale per feature.
GPRResult<GaussianProcessRegressor> fit_gpr(const Matrix &x, const Vector &y);

} // namespace super_gpr
