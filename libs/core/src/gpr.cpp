#include <algorithm>
#include <array>
#include <boost/outcome/try.hpp>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <lapacke.h>
#include <limits>
#include <numeric>
#include <random>
#include <super_gpr/acquisition.hpp>
#include <super_gpr/gpr.hpp>
#include <utility>
#include <vector>

namespace super_gpr {
const char *error_message(GPRError error) noexcept {
    switch (error) {
    case GPRError::InvalidTrainingShape: return "Check training input and target shapes";
    case GPRError::InvalidSampleNoiseSize: return "Provide one noise variance per training row";
    case GPRError::NegativeOptimizerRestarts: return "Optimizer restart count must be nonnegative";
    case GPRError::InvalidPrior: return "Check prior dimensions and standard deviations";
    case GPRError::NonFiniteRestartBounds: return "Random restarts require finite bounds";
    case GPRError::NonPositiveDefiniteCovariance: return "Covariance is not positive definite";
    case GPRError::NotFitted: return "Fit the model before predicting or evaluating its likelihood";
    case GPRError::InvalidThetaSize: return "Expected one log parameter per free hyperparameter";
    case GPRError::InvalidOptimizerBounds: return "Check lower and upper bounds";
    case GPRError::InvalidOptimizerOptions: return "Invalid optimizer options";
    case GPRError::InvalidPredictionShape: return "Prediction features must match training features";
    case GPRError::NoAcquisitionCandidates: return "No acquisition candidates available";
    case GPRError::InvalidKernelInput: return "Input dimensions do not match the kernel";
    case GPRError::NoFiniteObjective: return "No finite objective value found";
    case GPRError::NonFiniteCandidates: return "Candidates must be finite";
    case GPRError::InvalidBatchSize: return "Batch size must be positive";
    case GPRError::NonFiniteAcquisition: return "Acquisition result is not finite";
    case GPRError::InvalidKernelParameters: return "Check kernel parameters and bounds";
    case GPRError::InvalidMaternNu: return "Matérn smoothness must be 0.5, 1.5, 2.5 or infinity";
    case GPRError::CallbackFailed: return "Optimizer callback failed";
    case GPRError::NonFiniteTrainingData: return "Training data must be finite";
    case GPRError::InvalidTrainingNoise: return "Noise variances must be finite and nonnegative";
    case GPRError::NonFiniteTrainingResult: return "Training result is not finite";
    case GPRError::InvalidTheta: return "Invalid log hyperparameter";
    case GPRError::NonFinitePrediction: return "Prediction inputs and results must be finite";
    case GPRError::NegativePredictiveVariance: return "Predictive variance is negative";
    }
    return "Unknown GPR error";
}

namespace detail {
namespace {

GPRError optimizer_error(OptimizationError error) {
    switch (error) {
    case OptimizationError::InvalidBounds: return GPRError::InvalidOptimizerBounds;
    case OptimizationError::InvalidOptions: return GPRError::InvalidOptimizerOptions;
    case OptimizationError::NoFiniteObjective: return GPRError::NoFiniteObjective;
    case OptimizationError::CallbackFailed: return GPRError::CallbackFailed;
    }
    return GPRError::NoFiniteObjective;
}

GPRResult<double> posterior_variance(double prior, double reduction, Eigen::Index observations) {
    const double variance = prior - reduction;
    if (!std::isfinite(variance)) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    const double terms = static_cast<double>(std::max<Eigen::Index>(1, observations));
    const double tolerance =
        (8.0 * std::numeric_limits<double>::epsilon() * terms) * std::max(std::abs(prior), std::abs(reduction));
    if (variance < -tolerance) {
        return boost::outcome_v2::failure(GPRError::NegativePredictiveVariance);
    }
    return std::max(0.0, variance);
}

Matrix symmetric_from_lower(const Eigen::MatrixXd &lower) {
    const Eigen::Index n = lower.rows();
    Matrix result(n, n);
    for (Eigen::Index col = 0; col < n; ++col) {
        result(col, col) = lower(col, col);
        for (Eigen::Index row = col + 1; row < n; ++row) {
            const double val = lower(row, col);
            result(row, col) = val;
            // NOLINTNEXTLINE(readability-suspicious-call-argument) -- Symmetric entry.
            result(col, row) = val;
        }
    }
    return result;
}

lapack_int lapack_size(Eigen::Index size) {
    assert(size >= 0 && static_cast<std::uintmax_t>(size) <=
                            static_cast<std::uintmax_t>(std::numeric_limits<lapack_int>::max()));
    return static_cast<lapack_int>(size);
}

void assert_success(lapack_int status) {
    assert(status == 0);
    (void)status;
}

void solve_triangle(const Eigen::MatrixXd &factor, Eigen::MatrixXd &rhs, char transpose) {
    const lapack_int n = lapack_size(factor.rows());
    assert_success(LAPACKE_dtrtrs_work(LAPACK_COL_MAJOR, 'L', transpose, 'N', n, lapack_size(rhs.cols()),
                                       factor.data(), n, rhs.data(), n));
}

GPRResult<AcquisitionValue> evaluate_acquisition(const AcquisitionFunction &acquisition, double mean,
                                                 double deviation) {
    try {
        return acquisition.evaluate(mean, deviation);
    } catch (...) {
        return boost::outcome_v2::failure(GPRError::CallbackFailed);
    }
}

constexpr std::array<double, 5> kJitterLadder{{0.0, 1e-10, 1e-8, 1e-6, 1e-4}};

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(SteadyClock::time_point start) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - start).count();
}

double final_fit_reserve_ms(Eigen::Index rows) {
    if (rows > 1500) {
        return 105.0;
    }
    if (rows > 800) {
        return 45.0;
    }
    return 15.0;
}

void sample_restart_point(const Bounds &bounds, std::mt19937_64 &random, Vector &point) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (Eigen::Index index = 0; index < point.size(); ++index) {
        const double weight = uniform(random);
        point[index] = (1.0 - weight) * bounds.lower[index] + weight * bounds.upper[index];
    }
}

void record_partial_result(std::vector<OptimizationResult> &results, const Vector &best_theta, double best,
                           int total_evals) {
    if (!results.empty()) {
        return;
    }
    OptimizationResult partial;
    partial.x = best_theta;
    partial.value = best;
    partial.gradient = Vector::Zero(best_theta.size());
    partial.evaluations = total_evals;
    partial.status = OptimizationStatus::IterationLimit;
    results.push_back(std::move(partial));
}

void update_best(const Vector &theta, double value, Vector &best_theta, double &best) {
    if (value < best) {
        best = value;
        best_theta = theta;
    }
}

bool handle_minimize_failure(OptimizationError error, bool budget_stopped, GPRError trial_error,
                             GPRError callback_error, GPRError &last_error, bool &fatal) {
    fatal = false;
    if (budget_stopped) {
        return true;
    }
    if (error == OptimizationError::NoFiniteObjective) {
        last_error = trial_error;
        return false;
    }
    if (error == OptimizationError::CallbackFailed) {
        last_error = callback_error;
        return false;
    }
    fatal = true;
    return true;
}

bool check_budget_exceeded(bool has_budget, int total_evals, SteadyClock::time_point start, double limit_ms,
                           bool &budget_stopped) {
    if (has_budget && total_evals > 0 && elapsed_ms(start) >= limit_ms) {
        budget_stopped = true;
        return true;
    }
    return false;
}

GPRResult<void> fill_prediction_outputs(bool fitted, bool return_covariance, const Vector &variance,
                                        const Matrix &posterior, double scale, double mean,
                                        Prediction &result) {
    const double out_scale = fitted ? scale : 1.0;
    const double out_mean = fitted ? mean : 0.0;
    result.mean = (result.mean.array() * out_scale + out_mean).matrix();
    result.standard_deviation = (variance.array().sqrt() * out_scale).matrix();
    if (return_covariance) {
        result.covariance = posterior * (out_scale * out_scale);
        if (!result.covariance.allFinite()) {
            return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
        }
    }
    if (!result.mean.allFinite() || !result.standard_deviation.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    return boost::outcome_v2::success();
}

struct RestartState {
    SteadyClock::time_point start;
    double limit_ms = std::numeric_limits<double>::infinity();
    bool has_budget = false;
    Vector best_theta;
    double best = std::numeric_limits<double>::infinity();
    int total_evals = 0;
    bool budget_stopped = false;
    GPRError trial_error = GPRError::NonPositiveDefiniteCovariance;
    GPRError callback_error = GPRError::CallbackFailed;
    GPRError last_error = GPRError::NoFiniteObjective;
};

bool maybe_prepare_restart(std::int64_t restart, const Bounds &bounds, const RestartState &state,
                           std::mt19937_64 &random, Vector &initial) {
    if (restart == 0) {
        return true;
    }
    if (state.has_budget && elapsed_ms(state.start) >= state.limit_ms) {
        return false;
    }
    sample_restart_point(bounds, random, initial);
    return true;
}

GPRResult<void> run_restarts_with_budget(const Objective &objective, const Bounds &bounds,
                                         const LBFGSBOptions &lbfgs_options, std::int64_t max_restarts,
                                         std::uint64_t seed, Vector initial, RestartState &state,
                                         std::vector<OptimizationResult> &results) {
    std::mt19937_64 random(seed);
    for (std::int64_t restart = 0; restart <= max_restarts; ++restart) {
        if (!maybe_prepare_restart(restart, bounds, state, random, initial)) {
            break;
        }
        state.trial_error = GPRError::NonPositiveDefiniteCovariance;
        state.callback_error = GPRError::CallbackFailed;
        state.budget_stopped = false;
        auto outcome = minimize_lbfgsb(objective, initial, bounds, lbfgs_options);
        if (!outcome) {
            bool fatal = false;
            const bool stop =
                handle_minimize_failure(outcome.error(), state.budget_stopped, state.trial_error,
                                        state.callback_error, state.last_error, fatal);
            if (fatal) {
                return boost::outcome_v2::failure(optimizer_error(outcome.error()));
            }
            if (stop) {
                break;
            }
            continue;
        }
        auto &result = outcome.value();
        update_best(result.x, result.value, state.best_theta, state.best);
        results.push_back(std::move(result));
    }
    return boost::outcome_v2::success();
}

bool is_prime(std::uint64_t value) {
    if (value < 2) {
        return false;
    }
    for (std::uint64_t d = 2; d * d <= value; ++d) {
        if (value % d == 0) {
            return false;
        }
    }
    return true;
}

std::vector<std::uint64_t> first_primes(std::size_t count) {
    std::vector<std::uint64_t> primes;
    primes.reserve(count);
    std::uint64_t candidate = 2;
    while (primes.size() < count) {
        if (is_prime(candidate)) {
            primes.push_back(candidate);
        }
        ++candidate;
    }
    return primes;
}

struct NormalizedSearchSpace {
    Vector origin;
    Vector span;
    Vector active_mask; // 1.0 if normalized to [0, 1], 0.0 if kept in raw coordinates.
    Bounds raw_bounds;
    Bounds search_bounds;

    static NormalizedSearchSpace create(const Bounds &bounds, bool normalize) {
        const Eigen::Index d = bounds.lower.size();
        NormalizedSearchSpace space;
        space.origin = Vector::Zero(d);
        space.span = Vector::Ones(d);
        space.active_mask = Vector::Zero(d);
        space.raw_bounds = bounds;
        space.search_bounds = bounds;
        if (!normalize) {
            return space;
        }
        for (Eigen::Index j = 0; j < d; ++j) {
            const double lo = bounds.lower[j];
            const double hi = bounds.upper[j];
            if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) {
                space.origin[j] = lo;
                space.span[j] = hi - lo;
                space.active_mask[j] = 1.0;
                space.search_bounds.lower[j] = 0.0;
                space.search_bounds.upper[j] = 1.0;
            }
        }
        return space;
    }

    Vector to_raw(const Vector &u) const {
        Vector raw = (origin.array() + span.array() * u.array()).matrix();
        for (Eigen::Index j = 0; j < raw.size(); ++j) {
            if (active_mask[j] > 0.0) {
                raw[j] = std::max(raw_bounds.lower[j], std::min(raw_bounds.upper[j], raw[j]));
            }
        }
        return raw;
    }
    Vector to_search(const Vector &raw) const {
        return ((raw.array() - origin.array()) / span.array()).matrix();
    }
    bool too_close_to_history(const Vector &raw_point, const Matrix &history_raw, double min_tol) const {
        if (min_tol <= 0.0 || history_raw.rows() == 0) {
            return false;
        }
        const double tol2 = min_tol * min_tol;
        for (Eigen::Index row = 0; row < history_raw.rows(); ++row) {
            double dist2 = 0.0;
            for (Eigen::Index col = 0; col < history_raw.cols(); ++col) {
                const double diff = (raw_point[col] - history_raw(row, col)) / span[col];
                dist2 += diff * diff;
            }
            if (dist2 < tol2) {
                return true;
            }
        }
        return false;
    }
};

std::vector<Eigen::Index> select_top_indices(const std::vector<double> &scores, int count) {
    std::vector<Eigen::Index> order(scores.size());
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    const auto keep = std::min<std::size_t>(order.size(), static_cast<std::size_t>(std::max(1, count)));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](Eigen::Index a, Eigen::Index b) {
                          return scores[static_cast<std::size_t>(a)] < scores[static_cast<std::size_t>(b)];
                      });
    order.resize(keep);
    return order;
}

bool handle_acquisition_failure(OptimizationError error, bool budget_stopped, bool skip_failed,
                                bool &fatal) {
    fatal = false;
    if (budget_stopped) {
        return true;
    }
    if (error == OptimizationError::NoFiniteObjective) {
        return false;
    }
    if (error == OptimizationError::CallbackFailed && skip_failed) {
        return false;
    }
    fatal = true;
    return true;
}

void update_acquisition_best(OptimizationResult &result, const NormalizedSearchSpace &space,
                             const Matrix &history, double min_tol, OptimizationResult &best,
                             OptimizationResult &best_distinct, bool &has_distinct) {
    const Vector raw_x = space.to_raw(result.x);
    result.x = raw_x;
    result.gradient = (result.gradient.array() / space.span.array()).matrix();
    if (result.value < best.value) {
        best = result;
    }
    if (min_tol > 0.0 && !space.too_close_to_history(raw_x, history, min_tol) &&
        result.value < best_distinct.value) {
        has_distinct = true;
        best_distinct = std::move(result);
    }
}

ObjectiveResult evaluate_acquisition_trial(const GPREngine &engine, const Kernel &kernel,
                                           const AcquisitionFunction &acquisition,
                                           const NormalizedSearchSpace &space, double sign,
                                           const Vector &search_point, Vector &gradient,
                                           GPRError &callback_error) {
    const auto posterior =
        engine.posterior_with_gradients(space.to_raw(search_point), PredictionTarget::Latent, kernel);
    if (!posterior) {
        callback_error = posterior.error();
        return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
    }
    const auto &prediction = posterior.value();
    const auto score = evaluate_acquisition(acquisition, prediction.mean, prediction.standard_deviation);
    if (!score) {
        callback_error = score.error();
        return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
    }
    const auto &value = score.value();
    const Vector raw_grad = sign * (value.mean_derivative * prediction.mean_gradient +
                                    value.deviation_derivative * prediction.standard_deviation_gradient);
    gradient = (raw_grad.array() * space.span.array()).matrix();
    if (!std::isfinite(value.value) || !gradient.allFinite()) {
        gradient.setZero();
        return std::numeric_limits<double>::infinity();
    }
    return sign * value.value;
}

GPRResult<OptimizationResult> optimize_acquisition_with_options(const GPREngine &engine, const Kernel &kernel,
                                                                const AcquisitionFunction &acquisition,
                                                                const Matrix &starts, const Bounds &bounds,
                                                                const AcquisitionOptimizeOptions &options) {
    if (!starts.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFiniteCandidates);
    }
    BOOST_OUTCOME_TRY(engine.validate_point_prediction(starts.cols()));
    if (starts.rows() == 0) {
        return boost::outcome_v2::failure(GPRError::NoAcquisitionCandidates);
    }
    if (!valid_optimizer_bounds(bounds, starts.cols())) {
        return boost::outcome_v2::failure(GPRError::InvalidOptimizerBounds);
    }
    const auto space = NormalizedSearchSpace::create(bounds, options.normalize_bounds);
    const double sign = acquisition.maximize() ? -1.0 : 1.0;
    const SteadyClock::time_point start_time = SteadyClock::now();
    const bool has_budget = options.time_budget_ms > 0.0;
    GPRError callback_error = GPRError::CallbackFailed;
    bool budget_stopped = false;
    int evals = 0;

    auto objective = [&](const Vector &search_point, Vector &gradient) -> ObjectiveResult {
        if (check_budget_exceeded(has_budget, evals, start_time, options.time_budget_ms, budget_stopped)) {
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        }
        ++evals;
        return evaluate_acquisition_trial(engine, kernel, acquisition, space, sign, search_point, gradient,
                                          callback_error);
    };

    OptimizationResult best;
    best.value = std::numeric_limits<double>::infinity();
    OptimizationResult best_distinct;
    best_distinct.value = std::numeric_limits<double>::infinity();
    bool has_distinct_best = false;
    const Matrix &history = engine.training_x_raw();

    for (Eigen::Index row = 0; row < starts.rows(); ++row) {
        if (has_budget && row > 0 && elapsed_ms(start_time) >= options.time_budget_ms) {
            break;
        }
        budget_stopped = false;
        auto outcome = minimize_lbfgsb(objective, space.to_search(starts.row(row).transpose()),
                                       space.search_bounds, options.optimizer);
        if (!outcome) {
            bool fatal = false;
            const bool stop = handle_acquisition_failure(outcome.error(), budget_stopped,
                                                         options.skip_failed_restarts, fatal);
            if (fatal) {
                const GPRError mapped = outcome.error() == OptimizationError::CallbackFailed
                    ? callback_error
                    : optimizer_error(outcome.error());
                return boost::outcome_v2::failure(mapped);
            }
            if (stop) {
                break;
            }
            continue;
        }
        update_acquisition_best(outcome.value(), space, history, options.min_distance_tol, best,
                                best_distinct, has_distinct_best);
    }
    OptimizationResult chosen = has_distinct_best ? std::move(best_distinct) : std::move(best);
    if (!std::isfinite(chosen.value)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteAcquisition);
    }
    chosen.value *= sign;
    chosen.gradient *= sign;
    return chosen;
}

} // namespace

GPRResult<void> Cholesky::compute(Eigen::MatrixXd matrix) {
    assert(matrix.rows() > 0 && matrix.rows() == matrix.cols());
    const lapack_int n = lapack_size(matrix.rows());
    const lapack_int status = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, matrix.data(), n);
    // LAPACKE may report success with infinite diagonal entries.
    if (status != 0 || !matrix.diagonal().allFinite()) {
        factor_.resize(0, 0);
        return boost::outcome_v2::failure(GPRError::NonPositiveDefiniteCovariance);
    }
    factor_ = std::move(matrix);
    return boost::outcome_v2::success();
}

GPRResult<void> Cholesky::append_row_col(const Vector &cross, double diag) {
    const Eigen::Index n = factor_.rows();
    if (n == 0) {
        if (!std::isfinite(diag) || diag <= 0.0) {
            return boost::outcome_v2::failure(GPRError::NonPositiveDefiniteCovariance);
        }
        factor_.resize(1, 1);
        factor_(0, 0) = std::sqrt(diag);
        return boost::outcome_v2::success();
    }
    if (cross.size() != n || !cross.allFinite() || !std::isfinite(diag)) {
        return boost::outcome_v2::failure(GPRError::NonPositiveDefiniteCovariance);
    }
    Eigen::MatrixXd rhs = cross;
    solve_triangle(factor_, rhs, 'N');
    const double residual = diag - rhs.col(0).squaredNorm();
    if (!std::isfinite(residual) || residual <= 0.0) {
        return boost::outcome_v2::failure(GPRError::NonPositiveDefiniteCovariance);
    }
    Eigen::MatrixXd next = Eigen::MatrixXd::Zero(n + 1, n + 1);
    next.topLeftCorner(n, n) = factor_;
    next.bottomLeftCorner(1, n) = rhs.col(0).transpose();
    next(n, n) = std::sqrt(residual);
    factor_ = std::move(next);
    return boost::outcome_v2::success();
}

Eigen::MatrixXd Cholesky::solve(Eigen::MatrixXd rhs) const {
    assert(factor_.rows() > 0 && factor_.rows() == rhs.rows());
    // Two triangular solves avoid the single-RHS DPOTRS overhead on OpenBLAS.
    if (rhs.cols() == 1) {
        solve_triangle(factor_, rhs, 'N');
        solve_triangle(factor_, rhs, 'T');
    } else if (rhs.cols() != 0) {
        const lapack_int n = lapack_size(factor_.rows());
        assert_success(LAPACKE_dpotrs_work(LAPACK_COL_MAJOR, 'L', n, lapack_size(rhs.cols()), factor_.data(),
                                           n, rhs.data(), n));
    }
    return rhs;
}

Eigen::MatrixXd Cholesky::solve_lower(Eigen::MatrixXd rhs) const {
    assert(factor_.rows() > 0 && factor_.rows() == rhs.rows());
    if (rhs.cols() != 0) {
        solve_triangle(factor_, rhs, 'N');
    }
    return rhs;
}

double Cholesky::log_diagonal() const { return factor_.diagonal().array().log().sum(); }

Eigen::MatrixXd Cholesky::take_inverse_lower() && {
    const lapack_int n = lapack_size(factor_.rows());
    assert_success(LAPACKE_dpotri_work(LAPACK_COL_MAJOR, 'L', n, factor_.data(), n));
    return std::move(factor_);
}

GPREngine::GPREngine(GPROptions options) : options_(std::move(options)) {}

GPRResult<void> GPREngine::validate_fit_inputs(const Matrix &x, const Vector &y, const Kernel &kernel) const {
    if (x.rows() == 0 || x.cols() == 0 || y.size() == 0 || x.rows() != y.size()) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    if (!x.allFinite() || !y.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingData);
    }
    if (options_.sample_noise.size() != 0 && options_.sample_noise.size() != x.rows()) {
        return boost::outcome_v2::failure(GPRError::InvalidSampleNoiseSize);
    }
    if (options_.sample_noise.size() == 0
            ? (!std::isfinite(options_.alpha) || options_.alpha < 0.0)
            : (!options_.sample_noise.allFinite() || (options_.sample_noise.array() < 0.0).any())) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingNoise);
    }
    if (options_.optimizer_restarts < 0) {
        return boost::outcome_v2::failure(GPRError::NegativeOptimizerRestarts);
    }
    if (!std::isfinite(options_.time_budget_ms)) {
        return boost::outcome_v2::failure(GPRError::InvalidOptimizerOptions);
    }
    const auto prior_size = options_.prior.mean.size();
    const Eigen::Index param_count = kernel.parameter_count();
    if (prior_size != options_.prior.standard_deviation.size() ||
        (prior_size != 0 && prior_size != param_count) || !options_.prior.mean.allFinite() ||
        !(options_.prior.standard_deviation.array() > 0.0).all()) {
        return boost::outcome_v2::failure(GPRError::InvalidPrior);
    }
    return kernel.validate_input(x.cols());
}

GPRResult<void> GPREngine::standardize_inputs(const Matrix &x, const Vector &y) {
    x_raw_ = x;
    y_raw_ = y;
    x_mean_ = Vector::Zero(x.cols());
    x_scale_ = Vector::Ones(x.cols());
    if (options_.standardize_x) {
        x_ = Matrix(x.rows(), x.cols());
        for (Eigen::Index col = 0; col < x.cols(); ++col) {
            x_mean_[col] = x.col(col).mean();
            const double stddev = std::sqrt((x.col(col).array() - x_mean_[col]).square().mean());
            if (!std::isfinite(stddev)) {
                return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
            }
            x_scale_[col] = stddev < 10.0 * std::numeric_limits<double>::epsilon() ? 1.0 : stddev;
            x_.col(col) = (x.col(col).array() - x_mean_[col]) / x_scale_[col];
        }
    } else {
        x_ = x;
    }

    mean_ = 0.0;
    scale_ = 1.0;
    if (options_.normalize_y) {
        mean_ = y.mean();
        const double stddev = std::sqrt((y.array() - mean_).square().mean());
        if (!std::isfinite(stddev)) {
            return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
        }
        scale_ = stddev < 10.0 * std::numeric_limits<double>::epsilon() ? 1.0 : stddev;
        y_ = ((y.array() - mean_) / scale_).matrix();
    } else {
        y_ = y;
    }
    return boost::outcome_v2::success();
}

Matrix GPREngine::transform_x(const Matrix &x) const {
    if (!options_.standardize_x) {
        return x;
    }
    return (x.rowwise() - x_mean_.transpose()).array().rowwise() / x_scale_.transpose().array();
}

GPRResult<bool> GPREngine::fit_validated(const Matrix &x, const Vector &y, Kernel &candidate_kernel) {
    BOOST_OUTCOME_TRY(standardize_inputs(x, y));
    bool mutated = false;
    if (options_.optimize && candidate_kernel.parameter_count() > 0) {
        BOOST_OUTCOME_TRY(optimize_kernel(candidate_kernel));
        mutated = true;
    }
    Eigen::MatrixXd buffer;
    BOOST_OUTCOME_TRY(factor_training(candidate_kernel, cholesky_, buffer, used_jitter_));
    weights_ = cholesky_.solve(y_).col(0);
    likelihood_ = likelihood_value(cholesky_, weights_);
    if (!std::isfinite(likelihood_)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    fitted_ = true;
    return mutated;
}

void GPREngine::fill_training_covariance(const Kernel &kernel, double extra_jitter,
                                         Eigen::MatrixXd &buffer) const {
    const Eigen::Index n = x_.rows();
    buffer.resize(n, n);
    buffer.setZero();
    kernel.add_symmetric_covariance(x_, true, 1.0, buffer);
    if (options_.sample_noise.size() == 0) {
        buffer.diagonal().array() += options_.alpha + extra_jitter;
    } else {
        buffer.diagonal().array() += options_.sample_noise.array() + extra_jitter;
    }
}

GPRResult<void> GPREngine::factor_training(const Kernel &kernel, Cholesky &factor,
                                           Eigen::MatrixXd &buffer, double &used_jitter) const {
    // Factor in place. Rebuild only on the uncommon failed-Cholesky path.
    for (double jitter : kJitterLadder) {
        fill_training_covariance(kernel, jitter, buffer);
        auto status = factor.compute(std::move(buffer));
        if (status || !options_.adaptive_jitter || status.error() != GPRError::NonPositiveDefiniteCovariance) {
            used_jitter = jitter;
            return status;
        }
    }
    return boost::outcome_v2::failure(GPRError::NonPositiveDefiniteCovariance);
}

double GPREngine::likelihood_value(const Cholesky &factor, const Eigen::VectorXd &weights) const {
    return -0.5 * y_.dot(weights) - factor.log_diagonal() -
           0.5 * static_cast<double>(y_.size()) * std::log(2.0 * std::acos(-1.0));
}

GPRResult<double> GPREngine::log_marginal_likelihood() const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    return likelihood_;
}

GPRResult<double> GPREngine::loo_log_predictive_density() const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    const Eigen::Index n = y_.size();
    Cholesky copy = cholesky_;
    const Eigen::MatrixXd inv_lower = std::move(copy).take_inverse_lower();
    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    double total = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double k_inv_ii = inv_lower(i, i);
        if (!std::isfinite(k_inv_ii) || k_inv_ii <= 0.0) {
            return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
        }
        const double alpha_i = weights_[i];
        const double var_i = 1.0 / k_inv_ii;
        const double err_i = alpha_i * var_i;
        total += -0.5 * (std::log(var_i) + (err_i * err_i) / var_i + log_two_pi);
    }
    if (options_.normalize_y) {
        total -= static_cast<double>(n) * std::log(scale_);
    }
    if (!std::isfinite(total)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    return total;
}

GPRResult<Likelihood> GPREngine::evaluate_likelihood_with_buffer(const Kernel &kernel,
                                                                 Eigen::MatrixXd &buffer,
                                                                 double *used_jitter) const {
    Cholesky factor;
    double local_jitter = 0.0;
    BOOST_OUTCOME_TRY(factor_training(kernel, factor, buffer, local_jitter));
    if (used_jitter != nullptr) {
        *used_jitter = local_jitter;
    }
    Likelihood result;
    result.gradient = Vector::Zero(kernel.parameter_count());
    const Eigen::MatrixXd weights = factor.solve(y_);
    result.value = likelihood_value(factor, weights.col(0));
    if (!std::isfinite(result.value)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    if (result.gradient.size() != 0) {
        buffer = std::move(factor).take_inverse_lower();
        buffer.triangularView<Eigen::Lower>() *= -1.0;
        buffer.selfadjointView<Eigen::Lower>().rankUpdate(weights);
        kernel.contract(x_, buffer, 1.0, result.gradient);
        if (!result.gradient.allFinite()) {
            return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
        }
    }
    return result;
}

GPRResult<Likelihood> GPREngine::evaluate_likelihood(const Kernel &kernel) const {
    Eigen::MatrixXd buffer;
    return evaluate_likelihood_with_buffer(kernel, buffer);
}

double GPREngine::prior_penalty(Point theta) const {
    if (options_.prior.mean.size() == 0) {
        return 0.0;
    }
    return 0.5 *
        ((theta - options_.prior.mean).array() / options_.prior.standard_deviation.array()).square().sum();
}

void GPREngine::apply_prior(Point theta, Likelihood &result) const {
    if (options_.prior.mean.size() != 0) {
        result.value -= prior_penalty(theta);
        result.gradient.array() -=
            (theta - options_.prior.mean).array() / options_.prior.standard_deviation.array().square();
    }
}

GPRResult<double> GPREngine::log_posterior(Point current_theta) const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    const double value = likelihood_ - prior_penalty(current_theta);
    if (!std::isfinite(value)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    return value;
}

GPRResult<Likelihood> GPREngine::evaluate_posterior(Point theta, const Kernel &candidate_kernel) const {
    BOOST_OUTCOME_TRY(auto result, evaluate_likelihood(candidate_kernel));
    apply_prior(theta, result);
    if (!std::isfinite(result.value) || !result.gradient.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    return result;
}

GPRResult<void> GPREngine::optimize_kernel(Kernel &candidate_kernel) {
    const auto bounds = candidate_kernel.bounds();
    if (options_.optimizer_restarts > 0 && (!bounds.lower.allFinite() || !bounds.upper.allFinite())) {
        return boost::outcome_v2::failure(GPRError::NonFiniteRestartBounds);
    }
    const double opt_budget_ms = options_.time_budget_ms > 0.0
        ? std::max(10.0, options_.time_budget_ms - final_fit_reserve_ms(x_.rows()))
        : 0.0;
    RestartState state;
    state.start = SteadyClock::now();
    state.has_budget = opt_budget_ms > 0.0;
    state.limit_ms = state.has_budget ? opt_budget_ms : std::numeric_limits<double>::infinity();
    const Vector initial = candidate_kernel.theta();
    state.best_theta = initial;
    Eigen::MatrixXd cov_buffer;

    auto objective = [&](const Vector &theta, Vector &gradient) -> ObjectiveResult {
        if (check_budget_exceeded(state.has_budget, state.total_evals, state.start, state.limit_ms,
                                  state.budget_stopped)) {
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        }
        ++state.total_evals;
        const auto updated = candidate_kernel.set_theta(theta);
        if (!updated) {
            state.callback_error = updated.error();
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        }
        auto result = evaluate_likelihood_with_buffer(candidate_kernel, cov_buffer);
        if (!result) {
            if (result.error() != GPRError::NonPositiveDefiniteCovariance) {
                state.trial_error = result.error();
            }
            gradient.setZero(theta.size());
            return std::numeric_limits<double>::infinity();
        }
        auto &likelihood = result.value();
        apply_prior(theta, likelihood);
        if (!std::isfinite(likelihood.value) || !likelihood.gradient.allFinite()) {
            state.trial_error = GPRError::NonFiniteTrainingResult;
            gradient.setZero(theta.size());
            return std::numeric_limits<double>::infinity();
        }
        const double objective_value = -likelihood.value;
        gradient = -likelihood.gradient;
        update_best(theta, objective_value, state.best_theta, state.best);
        return objective_value;
    };

    BOOST_OUTCOME_TRY(run_restarts_with_budget(objective, bounds, options_.optimizer,
                                               options_.optimizer_restarts, options_.random_seed, initial,
                                               state, optimization_results_));
    if (!std::isfinite(state.best)) {
        return boost::outcome_v2::failure(state.last_error);
    }
    record_partial_result(optimization_results_, state.best_theta, state.best, state.total_evals);
    return candidate_kernel.set_theta(state.best_theta);
}

GPRResult<Prediction> GPREngine::predict(const Matrix &x, bool return_covariance, PredictionTarget target,
                                         const Kernel &kernel) const {
    if (fitted_ && x.cols() != x_.cols()) {
        return boost::outcome_v2::failure(GPRError::InvalidPredictionShape);
    }
    if (!x.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    BOOST_OUTCOME_TRY(kernel.validate_input(x.cols()));
    const bool same = target == PredictionTarget::Observation;
    Matrix transformed;
    if (fitted_ && options_.standardize_x) {
        transformed = transform_x(x);
    }
    const Matrix &query = fitted_ && options_.standardize_x ? transformed : x;
    if (!query.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    Prediction result{Vector::Zero(query.rows()), Vector(query.rows()), Matrix{}};
    Eigen::MatrixXd solved;
    if (fitted_) {
        Matrix cross = Matrix::Zero(query.rows(), x_.rows());
        kernel.add_cross_covariance(query, x_, 1.0, cross);
        result.mean.noalias() = cross * weights_;
        solved = cholesky_.solve_lower(cross.transpose());
    }
    Vector prior_diag = Vector::Zero(query.rows());
    kernel.add_diagonal(query, same, 1.0, prior_diag);
    Vector variance(query.rows());
    for (Eigen::Index row = 0; row < query.rows(); ++row) {
        const double reduction = fitted_ ? solved.col(row).squaredNorm() : 0.0;
        BOOST_OUTCOME_TRY(auto value, posterior_variance(prior_diag[row], reduction, solved.rows()));
        variance[row] = value;
    }
    Matrix posterior;
    if (return_covariance) {
        Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(query.rows(), query.rows());
        kernel.add_symmetric_covariance(query, same, 1.0, lower);
        posterior = symmetric_from_lower(lower);
        if (fitted_) {
            posterior.noalias() -= solved.transpose() * solved;
        }
        posterior.diagonal() = variance;
    }
    BOOST_OUTCOME_TRY(
        fill_prediction_outputs(fitted_, return_covariance, variance, posterior, scale_, mean_, result));
    return result;
}

GPRResult<Eigen::Index> GPREngine::n_features_in() const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    return x_.cols();
}

GPRResult<double> GPREngine::mean_offset() const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    return mean_;
}

GPRResult<void> GPREngine::validate_point_prediction(Eigen::Index features) const {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    if (features != x_.cols()) {
        return boost::outcome_v2::failure(GPRError::InvalidPredictionShape);
    }
    return boost::outcome_v2::success();
}

GPRResult<PosteriorPoint> GPREngine::posterior_with_gradients(Point point, PredictionTarget target,
                                                              const Kernel &kernel) const {
    if (!point.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    const bool same = target == PredictionTarget::Observation;
    const Vector query_point =
        options_.standardize_x ? Vector(((point - x_mean_).array() / x_scale_.array()).matrix())
                               : Vector(point);
    if (!query_point.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    Matrix point_row = query_point.transpose();
    Matrix cross_row = Matrix::Zero(1, x_.rows());
    kernel.add_cross_covariance(point_row, x_, 1.0, cross_row);
    const Vector cross = cross_row.row(0).transpose();
    const Eigen::MatrixXd solved = cholesky_.solve(cross);
    BOOST_OUTCOME_TRY(auto variance,
                      posterior_variance(kernel.value(query_point, query_point, same),
                                         cross.dot(solved.col(0)), x_.rows()));
    const double stddev = std::sqrt(variance);
    PosteriorPoint result;
    result.mean = cross.dot(weights_) * scale_ + mean_;
    result.standard_deviation = stddev * scale_;
    result.mean_gradient = Vector::Zero(query_point.size());
    result.standard_deviation_gradient = Vector::Zero(query_point.size());
    Vector diag_grad = Vector::Zero(query_point.size());
    kernel.contract_spatial_gradients(query_point, x_, weights_, solved.col(0), same,
                                      result.mean_gradient, result.standard_deviation_gradient, diag_grad);
    result.mean_gradient *= scale_;
    if (stddev > 0.0) {
        result.standard_deviation_gradient =
            (diag_grad - 2.0 * result.standard_deviation_gradient) * (scale_ / (2.0 * stddev));
    } else {
        result.standard_deviation_gradient.setZero();
    }
    if (options_.standardize_x) {
        result.mean_gradient.array() /= x_scale_.array();
        result.standard_deviation_gradient.array() /= x_scale_.array();
    }
    if (!std::isfinite(result.mean) || !std::isfinite(result.standard_deviation) ||
        !result.mean_gradient.allFinite() || !result.standard_deviation_gradient.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFinitePrediction);
    }
    return result;
}

GPRResult<void> GPREngine::append_observation(Point x_new, double y_new, const Kernel &kernel) {
    if (!fitted_) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    // A two-argument append cannot supply the variance for a new row.
    if (options_.sample_noise.size() != 0) {
        return boost::outcome_v2::failure(GPRError::InvalidSampleNoiseSize);
    }
    if (x_new.size() != x_.cols()) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    if (!x_new.allFinite() || !std::isfinite(y_new)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingData);
    }
    const Vector x_std = options_.standardize_x
        ? Vector(((x_new - x_mean_).array() / x_scale_.array()).matrix())
        : Vector(x_new);
    const double y_std = options_.normalize_y ? (y_new - mean_) / scale_ : y_new;
    if (!x_std.allFinite() || !std::isfinite(y_std)) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingResult);
    }
    Matrix point_row = x_std.transpose();
    Matrix cross_row = Matrix::Zero(1, x_.rows());
    kernel.add_cross_covariance(point_row, x_, 1.0, cross_row);
    const Vector cross = cross_row.row(0).transpose();
    const double base_diag = kernel.value(x_std, x_std, true) + options_.alpha + used_jitter_;
    Cholesky next_chol = cholesky_;
    GPRResult<void> chol_status = next_chol.append_row_col(cross, base_diag);
    if (!chol_status && options_.adaptive_jitter) {
        for (const double jitter : kJitterLadder) {
            if (jitter <= 0.0) {
                continue;
            }
            next_chol = cholesky_;
            chol_status = next_chol.append_row_col(cross, base_diag + jitter);
            if (chol_status) {
                break;
            }
        }
    }
    BOOST_OUTCOME_TRY(chol_status);
    const Eigen::Index n = x_.rows();
    x_raw_.conservativeResize(n + 1, Eigen::NoChange);
    x_raw_.row(n) = x_new.transpose();
    y_raw_.conservativeResize(n + 1);
    y_raw_[n] = y_new;
    x_.conservativeResize(n + 1, Eigen::NoChange);
    x_.row(n) = x_std.transpose();
    y_.conservativeResize(n + 1);
    y_[n] = y_std;
    cholesky_ = std::move(next_chol);
    weights_ = cholesky_.solve(y_).col(0);
    likelihood_ = likelihood_value(cholesky_, weights_);
    return boost::outcome_v2::success();
}

Matrix sample_scrambled_halton_points(Eigen::Index count, Eigen::Index dimensions, std::uint64_t offset,
                                      std::uint64_t seed) {
    Matrix points(count, dimensions);
    if (count <= 0 || dimensions <= 0) {
        return points;
    }
    const auto primes = first_primes(static_cast<std::size_t>(dimensions));
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
    for (Eigen::Index col = 0; col < dimensions; ++col) {
        const std::uint64_t base = primes[static_cast<std::size_t>(col)];
        std::vector<std::uint64_t> perm(static_cast<std::size_t>(base));
        std::iota(perm.begin(), perm.end(), std::uint64_t{0});
        std::shuffle(perm.begin(), perm.end(), rng);
        const double inv_base = 1.0 / static_cast<double>(base);
        for (Eigen::Index row = 0; row < count; ++row) {
            std::uint64_t index = offset + static_cast<std::uint64_t>(row);
            double result = 0.0;
            double factor = inv_base;
            while (index > 0) {
                result += factor * static_cast<double>(perm[static_cast<std::size_t>(index % base)]);
                index /= base;
                factor *= inv_base;
            }
            points(row, col) = result;
        }
    }
    return points;
}

Matrix sample_latin_hypercube(Eigen::Index count, Eigen::Index dimensions, std::uint64_t seed) {
    Matrix points(count, dimensions);
    if (count <= 0 || dimensions <= 0) {
        return points;
    }
    std::mt19937_64 rng(seed ^ 0xD1B54A32D192ED03ULL);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<Eigen::Index> order(static_cast<std::size_t>(count));
    const double inv_count = 1.0 / static_cast<double>(count);
    for (Eigen::Index col = 0; col < dimensions; ++col) {
        std::iota(order.begin(), order.end(), Eigen::Index{0});
        std::shuffle(order.begin(), order.end(), rng);
        for (Eigen::Index row = 0; row < count; ++row) {
            const auto stratum = static_cast<double>(order[static_cast<std::size_t>(row)]);
            points(row, col) = (stratum + uniform(rng)) * inv_count;
        }
    }
    return points;
}

Matrix map_unit_to_bounds(const Matrix &unit_points, const Bounds &bounds) {
    Matrix mapped(unit_points.rows(), unit_points.cols());
    for (Eigen::Index col = 0; col < unit_points.cols(); ++col) {
        const double lo = bounds.lower[col];
        const double hi = bounds.upper[col];
        mapped.col(col) = (lo + (hi - lo) * unit_points.col(col).array()).cwiseMax(lo).cwiseMin(hi);
    }
    return mapped;
}

} // namespace detail

GPRResult<GaussianProcessRegressor> fit_gpr(const Matrix &x, const Vector &y, KernelSpec kernel,
                                           GPROptions options) {
    BOOST_OUTCOME_TRY(auto owned, std::move(kernel).build());
    GaussianProcessRegressor model(std::move(owned), std::move(options));
    BOOST_OUTCOME_TRY(model.fit(x, y));
    return model;
}

GPRResult<GaussianProcessRegressor> fit_gpr(const Matrix &x, const Vector &y) {
    if (x.rows() == 0 || x.cols() == 0 || x.rows() != y.size()) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    // Standardized pairwise distances grow as sqrt(d). Center the log-scale
    // prior there so distant points still interact at initialization.
    const double length = std::sqrt(static_cast<double>(x.cols()));
    std::vector<Parameter> scales(static_cast<std::size_t>(x.cols()),
                                  Parameter::range(length, 0.01, 10.0 * length));
    BOOST_OUTCOME_TRY(auto kernel, make_matern_ard_kernel(std::move(scales)));
    GPROptions options;
    options.standardize_x = true;
    options.normalize_y = true;
    options.adaptive_jitter = true;
    options.prior.mean = kernel->theta();
    options.prior.standard_deviation = Vector::Constant(kernel->parameter_count(), 1.5);
    options.prior.standard_deviation.tail(1).setConstant(2.5);
    GaussianProcessRegressor model(std::move(kernel), std::move(options));
    BOOST_OUTCOME_TRY(model.fit(x, y));
    return model;
}

GPRResult<void> GaussianProcessRegressor::fit(const Matrix &x, const Vector &y) {
    BOOST_OUTCOME_TRY(engine_.validate_fit_inputs(x, y, *kernel_));
    detail::GPREngine candidate_engine(engine_.options());
    std::unique_ptr<Kernel> candidate_kernel = kernel_->clone();
    BOOST_OUTCOME_TRY(const bool mutated, candidate_engine.fit_validated(x, y, *candidate_kernel));
    if (mutated) {
        kernel_ = std::move(candidate_kernel);
    }
    engine_ = std::move(candidate_engine);
    return boost::outcome_v2::success();
}

GPRResult<void> GaussianProcessRegressor::append_observation(Point x_new, double y_new) {
    return engine_.append_observation(x_new, y_new, *kernel_);
}

GPRResult<Likelihood> GaussianProcessRegressor::log_marginal_likelihood(Point theta) const {
    if (!engine_.is_fitted()) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    if (theta.size() != kernel_->parameter_count()) {
        return boost::outcome_v2::failure(GPRError::InvalidThetaSize);
    }
    std::unique_ptr<Kernel> candidate = kernel_->clone();
    BOOST_OUTCOME_TRY(candidate->set_theta(theta));
    return engine_.evaluate_likelihood(*candidate);
}

GPRResult<Likelihood> GaussianProcessRegressor::log_posterior(Point theta) const {
    if (!engine_.is_fitted()) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    if (theta.size() != kernel_->parameter_count()) {
        return boost::outcome_v2::failure(GPRError::InvalidThetaSize);
    }
    std::unique_ptr<Kernel> candidate = kernel_->clone();
    BOOST_OUTCOME_TRY(candidate->set_theta(theta));
    return engine_.evaluate_posterior(theta, *candidate);
}

GPRResult<Prediction> GaussianProcessRegressor::predict(const Matrix &x, bool return_covariance,
                                                        PredictionTarget target) const {
    if (!is_fitted()) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    return engine_.predict(x, return_covariance, target, *kernel_);
}

GPRResult<PosteriorPoint> GaussianProcessRegressor::predict_with_gradients(Point point,
                                                                           PredictionTarget target) const {
    BOOST_OUTCOME_TRY(engine_.validate_point_prediction(point.size()));
    return engine_.posterior_with_gradients(point, target, *kernel_);
}

GPRResult<OptimizationResult> optimize_acquisition(const GaussianProcessRegressor &model,
                                                   const AcquisitionFunction &acquisition,
                                                   const Matrix &starts, const Bounds &bounds,
                                                   const LBFGSBOptions &options) {
    AcquisitionOptimizeOptions acq_options;
    acq_options.optimizer = options;
    return detail::optimize_acquisition_with_options(model.engine(), model.kernel(), acquisition, starts,
                                                     bounds, acq_options);
}

GPRResult<OptimizationResult> optimize_acquisition(const GaussianProcessRegressor &model,
                                                   const AcquisitionFunction &acquisition,
                                                   const Bounds &bounds,
                                                   const AcquisitionOptimizeOptions &options) {
    const auto &engine = model.engine();
    const auto &kernel = model.kernel();
    BOOST_OUTCOME_TRY(engine.validate_point_prediction(bounds.lower.size()));
    if (!detail::valid_optimizer_bounds(bounds, bounds.lower.size()) || !bounds.lower.allFinite() ||
        !bounds.upper.allFinite()) {
        return boost::outcome_v2::failure(GPRError::InvalidOptimizerBounds);
    }
    const Eigen::Index dims = bounds.lower.size();
    const int raw_count = std::max(options.raw_samples, options.num_restarts);
    const std::uint64_t offset = 1ULL + options.random_seed * 997ULL;
    const Matrix unit_samples =
        detail::sample_scrambled_halton_points(raw_count, dims, offset, options.random_seed);
    const Matrix candidates = detail::map_unit_to_bounds(unit_samples, bounds);
    BOOST_OUTCOME_TRY(auto pred, engine.predict(candidates, false, PredictionTarget::Latent, kernel));

    const double sign = acquisition.maximize() ? -1.0 : 1.0;
    const auto space = detail::NormalizedSearchSpace::create(bounds, true);
    const Matrix &history = engine.training_x_raw();
    std::vector<double> scores(static_cast<std::size_t>(raw_count), std::numeric_limits<double>::infinity());
    bool any_non_duplicate = false;
    for (Eigen::Index row = 0; row < raw_count; ++row) {
        const auto val = detail::evaluate_acquisition(acquisition, pred.mean[row],
                                                      pred.standard_deviation[row]);
        if (!val || !std::isfinite(val.value().value)) {
            continue;
        }
        const bool dup = options.min_distance_tol > 0.0 &&
            space.too_close_to_history(candidates.row(row).transpose(), history, options.min_distance_tol);
        if (!dup) {
            any_non_duplicate = true;
            scores[static_cast<std::size_t>(row)] = sign * val.value().value;
        }
    }
    if (!any_non_duplicate) {
        for (Eigen::Index row = 0; row < raw_count; ++row) {
            const auto val = detail::evaluate_acquisition(acquisition, pred.mean[row],
                                                          pred.standard_deviation[row]);
            if (val && std::isfinite(val.value().value)) {
                scores[static_cast<std::size_t>(row)] = sign * val.value().value;
            }
        }
    }
    const auto top = detail::select_top_indices(scores, options.num_restarts);
    Matrix starts(static_cast<Eigen::Index>(top.size()), dims);
    for (std::size_t i = 0; i < top.size(); ++i) {
        starts.row(static_cast<Eigen::Index>(i)) = candidates.row(top[i]);
    }
    return detail::optimize_acquisition_with_options(engine, kernel, acquisition, starts, bounds, options);
}

} // namespace super_gpr
