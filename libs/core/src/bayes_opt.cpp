#include <algorithm>
#include <boost/outcome/try.hpp>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <super_gpr/bayes_opt.hpp>
#include <utility>
#include <vector>

namespace super_gpr {
namespace {

bool valid_bo_bounds(const Bounds &bounds) {
    return bounds.lower.size() > 0 && bounds.lower.size() == bounds.upper.size() &&
           bounds.lower.allFinite() && bounds.upper.allFinite() &&
           (bounds.lower.array() < bounds.upper.array()).all();
}

bool valid_bo_options(const BayesOptOptions &options) {
    if (!valid_bo_bounds(options.bounds)) {
        return false;
    }
    if (options.initial_points < 0 || options.refit_every <= 0 || options.raw_samples <= 0 ||
        options.num_restarts <= 0 || options.num_constraints < 0 || options.kernel_select_every <= 0 ||
        options.gp_optimizer_restarts < 0) {
        return false;
    }
    if (!std::isfinite(options.duplicate_tol) || options.duplicate_tol < 0.0 ||
        !std::isfinite(options.kappa) || options.kappa < 0.0 || !std::isfinite(options.xi)) {
        return false;
    }
    if (options.trust_region.enabled) {
        const auto &tr = options.trust_region;
        if (!std::isfinite(tr.initial_length) || !std::isfinite(tr.min_length) ||
            !std::isfinite(tr.max_length) || tr.min_length <= 0.0 ||
            tr.initial_length < tr.min_length || tr.max_length < tr.initial_length ||
            tr.success_tolerance <= 0 || tr.failure_tolerance < 0) {
            return false;
        }
    }
    return true;
}

double min_normalized_distance2(const Vector &point, const Matrix &history, const Vector &span) {
    double min_dist2 = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < history.rows(); ++row) {
        double dist2 = 0.0;
        for (Eigen::Index col = 0; col < history.cols(); ++col) {
            const double diff = (point[col] - history(row, col)) / span[col];
            dist2 += diff * diff;
        }
        min_dist2 = std::min(min_dist2, dist2);
    }
    return min_dist2;
}

Vector vector_from_std(const std::vector<double> &values) {
    Vector result(static_cast<Eigen::Index>(values.size()));
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[static_cast<Eigen::Index>(i)] = values[i];
    }
    return result;
}

// Evaluates sum_j log P(c_j(x) <= 0) and its gradient w.r.t. raw x.
bool evaluate_log_feasibility(const std::vector<GaussianProcessRegressor> &constraints, const Vector &point,
                              bool with_grad, double &log_pf, Vector &grad_out) {
    log_pf = 0.0;
    if (with_grad) {
        grad_out.setZero(point.size());
    }
    for (const auto &gp : constraints) {
        constexpr double sigma_floor = 1e-12;
        if (with_grad) {
            const auto post = gp.predict_with_gradients(point, PredictionTarget::Latent);
            if (!post) {
                return false;
            }
            const auto &p = post.value();
            const double sigma = std::max(p.standard_deviation, sigma_floor);
            const double z = -p.mean / sigma;
            log_pf += detail::log_normal_cdf(z);
            const double ratio = detail::inverse_mills_ratio(z);
            grad_out -= (ratio / sigma) * p.mean_gradient;
            if (p.standard_deviation > sigma_floor) {
                grad_out -= (ratio * z / sigma) * p.standard_deviation_gradient;
            }
        } else {
            const Matrix row = point.transpose();
            const auto pred = gp.predict(row, false, PredictionTarget::Latent);
            if (!pred) {
                return false;
            }
            const double mu = pred.value().mean[0];
            const double sigma = std::max(pred.value().standard_deviation[0], sigma_floor);
            log_pf += detail::log_normal_cdf(-mu / sigma);
        }
    }
    return std::isfinite(log_pf) && (!with_grad || grad_out.allFinite());
}

double sum_log_feasibility_row(const std::vector<Prediction> &c_preds, Eigen::Index row) {
    double log_pf = 0.0;
    for (const auto &cp : c_preds) {
        const double sigma = std::max(cp.standard_deviation[row], 1e-12);
        log_pf += detail::log_normal_cdf(-cp.mean[row] / sigma);
    }
    return log_pf;
}

std::vector<Eigen::Index> top_constrained_indices(const Prediction &obj_pred,
                                                  const std::vector<Prediction> &c_preds,
                                                  const Matrix &candidates, const Matrix &excluded,
                                                  const Vector &span, const AcquisitionFunction &acquisition,
                                                  bool feasibility_only, double duplicate_tol,
                                                  int num_restarts) {
    const Eigen::Index n_raw = candidates.rows();
    const double tol2 = duplicate_tol * duplicate_tol;
    std::vector<double> scores(static_cast<std::size_t>(n_raw), -std::numeric_limits<double>::infinity());
    bool any_non_dup = false;
    for (Eigen::Index row = 0; row < n_raw; ++row) {
        const Vector pt = candidates.row(row).transpose();
        if (duplicate_tol > 0.0 && excluded.rows() > 0 &&
            min_normalized_distance2(pt, excluded, span) < tol2) {
            continue;
        }
        any_non_dup = true;
        double score = sum_log_feasibility_row(c_preds, row);
        if (!feasibility_only) {
            const auto acq =
                acquisition.evaluate(obj_pred.mean[row], obj_pred.standard_deviation[row]);
            score += acquisition.maximize() ? acq.value : -acq.value;
        }
        if (std::isfinite(score)) {
            scores[static_cast<std::size_t>(row)] = score;
        }
    }
    if (!any_non_dup) {
        for (Eigen::Index row = 0; row < n_raw; ++row) {
            scores[static_cast<std::size_t>(row)] = sum_log_feasibility_row(c_preds, row);
        }
    }
    std::vector<Eigen::Index> order(static_cast<std::size_t>(n_raw));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    const auto keep = std::min(order.size(), static_cast<std::size_t>(std::max(1, num_restarts)));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](Eigen::Index a, Eigen::Index b) {
                          return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
                      });
    order.resize(keep);
    return order;
}

bool budget_expired(bool has_budget, std::chrono::steady_clock::time_point start, double limit_ms) {
    if (!has_budget) {
        return false;
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() >=
           limit_ms;
}

bool evaluate_constrained_point(const GaussianProcessRegressor &obj_gp,
                                const std::vector<GaussianProcessRegressor> &constraint_gps,
                                const AcquisitionFunction &acquisition, bool feasibility_only,
                                double sign, const Vector &raw, double &total, Vector &g_total) {
    double log_pf = 0.0;
    Vector g_pf;
    if (!evaluate_log_feasibility(constraint_gps, raw, true, log_pf, g_pf)) {
        return false;
    }
    total = log_pf;
    g_total = g_pf;
    if (!feasibility_only) {
        const auto post = obj_gp.predict_with_gradients(raw, PredictionTarget::Latent);
        if (!post) {
            return false;
        }
        const auto &p = post.value();
        const auto acq = acquisition.evaluate(p.mean, p.standard_deviation);
        total += sign * acq.value;
        g_total += sign * (acq.mean_derivative * p.mean_gradient +
                           acq.deviation_derivative * p.standard_deviation_gradient);
    }
    return std::isfinite(total) && g_total.allFinite();
}

void update_constrained_best(const Vector &raw_x, double score, const Matrix &excluded, const Vector &span,
                             double duplicate_tol, double tol2, Vector &best_x, double &best_score,
                             Vector &best_distinct_x, double &best_distinct_score, bool &has_distinct) {
    if (score > best_score) {
        best_score = score;
        best_x = raw_x;
    }
    const bool distinct = duplicate_tol <= 0.0 || excluded.rows() == 0 ||
                          min_normalized_distance2(raw_x, excluded, span) >= tol2;
    if (distinct && score > best_distinct_score) {
        has_distinct = true;
        best_distinct_score = score;
        best_distinct_x = raw_x;
    }
}

// Constrained two-stage acquisition optimizer maximizing log_acq(x) + sum_j log P(c_j(x) <= 0)
// (or pure feasibility search when no feasible point has been observed yet).
GPRResult<Vector> optimize_constrained_acquisition(const GaussianProcessRegressor &obj_gp,
                                                   const std::vector<GaussianProcessRegressor> &constraint_gps,
                                                   const AcquisitionFunction &acquisition,
                                                   bool feasibility_only, const Bounds &bounds,
                                                   const Matrix &excluded, double duplicate_tol,
                                                   int raw_samples, int num_restarts,
                                                   double time_budget_ms, std::uint64_t seed) {
    const Eigen::Index dims = bounds.lower.size();
    const Vector origin = bounds.lower;
    const Vector span = bounds.upper - bounds.lower;
    const Bounds unit_bounds{Vector::Zero(dims), Vector::Ones(dims)};
    const int n_raw = std::max(raw_samples, num_restarts);
    const Matrix unit_samples =
        detail::sample_scrambled_halton_points(n_raw, dims, 1ULL + seed * 997ULL, seed);
    const Matrix candidates = detail::map_unit_to_bounds(unit_samples, bounds);

    Prediction obj_pred;
    if (!feasibility_only) {
        BOOST_OUTCOME_TRY(obj_pred, obj_gp.predict(candidates, false, PredictionTarget::Latent));
    }
    std::vector<Prediction> c_preds;
    c_preds.reserve(constraint_gps.size());
    for (const auto &cgp : constraint_gps) {
        BOOST_OUTCOME_TRY(auto cp, cgp.predict(candidates, false, PredictionTarget::Latent));
        c_preds.push_back(std::move(cp));
    }

    const auto top = top_constrained_indices(obj_pred, c_preds, candidates, excluded, span, acquisition,
                                             feasibility_only, duplicate_tol, num_restarts);
    const auto t_start = std::chrono::steady_clock::now();
    const bool has_budget = time_budget_ms > 0.0;
    const double tol2 = duplicate_tol * duplicate_tol;
    const double sign = acquisition.maximize() ? 1.0 : -1.0;

    auto objective = [&](const Vector &u, Vector &grad_u) -> ObjectiveResult {
        if (budget_expired(has_budget, t_start, time_budget_ms)) {
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        }
        const Vector raw = (origin.array() + span.array() * u.array()).matrix();
        double total = 0.0;
        Vector g_total;
        if (!evaluate_constrained_point(obj_gp, constraint_gps, acquisition, feasibility_only, sign, raw,
                                        total, g_total)) {
            grad_u.setZero(dims);
            return std::numeric_limits<double>::infinity();
        }
        grad_u = (-g_total.array() * span.array()).matrix();
        return -total;
    };

    Vector best_x = candidates.row(top.front()).transpose();
    double best_score = -std::numeric_limits<double>::infinity();
    Vector best_distinct_x = best_x;
    double best_distinct_score = -std::numeric_limits<double>::infinity();
    bool has_distinct = false;
    LBFGSBOptions lbfgs_opt;
    lbfgs_opt.max_iterations = 80;
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (i > 0 && budget_expired(has_budget, t_start, time_budget_ms)) {
            break;
        }
        auto outcome = minimize_lbfgsb(objective, unit_samples.row(top[i]).transpose(), unit_bounds,
                                       lbfgs_opt);
        if (!outcome) {
            continue;
        }
        const Vector raw_x = (origin.array() + span.array() * outcome.value().x.array()).matrix();
        update_constrained_best(raw_x, -outcome.value().value, excluded, span, duplicate_tol, tol2, best_x,
                                best_score, best_distinct_x, best_distinct_score, has_distinct);
    }
    return has_distinct ? best_distinct_x : best_x;
}

} // namespace

BayesianOptimizer::BayesianOptimizer(BayesOptOptions options)
    : options_(std::move(options)),
      initial_points_(options_.initial_points > 0
                          ? options_.initial_points
                          : std::min(20, std::max(5, 2 * static_cast<int>(options_.bounds.lower.size())))),
      halton_cursor_(1ULL + options_.random_seed * 1009ULL),
      tr_length_(options_.trust_region.initial_length),
      tr_failure_tolerance_(options_.trust_region.failure_tolerance > 0
                                ? options_.trust_region.failure_tolerance
                                : std::max(4, static_cast<int>(options_.bounds.lower.size()))),
      tr_warmup_end_(static_cast<Eigen::Index>(initial_points_)) {
    const Eigen::Index dims = options_.bounds.lower.size();
    history_x_.resize(0, dims);
    history_constraints_.resize(0, options_.num_constraints);
}

GPRResult<BayesianOptimizer> BayesianOptimizer::create(BayesOptOptions options) {
    if (!valid_bo_options(options)) {
        return boost::outcome_v2::failure(GPRError::InvalidOptimizerOptions);
    }
    return BayesianOptimizer(std::move(options));
}

bool BayesianOptimizer::is_feasible(const Vector &constraints) const {
    if (options_.num_constraints == 0) {
        return true;
    }
    return (constraints.array() <= 0.0).all();
}

void BayesianOptimizer::update_trust_region_state(const Vector &x, double y, bool feasible) {
    const bool in_warmup = history_x_.rows() <= tr_warmup_end_;
    const bool tr_improved = !tr_has_best_ || (feasible && !tr_has_feasible_) ||
                             (feasible == tr_has_feasible_ && y < tr_best_y_);
    const double rel_tol = tr_has_best_ ? 1e-3 * std::max(1.0, std::abs(tr_best_y_)) : 0.0;
    const bool strict_improvement =
        tr_has_best_ && ((feasible && !tr_has_feasible_) ||
                         (feasible == tr_has_feasible_ && y < tr_best_y_ - rel_tol));

    if (tr_improved) {
        tr_best_x_ = x;
        tr_best_y_ = y;
        tr_has_best_ = true;
        if (feasible) {
            tr_has_feasible_ = true;
        }
    }
    if (in_warmup) {
        return;
    }
    if (strict_improvement) {
        ++tr_success_count_;
        tr_failure_count_ = 0;
        if (tr_success_count_ >= options_.trust_region.success_tolerance) {
            tr_length_ = std::min(options_.trust_region.max_length, 2.0 * tr_length_);
            tr_success_count_ = 0;
        }
        return;
    }
    tr_success_count_ = 0;
    ++tr_failure_count_;
    if (tr_failure_count_ >= tr_failure_tolerance_) {
        tr_length_ *= 0.5;
        tr_failure_count_ = 0;
        if (tr_length_ < options_.trust_region.min_length) {
            tr_length_ = options_.trust_region.initial_length;
            tr_has_best_ = false;
            tr_has_feasible_ = false;
            tr_best_y_ = std::numeric_limits<double>::infinity();
            tr_start_idx_ = history_x_.rows();
            tr_needs_restart_ = true;
            ++tr_restart_count_;
        }
    }
}

void BayesianOptimizer::update_best_and_trust_region(const Vector &x, double y, bool feasible) {
    const bool improved = (feasible && !has_feasible_) ||
                          (feasible == has_feasible_ && y < best_y_) ||
                          (!has_best_);
    if (improved) {
        best_x_ = x;
        best_y_ = y;
        has_best_ = true;
        if (feasible) {
            has_feasible_ = true;
        }
    }
    if (options_.trust_region.enabled) {
        update_trust_region_state(x, y, feasible);
    }
}

GPRResult<void> BayesianOptimizer::tell(const Vector &x, double y, const Vector &constraints) {
    if (x.size() != dimensions() || !x.allFinite() || !std::isfinite(y)) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    if (constraints.size() != options_.num_constraints ||
        (options_.num_constraints > 0 && !constraints.allFinite())) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    const Eigen::Index n = history_x_.rows();
    history_x_.conservativeResize(n + 1, Eigen::NoChange);
    history_x_.row(n) = x.transpose();
    history_y_.push_back(y);
    if (options_.num_constraints > 0) {
        history_constraints_.conservativeResize(n + 1, Eigen::NoChange);
        history_constraints_.row(n) = constraints.transpose();
    }
    update_best_and_trust_region(x, y, is_feasible(constraints));
    ++observations_since_refit_;
    ++observations_since_kernel_select_;
    return boost::outcome_v2::success();
}

GPRResult<void> BayesianOptimizer::tell_batch(const Matrix &x, const Vector &y, const Matrix &constraints) {
    if (x.cols() != dimensions() || x.rows() != y.size()) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    if (options_.num_constraints > 0 &&
        (constraints.rows() != x.rows() || constraints.cols() != options_.num_constraints)) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        const Vector c = options_.num_constraints > 0 ? Vector(constraints.row(row).transpose()) : Vector{};
        BOOST_OUTCOME_TRY(tell(x.row(row).transpose(), y[row], c));
    }
    return boost::outcome_v2::success();
}

GPRResult<void> BayesianOptimizer::tell_failed(const Vector &x) {
    if (x.size() != dimensions() || !x.allFinite()) {
        return boost::outcome_v2::failure(GPRError::InvalidTrainingShape);
    }
    failed_x_.push_back(x);
    return boost::outcome_v2::success();
}

Vector BayesianOptimizer::trust_region_center() const {
    Vector center = tr_has_best_ ? tr_best_x_ : best_x_;
    const Eigen::Index n = history_x_.rows();
    if (options_.incumbent != IncumbentStrategy::NoisyPosteriorMean || model_ == nullptr ||
        n <= tr_start_idx_) {
        return center;
    }
    const Eigen::Index count = n - tr_start_idx_;
    const Matrix epoch_x = history_x_.bottomRows(count);
    const auto pred = model_->predict(epoch_x, false, PredictionTarget::Latent);
    if (!pred) {
        return center;
    }
    double best_mu = std::numeric_limits<double>::infinity();
    Eigen::Index best_row = -1;
    for (Eigen::Index row = 0; row < count; ++row) {
        const Eigen::Index hist_row = tr_start_idx_ + row;
        const bool feasible = options_.num_constraints == 0 ||
                              (history_constraints_.row(hist_row).array() <= 0.0).all();
        if (feasible && pred.value().mean[row] < best_mu) {
            best_mu = pred.value().mean[row];
            best_row = row;
        }
    }
    if (best_row >= 0) {
        center = epoch_x.row(best_row).transpose();
    }
    return center;
}

Bounds BayesianOptimizer::active_bounds() const {
    if (!options_.trust_region.enabled || !tr_has_best_ || tr_needs_restart_) {
        return options_.bounds;
    }
    const Eigen::Index dims = dimensions();
    const Vector center = trust_region_center();
    const Vector global_span = options_.bounds.upper - options_.bounds.lower;
    Vector weights = Vector::Ones(dims);
    if (model_ != nullptr && model_->kernel().parameter_count() == dims + 2) {
        const Vector theta = model_->kernel().theta();
        Vector raw_ls(dims);
        double log_sum = 0.0;
        for (Eigen::Index j = 0; j < dims; ++j) {
            raw_ls[j] = std::exp(theta[1 + j]);
            log_sum += theta[1 + j];
        }
        const double geom_mean = std::exp(log_sum / static_cast<double>(dims));
        if (std::isfinite(geom_mean) && geom_mean > 0.0) {
            for (Eigen::Index j = 0; j < dims; ++j) {
                weights[j] = std::max(0.2, std::min(5.0, raw_ls[j] / geom_mean));
            }
        }
    }
    Bounds tr_bounds = options_.bounds;
    for (Eigen::Index j = 0; j < dims; ++j) {
        const double half = 0.5 * tr_length_ * weights[j] * global_span[j];
        tr_bounds.lower[j] = std::max(options_.bounds.lower[j], center[j] - half);
        tr_bounds.upper[j] = std::min(options_.bounds.upper[j], center[j] + half);
        if (tr_bounds.upper[j] <= tr_bounds.lower[j]) {
            tr_bounds.lower[j] = options_.bounds.lower[j];
            tr_bounds.upper[j] = options_.bounds.upper[j];
        }
    }
    return tr_bounds;
}

void BayesianOptimizer::OutputWarp::fit(const Vector &y) {
    active = false;
    center = 0.0;
    scale = 1.0;
    if (y.size() < 4) {
        return;
    }
    std::vector<double> sorted(static_cast<std::size_t>(y.size()));
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        sorted[static_cast<std::size_t>(i)] = y[i];
    }
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    center = n % 2 == 1 ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    scale = sorted[(3 * n) / 4] - sorted[n / 4];
    if (!std::isfinite(scale) || scale <= 1e-12) {
        scale = std::sqrt((y.array() - y.mean()).square().mean());
    }
    if (!std::isfinite(scale) || scale <= 1e-12) {
        scale = 1.0;
    }
    active = true;
}

Vector BayesianOptimizer::OutputWarp::forward(const Vector &y) const {
    if (!active) {
        return y;
    }
    return ((y.array() - center) / scale).unaryExpr([](double v) { return std::asinh(v); }).matrix();
}

Prediction BayesianOptimizer::OutputWarp::inverse(const Prediction &warped) const {
    if (!active) {
        return warped;
    }
    Prediction raw = warped;
    for (Eigen::Index i = 0; i < warped.mean.size(); ++i) {
        const double mu = warped.mean[i];
        const double sd = std::max(0.0, warped.standard_deviation[i]);
        if (std::abs(mu) + 2.0 * sd > 20.0 || sd > 2.5) {
            const double safe_mu = std::max(-20.0, std::min(20.0, mu));
            raw.mean[i] = center + scale * std::sinh(safe_mu);
            raw.standard_deviation[i] = scale * std::cosh(safe_mu) * sd;
            continue;
        }
        const double s2 = sd * sd;
        const double e_half = std::exp(0.5 * s2);
        const double sh = std::sinh(mu);
        raw.mean[i] = center + scale * e_half * sh;
        const double var = 0.5 * (std::exp(2.0 * s2) * std::cosh(2.0 * mu) - 1.0) - std::exp(s2) * sh * sh;
        raw.standard_deviation[i] = scale * std::sqrt(std::max(0.0, var));
    }
    return raw;
}

GPRResult<Prediction> BayesianOptimizer::predict_objective(const Matrix &x, PredictionTarget target) const {
    if (model_ == nullptr) {
        return boost::outcome_v2::failure(GPRError::NotFitted);
    }
    BOOST_OUTCOME_TRY(auto pred, model_->predict(x, false, target));
    return warp_.inverse(pred);
}

GPRResult<std::unique_ptr<Kernel>> BayesianOptimizer::make_kernel(AutoKernelKind kind) const {
    if (options_.kernel != nullptr) {
        return options_.kernel->clone();
    }
    const auto dims = static_cast<std::size_t>(dimensions());
    const double sqrt_d = std::sqrt(static_cast<double>(std::max<std::size_t>(1, dims)));
    const double init_ls = std::max(1.0, sqrt_d);
    const double upper_ls = std::max(20.0, 10.0 * sqrt_d);
    if (kind == AutoKernelKind::RationalQuadratic) {
        BOOST_OUTCOME_TRY(auto k, make_rq_kernel(RQOptions{}
                                                     .length_scale(Parameter::range(init_ls, 0.01, upper_ls))
                                                     .alpha(Parameter::range(1.0, 0.05, 50.0))
                                                     .amplitude(Parameter::range(1.0, 1e-3, 1e3))
                                                     .noise(Parameter::range(0.01, 1e-6, 1.0))));
        return std::unique_ptr<Kernel>(std::move(k));
    }
    const std::vector<Parameter> scales(dims, Parameter::range(init_ls, 0.01, upper_ls));
    BOOST_OUTCOME_TRY(auto k, make_matern_kernel(MaternOptions{}
                                                     .length_scales(scales)
                                                     .nu(2.5)
                                                     .amplitude(Parameter::range(1.0, 1e-3, 1e3))
                                                     .noise(Parameter::range(0.01, 1e-6, 1.0))));
    return std::unique_ptr<Kernel>(std::move(k));
}

GPRResult<GaussianProcessRegressor> BayesianOptimizer::fit_gp(const Matrix &x, const Vector &y,
                                                              AutoKernelKind kind) const {
    BOOST_OUTCOME_TRY(auto kernel, make_kernel(kind));
    GPROptions gp_opts;
    gp_opts.normalize_y = options_.normalize_y;
    gp_opts.standardize_x = options_.standardize_x;
    gp_opts.adaptive_jitter = options_.adaptive_jitter;
    gp_opts.time_budget_ms = options_.gp_time_budget_ms;
    gp_opts.optimizer_restarts = options_.gp_optimizer_restarts;
    gp_opts.random_seed = options_.random_seed;
    if (options_.kernel == nullptr && options_.use_weak_prior) {
        const Eigen::Index p = kernel->parameter_count();
        const Eigen::Index d = dimensions();
        const double log_ls_mean = 0.5 * std::log(static_cast<double>(std::max<Eigen::Index>(1, d)));
        if (kind == AutoKernelKind::Matern25ARD && p == d + 2) {
            gp_opts.prior.mean = Vector::Zero(p);
            gp_opts.prior.standard_deviation = Vector::Constant(p, 1.5);
            gp_opts.prior.mean[0] = 0.0;
            for (Eigen::Index j = 0; j < d; ++j) {
                gp_opts.prior.mean[1 + j] = log_ls_mean;
            }
            gp_opts.prior.mean[p - 1] = std::log(0.01);
            gp_opts.prior.standard_deviation[p - 1] = 2.5;
        } else if (kind == AutoKernelKind::RationalQuadratic && p == 4) {
            // theta layout for StandardKernel(RationalQuadratic): [log_amp, log_alpha, log_ls, log_noise].
            gp_opts.prior.mean = (Vector(4) << 0.0, 0.0, log_ls_mean, std::log(0.01)).finished();
            gp_opts.prior.standard_deviation = (Vector(4) << 1.5, 1.5, 1.5, 2.5).finished();
        }
    }
    GaussianProcessRegressor gp(std::move(kernel), gp_opts);
    BOOST_OUTCOME_TRY(gp.fit(x, y));
    return gp;
}

GPRResult<GaussianProcessRegressor> BayesianOptimizer::fit_best_objective_gp(const Matrix &x,
                                                                             const Vector &y) {
    if (options_.kernel != nullptr || !options_.auto_select_kernel) {
        selected_kernel_ = AutoKernelKind::Matern25ARD;
        return fit_gp(x, y, selected_kernel_);
    }
    const bool reselect = model_ == nullptr || observations_since_kernel_select_ >= options_.kernel_select_every;
    if (!reselect) {
        return fit_gp(x, y, selected_kernel_);
    }
    BOOST_OUTCOME_TRY(auto matern_gp, fit_gp(x, y, AutoKernelKind::Matern25ARD));
    auto rq_res = fit_gp(x, y, AutoKernelKind::RationalQuadratic);
    observations_since_kernel_select_ = 0;
    if (!rq_res) {
        selected_kernel_ = AutoKernelKind::Matern25ARD;
        return matern_gp;
    }
    const auto loo_m = matern_gp.loo_log_predictive_density();
    const auto loo_r = rq_res.value().loo_log_predictive_density();
    if (loo_m && loo_r && loo_r.value() > loo_m.value()) {
        selected_kernel_ = AutoKernelKind::RationalQuadratic;
        return std::move(rq_res.value());
    }
    selected_kernel_ = AutoKernelKind::Matern25ARD;
    return matern_gp;
}

bool BayesianOptimizer::try_append_recent_observations(const Vector &y_vec) {
    if (model_ == nullptr || observations_since_refit_ <= 0 ||
        observations_since_refit_ >= options_.refit_every) {
        return false;
    }
    const Eigen::Index start = model_->n_features_in() ? history_x_.rows() - observations_since_refit_ : 0;
    for (Eigen::Index row = start; row < history_x_.rows(); ++row) {
        const Vector x_row = history_x_.row(row).transpose();
        const double y_val =
            warp_.active ? std::asinh((y_vec[row] - warp_.center) / warp_.scale) : y_vec[row];
        if (!model_->append_observation(x_row, y_val)) {
            return false;
        }
        for (int c = 0; c < options_.num_constraints; ++c) {
            if (!constraint_models_[static_cast<std::size_t>(c)].append_observation(
                    x_row, history_constraints_(row, c))) {
                return false;
            }
        }
    }
    return true;
}

GPRResult<void> BayesianOptimizer::ensure_models_fitted() {
    const Vector y_vec = vector_from_std(history_y_);
    if (try_append_recent_observations(y_vec)) {
        observations_since_refit_ = 0;
        return boost::outcome_v2::success();
    }
    if (options_.output_warping) {
        warp_.fit(y_vec);
    } else {
        warp_.active = false;
    }
    const Vector target_y = warp_.forward(y_vec);
    BOOST_OUTCOME_TRY(auto obj_gp, fit_best_objective_gp(history_x_, target_y));
    model_ = std::make_unique<GaussianProcessRegressor>(std::move(obj_gp));
    constraint_models_.clear();
    constraint_models_.reserve(static_cast<std::size_t>(options_.num_constraints));
    for (int c = 0; c < options_.num_constraints; ++c) {
        const Vector cy = history_constraints_.col(c);
        BOOST_OUTCOME_TRY(auto cgp, fit_gp(history_x_, cy, AutoKernelKind::Matern25ARD));
        constraint_models_.push_back(std::move(cgp));
    }
    observations_since_refit_ = 0;
    return boost::outcome_v2::success();
}

double BayesianOptimizer::compute_incumbent(const GaussianProcessRegressor &model) const {
    const double raw_best =
        warp_.active ? std::asinh((best_y_ - warp_.center) / warp_.scale) : best_y_;
    if (options_.incumbent == IncumbentStrategy::ObservedMin) {
        return raw_best;
    }
    const auto pred = model.predict(history_x_, false, PredictionTarget::Latent);
    if (!pred) {
        return raw_best;
    }
    double best_mu = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < history_x_.rows(); ++row) {
        const bool feasible = options_.num_constraints == 0 ||
                              (history_constraints_.row(row).array() <= 0.0).all();
        if (feasible && pred.value().mean[row] < best_mu) {
            best_mu = pred.value().mean[row];
        }
    }
    return std::isfinite(best_mu) ? best_mu : raw_best;
}

std::unique_ptr<AcquisitionFunction> BayesianOptimizer::make_acquisition(double incumbent,
                                                                         int iteration) const {
    switch (options_.acquisition) {
    case AcquisitionKind::LogEI:
        return std::make_unique<LogEI>(incumbent, options_.xi);
    case AcquisitionKind::LogPI:
        return std::make_unique<LogPI>(incumbent, options_.xi);
    case AcquisitionKind::LCB:
        if (options_.adaptive_kappa) {
            return std::make_unique<LCB>(
                LCB::scheduled(static_cast<double>(iteration), static_cast<double>(dimensions())));
        }
        return std::make_unique<LCB>(options_.kappa);
    case AcquisitionKind::EI:
        return std::make_unique<EI>(incumbent, options_.xi);
    case AcquisitionKind::PI:
        return std::make_unique<PI>(incumbent, options_.xi);
    }
    return std::make_unique<LogEI>(incumbent, options_.xi);
}

Matrix BayesianOptimizer::all_excluded_points(const Matrix &extra) const {
    const Eigen::Index dims = dimensions();
    const Eigen::Index total =
        history_x_.rows() + static_cast<Eigen::Index>(failed_x_.size()) + extra.rows();
    Matrix out(total, dims);
    Eigen::Index cursor = 0;
    if (history_x_.rows() > 0) {
        out.middleRows(cursor, history_x_.rows()) = history_x_;
        cursor += history_x_.rows();
    }
    for (const auto &pt : failed_x_) {
        out.row(cursor++) = pt.transpose();
    }
    if (extra.rows() > 0) {
        out.middleRows(cursor, extra.rows()) = extra;
    }
    return out;
}

GPRResult<Vector> BayesianOptimizer::suggest_one(GaussianProcessRegressor &fantasy_model,
                                                 std::vector<GaussianProcessRegressor> &fantasy_constraints,
                                                 const Matrix &extra_history, const Bounds &search_bounds,
                                                 int iteration, std::uint64_t seed_salt) const {
    const double incumbent = compute_incumbent(fantasy_model);
    const auto acq = make_acquisition(incumbent, iteration);
    if (options_.num_constraints > 0) {
        const Matrix excluded = all_excluded_points(extra_history);
        return optimize_constrained_acquisition(
            fantasy_model, fantasy_constraints, *acq, !has_feasible_, search_bounds, excluded,
            options_.duplicate_tol, options_.raw_samples, options_.num_restarts,
            options_.acq_time_budget_ms, options_.random_seed + seed_salt);
    }
    AcquisitionOptimizeOptions acq_opts;
    acq_opts.normalize_bounds = true;
    acq_opts.raw_samples = options_.raw_samples;
    acq_opts.num_restarts = options_.num_restarts;
    acq_opts.min_distance_tol = options_.duplicate_tol;
    acq_opts.time_budget_ms = options_.acq_time_budget_ms;
    acq_opts.random_seed = options_.random_seed + seed_salt;
    BOOST_OUTCOME_TRY(auto opt, optimize_acquisition(fantasy_model, *acq, search_bounds, acq_opts));
    opt.x = opt.x.cwiseMax(options_.bounds.lower).cwiseMin(options_.bounds.upper);
    return opt.x;
}

void BayesianOptimizer::fill_warmup_point(Eigen::Index observed, int produced, Matrix &result) {
    const Eigen::Index dims = dimensions();
    if (tr_needs_restart_) {
        const Eigen::Index restart_pts =
            std::min<Eigen::Index>(initial_points_, std::max<Eigen::Index>(2, std::min<Eigen::Index>(dims, 6)));
        tr_warmup_end_ = observed + produced + restart_pts;
        const Matrix unit =
            detail::sample_latin_hypercube(restart_pts, dims, options_.random_seed + 1009ULL * (halton_cursor_++));
        pending_initial_points_ = detail::map_unit_to_bounds(unit, options_.bounds);
        pending_initial_cursor_ = 0;
        tr_needs_restart_ = false;
    } else if (pending_initial_cursor_ >= pending_initial_points_.rows()) {
        const Eigen::Index target_end = std::max<Eigen::Index>(initial_points_, tr_warmup_end_);
        const Eigen::Index remaining = std::max<Eigen::Index>(1, target_end - observed - produced);
        const Matrix unit =
            detail::sample_latin_hypercube(remaining, dims, options_.random_seed + 1009ULL * (halton_cursor_++));
        pending_initial_points_ = detail::map_unit_to_bounds(unit, options_.bounds);
        pending_initial_cursor_ = 0;
    }
    result.row(produced) = pending_initial_points_.row(pending_initial_cursor_++);
}

GPRResult<Matrix> BayesianOptimizer::suggest(int batch_size) {
    if (batch_size <= 0) {
        return boost::outcome_v2::failure(GPRError::InvalidBatchSize);
    }
    const Eigen::Index dims = dimensions();
    const Eigen::Index observed = history_x_.rows();
    Matrix result(batch_size, dims);
    int produced = 0;

    // Cold-start and TuRBO restart stratified Latin Hypercube design.
    while (produced < batch_size &&
           (observed + produced < std::max<Eigen::Index>(initial_points_, tr_warmup_end_) ||
            tr_needs_restart_)) {
        fill_warmup_point(observed, produced++, result);
    }
    if (produced == batch_size) {
        return result;
    }

    BOOST_OUTCOME_TRY(ensure_models_fitted());
    const Bounds search_bounds = active_bounds();
    GaussianProcessRegressor fantasy_model = *model_;
    std::vector<GaussianProcessRegressor> fantasy_constraints = constraint_models_;

    auto apply_fantasy = [&](const Vector &next_x) {
        double fantasy_y = best_y_;
        const auto pred =
            fantasy_model.predict(Matrix(next_x.transpose()), false, PredictionTarget::Latent);
        if (pred) {
            fantasy_y = pred.value().mean[0];
        }
        (void)fantasy_model.append_observation(next_x, fantasy_y);
        for (auto &cgp : fantasy_constraints) {
            const auto cpred = cgp.predict(Matrix(next_x.transpose()), false, PredictionTarget::Latent);
            if (cpred) {
                (void)cgp.append_observation(next_x, cpred.value().mean[0]);
            }
        }
    };

    for (; produced < batch_size; ++produced) {
        const Matrix extra = result.topRows(produced);
        ++step_counter_;
        BOOST_OUTCOME_TRY(auto next_x, suggest_one(fantasy_model, fantasy_constraints, extra, search_bounds,
                                                   static_cast<int>(observed) + produced, step_counter_));
        result.row(produced) = next_x.transpose();
        if (produced + 1 < batch_size) {
            apply_fantasy(next_x);
        }
    }
    return result;
}

GPRResult<BayesOptResult> BayesianOptimizer::optimize(const ObjectiveFn &objective, int max_evaluations,
                                                      int batch_size) {
    if (max_evaluations <= 0 || batch_size <= 0) {
        return boost::outcome_v2::failure(GPRError::InvalidBatchSize);
    }
    int used = 0;
    while (used < max_evaluations) {
        const int q = std::min(batch_size, max_evaluations - used);
        BOOST_OUTCOME_TRY(const auto batch, suggest(q));
        for (Eigen::Index row = 0; row < batch.rows(); ++row) {
            const Vector x = batch.row(row).transpose();
            const double y = objective(x);
            if (std::isfinite(y)) {
                BOOST_OUTCOME_TRY(tell(x, y));
            } else {
                BOOST_OUTCOME_TRY(tell_failed(x));
            }
            ++used;
        }
    }
    return BayesOptResult{best_x_, best_y_, has_feasible_, static_cast<int>(history_y_.size()),
                          static_cast<int>(failed_x_.size())};
}

GPRResult<BayesOptResult> BayesianOptimizer::optimize_constrained(const ConstrainedObjectiveFn &objective,
                                                                  int max_evaluations, int batch_size) {
    if (max_evaluations <= 0 || batch_size <= 0) {
        return boost::outcome_v2::failure(GPRError::InvalidBatchSize);
    }
    int used = 0;
    while (used < max_evaluations) {
        const int q = std::min(batch_size, max_evaluations - used);
        BOOST_OUTCOME_TRY(const auto batch, suggest(q));
        for (Eigen::Index row = 0; row < batch.rows(); ++row) {
            const Vector x = batch.row(row).transpose();
            const auto eval = objective(x);
            if (eval.valid && std::isfinite(eval.y) && eval.constraints.allFinite()) {
                BOOST_OUTCOME_TRY(tell(x, eval.y, eval.constraints));
            } else {
                BOOST_OUTCOME_TRY(tell_failed(x));
            }
            ++used;
        }
    }
    return BayesOptResult{best_x_, best_y_, has_feasible_, static_cast<int>(history_y_.size()),
                          static_cast<int>(failed_x_.size())};
}

} // namespace super_gpr
