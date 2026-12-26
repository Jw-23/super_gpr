#include <cmath>
#include <gtest/gtest.h>
#include <super_gpr/bayes_opt.hpp>

namespace {
using namespace super_gpr;

double branin_hoo(const Vector &x) {
    const double pi = std::acos(-1.0);
    const double x1 = x[0];
    const double x2 = x[1];
    const double a = 1.0;
    const double b = 5.1 / (4.0 * pi * pi);
    const double c = 5.0 / pi;
    const double r = 6.0;
    const double s = 10.0;
    const double t = 1.0 / (8.0 * pi);
    const double term1 = x2 - b * x1 * x1 + c * x1 - r;
    return a * term1 * term1 + s * (1.0 - t) * std::cos(x1) + s;
}

TEST(LogAcquisition, LogEIAndLogPIMatchExactValuesAndFiniteDifferencesAcrossTails) {
    const double best = 0.0;
    const LogEI log_ei(best, 0.0);
    const EI ei(best, 0.0);
    const LogPI log_pi(best, 0.0);
    const PI pi(best, 0.0);
    constexpr double step = 1e-6;

    // Moderate range: LogEI == log(EI) and LogPI == log(PI), exact partial derivatives.
    for (const double mean : {-3.0, -0.5, 0.0, 0.5, 2.0, 5.0}) {
        for (const double sigma : {0.1, 0.5, 1.5}) {
            const auto le = log_ei.evaluate(mean, sigma);
            const auto ve = ei.evaluate(mean, sigma);
            if (ve.value > 1e-200) {
                EXPECT_NEAR(le.value, std::log(ve.value), 1e-9);
            } else {
                EXPECT_TRUE(std::isfinite(le.value));
            }
            EXPECT_NEAR(le.mean_derivative,
                        (log_ei.evaluate(mean + step, sigma).value -
                         log_ei.evaluate(mean - step, sigma).value) /
                            (2.0 * step),
                        1e-6 * std::max(1.0, std::abs(le.mean_derivative)));
            EXPECT_NEAR(le.deviation_derivative,
                        (log_ei.evaluate(mean, sigma + step).value -
                         log_ei.evaluate(mean, sigma - step).value) /
                            (2.0 * step),
                        1e-6 * std::max(1.0, std::abs(le.deviation_derivative)));

            const auto lp = log_pi.evaluate(mean, sigma);
            const auto vp = pi.evaluate(mean, sigma);
            if (vp.value > 1e-200) {
                EXPECT_NEAR(lp.value, std::log(vp.value), 1e-9);
            } else {
                EXPECT_TRUE(std::isfinite(lp.value));
            }
            EXPECT_NEAR(lp.mean_derivative,
                        (log_pi.evaluate(mean + step, sigma).value -
                         log_pi.evaluate(mean - step, sigma).value) /
                            (2.0 * step),
                        1e-6 * std::max(1.0, std::abs(lp.mean_derivative)));
            EXPECT_NEAR(lp.deviation_derivative,
                        (log_pi.evaluate(mean, sigma + step).value -
                         log_pi.evaluate(mean, sigma - step).value) /
                            (2.0 * step),
                        1e-6 * std::max(1.0, std::abs(lp.deviation_derivative)));
        }
    }

    // Extreme negative tail (z = -100): vanilla EI underflows to 0 with zero gradient,
    // whereas LogEI stays finite and provides a strong informative gradient toward improvement.
    const auto vanilla_tail = ei.evaluate(100.0, 1.0);
    EXPECT_DOUBLE_EQ(vanilla_tail.value, 0.0);
    EXPECT_DOUBLE_EQ(vanilla_tail.mean_derivative, 0.0);

    const auto log_ei_tail = log_ei.evaluate(100.0, 1.0);
    EXPECT_TRUE(std::isfinite(log_ei_tail.value));
    EXPECT_LT(log_ei_tail.mean_derivative, -50.0);
    EXPECT_GT(log_ei_tail.deviation_derivative, 50.0);
    EXPECT_NEAR(log_ei_tail.mean_derivative,
                (log_ei.evaluate(100.0 + step, 1.0).value - log_ei.evaluate(100.0 - step, 1.0).value) /
                    (2.0 * step),
                1e-4);

    const auto log_pi_tail = log_pi.evaluate(100.0, 1.0);
    EXPECT_TRUE(std::isfinite(log_pi_tail.value));
    EXPECT_LT(log_pi_tail.mean_derivative, -50.0);
    EXPECT_NEAR(log_pi_tail.mean_derivative,
                (log_pi.evaluate(100.0 + step, 1.0).value - log_pi.evaluate(100.0 - step, 1.0).value) /
                    (2.0 * step),
                1e-4);

    // Scheduled LCB kappa grows monotonically with iteration while staying capped for finite budgets.
    EXPECT_LT(LCB::scheduled(1.0, 4.0).kappa(), LCB::scheduled(20.0, 4.0).kappa());
    EXPECT_LT(LCB::scheduled(40.0, 10.0).kappa(), LCB::scheduled(40.0, 10.0, 0.1, 1.0, 0.0).kappa());
    EXPECT_LE(LCB::scheduled(10000.0, 100.0).kappa(), 3.5);
}

TEST(IncrementalGP, AppendObservationMatchesFullCholeskyRefit) {
    Matrix x(6, 2);
    x << 0.0, 0.1, 0.4, -0.2, 0.9, 0.5, 1.3, 0.7, 1.8, -0.1, 2.4, 0.4;
    Vector y(6);
    y << 1.2, 0.7, -0.1, -0.8, -0.3, 0.4;
    const Vector x_new = (Vector(2) << 1.1, 0.2).finished();
    const double y_new = -0.25;

    Matrix x_full(7, 2);
    x_full << x, x_new.transpose();
    Vector y_full(7);
    y_full << y, y_new;

    auto kernel = make_rbf_kernel({0.8}, {1.2}, {0.03}).value();
    GPROptions options;
    options.optimize = false;
    options.normalize_y = true;
    options.standardize_x = true;

    GaussianProcessRegressor incremental(*kernel, options);
    ASSERT_TRUE(incremental.fit(x, y));
    ASSERT_TRUE(incremental.append_observation(x_new, y_new));

    // Compare against exact full fit with the same standardization frozen from the initial 6 rows.
    Vector x_mean(2);
    Vector x_scale(2);
    for (Eigen::Index col = 0; col < x.cols(); ++col) {
        x_mean[col] = x.col(col).mean();
        x_scale[col] = std::sqrt((x.col(col).array() - x_mean[col]).square().mean());
    }
    const double y_mean = y.mean();
    const double y_scale = std::sqrt((y.array() - y_mean).square().mean());

    GPROptions raw_opts;
    raw_opts.optimize = false;
    GaussianProcessRegressor direct(*kernel, raw_opts);
    const Matrix x_std = (x_full.rowwise() - x_mean.transpose()).array().rowwise() /
                         x_scale.transpose().array();
    const Vector y_std = (y_full.array() - y_mean) / y_scale;
    ASSERT_TRUE(direct.fit(x_std, y_std));

    EXPECT_NEAR(incremental.log_marginal_likelihood().value(), direct.log_marginal_likelihood().value(),
                1e-11);
    const Matrix query = (Matrix(2, 2) << 0.6, 0.3, 2.0, 0.0).finished();
    const Matrix query_std = (query.rowwise() - x_mean.transpose()).array().rowwise() /
                             x_scale.transpose().array();
    const auto p_inc = incremental.predict(query, true).value();
    const auto p_dir = direct.predict(query_std, true).value();
    const Vector expected_mean = p_dir.mean.array() * y_scale + y_mean;
    const Vector expected_std = p_dir.standard_deviation.array() * y_scale;
    EXPECT_TRUE(p_inc.mean.isApprox(expected_mean, 1e-11));
    EXPECT_TRUE(p_inc.standard_deviation.isApprox(expected_std, 1e-11));
}

TEST(AcquisitionTwoStage, HandlesIllConditionedBoundsAndDeduplicates) {
    Matrix x(8, 2);
    x << 1e-4, 0.0, 3e-4, 2e3, 6e-4, 5e3, 9e-4, 8e3, 2e-4, 9e3, 5e-4, 3e3, 8e-4, 1e3, 4e-4, 6e3;
    Vector y(8);
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        const double u0 = x(row, 0) / 1e-3 - 0.5;
        const double u1 = x(row, 1) / 1e4 - 0.5;
        y[row] = u0 * u0 + u1 * u1;
    }
    const Bounds bounds{(Vector(2) << 1e-4, 0.0).finished(), (Vector(2) << 1e-3, 1e4).finished()};
    auto kernel = make_rbf_kernel({0.5}, {1.0}, {0.01}).value();
    GPROptions gp_opts;
    gp_opts.normalize_y = true;
    gp_opts.standardize_x = true;
    GaussianProcessRegressor model(std::move(kernel), gp_opts);
    ASSERT_TRUE(model.fit(x, y));

    AcquisitionOptimizeOptions acq_opts;
    acq_opts.raw_samples = 256;
    acq_opts.num_restarts = 8;
    acq_opts.min_distance_tol = 1e-2;
    const auto next = optimize_acquisition(model, LogEI(y.minCoeff()), bounds, acq_opts).value();
    EXPECT_TRUE(next.x.allFinite());
    EXPECT_GE(next.x[0], bounds.lower[0]);
    EXPECT_LE(next.x[0], bounds.upper[0]);
    EXPECT_GE(next.x[1], bounds.lower[1]);
    EXPECT_LE(next.x[1], bounds.upper[1]);
    const Vector span = bounds.upper - bounds.lower;
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        const double dist = ((next.x - x.row(row).transpose()).array() / span.array()).matrix().norm();
        EXPECT_GE(dist, acq_opts.min_distance_tol - 1e-9);
    }
}

TEST(BayesianOptimizer, SolvesBraninAndSupportsBatchAndFailedPoints) {
    BayesOptOptions opts;
    opts.bounds = {(Vector(2) << -5.0, 0.0).finished(), (Vector(2) << 10.0, 15.0).finished()};
    opts.initial_points = 8;
    opts.raw_samples = 256;
    opts.num_restarts = 8;
    opts.random_seed = 42;
    auto bo = BayesianOptimizer::create(opts).value();
    const auto res = bo.optimize(branin_hoo, 32).value();
    EXPECT_EQ(res.evaluations, 32);
    EXPECT_LT(res.best_y, 0.5); // True global minimum is ~0.397887.

    // Batch suggestion via Kriging Believer yields distinct points within bounds.
    const auto batch = bo.suggest(4).value();
    ASSERT_EQ(batch.rows(), 4);
    ASSERT_EQ(batch.cols(), 2);
    for (Eigen::Index i = 0; i < batch.rows(); ++i) {
        for (Eigen::Index j = i + 1; j < batch.rows(); ++j) {
            EXPECT_GT((batch.row(i) - batch.row(j)).norm(), 1e-4);
        }
    }
    EXPECT_TRUE(bo.tell_failed(batch.row(0).transpose()));
    EXPECT_EQ(bo.failed_count(), 1);
}

TEST(BayesianOptimizer, SolvesConstrainedAndTrustRegionProblems) {
    // Constrained problem: minimize x0^2 + x1^2 subject to x0 >= 1.0 (i.e. 1.0 - x0 <= 0).
    // Unconstrained optimum (0, 0) is infeasible; feasible optimum is (1, 0) with f* = 1.0.
    BayesOptOptions c_opts;
    c_opts.bounds = {Vector::Constant(2, -2.0), Vector::Constant(2, 2.0)};
    c_opts.initial_points = 8;
    c_opts.num_constraints = 1;
    c_opts.raw_samples = 256;
    c_opts.num_restarts = 8;
    c_opts.random_seed = 7;
    auto cbo = BayesianOptimizer::create(c_opts).value();
    const auto cres = cbo.optimize_constrained(
                             [](const Vector &x) {
                                 ObservationEval ev;
                                 ev.y = x.squaredNorm();
                                 ev.constraints = Vector::Constant(1, 1.0 - x[0]);
                                 return ev;
                             },
                             28)
                          .value();
    EXPECT_TRUE(cres.best_feasible);
    EXPECT_GE(cres.best_x[0], 1.0);
    EXPECT_LT(cres.best_y, 1.35);

    // Trust-region mode (TuRBO-1) on 6D shifted sphere.
    BayesOptOptions tr_opts;
    tr_opts.bounds = {Vector::Constant(6, -3.0), Vector::Constant(6, 3.0)};
    tr_opts.initial_points = 12;
    tr_opts.trust_region.enabled = true;
    tr_opts.raw_samples = 256;
    tr_opts.num_restarts = 6;
    tr_opts.random_seed = 11;
    auto trbo = BayesianOptimizer::create(tr_opts).value();
    const auto trres = trbo.optimize([](const Vector &x) { return (x.array() - 0.5).square().sum(); }, 40)
                           .value();
    EXPECT_LT(trres.best_y, 1.5);
}

TEST(BayesianOptimizer, TrustRegionRestartsWithFreshGlobalWarmup) {
    BayesOptOptions opts;
    opts.bounds = {Vector::Constant(2, -5.0), Vector::Constant(2, 5.0)};
    opts.initial_points = 4;
    opts.trust_region.enabled = true;
    opts.trust_region.initial_length = 0.2;
    opts.trust_region.min_length = 0.1;
    opts.trust_region.failure_tolerance = 2;
    opts.raw_samples = 64;
    opts.num_restarts = 4;
    opts.random_seed = 42;
    auto bo = BayesianOptimizer::create(opts).value();

    // Feed initial warmup points with a clear minimum at the origin.
    for (int i = 0; i < 4; ++i) {
        const Matrix x = bo.suggest(1).value();
        ASSERT_TRUE(bo.tell(x.row(0).transpose(), i == 0 ? 0.0 : 10.0));
    }
    EXPECT_EQ(bo.trust_region_restarts(), 0);

    // Feed strictly non-improving observations until stall triggers a true restart.
    for (int i = 0; i < 4; ++i) {
        const Matrix x = bo.suggest(1).value();
        ASSERT_TRUE(bo.tell(x.row(0).transpose(), 20.0));
    }
    EXPECT_GE(bo.trust_region_restarts(), 1);
    EXPECT_NEAR(bo.trust_region_length(), opts.trust_region.initial_length, 1e-12);
    // Warmup points emitted after restart should stay inside bounds and be accepted cleanly.
    const Matrix post_a = bo.suggest(1).value();
    ASSERT_TRUE(bo.tell(post_a.row(0).transpose(), 15.0));
    const Matrix post_b = bo.suggest(1).value();
    ASSERT_TRUE(bo.tell(post_b.row(0).transpose(), 14.0));
    EXPECT_GT((post_a - post_b).norm(), 0.5);
}

TEST(BayesianOptimizer, RejectsInvalidOptions) {
    BayesOptOptions bad;
    bad.bounds = {Vector::Ones(2), Vector::Zero(2)};
    EXPECT_EQ(BayesianOptimizer::create(bad).error(), GPRError::InvalidOptimizerOptions);
    BayesOptOptions bad_p0;
    bad_p0.bounds = {Vector::Zero(2), Vector::Ones(2)};
    bad_p0.kernel_select_every = 0;
    EXPECT_EQ(BayesianOptimizer::create(bad_p0).error(), GPRError::InvalidOptimizerOptions);
    bad_p0.kernel_select_every = 5;
    bad_p0.gp_optimizer_restarts = -1;
    EXPECT_EQ(BayesianOptimizer::create(bad_p0).error(), GPRError::InvalidOptimizerOptions);
}

TEST(GPR, ClosedFormLOOCVMatchesBruteForceLeaveOneOut) {
    Matrix x(7, 2);
    x << 0.0, 0.1, 0.4, -0.2, 0.9, 0.5, 1.3, 0.7, 1.8, -0.1, 2.4, 0.4, 0.6, 0.9;
    Vector y(7);
    y << 1.2, 0.7, -0.1, -0.8, -0.3, 0.4, 0.2;
    auto kernel = make_rbf_kernel({0.8}, {1.3}, {0.04}).value();
    GPROptions options;
    options.optimize = false;
    options.normalize_y = true;
    GaussianProcessRegressor full(*kernel, options);
    ASSERT_TRUE(full.fit(x, y));
    const double loo_closed = full.loo_log_predictive_density().value();

    // Brute-force leave-one-out with the SAME normalization (y_mean, y_scale) from full fit.
    const double y_mean = y.mean();
    const double y_scale = std::sqrt((y.array() - y_mean).square().mean());
    const Vector y_norm = (y.array() - y_mean) / y_scale;
    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    double loo_brute = 0.0;
    GPROptions sub_opts;
    sub_opts.optimize = false;
    sub_opts.normalize_y = false;
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        Matrix x_sub(x.rows() - 1, x.cols());
        Vector y_sub(y.size() - 1);
        Eigen::Index dst = 0;
        for (Eigen::Index r = 0; r < x.rows(); ++r) {
            if (r == i) {
                continue;
            }
            x_sub.row(dst) = x.row(r);
            y_sub[dst++] = y_norm[r];
        }
        GaussianProcessRegressor sub(*kernel, sub_opts);
        ASSERT_TRUE(sub.fit(x_sub, y_sub));
        const auto pred = sub.predict(x.row(i), false, PredictionTarget::Observation).value();
        const double var = pred.standard_deviation[0] * pred.standard_deviation[0];
        const double err = y_norm[i] - pred.mean[0];
        loo_brute += -0.5 * (std::log(var) + (err * err) / var + log_two_pi) - std::log(y_scale);
    }
    EXPECT_NEAR(loo_closed, loo_brute, 1e-9);
}

TEST(BayesianOptimizer, P0FeaturesPredictOnRawScaleAndConverge) {
    BayesOptOptions opts;
    opts.bounds = {(Vector(2) << -5.0, 0.0).finished(), (Vector(2) << 10.0, 15.0).finished()};
    opts.initial_points = 8;
    opts.auto_select_kernel = true;
    opts.kernel_select_every = 4;
    opts.gp_optimizer_restarts = 2;
    opts.output_warping = true;
    opts.raw_samples = 128;
    opts.num_restarts = 6;
    opts.random_seed = 7;
    auto bo = BayesianOptimizer::create(opts).value();
    const auto res = bo.optimize(branin_hoo, 24).value();
    EXPECT_TRUE(std::isfinite(res.best_y));
    EXPECT_LT(res.best_y, 2.0);
    const auto pred = bo.predict_objective(bo.history_x()).value();
    EXPECT_TRUE(pred.mean.allFinite());
    EXPECT_TRUE(pred.standard_deviation.allFinite());
    EXPECT_TRUE((pred.standard_deviation.array() >= 0.0).all());
}

} // namespace
