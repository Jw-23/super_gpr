#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <super_gpr/acquisition.hpp>

namespace {
using namespace super_gpr;

Matrix training_x() {
    Matrix x(6, 2);
    x << 0.0, 0.1, 0.4, -0.2, 0.9, 0.5, 1.3, 0.7, 1.8, -0.1, 2.4, 0.4;
    return x;
}
Vector training_y() {
    Vector y(6);
    y << 1.2, 0.7, -0.1, -0.8, -0.3, 0.4;
    return y;
}

std::vector<std::unique_ptr<Kernel>> kernels() {
    std::vector<std::unique_ptr<Kernel>> out;
    out.push_back(RBFKernel::create(Parameter{0.7}).value());
    out.push_back(RBFKernel::create(std::vector<Parameter>{{0.7}, {1.3}}).value());
    out.push_back(MaternKernel::create(Parameter{0.7}, 0.5).value());
    out.push_back(MaternKernel::create(Parameter{0.7}, 1.5).value());
    out.push_back(MaternKernel::create(std::vector<Parameter>{{0.7}, {1.3}}, 2.5).value());
    out.push_back(MaternKernel::create(Parameter{0.7}, std::numeric_limits<double>::infinity()).value());
    out.push_back(RationalQuadraticKernel::create({0.8}, {1.4}).value());
    out.push_back(make_rbf_kernel({0.7}, {1.2}, {0.05}).value());
    out.push_back(make_matern_ard_kernel(std::vector<Parameter>{{0.7}, Parameter::fixed_value(1.2)}, 2.5,
                                         {1.1}, {0.03})
                      .value());
    out.push_back(make_rq_kernel({0.8}, {1.4}, {0.9}, {0.02}).value());
    return out;
}

TEST(Kernel, AnalyticHyperparameterDerivatives) {
    const Vector x = (Vector(2) << 0.3, -0.4).finished();
    const Vector y = (Vector(2) << 1.2, 0.6).finished();
    constexpr double step = 1e-6;
    for (auto &kernel : kernels()) {
        const Vector theta = kernel->theta();
        Vector gradient(theta.size());
        for (bool same : {false, true}) {
            kernel->gradient(x, y, same, gradient);
            for (Eigen::Index index = 0; index < theta.size(); ++index) {
                Vector shifted = theta;
                shifted[index] += step;
                kernel->set_theta(shifted).value();
                const double upper = kernel->value(x, y, same);
                shifted[index] -= 2.0 * step;
                kernel->set_theta(shifted).value();
                const double lower = kernel->value(x, y, same);
                EXPECT_NEAR(gradient[index], (upper - lower) / (2.0 * step), 1e-8);
                kernel->set_theta(theta).value();
            }
        }
    }
}

TEST(Kernel, AnalyticInputAndDiagonalDerivatives) {
    Vector x = (Vector(2) << 0.3, -0.4).finished();
    const Vector y = (Vector(2) << 1.2, 0.6).finished();
    constexpr double step = 1e-6;
    for (const auto &kernel : kernels()) {
        Vector input(2);
        Vector diagonal(2);
        kernel->input_gradient(x, y, input);
        kernel->diagonal_gradient(x, diagonal);
        for (Eigen::Index axis = 0; axis < x.size(); ++axis) {
            x[axis] += step;
            const double upper = kernel->value(x, y, false);
            const double diagonal_upper = kernel->value(x, x, true);
            x[axis] -= 2.0 * step;
            const double lower = kernel->value(x, y, false);
            const double diagonal_lower = kernel->value(x, x, true);
            x[axis] += step;
            EXPECT_NEAR(input[axis], (upper - lower) / (2.0 * step), 1e-8);
            EXPECT_NEAR(diagonal[axis], (diagonal_upper - diagonal_lower) / (2.0 * step), 1e-8);
        }
    }
}

TEST(Kernel, StandardKernelNoiseDistinguishesSameObservation) {
    const auto kernel = make_rbf_kernel({0.8}, {1.0}, {0.3}).value();
    const Matrix x = Matrix::Zero(3, 2);
    EXPECT_TRUE(covariance(*kernel, x).value().isApprox(Matrix::Ones(3, 3) + 0.3 * Matrix::Identity(3, 3)));
    EXPECT_TRUE(covariance(*kernel, x, x).value().isApprox(Matrix::Ones(3, 3)));
}

TEST(Kernel, FixedParametersAndScalars) {
    auto kernel = make_rbf_kernel({0.7, 0.1, 2.0}, Parameter::fixed_value(6.0),
                                  Parameter::fixed_value(0.0))
                      .value();
    EXPECT_EQ(kernel->parameter_count(), 1);
    EXPECT_NEAR(kernel->theta()[0], std::log(0.7), 1e-15);
    EXPECT_NEAR(kernel->bounds().lower[0], std::log(0.1), 1e-15);
    const Vector point = Vector::Zero(2);
    EXPECT_DOUBLE_EQ(kernel->value(point, point, true), 6.0);

    auto fixed = make_rbf_kernel(Parameter::fixed_value(0.7), Parameter::fixed_value(2.0),
                                 Parameter::fixed_value(0.1))
                     .value();
    EXPECT_EQ(fixed->theta().size(), 0);
    EXPECT_EQ(fixed->bounds().lower.size(), 0);
    EXPECT_TRUE(fixed->set_theta(Vector{}));
}

TEST(Kernel, RejectsMismatchedARDFeatureCounts) {
    const auto kernel = RBFKernel::create(std::vector<Parameter>{{0.7}, {1.3}}).value();
    const Matrix x = Matrix::Zero(2, 3);
    EXPECT_EQ(covariance(*kernel, x).error(), GPRError::InvalidKernelInput);
    EXPECT_EQ(covariance(*RBFKernel::create().value(), x, Matrix::Zero(2, 2)).error(),
              GPRError::InvalidPredictionShape);
}

TEST(Kernel, ReportsInvalidParametersAndTheta) {
    EXPECT_EQ(RBFKernel::create(Parameter{0.0, 0.1, 1.0}).error(), GPRError::InvalidKernelParameters);
    EXPECT_EQ(RBFKernel::create(std::vector<Parameter>{}).error(), GPRError::InvalidKernelParameters);
    EXPECT_EQ(MaternKernel::create(Parameter{}, 2.0).error(), GPRError::InvalidMaternNu);
    EXPECT_EQ(RBFKernel::create(Parameter::fixed_value(0.0)).error(), GPRError::InvalidKernelParameters);
    EXPECT_EQ(make_rbf_kernel({}, Parameter::fixed_value(-1.0), {}).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(make_rbf_kernel({}, {}, Parameter::fixed_value(-0.1)).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(RBFKernel::create(Parameter{0.7, 0.5, 0.5}).error(), GPRError::InvalidKernelParameters);
    EXPECT_TRUE(make_rbf_kernel({}, {}, Parameter::fixed_value(0.0)));
    EXPECT_TRUE(make_rbf_kernel({}, Parameter::fixed_value(0.0), {}));

    auto kernel = make_rbf_kernel().value();
    const auto theta = kernel->theta();
    EXPECT_EQ(kernel->set_theta(Vector::Zero(1)).error(), GPRError::InvalidThetaSize);
    EXPECT_TRUE(kernel->theta().isApprox(theta));

    auto rbf = RBFKernel::create().value();
    EXPECT_EQ(rbf->set_theta(Vector::Constant(1, 1e3)).error(), GPRError::InvalidTheta);
    EXPECT_EQ(rbf->set_theta(Vector::Constant(1, -1e3)).error(), GPRError::InvalidTheta);
    EXPECT_TRUE(rbf->theta().isZero());
}

TEST(Kernel, CloneProducesIndependentParameters) {
    const auto original = make_rbf_kernel().value();
    std::unique_ptr<Kernel> copied = original->clone();
    copied->set_theta(Vector::Constant(copied->parameter_count(), std::log(2.0))).value();
    EXPECT_FALSE(original->theta().isApprox(copied->theta()));
}

TEST(Optimizer, BoundsAndFixedCoordinates) {
    const Objective quadratic = [](const Vector &x, Vector &gradient) {
        gradient = 2.0 * (x.array() - 3.0).matrix();
        return (x.array() - 3.0).square().sum();
    };
    const Bounds bounds{Vector::Zero(3), (Vector(3) << 2.0, 0.0, 5.0).finished()};
    const auto result = minimize_lbfgsb(quadratic, Vector::Constant(3, -1.0), bounds).value();
    EXPECT_TRUE(result.converged());
    EXPECT_NEAR(result.x[0], 2.0, 1e-8);
    EXPECT_DOUBLE_EQ(result.x[1], 0.0);
    EXPECT_NEAR(result.x[2], 3.0, 1e-8);
    EXPECT_NEAR(result.value, 10.0, 1e-8);
}

TEST(Optimizer, RosenbrockAndInfiniteBounds) {
    const Objective function = [](const Vector &x, Vector &gradient) {
        const double a = 1.0 - x[0];
        const double b = x[1] - x[0] * x[0];
        gradient.resize(2);
        gradient << -2.0 * a - 400.0 * x[0] * b, 200.0 * b;
        return a * a + 100.0 * b * b;
    };
    const double infinity = std::numeric_limits<double>::infinity();
    const auto result = minimize_lbfgsb(function, (Vector(2) << -1.2, 1.0).finished(),
                                        {Vector::Constant(2, -infinity), Vector::Constant(2, infinity)})
                            .value();
    EXPECT_TRUE(result.converged());
    EXPECT_LT(result.value, 1e-12);
    EXPECT_TRUE(result.x.isApprox(Vector::Ones(2), 1e-5));
}

TEST(Optimizer, ReportsIterationLimitAndCallbackErrors) {
    LBFGSBOptions options;
    options.max_iterations = 1;
    options.function_tolerance = 0.0;
    const Bounds bounds{Vector::Constant(2, -10.0), Vector::Constant(2, 10.0)};
    const Objective function = [](const Vector &x, Vector &gradient) {
        gradient = 2.0 * x;
        gradient[1] *= 10.0;
        return x[0] * x[0] + 10.0 * x[1] * x[1];
    };
    const auto result = minimize_lbfgsb(function, Vector::Constant(2, 2.0), bounds, options).value();
    EXPECT_EQ(result.status, OptimizationStatus::IterationLimit);
    const auto failed = minimize_lbfgsb(
        [](const Vector &, Vector &) -> ObjectiveResult {
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        },
        Vector::Ones(2), bounds);
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), OptimizationError::CallbackFailed);
    int evaluations = 0;
    options.max_iterations = 100;
    const auto interrupted = minimize_lbfgsb(
        [&](const Vector &x, Vector &gradient) -> ObjectiveResult {
            if (++evaluations == 2) {
                return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
            }
            return function(x, gradient);
        },
        Vector::Ones(2), bounds, options);
    ASSERT_FALSE(interrupted);
    EXPECT_EQ(interrupted.error(), OptimizationError::CallbackFailed);
    EXPECT_EQ(evaluations, 2);
    options.memory = 0;
    const auto invalid = minimize_lbfgsb(function, Vector::Ones(2), bounds, options);
    ASSERT_FALSE(invalid);
    EXPECT_EQ(invalid.error(), OptimizationError::InvalidOptions);
}

TEST(GPR, LMLGradientAndPosteriorInputDerivatives) {
    GPROptions options;
    options.optimize = false;
    options.normalize_y = true;
    auto kernel =
        make_rbf_ard_kernel(std::vector<Parameter>{{0.7}, {1.1}}, {1.2}, {0.03}).value();
    GaussianProcessRegressor model(std::move(kernel), options);
    model.fit(training_x(), training_y()).value();
    const Vector theta = model.kernel().theta();
    const auto likelihood = model.log_marginal_likelihood(theta).value();
    constexpr double step = 1e-6;
    for (Eigen::Index index = 0; index < theta.size(); ++index) {
        Vector shifted = theta;
        shifted[index] += step;
        const double upper = model.log_marginal_likelihood(shifted).value().value;
        shifted[index] -= 2.0 * step;
        const double lower = model.log_marginal_likelihood(shifted).value().value;
        EXPECT_NEAR(likelihood.gradient[index], (upper - lower) / (2.0 * step), 1e-7);
    }
    Vector point = (Vector(2) << 0.6, 0.3).finished();
    const auto posterior = model.predict_with_gradients(point).value();
    for (Eigen::Index axis = 0; axis < point.size(); ++axis) {
        point[axis] += step;
        const auto upper = model.predict_with_gradients(point).value();
        point[axis] -= 2.0 * step;
        const auto lower = model.predict_with_gradients(point).value();
        point[axis] += step;
        EXPECT_NEAR(posterior.mean_gradient[axis], (upper.mean - lower.mean) / (2.0 * step), 1e-7);
        EXPECT_NEAR(posterior.standard_deviation_gradient[axis],
                    (upper.standard_deviation - lower.standard_deviation) / (2.0 * step), 1e-7);
    }
    EXPECT_TRUE(model.kernel().theta().isApprox(theta));
}

TEST(GPR, OptimizationImprovesLikelihoodAndRestartsAreDeterministic) {
    const auto kernel = make_rbf_kernel({0.2, 0.05, 5.0}, {1.0, 1e-5, 1e5}, {0.01, 1e-6, 1.0}).value();
    GPROptions fixed;
    fixed.optimize = false;
    GaussianProcessRegressor baseline(*kernel, fixed);
    baseline.fit(training_x(), training_y()).value();
    GPROptions options;
    options.optimizer_restarts = 2;
    GaussianProcessRegressor first(*kernel, options);
    GaussianProcessRegressor second(*kernel, options);
    first.fit(training_x(), training_y()).value();
    second.fit(training_x(), training_y()).value();
    EXPECT_GT(first.log_marginal_likelihood().value(), baseline.log_marginal_likelihood().value());
    EXPECT_TRUE(first.kernel().theta().isApprox(second.kernel().theta()));
    EXPECT_EQ(first.optimization_results().size(), 3);
}

TEST(GPR, TargetNormalizationNoiseAndCovarianceConsistency) {
    GPROptions options;
    options.optimize = false;
    options.normalize_y = true;
    options.sample_noise = Vector::Constant(6, 0.01);
    const Vector base_y = training_y();
    const Vector scaled_y = (3.0 * base_y.array() + 7.0).matrix();
    GaussianProcessRegressor base_model(RBFKernel::create().value(), options);
    GaussianProcessRegressor scaled_model(RBFKernel::create().value(), options);
    base_model.fit(training_x(), base_y).value();
    scaled_model.fit(training_x(), scaled_y).value();
    const auto base_pred = base_model.predict(training_x(), true).value();
    const auto scaled_pred = scaled_model.predict(training_x(), true).value();
    EXPECT_TRUE(scaled_pred.mean.isApprox((3.0 * base_pred.mean.array() + 7.0).matrix()));
    EXPECT_TRUE(scaled_pred.standard_deviation.isApprox(3.0 * base_pred.standard_deviation));
    EXPECT_TRUE(scaled_pred.covariance.isApprox(9.0 * base_pred.covariance));
    EXPECT_TRUE(base_pred.covariance.diagonal().isApprox(
        base_pred.standard_deviation.array().square().matrix()));
    const auto empty = base_model.predict(Matrix(0, 2), true).value();
    EXPECT_EQ(empty.mean.size(), 0);
    EXPECT_EQ(empty.standard_deviation.size(), 0);
    EXPECT_EQ(empty.covariance.size(), 0);
    const Vector theta = base_model.kernel().theta();
    const auto likelihood = base_model.log_marginal_likelihood(theta).value();
    const double step = 1e-6;
    EXPECT_NEAR(likelihood.gradient[0],
                (base_model.log_marginal_likelihood(theta.array() + step).value().value -
                 base_model.log_marginal_likelihood(theta.array() - step).value().value) /
                    (2.0 * step),
                1e-7);
}

TEST(GPR, PriorConstantTargetsAndNumericalFailures) {
    GaussianProcessRegressor prior(RBFKernel::create().value());
    EXPECT_FALSE(prior.is_fitted());
    EXPECT_EQ(prior.predict(training_x()).error(), GPRError::NotFitted);
    const auto prediction = prior.predict_prior(training_x(), PredictionTarget::Latent, Covariance::Full).value();
    EXPECT_EQ(prediction.covariance.rows(), training_x().rows());
    EXPECT_TRUE(prediction.mean.isZero());
    EXPECT_TRUE(prediction.standard_deviation.isOnes());
    GPROptions options;
    options.normalize_y = true;
    options.optimize = false;
    GaussianProcessRegressor model(RBFKernel::create().value(), options);
    const Vector targets = Vector::Constant(6, 7.0);
    model.fit(training_x(), targets).value();
    EXPECT_TRUE(model.predict(training_x()).value().mean.isApprox(targets));
    options.alpha = 0.0;
    GaussianProcessRegressor singular(RBFKernel::create().value(), options);
    const Matrix duplicate = Matrix::Zero(2, 1);
    const Vector y = Vector::Ones(2);
    const auto failed = singular.fit(duplicate, y);
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), GPRError::NonPositiveDefiniteCovariance);
}

TEST(GPR, OutcomeReportsKnownErrors) {
    Matrix x(2, 1);
    x << 0.0, 1.0;
    const Vector y = Vector::Ones(2);
    GPROptions options;
    options.optimize = false;
    options.alpha = 0.0;
    GaussianProcessRegressor model(RBFKernel::create(Parameter{0.1}).value(), options);
    const Vector initial = model.kernel().theta();
    const auto unfitted = model.log_marginal_likelihood(initial);
    ASSERT_FALSE(unfitted);
    EXPECT_EQ(unfitted.error(), GPRError::NotFitted);
    const auto unfitted_prediction = model.predict_with_gradients(Vector::Zero(1));
    ASSERT_FALSE(unfitted_prediction);
    EXPECT_EQ(unfitted_prediction.error(), GPRError::NotFitted);

    ASSERT_TRUE(model.fit(x, y));
    const auto likelihood = model.log_marginal_likelihood(initial);
    ASSERT_TRUE(likelihood);
    EXPECT_DOUBLE_EQ(likelihood.value().value, model.log_marginal_likelihood().value());

    const Vector empty;
    const auto invalid_fit = model.fit(x, empty);
    ASSERT_FALSE(invalid_fit);
    EXPECT_EQ(invalid_fit.error(), GPRError::InvalidTrainingShape);
    EXPECT_DOUBLE_EQ(model.log_marginal_likelihood().value(), likelihood.value().value);
    const auto invalid_prediction = model.predict(Matrix::Zero(1, 2));
    ASSERT_FALSE(invalid_prediction);
    EXPECT_EQ(invalid_prediction.error(), GPRError::InvalidPredictionShape);
    GaussianProcessRegressor ard(RBFKernel::create(std::vector<Parameter>{{0.7}, {1.1}}).value(), options);
    const auto invalid_kernel = ard.fit(x, y);
    ASSERT_FALSE(invalid_kernel);
    EXPECT_EQ(invalid_kernel.error(), GPRError::InvalidKernelInput);

    const auto invalid_theta = model.log_marginal_likelihood(empty);
    ASSERT_FALSE(invalid_theta);
    EXPECT_EQ(invalid_theta.error(), GPRError::InvalidThetaSize);
    const Vector long_scale = Vector::Constant(1, std::log(1e16));
    const auto indefinite = model.log_marginal_likelihood(long_scale);
    ASSERT_FALSE(indefinite);
    EXPECT_EQ(indefinite.error(), GPRError::NonPositiveDefiniteCovariance);

    const Matrix duplicate = Matrix::Zero(2, 1);
    for (const bool optimize : {false, true}) {
        options.optimize = optimize;
        GaussianProcessRegressor singular(RBFKernel::create().value(), options);
        const auto result = singular.fit(duplicate, y);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error(), GPRError::NonPositiveDefiniteCovariance);
    }
}

TEST(GPR, RejectsNonFiniteTrainingDataAndInvalidNoise) {
    Matrix x = training_x();
    Vector y = training_y();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    GPROptions options;
    options.optimize = false;
    GaussianProcessRegressor model(RBFKernel::create().value(), options);
    Vector bad_y = y;
    bad_y[0] = nan;
    EXPECT_EQ(model.fit(x, bad_y).error(), GPRError::NonFiniteTrainingData);
    Matrix bad_x = x;
    bad_x(0, 0) = nan;
    EXPECT_EQ(model.fit(bad_x, y).error(), GPRError::NonFiniteTrainingData);
    options.alpha = -0.2;
    GaussianProcessRegressor negative_alpha(RBFKernel::create().value(), options);
    EXPECT_EQ(negative_alpha.fit(x, y).error(), GPRError::InvalidTrainingNoise);
    options.alpha = std::numeric_limits<double>::infinity();
    GaussianProcessRegressor infinite_alpha(RBFKernel::create().value(), options);
    EXPECT_EQ(infinite_alpha.fit(x, y).error(), GPRError::InvalidTrainingNoise);
    options.sample_noise = Vector::Constant(x.rows(), -0.2);
    GaussianProcessRegressor bad_noise(RBFKernel::create().value(), options);
    EXPECT_EQ(bad_noise.fit(x, y).error(), GPRError::InvalidTrainingNoise);
    options.sample_noise.setConstant(0.01);
    GaussianProcessRegressor valid_noise(RBFKernel::create().value(), options);
    EXPECT_TRUE(valid_noise.fit(x, y));
    options.normalize_y = true;
    GaussianProcessRegressor normalized(RBFKernel::create().value(), options);
    Vector huge_y = Vector::Constant(x.rows(), std::numeric_limits<double>::max());
    EXPECT_EQ(normalized.fit(x, huge_y).error(), GPRError::NonFiniteTrainingResult);
}

TEST(GPR, KeepsSuccessfulRestartsWhenOtherStartsFail) {
    Matrix x(2, 1);
    x << 0.0, 1.0;
    const Vector y = Vector::Zero(2);
    GPROptions options;
    options.alpha = 0.0;
    options.optimizer_restarts = 1;
    GaussianProcessRegressor fails_late(RBFKernel::create({0.1, 1e-2, 1e300}).value(), options);
    ASSERT_TRUE(fails_late.fit(x, y));
    EXPECT_EQ(fails_late.optimization_results().size(), 1U);
    EXPECT_TRUE(fails_late.log_marginal_likelihood());
    GaussianProcessRegressor fails_first(RBFKernel::create({1e16, 1e-2, 1e16}).value(), options);
    ASSERT_TRUE(fails_first.fit(x, y));
    EXPECT_EQ(fails_first.optimization_results().size(), 1U);
    EXPECT_TRUE(fails_first.log_marginal_likelihood());
}

TEST(GPR, FailedRefitPreservesPosteriorAndOptimizerResults) {
    Matrix x(2, 1);
    x << 0.0, 1.0;
    Vector y(2);
    y << 1.0, 2.0;
    for (const bool optimize : {false, true}) {
        GPROptions options;
        options.alpha = 0.0;
        options.optimize = optimize;
        GaussianProcessRegressor model(RBFKernel::create().value(), options);
        ASSERT_TRUE(model.fit(x, y));
        const auto theta = model.kernel().theta();
        const double likelihood = model.log_marginal_likelihood().value();
        const auto prediction = model.predict(x, true).value();
        const auto result_count = model.optimization_results().size();
        EXPECT_EQ(model.fit(Matrix::Zero(2, 1), y).error(), GPRError::NonPositiveDefiniteCovariance);
        EXPECT_DOUBLE_EQ(model.log_marginal_likelihood().value(), likelihood);
        EXPECT_TRUE(model.kernel().theta().isApprox(theta));
        EXPECT_EQ(model.optimization_results().size(), result_count);
        const auto after = model.predict(x, true).value();
        EXPECT_TRUE(after.mean.isApprox(prediction.mean));
        EXPECT_TRUE(after.covariance.isApprox(prediction.covariance));
    }
}

class ConstantCrossKernel final : public Kernel {
public:
    explicit ConstantCrossKernel(double cross) : cross_(cross) {}
    std::unique_ptr<Kernel> clone() const override {
        return std::make_unique<ConstantCrossKernel>(cross_);
    }
    Eigen::Index parameter_count() const override { return 0; }
    Vector theta() const override { return {}; }
    Bounds bounds() const override { return {}; }
    GPRResult<void> set_theta(Point t) override {
        return t.size() == 0 ? GPRResult<void>(boost::outcome_v2::success())
                             : GPRResult<void>(boost::outcome_v2::failure(GPRError::InvalidThetaSize));
    }
    GPRResult<void> validate_input(Eigen::Index /*dimensions*/) const override {
        return boost::outcome_v2::success();
    }
    double value(Point /*x*/, Point /*y*/, bool same) const override { return same ? 1.0 : cross_; }
    void gradient(Point /*x*/, Point /*y*/, bool /*same*/, Gradient /*out*/) const override {}
    void input_gradient(Point /*x*/, Point /*y*/, Gradient out) const override { out.setZero(); }
    void diagonal_gradient(Point /*x*/, Gradient out) const override { out.setZero(); }

private:
    double cross_;
};

TEST(GPR, RejectsMaterialNegativeVarianceAndClampsRoundoff) {
    const Matrix x = Matrix::Zero(1, 1);
    const Vector y = Vector::Ones(1);
    const Matrix query = Matrix::Ones(1, 1);
    const Vector point = Vector::Ones(1);
    GPROptions options;
    options.alpha = 0.0;
    GaussianProcessRegressor invalid_model(std::make_unique<ConstantCrossKernel>(2.0), options);
    GaussianProcessRegressor rounded_model(
        std::make_unique<ConstantCrossKernel>(std::nextafter(1.0, 2.0)), options);
    ASSERT_TRUE(invalid_model.fit(x, y));
    ASSERT_TRUE(rounded_model.fit(x, y));
    EXPECT_EQ(invalid_model.predict(query, true).error(), GPRError::NegativePredictiveVariance);
    EXPECT_EQ(invalid_model.predict_with_gradients(point).error(), GPRError::NegativePredictiveVariance);
    EXPECT_DOUBLE_EQ(rounded_model.predict(query, true).value().covariance(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(rounded_model.predict_with_gradients(point).value().standard_deviation, 0.0);
}

TEST(Optimizer, RejectsNonFiniteObjectiveWithAllCoordinatesFixed) {
    const Bounds bounds{Vector::Zero(1), Vector::Zero(1)};
    const auto objective = [](const Vector &, Vector &gradient) {
        gradient.setZero();
        return std::numeric_limits<double>::quiet_NaN();
    };
    const auto result = minimize_lbfgsb(objective, bounds.lower, bounds);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), OptimizationError::NoFiniteObjective);
    const auto invalid_bounds = minimize_lbfgsb(objective, Vector::Zero(2), bounds);
    ASSERT_FALSE(invalid_bounds);
    EXPECT_EQ(invalid_bounds.error(), OptimizationError::InvalidBounds);
}

TEST(Acquisition, ValuesAndPartialDerivatives) {
    const LCB lcb(2.0);
    const EI ei(0.3, 0.01);
    const PI pi(0.3, 0.01);
    EXPECT_DOUBLE_EQ(lcb.evaluate(1.0, 0.5).value, 0.0);
    constexpr double step = 1e-6;
    for (const AcquisitionFunction *function : std::vector<const AcquisitionFunction *>{&lcb, &ei, &pi}) {
        const auto value = function->evaluate(0.2, 0.4);
        EXPECT_NEAR(value.mean_derivative,
                    (function->evaluate(0.2 + step, 0.4).value - function->evaluate(0.2 - step, 0.4).value) /
                        (2.0 * step),
                    1e-8);
        EXPECT_NEAR(value.deviation_derivative,
                    (function->evaluate(0.2, 0.4 + step).value - function->evaluate(0.2, 0.4 - step).value) /
                        (2.0 * step),
                    1e-8);
    }
    EXPECT_DOUBLE_EQ(ei.evaluate(0.1, 0.0).value, 0.19);
    EXPECT_DOUBLE_EQ(pi.evaluate(0.1, 0.0).value, 1.0);
    EXPECT_DOUBLE_EQ(PI(0.0).evaluate(0.0, 0.0).value, 0.0);
    const auto tail = PI(1.0).evaluate(0.0, std::numeric_limits<double>::min());
    EXPECT_DOUBLE_EQ(tail.value, 1.0);
    EXPECT_DOUBLE_EQ(tail.mean_derivative, 0.0);
    EXPECT_DOUBLE_EQ(tail.deviation_derivative, 0.0);
}

TEST(Acquisition, OptimizationMatchesDenseGridAndNativeSign) {
    Matrix x(5, 1);
    x << -2.0, -1.0, 0.0, 1.0, 2.0;
    const Vector y = (x.col(0).array() - 0.3).square();
    GPROptions options;
    options.optimize = false;
    GaussianProcessRegressor model(RBFKernel::create().value(), options);
    model.fit(x, y).value();
    const Bounds bounds{Vector::Constant(1, -2.0), Vector::Constant(1, 2.0)};
    const LCB lcb;
    const auto no_starts = optimize_acquisition(model, lcb, Matrix(0, 1), bounds);
    ASSERT_FALSE(no_starts);
    EXPECT_EQ(no_starts.error(), GPRError::NoAcquisitionCandidates);
    const auto invalid_bounds =
        optimize_acquisition(model, lcb, Matrix::Zero(1, 1), {Vector::Ones(1), Vector::Zero(1)});
    ASSERT_FALSE(invalid_bounds);
    EXPECT_EQ(invalid_bounds.error(), GPRError::InvalidOptimizerBounds);
    const EI ei(y.minCoeff(), 0.01);
    const PI pi(y.minCoeff(), 0.01);
    for (const AcquisitionFunction *function : std::vector<const AcquisitionFunction *>{&ei, &lcb, &pi}) {
        Matrix starts(17, 1);
        starts.col(0) = Vector::LinSpaced(17, -2.0, 2.0);
        const auto result = optimize_acquisition(model, *function, starts, bounds).value();
        const auto posterior = model.predict_with_gradients(result.x).value();
        EXPECT_NEAR(result.value, function->evaluate(posterior.mean, posterior.standard_deviation).value,
                    1e-12);
        Matrix grid(2001, 1);
        grid.col(0) = Vector::LinSpaced(2001, -2.0, 2.0);
        const auto prediction = model.predict(grid).value();
        double best = function->maximize() ? -1e100 : 1e100;
        for (Eigen::Index row = 0; row < grid.rows(); ++row) {
            const double value =
                function->evaluate(prediction.mean[row], prediction.standard_deviation[row]).value;
            best = function->maximize() ? std::max(best, value) : std::min(best, value);
        }
        EXPECT_LE((result.value - best) * (function->maximize() ? -1.0 : 1.0), 1e-5);
    }
}

TEST(Acquisition, OptimizeUsesLatentPosterior) {
    struct Deviation final : AcquisitionFunction {
        AcquisitionValue evaluate(double /*mean*/, double deviation) const override {
            return {deviation, 0.0, 1.0};
        }
    };
    auto kernel = make_rbf_kernel({}, {}, Parameter::fixed_value(0.25)).value();
    GPROptions options;
    options.alpha = 0.0;
    options.optimize = false;
    GaussianProcessRegressor model(std::move(kernel), options);
    ASSERT_TRUE(model.fit(Matrix::Zero(1, 1), Vector::Ones(1)));
    const Matrix query = Matrix::Constant(1, 1, 0.5);
    const Vector point = query.row(0).transpose();
    const Bounds fixed{point, point};
    const auto observation = model.predict(query, true).value();
    const auto latent = model.predict(query, true, PredictionTarget::Latent).value();
    EXPECT_NEAR(observation.covariance(0, 0) - latent.covariance(0, 0), 0.25, 1e-14);
    const auto continuous = optimize_acquisition(model, Deviation{}, query, fixed).value();
    EXPECT_NEAR(continuous.value, latent.standard_deviation[0], 1e-14);
    constexpr double step = 1e-6;
    const auto deviation = [&](double input) {
        return model.predict(Matrix::Constant(1, 1, input), false, PredictionTarget::Latent)
            .value()
            .standard_deviation[0];
    };
    EXPECT_NEAR(continuous.gradient[0], (deviation(0.5 + step) - deviation(0.5 - step)) / (2 * step), 1e-8);
}

TEST(Acquisition, OptimizeSkipsNonFiniteScoresAndRejectsExhaustion) {
    struct Selective final : AcquisitionFunction {
        AcquisitionValue evaluate(double mean, double /*deviation*/) const override {
            return {mean < 1.5 ? std::numeric_limits<double>::infinity() : 0.0, 0.0, 0.0};
        }
    };
    Matrix x(2, 1);
    x << 0.0, 1.0;
    Vector y(2);
    y << 1.0, 2.0;
    GPROptions options;
    options.optimize = false;
    GaussianProcessRegressor model(RBFKernel::create().value(), options);
    ASSERT_TRUE(model.fit(x, y));
    const Bounds bounds{Vector::Zero(1), Vector::Ones(1)};
    const Selective acquisition;
    EXPECT_DOUBLE_EQ(optimize_acquisition(model, acquisition, x, bounds).value().x[0], 1.0);
    EXPECT_EQ(optimize_acquisition(model, acquisition, x.topRows(1), bounds).error(),
              GPRError::NonFiniteAcquisition);
    const Matrix invalid = Matrix::Constant(1, 1, std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(optimize_acquisition(model, acquisition, invalid, bounds).error(),
              GPRError::NonFiniteCandidates);
}

TEST(GPRPrior, PosteriorGradientMatchesFiniteDifferencesAndLikelihoodStaysUnpenalized) {
    auto kernel = make_rbf_kernel({0.7}, {1.2}, {0.03}).value();
    GPROptions options;
    options.optimize = false;
    options.prior.mean = kernel->theta().array() + 0.2;
    options.prior.standard_deviation =
        (Vector(3) << 0.5, 1.0, std::numeric_limits<double>::infinity()).finished();
    GaussianProcessRegressor model(std::move(kernel), options);
    Matrix x(5, 1);
    x << 0.0, 0.3, 0.7, 1.1, 1.8;
    const Vector y = x.col(0).array().sin();
    model.fit(x, y).value();
    const Vector theta = model.kernel().theta();
    const auto likelihood = model.log_marginal_likelihood(theta).value();
    const auto posterior = model.log_posterior(theta).value();
    EXPECT_NEAR(likelihood.value - posterior.value, 0.1, 1e-12);
    EXPECT_NEAR(posterior.gradient[0] - likelihood.gradient[0], 0.8, 1e-12);
    EXPECT_NEAR(posterior.gradient[1] - likelihood.gradient[1], 0.2, 1e-12);
    EXPECT_DOUBLE_EQ(posterior.gradient[2], likelihood.gradient[2]);
    EXPECT_NEAR(model.log_posterior().value(), posterior.value, 1e-12);
    EXPECT_NEAR(model.log_marginal_likelihood().value(), likelihood.value, 1e-12);
    constexpr double step = 1e-6;
    for (Eigen::Index index = 0; index < theta.size(); ++index) {
        Vector shifted = theta;
        shifted[index] += step;
        const double upper = model.log_posterior(shifted).value().value;
        shifted[index] -= 2.0 * step;
        const double lower = model.log_posterior(shifted).value().value;
        EXPECT_NEAR(posterior.gradient[index], (upper - lower) / (2.0 * step), 1e-7);
    }
}

TEST(GPRPrior, MAPOptimizationImprovesThePenalizedObjectiveAndRejectsInvalidPrior) {
    const auto kernel = make_rbf_kernel({0.7}, {1.2}, {0.03}).value();
    GPROptions options;
    options.prior.mean = kernel->theta();
    options.prior.standard_deviation = Vector::Constant(3, 0.01);
    Matrix x(5, 1);
    x << 0.0, 0.3, 0.7, 1.1, 1.8;
    const Vector y = x.col(0).array().sin();
    GaussianProcessRegressor model(*kernel, options);
    model.fit(x, y).value();
    EXPECT_GE(model.log_posterior().value(), model.log_posterior(kernel->theta()).value().value);
    EXPECT_LT((model.kernel().theta() - kernel->theta()).norm(), 0.05);
    options.prior.standard_deviation = Vector::Ones(2);
    GaussianProcessRegressor invalid(*kernel, options);
    const auto failure = invalid.fit(x, y);
    ASSERT_FALSE(failure);
    EXPECT_EQ(failure.error(), GPRError::InvalidPrior);
}

TEST(BatchKernel, MatrixOpsMatchPointwiseEvaluationAcrossFamilies) {
    Matrix x(7, 2);
    // Include duplicate coordinates on rows 1 and 4 to exercise Matern(nu=0.5) zero-distance handling.
    x << 0.0, 0.1, 0.4, -0.2, 0.9, 0.5, 1.3, 0.7, 0.4, -0.2, 1.8, -0.1, 2.4, 0.4;
    Matrix query(3, 2);
    query << 0.2, -0.1, 0.4, -0.2, 1.6, 0.3;

    Eigen::MatrixXd contraction = Eigen::MatrixXd::Zero(x.rows(), x.rows());
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c <= r; ++c) {
            contraction(r, c) = std::sin(static_cast<double>(r + 2 * c + 1)) * 0.5;
        }
    }

    const auto verify = [&](const Kernel &kernel) {
        const Eigen::Index n = x.rows();
        const Eigen::Index p = kernel.parameter_count();
        Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(n, n);
        kernel.add_symmetric_covariance(x, true, 1.0, lower);
        Matrix cross = Matrix::Zero(query.rows(), n);
        kernel.add_cross_covariance(query, x, 1.0, cross);
        Vector diag = Vector::Zero(query.rows());
        kernel.add_diagonal(query, true, 1.0, diag);
        Vector grad = Vector::Zero(p);
        kernel.contract(x, contraction, 1.0, grad);
        const double inner = kernel.symmetric_inner_product(x, contraction, 1.0);

        double expected_inner = 0.0;
        Vector expected_grad = Vector::Zero(p);
        Vector pair_grad(p);
        for (Eigen::Index r = 0; r < n; ++r) {
            for (Eigen::Index c = 0; c <= r; ++c) {
                const bool same = (r == c);
                const double k = kernel.value(x.row(r).transpose(), x.row(c).transpose(), same);
                EXPECT_NEAR(lower(r, c), k, 1e-12);
                const double weight = (same ? 1.0 : 2.0) * contraction(r, c);
                expected_inner += 0.5 * weight * k;
                if (p > 0) {
                    kernel.gradient(x.row(r).transpose(), x.row(c).transpose(), same, pair_grad);
                    expected_grad.noalias() += 0.5 * weight * pair_grad;
                }
            }
        }
        EXPECT_NEAR(inner, expected_inner, 1e-12);
        EXPECT_TRUE(grad.isApprox(expected_grad, 1e-11));

        for (Eigen::Index r = 0; r < query.rows(); ++r) {
            EXPECT_NEAR(diag[r], kernel.value(query.row(r).transpose(), query.row(r).transpose(), true),
                        1e-12);
            for (Eigen::Index c = 0; c < n; ++c) {
                EXPECT_NEAR(cross(r, c),
                            kernel.value(query.row(r).transpose(), x.row(c).transpose(), false), 1e-12);
            }
        }
    };

    verify(*make_rbf_ard_kernel(std::vector<Parameter>{{0.7}, Parameter::fixed_value(1.2)}, {1.3}, {0.03})
                .value());
    verify(*make_matern_kernel({0.6}, 0.5, {0.9}, {0.02}).value());
    verify(*make_matern_ard_kernel(std::vector<Parameter>{{0.8}, {1.1}}, 1.5, Parameter::fixed_value(1.5),
                                   Parameter::fixed_value(0.0))
                .value());
    verify(*make_matern_ard_kernel(
                std::vector<Parameter>{Parameter::fixed_value(0.7), Parameter::fixed_value(1.3)}, 2.5,
                {0.8}, Parameter::fixed_value(0.0))
                .value());
    verify(*MaternKernel::create(Parameter{0.9}, std::numeric_limits<double>::infinity()).value());
    verify(*make_rq_kernel(Parameter::fixed_value(0.8), {1.4}, {1.1}, Parameter::fixed_value(0.0)).value());
    verify(*make_rq_kernel({0.8}, Parameter::fixed_value(1.4), {0.7}, Parameter::fixed_value(0.0)).value());
    verify(*make_rq_kernel(Parameter::fixed_value(0.8), Parameter::fixed_value(1.4), {1.2},
                           Parameter::fixed_value(0.0))
                .value());
}

TEST(BatchKernel, SubnormalCutoffMatchesPointwiseAtShortLengthScales) {
    Matrix x(12, 3);
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        x(row, 0) = static_cast<double>(row) * 0.5;
        x(row, 1) = static_cast<double>((row * 7) % 12) * 0.3;
        x(row, 2) = static_cast<double>(row % 3) * 0.8;
    }
    Eigen::MatrixXd contraction = Eigen::MatrixXd::Identity(x.rows(), x.rows());

    const auto verify = [&](const Kernel &kernel) {
        const Eigen::Index p = kernel.parameter_count();
        Vector batch_grad = Vector::Zero(p);
        kernel.contract(x, contraction, 1.0, batch_grad);
        Vector expected_grad = Vector::Zero(p);
        Vector pair_grad(p);
        for (Eigen::Index r = 0; r < x.rows(); ++r) {
            for (Eigen::Index c = 0; c <= r; ++c) {
                kernel.gradient(x.row(r).transpose(), x.row(c).transpose(), r == c, pair_grad);
                const double weight = (r == c ? 1.0 : 2.0) * contraction(r, c);
                expected_grad.noalias() += 0.5 * weight * pair_grad;
            }
        }
        EXPECT_TRUE(batch_grad.isApprox(expected_grad, 1e-10));
    };

    verify(*make_rbf_kernel({0.02}, {1.2}, Parameter::fixed_value(0.0)).value());
    verify(*make_matern_kernel({0.02}, 0.5, {1.1}, Parameter::fixed_value(0.0)).value());
    verify(*make_matern_kernel({0.02}, 1.5, {1.1}, Parameter::fixed_value(0.0)).value());
    verify(*make_matern_kernel({0.02}, 2.5, {1.1}, Parameter::fixed_value(0.0)).value());
    verify(*make_rq_kernel({0.5}, {0.02}, {1.1}, Parameter::fixed_value(0.0)).value());
}

TEST(GPR, StandardizeXHandlesExtremeScalesAndPreservesInputGradients) {
    Matrix x(12, 2);
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        const double t = static_cast<double>(row) / 11.0;
        x(row, 0) = (t - 0.5) * 1e3;
        x(row, 1) = (std::cos(3.0 * t)) * 1e-3;
    }
    const Vector y = (x.col(0).array() * 1e-3).sin() + 0.5 * (x.col(1).array() * 1e3);

    GPROptions options;
    options.normalize_y = true;
    options.standardize_x = true;
    options.optimize = false;
    auto kernel = make_rbf_ard_kernel(std::vector<Parameter>{Parameter{0.8}, Parameter{0.8}}, {1.0}, {0.02})
                      .value();
    GaussianProcessRegressor model(std::move(kernel), options);
    ASSERT_TRUE(model.fit(x, y));

    Vector point(2);
    point << 120.0, 2e-4;
    const auto posterior = model.predict_with_gradients(point).value();
    const Vector steps = (Vector(2) << 1e-2, 1e-8).finished();
    for (Eigen::Index axis = 0; axis < point.size(); ++axis) {
        point[axis] += steps[axis];
        const auto upper = model.predict_with_gradients(point).value();
        point[axis] -= 2.0 * steps[axis];
        const auto lower = model.predict_with_gradients(point).value();
        point[axis] += steps[axis];
        EXPECT_NEAR(posterior.mean_gradient[axis], (upper.mean - lower.mean) / (2.0 * steps[axis]),
                    1e-5 * std::max(1.0, std::abs(posterior.mean_gradient[axis])));
        EXPECT_NEAR(posterior.standard_deviation_gradient[axis],
                    (upper.standard_deviation - lower.standard_deviation) / (2.0 * steps[axis]),
                    1e-5 * std::max(1.0, std::abs(posterior.standard_deviation_gradient[axis])));
    }
}

TEST(GPR, AdaptiveJitterHandlesDuplicateRowsWhenOptedIn) {
    Matrix duplicate = Matrix::Zero(3, 2);
    duplicate(2, 0) = 1.0;
    Vector y(3);
    y << 0.5, 0.5, 1.2;

    GPROptions strict;
    strict.alpha = 0.0;
    strict.optimize = false;
    GaussianProcessRegressor strict_model(RBFKernel::create().value(), strict);
    EXPECT_EQ(strict_model.fit(duplicate, y).error(), GPRError::NonPositiveDefiniteCovariance);

    GPROptions jittered = strict;
    jittered.adaptive_jitter = true;
    GaussianProcessRegressor jittered_model(RBFKernel::create().value(), jittered);
    ASSERT_TRUE(jittered_model.fit(duplicate, y));
    EXPECT_TRUE(jittered_model.predict(duplicate).value().mean.allFinite());
}

TEST(GPR, BudgetedExactTuningFitsLargeDatasetAccurately) {
    constexpr Eigen::Index train_count = 700;
    constexpr Eigen::Index test_count = 100;
    constexpr Eigen::Index dims = 3;
    std::mt19937_64 rng(2026);
    std::normal_distribution<double> normal(0.0, 1.0);
    Matrix x_train(train_count, dims);
    Vector y_train(train_count);
    for (Eigen::Index row = 0; row < train_count; ++row) {
        for (Eigen::Index col = 0; col < dims; ++col) {
            x_train(row, col) = normal(rng);
        }
        y_train[row] = x_train.row(row).array().sin().sum() + 0.05 * normal(rng);
    }
    Matrix x_test(test_count, dims);
    Vector y_test(test_count);
    for (Eigen::Index row = 0; row < test_count; ++row) {
        for (Eigen::Index col = 0; col < dims; ++col) {
            x_test(row, col) = normal(rng);
        }
        y_test[row] = x_test.row(row).array().sin().sum();
    }

    auto kernel = make_rbf_ard_kernel(std::vector<Parameter>(static_cast<std::size_t>(dims), Parameter{1.0}),
                                  {1.0}, {0.1})
                      .value();
    GPROptions options;
    options.normalize_y = true;
    options.standardize_x = true;
    EXPECT_DOUBLE_EQ(options.time_budget_ms, 500.0);
    GaussianProcessRegressor model(std::move(kernel), options);
    ASSERT_TRUE(model.fit(x_train, y_train));
    ASSERT_FALSE(model.optimization_results().empty());
    const auto pred = model.predict(x_test).value();
    const double sse = (pred.mean - y_test).squaredNorm();
    const double sst = (y_test.array() - y_test.mean()).square().sum();
    const double r2 = 1.0 - sse / sst;
    EXPECT_GT(r2, 0.95);
}

void check_pointwise_derivatives(const Kernel &kernel) {
    const Vector px = (Vector(2) << 0.3, -0.4).finished();
    const Vector py = (Vector(2) << 1.2, 0.6).finished();
    constexpr double step = 1e-6;
    const Vector theta = kernel.theta();
    Vector grad(theta.size());
    for (bool same : {false, true}) {
        kernel.gradient(px, py, same, grad);
        auto copy = kernel.clone();
        for (Eigen::Index i = 0; i < theta.size(); ++i) {
            Vector shifted = theta;
            shifted[i] += step;
            copy->set_theta(shifted).value();
            const double hi = copy->value(px, py, same);
            shifted[i] -= 2.0 * step;
            copy->set_theta(shifted).value();
            const double lo = copy->value(px, py, same);
            EXPECT_NEAR(grad[i], (hi - lo) / (2.0 * step), 1e-7);
        }
    }
    Vector x_mut = px;
    Vector in_grad(2);
    Vector diag_grad(2);
    kernel.input_gradient(x_mut, py, in_grad);
    kernel.diagonal_gradient(x_mut, diag_grad);
    for (Eigen::Index axis = 0; axis < 2; ++axis) {
        x_mut[axis] += step;
        const double hi = kernel.value(x_mut, py, false);
        const double d_hi = kernel.value(x_mut, x_mut, true);
        x_mut[axis] -= 2.0 * step;
        const double lo = kernel.value(x_mut, py, false);
        const double d_lo = kernel.value(x_mut, x_mut, true);
        x_mut[axis] += step;
        EXPECT_NEAR(in_grad[axis], (hi - lo) / (2.0 * step), 1e-7);
        EXPECT_NEAR(diag_grad[axis], (d_hi - d_lo) / (2.0 * step), 1e-7);
    }
}

void check_batch_ops(const Kernel &kernel, const Matrix &x) {
    const Eigen::Index n = x.rows();
    const Eigen::Index p = kernel.parameter_count();
    Eigen::MatrixXd contraction = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index r = 0; r < n; ++r) {
        for (Eigen::Index c = 0; c <= r; ++c) {
            contraction(r, c) = std::sin(static_cast<double>(r + 2 * c + 1)) * 0.4;
        }
    }
    Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(n, n);
    kernel.add_symmetric_covariance(x, true, 1.0, lower);
    Vector batch_grad = Vector::Zero(p);
    kernel.contract(x, contraction, 1.0, batch_grad);
    const double inner = kernel.symmetric_inner_product(x, contraction, 1.0);
    double expected_inner = 0.0;
    Vector expected_grad = Vector::Zero(p);
    Vector pair_grad(p);
    for (Eigen::Index r = 0; r < n; ++r) {
        for (Eigen::Index c = 0; c <= r; ++c) {
            const bool same = (r == c);
            const double k = kernel.value(x.row(r).transpose(), x.row(c).transpose(), same);
            EXPECT_NEAR(lower(r, c), k, 1e-12);
            const double weight = (same ? 1.0 : 2.0) * contraction(r, c);
            expected_inner += 0.5 * weight * k;
            kernel.gradient(x.row(r).transpose(), x.row(c).transpose(), same, pair_grad);
            expected_grad.noalias() += 0.5 * weight * pair_grad;
        }
    }
    EXPECT_NEAR(inner, expected_inner, 1e-12);
    EXPECT_TRUE(batch_grad.isApprox(expected_grad, 1e-10));
}

void check_gpr_gradients(const Kernel &kernel, const Matrix &x, const Vector &y) {
    constexpr double step = 1e-6;
    const Vector theta = kernel.theta();
    GPROptions opts;
    opts.optimize = false;
    opts.alpha = 1e-4;
    GaussianProcessRegressor gp(kernel, opts);
    ASSERT_TRUE(gp.fit(x, y));
    const auto lml = gp.log_marginal_likelihood(theta).value();
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        Vector shifted = theta;
        shifted[i] += step;
        const double hi = gp.log_marginal_likelihood(shifted).value().value;
        shifted[i] -= 2.0 * step;
        const double lo = gp.log_marginal_likelihood(shifted).value().value;
        EXPECT_NEAR(lml.gradient[i], (hi - lo) / (2.0 * step), 1e-5);
    }
    Vector q = (Vector(2) << 0.7, 0.2).finished();
    const auto post = gp.predict_with_gradients(q).value();
    for (Eigen::Index axis = 0; axis < 2; ++axis) {
        q[axis] += step;
        const auto hi = gp.predict_with_gradients(q).value();
        q[axis] -= 2.0 * step;
        const auto lo = gp.predict_with_gradients(q).value();
        q[axis] += step;
        EXPECT_NEAR(post.mean_gradient[axis], (hi.mean - lo.mean) / (2.0 * step), 1e-5);
        EXPECT_NEAR(post.standard_deviation_gradient[axis],
                    (hi.standard_deviation - lo.standard_deviation) / (2.0 * step), 1e-5);
    }
}

TEST(KernelArithmetic, OperatorsAndNestedDerivativesMatchFiniteDifferences) {
    const auto rbf = make_rbf_kernel(RBFOptions{}
                                         .length_scales(std::vector<Parameter>{{0.7}, {1.2}})
                                         .amplitude({1.3})
                                         .noise({0.03}))
                         .value();
    const auto matern =
        make_matern_kernel(MaternOptions{}.length_scale({0.8}).nu(1.5).amplitude({0.9}).noise({0.02}))
            .value();
    const auto rq =
        make_rq_kernel(RQOptions{}.length_scale({0.9}).alpha({1.5}).amplitude({0.7}).no_noise()).value();
    const auto small_rbf =
        make_rbf_kernel(
            RBFOptions{}.length_scale(Parameter::range(1.4, 0.1, 10.0)).amplitude({0.25}).no_noise())
            .value();

    const auto sum = (*rbf + *matern).value();
    const auto diff = (*(2.0 * *rbf).value() - *small_rbf).value();
    const auto prod = (*rbf * *rq).value();
    const auto scaled_r = (*matern * 1.7).value();
    const auto nested = (*(*sum * *rq).value() - *(0.3 * *small_rbf).value()).value();

    const Matrix x = training_x();
    const Vector y = training_y();
    for (const Kernel *kernel : {sum.get(), diff.get(), prod.get(), scaled_r.get(), nested.get()}) {
        check_pointwise_derivatives(*kernel);
        check_batch_ops(*kernel, x);
        check_gpr_gradients(*kernel, x, y);
    }
}

TEST(KernelArithmetic, ValidationCloneIndependenceAndNonPSDDifference) {
    EXPECT_EQ(ScaledKernel::create(nullptr, 2.0).error(), GPRError::InvalidKernelParameters);
    EXPECT_EQ(ScaledKernel::create(RBFKernel::create().value(), 0.0).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(ScaledKernel::create(RBFKernel::create().value(), -1.0).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(SumKernel::create(nullptr, RBFKernel::create().value()).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(DifferenceKernel::create(RBFKernel::create().value(), nullptr).error(),
              GPRError::InvalidKernelParameters);
    EXPECT_EQ(ProductKernel::create(nullptr, nullptr).error(), GPRError::InvalidKernelParameters);

    const auto a = make_rbf_kernel({0.8}, {1.0}, Parameter::fixed_value(0.0)).value();
    const auto b = make_rbf_kernel({0.5}, {2.0}, Parameter::fixed_value(0.0)).value();
    EXPECT_FALSE((*a * -2.0));

    // Clone independence on composite kernels.
    const auto combo = (*a + *b).value();
    const auto copy = combo->clone();
    Vector shifted = copy->theta();
    shifted[0] += 0.5;
    copy->set_theta(shifted).value();
    EXPECT_FALSE(combo->theta().isApprox(copy->theta()));

    // Subtracting a larger kernel produces a non-PSD matrix and fails cleanly in fit().
    const auto bad_diff = (*a - *b).value();
    GPROptions strict;
    strict.optimize = false;
    strict.alpha = 0.0;
    GaussianProcessRegressor bad_gp(*bad_diff, strict);
    EXPECT_EQ(bad_gp.fit(training_x(), training_y()).error(), GPRError::NonPositiveDefiniteCovariance);

    // Subtracting a strictly smaller scaled copy of the same kernel remains PSD and fits cleanly.
    const auto psd_diff = (*(2.0 * *a).value() - *(0.5 * *a).value()).value();
    GaussianProcessRegressor ok_gp(*psd_diff, strict);
    ASSERT_TRUE(ok_gp.fit(training_x(), training_y()));
    EXPECT_TRUE(ok_gp.predict(training_x()).value().mean.allFinite());
}

TEST(GPR, RejectsNullKernelAndMissingAppendVariance) {
    std::unique_ptr<Kernel> empty;
    EXPECT_THROW({ GaussianProcessRegressor model(std::move(empty)); }, std::invalid_argument);
    GPROptions options;
    options.optimize = false;
    options.sample_noise = Vector::Constant(6, 0.02);
    GaussianProcessRegressor model(RBFKernel::create().value(), options);
    ASSERT_TRUE(model.fit(training_x(), training_y()));
    const auto before = model.predict(training_x()).value();
    EXPECT_EQ(model.append_observation(Vector::Zero(2), 0.5).error(), GPRError::InvalidSampleNoiseSize);
    EXPECT_TRUE(model.predict(training_x()).value().mean.isApprox(before.mean));
}

TEST(GPR, RegularizedMaternPredictsHeldOutHighDimensionalData) {
    EXPECT_EQ(fit_gpr(Matrix{}, Vector{}).error(), GPRError::InvalidTrainingShape);
    for (const Eigen::Index d : {50, 60, 70}) {
        SCOPED_TRACE(d);
        std::mt19937 rng(5003);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Matrix x(160, d);
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            x.data()[i] = uniform(rng);
        }
        const Vector y = (x.rowwise().sum().array() / std::sqrt(static_cast<double>(d))).sin();
        auto model = fit_gpr(x.topRows(96), y.head(96)).value();
        ASSERT_TRUE(model.is_fitted());
        EXPECT_EQ(model.kernel().parameter_count(), d + 2);
        const auto pred = model.predict(x.bottomRows(64), PredictionTarget::Latent).value();
        EXPECT_TRUE(pred.standard_deviation.allFinite());
        EXPECT_TRUE((pred.standard_deviation.array() >= 0.0).all());
        EXPECT_EQ(pred.covariance.size(), 0);
        const double baseline = (y.tail(64).array() - y.head(96).mean()).square().sum();
        EXPECT_LT((pred.mean - y.tail(64)).squaredNorm(), 0.8 * baseline);
    }
}

TEST(GPR, MixedFixedAndFreeScalesMatchFiniteDifferences) {
    constexpr Eigen::Index d = 61;
    std::vector<Parameter> scales(d, Parameter{7.0});
    scales[0] = Parameter::fixed_value(5.0);
    scales[30] = Parameter::fixed_value(6.0);
    GPROptions options;
    options.optimize = false;
    GaussianProcessRegressor model(MaternKernel::create(scales).value(), options);
    Matrix x(6, d);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        x.data()[i] = std::sin(static_cast<double>(i));
    }
    ASSERT_TRUE(model.fit(x, training_y()));
    Vector theta = model.kernel().theta();
    const auto grad = model.log_marginal_likelihood(theta).value().gradient;
    for (const Eigen::Index k : {0, 29, 58}) {
        Vector step = Vector::Zero(theta.size());
        step[k] = 1e-5;
        const double plus = model.log_marginal_likelihood(theta + step).value().value;
        const double minus = model.log_marginal_likelihood(theta - step).value().value;
        EXPECT_NEAR(grad[k], (plus - minus) / 2e-5, 1e-6);
    }
}

TEST(KernelSpec, ValueCompositionAndCheckedFailures) {
    const auto spec = 2.0 * RBFOptions{}.no_noise() + MaternOptions{}.nu(1.5);
    auto first = spec.build().value();
    const auto second = spec.build().value();
    const auto initial = first->theta();
    ASSERT_TRUE(first->set_theta(initial.array() + 0.1));
    EXPECT_TRUE(second->theta().isApprox(initial));
    GPROptions opts;
    opts.optimize = false;
    auto gp = fit_gpr(training_x(), training_y(), spec, opts).value();
    EXPECT_TRUE(gp.kernel().theta().isApprox(initial));
    EXPECT_TRUE(gp.predict(training_x()).value().mean.allFinite());
    const auto invalid = RQOptions{} * MaternOptions{}.nu(0.3);
    EXPECT_EQ(fit_gpr(training_x(), training_y(), invalid).error(), GPRError::InvalidMaternNu);
    EXPECT_EQ((-1.0 * RBFOptions{}).build().error(), GPRError::InvalidKernelParameters);
    EXPECT_NE(std::string(error_message(GPRError::NotFitted)).find("Fit"), std::string::npos);
}

TEST(KernelParameters, ReciprocalChecksOnlyApplyToLengthScales) {
    const auto tiny = Parameter::fixed_value(1e-310);
    ASSERT_TRUE(make_rbf_kernel(RBFOptions{}.noise(tiny)));
    EXPECT_FALSE(RBFKernel::create(tiny));
    auto kernel = make_rbf_kernel(RBFOptions{}.length_scales({Parameter{}, Parameter{}})).value();
    Vector theta = kernel->theta();
    theta[theta.size() - 1] = std::log(1e-310);
    ASSERT_TRUE(kernel->set_theta(theta));
    const Vector before = kernel->theta();
    theta[0] = 0.5;
    theta[1] = 0.1;
    theta[2] = std::log(1e-310);
    EXPECT_EQ(kernel->set_theta(theta).error(), GPRError::InvalidTheta);
    EXPECT_TRUE(kernel->theta().isApprox(before));
    auto combined = (RBFOptions{} + MaternOptions{}).build().value();
    const Vector original = combined->theta();
    Vector bad = original.array() + 0.2;
    bad[bad.size() - 1] = 1000.0;
    EXPECT_EQ(combined->set_theta(bad).error(), GPRError::InvalidTheta);
    EXPECT_TRUE(combined->theta().isApprox(original));
}

TEST(BatchKernel, ScalarFallbacksAndFusedContraction) {
    ConstantCrossKernel custom(0.5);
    check_batch_ops(custom, training_x());
    const auto kernel = make_matern_kernel(MaternOptions{}.length_scales({Parameter{}, Parameter{}})).value();
    const Matrix x = training_x();
    for (const auto nu : {0.5, 1.5, 2.5, std::numeric_limits<double>::infinity()}) {
        const auto radial = make_matern_kernel(MaternOptions{}.nu(nu)).value();
        check_batch_ops(*radial, x);
    }
    const Eigen::MatrixXd weights = Eigen::MatrixXd::Ones(x.rows(), x.rows());
    Vector expected = Vector::Zero(kernel->parameter_count());
    Vector actual = expected;
    kernel->Kernel::contract(x, weights, 1.0, expected);
    kernel->contract(x, weights, 1.0, actual);
    EXPECT_TRUE(actual.isApprox(expected));
    Vector a = Vector::Zero(2), b = a, c = a, d = a, e = a, f = a;
    const Vector point = x.row(0).transpose();
    const Vector y = training_y();
    kernel->Kernel::contract_spatial_gradients(point, x, y, y, true, a, b, c);
    kernel->contract_spatial_gradients(point, x, y, y, true, d, e, f);
    EXPECT_TRUE(a.isApprox(d));
    EXPECT_TRUE(b.isApprox(e));
    EXPECT_TRUE(c.isApprox(f));
}

} // namespace
