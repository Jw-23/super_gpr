#include <benchmark/benchmark.h>
#include <cmath>
#include <random>
#include <super_gpr/gpr.hpp>
#include <vector>

namespace {
using namespace super_gpr;

Matrix samples(Eigen::Index count, Eigen::Index dimensions = 2) {
    Matrix x(count, dimensions);
    for (Eigen::Index row = 0; row < count; ++row) {
        const double t = static_cast<double>(row) / static_cast<double>(count);
        x(row, 0) = t;
        for (Eigen::Index col = 1; col < dimensions; ++col) {
            x(row, col) = std::cos(static_cast<double>(col) * t);
        }
    }
    return x;
}

void fit_fixed_kernel(benchmark::State &state) {
    const auto count = static_cast<Eigen::Index>(state.range(0));
    const Matrix x = samples(count);
    const Vector y = x.col(0).array().sin();
    GPROptions options;
    options.optimize = false;
    auto kernel = RBFKernel::create().value();
    GaussianProcessRegressor model(std::move(kernel), options);
    for (auto iteration : state) {
        (void)iteration;
        model.fit(x, y).value();
        benchmark::DoNotOptimize(model.log_marginal_likelihood().value());
    }
    state.SetComplexityN(count);
}
// Google Benchmark owns the registration.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)
BENCHMARK(fit_fixed_kernel)->RangeMultiplier(2)->Range(64, 512)->Complexity();

void kernel_matrix(benchmark::State &state) {
    const auto count = static_cast<Eigen::Index>(state.range(0));
    const Matrix x = samples(count);
    const auto kernel = make_rbf_kernel({}, {}, {}).value();
    for (auto iteration : state) {
        (void)iteration;
        const Matrix result = covariance(*kernel, x).value();
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetComplexityN(count);
}
// Google Benchmark owns the registration.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)
BENCHMARK(kernel_matrix)->RangeMultiplier(2)->Range(64, 512)->Complexity();

void likelihood_gradient(benchmark::State &state) {
    const auto count = static_cast<Eigen::Index>(state.range(0));
    const Matrix x = samples(count);
    const Vector y = x.col(0).array().sin();
    GPROptions options;
    options.optimize = false;
    auto kernel = make_rbf_kernel({}, {}, {0.01}).value();
    GaussianProcessRegressor model(std::move(kernel), options);
    model.fit(x, y).value();
    const Vector theta = model.kernel().theta();
    for (auto iteration : state) {
        (void)iteration;
        auto result = model.log_marginal_likelihood(theta).value();
        benchmark::DoNotOptimize(result.value);
        benchmark::DoNotOptimize(result.gradient.data());
    }
    state.SetComplexityN(count);
}
// Google Benchmark owns the registration.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)
BENCHMARK(likelihood_gradient)->RangeMultiplier(2)->Range(64, 512)->Complexity();

enum class Operation { Fit, Predict, Gradient };

template <Operation op> void ard_matern25(benchmark::State &state) {
    const Eigen::Index dimensions = state.range(1);
    const auto count = static_cast<Eigen::Index>(state.range(0));
    std::mt19937 random(5003);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Matrix x(count, dimensions);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index col = 0; col < dimensions; ++col) {
            x(row, col) = uniform(random);
        }
    }
    const Vector y = x.col(0).array().sin();
    GPROptions options;
    options.optimize = false;
    const double length = std::sqrt(static_cast<double>(dimensions));
    const std::vector<Parameter> scales(static_cast<std::size_t>(dimensions), Parameter{length});
    auto kernel = make_matern_ard_kernel(scales, 2.5, {0.5}, {0.001, 1e-8, 0.5}).value();
    GaussianProcessRegressor model(std::move(kernel), options);
    model.fit(x, y).value();
    const Vector theta = model.kernel().theta();
    const Matrix query = x.topRows(128);
    for (auto iteration : state) {
        (void)iteration;
        if (op == Operation::Fit) {
            model.fit(x, y).value();
            benchmark::DoNotOptimize(model.log_marginal_likelihood().value());
        } else if (op == Operation::Predict) {
            auto pred = model.predict(query).value();
            benchmark::DoNotOptimize(pred.mean.data());
            benchmark::DoNotOptimize(pred.standard_deviation.data());
        } else {
            auto result = model.log_marginal_likelihood(theta).value();
            benchmark::DoNotOptimize(result.value);
            benchmark::DoNotOptimize(result.gradient.data());
        }
    }
}
// NOLINTBEGIN(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)
BENCHMARK_TEMPLATE(ard_matern25, Operation::Fit)->ArgsProduct({{256, 512}, {50, 60, 70}});
BENCHMARK_TEMPLATE(ard_matern25, Operation::Predict)->ArgsProduct({{256, 512}, {50, 60, 70}});
BENCHMARK_TEMPLATE(ard_matern25, Operation::Gradient)->ArgsProduct({{256, 512}, {32, 50, 60, 70}});
// NOLINTEND(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)

void exact_tune_fit(benchmark::State &state) {
    constexpr Eigen::Index dimensions = 10;
    const auto count = static_cast<Eigen::Index>(state.range(0));
    std::mt19937_64 random(2026);
    std::normal_distribution<double> normal(0.0, 1.0);
    Matrix x(count, dimensions);
    Vector y(count);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index col = 0; col < dimensions; ++col) {
            x(row, col) = normal(random);
        }
        y[row] = x.row(row).array().sin().sum() + 0.1 * normal(random);
    }
    const std::vector<Parameter> scales(static_cast<std::size_t>(dimensions), Parameter{1.0});
    GPROptions options;
    options.normalize_y = true;
    options.standardize_x = true;
    for (auto iteration : state) {
        (void)iteration;
        auto kernel = make_rbf_ard_kernel(scales, {1.0}, {0.1}).value();
        GaussianProcessRegressor model(std::move(kernel), options);
        model.fit(x, y).value();
        benchmark::DoNotOptimize(model.log_marginal_likelihood().value());
    }
}
// Google Benchmark owns the registration.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization,cppcoreguidelines-owning-memory,cppcoreguidelines-avoid-non-const-global-variables)
BENCHMARK(exact_tune_fit)->Arg(500)->Arg(1000)->Arg(2000)->Unit(benchmark::kMillisecond);

} // namespace
