#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <super_gpr/gpr.hpp>

namespace {
using namespace super_gpr;
constexpr Eigen::Index train = 128;
constexpr Eigen::Index test = 256;

void evaluate(const Matrix &x, const Vector &y, bool sparse, unsigned seed, bool ard, bool warm, bool warp) {
    const double length = std::sqrt(static_cast<double>(x.cols()));
    const auto count = static_cast<std::size_t>(ard ? x.cols() : 1);
    auto kernel = make_matern_ard_kernel(
        std::vector<Parameter>(count, Parameter::range(length, 0.01, 10.0 * length))).value();
    GPROptions options;
    options.normalize_y = options.standardize_x = options.adaptive_jitter = true;
    options.time_budget_ms = 0; // Compare convergence independently of host speed.
    options.prior.mean = kernel->theta();
    options.prior.standard_deviation = Vector::Constant(kernel->parameter_count(), 1.5);
    options.prior.standard_deviation.tail(1).setConstant(2.5);
    GaussianProcessRegressor gp(std::move(kernel), options);
    Vector targets = y.head(train);
    if (warp) {
        targets = targets.unaryExpr([](double v) { return std::asinh(v); });
    }
    if (warm) {
        gp.fit(x.topRows(train - 8), targets.head(train - 8)).value();
    }
    const auto start = std::chrono::steady_clock::now();
    gp.fit(x.topRows(train), targets).value();
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    const auto pred = gp.predict(x.bottomRows(test)).value();
    double sse = 0.0;
    int covered = 0;
    for (Eigen::Index i = 0; i < test; ++i) {
        const double truth = y[train + i];
        const double mean = pred.mean[i];
        const double sd = pred.standard_deviation[i];
        // Exact first moment of sinh(Z) for Gaussian Z. Coverage is invariant under asinh.
        const double estimate = warp ? std::sinh(mean) * std::exp(0.5 * sd * sd) : mean;
        sse += (truth - estimate) * (truth - estimate);
        covered += std::abs((warp ? std::asinh(truth) : truth) - mean) <= 1.96 * sd ? 1 : 0;
    }
    const auto &runs = gp.optimization_results();
    std::cout << x.cols() << ',' << seed << ',' << (sparse ? "sparse" : "dense") << ','
              << (ard ? "ard" : "iso") << ',' << warm << ',' << warp << ',' << std::sqrt(sse / test)
              << ',' << static_cast<double>(covered) / test << ',' << ms.count() << ','
              << (!runs.empty() && runs.front().converged()) << '\n';
}
} // namespace

int main() {
    std::cout << "dims,seed,task,kernel,warm,asinh,rmse,coverage95,fit_ms,converged\n";
    for (const int dims : {50, 60, 70}) {
        for (const unsigned seed : {5003U, 6007U, 7001U}) {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<double> uniform(-1.0, 1.0);
            Matrix x(train + test, dims);
            for (Eigen::Index i = 0; i < x.size(); ++i) {
                x.data()[i] = uniform(rng);
            }
            for (const bool sparse : {false, true}) {
                Vector y = (x.rowwise().sum().array() / std::sqrt(static_cast<double>(dims))).sin();
                if (sparse) {
                    y = (2.0 * x.col(0).array() + x.col(1).array() * x.col(2).array()).sinh();
                }
                evaluate(x, y, sparse, seed, false, false, false);
                evaluate(x, y, sparse, seed, true, false, false);
                evaluate(x, y, sparse, seed, true, true, false);
                evaluate(x, y, sparse, seed, true, false, true);
            }
        }
    }
}
