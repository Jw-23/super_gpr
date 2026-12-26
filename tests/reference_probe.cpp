#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <super_gpr/acquisition.hpp>
#include <vector>

namespace {
using namespace super_gpr;

void emit(const std::string &name, const Matrix &data) {
    std::cout << name << ' ' << data.size();
    for (Eigen::Index row = 0; row < data.rows(); ++row) {
        for (Eigen::Index col = 0; col < data.cols(); ++col) {
            std::cout << ' ' << data(row, col);
        }
    }
    std::cout << '\n';
}
void emit_scalar(const std::string &name, double value) {
    emit(name, Matrix::Constant(1, 1, value));
}
Matrix training_x() {
    Matrix x(6, 2);
    x << 0.0, 0.1, 0.4, -0.2, 0.9, 0.5, 1.3, 0.7, 1.8, -0.1, 2.4, 0.4;
    return x;
}
Matrix query_x() {
    Matrix x(3, 2);
    x << 0.2, -0.1, 0.8, 0.4, 2.0, 0.2;
    return x;
}
void report_kernel(const std::string &name, const Kernel &kernel) {
    const Matrix x = training_x();
    emit(name + ".train", covariance(kernel, x).value());
    emit(name + ".cross", covariance(kernel, x, query_x()).value());
    emit(name + ".theta", kernel.theta());
    Matrix derivatives(x.rows() * x.rows(), kernel.parameter_count());
    Vector gradient(kernel.parameter_count());
    for (Eigen::Index row = 0; row < x.rows(); ++row) {
        for (Eigen::Index col = 0; col < x.rows(); ++col) {
            kernel.gradient(x.row(row).transpose(), x.row(col).transpose(), row == col, gradient);
            derivatives.row(row * x.rows() + col) = gradient.transpose();
        }
    }
    emit(name + ".gradient", derivatives);
}
void report_model(const std::string &name, const Kernel &kernel, const Matrix &x, const Vector &y,
                  const Matrix &query, const GPROptions &options) {
    GaussianProcessRegressor model(kernel, options);
    model.fit(x, y).value();
    emit(name + ".theta", model.kernel().theta());
    emit_scalar(name + ".lml", model.log_marginal_likelihood().value());
    emit(name + ".gradient", model.log_marginal_likelihood(model.kernel().theta()).value().gradient);
    const auto result = model.predict(query, true).value();
    emit(name + ".mean", result.mean);
    emit(name + ".std", result.standard_deviation);
    emit(name + ".cov0", result.covariance);
}
} // namespace

int main() try {
    using namespace super_gpr;
    std::cout << std::setprecision(17);
    std::vector<std::pair<std::string, std::unique_ptr<Kernel>>> kernels;
    kernels.emplace_back("rbf", RBFKernel::create(Parameter{0.7}).value());
    kernels.emplace_back("ard", RBFKernel::create(std::vector<Parameter>{{0.7}, {1.3}}).value());
    kernels.emplace_back("matern05", MaternKernel::create(Parameter{0.7}, 0.5).value());
    kernels.emplace_back("matern15", MaternKernel::create(Parameter{0.7}, 1.5).value());
    kernels.emplace_back("matern25",
                         MaternKernel::create(std::vector<Parameter>{{0.7}, {1.3}}, 2.5).value());
    kernels.emplace_back(
        "materninf",
        MaternKernel::create(Parameter{0.7}, std::numeric_limits<double>::infinity()).value());
    kernels.emplace_back("rq", RationalQuadraticKernel::create({0.8}, {1.4}).value());
    kernels.emplace_back("fixed",
                         make_rbf_ard_kernel(std::vector<Parameter>{Parameter::fixed_value(0.7), {1.3}},
                                             Parameter::fixed_value(2.0), Parameter::fixed_value(0.0))
                             .value());
    for (const auto &entry : kernels) {
        report_kernel(entry.first, *entry.second);
    }

    Vector targets(6);
    targets << 1.2, 0.7, -0.1, -0.8, -0.3, 0.4;
    const auto kernel =
        make_rbf_ard_kernel(std::vector<Parameter>{{0.7}, {1.1}}, {1.2}, {0.03}).value();
    GPROptions options;
    options.optimize = false;
    options.alpha = 0.02;
    report_model("raw", *kernel, training_x(), targets, query_x(), options);
    options.normalize_y = true;
    report_model("normalized", *kernel, training_x(), targets, query_x(), options);
    options.sample_noise = Vector::LinSpaced(6, 0.01, 0.04);
    report_model("noisy", *kernel, training_x(), targets, query_x(), options);

    Matrix x(12, 1);
    x.col(0) = Vector::LinSpaced(12, -2.0, 3.0);
    const Vector y = (1.5 * x.col(0).array()).sin() + 0.1 * (8.0 * x.col(0).array()).cos();
    const auto optimized =
        make_rbf_kernel({0.7, 0.1, 5.0}, {1.3, 1e-3, 10.0}, {0.02, 1e-5, 0.5}).value();
    options = GPROptions{};
    options.optimizer.gradient_tolerance = 1e-8;
    options.optimizer.function_tolerance = 1e-12;
    report_model("optimized", *optimized, x, y, x, options);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
