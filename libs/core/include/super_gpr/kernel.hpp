#pragma once

#include <limits>
#include <memory>
#include <super_gpr/types.hpp>
#include <vector>

namespace super_gpr {

struct Parameter {
    double value = 1.0;
    double lower = 1e-5;
    double upper = 1e5;
    bool fixed = false;

    static Parameter range(double value, double lower, double upper) {
        return Parameter{value, lower, upper, false};
    }
    static Parameter fixed_value(double v) { return Parameter{v, v, v, true}; }
};

using MatrixView = Eigen::Ref<const Matrix>;

// Runtime-polymorphic positive-definite covariance kernel with zero-temporary matrix batch ops.
class Kernel {
public:
    Kernel() = default;
    Kernel(const Kernel &) = default;
    Kernel &operator=(const Kernel &) = default;
    Kernel(Kernel &&) = default;
    Kernel &operator=(Kernel &&) = default;
    virtual ~Kernel() = default;

    virtual std::unique_ptr<Kernel> clone() const = 0;
    virtual Eigen::Index parameter_count() const = 0;
    virtual Vector theta() const = 0;
    virtual Bounds bounds() const = 0;
    virtual GPRResult<void> set_theta(Point log_theta) = 0;
    virtual GPRResult<void> validate_input(Eigen::Index dimensions) const = 0;

    virtual double value(Point x, Point y, bool same) const = 0;
    virtual void gradient(Point x, Point y, bool same, Gradient out) const = 0;
    virtual void input_gradient(Point x, Point y, Gradient out) const = 0;
    virtual void diagonal_gradient(Point x, Gradient out) const = 0;

    // Adds scale * K(x, x) into the lower triangle of `lower`.
    virtual void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                          Eigen::MatrixXd &lower) const = 0;
    // Adds scale * K(x, y) into `out`.
    virtual void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                      Matrix &out) const = 0;
    // Adds scale * diag(K(x, x)) into `out`.
    virtual void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const = 0;
    // Accumulates 0.5 * scale * tr(contraction * dK/dtheta) into `out` (lower triangle of `contraction`).
    virtual void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                          Gradient out) const = 0;
    // Computes 0.5 * scale * tr(contraction * K(x, x)) without allocating an n x n buffer.
    virtual double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                           double scale) const = 0;
    // Contracts input gradients of k(point, train_x[i]) against mean_weights[i] and std_weights[i].
    virtual void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                            Point std_weights, bool same, Gradient mean_grad,
                                            Gradient std_grad, Gradient diag_grad) const = 0;
};

class ParameterList {
public:
    GPRResult<void> init(std::vector<Parameter> params, bool allow_zero_fixed = false);
    Eigen::Index parameter_count() const { return static_cast<Eigen::Index>(active_indices_.size()); }
    Vector theta() const;
    Bounds bounds() const;
    GPRResult<void> set_theta(Point log_theta);
    double value(std::size_t index) const { return values_[index]; }
    bool is_active(std::size_t index) const { return active_pos_[index] >= 0; }
    Eigen::Index active_index(std::size_t index) const { return active_pos_[index]; }
    std::size_t size() const { return values_.size(); }

private:
    std::vector<double> values_;
    std::vector<double> log_lowers_;
    std::vector<double> log_uppers_;
    std::vector<std::size_t> active_indices_;
    std::vector<Eigen::Index> active_pos_;
};

class RBFKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<RBFKernel>> create(Parameter scale = {});
    static GPRResult<std::unique_ptr<RBFKernel>> create(std::vector<Parameter> scales);

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override { return params_.parameter_count(); }
    Vector theta() const override { return params_.theta(); }
    Bounds bounds() const override { return params_.bounds(); }
    GPRResult<void> set_theta(Point log_theta) override { return params_.set_theta(log_theta); }
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    explicit RBFKernel(ParameterList params) : params_(std::move(params)) {}
    double scale_at(Eigen::Index col) const {
        return params_.value(params_.size() == 1 ? 0 : static_cast<std::size_t>(col));
    }
    ParameterList params_;
};

class MaternKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<MaternKernel>> create(Parameter scale = {}, double nu = 2.5);
    static GPRResult<std::unique_ptr<MaternKernel>> create(std::vector<Parameter> scales, double nu = 2.5);

    double nu() const { return nu_; }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override { return params_.parameter_count(); }
    Vector theta() const override { return params_.theta(); }
    Bounds bounds() const override { return params_.bounds(); }
    GPRResult<void> set_theta(Point log_theta) override { return params_.set_theta(log_theta); }
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    MaternKernel(ParameterList params, double nu) : params_(std::move(params)), nu_(nu) {}
    double scale_at(Eigen::Index col) const {
        return params_.value(params_.size() == 1 ? 0 : static_cast<std::size_t>(col));
    }
    ParameterList params_;
    double nu_ = 2.5;
};

class RationalQuadraticKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<RationalQuadraticKernel>> create(Parameter scale = {},
                                                                      Parameter alpha = {});

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override { return params_.parameter_count(); }
    Vector theta() const override { return params_.theta(); }
    Bounds bounds() const override { return params_.bounds(); }
    GPRResult<void> set_theta(Point log_theta) override { return params_.set_theta(log_theta); }
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    explicit RationalQuadraticKernel(ParameterList params) : params_(std::move(params)) {}
    ParameterList params_;
};

// Composite kernel computing amplitude * base(x, y) + (same ? noise : 0) with zero n x n temporaries.
// Parameter layout in theta(): [log_amplitude (if free), ...base_theta, log_noise (if free)].
class StandardKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<StandardKernel>> create(std::unique_ptr<Kernel> base,
                                                             Parameter amplitude = {1.0, 1e-3, 1e3},
                                                             Parameter noise = {0.01, 1e-6, 1.0});

    const Kernel &base() const { return *base_; }
    double amplitude() const { return scalars_.value(0); }
    double noise() const { return scalars_.value(1); }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override;
    Vector theta() const override;
    Bounds bounds() const override;
    GPRResult<void> set_theta(Point log_theta) override;
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    StandardKernel(std::unique_ptr<Kernel> base, ParameterList scalars)
        : base_(std::move(base)), scalars_(std::move(scalars)) {}

    std::unique_ptr<Kernel> base_;
    ParameterList scalars_;
};

// Chained C++14 builder options for self-documenting kernel construction.
class RBFOptions {
public:
    RBFOptions &length_scale(Parameter value) {
        length_scales_ = {value};
        return *this;
    }
    RBFOptions &length_scales(std::vector<Parameter> values) {
        length_scales_ = std::move(values);
        return *this;
    }
    RBFOptions &amplitude(Parameter value) {
        amplitude_ = value;
        return *this;
    }
    RBFOptions &noise(Parameter value) {
        noise_ = value;
        return *this;
    }
    RBFOptions &no_noise() {
        noise_ = Parameter::fixed_value(0.0);
        return *this;
    }

    const std::vector<Parameter> &length_scales() const { return length_scales_; }
    const Parameter &amplitude() const { return amplitude_; }
    const Parameter &noise() const { return noise_; }

private:
    std::vector<Parameter> length_scales_ = {Parameter{}};
    Parameter amplitude_ = {1.0, 1e-3, 1e3};
    Parameter noise_ = {0.01, 1e-6, 1.0};
};

class MaternOptions {
public:
    MaternOptions &length_scale(Parameter value) {
        length_scales_ = {value};
        return *this;
    }
    MaternOptions &length_scales(std::vector<Parameter> values) {
        length_scales_ = std::move(values);
        return *this;
    }
    MaternOptions &nu(double value) {
        nu_ = value;
        return *this;
    }
    MaternOptions &amplitude(Parameter value) {
        amplitude_ = value;
        return *this;
    }
    MaternOptions &noise(Parameter value) {
        noise_ = value;
        return *this;
    }
    MaternOptions &no_noise() {
        noise_ = Parameter::fixed_value(0.0);
        return *this;
    }

    const std::vector<Parameter> &length_scales() const { return length_scales_; }
    double nu() const { return nu_; }
    const Parameter &amplitude() const { return amplitude_; }
    const Parameter &noise() const { return noise_; }

private:
    std::vector<Parameter> length_scales_ = {Parameter{}};
    double nu_ = 2.5;
    Parameter amplitude_ = {1.0, 1e-3, 1e3};
    Parameter noise_ = {0.01, 1e-6, 1.0};
};

class RQOptions {
public:
    RQOptions &length_scale(Parameter value) {
        length_scale_ = value;
        return *this;
    }
    RQOptions &alpha(Parameter value) {
        alpha_ = value;
        return *this;
    }
    RQOptions &amplitude(Parameter value) {
        amplitude_ = value;
        return *this;
    }
    RQOptions &noise(Parameter value) {
        noise_ = value;
        return *this;
    }
    RQOptions &no_noise() {
        noise_ = Parameter::fixed_value(0.0);
        return *this;
    }

    const Parameter &length_scale() const { return length_scale_; }
    const Parameter &alpha() const { return alpha_; }
    const Parameter &amplitude() const { return amplitude_; }
    const Parameter &noise() const { return noise_; }

private:
    Parameter length_scale_ = Parameter{};
    Parameter alpha_ = {1.0, 0.05, 50.0};
    Parameter amplitude_ = {1.0, 1e-3, 1e3};
    Parameter noise_ = {0.01, 1e-6, 1.0};
};

GPRResult<std::unique_ptr<StandardKernel>> make_rbf_kernel(const RBFOptions &options);
GPRResult<std::unique_ptr<StandardKernel>> make_matern_kernel(const MaternOptions &options);
GPRResult<std::unique_ptr<StandardKernel>> make_rq_kernel(const RQOptions &options);

GPRResult<std::unique_ptr<StandardKernel>> make_rbf_kernel(Parameter scale = {},
                                                           Parameter amplitude = {1.0, 1e-3, 1e3},
                                                           Parameter noise = {0.01, 1e-6, 1.0});
GPRResult<std::unique_ptr<StandardKernel>> make_rbf_ard_kernel(std::vector<Parameter> scales,
                                                               Parameter amplitude = {1.0, 1e-3, 1e3},
                                                               Parameter noise = {0.01, 1e-6, 1.0});
GPRResult<std::unique_ptr<StandardKernel>> make_matern_kernel(Parameter scale = {}, double nu = 2.5,
                                                              Parameter amplitude = {1.0, 1e-3, 1e3},
                                                              Parameter noise = {0.01, 1e-6, 1.0});
GPRResult<std::unique_ptr<StandardKernel>> make_matern_ard_kernel(std::vector<Parameter> scales,
                                                                  double nu = 2.5,
                                                                  Parameter amplitude = {1.0, 1e-3, 1e3},
                                                                  Parameter noise = {0.01, 1e-6, 1.0});
GPRResult<std::unique_ptr<StandardKernel>> make_rq_kernel(Parameter scale = {},
                                                          Parameter alpha = {1.0, 0.05, 50.0},
                                                          Parameter amplitude = {1.0, 1e-3, 1e3},
                                                          Parameter noise = {0.01, 1e-6, 1.0});

// Positive scalar multiple kernel: scale * base(x, y) with zero extra hyperparameters.
class ScaledKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<ScaledKernel>> create(std::unique_ptr<Kernel> base, double scale);

    const Kernel &base() const { return *base_; }
    double scale() const { return scale_; }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override { return base_->parameter_count(); }
    Vector theta() const override { return base_->theta(); }
    Bounds bounds() const override { return base_->bounds(); }
    GPRResult<void> set_theta(Point log_theta) override { return base_->set_theta(log_theta); }
    GPRResult<void> validate_input(Eigen::Index dimensions) const override {
        return base_->validate_input(dimensions);
    }

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    ScaledKernel(std::unique_ptr<Kernel> base, double scale) : base_(std::move(base)), scale_(scale) {}

    std::unique_ptr<Kernel> base_;
    double scale_ = 1.0;
};

// Composite kernel computing left(x, y) + right(x, y) with zero n x n temporaries.
// Parameter layout in theta(): [...left_theta, ...right_theta].
class SumKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<SumKernel>> create(std::unique_ptr<Kernel> left,
                                                        std::unique_ptr<Kernel> right);

    const Kernel &left() const { return *left_; }
    const Kernel &right() const { return *right_; }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override;
    Vector theta() const override;
    Bounds bounds() const override;
    GPRResult<void> set_theta(Point log_theta) override;
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    SumKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : left_(std::move(left)), right_(std::move(right)) {}

    std::unique_ptr<Kernel> left_;
    std::unique_ptr<Kernel> right_;
};

// Composite kernel computing left(x, y) - right(x, y) with zero n x n temporaries.
// Parameter layout in theta(): [...left_theta, ...right_theta].
// Note: subtraction does NOT guarantee positive semidefiniteness (PSD). If the resulting
// covariance matrix is indefinite, GPR fit()/predict() fails via GPRResult.
class DifferenceKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<DifferenceKernel>> create(std::unique_ptr<Kernel> left,
                                                               std::unique_ptr<Kernel> right);

    const Kernel &left() const { return *left_; }
    const Kernel &right() const { return *right_; }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override;
    Vector theta() const override;
    Bounds bounds() const override;
    GPRResult<void> set_theta(Point log_theta) override;
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    DifferenceKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : left_(std::move(left)), right_(std::move(right)) {}

    std::unique_ptr<Kernel> left_;
    std::unique_ptr<Kernel> right_;
};

// Composite kernel computing left(x, y) * right(x, y) (Hadamard product, preserves PSD).
// Parameter layout in theta(): [...left_theta, ...right_theta].
class ProductKernel final : public Kernel {
public:
    static GPRResult<std::unique_ptr<ProductKernel>> create(std::unique_ptr<Kernel> left,
                                                            std::unique_ptr<Kernel> right);

    const Kernel &left() const { return *left_; }
    const Kernel &right() const { return *right_; }

    std::unique_ptr<Kernel> clone() const override;
    Eigen::Index parameter_count() const override;
    Vector theta() const override;
    Bounds bounds() const override;
    GPRResult<void> set_theta(Point log_theta) override;
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

    double value(Point x, Point y, bool same) const override;
    void gradient(Point x, Point y, bool same, Gradient out) const override;
    void input_gradient(Point x, Point y, Gradient out) const override;
    void diagonal_gradient(Point x, Gradient out) const override;

    void add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                  Eigen::MatrixXd &lower) const override;
    void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                              Matrix &out) const override;
    void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const override;
    void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                  Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

private:
    ProductKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : left_(std::move(left)), right_(std::move(right)) {}

    std::unique_ptr<Kernel> left_;
    std::unique_ptr<Kernel> right_;
};

// Convenience arithmetic operators (clone operands and return GPRResult).
// Addition and multiplication preserve PSD; subtraction does NOT guarantee PSD.
GPRResult<std::unique_ptr<Kernel>> operator+(const Kernel &left, const Kernel &right);
GPRResult<std::unique_ptr<Kernel>> operator-(const Kernel &left, const Kernel &right);
GPRResult<std::unique_ptr<Kernel>> operator*(const Kernel &left, const Kernel &right);
GPRResult<std::unique_ptr<Kernel>> operator*(double scale, const Kernel &kernel);
GPRResult<std::unique_ptr<Kernel>> operator*(const Kernel &kernel, double scale);

GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x);
GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x, const Matrix &y);

} // namespace super_gpr
