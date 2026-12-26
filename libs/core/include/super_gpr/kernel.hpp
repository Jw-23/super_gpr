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

GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x);
GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x, const Matrix &y);

} // namespace super_gpr
