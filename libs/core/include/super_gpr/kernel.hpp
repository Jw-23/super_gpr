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

// Runtime-polymorphic positive-definite covariance kernel with batched matrix operations.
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
                                          Eigen::MatrixXd &lower) const;
    // Adds scale * K(x, y) into `out`.
    virtual void add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                      Matrix &out) const;
    // Adds scale * diag(K(x, x)) into `out`.
    virtual void add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const;
    // Accumulates 0.5 * scale * tr(contraction * dK/dtheta) into `out` (lower triangle of `contraction`).
    virtual void contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                          Gradient out) const;
    // Accumulate parameter derivatives and return the log-amplitude derivative.
    virtual double contract_with_amplitude(const MatrixView &x, const Eigen::MatrixXd &weights,
                                           double scale, Gradient out) const {
        if (parameter_count() > 0) {
            contract(x, weights, scale, out);
        }
        return symmetric_inner_product(x, weights, scale);
    }
    // Computes 0.5 * scale * tr(contraction * K(x, x)) without allocating an n x n buffer.
    virtual double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                           double scale) const;
    // Contracts input gradients of k(point, train_x[i]) against mean_weights[i] and std_weights[i].
    virtual void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                            Point std_weights, bool same, Gradient mean_grad,
                                            Gradient std_grad, Gradient diag_grad) const;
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

protected:
    GPRResult<Vector> decode(Point theta) const;
    void commit(Point values);

private:
    std::vector<double> values_;
    std::vector<double> log_lowers_;
    std::vector<double> log_uppers_;
    std::vector<std::size_t> active_indices_;
    std::vector<Eigen::Index> active_pos_;
};

namespace detail {

class LengthScales : public ParameterList {
public:
    GPRResult<void> init(std::vector<Parameter> scales);
    GPRResult<void> set_theta(Point theta);
    const Vector &inverse_values() const { return inverse_; }

private:
    Vector inverse_;
};

// RBF is the infinite-smoothness limit of Matérn.
class MaternBase : public Kernel {
public:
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
    double contract_with_amplitude(const MatrixView &x, const Eigen::MatrixXd &weights,
                                   double scale, Gradient out) const override;
    double symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                   double scale) const override;
    void contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                    Point std_weights, bool same, Gradient mean_grad, Gradient std_grad,
                                    Gradient diag_grad) const override;

protected:
    MaternBase(detail::LengthScales params, double nu) : params_(std::move(params)), nu_(nu) {}
    double scale_at(Eigen::Index col) const {
        return params_.value(params_.size() == 1 ? 0 : static_cast<std::size_t>(col));
    }
    detail::LengthScales params_;
    double nu_;
};

} // namespace detail

class RBFKernel final : public detail::MaternBase {
public:
    static GPRResult<std::unique_ptr<RBFKernel>> create(Parameter scale = {});
    static GPRResult<std::unique_ptr<RBFKernel>> create(std::vector<Parameter> scales);

    std::unique_ptr<Kernel> clone() const override;

private:
    explicit RBFKernel(detail::LengthScales params)
        : MaternBase(std::move(params), std::numeric_limits<double>::infinity()) {}
};

class MaternKernel final : public detail::MaternBase {
public:
    static GPRResult<std::unique_ptr<MaternKernel>> create(Parameter scale = {}, double nu = 2.5);
    static GPRResult<std::unique_ptr<MaternKernel>> create(std::vector<Parameter> scales, double nu = 2.5);

    double nu() const { return nu_; }

    std::unique_ptr<Kernel> clone() const override;

private:
    MaternKernel(detail::LengthScales params, double nu) : MaternBase(std::move(params), nu) {}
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
namespace detail {
template <class Derived> class KernelOptions {
public:
    Derived &amplitude(Parameter value) {
        amplitude_ = value;
        return static_cast<Derived &>(*this);
    }
    Derived &noise(Parameter value) {
        noise_ = value;
        return static_cast<Derived &>(*this);
    }
    Derived &no_noise() { return noise(Parameter::fixed_value(0.0)); }
    const Parameter &amplitude() const { return amplitude_; }
    const Parameter &noise() const { return noise_; }

private:
    Parameter amplitude_ = {1.0, 1e-3, 1e3};
    Parameter noise_ = {0.01, 1e-6, 1.0};
};

template <class Derived> class RadialOptions : public KernelOptions<Derived> {
public:
    Derived &length_scale(Parameter value) { return length_scales({value}); }
    Derived &length_scales(std::vector<Parameter> values) {
        scales_ = std::move(values);
        return static_cast<Derived &>(*this);
    }
    const std::vector<Parameter> &length_scales() const { return scales_; }

private:
    std::vector<Parameter> scales_ = {Parameter{}};
};
} // namespace detail

class RBFOptions : public detail::RadialOptions<RBFOptions> {};

class MaternOptions : public detail::RadialOptions<MaternOptions> {
public:
    MaternOptions &nu(double value) {
        nu_ = value;
        return *this;
    }
    double nu() const { return nu_; }

private:
    double nu_ = 2.5;
};

class RQOptions : public detail::KernelOptions<RQOptions> {
public:
    RQOptions &length_scale(Parameter value) {
        length_scale_ = value;
        return *this;
    }
    RQOptions &alpha(Parameter value) {
        alpha_ = value;
        return *this;
    }
    const Parameter &length_scale() const { return length_scale_; }
    const Parameter &alpha() const { return alpha_; }

private:
    Parameter length_scale_ = Parameter{};
    Parameter alpha_ = {1.0, 0.05, 50.0};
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

namespace detail {

// All binary kernels store parameters in left-to-right order.
class BinaryKernel : public Kernel {
public:
    const Kernel &left() const { return *left_; }
    const Kernel &right() const { return *right_; }

    Eigen::Index parameter_count() const override;
    Vector theta() const override;
    Bounds bounds() const override;
    GPRResult<void> set_theta(Point log_theta) override;
    GPRResult<void> validate_input(Eigen::Index dimensions) const override;

protected:
    BinaryKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : left_(std::move(left)), right_(std::move(right)) {}

    std::unique_ptr<Kernel> left_;
    std::unique_ptr<Kernel> right_;
};

// Both operations accumulate directly into the caller's matrix.
class LinearKernel : public BinaryKernel {
public:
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

protected:
    LinearKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right, double sign)
        : BinaryKernel(std::move(left), std::move(right)), sign_(sign) {}

private:
    double sign_;
};

} // namespace detail

class SumKernel final : public detail::LinearKernel {
public:
    static GPRResult<std::unique_ptr<SumKernel>> create(std::unique_ptr<Kernel> left,
                                                        std::unique_ptr<Kernel> right);

    std::unique_ptr<Kernel> clone() const override;

private:
    SumKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : LinearKernel(std::move(left), std::move(right), 1.0) {}
};

// Subtraction does not guarantee a positive semidefinite covariance.
class DifferenceKernel final : public detail::LinearKernel {
public:
    static GPRResult<std::unique_ptr<DifferenceKernel>> create(std::unique_ptr<Kernel> left,
                                                               std::unique_ptr<Kernel> right);

    std::unique_ptr<Kernel> clone() const override;

private:
    DifferenceKernel(std::unique_ptr<Kernel> left, std::unique_ptr<Kernel> right)
        : LinearKernel(std::move(left), std::move(right), -1.0) {}
};

class ProductKernel final : public detail::BinaryKernel {
public:
    static GPRResult<std::unique_ptr<ProductKernel>> create(std::unique_ptr<Kernel> left,
                                                            std::unique_ptr<Kernel> right);

    std::unique_ptr<Kernel> clone() const override;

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
        : BinaryKernel(std::move(left), std::move(right)) {}
};

// Copying a specification clones its tree. Operators consume temporaries.
// Factory failures propagate through composition to build() or fit_gpr().
class KernelSpec {
public:
    KernelSpec(RBFOptions options);
    KernelSpec(MaternOptions options);
    KernelSpec(RQOptions options);
    KernelSpec(const KernelSpec &other);
    KernelSpec(KernelSpec &&) noexcept = default;
    KernelSpec &operator=(KernelSpec other) noexcept {
        kernel_ = std::move(other.kernel_);
        return *this;
    }
    GPRResult<std::unique_ptr<Kernel>> build() const &;
    GPRResult<std::unique_ptr<Kernel>> build() &&;

private:
    using Result = GPRResult<std::unique_ptr<Kernel>>;
    explicit KernelSpec(Result result) : kernel_(std::move(result)) {}
    Result kernel_;
    friend KernelSpec operator+(KernelSpec, KernelSpec);
    friend KernelSpec operator-(KernelSpec, KernelSpec);
    friend KernelSpec operator*(KernelSpec, KernelSpec);
    friend KernelSpec operator*(double, KernelSpec);
};

KernelSpec operator+(KernelSpec left, KernelSpec right);
KernelSpec operator-(KernelSpec left, KernelSpec right);
KernelSpec operator*(KernelSpec left, KernelSpec right);
KernelSpec operator*(double scale, KernelSpec kernel);
inline KernelSpec operator*(KernelSpec kernel, double scale) { return scale * std::move(kernel); }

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
