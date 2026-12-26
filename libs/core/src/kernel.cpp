#include <algorithm>
#include <boost/outcome/try.hpp>
#include <cmath>
#include <limits>
#include <super_gpr/kernel.hpp>

namespace super_gpr {
namespace {

constexpr double kExpUnderflowCutoff = -50.0;
constexpr double kRationalQuadraticLogCutoff = -60.0;

bool valid_parameter(const Parameter &p, bool allow_zero_fixed) {
    if (!std::isfinite(p.value)) {
        return false;
    }
    if (p.fixed) {
        return allow_zero_fixed ? (p.value >= 0.0) : (p.value > 0.0);
    }
    return p.value > 0.0 && std::isfinite(p.lower) && std::isfinite(p.upper) && p.lower > 0.0 &&
           p.lower <= p.value && p.value <= p.upper;
}

bool valid_matern_nu(double nu) {
    return nu == 0.5 || nu == 1.5 || nu == 2.5 || std::isinf(nu);
}

double scaled_dist2_row(const MatrixView &a, Eigen::Index row_a, const MatrixView &b, Eigen::Index row_b,
                        const ParameterList &params) {
    const Eigen::Index dims = a.cols();
    const bool iso = params.size() == 1;
    double sum = 0.0;
    if (iso) {
        const double inv_l = 1.0 / params.value(0);
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double u = (a(row_a, col) - b(row_b, col)) * inv_l;
            sum += u * u;
        }
        return sum;
    }
    for (Eigen::Index col = 0; col < dims; ++col) {
        const double u = (a(row_a, col) - b(row_b, col)) / params.value(static_cast<std::size_t>(col));
        sum += u * u;
    }
    return sum;
}

double scaled_dist2_points(Point x, Point y, const ParameterList &params) {
    const Eigen::Index dims = x.size();
    const bool iso = params.size() == 1;
    double sum = 0.0;
    if (iso) {
        const double inv_l = 1.0 / params.value(0);
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double u = (x[col] - y[col]) * inv_l;
            sum += u * u;
        }
        return sum;
    }
    for (Eigen::Index col = 0; col < dims; ++col) {
        const double u = (x[col] - y[col]) / params.value(static_cast<std::size_t>(col));
        sum += u * u;
    }
    return sum;
}

double matern_eval(double r2, double nu) {
    if (std::isinf(nu)) {
        const double arg = -0.5 * r2;
        return arg < kExpUnderflowCutoff ? 0.0 : std::exp(arg);
    }
    if (r2 == 0.0) {
        return 1.0;
    }
    const double r = std::sqrt(r2);
    if (nu == 0.5) {
        return -r < kExpUnderflowCutoff ? 0.0 : std::exp(-r);
    }
    if (nu == 1.5) {
        const double z = std::sqrt(3.0) * r;
        return -z < kExpUnderflowCutoff ? 0.0 : (1.0 + z) * std::exp(-z);
    }
    const double z = std::sqrt(5.0) * r;
    return -z < kExpUnderflowCutoff ? 0.0 : (1.0 + z + z * z / 3.0) * std::exp(-z);
}

// Returns coefficient c such that dK/d(log ls_k) = c * u_k^2 and dK/dx_k = -c * u_k / ls_k.
double matern_deriv_coeff(double r2, double nu) {
    if (std::isinf(nu)) {
        const double arg = -0.5 * r2;
        return arg < kExpUnderflowCutoff ? 0.0 : std::exp(arg);
    }
    if (r2 == 0.0) {
        return 0.0;
    }
    const double r = std::sqrt(r2);
    if (nu == 0.5) {
        return -r < kExpUnderflowCutoff ? 0.0 : std::exp(-r) / r;
    }
    if (nu == 1.5) {
        const double z = std::sqrt(3.0) * r;
        return -z < kExpUnderflowCutoff ? 0.0 : 3.0 * std::exp(-z);
    }
    const double z = std::sqrt(5.0) * r;
    return -z < kExpUnderflowCutoff ? 0.0 : (5.0 / 3.0) * (1.0 + z) * std::exp(-z);
}

void accum_lengthscale_grad_row(const MatrixView &x, Eigen::Index i, Eigen::Index j, double weight,
                                double coeff, const ParameterList &params, Gradient out) {
    if (coeff == 0.0 || weight == 0.0) {
        return;
    }
    const double w = weight * coeff;
    const Eigen::Index dims = x.cols();
    if (params.size() == 1) {
        if (!params.is_active(0)) {
            return;
        }
        const double inv_l = 1.0 / params.value(0);
        double sum = 0.0;
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double u = (x(i, col) - x(j, col)) * inv_l;
            sum += u * u;
        }
        out[params.active_index(0)] += w * sum;
        return;
    }
    for (Eigen::Index col = 0; col < dims; ++col) {
        const auto idx = static_cast<std::size_t>(col);
        if (!params.is_active(idx)) {
            continue;
        }
        const double u = (x(i, col) - x(j, col)) / params.value(idx);
        out[params.active_index(idx)] += w * u * u;
    }
}

void accum_spatial_grad(Point point, const MatrixView &train_x, Point mean_weights, Point std_weights,
                        const ParameterList &params, double nu, Gradient mean_grad, Gradient std_grad,
                        Gradient diag_grad) {
    const Eigen::Index dims = point.size();
    const bool iso = params.size() == 1;
    const double inv_l_iso = iso ? 1.0 / params.value(0) : 0.0;
    for (Eigen::Index row = 0; row < train_x.rows(); ++row) {
        const double r2 = scaled_dist2_row(point.transpose(), 0, train_x, row, params);
        const double c = matern_deriv_coeff(r2, nu);
        if (c == 0.0) {
            continue;
        }
        const double wm = -c * mean_weights[row];
        const double ws = -c * std_weights[row];
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double inv_l = iso ? inv_l_iso : 1.0 / params.value(static_cast<std::size_t>(col));
            const double factor = (point[col] - train_x(row, col)) * inv_l * inv_l;
            mean_grad[col] += wm * factor;
            std_grad[col] += ws * factor;
        }
    }
    diag_grad.setZero();
}

} // namespace

GPRResult<void> ParameterList::init(std::vector<Parameter> params, bool allow_zero_fixed) {
    if (params.empty()) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    values_.clear();
    log_lowers_.clear();
    log_uppers_.clear();
    active_indices_.clear();
    active_pos_.assign(params.size(), -1);
    values_.reserve(params.size());
    log_lowers_.reserve(params.size());
    log_uppers_.reserve(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (!valid_parameter(params[i], allow_zero_fixed)) {
            return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
        }
        values_.push_back(params[i].value);
        const double neg_inf = -std::numeric_limits<double>::infinity();
        log_lowers_.push_back(params[i].lower > 0.0 ? std::log(params[i].lower) : neg_inf);
        log_uppers_.push_back(params[i].upper > 0.0 ? std::log(params[i].upper) : neg_inf);
        if (!params[i].fixed) {
            active_pos_[i] = static_cast<Eigen::Index>(active_indices_.size());
            active_indices_.push_back(i);
        }
    }
    return boost::outcome_v2::success();
}

Vector ParameterList::theta() const {
    Vector out(parameter_count());
    for (std::size_t i = 0; i < active_indices_.size(); ++i) {
        out[static_cast<Eigen::Index>(i)] = std::log(values_[active_indices_[i]]);
    }
    return out;
}

Bounds ParameterList::bounds() const {
    const Eigen::Index n = parameter_count();
    Bounds b{Vector(n), Vector(n)};
    for (std::size_t i = 0; i < active_indices_.size(); ++i) {
        const auto idx = active_indices_[i];
        b.lower[static_cast<Eigen::Index>(i)] = log_lowers_[idx];
        b.upper[static_cast<Eigen::Index>(i)] = log_uppers_[idx];
    }
    return b;
}

GPRResult<void> ParameterList::set_theta(Point log_theta) {
    if (log_theta.size() != parameter_count()) {
        return boost::outcome_v2::failure(GPRError::InvalidThetaSize);
    }
    if (!log_theta.allFinite()) {
        return boost::outcome_v2::failure(GPRError::InvalidTheta);
    }
    for (std::size_t i = 0; i < active_indices_.size(); ++i) {
        const double val = std::exp(log_theta[static_cast<Eigen::Index>(i)]);
        if (!std::isfinite(val) || val <= 0.0) {
            return boost::outcome_v2::failure(GPRError::InvalidTheta);
        }
        values_[active_indices_[i]] = val;
    }
    return boost::outcome_v2::success();
}

// --- RBFKernel ---

GPRResult<std::unique_ptr<RBFKernel>> RBFKernel::create(Parameter scale) {
    return create(std::vector<Parameter>{scale});
}

GPRResult<std::unique_ptr<RBFKernel>> RBFKernel::create(std::vector<Parameter> scales) {
    ParameterList params;
    BOOST_OUTCOME_TRY(params.init(std::move(scales)));
    return std::unique_ptr<RBFKernel>(new RBFKernel(std::move(params)));
}

std::unique_ptr<Kernel> RBFKernel::clone() const {
    return std::unique_ptr<Kernel>(new RBFKernel(*this));
}

GPRResult<void> RBFKernel::validate_input(Eigen::Index dimensions) const {
    if (dimensions <= 0 || (params_.size() != 1 && static_cast<Eigen::Index>(params_.size()) != dimensions)) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelInput);
    }
    return boost::outcome_v2::success();
}

double RBFKernel::value(Point x, Point y, bool /*same*/) const {
    const double arg = -0.5 * scaled_dist2_points(x, y, params_);
    return arg < kExpUnderflowCutoff ? 0.0 : std::exp(arg);
}

void RBFKernel::gradient(Point x, Point y, bool /*same*/, Gradient out) const {
    out.setZero();
    const double r2 = scaled_dist2_points(x, y, params_);
    const double arg = -0.5 * r2;
    if (arg < kExpUnderflowCutoff) {
        return;
    }
    const double k = std::exp(arg);
    if (params_.size() == 1) {
        if (params_.is_active(0)) {
            out[params_.active_index(0)] = k * r2;
        }
        return;
    }
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        const auto idx = static_cast<std::size_t>(col);
        if (params_.is_active(idx)) {
            const double u = (x[col] - y[col]) / params_.value(idx);
            out[params_.active_index(idx)] = k * u * u;
        }
    }
}

void RBFKernel::input_gradient(Point x, Point y, Gradient out) const {
    const double arg = -0.5 * scaled_dist2_points(x, y, params_);
    if (arg < kExpUnderflowCutoff) {
        out.setZero();
        return;
    }
    const double k = std::exp(arg);
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        const double l = scale_at(col);
        out[col] = -k * (x[col] - y[col]) / (l * l);
    }
}

void RBFKernel::diagonal_gradient(Point /*x*/, Gradient out) const { out.setZero(); }

void RBFKernel::add_symmetric_covariance(const MatrixView &x, bool /*same_diagonal*/, double scale,
                                         Eigen::MatrixXd &lower) const {
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        lower(i, i) += scale;
        for (Eigen::Index j = 0; j < i; ++j) {
            const double arg = -0.5 * scaled_dist2_row(x, i, x, j, params_);
            if (arg >= kExpUnderflowCutoff) {
                lower(i, j) += scale * std::exp(arg);
            }
        }
    }
}

void RBFKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                     Matrix &out) const {
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < y.rows(); ++j) {
            const double arg = -0.5 * scaled_dist2_row(x, i, y, j, params_);
            if (arg >= kExpUnderflowCutoff) {
                out(i, j) += scale * std::exp(arg);
            }
        }
    }
}

void RBFKernel::add_diagonal(const MatrixView &x, bool /*same*/, double scale, Vector &out) const {
    out.array() += scale;
    (void)x;
}

void RBFKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                         Gradient out) const {
    if (parameter_count() == 0) {
        return;
    }
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            const double r2 = scaled_dist2_row(x, i, x, j, params_);
            const double arg = -0.5 * r2;
            if (arg >= kExpUnderflowCutoff) {
                accum_lengthscale_grad_row(x, i, j, scale * contraction(i, j), std::exp(arg), params_, out);
            }
        }
    }
}

double RBFKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                          double scale) const {
    const Eigen::Index n = x.rows();
    double sum = 0.5 * contraction.diagonal().sum();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            const double arg = -0.5 * scaled_dist2_row(x, i, x, j, params_);
            if (arg >= kExpUnderflowCutoff) {
                sum += contraction(i, j) * std::exp(arg);
            }
        }
    }
    return scale * sum;
}

void RBFKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                           Point std_weights, bool /*same*/, Gradient mean_grad,
                                           Gradient std_grad, Gradient diag_grad) const {
    accum_spatial_grad(point, train_x, mean_weights, std_weights, params_,
                       std::numeric_limits<double>::infinity(), mean_grad, std_grad, diag_grad);
}

// --- MaternKernel ---

GPRResult<std::unique_ptr<MaternKernel>> MaternKernel::create(Parameter scale, double nu) {
    return create(std::vector<Parameter>{scale}, nu);
}

GPRResult<std::unique_ptr<MaternKernel>> MaternKernel::create(std::vector<Parameter> scales, double nu) {
    if (!valid_matern_nu(nu)) {
        return boost::outcome_v2::failure(GPRError::InvalidMaternNu);
    }
    ParameterList params;
    BOOST_OUTCOME_TRY(params.init(std::move(scales)));
    return std::unique_ptr<MaternKernel>(new MaternKernel(std::move(params), nu));
}

std::unique_ptr<Kernel> MaternKernel::clone() const {
    return std::unique_ptr<Kernel>(new MaternKernel(*this));
}

GPRResult<void> MaternKernel::validate_input(Eigen::Index dimensions) const {
    if (dimensions <= 0 || (params_.size() != 1 && static_cast<Eigen::Index>(params_.size()) != dimensions)) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelInput);
    }
    return boost::outcome_v2::success();
}

double MaternKernel::value(Point x, Point y, bool /*same*/) const {
    return matern_eval(scaled_dist2_points(x, y, params_), nu_);
}

void MaternKernel::gradient(Point x, Point y, bool /*same*/, Gradient out) const {
    out.setZero();
    const double r2 = scaled_dist2_points(x, y, params_);
    const double c = matern_deriv_coeff(r2, nu_);
    if (c == 0.0) {
        return;
    }
    if (params_.size() == 1) {
        if (params_.is_active(0)) {
            out[params_.active_index(0)] = c * r2;
        }
        return;
    }
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        const auto idx = static_cast<std::size_t>(col);
        if (params_.is_active(idx)) {
            const double u = (x[col] - y[col]) / params_.value(idx);
            out[params_.active_index(idx)] = c * u * u;
        }
    }
}

void MaternKernel::input_gradient(Point x, Point y, Gradient out) const {
    const double c = matern_deriv_coeff(scaled_dist2_points(x, y, params_), nu_);
    if (c == 0.0) {
        out.setZero();
        return;
    }
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        const double l = scale_at(col);
        out[col] = -c * (x[col] - y[col]) / (l * l);
    }
}

void MaternKernel::diagonal_gradient(Point /*x*/, Gradient out) const { out.setZero(); }

void MaternKernel::add_symmetric_covariance(const MatrixView &x, bool /*same_diagonal*/, double scale,
                                            Eigen::MatrixXd &lower) const {
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        lower(i, i) += scale;
        for (Eigen::Index j = 0; j < i; ++j) {
            lower(i, j) += scale * matern_eval(scaled_dist2_row(x, i, x, j, params_), nu_);
        }
    }
}

void MaternKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                        Matrix &out) const {
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < y.rows(); ++j) {
            out(i, j) += scale * matern_eval(scaled_dist2_row(x, i, y, j, params_), nu_);
        }
    }
}

void MaternKernel::add_diagonal(const MatrixView &x, bool /*same*/, double scale, Vector &out) const {
    out.array() += scale;
    (void)x;
}

void MaternKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                            Gradient out) const {
    if (parameter_count() == 0) {
        return;
    }
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            const double c = matern_deriv_coeff(scaled_dist2_row(x, i, x, j, params_), nu_);
            accum_lengthscale_grad_row(x, i, j, scale * contraction(i, j), c, params_, out);
        }
    }
}

double MaternKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                             double scale) const {
    const Eigen::Index n = x.rows();
    double sum = 0.5 * contraction.diagonal().sum();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            sum += contraction(i, j) * matern_eval(scaled_dist2_row(x, i, x, j, params_), nu_);
        }
    }
    return scale * sum;
}

void MaternKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                              Point std_weights, bool /*same*/, Gradient mean_grad,
                                              Gradient std_grad, Gradient diag_grad) const {
    accum_spatial_grad(point, train_x, mean_weights, std_weights, params_, nu_, mean_grad, std_grad,
                       diag_grad);
}

// --- RationalQuadraticKernel ---

GPRResult<std::unique_ptr<RationalQuadraticKernel>> RationalQuadraticKernel::create(Parameter scale,
                                                                                    Parameter alpha) {
    ParameterList params;
    // Match scikit-learn theta ordering: [log(alpha), log(length_scale)].
    BOOST_OUTCOME_TRY(params.init({alpha, scale}));
    return std::unique_ptr<RationalQuadraticKernel>(new RationalQuadraticKernel(std::move(params)));
}

std::unique_ptr<Kernel> RationalQuadraticKernel::clone() const {
    return std::unique_ptr<Kernel>(new RationalQuadraticKernel(*this));
}

GPRResult<void> RationalQuadraticKernel::validate_input(Eigen::Index dimensions) const {
    return dimensions > 0 ? GPRResult<void>(boost::outcome_v2::success())
                          : GPRResult<void>(boost::outcome_v2::failure(GPRError::InvalidKernelInput));
}

double RationalQuadraticKernel::value(Point x, Point y, bool /*same*/) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double r2 = (x - y).squaredNorm() / (ls * ls);
    const double log_k = -alpha * std::log1p(r2 / (2.0 * alpha));
    return log_k < kRationalQuadraticLogCutoff ? 0.0 : std::exp(log_k);
}

void RationalQuadraticKernel::gradient(Point x, Point y, bool /*same*/, Gradient out) const {
    out.setZero();
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double r2 = (x - y).squaredNorm() / (ls * ls);
    if (r2 == 0.0) {
        return;
    }
    const double term = r2 / (2.0 * alpha);
    const double log1p_term = std::log1p(term);
    const double log_k = -alpha * log1p_term;
    if (log_k < kRationalQuadraticLogCutoff) {
        return;
    }
    const double k = std::exp(log_k);
    const double base = 1.0 + term;
    if (params_.is_active(0)) {
        out[params_.active_index(0)] = -alpha * k * (log1p_term - term / base);
    }
    if (params_.is_active(1)) {
        out[params_.active_index(1)] = k * r2 / base;
    }
}

void RationalQuadraticKernel::input_gradient(Point x, Point y, Gradient out) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double r2 = (x - y).squaredNorm() / (ls * ls);
    const double term = r2 / (2.0 * alpha);
    const double log_k = -alpha * std::log1p(term);
    if (log_k < kRationalQuadraticLogCutoff) {
        out.setZero();
        return;
    }
    const double factor = -std::exp(log_k) / (ls * ls * (1.0 + term));
    out = factor * (x - y);
}

void RationalQuadraticKernel::diagonal_gradient(Point /*x*/, Gradient out) const { out.setZero(); }

void RationalQuadraticKernel::add_symmetric_covariance(const MatrixView &x, bool /*same_diagonal*/,
                                                       double scale, Eigen::MatrixXd &lower) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double inv_l2 = 1.0 / (ls * ls);
    const double inv_2a = 0.5 / alpha;
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        lower(i, i) += scale;
        for (Eigen::Index j = 0; j < i; ++j) {
            const double r2 = (x.row(i) - x.row(j)).squaredNorm() * inv_l2;
            const double log_k = -alpha * std::log1p(r2 * inv_2a);
            if (log_k >= kRationalQuadraticLogCutoff) {
                lower(i, j) += scale * std::exp(log_k);
            }
        }
    }
}

void RationalQuadraticKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                                   Matrix &out) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double inv_l2 = 1.0 / (ls * ls);
    const double inv_2a = 0.5 / alpha;
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < y.rows(); ++j) {
            const double r2 = (x.row(i) - y.row(j)).squaredNorm() * inv_l2;
            const double log_k = -alpha * std::log1p(r2 * inv_2a);
            if (log_k >= kRationalQuadraticLogCutoff) {
                out(i, j) += scale * std::exp(log_k);
            }
        }
    }
}

void RationalQuadraticKernel::add_diagonal(const MatrixView &x, bool /*same*/, double scale,
                                           Vector &out) const {
    out.array() += scale;
    (void)x;
}

void RationalQuadraticKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                                       Gradient out) const {
    if (parameter_count() == 0) {
        return;
    }
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double inv_l2 = 1.0 / (ls * ls);
    const double inv_2a = 0.5 / alpha;
    const bool a_act = params_.is_active(0);
    const bool ls_act = params_.is_active(1);
    const Eigen::Index a_idx = params_.active_index(0);
    const Eigen::Index ls_idx = params_.active_index(1);
    const Eigen::Index n = x.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            const double r2 = (x.row(i) - x.row(j)).squaredNorm() * inv_l2;
            if (r2 == 0.0) {
                continue;
            }
            const double term = r2 * inv_2a;
            const double log1p_term = std::log1p(term);
            const double log_k = -alpha * log1p_term;
            if (log_k < kRationalQuadraticLogCutoff) {
                continue;
            }
            const double wk = scale * contraction(i, j) * std::exp(log_k);
            const double base = 1.0 + term;
            if (ls_act) {
                out[ls_idx] += wk * r2 / base;
            }
            if (a_act) {
                out[a_idx] += -alpha * wk * (log1p_term - term / base);
            }
        }
    }
}

double RationalQuadraticKernel::symmetric_inner_product(const MatrixView &x,
                                                        const Eigen::MatrixXd &contraction,
                                                        double scale) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double inv_l2 = 1.0 / (ls * ls);
    const double inv_2a = 0.5 / alpha;
    const Eigen::Index n = x.rows();
    double sum = 0.5 * contraction.diagonal().sum();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            const double r2 = (x.row(i) - x.row(j)).squaredNorm() * inv_l2;
            const double log_k = -alpha * std::log1p(r2 * inv_2a);
            if (log_k >= kRationalQuadraticLogCutoff) {
                sum += contraction(i, j) * std::exp(log_k);
            }
        }
    }
    return scale * sum;
}

void RationalQuadraticKernel::contract_spatial_gradients(Point point, const MatrixView &train_x,
                                                         Point mean_weights, Point std_weights,
                                                         bool /*same*/, Gradient mean_grad, Gradient std_grad,
                                                         Gradient diag_grad) const {
    const double alpha = params_.value(0);
    const double ls = params_.value(1);
    const double inv_l2 = 1.0 / (ls * ls);
    const double inv_2a = 0.5 / alpha;
    const Eigen::Index dims = point.size();
    for (Eigen::Index row = 0; row < train_x.rows(); ++row) {
        double dist2 = 0.0;
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double diff = point[col] - train_x(row, col);
            dist2 += diff * diff;
        }
        const double term = dist2 * inv_l2 * inv_2a;
        const double log_k = -alpha * std::log1p(term);
        if (log_k < kRationalQuadraticLogCutoff) {
            continue;
        }
        const double factor = -std::exp(log_k) * inv_l2 / (1.0 + term);
        const double wm = factor * mean_weights[row];
        const double ws = factor * std_weights[row];
        for (Eigen::Index col = 0; col < dims; ++col) {
            const double diff = point[col] - train_x(row, col);
            mean_grad[col] += wm * diff;
            std_grad[col] += ws * diff;
        }
    }
    diag_grad.setZero();
}

// --- StandardKernel ---

GPRResult<std::unique_ptr<StandardKernel>> StandardKernel::create(std::unique_ptr<Kernel> base,
                                                                  Parameter amplitude, Parameter noise) {
    if (base == nullptr) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    ParameterList scalars;
    BOOST_OUTCOME_TRY(scalars.init({amplitude, noise}, true));
    return std::unique_ptr<StandardKernel>(new StandardKernel(std::move(base), std::move(scalars)));
}

std::unique_ptr<Kernel> StandardKernel::clone() const {
    return std::unique_ptr<Kernel>(new StandardKernel(base_->clone(), scalars_));
}

Eigen::Index StandardKernel::parameter_count() const {
    return scalars_.parameter_count() + base_->parameter_count();
}

Vector StandardKernel::theta() const {
    const Eigen::Index base_n = base_->parameter_count();
    Vector out(parameter_count());
    Eigen::Index cursor = 0;
    if (scalars_.is_active(0)) {
        out[cursor++] = std::log(scalars_.value(0));
    }
    if (base_n > 0) {
        out.segment(cursor, base_n) = base_->theta();
        cursor += base_n;
    }
    if (scalars_.is_active(1)) {
        out[cursor] = std::log(scalars_.value(1));
    }
    return out;
}

Bounds StandardKernel::bounds() const {
    const Eigen::Index total = parameter_count();
    const Eigen::Index base_n = base_->parameter_count();
    const Bounds sb = scalars_.bounds();
    const Bounds bb = base_->bounds();
    Bounds out{Vector(total), Vector(total)};
    Eigen::Index cursor = 0;
    if (scalars_.is_active(0)) {
        out.lower[cursor] = sb.lower[0];
        out.upper[cursor] = sb.upper[0];
        ++cursor;
    }
    if (base_n > 0) {
        out.lower.segment(cursor, base_n) = bb.lower;
        out.upper.segment(cursor, base_n) = bb.upper;
        cursor += base_n;
    }
    if (scalars_.is_active(1)) {
        const Eigen::Index noise_pos = scalars_.active_index(1);
        out.lower[cursor] = sb.lower[noise_pos];
        out.upper[cursor] = sb.upper[noise_pos];
    }
    return out;
}

GPRResult<void> StandardKernel::set_theta(Point log_theta) {
    if (log_theta.size() != parameter_count()) {
        return boost::outcome_v2::failure(GPRError::InvalidThetaSize);
    }
    if (!log_theta.allFinite()) {
        return boost::outcome_v2::failure(GPRError::InvalidTheta);
    }
    const Eigen::Index base_n = base_->parameter_count();
    Vector scalar_theta(scalars_.parameter_count());
    Eigen::Index cursor = 0;
    if (scalars_.is_active(0)) {
        scalar_theta[0] = log_theta[cursor++];
    }
    const Vector base_theta = log_theta.segment(cursor, base_n);
    cursor += base_n;
    if (scalars_.is_active(1)) {
        scalar_theta[scalars_.active_index(1)] = log_theta[cursor];
    }
    BOOST_OUTCOME_TRY(scalars_.set_theta(scalar_theta));
    return base_->set_theta(base_theta);
}

GPRResult<void> StandardKernel::validate_input(Eigen::Index dimensions) const {
    return base_->validate_input(dimensions);
}

double StandardKernel::value(Point x, Point y, bool same) const {
    return scalars_.value(0) * base_->value(x, y, same) + (same ? scalars_.value(1) : 0.0);
}

void StandardKernel::gradient(Point x, Point y, bool same, Gradient out) const {
    out.setZero();
    const Eigen::Index base_n = base_->parameter_count();
    Eigen::Index cursor = 0;
    if (scalars_.is_active(0)) {
        out[cursor++] = scalars_.value(0) * base_->value(x, y, same);
    }
    if (base_n > 0) {
        Vector bg(base_n);
        base_->gradient(x, y, same, bg);
        out.segment(cursor, base_n) = scalars_.value(0) * bg;
        cursor += base_n;
    }
    if (scalars_.is_active(1) && same) {
        out[cursor] = scalars_.value(1);
    }
}

void StandardKernel::input_gradient(Point x, Point y, Gradient out) const {
    base_->input_gradient(x, y, out);
    out *= scalars_.value(0);
}

void StandardKernel::diagonal_gradient(Point /*x*/, Gradient out) const { out.setZero(); }

void StandardKernel::add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                              Eigen::MatrixXd &lower) const {
    base_->add_symmetric_covariance(x, same_diagonal, scale * scalars_.value(0), lower);
    if (same_diagonal) {
        lower.diagonal().array() += scale * scalars_.value(1);
    }
}

void StandardKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                          Matrix &out) const {
    base_->add_cross_covariance(x, y, scale * scalars_.value(0), out);
}

void StandardKernel::add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const {
    base_->add_diagonal(x, same, scale * scalars_.value(0), out);
    if (same) {
        out.array() += scale * scalars_.value(1);
    }
}

void StandardKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                              Gradient out) const {
    const Eigen::Index base_n = base_->parameter_count();
    Eigen::Index cursor = 0;
    if (scalars_.is_active(0)) {
        out[cursor++] += base_->symmetric_inner_product(x, contraction, scale * scalars_.value(0));
    }
    if (base_n > 0) {
        base_->contract(x, contraction, scale * scalars_.value(0), out.segment(cursor, base_n));
        cursor += base_n;
    }
    if (scalars_.is_active(1)) {
        out[cursor] += 0.5 * scale * scalars_.value(1) * contraction.diagonal().sum();
    }
}

double StandardKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                               double scale) const {
    return base_->symmetric_inner_product(x, contraction, scale * scalars_.value(0)) +
           0.5 * scale * scalars_.value(1) * contraction.diagonal().sum();
}

void StandardKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                                Point std_weights, bool same, Gradient mean_grad,
                                                Gradient std_grad, Gradient diag_grad) const {
    const double amp = scalars_.value(0);
    base_->contract_spatial_gradients(point, train_x, mean_weights, std_weights, same, mean_grad, std_grad,
                                      diag_grad);
    mean_grad *= amp;
    std_grad *= amp;
    diag_grad *= amp;
}

// --- Factory helpers ---

GPRResult<std::unique_ptr<StandardKernel>> make_rbf_kernel(Parameter scale, Parameter amplitude,
                                                           Parameter noise) {
    BOOST_OUTCOME_TRY(auto base, RBFKernel::create(scale));
    return StandardKernel::create(std::move(base), amplitude, noise);
}

GPRResult<std::unique_ptr<StandardKernel>> make_rbf_ard_kernel(std::vector<Parameter> scales,
                                                               Parameter amplitude, Parameter noise) {
    BOOST_OUTCOME_TRY(auto base, RBFKernel::create(std::move(scales)));
    return StandardKernel::create(std::move(base), amplitude, noise);
}

GPRResult<std::unique_ptr<StandardKernel>> make_matern_kernel(Parameter scale, double nu,
                                                              Parameter amplitude, Parameter noise) {
    BOOST_OUTCOME_TRY(auto base, MaternKernel::create(scale, nu));
    return StandardKernel::create(std::move(base), amplitude, noise);
}

GPRResult<std::unique_ptr<StandardKernel>> make_matern_ard_kernel(std::vector<Parameter> scales,
                                                                  double nu, Parameter amplitude,
                                                                  Parameter noise) {
    BOOST_OUTCOME_TRY(auto base, MaternKernel::create(std::move(scales), nu));
    return StandardKernel::create(std::move(base), amplitude, noise);
}

GPRResult<std::unique_ptr<StandardKernel>> make_rq_kernel(Parameter scale, Parameter alpha,
                                                          Parameter amplitude, Parameter noise) {
    BOOST_OUTCOME_TRY(auto base, RationalQuadraticKernel::create(scale, alpha));
    return StandardKernel::create(std::move(base), amplitude, noise);
}

GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x) {
    if (!x.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingData);
    }
    BOOST_OUTCOME_TRY(kernel.validate_input(x.cols()));
    Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(x.rows(), x.rows());
    kernel.add_symmetric_covariance(x, true, 1.0, lower);
    Matrix full = lower;
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < i; ++j) {
            full(j, i) = lower(i, j);
        }
    }
    return full;
}

GPRResult<Matrix> covariance(const Kernel &kernel, const Matrix &x, const Matrix &y) {
    if (x.cols() != y.cols()) {
        return boost::outcome_v2::failure(GPRError::InvalidPredictionShape);
    }
    if (!x.allFinite() || !y.allFinite()) {
        return boost::outcome_v2::failure(GPRError::NonFiniteTrainingData);
    }
    BOOST_OUTCOME_TRY(kernel.validate_input(x.cols()));
    Matrix out = Matrix::Zero(x.rows(), y.rows());
    kernel.add_cross_covariance(x, y, 1.0, out);
    return out;
}

} // namespace super_gpr
