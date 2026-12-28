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
    Vector base_mean = Vector::Zero(mean_grad.size());
    Vector base_std = Vector::Zero(std_grad.size());
    Vector base_diag = Vector::Zero(diag_grad.size());
    base_->contract_spatial_gradients(point, train_x, mean_weights, std_weights, same, base_mean, base_std,
                                      base_diag);
    mean_grad += amp * base_mean;
    std_grad += amp * base_std;
    diag_grad += amp * base_diag;
}

namespace {

Vector join_theta(const Vector &left, const Vector &right) {
    Vector out(left.size() + right.size());
    out.head(left.size()) = left;
    out.tail(right.size()) = right;
    return out;
}

Bounds join_bounds(const Bounds &left, const Bounds &right) {
    Bounds out{Vector(left.lower.size() + right.lower.size()),
               Vector(left.upper.size() + right.upper.size())};
    out.lower.head(left.lower.size()) = left.lower;
    out.lower.tail(right.lower.size()) = right.lower;
    out.upper.head(left.upper.size()) = left.upper;
    out.upper.tail(right.upper.size()) = right.upper;
    return out;
}

GPRResult<void> set_pair_theta(Kernel &left, Kernel &right, Point log_theta) {
    const Eigen::Index left_n = left.parameter_count();
    const Eigen::Index right_n = right.parameter_count();
    if (log_theta.size() != left_n + right_n) {
        return boost::outcome_v2::failure(GPRError::InvalidThetaSize);
    }
    if (!log_theta.allFinite()) {
        return boost::outcome_v2::failure(GPRError::InvalidTheta);
    }
    if (left_n > 0) {
        BOOST_OUTCOME_TRY(left.set_theta(log_theta.head(left_n)));
    }
    if (right_n > 0) {
        BOOST_OUTCOME_TRY(right.set_theta(log_theta.tail(right_n)));
    }
    return boost::outcome_v2::success();
}

GPRResult<void> validate_pair_input(const Kernel &left, const Kernel &right, Eigen::Index dimensions) {
    BOOST_OUTCOME_TRY(left.validate_input(dimensions));
    return right.validate_input(dimensions);
}

void linear_gradient(const Kernel &left, const Kernel &right, double right_sign, Point x, Point y, bool same,
                     Gradient out) {
    const Eigen::Index left_n = left.parameter_count();
    const Eigen::Index right_n = right.parameter_count();
    if (left_n > 0) {
        left.gradient(x, y, same, out.head(left_n));
    }
    if (right_n > 0) {
        Vector rg(right_n);
        right.gradient(x, y, same, rg);
        out.tail(right_n) = right_sign * rg;
    }
}

void linear_input_gradient(const Kernel &left, const Kernel &right, double right_sign, Point x, Point y,
                           Gradient out) {
    left.input_gradient(x, y, out);
    Vector rg(x.size());
    right.input_gradient(x, y, rg);
    out += right_sign * rg;
}

void linear_diagonal_gradient(const Kernel &left, const Kernel &right, double right_sign, Point x,
                              Gradient out) {
    left.diagonal_gradient(x, out);
    Vector rg(x.size());
    right.diagonal_gradient(x, rg);
    out += right_sign * rg;
}

void linear_contract_spatial(const Kernel &left, const Kernel &right, double right_sign, Point point,
                             const MatrixView &train_x, Point mean_weights, Point std_weights, bool same,
                             Gradient mean_grad, Gradient std_grad, Gradient diag_grad) {
    const Eigen::Index dims = point.size();
    Vector lm = Vector::Zero(dims);
    Vector ls = Vector::Zero(dims);
    Vector ld = Vector::Zero(dims);
    left.contract_spatial_gradients(point, train_x, mean_weights, std_weights, same, lm, ls, ld);
    Vector rm = Vector::Zero(dims);
    Vector rs = Vector::Zero(dims);
    Vector rd = Vector::Zero(dims);
    right.contract_spatial_gradients(point, train_x, mean_weights, std_weights, same, rm, rs, rd);
    mean_grad += lm + right_sign * rm;
    std_grad += ls + right_sign * rs;
    diag_grad += ld + right_sign * rd;
}

void write_hadamard_lower(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b, Eigen::MatrixXd &out) {
    const Eigen::Index n = a.rows();
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = j; i < n; ++i) {
            out(i, j) = a(i, j) * b(i, j);
        }
    }
}

void zero_lower(Eigen::MatrixXd &mat) {
    const Eigen::Index n = mat.rows();
    for (Eigen::Index j = 0; j < n; ++j) {
        mat.col(j).tail(n - j).setZero();
    }
}

// Re-entrant, thread-local pool for square n x n (n >= 64) scratch buffers.
// Avoids repeated mmap/munmap page faults across L-BFGS-B iterations inside ProductKernel.
class ScratchMatrix {
public:
    ScratchMatrix(Eigen::Index rows, Eigen::Index cols) : poolable_(rows == cols && rows >= 64) {
        if (poolable_) {
            auto &free_list = pool();
            if (!free_list.empty()) {
                mat_ = std::move(free_list.back());
                free_list.pop_back();
            }
        }
        if (mat_.rows() != rows || mat_.cols() != cols) {
            mat_.resize(rows, cols);
        }
    }
    ScratchMatrix(const ScratchMatrix &) = delete;
    ScratchMatrix &operator=(const ScratchMatrix &) = delete;
    ScratchMatrix(ScratchMatrix &&) = delete;
    ScratchMatrix &operator=(ScratchMatrix &&) = delete;
    ~ScratchMatrix() {
        if (!poolable_) {
            return;
        }
        auto &free_list = pool();
        if (mat_.size() > 0 && free_list.size() < 8) {
            free_list.push_back(std::move(mat_));
        }
    }
    Eigen::MatrixXd &get() { return mat_; }

private:
    static std::vector<Eigen::MatrixXd> &pool() {
        thread_local std::vector<Eigen::MatrixXd> matrices;
        return matrices;
    }
    Eigen::MatrixXd mat_;
    bool poolable_ = false;
};

} // namespace

// --- ScaledKernel ---

GPRResult<std::unique_ptr<ScaledKernel>> ScaledKernel::create(std::unique_ptr<Kernel> base, double scale) {
    if (base == nullptr || !std::isfinite(scale) || scale <= 0.0) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    return std::unique_ptr<ScaledKernel>(new ScaledKernel(std::move(base), scale));
}

std::unique_ptr<Kernel> ScaledKernel::clone() const {
    return std::unique_ptr<Kernel>(new ScaledKernel(base_->clone(), scale_));
}

double ScaledKernel::value(Point x, Point y, bool same) const {
    return scale_ * base_->value(x, y, same);
}

void ScaledKernel::gradient(Point x, Point y, bool same, Gradient out) const {
    if (out.size() == 0) {
        return;
    }
    base_->gradient(x, y, same, out);
    out *= scale_;
}

void ScaledKernel::input_gradient(Point x, Point y, Gradient out) const {
    base_->input_gradient(x, y, out);
    out *= scale_;
}

void ScaledKernel::diagonal_gradient(Point x, Gradient out) const {
    base_->diagonal_gradient(x, out);
    out *= scale_;
}

void ScaledKernel::add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                            Eigen::MatrixXd &lower) const {
    base_->add_symmetric_covariance(x, same_diagonal, scale * scale_, lower);
}

void ScaledKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                        Matrix &out) const {
    base_->add_cross_covariance(x, y, scale * scale_, out);
}

void ScaledKernel::add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const {
    base_->add_diagonal(x, same, scale * scale_, out);
}

void ScaledKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                            Gradient out) const {
    base_->contract(x, contraction, scale * scale_, out);
}

double ScaledKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                             double scale) const {
    return base_->symmetric_inner_product(x, contraction, scale * scale_);
}

void ScaledKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                              Point std_weights, bool same, Gradient mean_grad,
                                              Gradient std_grad, Gradient diag_grad) const {
    const Eigen::Index dims = point.size();
    Vector bm = Vector::Zero(dims);
    Vector bs = Vector::Zero(dims);
    Vector bd = Vector::Zero(dims);
    base_->contract_spatial_gradients(point, train_x, mean_weights, std_weights, same, bm, bs, bd);
    mean_grad += scale_ * bm;
    std_grad += scale_ * bs;
    diag_grad += scale_ * bd;
}

// --- SumKernel ---

GPRResult<std::unique_ptr<SumKernel>> SumKernel::create(std::unique_ptr<Kernel> left,
                                                        std::unique_ptr<Kernel> right) {
    if (left == nullptr || right == nullptr) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    return std::unique_ptr<SumKernel>(new SumKernel(std::move(left), std::move(right)));
}

std::unique_ptr<Kernel> SumKernel::clone() const {
    return std::unique_ptr<Kernel>(new SumKernel(left_->clone(), right_->clone()));
}

Eigen::Index SumKernel::parameter_count() const {
    return left_->parameter_count() + right_->parameter_count();
}

Vector SumKernel::theta() const { return join_theta(left_->theta(), right_->theta()); }
Bounds SumKernel::bounds() const { return join_bounds(left_->bounds(), right_->bounds()); }
GPRResult<void> SumKernel::set_theta(Point log_theta) { return set_pair_theta(*left_, *right_, log_theta); }
GPRResult<void> SumKernel::validate_input(Eigen::Index dimensions) const {
    return validate_pair_input(*left_, *right_, dimensions);
}

double SumKernel::value(Point x, Point y, bool same) const {
    return left_->value(x, y, same) + right_->value(x, y, same);
}

void SumKernel::gradient(Point x, Point y, bool same, Gradient out) const {
    linear_gradient(*left_, *right_, 1.0, x, y, same, out);
}

void SumKernel::input_gradient(Point x, Point y, Gradient out) const {
    linear_input_gradient(*left_, *right_, 1.0, x, y, out);
}

void SumKernel::diagonal_gradient(Point x, Gradient out) const {
    linear_diagonal_gradient(*left_, *right_, 1.0, x, out);
}

void SumKernel::add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                         Eigen::MatrixXd &lower) const {
    left_->add_symmetric_covariance(x, same_diagonal, scale, lower);
    right_->add_symmetric_covariance(x, same_diagonal, scale, lower);
}

void SumKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                     Matrix &out) const {
    left_->add_cross_covariance(x, y, scale, out);
    right_->add_cross_covariance(x, y, scale, out);
}

void SumKernel::add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const {
    left_->add_diagonal(x, same, scale, out);
    right_->add_diagonal(x, same, scale, out);
}

void SumKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                         Gradient out) const {
    const Eigen::Index left_n = left_->parameter_count();
    const Eigen::Index right_n = right_->parameter_count();
    if (left_n > 0) {
        left_->contract(x, contraction, scale, out.head(left_n));
    }
    if (right_n > 0) {
        right_->contract(x, contraction, scale, out.tail(right_n));
    }
}

double SumKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                          double scale) const {
    return left_->symmetric_inner_product(x, contraction, scale) +
           right_->symmetric_inner_product(x, contraction, scale);
}

void SumKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                           Point std_weights, bool same, Gradient mean_grad,
                                           Gradient std_grad, Gradient diag_grad) const {
    linear_contract_spatial(*left_, *right_, 1.0, point, train_x, mean_weights, std_weights, same, mean_grad,
                            std_grad, diag_grad);
}

// --- DifferenceKernel ---

GPRResult<std::unique_ptr<DifferenceKernel>> DifferenceKernel::create(std::unique_ptr<Kernel> left,
                                                                      std::unique_ptr<Kernel> right) {
    if (left == nullptr || right == nullptr) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    return std::unique_ptr<DifferenceKernel>(new DifferenceKernel(std::move(left), std::move(right)));
}

std::unique_ptr<Kernel> DifferenceKernel::clone() const {
    return std::unique_ptr<Kernel>(new DifferenceKernel(left_->clone(), right_->clone()));
}

Eigen::Index DifferenceKernel::parameter_count() const {
    return left_->parameter_count() + right_->parameter_count();
}

Vector DifferenceKernel::theta() const { return join_theta(left_->theta(), right_->theta()); }
Bounds DifferenceKernel::bounds() const { return join_bounds(left_->bounds(), right_->bounds()); }
GPRResult<void> DifferenceKernel::set_theta(Point log_theta) {
    return set_pair_theta(*left_, *right_, log_theta);
}
GPRResult<void> DifferenceKernel::validate_input(Eigen::Index dimensions) const {
    return validate_pair_input(*left_, *right_, dimensions);
}

double DifferenceKernel::value(Point x, Point y, bool same) const {
    return left_->value(x, y, same) - right_->value(x, y, same);
}

void DifferenceKernel::gradient(Point x, Point y, bool same, Gradient out) const {
    linear_gradient(*left_, *right_, -1.0, x, y, same, out);
}

void DifferenceKernel::input_gradient(Point x, Point y, Gradient out) const {
    linear_input_gradient(*left_, *right_, -1.0, x, y, out);
}

void DifferenceKernel::diagonal_gradient(Point x, Gradient out) const {
    linear_diagonal_gradient(*left_, *right_, -1.0, x, out);
}

void DifferenceKernel::add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                                Eigen::MatrixXd &lower) const {
    left_->add_symmetric_covariance(x, same_diagonal, scale, lower);
    right_->add_symmetric_covariance(x, same_diagonal, -scale, lower);
}

void DifferenceKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                            Matrix &out) const {
    left_->add_cross_covariance(x, y, scale, out);
    right_->add_cross_covariance(x, y, -scale, out);
}

void DifferenceKernel::add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const {
    left_->add_diagonal(x, same, scale, out);
    right_->add_diagonal(x, same, -scale, out);
}

void DifferenceKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                                Gradient out) const {
    const Eigen::Index left_n = left_->parameter_count();
    const Eigen::Index right_n = right_->parameter_count();
    if (left_n > 0) {
        left_->contract(x, contraction, scale, out.head(left_n));
    }
    if (right_n > 0) {
        right_->contract(x, contraction, -scale, out.tail(right_n));
    }
}

double DifferenceKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                                 double scale) const {
    return left_->symmetric_inner_product(x, contraction, scale) +
           right_->symmetric_inner_product(x, contraction, -scale);
}

void DifferenceKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                                  Point std_weights, bool same, Gradient mean_grad,
                                                  Gradient std_grad, Gradient diag_grad) const {
    linear_contract_spatial(*left_, *right_, -1.0, point, train_x, mean_weights, std_weights, same, mean_grad,
                            std_grad, diag_grad);
}

// --- ProductKernel ---

GPRResult<std::unique_ptr<ProductKernel>> ProductKernel::create(std::unique_ptr<Kernel> left,
                                                                std::unique_ptr<Kernel> right) {
    if (left == nullptr || right == nullptr) {
        return boost::outcome_v2::failure(GPRError::InvalidKernelParameters);
    }
    return std::unique_ptr<ProductKernel>(new ProductKernel(std::move(left), std::move(right)));
}

std::unique_ptr<Kernel> ProductKernel::clone() const {
    return std::unique_ptr<Kernel>(new ProductKernel(left_->clone(), right_->clone()));
}

Eigen::Index ProductKernel::parameter_count() const {
    return left_->parameter_count() + right_->parameter_count();
}

Vector ProductKernel::theta() const { return join_theta(left_->theta(), right_->theta()); }
Bounds ProductKernel::bounds() const { return join_bounds(left_->bounds(), right_->bounds()); }
GPRResult<void> ProductKernel::set_theta(Point log_theta) {
    return set_pair_theta(*left_, *right_, log_theta);
}
GPRResult<void> ProductKernel::validate_input(Eigen::Index dimensions) const {
    return validate_pair_input(*left_, *right_, dimensions);
}

double ProductKernel::value(Point x, Point y, bool same) const {
    return left_->value(x, y, same) * right_->value(x, y, same);
}

void ProductKernel::gradient(Point x, Point y, bool same, Gradient out) const {
    const Eigen::Index left_n = left_->parameter_count();
    const Eigen::Index right_n = right_->parameter_count();
    if (left_n > 0) {
        const double kr = right_->value(x, y, same);
        Vector lg(left_n);
        left_->gradient(x, y, same, lg);
        out.head(left_n) = kr * lg;
    }
    if (right_n > 0) {
        const double kl = left_->value(x, y, same);
        Vector rg(right_n);
        right_->gradient(x, y, same, rg);
        out.tail(right_n) = kl * rg;
    }
}

void ProductKernel::input_gradient(Point x, Point y, Gradient out) const {
    const double kl = left_->value(x, y, false);
    const double kr = right_->value(x, y, false);
    Vector lg(x.size());
    Vector rg(x.size());
    left_->input_gradient(x, y, lg);
    right_->input_gradient(x, y, rg);
    out = kr * lg + kl * rg;
}

void ProductKernel::diagonal_gradient(Point x, Gradient out) const {
    const double kl = left_->value(x, x, true);
    const double kr = right_->value(x, x, true);
    Vector lg(x.size());
    Vector rg(x.size());
    left_->diagonal_gradient(x, lg);
    right_->diagonal_gradient(x, rg);
    out = kr * lg + kl * rg;
}

void ProductKernel::add_symmetric_covariance(const MatrixView &x, bool same_diagonal, double scale,
                                             Eigen::MatrixXd &lower) const {
    const Eigen::Index n = x.rows();
    ScratchMatrix left_buf(n, n);
    ScratchMatrix right_buf(n, n);
    Eigen::MatrixXd &k_left = left_buf.get();
    Eigen::MatrixXd &k_right = right_buf.get();
    zero_lower(k_left);
    zero_lower(k_right);
    left_->add_symmetric_covariance(x, same_diagonal, 1.0, k_left);
    right_->add_symmetric_covariance(x, same_diagonal, 1.0, k_right);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = j; i < n; ++i) {
            lower(i, j) += scale * k_left(i, j) * k_right(i, j);
        }
    }
}

void ProductKernel::add_cross_covariance(const MatrixView &x, const MatrixView &y, double scale,
                                         Matrix &out) const {
    Matrix k_left = Matrix::Zero(x.rows(), y.rows());
    Matrix k_right = Matrix::Zero(x.rows(), y.rows());
    left_->add_cross_covariance(x, y, 1.0, k_left);
    right_->add_cross_covariance(x, y, 1.0, k_right);
    out.array() += scale * k_left.array() * k_right.array();
}

void ProductKernel::add_diagonal(const MatrixView &x, bool same, double scale, Vector &out) const {
    Vector d_left = Vector::Zero(x.rows());
    Vector d_right = Vector::Zero(x.rows());
    left_->add_diagonal(x, same, 1.0, d_left);
    right_->add_diagonal(x, same, 1.0, d_right);
    out.array() += scale * d_left.array() * d_right.array();
}

void ProductKernel::contract(const MatrixView &x, const Eigen::MatrixXd &contraction, double scale,
                             Gradient out) const {
    const Eigen::Index n = x.rows();
    const Eigen::Index left_n = left_->parameter_count();
    const Eigen::Index right_n = right_->parameter_count();
    if (left_n == 0 && right_n == 0) {
        return;
    }
    ScratchMatrix other_buf(n, n);
    ScratchMatrix weighted_buf(n, n);
    Eigen::MatrixXd &k_other = other_buf.get();
    Eigen::MatrixXd &weighted = weighted_buf.get();
    if (left_n > 0) {
        zero_lower(k_other);
        right_->add_symmetric_covariance(x, true, 1.0, k_other);
        write_hadamard_lower(contraction, k_other, weighted);
        left_->contract(x, weighted, scale, out.head(left_n));
    }
    if (right_n > 0) {
        zero_lower(k_other);
        left_->add_symmetric_covariance(x, true, 1.0, k_other);
        write_hadamard_lower(contraction, k_other, weighted);
        right_->contract(x, weighted, scale, out.tail(right_n));
    }
}

double ProductKernel::symmetric_inner_product(const MatrixView &x, const Eigen::MatrixXd &contraction,
                                              double scale) const {
    const Eigen::Index n = x.rows();
    ScratchMatrix right_buf(n, n);
    ScratchMatrix weighted_buf(n, n);
    Eigen::MatrixXd &k_right = right_buf.get();
    Eigen::MatrixXd &weighted = weighted_buf.get();
    zero_lower(k_right);
    right_->add_symmetric_covariance(x, true, 1.0, k_right);
    write_hadamard_lower(contraction, k_right, weighted);
    return left_->symmetric_inner_product(x, weighted, scale);
}

void ProductKernel::contract_spatial_gradients(Point point, const MatrixView &train_x, Point mean_weights,
                                               Point std_weights, bool same, Gradient mean_grad,
                                               Gradient std_grad, Gradient diag_grad) const {
    const Eigen::Index dims = point.size();
    const Eigen::Index n = train_x.rows();
    Matrix point_row = point.transpose();
    Matrix k_left_row = Matrix::Zero(1, n);
    Matrix k_right_row = Matrix::Zero(1, n);
    left_->add_cross_covariance(point_row, train_x, 1.0, k_left_row);
    right_->add_cross_covariance(point_row, train_x, 1.0, k_right_row);
    const Vector k_left = k_left_row.row(0).transpose();
    const Vector k_right = k_right_row.row(0).transpose();

    const Vector left_mw = (mean_weights.array() * k_right.array()).matrix();
    const Vector left_sw = (std_weights.array() * k_right.array()).matrix();
    Vector lm = Vector::Zero(dims);
    Vector ls = Vector::Zero(dims);
    Vector ld = Vector::Zero(dims);
    left_->contract_spatial_gradients(point, train_x, left_mw, left_sw, same, lm, ls, ld);

    const Vector right_mw = (mean_weights.array() * k_left.array()).matrix();
    const Vector right_sw = (std_weights.array() * k_left.array()).matrix();
    Vector rm = Vector::Zero(dims);
    Vector rs = Vector::Zero(dims);
    Vector rd = Vector::Zero(dims);
    right_->contract_spatial_gradients(point, train_x, right_mw, right_sw, same, rm, rs, rd);

    const double diag_l = left_->value(point, point, same);
    const double diag_r = right_->value(point, point, same);
    mean_grad += lm + rm;
    std_grad += ls + rs;
    diag_grad += diag_r * ld + diag_l * rd;
}

// --- Operators ---

GPRResult<std::unique_ptr<Kernel>> operator+(const Kernel &left, const Kernel &right) {
    BOOST_OUTCOME_TRY(auto k, SumKernel::create(left.clone(), right.clone()));
    return std::unique_ptr<Kernel>(std::move(k));
}

GPRResult<std::unique_ptr<Kernel>> operator-(const Kernel &left, const Kernel &right) {
    BOOST_OUTCOME_TRY(auto k, DifferenceKernel::create(left.clone(), right.clone()));
    return std::unique_ptr<Kernel>(std::move(k));
}

GPRResult<std::unique_ptr<Kernel>> operator*(const Kernel &left, const Kernel &right) {
    BOOST_OUTCOME_TRY(auto k, ProductKernel::create(left.clone(), right.clone()));
    return std::unique_ptr<Kernel>(std::move(k));
}

GPRResult<std::unique_ptr<Kernel>> operator*(double scale, const Kernel &kernel) {
    BOOST_OUTCOME_TRY(auto k, ScaledKernel::create(kernel.clone(), scale));
    return std::unique_ptr<Kernel>(std::move(k));
}

GPRResult<std::unique_ptr<Kernel>> operator*(const Kernel &kernel, double scale) {
    return scale * kernel;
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

GPRResult<std::unique_ptr<StandardKernel>> make_rbf_kernel(const RBFOptions &options) {
    BOOST_OUTCOME_TRY(auto base, RBFKernel::create(options.length_scales()));
    return StandardKernel::create(std::move(base), options.amplitude(), options.noise());
}

GPRResult<std::unique_ptr<StandardKernel>> make_matern_kernel(const MaternOptions &options) {
    BOOST_OUTCOME_TRY(auto base, MaternKernel::create(options.length_scales(), options.nu()));
    return StandardKernel::create(std::move(base), options.amplitude(), options.noise());
}

GPRResult<std::unique_ptr<StandardKernel>> make_rq_kernel(const RQOptions &options) {
    BOOST_OUTCOME_TRY(auto base, RationalQuadraticKernel::create(options.length_scale(), options.alpha()));
    return StandardKernel::create(std::move(base), options.amplitude(), options.noise());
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
