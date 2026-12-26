#pragma once

#include <boost/outcome/std_result.hpp>
#include <functional>
#include <limits>
#include <super_gpr/types.hpp>

namespace super_gpr {

namespace detail {
inline bool valid_optimizer_bounds(const Bounds &bounds, Eigen::Index size) {
    const double infinity = std::numeric_limits<double>::infinity();
    return bounds.lower.size() == size && bounds.upper.size() == size &&
           (bounds.lower.array() <= bounds.upper.array()).all() &&
           (bounds.lower.array() < infinity).all() && (bounds.upper.array() > -infinity).all();
}
} // namespace detail

struct LBFGSBOptions {
    int memory = 10;
    int max_iterations = 1000;
    int max_line_search = 40;
    double gradient_tolerance = 1e-5;
    double function_tolerance = 2.220446049250313e-9;
};

enum class OptimizationStatus { ProjectedGradient, FunctionTolerance, IterationLimit, LineSearchFailure };

struct OptimizationResult {
    Vector x;
    double value = 0.0;
    Vector gradient;
    int iterations = 0;
    int evaluations = 0;
    OptimizationStatus status = OptimizationStatus::ProjectedGradient;

    bool converged() const {
        return status == OptimizationStatus::ProjectedGradient ||
               status == OptimizationStatus::FunctionTolerance;
    }
};

enum class OptimizationError { InvalidBounds, InvalidOptions, NoFiniteObjective, CallbackFailed };
using LBFGSBResult = boost::outcome_v2::std_checked<OptimizationResult, OptimizationError>;

// Minimize f(x). The callback must write df/dx into gradient.
using ObjectiveResult = boost::outcome_v2::std_checked<double, OptimizationError>;
using Objective = std::function<ObjectiveResult(const Vector &, Vector &)>;
LBFGSBResult minimize_lbfgsb(const Objective &objective, Vector initial, const Bounds &bounds,
                             const LBFGSBOptions &options = {});

} // namespace super_gpr
