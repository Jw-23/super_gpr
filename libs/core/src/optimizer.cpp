#include <LBFGSB.h>
#include <boost/outcome/try.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <super_gpr/optimizer.hpp>
#include <vector>

namespace super_gpr {
namespace {
std::vector<Eigen::Index> active_coordinates(const Bounds &bounds) {
    std::vector<Eigen::Index> active;
    for (Eigen::Index axis = 0; axis < bounds.lower.size(); ++axis) {
        if (bounds.lower[axis] != bounds.upper[axis]) {
            active.push_back(axis);
        }
    }
    return active;
}

bool valid_lbfgsb_options(const LBFGSBOptions &options) {
    return options.memory > 0 && options.max_iterations >= 0 && options.max_line_search > 0 &&
           std::isfinite(options.gradient_tolerance) && options.gradient_tolerance >= 0.0 &&
           std::isfinite(options.function_tolerance) && options.function_tolerance >= 0.0;
}

OptimizationStatus classify_status(const OptimizationResult &result, const Bounds &bounds,
                                   const LBFGSBOptions &options, bool line_search_failed) {
    if (line_search_failed) {
        return OptimizationStatus::LineSearchFailure;
    }
    const double projected =
        ((result.x - result.gradient).cwiseMax(bounds.lower).cwiseMin(bounds.upper) - result.x)
            .cwiseAbs()
            .maxCoeff();
    if (projected <= options.gradient_tolerance) {
        return OptimizationStatus::ProjectedGradient;
    }
    if (options.max_iterations > 0 && result.iterations >= options.max_iterations) {
        return OptimizationStatus::IterationLimit;
    }
    return OptimizationStatus::FunctionTolerance;
}
} // namespace

LBFGSBResult minimize_lbfgsb(const Objective &objective, Vector initial, const Bounds &bounds,
                             const LBFGSBOptions &options) {
    if (!detail::valid_optimizer_bounds(bounds, initial.size())) {
        return boost::outcome_v2::failure(OptimizationError::InvalidBounds);
    }
    if (!valid_lbfgsb_options(options)) {
        return boost::outcome_v2::failure(OptimizationError::InvalidOptions);
    }
    initial = initial.cwiseMax(bounds.lower).cwiseMin(bounds.upper);
    const auto invoke = [&](const Vector &point, Vector &gradient) -> ObjectiveResult {
        try {
            return objective(point, gradient);
        } catch (...) {
            return boost::outcome_v2::failure(OptimizationError::CallbackFailed);
        }
    };
    const auto active = active_coordinates(bounds);
    OptimizationResult result;
    result.x = initial;
    result.gradient.resize(initial.size());
    if (active.empty()) {
        BOOST_OUTCOME_TRY(auto value, invoke(result.x, result.gradient));
        result.value = value;
        result.evaluations = 1;
        if (!std::isfinite(result.value) || !result.gradient.allFinite()) {
            return boost::outcome_v2::failure(OptimizationError::NoFiniteObjective);
        }
        return result;
    }
    const auto size = static_cast<Eigen::Index>(active.size());
    Vector reduced(size);
    Vector lower(size);
    Vector upper(size);
    for (Eigen::Index index = 0; index < size; ++index) {
        const auto axis = active[static_cast<std::size_t>(index)];
        reduced[index] = initial[axis];
        lower[index] = bounds.lower[axis];
        upper[index] = bounds.upper[axis];
    }
    Vector point = initial;
    Vector full_gradient(initial.size());
    double best = std::numeric_limits<double>::infinity();
    bool callback_failed = false;
    OptimizationError callback_error = OptimizationError::CallbackFailed;
    auto evaluate = [&](const Vector &x, Vector &gradient) {
        for (Eigen::Index index = 0; index < size; ++index) {
            point[active[static_cast<std::size_t>(index)]] = x[index];
        }
        if (callback_failed) {
            gradient.setZero(size);
            return std::numeric_limits<double>::infinity();
        }
        const auto outcome = invoke(point, full_gradient);
        ++result.evaluations;
        if (!outcome) {
            callback_error = outcome.error();
            callback_failed = true;
            gradient.setZero(size);
            return std::numeric_limits<double>::infinity();
        }
        const double value = outcome.value();
        gradient.resize(size);
        for (Eigen::Index index = 0; index < size; ++index) {
            gradient[index] = full_gradient[active[static_cast<std::size_t>(index)]];
        }
        if (std::isfinite(value) && full_gradient.allFinite() && value < best) {
            best = value;
            result.x = point;
            result.value = value;
            result.gradient = full_gradient;
        }
        return value;
    };
    LBFGSpp::LBFGSBParam<double> parameters;
    parameters.m = options.memory;
    parameters.max_iterations = options.max_iterations;
    parameters.max_linesearch = options.max_line_search;
    parameters.epsilon = options.gradient_tolerance;
    parameters.epsilon_rel = 0.0;
    parameters.past = options.function_tolerance > 0.0 ? 1 : 0;
    parameters.delta = options.function_tolerance;
    double value = 0.0;
    bool line_search_failed = false;
    try {
        LBFGSpp::LBFGSBSolver<double> solver(parameters);
        result.iterations = solver.minimize(evaluate, reduced, value, lower, upper);
    } catch (const std::logic_error &) {
        line_search_failed = true;
    } catch (const std::runtime_error &) {
        line_search_failed = true;
    }
    if (callback_failed) {
        return boost::outcome_v2::failure(callback_error);
    }
    if (!std::isfinite(best)) {
        return boost::outcome_v2::failure(OptimizationError::NoFiniteObjective);
    }
    result.status = classify_status(result, bounds, options, line_search_failed);
    return result;
}

} // namespace super_gpr
