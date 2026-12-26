#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <super_gpr/acquisition.hpp>
#include <vector>

namespace super_gpr {

enum class AcquisitionKind {
    LogEI,
    LogPI,
    LCB,
    EI,
    PI,
};

enum class IncumbentStrategy {
    NoisyPosteriorMean,
    ObservedMin,
};

struct TrustRegionOptions {
    bool enabled = false;
    double initial_length = 0.8;
    double min_length = 0.015625;
    double max_length = 1.6;
    int success_tolerance = 3;
    int failure_tolerance = 0; // 0 selects max(4, dimensions).
};

struct BayesOptOptions {
    Bounds bounds;
    int initial_points = 0; // 0 selects min(20, max(5, 2 * dimensions)).
    AcquisitionKind acquisition = AcquisitionKind::LogEI;
    IncumbentStrategy incumbent = IncumbentStrategy::NoisyPosteriorMean;
    bool adaptive_kappa = true;
    double kappa = 2.0;
    double xi = 0.0;
    bool normalize_y = true;
    bool standardize_x = true;
    bool adaptive_jitter = true;
    bool use_weak_prior = true;
    bool auto_select_kernel = true;
    int kernel_select_every = 5;
    int gp_optimizer_restarts = 2;
    bool output_warping = true;
    int refit_every = 1;
    double duplicate_tol = 1e-4;
    double gp_time_budget_ms = 500.0;
    double acq_time_budget_ms = 0.0;
    int raw_samples = 512;
    int num_restarts = 16;
    int num_constraints = 0;
    TrustRegionOptions trust_region;
    std::uint64_t random_seed = 0;
    std::shared_ptr<const Kernel> kernel; // Null selects StandardKernel(ARD Matern(2.5)).
};

struct BayesOptResult {
    Vector best_x;
    double best_y = std::numeric_limits<double>::infinity();
    bool best_feasible = true;
    int evaluations = 0;
    int failed_evaluations = 0;
};

struct ObservationEval {
    double y = 0.0;
    Vector constraints; // Feasible when all entries <= 0.
    bool valid = true;
};

// High-level Bayesian optimization controller supporting:
// - LogEI / LogPI / scheduled LCB with noise-safe incumbent selection
// - Two-stage Scrambled Halton screening + [0, 1]^d L-BFGS-B acquisition search
// - Batch suggestions via Kriging Believer (O(n^2) Cholesky append)
// - Black-box inequality constraints (c_j(x) <= 0) via log-feasibility weighting
// - Optional TuRBO-1 anisotropic trust region with true restarts
// - Optional LOO-CV kernel selection (ARD Matern(2.5) vs RQ), GP multi-start, and asinh output warping
class BayesianOptimizer {
public:
    using ObjectiveFn = std::function<double(const Vector &)>;
    using ConstrainedObjectiveFn = std::function<ObservationEval(const Vector &)>;

    static GPRResult<BayesianOptimizer> create(BayesOptOptions options);

    GPRResult<Matrix> suggest(int batch_size = 1);
    GPRResult<void> tell(const Vector &x, double y, const Vector &constraints = {});
    GPRResult<void> tell_batch(const Matrix &x, const Vector &y, const Matrix &constraints = {});
    GPRResult<void> tell_failed(const Vector &x);

    GPRResult<BayesOptResult> optimize(const ObjectiveFn &objective, int max_evaluations,
                                       int batch_size = 1);
    GPRResult<BayesOptResult> optimize_constrained(const ConstrainedObjectiveFn &objective,
                                                   int max_evaluations, int batch_size = 1);

    Eigen::Index dimensions() const { return options_.bounds.lower.size(); }
    Eigen::Index observation_count() const { return static_cast<Eigen::Index>(history_y_.size()); }
    int failed_count() const { return static_cast<int>(failed_x_.size()); }
    bool has_best() const { return has_best_; }
    bool has_feasible() const { return has_feasible_; }
    double best_y() const { return best_y_; }
    const Vector &best_x() const { return best_x_; }
    const Matrix &history_x() const { return history_x_; }
    const std::vector<double> &history_y() const { return history_y_; }
    double trust_region_length() const { return tr_length_; }
    int trust_region_restarts() const { return tr_restart_count_; }
    const GaussianProcessRegressor *model() const { return model_.get(); }
    // Predicts objective on the raw (unwarped) y scale even when output_warping is enabled.
    GPRResult<Prediction> predict_objective(const Matrix &x,
                                            PredictionTarget target = PredictionTarget::Latent) const;

private:
    enum class AutoKernelKind {
        Matern25ARD,
        RationalQuadratic,
    };

    struct OutputWarp {
        double center = 0.0;
        double scale = 1.0;
        bool active = false;

        void fit(const Vector &y);
        Vector forward(const Vector &y) const;
        Prediction inverse(const Prediction &warped) const;
    };

    explicit BayesianOptimizer(BayesOptOptions options);

    Vector trust_region_center() const;
    Bounds active_bounds() const;
    GPRResult<std::unique_ptr<Kernel>> make_kernel(AutoKernelKind kind) const;
    GPRResult<GaussianProcessRegressor> fit_gp(const Matrix &x, const Vector &y, AutoKernelKind kind) const;
    GPRResult<GaussianProcessRegressor> fit_best_objective_gp(const Matrix &x, const Vector &y);
    bool try_append_recent_observations(const Vector &y_vec);
    GPRResult<void> ensure_models_fitted();
    double compute_incumbent(const GaussianProcessRegressor &model) const;
    std::unique_ptr<AcquisitionFunction> make_acquisition(double incumbent, int iteration) const;
    GPRResult<Vector> suggest_one(GaussianProcessRegressor &fantasy_model,
                                  std::vector<GaussianProcessRegressor> &fantasy_constraints,
                                  const Matrix &extra_history, const Bounds &search_bounds, int iteration,
                                  std::uint64_t seed_salt) const;
    void update_best_and_trust_region(const Vector &x, double y, bool feasible);
    void update_trust_region_state(const Vector &x, double y, bool feasible);
    void fill_warmup_point(Eigen::Index observed, int produced, Matrix &result);
    bool is_feasible(const Vector &constraints) const;
    Matrix all_excluded_points(const Matrix &extra) const;

    BayesOptOptions options_;
    int initial_points_ = 0;
    int observations_since_refit_ = 0;
    int observations_since_kernel_select_ = 0;
    AutoKernelKind selected_kernel_ = AutoKernelKind::Matern25ARD;
    OutputWarp warp_;
    std::uint64_t halton_cursor_ = 1;
    std::uint64_t step_counter_ = 0;
    Matrix pending_initial_points_;
    Eigen::Index pending_initial_cursor_ = 0;

    Matrix history_x_;
    std::vector<double> history_y_;
    Matrix history_constraints_;
    std::vector<Vector> failed_x_;

    bool has_best_ = false;
    bool has_feasible_ = false;
    Vector best_x_;
    double best_y_ = std::numeric_limits<double>::infinity();

    // TuRBO-1 trust region state (scoped to the current restart epoch).
    double tr_length_ = 0.8;
    int tr_success_count_ = 0;
    int tr_failure_count_ = 0;
    int tr_failure_tolerance_ = 4;
    bool tr_needs_restart_ = false;
    int tr_restart_count_ = 0;
    Eigen::Index tr_start_idx_ = 0;
    Eigen::Index tr_warmup_end_ = 0;
    bool tr_has_best_ = false;
    bool tr_has_feasible_ = false;
    Vector tr_best_x_;
    double tr_best_y_ = std::numeric_limits<double>::infinity();

    std::unique_ptr<GaussianProcessRegressor> model_;
    std::vector<GaussianProcessRegressor> constraint_models_;
};

} // namespace super_gpr
