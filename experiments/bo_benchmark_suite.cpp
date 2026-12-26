#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <super_gpr/bayes_opt.hpp>
#include <vector>

namespace {
using namespace super_gpr;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double pi_val() { return std::acos(-1.0); }

// 1. Branin-Hoo (2D): 3 global minima, f* = 0.39788735772973816
double branin_hoo(const Vector &x) {
    const double pi = pi_val();
    const double t = x[1] - (5.1 / (4.0 * pi * pi)) * x[0] * x[0] + (5.0 / pi) * x[0] - 6.0;
    return t * t + 10.0 * (1.0 - 1.0 / (8.0 * pi)) * std::cos(x[0]) + 10.0;
}

// 2. Six-Hump Camel (2D): 2 global minima + 4 local minima, f* = -1.031628453489877
double six_hump_camel(const Vector &x) {
    const double x1 = x[0];
    const double x2 = x[1];
    return (4.0 - 2.1 * x1 * x1 + (x1 * x1 * x1 * x1) / 3.0) * x1 * x1 + x1 * x2 +
           (-4.0 + 4.0 * x2 * x2) * x2 * x2;
}

// 3. Hartmann-6D: 6 local minima, f* = -3.32237
double hartmann6(const Vector &x) {
    static const double alpha[4] = {1.0, 1.2, 3.0, 3.2};
    static const double A[4][6] = {
        {10.0, 3.0, 17.0, 3.5, 1.7, 8.0},
        {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
        {3.0, 3.5, 1.7, 10.0, 17.0, 8.0},
        {17.0, 8.0, 0.05, 10.0, 0.1, 14.0},
    };
    static const double P[4][6] = {
        {0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886},
        {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
        {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650},
        {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381},
    };
    double outer = 0.0;
    for (int i = 0; i < 4; ++i) {
        double inner = 0.0;
        for (int j = 0; j < 6; ++j) {
            const double diff = x[j] - P[i][j];
            inner += A[i][j] * diff * diff;
        }
        outer += alpha[i] * std::exp(-inner);
    }
    return -outer;
}

// 4. Rosenbrock-5D: narrow curved valley, f* = 0
double rosenbrock(const Vector &x) {
    double sum = 0.0;
    for (Eigen::Index i = 0; i + 1 < x.size(); ++i) {
        const double t1 = x[i + 1] - x[i] * x[i];
        const double t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    return sum;
}

// 5. Ackley-10D: flat outer plateau + sharp center funnel + dense local minima, f* = 0
double ackley(const Vector &x) {
    const double d = static_cast<double>(x.size());
    const double sum_sq = x.squaredNorm();
    const double sum_cos = (2.0 * pi_val() * x.array()).cos().sum();
    return -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / d)) - std::exp(sum_cos / d) + 20.0 + std::exp(1.0);
}

// 6. Rastrigin-8D: massively multimodal grid, f* = 0
double rastrigin(const Vector &x) {
    const double d = static_cast<double>(x.size());
    return 10.0 * d + (x.array().square() - 10.0 * (2.0 * pi_val() * x.array()).cos()).sum();
}

// 7. Levy-10D: high-dimensional non-separable multimodal, f* = 0
double levy(const Vector &x) {
    const Eigen::Index d = x.size();
    const double pi = pi_val();
    auto w = [&](Eigen::Index i) { return 1.0 + (x[i] - 1.0) / 4.0; };
    const double w0 = w(0);
    const double wd = w(d - 1);
    double sum = std::pow(std::sin(pi * w0), 2.0);
    for (Eigen::Index i = 0; i + 1 < d; ++i) {
        const double wi = w(i);
        const double s = std::sin(pi * wi + 1.0);
        sum += (wi - 1.0) * (wi - 1.0) * (1.0 + 10.0 * s * s);
    }
    const double sd = std::sin(2.0 * pi * wd);
    return sum + (wd - 1.0) * (wd - 1.0) * (1.0 + sd * sd);
}

// 8. Ill-scaled 4D: huge coordinate range mismatch + scaled output, f* = 0
double ill_scaled_4d(const Vector &x) {
    const double u0 = (x[0] - 3e-3) / 1e-2;
    const double u1 = (x[1] - 4e3) / 1e4;
    const double u2 = (x[2] - 1.5) / 10.0;
    const double u3 = (x[3] - 250.0) / 990.0;
    return 1e3 * (u0 * u0 + 2.0 * u1 * u1 + u2 * u2 + 0.5 * u3 * u3 + 0.1 * std::sin(6.0 * u0));
}

struct Problem {
    std::string name;
    Bounds bounds;
    int budget = 50;
    double optimum = 0.0;
    double noise_std = 0.0;
    std::function<double(const Vector &)> fn;
};

enum class StrategyKernel {
    DefaultMatern25,
    Matern15,
    RationalQuadratic,
};

struct Strategy {
    std::string name;
    AcquisitionKind acq = AcquisitionKind::LogEI;
    IncumbentStrategy inc = IncumbentStrategy::NoisyPosteriorMean;
    bool use_prior = true;
    bool turbo = false;
    int batch_size = 1;
    StrategyKernel kernel = StrategyKernel::DefaultMatern25;
};

std::vector<double> average_ranks(const std::vector<double> &values) {
    const std::size_t n = values.size();
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return values[a] < values[b]; });
    std::vector<double> ranks(n, 0.0);
    std::size_t i = 0;
    while (i < n) {
        std::size_t j = i;
        while (j + 1 < n && values[idx[j + 1]] == values[idx[i]]) {
            ++j;
        }
        const double avg_rank = 0.5 * static_cast<double>(i + j) + 1.0;
        for (std::size_t k = i; k <= j; ++k) {
            ranks[idx[k]] = avg_rank;
        }
        i = j + 1;
    }
    return ranks;
}

double spearman_rho(const std::vector<double> &x, const std::vector<double> &y) {
    if (x.size() < 3 || x.size() != y.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto rx = average_ranks(x);
    const auto ry = average_ranks(y);
    const double n = static_cast<double>(x.size());
    double mx = 0.0;
    double my = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        mx += rx[i];
        my += ry[i];
    }
    mx /= n;
    my /= n;
    double num = 0.0;
    double dx2 = 0.0;
    double dy2 = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double dx = rx[i] - mx;
        const double dy = ry[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    const double denom = std::sqrt(dx2 * dy2);
    return denom > 0.0 ? num / denom : std::numeric_limits<double>::quiet_NaN();
}

double median_value(std::vector<double> vals) {
    if (vals.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(vals.begin(), vals.end());
    const std::size_t mid = vals.size() / 2;
    return vals.size() % 2 == 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
}

struct RunMetrics {
    double regret = 0.0;
    double best_true = 0.0;
    double elapsed_ms = 0.0;
    int bo_steps = 0;
    int beat_med = 0;
    int improvements = 0;
    int pred_down = 0;
    int pred_hits = 0;
    int cov_total = 0;
    int cov_hits = 0;
    double rho = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> true_trace;
};

RunMetrics run_random_trace(const Problem &p, int init_n, std::uint64_t seed) {
    std::mt19937_64 rng(seed + 9001ULL);
    const Eigen::Index d = p.bounds.lower.size();
    RunMetrics m;
    m.true_trace.reserve(static_cast<std::size_t>(p.budget));
    std::vector<double> init_true;
    double best_true = std::numeric_limits<double>::infinity();
    double init_med = 0.0;
    for (int t = 0; t < p.budget; ++t) {
        Vector x(d);
        for (Eigen::Index j = 0; j < d; ++j) {
            std::uniform_real_distribution<double> u(p.bounds.lower[j], p.bounds.upper[j]);
            x[j] = u(rng);
        }
        const double tv = p.fn(x);
        m.true_trace.push_back(tv);
        if (t < init_n) {
            init_true.push_back(tv);
            if (t + 1 == init_n) {
                init_med = median_value(init_true);
            }
        } else {
            ++m.bo_steps;
            if (tv < init_med) {
                ++m.beat_med;
            }
            if (tv < best_true) {
                ++m.improvements;
            }
        }
        best_true = std::min(best_true, tv);
    }
    m.best_true = best_true;
    m.regret = std::max(0.0, best_true - p.optimum);
    return m;
}

std::shared_ptr<const Kernel> build_strategy_kernel(StrategyKernel kind, Eigen::Index dims) {
    const double sqrt_d = std::sqrt(static_cast<double>(std::max<Eigen::Index>(1, dims)));
    const double init_ls = std::max(1.0, sqrt_d);
    const double upper_ls = std::max(20.0, 10.0 * sqrt_d);
    if (kind == StrategyKernel::Matern15) {
        const std::vector<Parameter> scales(static_cast<std::size_t>(dims),
                                            Parameter{init_ls, 0.01, upper_ls});
        return make_matern_ard_kernel(scales, 1.5, {1.0, 1e-3, 1e3}, {0.01, 1e-6, 1.0}).value();
    }
    if (kind == StrategyKernel::RationalQuadratic) {
        return make_rq_kernel({init_ls, 0.01, upper_ls}, {1.0, 0.05, 50.0}, {1.0, 1e-3, 1e3},
                              {0.01, 1e-6, 1.0})
            .value();
    }
    return nullptr;
}

RunMetrics run_bo_trace(const Problem &p, const Strategy &s, int init_n, std::uint64_t seed) {
    std::mt19937_64 rng(seed + 1337ULL);
    std::normal_distribution<double> nd(0.0, p.noise_std);

    BayesOptOptions opts;
    opts.bounds = p.bounds;
    opts.initial_points = init_n;
    opts.acquisition = s.acq;
    opts.incumbent = s.inc;
    opts.use_weak_prior = s.use_prior;
    opts.trust_region.enabled = s.turbo;
    opts.raw_samples = 512;
    opts.num_restarts = 12;
    opts.random_seed = seed;
    opts.gp_time_budget_ms = 500.0;
    opts.kernel = build_strategy_kernel(s.kernel, p.bounds.lower.size());

    auto bo = BayesianOptimizer::create(opts).value();
    RunMetrics m;
    m.true_trace.reserve(static_cast<std::size_t>(p.budget));
    std::vector<double> init_true;
    std::vector<double> pred_mus;
    std::vector<double> realized_true;
    double best_true = std::numeric_limits<double>::infinity();
    double init_med = 0.0;

    const auto t0 = Clock::now();
    int evals = 0;
    while (evals < p.budget) {
        const int batch = std::min(s.batch_size, p.budget - evals);
        const Matrix cand = bo.suggest(batch).value();

        std::vector<bool> has_pred(static_cast<std::size_t>(batch), false);
        std::vector<double> mu_batch(static_cast<std::size_t>(batch), 0.0);
        std::vector<double> std_batch(static_cast<std::size_t>(batch), 0.0);
        double best_mu = std::numeric_limits<double>::infinity();
        if (bo.model() != nullptr && bo.history_x().rows() > 0) {
            const auto p_new = bo.predict_objective(cand, PredictionTarget::Latent);
            const auto p_hist = bo.predict_objective(bo.history_x(), PredictionTarget::Latent);
            if (p_new && p_hist) {
                best_mu = p_hist.value().mean.minCoeff();
                for (int b = 0; b < batch; ++b) {
                    has_pred[static_cast<std::size_t>(b)] = true;
                    mu_batch[static_cast<std::size_t>(b)] = p_new.value().mean[b];
                    std_batch[static_cast<std::size_t>(b)] = p_new.value().standard_deviation[b];
                }
            }
        }

        Vector ys(batch);
        for (int b = 0; b < batch; ++b) {
            const Vector x = cand.row(b).transpose();
            const double tv = p.fn(x);
            ys[b] = p.noise_std > 0.0 ? tv + nd(rng) : tv;
            m.true_trace.push_back(tv);
            if (evals < init_n) {
                init_true.push_back(tv);
                if (evals + 1 == init_n) {
                    init_med = median_value(init_true);
                }
            } else {
                ++m.bo_steps;
                if (tv < init_med) {
                    ++m.beat_med;
                }
                if (tv < best_true) {
                    ++m.improvements;
                }
                if (has_pred[static_cast<std::size_t>(b)]) {
                    const double mu = mu_batch[static_cast<std::size_t>(b)];
                    const double sd = std_batch[static_cast<std::size_t>(b)];
                    pred_mus.push_back(mu);
                    realized_true.push_back(tv);
                    if (std::isfinite(sd) && sd >= 0.0) {
                        ++m.cov_total;
                        if (std::abs(tv - mu) <= 1.96 * sd) {
                            ++m.cov_hits;
                        }
                    }
                    if (mu < best_mu) {
                        ++m.pred_down;
                        if (tv < best_true) {
                            ++m.pred_hits;
                        }
                    }
                }
            }
            best_true = std::min(best_true, tv);
            ++evals;
        }
        (void)bo.tell_batch(cand, ys);
    }
    m.elapsed_ms = ms_since(t0);
    m.best_true = best_true;
    m.regret = std::max(0.0, best_true - p.optimum);
    m.rho = spearman_rho(pred_mus, realized_true);
    return m;
}

std::string format_speedup(const std::vector<RunMetrics> &runs, const std::vector<double> &rand_bests,
                           int budget) {
    int wins = 0;
    double sum_spd = 0.0;
    for (std::size_t s = 0; s < runs.size(); ++s) {
        const auto &tr = runs[s].true_trace;
        int match_t = -1;
        for (int t = 0; t < static_cast<int>(tr.size()); ++t) {
            if (tr[static_cast<std::size_t>(t)] <= rand_bests[s]) {
                match_t = t + 1;
                break;
            }
        }
        if (match_t > 0) {
            ++wins;
            sum_spd += static_cast<double>(budget) / static_cast<double>(match_t);
        }
    }
    std::ostringstream oss;
    if (wins == 0) {
        oss << "<1x(" << wins << "/" << runs.size() << ")";
    } else {
        oss << std::fixed << std::setprecision(1) << (sum_spd / static_cast<double>(runs.size())) << "x("
            << wins << "/" << runs.size() << ")";
    }
    return oss.str();
}

void print_metric_row(const std::string &name, const std::vector<RunMetrics> &runs,
                      const std::vector<double> &rand_bests, int budget, bool show_pred) {
    std::vector<double> regrets;
    double total_ms = 0.0;
    int bo_steps = 0;
    int beat_med = 0;
    int imps = 0;
    int pred_down = 0;
    int pred_hits = 0;
    int cov_total = 0;
    int cov_hits = 0;
    std::vector<double> rhos;
    for (const auto &m : runs) {
        regrets.push_back(m.regret);
        total_ms += m.elapsed_ms;
        bo_steps += m.bo_steps;
        beat_med += m.beat_med;
        imps += m.improvements;
        pred_down += m.pred_down;
        pred_hits += m.pred_hits;
        cov_total += m.cov_total;
        cov_hits += m.cov_hits;
        if (std::isfinite(m.rho)) {
            rhos.push_back(m.rho);
        }
    }
    const double med_reg = median_value(regrets);
    const double beat_pct = bo_steps > 0 ? 100.0 * beat_med / bo_steps : 0.0;
    const double iir_pct = bo_steps > 0 ? 100.0 * imps / bo_steps : 0.0;
    std::string hit_str = "-";
    if (show_pred && pred_down > 0) {
        std::ostringstream hss;
        hss << std::fixed << std::setprecision(0) << (100.0 * pred_hits / pred_down) << "%(" << pred_hits
            << "/" << pred_down << ")";
        hit_str = hss.str();
    }
    std::string cov_str = "-";
    if (show_pred && cov_total > 0) {
        std::ostringstream css;
        css << std::fixed << std::setprecision(0) << (100.0 * cov_hits / cov_total) << "%";
        cov_str = css.str();
    }
    std::string rho_str = "-";
    if (show_pred && !rhos.empty()) {
        double sr = 0.0;
        for (double v : rhos) {
            sr += v;
        }
        std::ostringstream rss;
        rss << std::fixed << std::setprecision(2) << (sr / static_cast<double>(rhos.size()));
        rho_str = rss.str();
    }
    const std::string spd_str = show_pred ? format_speedup(runs, rand_bests, budget) : "1.0x";
    std::cout << "  " << std::left << std::setw(14) << name << std::right << std::fixed
              << std::setprecision(4) << std::setw(10) << med_reg << std::setprecision(1) << std::setw(8)
              << beat_pct << "%" << std::setw(7) << iir_pct << "%" << std::setw(12) << hit_str
              << std::setw(7) << cov_str << std::setw(7) << rho_str << std::setw(12) << spd_str
              << std::setprecision(1) << std::setw(8) << (total_ms / static_cast<double>(runs.size()))
              << '\n';
}

void run_unconstrained_problem(const Problem &p, const std::vector<Strategy> &strategies,
                               const std::vector<std::uint64_t> &seeds) {
    const int d = static_cast<int>(p.bounds.lower.size());
    const int init_n = std::min(20, std::max(5, 2 * d));
    std::cout << std::defaultfloat << "\n=== " << p.name << " (d=" << d << ", budget=" << p.budget
              << ", init=" << init_n << ", noise=" << p.noise_std << ", f*=" << p.optimum << ") ===\n";
    std::cout << "  " << std::left << std::setw(14) << "Strategy" << std::right << std::setw(10)
              << "med_reg" << std::setw(9) << "BeatMed" << std::setw(8) << "IIR" << std::setw(12)
              << "PredHit" << std::setw(7) << "Cov95" << std::setw(7) << "rho" << std::setw(12)
              << "Speedup" << std::setw(8) << "ms" << '\n';

    std::vector<RunMetrics> rand_runs;
    std::vector<double> rand_bests;
    for (const std::uint64_t seed : seeds) {
        auto rm = run_random_trace(p, init_n, seed);
        rand_bests.push_back(rm.best_true);
        rand_runs.push_back(std::move(rm));
    }
    print_metric_row("Random", rand_runs, rand_bests, p.budget, false);

    for (const auto &s : strategies) {
        std::vector<RunMetrics> runs;
        for (const std::uint64_t seed : seeds) {
            runs.push_back(run_bo_trace(p, s, init_n, seed));
        }
        print_metric_row(s.name, runs, rand_bests, p.budget, true);
    }
}

void run_constrained_branin(const std::vector<std::uint64_t> &seeds) {
    // Branin-Hoo on [-5, 10] x [0, 15], constrained to a disk centered at (2.5, 7.5) with radius 3.5.
    // All 3 unconstrained global minima lie outside this feasible disk.
    const Bounds bounds{(Vector(2) << -5.0, 0.0).finished(), (Vector(2) << 10.0, 15.0).finished()};
    std::cout << "\n=== ConstrainedBranin-2D (disk r=3.5 at (2.5,7.5), budget=40) ===\n";
    int feasible_runs = 0;
    double sum_best = 0.0;
    double total_ms = 0.0;
    for (const std::uint64_t seed : seeds) {
        BayesOptOptions opts;
        opts.bounds = bounds;
        opts.initial_points = 8;
        opts.num_constraints = 1;
        opts.acquisition = AcquisitionKind::LogEI;
        opts.raw_samples = 512;
        opts.num_restarts = 12;
        opts.random_seed = seed;
        auto bo = BayesianOptimizer::create(opts).value();
        const auto t0 = Clock::now();
        const auto res = bo.optimize_constrained(
                               [](const Vector &x) {
                                   ObservationEval ev;
                                   ev.y = branin_hoo(x);
                                   const double dx = x[0] - 2.5;
                                   const double dy = x[1] - 7.5;
                                   ev.constraints = Vector::Constant(1, dx * dx + dy * dy - 3.5 * 3.5);
                                   return ev;
                               },
                               40)
                             .value();
        total_ms += ms_since(t0);
        if (res.best_feasible) {
            ++feasible_runs;
            sum_best += res.best_y;
        }
    }
    std::cout << "  ConstrainedLogEI: feasible=" << feasible_runs << "/" << seeds.size()
              << ", mean_best_feasible=" << std::fixed << std::setprecision(4)
              << (feasible_runs > 0 ? sum_best / feasible_runs : std::numeric_limits<double>::infinity())
              << ", mean_time_ms=" << std::setprecision(1)
              << (total_ms / static_cast<double>(seeds.size())) << '\n';
}

} // namespace

int main() {
    try {
        const std::vector<std::uint64_t> seeds = {1, 2, 3, 4, 5};
        const std::vector<Strategy> strategies = {
            {"LegacyEI", AcquisitionKind::EI, IncumbentStrategy::ObservedMin, false, false, 1,
             StrategyKernel::DefaultMatern25},
            {"LogEI+2Stage", AcquisitionKind::LogEI, IncumbentStrategy::NoisyPosteriorMean, true, false, 1,
             StrategyKernel::DefaultMatern25},
            {"LogEI+TuRBO", AcquisitionKind::LogEI, IncumbentStrategy::NoisyPosteriorMean, true, true, 1,
             StrategyKernel::DefaultMatern25},
            {"LogEI+M15", AcquisitionKind::LogEI, IncumbentStrategy::NoisyPosteriorMean, true, false, 1,
             StrategyKernel::Matern15},
            {"LogEI+RQ", AcquisitionKind::LogEI, IncumbentStrategy::NoisyPosteriorMean, true, false, 1,
             StrategyKernel::RationalQuadratic},
            {"LCB-Sched", AcquisitionKind::LCB, IncumbentStrategy::NoisyPosteriorMean, true, false, 1,
             StrategyKernel::DefaultMatern25},
            {"Batch-q4-KB", AcquisitionKind::LogEI, IncumbentStrategy::NoisyPosteriorMean, true, false, 4,
             StrategyKernel::DefaultMatern25},
        };

        std::vector<Problem> problems;
        problems.push_back(
            {"Branin-2D", {(Vector(2) << -5.0, 0.0).finished(), (Vector(2) << 10.0, 15.0).finished()},
             40, 0.39788735772973816, 0.0, branin_hoo});
        problems.push_back(
            {"SixHumpCamel-2D", {(Vector(2) << -3.0, -2.0).finished(), (Vector(2) << 3.0, 2.0).finished()},
             40, -1.031628453489877, 0.0, six_hump_camel});
        problems.push_back(
            {"Hartmann-6D", {Vector::Zero(6), Vector::Ones(6)}, 60, -3.32237, 0.0, hartmann6});
        problems.push_back(
            {"NoisyHartmann-6D", {Vector::Zero(6), Vector::Ones(6)}, 60, -3.32237, 0.2, hartmann6});
        problems.push_back(
            {"Rosenbrock-5D", {Vector::Constant(5, -2.0), Vector::Constant(5, 2.0)}, 60, 0.0, 0.0,
             rosenbrock});
        problems.push_back(
            {"Rastrigin-8D", {Vector::Constant(8, -5.12), Vector::Constant(8, 5.12)}, 70, 0.0, 0.0,
             rastrigin});
        problems.push_back(
            {"Ackley-10D", {Vector::Constant(10, -5.0), Vector::Constant(10, 10.0)}, 80, 0.0, 0.0, ackley});
        problems.push_back(
            {"Levy-10D", {Vector::Constant(10, -10.0), Vector::Constant(10, 10.0)}, 80, 0.0, 0.0, levy});
        problems.push_back(
            {"IllScaled-4D",
             {(Vector(4) << 1e-4, 0.0, -5.0, 10.0).finished(),
              (Vector(4) << 1e-2, 1e4, 5.0, 1000.0).finished()},
             50, -56.3776595175, 0.0, ill_scaled_4d});

        for (const auto &p : problems) {
            run_unconstrained_problem(p, strategies, seeds);
        }
        run_constrained_branin(seeds);
    } catch (...) {
        std::cerr << "bo_benchmark_suite failed with exception\n";
        return 1;
    }
    return 0;
}
