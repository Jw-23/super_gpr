#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <super_gpr/bayes_opt.hpp>
#include <unordered_map>
#include <vector>

namespace {
using namespace super_gpr;

bool parse_acquisition(const std::string &name, AcquisitionKind &out) {
    static const std::unordered_map<std::string, AcquisitionKind> kAcq = {
        {"logei", AcquisitionKind::LogEI}, {"logpi", AcquisitionKind::LogPI}, {"lcb", AcquisitionKind::LCB},
        {"ei", AcquisitionKind::EI},       {"pi", AcquisitionKind::PI},
    };
    const auto it = kAcq.find(name);
    if (it == kAcq.end()) {
        return false;
    }
    out = it->second;
    return true;
}

bool parse_incumbent(const std::string &name, IncumbentStrategy &out) {
    if (name == "mean") {
        out = IncumbentStrategy::NoisyPosteriorMean;
        return true;
    }
    if (name == "obs") {
        out = IncumbentStrategy::ObservedMin;
        return true;
    }
    return false;
}

bool parse_args(const std::vector<std::string> &args, BayesOptOptions &opts, int &dims, double &lower,
                double &upper) {
    using Handler = std::function<bool(const std::string &)>;
    const std::unordered_map<std::string, Handler> handlers = {
        {"--dims", [&](const std::string &v) { dims = std::stoi(v); return true; }},
        {"--lower", [&](const std::string &v) { lower = std::stod(v); return true; }},
        {"--upper", [&](const std::string &v) { upper = std::stod(v); return true; }},
        {"--initial", [&](const std::string &v) { opts.initial_points = std::stoi(v); return true; }},
        {"--acq", [&](const std::string &v) { return parse_acquisition(v, opts.acquisition); }},
        {"--incumbent", [&](const std::string &v) { return parse_incumbent(v, opts.incumbent); }},
        {"--turbo", [&](const std::string &v) { opts.trust_region.enabled = (std::stoi(v) != 0); return true; }},
        {"--weak-prior", [&](const std::string &v) { opts.use_weak_prior = (std::stoi(v) != 0); return true; }},
        {"--auto-kernel", [&](const std::string &v) { opts.auto_select_kernel = (std::stoi(v) != 0); return true; }},
        {"--kernel-every", [&](const std::string &v) { opts.kernel_select_every = std::stoi(v); return true; }},
        {"--gp-restarts", [&](const std::string &v) { opts.gp_optimizer_restarts = std::stoi(v); return true; }},
        {"--output-warp", [&](const std::string &v) { opts.output_warping = (std::stoi(v) != 0); return true; }},
        {"--raw-samples", [&](const std::string &v) { opts.raw_samples = std::stoi(v); return true; }},
        {"--restarts", [&](const std::string &v) { opts.num_restarts = std::stoi(v); return true; }},
        {"--refit-every", [&](const std::string &v) { opts.refit_every = std::stoi(v); return true; }},
        {"--gp-budget-ms", [&](const std::string &v) { opts.gp_time_budget_ms = std::stod(v); return true; }},
        {"--acq-budget-ms", [&](const std::string &v) { opts.acq_time_budget_ms = std::stod(v); return true; }},
        {"--seed", [&](const std::string &v) { opts.random_seed = std::stoull(v); return true; }},
    };

    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto it = handlers.find(args[i]);
        if (it == handlers.end() || i + 1 >= args.size()) {
            std::cerr << "Invalid or incomplete flag: " << args[i] << '\n';
            return false;
        }
        if (!it->second(args[++i])) {
            std::cerr << "Invalid value for flag: " << args[i - 1] << '\n';
            return false;
        }
    }
    return dims > 0 && upper > lower;
}

void write_line(const std::string &text) { std::cout << text << '\n' << std::flush; }

void handle_suggest(BayesianOptimizer &bo, std::istringstream &iss) {
    int batch = 1;
    iss >> batch;
    auto sug = bo.suggest(batch);
    if (!sug) {
        write_line("ERR suggest_failed");
        return;
    }
    const Matrix &mat = sug.value();
    std::cout << "OK " << mat.rows() << ' ' << mat.cols() << '\n';
    for (Eigen::Index r = 0; r < mat.rows(); ++r) {
        for (Eigen::Index c = 0; c < mat.cols(); ++c) {
            if (c > 0) {
                std::cout << ' ';
            }
            std::cout << mat(r, c);
        }
        std::cout << '\n';
    }
    std::cout << std::flush;
}

void handle_tell(BayesianOptimizer &bo, int dims, std::istringstream &iss) {
    double y = 0.0;
    iss >> y;
    Vector x(dims);
    for (int j = 0; j < dims; ++j) {
        iss >> x[j];
    }
    if (!iss) {
        write_line("ERR parse_tell");
        return;
    }
    write_line(bo.tell(x, y) ? "OK" : "ERR tell_failed");
}

void handle_fail(BayesianOptimizer &bo, int dims, std::istringstream &iss) {
    Vector x(dims);
    for (int j = 0; j < dims; ++j) {
        iss >> x[j];
    }
    if (!iss) {
        write_line("ERR parse_fail");
        return;
    }
    write_line(bo.tell_failed(x) ? "OK" : "ERR fail_failed");
}

void handle_suggest_meta(BayesianOptimizer &bo) {
    auto sug = bo.suggest(1);
    if (!sug) {
        write_line("ERR suggest_failed");
        return;
    }
    const Matrix &mat = sug.value();
    int has_pred = 0;
    double pred_mu = 0.0;
    double pred_std = 0.0;
    double best_mu = 0.0;
    if (bo.model() != nullptr && bo.history_x().rows() > 0) {
        const auto p_new = bo.predict_objective(mat, PredictionTarget::Latent);
        const auto p_hist = bo.predict_objective(bo.history_x(), PredictionTarget::Latent);
        if (p_new && p_hist) {
            has_pred = 1;
            pred_mu = p_new.value().mean[0];
            pred_std = p_new.value().standard_deviation[0];
            best_mu = p_hist.value().mean.minCoeff();
        }
    }
    std::cout << "OK " << mat.rows() << ' ' << mat.cols() << ' ' << has_pred << ' ' << pred_mu << ' '
              << pred_std << ' ' << best_mu << '\n';
    for (Eigen::Index c = 0; c < mat.cols(); ++c) {
        if (c > 0) {
            std::cout << ' ';
        }
        std::cout << mat(0, c);
    }
    std::cout << '\n' << std::flush;
}

bool dispatch_command(BayesianOptimizer &bo, int dims, const std::string &line) {
    if (line.empty()) {
        return true;
    }
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "SUGGEST") {
        handle_suggest(bo, iss);
    } else if (cmd == "SUGGEST_META") {
        handle_suggest_meta(bo);
    } else if (cmd == "TELL") {
        handle_tell(bo, dims, iss);
    } else if (cmd == "FAIL") {
        handle_fail(bo, dims, iss);
    } else if (cmd == "QUIT") {
        write_line("BYE");
        return false;
    } else {
        write_line("ERR unknown_cmd");
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::vector<std::string> args;
        args.reserve(static_cast<std::size_t>(argc > 1 ? argc - 1 : 0));
        for (int i = 1; i < argc; ++i) {
            args.emplace_back(argv[i]); // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        }
        BayesOptOptions opts;
        int dims = 0;
        double lower = -1.0;
        double upper = 1.0;
        if (!parse_args(args, opts, dims, lower, upper)) {
            std::cerr << "Usage: bo_stdio_runner --dims D [--lower -1] [--upper 1] [--initial N] "
                         "[--acq logei|logpi|lcb|ei|pi] [--incumbent mean|obs] [--turbo 0|1] "
                         "[--weak-prior 0|1] [--raw-samples N] [--restarts N] [--refit-every N] "
                         "[--gp-budget-ms MS] [--acq-budget-ms MS] [--seed S]\n";
            return 1;
        }
        opts.bounds = {Vector::Constant(dims, lower), Vector::Constant(dims, upper)};
        auto bo_res = BayesianOptimizer::create(opts);
        if (!bo_res) {
            std::cerr << "Failed to create BayesianOptimizer\n";
            return 2;
        }
        BayesianOptimizer bo = std::move(bo_res.value());
        std::cout << std::setprecision(17);
        std::string line;
        while (std::getline(std::cin, line) && dispatch_command(bo, dims, line)) {
        }
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << "bo_stdio_runner error: " << ex.what() << '\n';
        return 3;
    }
}
