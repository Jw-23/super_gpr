# super_gpr

精简的 C++14 单输出高斯过程回归（GPR）与贝叶斯优化（BO）库。
使用非模板运行时多态 `Kernel` 接口（批量计算，乘积核会使用矩阵工作区）、LAPACKE Cholesky 分解、
解析 LML 梯度和内置 L-BFGS-B 超参数优化，提供预测均值、标准差、完整协方差、
解析输入导数、两阶段采集优化及支持约束 / TuRBO-1 信任域的 `BayesianOptimizer`。

## 构建与验证

需要 CMake 3.24+、Ninja、Git 和支持 C++14 的编译器。
Eigen 3.4、Boost.Outcome（Boost 1.83 或更新版本）、LAPACKE/LAPACK 与 LBFGS++ 为必要依赖。
LBFGS++ 的头文件和许可证已内置于 `third_party/lbfgspp`，构建时无需下载。
Debian 和 Ubuntu 可安装 `liblapacke-dev` 与 `libopenblas-dev`，再用 `-DBLA_VENDOR=OpenBLAS` 指定 OpenBLAS 后端。

```bash
cmake --preset debug -DCMAKE_CXX_STANDARD=14
cmake --build --preset debug
ctest --preset debug
./build/debug/bin/super_gpr
```

作为子项目使用：

```cmake
add_subdirectory(super_gpr)
target_link_libraries(your_application PRIVATE super_gpr::super_gpr)
```

拟合、预测、LML 与采集优化通过 Boost.Outcome v2 的 `GPRResult<T>` 返回结果，
独立的 `minimize_lbfgsb()` 返回 `LBFGSBResult`。

## 快速拟合

`x` 每行一个样本，每列一个特征，`y` 每个样本一个标量。以下函数可直接用于 50–70 维连续输入。

```cpp
#include <super_gpr/gpr.hpp>

using namespace super_gpr;

GPRResult<Prediction> regress(const Matrix &x, const Vector &y, const Matrix &query) {
    BOOST_OUTCOME_TRY(auto gp, fit_gpr(x, y));
    return gp.predict(query, PredictionTarget::Latent);
}
```

`fit_gpr` 标准化输入和输出，使用 Matérn 5/2 ARD 核、自动抖动和默认 500 ms 调参预算。
每个长度尺度从 `sqrt(特征数)` 开始，以初值为中心设置对数参数高斯先验。预测自动还原输出尺度。
需要自定义核、训练噪声或预算时，使用下面的显式构造方式。

- `predict(x)` 默认返回观测均值与标准差，包含核的观测噪声。`PredictionTarget::Latent` 预测潜在函数。
- `Covariance::Full` 额外返回完整协方差。原有布尔参数重载仍可使用。
- **行为变更**：首次拟合成功前，`predict()` 返回 `GPRError::NotFitted`。使用 `is_fitted()` 检查状态。先验预测请改用 `predict_prior(x)`，它在当前核的坐标系中计算，不做输入或输出变换。
- 构造时禁止传入 `nullptr`，空的智能指针会抛出 `std::invalid_argument`。
- 使用 `sample_noise` 时，方差以模型输出为单位。两参数 `append_observation` 缺少新样本方差，会返回 `InvalidSampleNoiseSize`。请补齐方差向量后重新构造并拟合。

## 自定义示例

```cpp
#include <super_gpr/acquisition.hpp>

using namespace super_gpr;

Matrix x(5, 1); // Rows are samples, columns are features.
x << -2.0, -1.0, 0.0, 1.0, 2.0;
Vector y = (x.col(0).array() - 0.3).square();

auto kernel = make_rbf_kernel(RBFOptions{}
                                  .length_scale(Parameter::range(0.8, 0.1, 10.0))
                                  .amplitude(Parameter::range(1.0, 1e-3, 1e3))
                                  .noise(Parameter::range(0.01, 1e-6, 1.0)))
                  .value();
GPROptions options;
options.normalize_y = true;
options.optimizer_restarts = 2;
GaussianProcessRegressor gp(std::move(kernel), options);
gp.fit(x, y).value();

auto prediction = gp.predict(x, PredictionTarget::Observation, Covariance::Full).value();

Bounds bounds{Vector::Constant(1, -2.0), Vector::Constant(1, 2.0)};
auto next = optimize_acquisition(gp, LogEI(y.minCoeff()), bounds).value();
```

## 核组合与错误处理

可直接组合配置对象。以下示例只在 Matérn 项上保留观测噪声，避免叠加两个默认噪声项。

```cpp
GPRResult<Prediction> regress_custom(const Matrix &x, const Vector &y, const Matrix &query) {
    auto kernel = 2.0 * RBFOptions{}.no_noise() + MaternOptions{}.nu(1.5);
    GPROptions options;
    options.standardize_x = true;
    options.normalize_y = true;
    BOOST_OUTCOME_TRY(auto gp, fit_gpr(x, y, std::move(kernel), options));
    return gp.predict(query);
}
```

传入核时，拟合使用显式的 `GPROptions` 或该结构的默认值，不自动设置 ARD 和先验。
组合得到的 `KernelSpec` 可复制，复制时克隆核树，移动时转移所有权。构造错误由
`build()` 或 `fit_gpr()` 返回。失败时用 `error_message(result.error())` 获取说明。
自定义核只需实现参数管理、输入验证、标量值和导数等纯虚函数，批量接口默认逐点计算。
内部虚函数表有变更，升级后请重新编译依赖该库的代码。

## 内置 Kernel

| Kernel / 工厂 | 说明 |
| --- | --- |
| `RBFKernel` / `make_rbf_kernel(RBFOptions)` | 平稳、无限可微，支持各向同性（`.length_scale`）与 ARD（`.length_scales`） |
| `MaternKernel` / `make_matern_kernel(MaternOptions)` | 支持 `.nu(0.5 / 1.5 / 2.5 / infinity)`（默认 `2.5`），支持 ARD |
| `RationalQuadraticKernel` / `make_rq_kernel(RQOptions)` | 多尺度 RBF 混合（`.length_scale`、`.alpha`） |
| `StandardKernel` | 零临时缓冲复合核：`amplitude * base(x, y) + noise` |
| `ScaledKernel` | 正标量数乘核：`scale * base(x, y)`（无额外超参） |
| `SumKernel` / `operator+` | 核加法：`left + right`（零临时缓冲，保半正定） |
| `DifferenceKernel` / `operator-` | 核减法：`left - right`（零临时缓冲；**不保证半正定**，非正定时 `fit()`/`predict()` 返回错误） |
| `ProductKernel` / `operator*` | 核乘法（Hadamard 积）：`left * right`（保半正定） |

推荐使用链式 `RBFOptions` / `MaternOptions` / `RQOptions`（支持 `.amplitude(...)`、`.noise(...)`、`.no_noise()`，C++14 原生零警告），旧的位置参数重载与 `make_*_ard_kernel` 仍保持兼容。
`Parameter::range(value, lower, upper)` 使用原始物理量，默认 `{1.0, 1e-5, 1e5}`；固定参数使用 `Parameter::fixed_value(v)`。
`theta()`、`bounds()`、`set_theta()` 和 `gradient()` 使用对数超参数坐标；
`StandardKernel::theta()` 顺序为 `[log_amplitude (若自由), ...base_theta, log_noise (若自由)]`；
二元复合核（`SumKernel` / `DifferenceKernel` / `ProductKernel`）顺序为 `[...left_theta, ...right_theta]`。
运算符 `*k1 + *k2`、`*k1 - *k2`、`*k1 * *k2`、`scale * *k`（`scale > 0`）会克隆操作数并返回 `GPRResult<std::unique_ptr<Kernel>>`。
可继承 `Kernel` 虚基类扩展自定义核函数。

## GPR 选项（`GPROptions`）

| 选项 | 默认值 | 语义 |
| --- | --- | --- |
| `alpha` | `1e-10` | 训练协方差对角线抖动 |
| `sample_noise` | 空 | 逐观测噪声方差（非空时替代 `alpha`） |
| `normalize_y` | `false` | 输出去均值并按总体标准差归一化 |
| `standardize_x` | `false` | 输入按列标准化 |
| `optimize` | `true` | 使用 L-BFGS-B 最大化 LML / MAP |
| `time_budget_ms` | `500.0` | 超参数调优时间预算（毫秒） |
| `adaptive_jitter` | `false` | Cholesky 失败时按阶梯自动添加 jitter |
| `optimizer_restarts` | `0` | 初值之外的额外随机重启次数 |
| `random_seed` | `0` | 重启随机种子 |
| `optimizer` | `LBFGSBOptions{}` | L-BFGS-B 参数 |
| `prior` | 空 | 对数超参数的可选 Gaussian 先验 |

## 采集函数与贝叶斯优化

- 采集函数：`LogEI`、`LogPI`、`EI`、`PI`、`LCB`（支持 `LCB::scheduled`）。
- 采集优化：`optimize_acquisition` 提供显式起点多启动与两阶段（Scrambled Halton 筛选 → Top-K → `[0, 1]^d` L-BFGS-B）两个重载。
- `BayesianOptimizer`（`super_gpr/bayes_opt.hpp`）：默认 `StandardKernel(ARD Matern(2.5))` 与 `sqrt(d)` 弱先验，
  并默认启用闭式 LOO-CV 自动核选择（`ARD Matern(2.5)` vs `RationalQuadratic`）、GP 多起点优化（`gp_optimizer_restarts = 2`）
  与可逆 `asinh` 输出变换（`output_warping = true`，通过 `predict_objective()` 返回原始尺度预测）；
  冷启动与重启采用分层 Latin Hypercube 采样，支持 `LogEI`/`LogPI`/`LCB`、Kriging Believer 批量推荐（`O(n^2)` 增量 Cholesky）、
  黑盒不等式约束（`c_j(x) <= 0`）与 TuRBO-1 各向异性信任域重启。

## scikit-learn 对照与基准

```bash
cmake --preset debug -DSUPER_GPR_PYTHON_REFERENCE_TESTS=ON \
  -DPython3_EXECUTABLE="$PWD/build/reference-env/bin/python"
cmake --build --preset debug
ctest --preset debug

cmake --preset release -DCMAKE_CXX_STANDARD=14
cmake --build --preset release
ctest --preset release
./build/release/bin/super_gpr_benchmarks --benchmark_min_time=0.1s
# 固定超参数拟合、128 个查询点的预测、似然梯度。参数依次为训练样本数、特征数。
OPENBLAS_NUM_THREADS=1 ./build/release/bin/super_gpr_benchmarks --benchmark_filter=ard_matern25 \
  --benchmark_repetitions=5 --benchmark_out=build/candidate.json --benchmark_out_format=json
# 用相同配置在基准版本保存 build/baseline.json 后，比较耗时中位数，默认允许 5% 波动。
python3 benchmarks/compare.py build/baseline.json build/candidate.json
cmake --build --preset release --target gpr_quality
OPENBLAS_NUM_THREADS=1 ./build/release/bin/gpr_quality > build/quality.csv
```

参考实现：[scikit-learn Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html)。


`gpr_quality` 在 50、60、70 维的稠密和稀疏合成函数上，对每个组合使用三个随机种子、
128 个训练点和 256 个独立测试点。比较各向同性、ARD、ARD 热启动和 ARD 加 asinh 变换。
为便于比较收敛结果，关闭时间限制。热启动先拟合前 120 个样本，计时只包含随后 128 个样本的重新拟合。
输出包括原尺度 RMSE、95% 预测区间覆盖率、拟合毫秒数和收敛标志。这些指标只评估回归，不代表贝叶斯优化效果。
