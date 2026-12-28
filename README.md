# super_gpr

精简的 C++14 单输出高斯过程回归（GPR）与贝叶斯优化（BO）库。
使用非模板运行时多态 `Kernel` 接口（零 `n × n` 临时矩阵批处理）、LAPACKE Cholesky 分解、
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

## 示例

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

auto prediction = gp.predict(x, true).value();

Bounds bounds{Vector::Constant(1, -2.0), Vector::Constant(1, 2.0)};
auto next = optimize_acquisition(gp, LogEI(y.minCoeff()), bounds).value();
```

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
```

参考实现：[scikit-learn Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html)。
