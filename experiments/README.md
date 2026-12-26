# 全维 GP 高维预测改进实验

此实验运行本项目的 C++ 全维 GPR，在 80 维 BBOB 困难黑盒基准上评估多起点优化、二次交互核与输出变换的效果，使用训练内交叉验证选择模型。

详见 [FULL_GP_IMPROVEMENT.md](FULL_GP_IMPROVEMENT.md) 与 [FULL_GP_IMPROVEMENT_RESULTS.md](FULL_GP_IMPROVEMENT_RESULTS.md)。

## 构建与复现

```bash
cmake --preset release -DCMAKE_CXX_STANDARD=14 -DSUPER_GPR_BUILD_EXPERIMENTS=ON
cmake --build --preset release --target full_gp_improvement
```
