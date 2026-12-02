# 电子结构程序的 harness 优化框架（里程碑 → Stage 1 → Stage 2）

入口：`python run.py pipeline <命令>`（代码在 `harness_engineering/optimize/`，计划在 `harness/optimize/plan.json`）。所有效率数据都在新进程中测量，OpenMP/BLAS 固定为 1 线程；准确性始终走未修改的单次生成验收门槛（`generate single`，31 例），容差不放宽。

## 里程碑

| 里程碑 | 判定（只看归档证据，按**当前**容差重新核对每个用例的全部指标） |
|---|---|
| M1 | harness **生成**的程序（`mode=generated`）在全部 30 个小分子用例（15 分子 × exact/DF）上通过 |
| M2 | 同一个程序（按源码 sha256 对应）在中等体系 water8/cc-pVTZ（DF）上通过 |
| S1 | Stage 1（算法级）比较完成，且边界检查通过 |
| S2 | Stage 2（算子级）至少 3 轮被接受，每轮都通过边界检查，并且至少有一轮集成了算子 |

`pipeline milestones` 扫描 `outputs/` 和 `runs/` 下所有运行，结果写入 `runs/optimize/milestones.json`。

## 两个阶段的严格边界（2026-11-25 起，由代码强制）

| | 算法级（只能在 Stage 1） | 算子级（只能在 Stage 2） |
|---|---|---|
| 定义 | 改变数学过程本身：计算复杂度（标度）、SCF 轨迹（初猜、收敛加速、迭代次数）、算子被调用的次数、数值精度模型 | 同一个数学运算，输入、输出和复杂度都不变，只改变执行方式：融合、内存布局或分块、BLAS 调用、缓存、内存释放 |
| 本项目中的例子 | 用占据轨道构造 K、SAD 初猜（整块或原子块）、ADIIS、去掉最终重建、FP32/FP64 混合精度 | J/K 融合为一遍扫描 B、SAD 原子交换改为 GEMM |
| 强制方式 | 所有算法变体必须是**同一个模板**按开关渲染出来的结果，逐字节比对（`boundary.json`）。因此各变体的算子代码完全相同，只有 5 个开关不同：`K_ALGO`、`GUESS`、`ACCEL`、`FINAL_REBUILD`、`PRECISION` | 1. 第 0 轮必须与 S1 胜者逐字节相同；<br>2. 每个被替换的算子都要有快照基准，而且对比对象就是上一轮的程序，容差为 FP64 舍入（atol 1e-10，FP32 算子为 rtol 1e-5）；<br>3. 31 个用例的 SCF 循环数全部不变，最终能量变化 ≤ 1e-10 Eh；<br>4. Fock 构建次数不变。<br>任何一条不满足，这一轮都判为"非算子级"，S2 不成立 |

harness 生成的原始程序 A0 和模板不是同一份代码，所以它在 Stage 1 里只作为**实现参照**（`implementation_reference`），只测量、不参与选胜者。它的算法在模板里对应 R0。

## Stage 1：算法比较

变体定义在 `harness/optimize/variants/stage1_variants.json`。源码由 `make_variants.py` 渲染生成；`pipeline stage1` 会先重新渲染并逐字节比对，不一致就拒绝运行。

规则：单线程，只用 NumPy/SciPy（有 AST 导入守卫），不用 GPU、线程或进程；与 M1/M2 相同的验收门槛。效率取 `solve()` 的墙钟时间，取多次中的最好值，不含读入问题的时间。

## Stage 2：算子优化循环

1. `pipeline e2e`：完整验收，并在 water8 和 water-ccpvdz 上做计时和内存 profile，得到各子块的调用次数、自身时间、占比和额外内存。从第 1 轮起，同时运行边界检查。
2. `pipeline snapshot`：用上一轮的程序记录算子在多个分子、SCF 早中晚期的输入和输出。DF 张量只记引用，不复制。
3. `pipeline bench`：在所有快照上分别运行原实现和新实现，要求输出在容差内一致，并比较单线程耗时和内存。有规范自由度的输出（例如 SAD 因子 F）只比较与规范无关的部分（D = 2FFᵀ）。
4. 集成新算子，再跑 `pipeline e2e --integrated ... --bench ...`。自动脚本 `harness/optimize/stage2/run_stage2.sh` 只在基准通过且加速 ≥ 1.02 倍时才集成。

## 来源说明

本机和集群上都没有模型 API 密钥。M1/M2 程序是 harness 生成的（gpt-6-astra，run `single_gpt6astra_20261123_02`）。Stage 1 模板和 Stage 2 算子实现由 Claude（claude-opus-5-5）在交互会话中作为生成器编写，走相同的 AST 守卫和验收门槛，并在记录中标注来源。

## 结果（严格边界，2026-11-25，集群 AMD EPYC 9A75，单线程）

原始报告和 JSON 在 `docs/optimize_results_strict_20261125/`。

测量环境：候选程序用集群本地盘上的 `/usr/bin/python3`（numpy 1.26.4、scipy 1.16.2），原因是当天 NFS 退化，详见文末。所有变体和所有轮次都用同一个解释器。今天同一程序的重复计时差别约 1%。验收门槛中的密度容差为 1e-8。

### 里程碑：M1、M2、S1、S2 全部达成（`stage2/milestones_after_stage2.json`）

| 里程碑 | 证据 |
|---|---|
| M1 | 生成程序 30/30，最大 abs dE 1.5e-12 Eh，最大密度误差 7.6e-10 |
| M2 | 同一程序在 water8 上：E = -608.4431073780 Eh，abs dE 6.8e-13，密度误差 8.6e-11 |
| S1 | 边界检查通过：8 个算法变体全部等于模板渲染结果（模板 sha256 d8c0a0a4…）；9 个程序全部 31/31 |
| S2 | 3 轮全部 31/31；第 0 轮与 S1 胜者逐字节相同；第 1、2 轮都通过算子级检查 |

### Stage 1（water8，`solve` 单线程，3 次中的最好值）

| 变体 | 角色 | 相对 R0 改变的开关 | 秒 | 相对 R0 | SCF 循环 | Fock 构建 | 工作集 MB |
|---|---|---|---:|---:|---:|---:|---:|
| A0-generated | 实现参照 | 与 R0 算法相同，但代码是生成的 | 54.27 | 0.99x | 22 | 24 | 217 |
| R0-densK | 算法 | 基线：由密度构造 K，core 初猜，DIIS，有最终重建，FP64 | 53.94 | 1.00x | 22 | 24 | 396 |
| R1-occK | 算法 | K 改用占据轨道构造 | 6.30 | 8.57x | 22 | 24 | 92 |
| R2-occK-SADfull | 算法 | R1 + 整块 SAD | 7.52 | 7.18x | 18 | 21 | 96 |
| R3-occK-SADblock | 算法 | R1 + 原子块 SAD | 6.28 | 8.59x | 18 | 21 | 96 |
| R4 | 算法 | R3 + ADIIS | 6.00 | 9.00x | 17 | 20 | 96 |
| R5 | 算法 | R3 + 不做最终重建 | 6.05 | 8.92x | 18 | 20 | 92 |
| R6 | 算法 | R3 + 混合精度 | 5.33 | 10.11x | 18 | 21 | 558 |
| **R7** | 算法（胜者） | R3 + 不做最终重建 + 混合精度 | **5.08** | **10.62x** | 18 | 20 | 558 |

结论：
- A0 与 R0 的耗时只差 0.6%，说明生成程序和模板在实现上没有实质差别，下面的加速都来自算法本身。
- 用占据轨道构造 K 贡献约 8.6 倍。
- 原子块 SAD 和整块 SAD 结果相同，但开销小得多：整块 SAD 让程序变慢，原子块 SAD 只与 R1 持平（每轮 Fock 少 3 次，但 SAD 本身要 0.77 s）。
- 去掉最终重建，以及混合精度（20 次构建中有 8 次用 FP32），分别再省约 4% 和 15%。混合精度的代价是工作集多出约 0.46 GB，即 FP32 的 B 副本。

### Stage 2（从 R7 出发，water8，`solve` 单线程）

| 轮 | 程序 | 改动的算子 | 快照基准 | 秒 | 相对上一轮 | 算子级检查 | 首要子块 |
|---|---|---|---|---:|---:|---|---|
| 0 | v0 = R7 | — | — | 5.11 | — | 与 S1 胜者相同 | `exchange_occupied` 60%，`coulomb` 12% |
| 1 | v1 | `jk_occupied`、`jk_occupied32`：J/K 融合为一遍扫描 B | FP64 31/31，1.08 倍；FP32 6/6，1.10 倍 | 4.85 | 1.05x | 通过 | `jk_occupied` 69%，SAD 16% |
| 2 | v2 | `_sad_atomic_blocks`：原子交换改为 GEMM | 5/5，1.06 倍 | 4.79 | 1.01x | 通过 | `jk_occupied` 70% |

所有轮次在 31 个用例上的 SCF 循环数和最终能量都与上一轮一致，Fock 构建次数都是 20 次。所以 Stage 2 的加速完全来自算子层面，算法没有变化。从 R0 到 v2 共约 11.3 倍，其中算法级 10.6 倍，算子级 1.07 倍。

### 已知限制与下一步

- **算子级空间已经很小：** FP64 的 J/K 已接近单核 FLOP 上限。在旧环境（numpy 2.5.4）里测过的 dsyrk、批量 GEMM、GEMV 电荷，加速都在 1.02 倍以内或更慢。继续提速只能回到算法层，例如定域占据轨道加筛选、二阶收敛等。
- **Stage 1 没有做全组合：** 没有测试 R7 + ADIIS 的组合。ADIIS 在 R3 上少 1 个循环、快约 4%，有可能产生比 R7 更快的变体。要补测，只需在模板里加一个变体。
- **只验证了 water8：** 更大的体系受稠密 `df_factors` 接口的内存限制，详见 README_GENERATION_zh.md。

### 2026-11-25 集群 NFS 退化的处理

集群的 `/home/tione/notebook` 是 NFS 挂载。当天 stat 一次约 25 ms，读一个小文件约 1 s，从 NFS 上的 conda 环境 import numpy/scipy 需要几分钟，进程长时间处于 D 状态。我做了三处处理：
1. 候选程序和 profiler 改用本地盘的 `/usr/bin/python3`。
2. 运行目录放到本地盘 `/tmp/zdr-esm-opt-20261125/`，NFS 上的 `runs/optimize/stage1` 和 `stage2` 是指向它的符号链接；参考解仍从 NFS 只读读取。
3. 并发验收改成多个独立进程。原来多个线程在同一个控制器进程里同时调用 OpenBLAS，出现过 futex 死锁。

注意：本地盘 `/tmp` 不是持久存储，结果摘要已拷回 `docs/optimize_results_strict_20261125/`。

## 已作废的旧结果

- **2026-11-24 的非严格版本**（A0–A5、v0–v3）：当时的 A0→A1 混入了实现差异；Stage 2 里还包含两项算法级改动（混合精度、去掉最终重建）。这些结果归档在 `docs/optimize_results_20261124/`、`harness/optimize/archive_nonstrict_20261124/` 和集群 `runs/optimize/archive_nonstrict_20261124/`，不再作为证据。
- **密度容差：** 2026-11-25 由 1e-6 收紧为 1e-8。旧任务 `rhf.json`、`holdout_rhf_v1.json` 和 `harness/tasks/gpu_rhf_*.json` 保持 1e-6，因为它们绑定了历史实验的身份。
- **工作集峰值：** 早期 `traced_peak_bytes` 的读数偏低，已修正为使用 solve 自身的峰值。
