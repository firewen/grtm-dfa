# GRTM-DFA 论文配套软件

本包整理了论文所用的纯 GRTM CPU 实现，用于固体水平层状介质的 Rayleigh/Love 频散、面波模态权重、体波积分及扩散场 HVSR 计算。

## 配套论文与软件版本

**GRTM-DFA: Stable Full-Wavefield Forward Modeling of Microtremor H/V Spectral Ratios for Thick Soft Sediments and Low-Velocity Zones**

Jian Wen, Yang Yu, Zhengbo Li, Xiaofei Chen

[GRTM-DFA v1.0](https://github.com/firewen/grtm-dfa/releases/tag/v1.0) 保留了 2026 年 10 月 20 日的论文数值实现。源码及其 SHA-256 见 `PROVENANCE.json`。可从发布页下载源码包，也可以用 Git 获取论文对应版本。

```sh
git clone --branch v1.0 --depth 1 https://github.com/firewen/grtm-dfa.git
cd grtm-dfa
```

## 安装与运行

需要 Python 3.9+；编译需要支持 OpenMP 的 GNU Fortran。基础运行、证据校验与收敛控制仅使用 Python 标准库。

在解压后的目录中执行：

```text
python grtm.py verify
python grtm.py build
python grtm.py run --model M1 --index 0 --output runs/m1-first
python grtm.py converge --model M1 --index 0 --output runs/m1-converged
```

- `verify`：校验包内文件指纹，并从保存的数值轨迹重新核验全部 500 点的节点、阻尼、非嵌套判据与 H/V 合成。
- `build`：编译完整场与体波两个入口；可用 `--compiler` 指定 gfortran 路径。编译参数不含本机专用的 `-march=native`。
- `run`：采用对应频点的参考 N/eta 执行一次新计算，并输出与归档结果的差异；单次运行不等同于重新通过收敛验证。
- `converge`：先算面波，再从 8000 节点开始加倍，进行连续两次通过检查、非嵌套检查及阻尼递减检查。通过状态写入 `convergence.json`。

模型为 M1–M5，索引为 0–99。频率来自原始双精度网格，不重新用四舍五入值构造。输出目录必须为新目录。完整场默认每波型 1000 模态；这不是任意模型的全根完备性保证。高频困难点可能需要数千万积分节点。

`models/*/layers.csv` 的列依次为厚度 m、Vp m/s、Vs m/s、密度 kg/m³；最后一层是半空间，厚度取 0。Fortran 输入格式使用层顶深度 km、密度 g/cm³、Vs km/s、Vp km/s，不要直接混用两个格式。

## 自定义模型

自定义模型参考 `models/custom_example.json`，包含 `name` 和 SI 单位的 `layers`。

```text
python grtm.py run --model-file models/custom_example.json --frequency 1 --nodes 32000 --eta 1e-6 --output runs/custom-fixed
python grtm.py converge --model-file models/custom_example.json --frequency 1 --output runs/custom-converged
```

自定义频率的固定预算计算必须显式给出节点与阻尼；新模型仍需另行检查模态完整性及物理正确性。

## 结果与文章的关系

`reference/accepted.csv` 是论文新版纯 GRTM 的五模型 500 点接受结果。`surface_*`、`body_*`、`total_*` 分别表示面波、体波及总场；水平分量使用单水平约定。本文双水平谱比为 `HV = sqrt(2*(Hpsv+Hsh)/Vpsv)`，水平 RMS 定义为 `HV_RMS = HV/sqrt(2)`。

体波节点历史来自已完成桥接验证的原档案，使用新版面波重新检验总场。不能把归档轨迹说成本次新跑的结果，也不能把内部收敛判据解释为独立真误差界。包内保留数值源码原始字节，重新编写了去除本机绝对路径的构建与运行入口。

可选绘图：

```text
python -m pip install -r requirements-plot.txt
python plot_reference.py --output runs/reference.png
```

详见 [英文主说明](README.md)、[数值约定](docs/NUMERICS.md)、[复现范围](docs/REPRODUCIBILITY.md) 和 [实际验证记录](VALIDATION.md)。
