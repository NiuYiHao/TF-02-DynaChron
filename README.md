# DynaChron

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]

[![PyPI version][pypi-version]][pypi-link]
[![Conda-Forge][conda-badge]][conda-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

[![GitHub Discussion][github-discussions-badge]][github-discussions-link]

[![Coverage][coverage-badge]][coverage-link]

## 用三条命令生成 NP5 分子轨迹图

在新电脑克隆本仓库，进入仓库目录，执行 `python -m pip install -e ".[np5]"`。在
[configs/np5.yaml](configs/np5.yaml) 填写原始 PNG 目录、配套掩膜目录和候选结构
`md_ca_library.pdb` 的路径。每张原图和掩膜共用原始帧号文件名，如 `00000.png`。

```bash
python scripts/01_preprocess.py --config configs/np5.yaml
python scripts/02_run_analysis.py --config configs/np5.yaml
python scripts/03_plot_figures.py --config configs/np5.yaml
```

1. **裁切影像**。01 以掩膜质心裁切并归一化影像。每帧的原始帧号和 64 ×
   64 像素写入 `data/processed/clean_data.parquet`。
2. **重建轨迹**。02 运行仓库内的匹配、CryoSTAR 优化和 PDB 投影核对。`results/main_metrics.csv`
   的每行记录原始帧号、候选编号、优化前后与 PDB 回投的 CC，以及本次轨迹的相对路径和文件校验值。轨迹、逐帧影像对照和中间结果保存在
   `results/reconstruction/`。
3. **生成 Fig1**。03 按指标表定位轨迹并核对帧号，采用统一视角绘制 RRM1（蓝）和 RRM2（橙）。默认等间隔取五帧，含首末帧，保存为矢量图
   `results/figures/Fig1.pdf`。

NP5 归档配置使用原始帧 0–149、32 个候选构象和 384 个观察方向。第 0 帧先核对 MD 候选 208、48 及其 CC
0.5077、0.5033。配置中的像素尺寸沿用归档值，CryoSTAR 初始设置为每个入选模板组 20 次更新。`figure.frame_ids`
可指定要展示的原始帧号。

### 用仓库自带的小表试运行

在仓库目录执行
`python -m pip install -e ".[pipeline]"`，然后依次运行上述三个脚本，配置换为
`configs/default.yaml`。示例读入 10 行数据，按 `p_value < 0.05`
保留 6 行，生成柱状图。两套配置均可指定各自的 `processed_dir`、`results_dir` 和
`figures_dir` 来分别保存成果。

### 运行前自检

```powershell
python -m pip install -e ".[np5]" pytest ruff
python -m ruff check --fix .
python -m pytest
git status --short
```

`tests/test_np5_run.py`
用两帧合成影像检查候选匹配、构象优化、PDB 回投与矢量图。正式计算使用自己的原始影像、逐帧掩膜和候选库。

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/NiuYiHao/TF-02-DynaChron/actions/workflows/ci.yml/badge.svg
[actions-link]:             https://github.com/NiuYiHao/TF-02-DynaChron/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/DynaChron
[conda-link]:               https://github.com/conda-forge/DynaChron-feedstock
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/NiuYiHao/TF-02-DynaChron/discussions
[pypi-link]:                https://pypi.org/project/DynaChron/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/DynaChron
[pypi-version]:             https://img.shields.io/pypi/v/DynaChron
[rtd-badge]:                https://readthedocs.org/projects/DynaChron/badge/?version=latest
[rtd-link]:                 https://DynaChron.readthedocs.io/en/latest/?badge=latest
[coverage-badge]:           https://codecov.io/github/NiuYiHao/TF-02-DynaChron/branch/main/graph/badge.svg
[coverage-link]:            https://codecov.io/github/NiuYiHao/TF-02-DynaChron

<!-- prettier-ignore-end -->
