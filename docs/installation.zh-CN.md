[English](installation.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 安装与环境

## 基础环境

```bash
git clone https://github.com/HuangLab-PKU/PRISM-Code
cd PRISM-Code
mamba create -n prism python=3.11 pip
mamba activate prism
python -m pip install -e .
python -c "import prism; print(prism.__file__)"
python -m prism.pipeline --help
```

需要 Python 3.10 或更高版本。确认导入路径对应当前仓库，尤其是同时有多个可编辑安装时。基础安装可运行[原始点表示例](quick-start.zh-CN.md)。

## 按需安装

| 用途 | 命令 |
| --- | --- |
| Spotiflow 检测 | `python -m pip install -e ".[spotiflow]"` |
| 读取 OME-TIFF 或 OME-Zarr | `python -m pip install -e ".[mosaic]"` |
| Cellpose 依赖 | `python -m pip install -e ".[cellpose]"` |
| 测试 | `python -m pip install -e ".[test,mosaic]"`，然后运行 `python -m pytest -q -rs` |

Spotiflow 的 `device: cuda` 指定 GPU，留空时自动选择。传统检测可在 `readout.yaml` 中指定 `gaussian_tophat` 或 `tophat`，切换后要重新检查阈值和检测质量。

### PoSTcode

实验性后端需要对应的 HuangLab 版本。请将下面的路径换成实际目录。不要安装 PyPI 上的同名包。

```bash
python -m pip install -e ".[postcode]"
python -m pip install -e /path/to/SPRINTseq/experiments/src/postcode
python -c "import postcode; print(postcode.__file__)"
```

### StarDist

单独建立兼容 TensorFlow 2.10.1 的环境。使用 OME 时一并安装 `mosaic`。

```bash
mamba create -n prism-stardist python=3.10 pip
mamba activate prism-stardist
python -m pip install "numpy<2" -e ".[stardist-tf,mosaic]"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Windows 原生 GPU 环境要核对 CUDA 11.2 和 cuDNN 8.1。拼接与 MATLAB 后端属于上游 `spatial_img_core`。可通过[项目首页](../README.zh-CN.md)联系作者。

## 排错

- 找不到模块时确认当前解释器与 `python -m pip show prism` 指向同一环境。修改依赖或打包选项后重新安装。
- Windows 报 `GetModuleFileNameEx` 时，用 `python -c "import threadpoolctl as t; print(t.__version__, t.__file__)"` 检查用户目录是否覆盖了环境内版本。先确保依赖装在当前环境，再尝试 `python -s -m prism.pipeline --config run.yaml`。本次 Windows 回归验证使用了环境内的 3.8.0。
- 运行和分割命令见[分阶段使用](detailed-usage.zh-CN.md)。卸载可用 `python -m pip uninstall prism`。
