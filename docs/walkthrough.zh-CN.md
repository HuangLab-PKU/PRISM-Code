[English](walkthrough.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# PRISM30 从拼接图到手圈结果

完成[安装](installation.zh-CN.md)后，在仓库根目录操作。使用全新的 `practice` 目录。示例数据为合成图像，检查软件操作是否连通，无需模型权重或外部数据。

## 1. 生成输入

```bash
python -m examples.prism30_stitched practice
```

[生成器](../examples/prism30_stitched.py)准备两个独立的运行目录。IMAGE 包含四个点信号通道、DAPI 和 `expected.csv` 中的 3,000 个已知坐标。DEMO 提供 6,000 个原始点。图像配置记录绝对目录，移动后请重新生成。

## 2. 读出、分类和检查

```bash
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --stage readout
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --stage calling --audit
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --resume
```

`practice/IMAGE_processed/readout/position.csv` 应有 3,000 个检测点，`mapping_suggested.csv` 应有 3,000 行建议记录。恢复时应跳过四个已通过的阶段。打开[15 张质控图](qc.zh-CN.md)，先检查原始点云和两层密度图。

## 3. 在浏览器中画门

```bash
python -m prism.gating --config practice/image.yaml serve --port 8765
```

打开 http://127.0.0.1:8765/ ，点击 **Start blank** 清空自动建议，再选择 **Layer 1**、**Density**、**PR1 PRISM_01**、**Polygon**。圈住三角形最上方孤立的一团，不碰下一排。按 **Close polygon**，本示例应选中 98 个点。分别用 **Download gates**、**Apply and download results** 下载并另存为 `practice/manual.json`、`practice/hosted.zip`。用 **Reopen gates** 重开 JSON。按 Ctrl+C 停止服务。

## 4. 回放与离线复核

```bash
python -m prism.gating --config practice/image.yaml apply --gates practice/manual.json --output practice/json_calls.csv
python -m prism.gating --config practice/image.yaml export --directory practice/review
python -m http.server 8766 --bind 127.0.0.1 --directory practice/review
```

访问 http://127.0.0.1:8766/ ，重开 JSON。静态页面只保存门。停掉服务。测试 [PNG 导入](manual_gating.zh-CN.md)时，参考 `practice/review/2-layer1.png` 的副本，在 800 × 700 黑色灰度画布上以左上角为原点，从 (350, 25) 到 (450, 116) 填白色矩形，保存为 `practice/mask_1.png`。

```bash
python -m prism.gating --config practice/image.yaml apply-masks --bundle practice/review --mask 2-layer1.png 1 practice/mask_1.png --output practice/png_calls.csv
```

先筛选 `probe > 0`，再比较两份 CSV 和 ZIP 内 `mapping_manual.csv` 的 `index` 集合。完整圈住目标簇时，三者应为同样的 98 个点，后验值留空。重复导出请用新文件名。

## 5. 核分割与点表导入

```bash
python scripts/segment_dapi.py IMAGE --base-dir practice --method watershed --dimension 2d
python -m prism.pipeline --config practice/run.yaml --run-id DEMO
```

检查 `IMAGE_processed/segmented/` 的 80 个模拟细胞核和 `DEMO_processed/readout/` 的独立[点表示例](quick-start.zh-CN.md)。
