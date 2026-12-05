# ML-LTSF-2026

机器学习课程小组项目：长期时序预测的线性基线与轻量改进。

## 当前状态（2026-12-05）

已完成三篇论文精读、报告理论与方法初稿、实验规范、12 页汇报文稿、答辩问答和协作骨架。
**尚未完成模型改进接入、训练、实测结果与最终结论。所有论文数字均不是本组实测。**

## 材料导航

- [LTSF-Linear 精读](01_Literature/01_LTSF-Linear精读.md)
- [RLinear 精读](01_Literature/02_RLinear精读.md)
- [MoLE 精读](01_Literature/03_MoLE精读.md)
- [报告初稿](04_Report/course_report.md)
- [实验规范](02_Experiments/protocol.md)
- [汇报逐页文稿](05_Presentation/汇报逐页文稿.md)
- [答辩问答](05_Presentation/QA_handbook.md)
- [分工与验收](00_Project/handoff.md)
- [协作规则](CONTRIBUTING.md)
- [原始项目说明及运行命令](README.upstream.md)

## 代码来源

基于 [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)，提交 `0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6`，保留 Apache-2.0 LICENSE。当前未修改其模型实现与运行逻辑。

RLinear 与 MoLE 仅作论文和代码阅读参考；核查时未发现明确 LICENSE，未复制其实现到本仓库。版本记录见 [sources.json](01_Literature/sources.json)。

## 复现入口

训练环境和数据准备沿用上游说明，由实验负责人在目标机器验证后记录版本。不要将教学图环境当成训练环境。原始数据、权重、密钥与本机路径不入库。

`main` 保存审阅后的集成版本；`feat/improve-a`、`feat/improve-b` 分别承载两条改进线。当前分支只是起点，非已完成实现。
