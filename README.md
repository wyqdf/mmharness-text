# meta-meta-harness

这是终版 MiMo 文本分类实验的精简源码归档，只保留复现所需的源码、数据、测试和 baseline。

- `official/text_classification/`：official evolution loop 实现。
- `v4/mmharness-text-git-v4/`：分支式 harness 实现。
- v4 baseline 保存在 `baseline/*` Git 分支。

首次克隆后执行 `git submodule update --init`，即可恢复 v4 的独立 `harness/` Git 工作区。

仓库不包含 evolution 候选、成绩 notes、memory notes、虚拟环境、原始 trace、模型缓存、会话日志或密钥。v4 仅保留一个通用的 `model/config.toml`，运行前填写模型与兼容接口地址，并设置其中声明的环境变量。
