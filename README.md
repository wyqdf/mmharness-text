# meta-meta-harness

这是终版 MiMo 文本分类实验的精简归档，只保留复现所需的源码、数据、测试、候选和汇总结果。

- `official/text_classification/`：official evolution loop 实现。
- `v4/mmharness-text-git-v4/`：分支式 harness 实现。
- v4 候选保存在 `candidate/*` Git 分支，基线保存在 `baseline/*` 分支；成绩与节点记忆分别保存在 `refs/notes/results` 和 `refs/notes/memory`。

首次克隆后执行 `git submodule update --init`，即可恢复 v4 的独立 `harness/` Git 工作区。

仓库不包含虚拟环境、原始 trace、模型缓存、会话日志或密钥。v4 仅保留一个通用的 `model/config.toml`，运行前填写模型与兼容接口地址，并设置其中声明的环境变量。
