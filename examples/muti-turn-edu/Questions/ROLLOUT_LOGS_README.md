# Rollout 日志系统

本系统会在训练过程中自动保存所有 rollouts 的详细信息到 JSONL 格式文件。

## 📁 文件格式

每个 rollout 记录是一个 JSON 对象，包含以下字段：

```json
{
  "rollout_id": 1,
  "mode": "train",
  "rollout_timestamp": "2026-01-28T13:45:30.123456",
  "log_timestamp": "2026-01-28T13:45:30.123456",
  "task": {
    "question": "我需要一道关于三角形周长的基础题..."
  },
  "generation": {
    "response": "【题目情境】\n...",
    "truncated": false,
    "response_length": 1847
  },
  "evaluation": {
    "scores": {
      "题干质量": {"score": 5.0, "reason": "题干清晰明确"},
      "情境质量": {"score": 4.5, "reason": "情境生动有趣"},
      "解析质量": {"score": 5.0, "reason": "解析详细完整"},
      "教学适用性": {"score": 4.0, "reason": "有良好的教学扩展性"},
      "价值观引导": {"score": 3.0, "reason": "中性内容无价值导向"}
    },
    "reward": 0.8600,
    "total_score": 21.5,
    "normalized_score": 0.8600
  },
  "performance": {
    "generation_time": 12.34,
    "evaluation_time": 5.67,
    "total_time": 18.01
  },
  "_metadata": {
    "val_temperature": null,
    "max_turns": 1,
    "response_truncate": 4096
  }
}
```

## 📊 字段说明

### 顶层字段
- `rollout_id`: Rollout 的唯一标识符
- `mode`: 模式（`train` 或 `val`）
- `rollout_timestamp`: Rollout 执行的时间戳
- `log_timestamp`: 记录保存的时间戳

### task 对象
- `question`: 教师的原始需求

### generation 对象
- `response`: **生成的完整题目**（原始输出）
- `truncated`: 是否被截断
- `response_length`: 响应长度（字符数）

### evaluation 对象
- `scores`: 详细评分（5个维度）
  - `题干质量`: 题干清晰度评分
  - `情境质量`: 情境设置评分
  - `解析质量`: 解析详细度评分
  - `教学适用性`: 教学扩展性评分
  - `价值观引导`: 价值导向评分
- `reward`: 最终奖励值（归一化分数）
- `total_score`: 总分（满分25）
- `normalized_score`: 归一化分数（0-1）

### performance 对象
- `generation_time`: 生成时间（秒）
- `evaluation_time`: 评估时间（秒）
- `total_time`: 总耗时（秒）

## 🔧 使用方法

### 训练时自动保存

训练脚本会自动将所有 rollouts 保存到：
```
logs/question235b/rollouts_YYYYMMDD_HHMMSS.jsonl
```

### 查看日志文件

使用 `read_rollout_logs.py` 工具查看：

```bash
# 显示所有 rollouts
python read_rollout_logs.py rollouts_log.jsonl

# 显示统计摘要
python read_rollout_logs.py rollouts_log.jsonl --summary

# 统计 rollouts 数量
python read_rollout_logs.py rollouts_log.jsonl --count

# 只显示训练模式的 rollouts
python read_rollout_logs.py rollouts_log.jsonl --filter train

# 显示特定 rollout
python read_rollout_logs.py rollouts_log.jsonl --rollout-id 5

# 显示奖励最高的 10 个
python read_rollout_logs.py rollouts_log.jsonl --top-k 10

# 显示奖励最低的 10 个
python read_rollout_logs.py rollouts_log.jsonl --bottom-k 10

# 显示详细信息（包括完整题目和评分原因）
python read_rollout_logs.py rollouts_log.jsonl --detailed
```

## 📈 示例输出

### --summary 输出示例

```
====================================================================================================
📊 ROLLOUT STATISTICS SUMMARY
====================================================================================================
📈 Total Rollouts: 100
   Train: 80
   Validation: 20

💰 Reward Statistics:
   Mean Reward: 0.8564
   Min Reward: 0.5200
   Max Reward: 1.0000
   Mean Total Score: 21.41/25.0

⏱️  Time Statistics:
   Mean Total Time: 18.23s
   Mean Generation Time: 12.45s
   Mean Evaluation Time: 5.78s

📝 Response Length Statistics:
   Mean Length: 1847 chars
   Min Length: 1203 chars
   Max Length: 2456 chars

🏆 Top 5 Rollouts (by reward):
   1. Rollout 45: 1.0000
   2. Rollout 78: 0.9800
   3. Rollout 23: 0.9600
   4. Rollout 91: 0.9600
   5. Rollout 12: 0.9400

📉 Bottom 5 Rollouts (by reward):
   1. Rollout 67: 0.5200
   2. Rollout 34: 0.5600
   3. Rollout 89: 0.6000
   4. Rollout 11: 0.6400
   5. Rollout 56: 0.6400

====================================================================================================
```

### 标准输出示例

```
====================================================================================================
🚀 Rollout ID: 123 | Mode: TRAIN
⏰ Timestamp: 2026-01-28T13:45:30.123456
----------------------------------------------------------------------------------------------------
📝 Task Question: 我需要一道关于三角形周长的基础题，考察学生对等边三角形特性的理解...

📤 Generated Question (1847 chars):
【题目情境】
小明在公园里看到一个等边三角形的花坛...

【题干】
如果这个等边三角形的花坛每边长度是 2.5 米...

【正确答案】
7.5 米

⭐ Evaluation Results:
   📊 Total Score: 21.50/25.0
   🎯 Normalized Score: 0.8600/1.0
   💰 Final Reward: 0.8600

⏱️  Performance:
    Generation: 12.34s
    Evaluation: 5.67s
    Total: 18.01s
```

## 🔍 分析 Python 脚本示例

```python
import json

# 读取 JSONL 文件
rollouts = []
with open("rollouts_log.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        rollouts.append(json.loads(line))

# 提取所有题目
questions = [r['generation']['response'] for r in rollouts]

# 计算平均奖励
rewards = [r['evaluation']['reward'] for r in rollouts]
avg_reward = sum(rewards) / len(rewards)
print(f"Average Reward: {avg_reward:.4f}")

# 找出最佳题目
best_rollout = max(rollouts, key=lambda x: x['evaluation']['reward'])
print(f"Best Question (reward={best_rollout['evaluation']['reward']:.4f}):")
print(best_rollout['generation']['response'])
```

## 📝 注意事项

1. **并发安全**: 使用文件锁确保多进程写入的安全性
2. **自动备份**: 如果主文件保存失败，会自动保存到备份文件
3. **增量保存**: 每个 rollout 完成后立即追加到文件，无需等待训练结束
4. **完整性**: 包含完整的题目内容、所有评分维度和性能统计