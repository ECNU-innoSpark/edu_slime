# Role Content (Messages) 格式 RL 训练指南

本教程展示如何使用 **OpenAI Messages 格式**进行教育多轮对话的强化学习训练。

## 🎯 **核心概念**

### 什么是 Role Content 格式？

OpenAI Messages 格式（又称 Role Content）将对话表示为结构化列表：

```json
[
  {"role": "system", "content": "你是一个教育专家..."},
  {"role": "user", "content": "夏天铁轨为什么留缝隙？"},
  {"role": "assistant", "content": "这涉及热胀冷缩原理..."},
  {"role": "user", "content": "我没听懂，再详细说下"},
  {"role": "assistant", "content": "好的。当温度升高..."}
]
```

### 相比原有方案的优势

| 特性 | 原有方案（固定追问） | Role Content 方案 |
|-----|-------------------|-------------------|
| 格式灵活性 | 硬编码追问逻辑 | 支持任意角色轮次 |
| 数据来源 | 200条单轮问答 | 可无限生成的多轮对话 |
| 用户模拟 | 固定"我没听懂" | 多样化用户反馈（困惑、追问、延伸） |
| 控制粒度 | 粗粒度（两轮） | 细粒度（任意轮次） |
| 适用场景 | 调试/基线 | 真实多轮交互教学 |

---

## 🚀 **快速开始**

### Step 1: 生成对话数据

```bash
python3 generate_conversation_data.py
```

**生成示例**：

输入（原始数据）:
```json
{
  "prompt": "铁轨为什么留缝隙？",
  "answer": "避免热胀冷缩导致变形..."
}
```

输出（Role Content对话）:
```
system: 你是一个耐心且专业的教育领域专家...
user: 铁轨为什么留缝隙？
assistant: 这是为了避免铁轨因温度升高而膨胀...
user: 我没听懂，可以再详细解释一下吗？
assistant: 好的。当温度升高时，金属原子振动加剧...
```

### Step 2: 启动 RL 训练

```bash
chmod +x qwen3-30B-messages.sh
./qwen3-30B-messages.sh
```

### Step 3: 监控训练

```bash
# 查看生成的对话质量
watch -n 5 "ls -lh /inspire/.../ckpt-messages/"

# 查看日志（如果有wandb）
# wandb dashboard
```

---

## 📊 **数据格式详解**

### **输入的 Prompt 格式**

`generate_with_edu_messages.py` 接受以下格式作为 `prompt`:

**格式1：Plain text role markers**
```
system: 你是一个...
user: 问题内容
assistant: 回答内容
user: 追问内容
```

**格式2：Key-value (用于未来扩展)**
```
prompt: system
你是一个...
prompt: user
问题内容
```

### **输出的样本结构**

```json
{
  "prompt": "system: ...\nuser: ...\nassistant: ...",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "conversation_variant": 0,
    "n_messages": 5,
    "simulated_confusion": true,
    "orig_question": "..."
  }
}
```

---

## 🔧 **关键代码修改点**

### **1. `generate_with_edu_messages.py`**

#### **主要变更**:

```python
# 旧版本：从单个问题生成固定两轮
question = extract_question(prompt)
messages = [{"role": "user", "content": question}]

# 新版本：解析完整对话历史
messages = extract_messages_from_conversation(prompt)
# 支持任意长度、任意顺序的 user/assistant 对话
```

#### **处理逻辑**:

```python
async def generate(args, sample, sampling_params):
    # 1. 解析完整对话
    conversation_text = sample.prompt
    messages = extract_messages_from_conversation(conversation_text)

    # 2. 确保最后一行是user（需要响应）
    if messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": "继续"})

    # 3. 应用chat template
    prompt_text = tokenizer.apply_chat_template(messages, ...)

    # 4. 生成响应
    response = await generate_response(prompt_text, sampling_params)

    # 5. 检测是否需要追问（基于自然语言）
    if detect_confusion(messages[-1].get("content", "")):
        # 构建追问对话
        follow_up_messages = messages + [
            {"role": "assistant", "content": response},
            {"role": "user", "content": "请再详细解释一下"}
        ]
        response_2 = await generate_response(follow_up_messages, ...)
        final_response = response + "\n\n" + response_2
    else:
        final_response = response

    return final_response, loss_mask, ...
```

### **2. `generate_conversation_data.py`**

#### **生成策略**:

```python
def generate_basic_turn(question, answer, force_confusion, max_turns):
    # 1. System prompt
    messages = [{
        "role": "system",
        "content": "你是一个专业教育专家..."
    }]

    # 2. Initial question
    messages.append({
        "role": "user",
        "content": question
    })

    # 3. First assistant response (concise)
    if force_confusion:
        initial = split_answer(answer, part="first")
        messages.append({
            "role": "assistant",
            "content": initial
        })

        # 4. User confusion
        messages.append({
            "role": "user",
            "content": random.choice([
                "我没听懂，可以再详细解释一下吗？",
                "还是不太明白，能举个例子吗？"
            ])
        })

        # 5. Assistant detailed response
        detailed = split_answer(answer, part="second")
        messages.append({
            "role": "assistant",
            "content": detailed
        })
    else:
        messages.append({
            "role": "assistant",
            "content": answer
        })

    return messages
```

### **3. `qwen3-30B-messages.sh`**

#### **关键配置差异**:

```bash
# 使用新的生成函数
--custom-generate-function-path examples.muti-turn-edu.generate_with_edu_messages.generate

# 使用新的对话数据集
--prompt-data conversation_data.jsonl

# 调整参数以适应更长对话
--rollout-max-response-len 4096  # 从2048增至4096
--rollout-batch-size 16           # 从32减至16（因序列更长）
--num-rollout 1500                # 从3000减至1500

# 使用新的checkpoint目录
--save .../ckpt-messages
```

---

## 🎨 **对话生成算法**

### **策略1：强制困惑（Force Confusion）**

```python
# 60% 概率生成带"困惑"的对话
Input: 问题Q, 答案A

Output:
[
  system: "教育专家"
  user: Q
  assistant: A的前半部分（简洁版）
  user: "我没听懂，再详细解释一下"
  assistant: A的后半部分（详细版）+ 举例/比喻
]
```

**适用**: 训练模型在用户表示"听不懂"时能给出更详细、更通俗的解释。

### **策略2：自然延续（Natural Follow-up）**

```python
# 40% 概率生成自然扩展对话
Input: 问题Q, 答案A

Output:
[
  system: "教育专家"
  user: Q
  assistant: A (完整回答)
  user: "明白了。那么[引申问题]呢？"
  assistant: 扩展相关内容B
]
```

**适用**: 训练模型处理关联问题、话题延伸、知识迁移等场景。

### **策略3：深度追问（Deep Dive）**

```python
# 20% 概率在策略1基础上继续
... （困惑对话结束后）
user: "我还是不太理解[某个概念]"
assistant: 替换角度/替代解释/深入展开
```

**适用**: 训练模型在多次追问情况下仍能有效回应。

---

## 📈 **奖励函数设计**

### **当前实现（占位符）**

```python
async def reward_func(sample):
    # 基础分
    score = 1.0

    # 简单启发式
    if any(keyword in sample.response
           for keyword in ["首先", "详细", "具体来说"]):
        score += 0.05  # 给出详细解释

    if any(keyword in sample.response
           for keyword in ["详细解释", "进一步说明"]):
        score += 0.05  # 回应了追问

    return min(max(score, 0.0), 2.0)
```

### **推荐改进方向**

#### **维度1：对话连贯性（Coherence）**

```python
def evaluate_coherence(messages, response):
    """评估新响应与对话历史的连贯性"""
    coherence_score = 0.0

    # 1. 是否提及了之前的话题
    if any(prev_content in response
           for prev_content in [m['content'] for m in messages[-3:]]):
        coherence_score += 0.3

    # 2. 是否使用了转折/过渡词
    if any(transition in response
           for transition in ["但是", "不过", "因此", "所以"]):
        coherence_score += 0.2

    # 3. LLM判断对话流畅度
    judge_prompt = f"""
    判断以下对话的连贯性（0-1分）：
    {messages + [{'role': 'assistant', 'content': response}]}
    """
    coherence_score += llm_judge(judge_prompt) * 0.5

    return coherence_score
```

#### **维度2：教学有效性（Pedagogical Effectiveness）**

```python
def evaluate_teaching_effectiveness(messages, response):
    """评估响应的教学价值"""
    teaching_score = 0.0

    # 1. 教育对话"五步法"检查
    steps_detected = 0
    if any(s in response for s in ["首先", "第一步", "要理解"]):
        steps_detected += 1  # 概述
    if any(s in response for s in ["具体来说", "例如"]):
        steps_detected += 1  # 例证
    if any(s in response for s in ["换句话说", "简单讲"]):
        steps_detected += 1  # 简化
    teaching_score += steps_detected * 0.15

    # 2. 关键概念覆盖率（如果有）
    if 'metadata' in sample and 'concept' in sample['metadata']:
        key_concepts = sample['metadata']['concept']
        coverage = len([c for c in key_concepts if c in response])
        teaching_score += min(coverage / len(key_concepts), 1.0) * 0.3

    # 3. 追问解决度（如果是困惑场景）
    last_user_msg = [m for m in messages if m['role'] == 'user'][-1]
    if any(word in last_user_msg['content'] for word in ["不懂", "不明白", "困惑"]):
        if any(word in response for word in ["详细", "重新", "换个角度", "通俗"]):
            teaching_score += 0.4  # 主动调整解释方式

    return min(teaching_score, 1.0)
```

#### **维度3：适应性改进（Adaptive Improvement）**

```python
def evaluate_adaptation(messages, response):
    """评估对用户反馈的适应性"""
    adaption_score = 0.0

    # 统计对话中的"困惑信号"
    confusion_signals = sum(
        1 for m in messages
        if m['role'] == 'user' and any(w in m['content'] for w in ["不懂", "不明白"])
    )

    # 如果用户多次表示困惑
    if confusion_signals >= 2:
        # 检查是否在最后一次尝试简化/举例
        if any(word in response for word in ["打个比方", "就像", "简单说"]):
            adaption_score += 0.6
        if any(word in response for word in ["例子", "例如", "比如"]):
            adaption_score += 0.4

    return adaption_score
```

#### **最终奖励函数**

```python
async def reward_func_enhanced(sample):
    """综合多维度评估的奖励函数"""

    messages = sample.get('messages', [])
    response = sample.response

    # 从消息重新构建
    if not messages:
        messages = extract_messages_from_conversation(sample.prompt)

    # 各维度评估
    coherence = evaluate_coherence(messages, response)
    teaching = evaluate_teaching_effectiveness(messages, response)
    adaptation = evaluate_adaptation(messages, response)

    # 基础分（对话完成）
    base = 1.0

    # 加权总分
    total = (
        base +
        1.5 * teaching +      # 教学有效性最重要
        1.0 * coherence +     # 连贯性
        1.0 * adaptation      # 适应性
    )

    return min(max(total, 0.0), 5.0)  # 归一化到[0, 5]
```

---

## 🔍 **监控与评估**

### **检查训练生成质量**

在训练过程中，可以定期抽查生成的对话：

```bash
# 查看最新的生成日志
tail -f /path/to/ckpt-messages/train.log

# 过滤出生成的对话样本
grep "Generated conversation:" /path/to/ckpt-messages/train.log | tail -50
```

### **离线评估脚本**

```python
# evaluation/evaluate_conversation.py

def evaluate_model_on_conversations(model, test_conversations):
    results = []

    for conv in test_conversations:
        # Generate response
        messages = conv['messages']
        response = model.generate(messages)

        # Evaluate
        scores = {
            'coherence': evaluate_coherence(messages, response),
            'teaching': evaluate_teaching_effectiveness(messages, response),
            'adaptation': evaluate_adaptation(messages, response)
        }

        results.append({
            'conversation_id': conv['id'],
            'scores': scores,
            'generated': response
        })

    return results

# 可视化
import matplotlib.pyplot as plt

scores_by_step = [...]  # 每N步记录的平均分
plt.plot(scores_by_step)
plt.xlabel('Training Step')
plt.ylabel('Average Score')
plt.title('Conversation Quality over Training')
plt.show()
```

---

## 💡 **常见问题**

### **Q1: 如何保证生成的对话质量？**

A: 使用多层次的对话策略：
1. **预处理参考答案**: 拆分成长度合适、逻辑递进的句子
2. **智能追问生成**: 根据答案内容选择最相关的问题类型
3. **后处理校验**: 使用LLM裁判判断对话质量，淘汰低质量样本

### **Q2: 如果生成的对话太长怎么办？**

A: 调整参数：
```bash
# 在脚本中
--rollout-max-response-len 2048  # 减少max length
--max-tokens-per-gpu 10240        # 减少GPU内存占用
```

或在数据处理时：
```python
# generate_conversation_data.py
MAX_MESSAGES_PER_CONVERSATION = 5  # 限制对话轮数
MAX_TOKENS_PER_RESPONSE = 200      # 限制单轮响应长度
```

### **Q3: 如何使用自己的数据集？**

A: 只需修改数据格式：

```python
# 准备你的数据
your_data = [
    {
        "messages": [
            {"role": "user", "content": "你的问题"},
            {"role": "assistant", "content": "参考回答"}
        ]
    }
]

# 保存为JSONL
with open('my_conversations.jsonl', 'w') as f:
    for d in your_data:
        # 同时保存两种格式
        record = {
            "prompt": serialize_to_string(d['messages']),
            "messages": d['messages']
        }
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

# 更新脚本路径
# -> --prompt-data my_conversations.jsonl
```

### **Q4: 如何结合真实用户数据训练？**

A: 收集真实的对话记录：

```python
# 真实用户对话格式
real_dialogues = [
    {
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "..."}
        ],
        "feedback": {
            "thumbs_up": True,
            "reason": "解释清楚"
        }
    }
]

# 将反馈转化为奖励信号
def reward_from_feedback(conversation, feedback):
    base = 1.0
    if feedback.get('thumbs_up'):
        base += 2.0
    if feedback.get('reason'):
        # 使用feedback中的关键词
        if '清楚' in feedback['reason']:
            base += 0.5
        if '详细' in feedback['reason']:
            base += 0.5
    return base
```

---

## 🚀 **进阶用法**

### **动态系统提示调整**

根据学生水平动态调整系统提示：

```python
# 在generate函数中
def select_system_prompt(difficulty, cognitive_level):
    if difficulty == 'easy' and cognitive_level == '理解':
        return """你是一个非常有耐心的老师，擅长用生活化的例子解释概念..."""
    elif difficulty == 'hard' and cognitive_level == '分析':
        return """你是一个严谨的学者，擅长展示逻辑链和深层规律..."""

# 使用
sys_prompt = select_system_prompt(
    sample.metadata.get('difficulty'),
    sample.metadata.get('cognitive_level')
)
messages[0]['content'] = sys_prompt
```

### **混合式训练**

结合两种格式的优势：

```python
# 在训练脚本中可以混合两种数据源
DATA_SOURCES = {
    "original": "data.jsonl",           # 单轮固定追问
    "conversation": "conversation_data.jsonl"  # 多轮动态对话
}

# 在生成时根据数据源选择函数
if sample.source == "original":
    return await generate_original(args, sample)
elif sample.source == "conversation":
    return await generate_messages(args, sample)
```

---

## 📚 **相关资源**

- **原始训练文件**: `generate_with_edu.py`
- **Messages格式训练**: `generate_with_edu_messages.py`
- **数据生成器**: `generate_conversation_data.py`
- **启动脚本**: `qwen3-30B-messages.sh`

---

## 🎓 **总结**

使用 Role Content (OpenAI Messages) 格式进行RL训练，让您可以：

✅ 支持任意长度、任意模式的多轮对话
✅ 模拟真实的用户交互场景（困惑、追问、延伸）
✅ 灵活设计奖励函数（基于对话历史而非单个问题）
✅ 更好地评估模型的教学适应性

当前版本提供了基础框架，您可以根据实际需求扩展更多对话生成策略和奖励维度。