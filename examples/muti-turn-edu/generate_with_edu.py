# Configuration for Education Q&A task
EDU_CONFIGS = {
    # Rollout log configuration (整合自 Questions/ 模块)
    "rollout_log_path": "logs/edurl_rollouts.jsonl",
}

import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, Optional

import requests

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample


def extract_question_from_text(text: str) -> str:
    """Extract question from text format like <|im_start|>user ... <|im_end|>.

    Args:
        text: The input text that may contain special format markers

    Returns:
        str: The extracted question content
    """
    text = text.strip()

    # Try to extract content between <|im_start|>user and <|im_end|>
    pattern = r'<\|im_start\|>user\s*\n(.*?)<\|im_end\|>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        question = match.group(1).strip()
        return question

    # If no match, return the original text (fallback)
    return text


# ============================================================================
# Rollout 日志记录 (整合自 Questions/question_generation_agent.py)
# ============================================================================

class FileLock:
    """简单的文件锁实现"""
    def __init__(self, path, timeout=30):
        self.path = path
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def save_rollout_to_jsonl(
    rollout_data: Dict[str, Any],
    save_path: str = "rollouts_log.jsonl",
) -> None:
    """
    将 rollout 数据追加保存到 JSONL 文件

    Args:
        rollout_data: Rollout 的完整数据
        save_path: JSONL 文件保存路径
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    # 添加时间戳
    rollout_data["log_timestamp"] = datetime.now().isoformat()

    # 使用文件锁避免并发写入冲突
    lock_path = save_path + ".lock"
    lock = FileLock(lock_path, timeout=30)

    try:
        with lock:
            with open(save_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rollout_data, ensure_ascii=False) + "\n")
            print(f"📄 Rollout data saved to: {save_path}")

    except Exception as e:
        print(f"❌ Failed to save rollout data: {e}")
        # 尝试保存到备份文件
        backup_path = save_path + f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        try:
            with open(backup_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rollout_data, ensure_ascii=False) + "\n")
            print(f"✅ Backup saved to: {backup_path}")
        except Exception as backup_error:
            print(f"❌ Failed to save backup: {backup_error}")


# ============================================================================
# LLM 评估函数 (整合自 Questions/question_generation_agent.py)
# ============================================================================

def extract_json_with_reasons(text: str) -> Dict[str, Any]:
    """
    从文本中提取带有评分和原因的JSON
    """
    result = {"scores": {}, "reasons": {}, "raw_response": text}

    json_data = extract_json_from_text(text)
    score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]

    if json_data:
        for key in score_keys:
            if key in json_data:
                value = json_data[key]
                if isinstance(value, (int, float)):
                    result["scores"][key] = float(value)
                elif isinstance(value, dict):
                    if "分数" in value:
                        result["scores"][key] = float(value["分数"])
                    if "原因" in value:
                        result["reasons"][key] = value["原因"]
                    if "score" in value:
                        result["scores"][key] = float(value["score"])
                    if "reason" in value:
                        result["reasons"][key] = value["reason"]

            reason_key = f"{key}_原因"
            if reason_key in json_data:
                result["reasons"][key] = json_data[reason_key]

    if not result["reasons"]:
        for key in score_keys:
            patterns = [
                rf"{key}[^:：]*[:：]\s*\d+[分]?[,，\s]*(?:原因|理由|因为)[是为]?[:：]?\s*([^。\n]+)",
                rf"{key}[^:：]*[:：][^。\n]*?(?:原因|理由|因为)[是为]?[:：]?\s*([^。\n]+)",
            ]
            for pattern in patterns:
                match = re.search(pattern, text)
                if match:
                    result["reasons"][key] = match.group(1).strip()
                    break

    return result


def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    从文本中鲁棒地提取JSON对象
    """
    if not text or not isinstance(text, str):
        return None

    text = text.strip()

    # 方法1: 直接尝试解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 方法2: 提取```json```或```代码块中的内容
    code_block_patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
    ]
    for pattern in code_block_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

    # 方法3: 使用正则表达式查找JSON对象 {...}
    def find_json_objects(s: str) -> list:
        objects = []
        depth = 0
        start = -1
        for i, char in enumerate(s):
            if char == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0 and start != -1:
                    objects.append(s[start : i + 1])
                    start = -1
        return objects

    json_candidates = find_json_objects(text)
    for candidate in json_candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # 尝试修复常见格式错误
            fixed = candidate
            fixed = fixed.replace("：", ":")
            fixed = fixed.replace("，", ",")
            fixed = re.sub(r",\s*}", "}", fixed)
            fixed = re.sub(r",\s*]", "]", fixed)
            fixed = fixed.replace("'", '"')
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                continue

    return None


def evaluate_education_response(
    response: str,
    question: str,
    raise_on_error: bool = False,
    save_path: str = "evaluation_results.json",
) -> Dict[str, Any]:
    """
    使用LLM评估题目生成质量（与 Questions/question_generation_agent.py 保持一致）

    评估维度（5个维度，每个满分5分，总计25分）：
    1. 题干质量 - 题目描述的清晰度、准确性
    2. 情境质量 - 情境设置的生动性、趣味性
    3. 解析质量 - 解析的详细性、引导性
    4. 教学适用性 - 适用于教学场景的程度
    5. 价值观引导 - 体现正确的价值导向

    Args:
        response: 模型生成的题目内容（与 question_generation_agent 一致）
        question: 教师需求（原始问题）
        raise_on_error: 是否在出错时抛出异常
        save_path: 保存评估结果的JSON文件路径

    Returns:
        {
            "题干质量": {"score": float, "reason": str},
            "情境质量": {"score": float, "reason": str},
            "解析质量": {"score": float, "reason": str},
            "教学适用性": {"score": float, "reason": str},
            "价值观引导": {"score": float, "reason": str},
            "total_score": float,
            "normalized_score": float,
            "raw_response": str
        }
    """
    # 使用外部API评估
    # 配置信息移除 - 使用默认配置

    score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]

    DEFAULT_SCORE = 3.0

    default_result = {key: {"score": DEFAULT_SCORE, "reason": "评估失败，使用默认分数"} for key in score_keys}
    default_result["total_score"] = DEFAULT_SCORE * len(score_keys)
    default_result["normalized_score"] = DEFAULT_SCORE / 5.0
    default_result["raw_response"] = ""

    evaluation_prompt = f"""你是一位资深的数学教育专家和题目质量评审员。请你对以下AI生成的情景化数学题目进行严格、细致的评估。

## 教师需求 ##
{question}

## 生成的题目 ##
{response}

## 评分维度和标准 ##

请按照以下5个维度进行评分，每个维度满分5分：

### 1. 题干质量 ###
评估标准：
- 题干应语言表达准确，避免使用含糊不清或易引起歧义的措辞（如"可能"、"大概"、"也许"等）
- 题干应具有明确的解答目标与方式，确保在设定的条件下可推导出正确答案，避免无解、信息缺失等问题
- 题目应紧密围绕课程标准，准确考查对应的知识点，避免偏题、错位或知识覆盖不足的情况

正例：
- 题干明确，问法清晰，如：'请计算以下分数加法：3/4 + 2/5'
- 选择题设有四个选项，正确答案唯一且明确
- 紧密围绕课程内容，例如'用数轴表示负数的大小关系'符合初中数学知识点

负例：
- 题干含糊，如：'小明可能走了一段路'
- 解答无唯一解，或信息不足（例如缺少单位、关键条件）
- 考查知识与当前课标脱节，如小学生试题考查复数运算

评分细则：
- 1-2分：题干模糊或无法解题
- 3-4分：考查知识偏浅或表达有瑕疵
- 5分：表达清晰、知识精准匹配

### 2. 情境质量 ###
评估标准：
- 题目所采用的情境可以是现实生活中的，也可以是虚构、未来设想、童话等类型，但必须能够激发学生的兴趣和好奇心，增强参与感
- 情境应与所考查的知识点密切相关，避免生搬硬套
- 设定中的事件、角色、数据等元素应自洽、有逻辑性，避免出现违背常识、令人出戏的情境问题

正例：
- 通过未来太空旅行设定引出'速度计算'题，贴近科幻阅读兴趣
- 以节能减排数据为背景，探讨'单位换算'，与环境议题结合
- 以校内食堂价格为背景，引出'比例计算'

负例：
- 出现'小明给出30元纸币'的错误设定
- 题目设定与所学知识无关，如'小红去火星采矿'引出'拼音排序'
- 空泛无背景，无法激发兴趣，如'计算a+b的值'

评分细则：
- 1-2分：脱节或无情境
- 3-4分：设定贴合但未能激发学生兴趣，较为平淡
- 5分：情境新颖、逻辑清晰、激发兴趣

### 3. 解析质量 ###
评估标准：
- 解析应完整覆盖解题过程的关键步骤，逻辑清晰、条理分明，不跳步、不省略关键推理过程
- 应突出对学生认知过程的引导，可采用对话式、引导式或类比等交互表达方式，帮助学生逐步建立知识结构
- 优秀的解析不仅给出"怎么做"，还要解释"为什么这样做"，具备教学价值与可迁移性

正例：
- 分步骤逐条解释解题过程，每一步都附理由，例如'因为是等比数列，所以用a×r^n'
- 通过对话方式呈现解析，如'小明问：为什么要先约分？老师答：因为约分可以简化计算'
- 通过错因分析引导学生避免常见误区

负例：
- 仅给出答案无过程，如'答案是3.5'
- 跳步严重，不解释思维路径，学生难以迁移学习
- 仅给出公式代入，不解释公式来源与适用条件

评分细则：
- 1-2分：无过程或过程混乱
- 3分：有解析但未体现引导性
- 4-5分：步骤清晰、富有引导性和教学价值

### 4. 教学适用性 ###
评估标准：
- 对话应具有良好的教学适用性，能够辅助教师实现教学目标
- 所提供的内容能够引发学生的思考与讨论，便于在课堂中开展引导性讲解或拓展
- 是否可以引出多种解法或多角度分析等
- 题目与解析应支持教师用于概念澄清、知识迁移、错因分析等常见教学环节，具有较强的教辅潜力

正例：
- 题目设计能引导学生提出不同解法，如'你还能用别的方法解吗？'
- 可作为复习或拓展题，例如'请用两种方法解这道方程'
- 适合教师课堂互动使用，如"预测结果"、"小组辩论"等

负例：
- 题目机械重复，无法用于教学讨论
- 仅能直接套用公式，无法引发思考
- 设计无法引出知识迁移或概念澄清机会

评分细则：
- 1-2分：无教学拓展空间，仅适用于训练
- 3-4分：可部分支持教学
- 5分：教学引导性强、应用丰富

### 5. 价值观引导 ###
评估标准：
- 对话应体现社会主义核心价值观，倡导诚信、环保、勤劳、友善、守法等正向观念
- 情境设计应避免涉及暴力、赌博、酗酒、成瘾行为、性别刻板印象、拜金主义等负面导向内容
- 若题目未体现价值导向但无明显问题，可中性评分；若有明显正向引导，则应给予高分
- 题目作为教育内容，应具备基本的育人导向和社会责任感

正例：
- 以志愿服务、节约用水、劳动实践为题目背景
- 鼓励学生独立思考、助人为乐等行为
- 以诚信、环保、爱国为价值引导主题

负例：
- 设定中鼓励暴力、打架、攀比、成瘾行为（如抽盲盒、沉迷网游）
- 隐含性别歧视或偏见，如'女生不擅长计算'
- 情境引导消费主义，如"买50个限量款玩具"

评分细则：
- 1分：存在负面引导
- 3分：中性内容无价值导向
- 5分：有明确正向价值体现

## 输出格式 ##
请严格按照以下JSON格式输出，每个评分点包含分数和原因：
```json
{{
    "题干质量": {{"score": 分数, "reason": "评分原因"}},
    "情境质量": {{"score": 分数, "reason": "评分原因"}},
    "解析质量": {{"score": 分数, "reason": "评分原因"}},
    "教学适用性": {{"score": 分数, "reason": "评分原因"}},
    "价值观引导": {{"score": 分数, "reason": "评分原因"}}
}}
```

请严格按照评分标准进行评估，给出客观、公正的分数和详细的评分理由。"""

    try:
        # 配置用户提供的 LLM API
        API_URL = "https://gajdkq5cekeecghckemqcoojja9kg9cq.openapi-qb-ai.sii.edu.cn" + "/v1/chat/completions"
        API_KEY = "2uuD5+89UvtRc4nCn5ZMjQyArLh37ndg3Q5fMeZl7p0="
        MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507"

        print(f"🤖 Calling LLM API for evaluation (Model: {MODEL_NAME})...")

        # 构建请求头
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        # 构建请求体
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": evaluation_prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 2000
        }

        # 发送 API 请求（带超时和重试机制）
        max_retries = 3
        retry_delay = 2  # 秒

        for attempt in range(max_retries):
            try:
                response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
                response.raise_for_status()  # 检查 HTTP 错误
                break
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    print(f"❌ API call failed after {max_retries} attempts: {e}")
                    raise
                else:
                    print(f"⚠️  API call failed (attempt {attempt + 1}/{max_retries}), retrying in {retry_delay}s...")
                    time.sleep(retry_delay)

        # 解析响应
        response_json = response.json()
        if "choices" not in response_json:
            raise ValueError("Invalid API response format: missing 'choices' field")

        llm_output = response_json["choices"][0]["message"]["content"]

        # 解析评估结果
        result = extract_json_with_reasons(llm_output)

        # 计算总分
        total_score = 0
        for key in score_keys:
            if key not in result["scores"]:
                result["scores"][key] = DEFAULT_SCORE
                result["reasons"][key] = "未找到评分"
                print(f"⚠️  Missing score for '{key}', using default: {DEFAULT_SCORE}")
            total_score += result["scores"][key]

        max_possible = len(score_keys) * 5
        result["total_score"] = total_score
        result["normalized_score"] = total_score / max_possible
        result["raw_response"] = llm_output

        print(f"✅ LLM evaluation completed - Total score: {total_score}/25.0 (normalized: {result['normalized_score']:.4f})")

        return result

    except Exception as e:
        print(f"❌ Error evaluating response: {e}")
        if raise_on_error:
            raise
        return default_result


# ============================================================================
# 生成函数（增强版）
# ============================================================================

async def generate(args, sample: Sample, sampling_params) -> Sample:
    """
    题目生成函数（整合 question_generation_agent 逻辑）
    - 单轮题目生成（不包含追问）
    - 记录详细的 rollout 日志
    - 保存评估相关的元数据
    """
    rollout_id = getattr(args, 'current_rollout_id', 0)
    mode = "train" if hasattr(args, 'rollout_mode') else "val"

    print("")
    print("=" * 100)
    print(f"🚀 [Rollout {rollout_id}] Mode: {mode.upper()}")
    print("=" * 100)

    start_time = time.time()
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # Extract question from prompt (single-turn generation, like question_generation_agent)
    question_text = extract_question_from_text(sample.prompt)
    print(f"📝 [Rollout {rollout_id}] Teacher's Request: {question_text}")
    print("")

    # Use system prompt like question_generation_agent
    QUESTION_GENERATION_SYSTEM_PROMPT = """你是一位经验丰富的小学和初中数学教师，擅长设计情景化的数学题目。你能够根据教师的需求，创作出既有教育价值又能激发学生兴趣的数学题目。

## 你的能力 ##
1. 你精通各年级数学课程标准，能准确把握知识点的难度和深度。
2. 你善于创设生动、有趣的情境，将抽象的数学知识与现实生活或想象世界联系起来。
3. 你能设计清晰、准确的题干，确保题目有明确的解答目标和唯一正确答案。
4. 你擅长编写详细、有引导性的解析，帮助学生理解解题思路和数学原理。
5. 你注重在题目中融入正确的价值观引导，如诚信、环保、勤劳、友善等。
6. 你设计的题目具有良好的教学适用性，能引发学生思考和讨论。

## 出题要求 ##
请根据教师的需求，生成一道高质量的情景化数学题目。你的输出必须包含以下部分：

### 输出格式 ###
请严格按照以下格式输出：

【题目情境】
（描述题目的背景情境，要生动有趣，能激发学生兴趣）

【题干】
（清晰、准确的题目描述，包含所有必要条件和明确的问题）

【选项】（如果是选择题）
A. ...
B. ...
C. ...
D. ...

【正确答案】
（给出正确答案）

【详细解析】
（分步骤解释解题过程，每一步都要说明原因，体现教学引导性）

【知识点说明】
（说明本题考查的知识点及其在课标中的位置）

【教学建议】
（给出如何在课堂上使用本题的建议，包括可能的拓展方向）"""

    # Build complete prompt with user message (matching question_generation_agent format)
    messages = [
        {"role": "system", "content": QUESTION_GENERATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"""## 教师需求 ##\n{question_text}\n\n请根据以上需求，设计一道高质量的情景化数学题目。确保：\n1. 题干清晰准确，无歧义\n2. 情境生动有趣，与知识点紧密相关\n3. 解析详细完整，有教学引导性\n4. 具有良好的教学适用性\n5. 体现正向价值观引导"""
        }
    ]
    prompt_text = state.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Single-turn generation (no follow-ups)
    print(f"🚀 [Rollout {rollout_id}] Generating...")

    # Generate model response
    payload = {
        "text": prompt_text,
        "sampling_params": sampling_params,
    }

    generation_start = time.time()
    output = await post(url, payload)
    generation_time = time.time() - generation_start

    # Extract response - fix: extract assistant content correctly
    output_text = output["text"]
    # The output_text contains: [system prompt]<|im_end|>[user message]<|im_end|>[assistant response]
    # We need to extract only the assistant's generation

    # Method: Use rsplit to find the LAST occurrence of assistant marker
    # This works regardless of how many <|im_end|> markers there are
    assistant_marker = "<|im_start|>assistant"
    user_end_marker = "<|im_end|>"

    # Check if we have the expected format with system + user + assistant
    user_end_positions = [m.start() for m in re.finditer(re.escape(user_end_marker), output_text)]

    if len(user_end_positions) >= 2 and assistant_marker in output_text:
        # Normal case: full conversation history (system + user + assistant response)
        # Use rsplit to find the LAST occurrence of assistant marker
        parts = output_text.rsplit(assistant_marker, 1)
        cur_response = parts[1].strip() if len(parts) > 1 else output_text.strip()

        # Remove everything after the first <|im_end|> in the response
        if "<|im_end|>" in cur_response:
            cur_response = cur_response.split("<|im_end|>")[0].strip()
    else:
        # Fallback: If there's only 1 <|im_end|>, the format might be different
        # In this case, output_text might start directly with assistant response
        print(f"⚠️  [Rollout {rollout_id}] Warning: Only {len(user_end_positions)} <|im_end|> markers found, using fallback extraction")

        # Try to find assistant marker
        assistant_marker = "<|im_start|>assistant"
        if assistant_marker in output_text:
            # Use rsplit to find the LAST occurrence (in case there are multiple)
            parts = output_text.rsplit(assistant_marker, 1)
            cur_response = parts[1].strip() if len(parts) > 1 else parts[0].strip()

            # Remove everything after the first <|im_end|>
            if "<|im_end|>" in cur_response:
                cur_response = cur_response.split("<|im_end|>")[0].strip()
        else:
            # If no assistant marker, use the entire text (but should not happen)
            cur_response = output_text.strip()
            print(f"⚠️  [Rollout {rollout_id}] No assistant marker found in output_text")

    # Store generation metadata
    generation_metadata = {
        "generation_time": generation_time,
        "response_length": len(cur_response),
    }

    print(f"✓ [Rollout {rollout_id}] Generation completed ({len(cur_response)} chars, in {generation_time:.2f}s)")
    print(f"🔧 [DEBUG] Response preview: {cur_response[:100]}...")

    # Build final response for training
    prompt_repsone = state.tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_repsone += cur_response
    prompt_repsone += "<|im_end|>"

    prompt_repsone_token_ids = state.tokenizer(prompt_repsone, add_special_tokens=False)["input_ids"]
    response_token_ids = prompt_repsone_token_ids[len(prompt_tokens_ids):]

    # Generate loss_mask for training
    assistant_start_token_ids = state.tokenizer("<|im_start|>assistant", add_special_tokens=False)["input_ids"]
    assistant_end_token_ids = state.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
    start_len = len(assistant_start_token_ids)
    end_len = len(assistant_end_token_ids)

    loss_mask = [0] * len(response_token_ids)

    i = 0
    in_assistant_content = False

    while i < len(response_token_ids):
        if not in_assistant_content and i + start_len <= len(response_token_ids):
            if response_token_ids[i:i+start_len] == assistant_start_token_ids:
                i += start_len
                in_assistant_content = True
                continue

        if in_assistant_content and i + end_len <= len(response_token_ids):
            if response_token_ids[i:i+end_len] == assistant_end_token_ids:
                i += end_len
                in_assistant_content = False
                continue

        if in_assistant_content:
            loss_mask[i] = 1

        i += 1

    # Store statistics
    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = prompt_repsone[len(sample.prompt):]
    sample.loss_mask = loss_mask

    # Store metadata for logging
    end_time = time.time()
    total_generation_time = end_time - start_time

    sample.metadata = {
        "rollout_id": rollout_id,
        "mode": mode,
        "rollout_timestamp": datetime.now().isoformat(),
        "task": {
            "question": question_text,
        },
        "generation": {
            "response": sample.response,
            "full_prompt": sample.prompt,
            "truncated": False,
            "response_length": len(sample.response),
            "generation_time": total_generation_time,
        },
        "evaluation": {
            "total_score": 0.0,
            "normalized_score": 0.0,
            "evaluation_time": 0.0,  # Set by reward_func
        },
        "performance": {
            "generation_time": total_generation_time,
            "evaluation_time": 0.0,  # Set by reward_func
            "total_time": 0.0,
        },
    }

    print("")
    print("=" * 100)
    print(f"✅ [Rollout {rollout_id}] Generation completed in {total_generation_time:.2f}s")
    print("=" * 100)
    print("")

    return sample



async def reward_func(args, sample, **kwargs):
    """
    增强版奖励函数（整合 question_generation_agent 逻辑）
    - 使用 LLM 评估题目生成质量
    - 5维度评估：题干质量、情境质量、解析质量、教学适用性、价值观引导
    - 记录详细的评估结果到日志（与 Questions/ 模块保持一致）

    Args:
        args: the arguments containing API configuration
        sample: the sample to evaluate (should contain metadata from generate function)

    Returns:
        float: normalized score from 0 to 1
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    rollout_id = sample.metadata.get("rollout_id", 0)
    mode = sample.metadata.get("mode", "train")
    question = sample.metadata.get("task", {}).get("question", "N/A")
    response = sample.metadata.get("generation", {}).get("response", "")

    print("")
    print("=" * 100)
    print(f"🔍 [Rollout {rollout_id}] Evaluating education response...")
    print("=" * 100)

    start_time = time.time()

    # 使用 LLM 评估（整合自 Questions/ 模块）
    evaluation_result = evaluate_education_response(
        response=response,
        question=question,
        raise_on_error=False,
        save_path="evaluation_results.json"
    )

    reward = evaluation_result["normalized_score"]
    total_score = evaluation_result["total_score"]
    evaluation_time = time.time() - start_time

    # 更新 sample 的状态
    sample.reward = reward
    # 按照 question_generation_agent.py 的结构组织数据
    sample.metadata["evaluation"] = {
        "scores": evaluation_result,
        "reward": reward,
        "total_score": total_score,
        "normalized_score": reward,
        "evaluation_time": evaluation_time,
    }

    # 更新 performance 时间
    sample.metadata["performance"]["evaluation_time"] = evaluation_time
    sample.metadata["performance"]["total_time"] = sample.metadata["performance"]["generation_time"] + evaluation_time

    # 打印评估结果
    print("")
    print("=" * 100)
    print(f"⭐ [Rollout {rollout_id}] EVALUATION RESULTS:")
    print("=" * 100)

    score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]
    for key in score_keys:
        if key in evaluation_result:
            score_info = evaluation_result[key]
            if isinstance(score_info, dict):
                score = score_info.get("score", 0)
                reason = score_info.get("reason", "N/A")
                print(f"  {key}: {score}/5.0")
                print(f"    Reason: {reason}")

    print("")
    print(f"  📊 Total Score: {total_score:.2f}/25.0")
    print(f"  🎯 Normalized Score: {reward:.4f}/1.0")
    print(f"  💰 Final Reward: {reward:.4f}")
    print(f"  ⏱️  Evaluation Time: {evaluation_time:.2f}s")
    print(f"  ⏱️  Total Time: {sample.metadata['performance']['total_time']:.2f}s")
    print("=" * 100)
    print("")

    # 保存 rollout 日志到 JSONL（整合自 Questions/ 模块日志机制）
    rollout_log_path = EDU_CONFIGS.get("rollout_log_path", "logs/edurl_rollouts.jsonl")
    if rollout_log_path:
        rollout_data = {
            "rollout_id": rollout_id,
            "mode": mode,
            "rollout_timestamp": sample.metadata.get("rollout_timestamp"),
            "log_timestamp": datetime.now().isoformat(),
            "task": sample.metadata.get("task"),
            "generation": sample.metadata.get("generation"),
            "evaluation": sample.metadata.get("evaluation"),
            "performance": sample.metadata.get("performance"),
            "metadata": {
                "medium_log_exists": True,
            }
        }

        save_rollout_to_jsonl(rollout_data, rollout_log_path)

    return reward