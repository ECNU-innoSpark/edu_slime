# Copyright (c) 2024. All rights reserved.

"""Scenario-based Question Generation Agent for Math Teaching using LangGraph and LangChain,
trainable with Agent-lightning.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, Literal, Optional, cast

import httpx
import termcolor
from langchain.chat_models import init_chat_model
from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

import agentlightning as agl

agl.setup_logging(apply_to=[__name__])

logger = logging.getLogger(__name__)

try:
    from filelock import FileLock
except ImportError:

    class FileLock:
        def __init__(self, path, timeout=30):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass


# ============================================================================
# Rollout Logger for JSONL
# ============================================================================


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
    # 确保目录存在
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

            logger.info(f"📄 Rollout data saved to: {save_path}")

    except Exception as e:
        logger.error(f"❌ Failed to save rollout data: {e}")
        # 尝试保存到备份文件
        backup_path = save_path + f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        try:
            with open(backup_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rollout_data, ensure_ascii=False) + "\n")
            logger.info(f"✅ Backup saved to: {backup_path}")
        except Exception as backup_error:
            logger.error(f"❌ Failed to save backup: {backup_error}")


# ============================================================================
# Prompt Templates
# ============================================================================

QUESTION_GENERATION_SYSTEM_PROMPT = """
你是一位经验丰富的小学和初中数学教师，擅长设计情景化的数学题目。你能够根据教师的需求，创作出既有教育价值又能激发学生兴趣的数学题目。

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
（给出如何在课堂上使用本题的建议，包括可能的拓展方向）
""".strip()


QUESTION_GENERATION_PROMPT = ChatPromptTemplate(
    [
        ("system", QUESTION_GENERATION_SYSTEM_PROMPT),
        (
            "user",
            """## 教师需求 ##
{question}

请根据以上需求，设计一道高质量的情景化数学题目。确保：
1. 题干清晰准确，无歧义
2. 情境生动有趣，与知识点紧密相关
3. 解析详细完整，有教学引导性
4. 具有良好的教学适用性
5. 体现正向价值观引导""",
        ),
    ]
)


# ============================================================================
# State Definition
# ============================================================================


class State(MessagesState):
    question: str  # 教师需求
    response: str  # 生成的题目
    num_turns: int  # 轮次
    messages: list[AnyMessage]


# ============================================================================
# Question Generation Agent
# ============================================================================


class QuestionGenerationAgent:
    def __init__(
        self,
        max_turns: int = 3,
        debug: bool = False,
        endpoint: str | None = None,
        verl_replacement: Dict[str, Any] | None = None,
        response_truncate: int = 4096,
    ):
        self.debug = debug
        self.max_turns = max_turns
        self.response_truncate = response_truncate

        if verl_replacement is not None:
            self.model_name: str = verl_replacement["model"]
            assert endpoint is not None
            self.llm = init_chat_model(
                self.model_name,
                model_provider="openai",
                openai_api_base=endpoint,
                openai_api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
                temperature=verl_replacement["temperature"],
                max_retries=0,
                max_tokens=4096,
            )
        else:
            self.model_name: str = os.environ.get("MODEL", "gpt-4.1-mini")
            self.llm = init_chat_model(
                self.model_name,
                model_provider="openai",
                openai_api_base=endpoint or os.environ.get("OPENAI_API_BASE"),
                openai_api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
                temperature=0,
                max_retries=1,
                max_tokens=4096,
            )

    def invoke_prompt(self, prompt: Any) -> AnyMessage:
        if self.debug:
            for message in prompt.messages:
                termcolor.cprint(message.pretty_repr(), "blue")

        try:
            result = self.llm.invoke(prompt)
        except Exception as e:
            logger.error(f"Failed to invoke prompt: {e}")
            result = self.llm.invoke([HumanMessage(content="请生成一道简单的数学应用题。")])

        if self.debug:
            termcolor.cprint(result.pretty_repr(), "green")

        return result  # type: ignore

    def truncate_response(self, response: str) -> str:
        """截断过长的回复"""
        if len(response) > self.response_truncate:
            return response[: self.response_truncate] + "\n... (内容已截断)"
        return response

    def generate_question(self, state: State) -> State:
        """生成情景化题目"""
        prompt: Any = QUESTION_GENERATION_PROMPT.invoke({"question": state["question"]})
        result = self.invoke_prompt(prompt)

        return {
            **state,
            "response": result.content,  # type: ignore
            "num_turns": 1,
            "messages": [*prompt.messages, result],
        }

    def graph(self) -> CompiledStateGraph:
        builder = StateGraph(State)

        builder.add_node("generate_question", self.generate_question)  # type: ignore
        builder.add_edge(START, "generate_question")
        builder.add_edge("generate_question", END)

        return builder.compile()  # type: ignore


# ============================================================================
# JSON Extraction (Robust)
# ============================================================================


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

    # 方法4: 尝试提取key-value对
    score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]
    extracted = {}
    for key in score_keys:
        patterns = [
            rf'["\']?{key}["\']?\s*[:：]\s*(\d+(?:\.\d+)?)',
            rf"{key}\s*[:：]\s*(\d+(?:\.\d+)?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    extracted[key] = float(match.group(1))
                    break
                except ValueError:
                    continue

    if len(extracted) >= 3:
        return extracted

    return None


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


# ============================================================================
# Evaluation
# ============================================================================


def evaluate_question_generation(
    response: str,
    question: str,
    raise_on_error: bool = False,
    save_path: str = "question_evaluation_results.json",
) -> Dict[str, Any]:
    """
    使用外部API评估情景化出题质量

    Args:
        response: 生成的题目内容
        question: 教师需求
        raise_on_error: 是否在出错时抛出异常
        save_path: 保存结果的JSON文件路径

    返回:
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
    api_base = "https://gego88hcqac8cgm5jh8jacgjbhoba8mj.openapi-qb-ai.sii.edu.cn/v1"
    api_key = "xwmyrxGRGl9xu6DgyPBEcvTvwGkuEQAopB/ARfWbi8I="
    model = "QwQ-32B"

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

    score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]

    DEFAULT_SCORE = 3.0

    default_result = {key: {"score": DEFAULT_SCORE, "reason": "评估失败，使用默认分数"} for key in score_keys}
    default_result["total_score"] = DEFAULT_SCORE * len(score_keys)
    default_result["normalized_score"] = DEFAULT_SCORE / 5.0
    default_result["raw_response"] = ""

    try:
        with httpx.Client(timeout=120.0) as client:
            response_api = client.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": evaluation_prompt}],
                    "temperature": 0,
                    "max_tokens": 10000,
                },
            )
            response_api.raise_for_status()
            api_result = response_api.json()

            content = api_result["choices"][0]["message"]["content"]
            logger.debug(f"API Response: {content}")

            extracted = extract_json_with_reasons(content)
            json_data = extract_json_from_text(content)
            result = {"raw_response": content}
            total_score = 0

            for key in score_keys:
                score = DEFAULT_SCORE
                reason = "未能提取到评分，使用默认分数"

                if json_data and key in json_data:
                    value = json_data[key]
                    if isinstance(value, dict):
                        extracted_score = value.get("score", value.get("分数", None))
                        if extracted_score is not None:
                            score = float(extracted_score)
                            reason = value.get("reason", value.get("原因", "已提取分数"))
                    elif isinstance(value, (int, float)):
                        score = float(value)
                        reason = "已提取分数"
                        if key in extracted.get("reasons", {}):
                            reason = extracted["reasons"][key]

                score = max(0, min(5, score))
                total_score += score
                result[key] = {"score": score, "reason": reason}

            max_possible = len(score_keys) * 5
            result["total_score"] = total_score
            result["normalized_score"] = total_score / max_possible

            save_evaluation_result(
                save_path=save_path,
                question=question,
                response=response,
                raw_response=content,
                total_score=total_score,
                normalized_score=result["normalized_score"],
                detailed_scores={key: result[key] for key in score_keys},
                error=None,
            )

            return result

    except httpx.TimeoutException as e:
        error_msg = f"API request timeout: {str(e)}"
        logger.error(error_msg)
        save_evaluation_result(
            save_path=save_path,
            question=question,
            response=response,
            raw_response="",
            total_score=default_result["total_score"],
            normalized_score=default_result["normalized_score"],
            detailed_scores={key: default_result[key] for key in score_keys},
            error=error_msg,
        )
        if raise_on_error:
            raise
        return default_result

    except httpx.HTTPStatusError as e:
        error_msg = f"HTTP error: {str(e)}"
        logger.error(error_msg)
        save_evaluation_result(
            save_path=save_path,
            question=question,
            response=response,
            raw_response="",
            total_score=default_result["total_score"],
            normalized_score=default_result["normalized_score"],
            detailed_scores={key: default_result[key] for key in score_keys},
            error=error_msg,
        )
        if raise_on_error:
            raise
        return default_result

    except Exception as e:
        error_msg = f"Error evaluating question generation: {str(e)}"
        logger.error(error_msg)
        save_evaluation_result(
            save_path=save_path,
            question=question,
            response=response,
            raw_response="",
            total_score=default_result["total_score"],
            normalized_score=default_result["normalized_score"],
            detailed_scores={key: default_result[key] for key in score_keys},
            error=error_msg,
        )
        if raise_on_error:
            raise
        return default_result


def save_evaluation_result(
    save_path: str,
    question: str,
    response: str,
    raw_response: str,
    total_score: float,
    normalized_score: float,
    detailed_scores: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """
    以追加方式将评估结果保存到JSON文件
    """
    record = {
        "id": None,
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "response": response,
        "raw_response": raw_response,
        "total_score": total_score,
        "normalized_score": normalized_score,
        "detailed_scores": detailed_scores,
        "error": error,
    }

    lock_path = save_path + ".lock"
    lock = FileLock(lock_path, timeout=30)

    try:
        with lock:
            existing_data = []
            if os.path.exists(save_path):
                try:
                    with open(save_path, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content:
                            existing_data = json.loads(content)
                            if not isinstance(existing_data, list):
                                existing_data = [existing_data]
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse existing JSON file: {save_path}, starting fresh")
                    existing_data = []
                except Exception as e:
                    logger.warning(f"Error reading existing file: {e}, starting fresh")
                    existing_data = []

            record["id"] = len(existing_data) + 1
            existing_data.append(record)

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)

            logger.info(f"Evaluation result saved to {save_path}, record ID: {record['id']}")

    except Exception as e:
        logger.error(f"Failed to save evaluation result: {e}")
        backup_path = save_path + f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump([record], f, ensure_ascii=False, indent=2)
            logger.info(f"Backup saved to {backup_path}")
        except Exception as backup_error:
            logger.error(f"Failed to save backup: {backup_error}")


# ============================================================================
# Lit Agent for Agent-Lightning
# ============================================================================


class LitQuestionGenerationAgent(agl.LitAgent[Dict[str, Any]]):
    def __init__(
        self,
        trained_agents: Optional[str] = r"generate_question",
        val_temperature: Optional[float] = None,
        max_turns: int = 3,
        response_truncate: int = 4096,
        rollout_log_path: Optional[str] = "rollouts_log.jsonl",
    ) -> None:
        super().__init__(trained_agents=trained_agents)
        self.val_temperature = val_temperature
        self.max_turns = max_turns
        self.response_truncate = response_truncate
        self.rollout_log_path = rollout_log_path

    def rollout(
        self,
        task: Dict[str, Any],
        resources: agl.NamedResources,
        rollout: agl.Rollout,
    ) -> float | None:
        question = task["question"]
        start_time = time.time()
        llm: agl.LLM = cast(agl.LLM, resources["main_llm"])

        rollout_id = rollout.rollout_id
        mode = rollout.mode  # "train" or "val"

        # ============================================================================
        # 🎯 开始：打印详细日志
        # ============================================================================
        logger.info("")
        logger.info("=" * 100)
        logger.info(f"🚀 [Rollout {rollout_id}] Mode: {mode.upper()}")
        logger.info("=" * 100)
        logger.info(f"📝 [Rollout {rollout_id}] Teacher's Request: {question}")
        logger.info("")

        agent = QuestionGenerationAgent(
            max_turns=self.max_turns,
            response_truncate=self.response_truncate,
            debug=False,
            endpoint=llm.get_base_url(rollout.rollout_id, rollout.attempt.attempt_id),
            verl_replacement=(
                {"model": llm.model, **llm.sampling_parameters}
                if rollout.mode == "train"
                else {
                    "model": llm.model,
                    "temperature": (
                        self.val_temperature
                        if self.val_temperature is not None
                        else llm.sampling_parameters.get("temperature", 0.0)
                    ),
                }
            ),
        ).graph()

        try:
            handler = self.tracer.get_langchain_handler()
            result = agent.invoke(
                {"question": question},
                {"callbacks": [handler] if handler else [], "recursion_limit": 100},
            )
        except Exception as e:
            logger.exception(f"❌ [Rollout {rollout_id}] Error during agent invocation: {e}")
            return None

        response = result.get("response", "")

        # ============================================================================
        # 📤 打印生成的题目（完整输出）
        # ============================================================================
        logger.info("")
        logger.info("-" * 100)
        logger.info(f"📤 [Rollout {rollout_id}] GENERATED QUESTION (RAW OUTPUT):")
        logger.info("-" * 100)
        logger.info("")
        logger.info(response)
        logger.info("")
        logger.info("-" * 100)
        logger.info("")

        end_time_rollout = time.time()

        # ============================================================================
        # 🔍 评估并打印详细评分
        # ============================================================================
        logger.info(f"🔍 [Rollout {rollout_id}] Evaluating generated question...")
        scores = evaluate_question_generation(response, question, raise_on_error=False)
        reward = scores["normalized_score"]

        logger.info("")
        logger.info("=" * 100)
        logger.info(f"⭐ [Rollout {rollout_id}] EVALUATION RESULTS:")
        logger.info("=" * 100)

        # 打印每个维度的详细评分
        score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]
        for key in score_keys:
            if key in scores:
                score_info = scores[key]
                if isinstance(score_info, dict):
                    score = score_info.get("score", 0)
                    reason = score_info.get("reason", "N/A")
                    logger.info(f"  {key}: {score}/5.0")
                    logger.info(f"    Reason: {reason}")
                else:
                    logger.info(f"  {key}: {score_info}/5.0")

        logger.info("")
        logger.info(f"  📊 Total Score: {scores.get('total_score', 0):.2f}/25.0")
        logger.info(f"  🎯 Normalized Score: {reward:.4f}/1.0")
        logger.info(f"  💰 Final Reward: {reward:.4f}")

        # 打印原始评估响应（如果需要）
        if "raw_response" in scores and scores["raw_response"]:
            logger.info("")
            logger.info("📄 [Rollout {rollout_id}] Full Evaluation Response:")
            logger.info("-" * 100)
            logger.info(scores["raw_response"])
            logger.info("-" * 100)

        logger.info("=" * 100)
        logger.info("")

        end_time_eval = time.time()

        # ============================================================================
        # ⏱️ 打印时间统计
        # ============================================================================
        rollout_time = end_time_rollout - start_time
        eval_time = end_time_eval - end_time_rollout
        total_time = end_time_eval - start_time

        logger.info(f"⏱️  [Rollout {rollout_id}] Time Statistics:")
        logger.info(f"    Generation Time: {rollout_time:.2f} seconds")
        logger.info(f"    Evaluation Time: {eval_time:.2f} seconds")
        logger.info(f"    Total Time: {total_time:.2f} seconds")
        logger.info("")

        # ============================================================================
        # 📄 保存 Rollout 数据到 JSONL 文件
        # ============================================================================
        if self.rollout_log_path:
            rollout_data = {
                "rollout_id": rollout_id,
                "mode": mode,
                "rollout_timestamp": datetime.now().isoformat(),
                "task": {
                    "question": question,
                },
                "generation": {
                    "response": response,
                    "truncated": len(response) > self.response_truncate,
                    "response_length": len(response),
                },
                "evaluation": {
                    "scores": scores,
                    "reward": reward,
                    "total_score": scores.get("total_score", 0),
                    "normalized_score": reward,
                },
                "performance": {
                    "generation_time": rollout_time,
                    "evaluation_time": eval_time,
                    "total_time": total_time,
                },
                # 如果 scores 中有 raw_response，也保存
                "_metadata": {
                    "val_temperature": self.val_temperature,
                    "max_turns": self.max_turns,
                    "response_truncate": self.response_truncate,
                },
            }

            save_rollout_to_jsonl(rollout_data, self.rollout_log_path)

        return reward


# ============================================================================
# Debug and Testing
# ============================================================================


def test_json_extraction():
    """测试JSON提取函数"""
    print("=" * 60)
    print("Testing JSON Extraction")
    print("=" * 60)

    test_cases = [
        """{"题干质量": 5, "情境质量": 4, "解析质量": 5, "教学适用性": 4, "价值观引导": 3}""",
        """```json
{"题干质量": 5, "情境质量": 4, "解析质量": 5, "教学适用性": 4, "价值观引导": 3}
```""",
        """根据评分标准，我的评分如下：
{"题干质量": {"score": 5, "reason": "题干清晰明确"}, "情境质量": {"score": 4, "reason": "情境生动有趣"}}
以上是我的评分。""",
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Input: {test_case[:100]}...")
        result = extract_json_from_text(test_case)
        print(f"Result: {result}")
    print()


def debug_question_generation_agent():
    """调试函数"""
    test_data = [
        {
            "ID": 1,
            "question": "我需要一道关于三角形周长的基础题，考察学生对等边三角形特性的理解。题目要适合四年级下学期的学生课堂练习。",
        },
        {
            "ID": 2,
            "question": "我正在教授四年级学生大数的比较，希望能找一道结合生活实际的应用题来检测他们的掌握情况。难度中等即可。",
        },
        {
            "ID": 3,
            "question": "我正在寻找一道适合五年级学生的单位换算的题目，希望能整合时间和面积两个知识点的练习。题目最好是和生活实际相关的，难度可以稍高一点。",
        },
        {
            "ID": 4,
            "question": "我正给五年级学生讲解体积的概念，需要一道能够明确区分表面积、体积和容积概念的题目。希望题目能结合实际生活情境，帮助学生建立空间观念。",
        },
        {
            "ID": 5,
            "question": "我正在给七年级学生讲解平面直角坐标系的知识，想找一道有趣的坐标平移练习题。希望题目能融入生活情境，难度中等。",
        },
    ]

    print("=" * 80)
    print("Testing Question Generation Agent")
    print("=" * 80)

    for item in test_data[:2]:  # 只测试前2个样本
        print(f"\n--- Test Case {item['ID']} ---")
        print(f"Question: {item['question']}")

        agent = QuestionGenerationAgent(
            max_turns=2,
            debug=True,
            endpoint=os.environ.get("OPENAI_API_BASE"),
        ).graph()

        try:
            result = agent.invoke(
                {"question": item["question"]},
                {"recursion_limit": 50},
            )
            print(f"\nGenerated Question:\n{result['response'][:2000]}...")

            scores = evaluate_question_generation(result["response"], item["question"])
            print(f"\nScores: {json.dumps(scores, ensure_ascii=False, indent=2)}")

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()

    print("\n" + "=" * 80)


def debug_with_trainer():
    """使用Agent-Lightning Trainer进行调试"""
    test_data = [
        {
            "ID": 1,
            "question": "我需要一道关于三角形周长的基础题，考察学生对等边三角形特性的理解。题目要适合四年级下学期的学生课堂练习。",
        },
        {
            "ID": 2,
            "question": "我正在教授四年级学生大数的比较，希望能找一道结合生活实际的应用题来检测他们的掌握情况。难度中等即可。",
        },
    ]

    trainer = agl.Trainer(
        n_workers=1,
        initial_resources={
            "main_llm": agl.LLM(
                endpoint=os.environ.get("OPENAI_API_BASE", ""),
                model=os.environ.get("MODEL", "gpt-4.1-mini"),
                sampling_parameters={"temperature": 0.7},
            )
        },
    )
    trainer.dev(LitQuestionGenerationAgent(), test_data)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "--trainer":
            debug_with_trainer()
        elif sys.argv[1] == "--test-json":
            test_json_extraction()
    else:
        debug_question_generation_agent()
