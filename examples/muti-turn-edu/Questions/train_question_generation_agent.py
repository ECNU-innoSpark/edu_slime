# Copyright (c) 2024. All rights reserved.

"""Train a Question Generation Agent for Scenario-based Math Problems using Agent-lightning.

This script trains a Qwen-2.5-7B-Instruct model on 8 GPUs for scenario-based math question generation.

Usage:
    python train_question_generation_agent.py              # 默认训练
    python train_question_generation_agent.py --dev        # 开发模式（快速测试）
    python train_question_generation_agent.py --evaluate   # 评估模式
    python train_question_generation_agent.py --config custom_config.yaml  # 使用自定义配置
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml
from question_generation_agent import LitQuestionGenerationAgent

import agentlightning as agl

# ============================================================================
# 8卡 H200 训练配置 (Qwen-2.5-7B-Instruct)
# ============================================================================

RL_TRAINING_CONFIG: Dict[str, Any] = {
    "algorithm": {
        "adv_estimator": "grpo",
        "use_kl_in_reward": False,
    },
    "data": {
        "train_files": "train.json",
        "val_files": "val.json",
        "train_batch_size": 8,
        "max_prompt_length": 2048,
        "max_response_length": 4096,
        "truncation": "error",
    },
    "actor_rollout_ref": {
        "rollout": {
            "tensor_model_parallel_size": 4,  # TP=4，vLLM 推理用 4 卡
            "n": 8,  # 每个样本生成 8 个 rollout
            "log_prob_micro_batch_size_per_gpu": 8,
            "multi_turn": {"format": "hermes"},
            "name": "vllm",
            "gpu_memory_utilization": 0.80,
            "engine_kwargs": {
                "vllm": {
                    "enable_auto_tool_choice": True,
                    "tool_call_parser": "hermes",
                    "max_num_seqs": 8,
                }
            },
        },
        "actor": {
            "ppo_mini_batch_size": 32,
            "ppo_micro_batch_size_per_gpu": 4,
            "optim": {"lr": 5e-7},
            "use_kl_loss": False,
            "kl_loss_coef": 0.0,
            "entropy_coeff": 0,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.28,
            "fsdp_config": {
                "param_offload": False,
                "optimizer_offload": False,
            },
        },
        "ref": {
            "log_prob_micro_batch_size_per_gpu": 8,
            "fsdp_config": {
                "param_offload": False,
            },
        },
        "model": {
            "path": "/inspire/hdd/project/ai4education/bishuzhen-CZXS24220022/agent-lightning/examples/jiaoan/Qwen/Qwen2.5-7B-Instruct",
            "use_remove_padding": True,
            "enable_gradient_checkpointing": True,
        },
    },
    "trainer": {
        "n_gpus_per_node": 8,
        "nnodes": 1,
        "val_before_train": True,
        "critic_warmup": 0,
        "logger": ["console", "tensorboard"],
        "project_name": "AgentLightning-QuestionGeneration3",
        "experiment_name": "question_generation_qwen7b_8gpu3",
        "test_freq": 20,
        "total_epochs": 3,
        "save_freq": 10,
        "save_path": "checkpoints/question_generation3",
    },
}


# ============================================================================
# 小规模配置（用于调试或资源有限的情况）
# ============================================================================

SMALL_CONFIG: Dict[str, Any] = {
    "algorithm": {
        "adv_estimator": "grpo",
        "use_kl_in_reward": False,
    },
    "data": {
        "train_files": "question_train.json",
        "val_files": "question_val.json",
        "train_batch_size": 4,
        "max_prompt_length": 1024,
        "max_response_length": 2048,
        "truncation": "error",
    },
    "actor_rollout_ref": {
        "rollout": {
            "tensor_model_parallel_size": 2,
            "n": 4,
            "log_prob_micro_batch_size_per_gpu": 4,
            "multi_turn": {"format": "hermes"},
            "name": "vllm",
            "gpu_memory_utilization": 0.70,
            "engine_kwargs": {
                "vllm": {
                    "enable_auto_tool_choice": True,
                    "tool_call_parser": "hermes",
                    "max_num_seqs": 4,
                }
            },
        },
        "actor": {
            "ppo_mini_batch_size": 8,
            "ppo_micro_batch_size_per_gpu": 2,
            "optim": {"lr": 1e-6},
            "use_kl_loss": False,
            "kl_loss_coef": 0.0,
            "entropy_coeff": 0,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.28,
            "fsdp_config": {
                "param_offload": True,
                "optimizer_offload": True,
            },
        },
        "ref": {
            "log_prob_micro_batch_size_per_gpu": 4,
            "fsdp_config": {
                "param_offload": True,
            },
        },
        "model": {
            "path": "/inspire/hdd/project/ai4education/bishuzhen-CZXS24220022/agent-lightning/examples/jiaoan/Qwen/Qwen2.5-7B-Instruct",
            "use_remove_padding": True,
            "enable_gradient_checkpointing": True,
        },
    },
    "trainer": {
        "n_gpus_per_node": 4,
        "nnodes": 1,
        "val_before_train": True,
        "critic_warmup": 0,
        "logger": ["console"],
        "project_name": "AgentLightning-QuestionGeneration-Small",
        "experiment_name": "question_generation_small",
        "test_freq": 10,
        "total_epochs": 1,
        "save_freq": 5,
        "save_path": "checkpoints/question_generation_small",
    },
}


# ============================================================================
# 数据加载与预处理
# ============================================================================


def load_data(file_path: str) -> List[Dict[str, Any]]:
    """加载 JSON 数据文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 确保数据格式正确
    validated_data = []
    for i, item in enumerate(data):
        if "question" not in item:
            print(f"Warning: Item {i} missing 'question' field, skipping...")
            continue
        validated_data.append(item)

    return validated_data


def create_sample_data() -> None:
    """创建示例数据文件（用于测试）"""

    train_data = [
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
            "question": "我正给五年级学生讲解体积的概念，需要一道能够明确区分表面积、体积和容积概念的题目。希望题目能结合实际生活情境。",
        },
        {"ID": 5, "question": "我想为五年级学生设计一道结合生活实际的比例计算题，需要同时考察分数运算和小数应用题。"},
        {
            "ID": 6,
            "question": "我正在给七年级学生讲解角度的基本概念和比较，需要一道生活化的几何题来帮助学生理解角的和差关系。",
        },
        {
            "ID": 7,
            "question": "我需要一道八年级统计与概率单元的练习题，要考察学生对平均数概念的理解和应用。题目最好有实际生活背景。",
        },
        {"ID": 8, "question": "我正在教授七年级学生平面直角坐标系的知识，想找一道有趣的坐标平移练习题。"},
        {"ID": 9, "question": "我正在教授七年级上学期正数与负数的概念，需要一道能够生动体现正负数实际应用的题目。"},
        {"ID": 10, "question": "同学们最近在学习平行线的判定，我想要一道七年级的选择题来检测他们对平行线概念的理解。"},
    ]

    val_data = [
        {"ID": 1, "question": "我需要一道关于分数加减法的题目，适合四年级学生，要有生活情境。"},
        {"ID": 2, "question": "请帮我设计一道关于速度、时间、路程关系的应用题，适合六年级学生。"},
        {"ID": 3, "question": "我想要一道关于一元一次方程的应用题，适合七年级学生，难度中等。"},
    ]

    # 保存数据
    with open("question_train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    with open("question_val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    print("Sample data files created:")
    print(f"  - question_train.json ({len(train_data)} samples)")
    print(f"  - question_val.json ({len(val_data)} samples)")


def load_config(config_path: str) -> Dict[str, Any]:
    """从 YAML 文件加载配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并配置字典"""
    result = base_config.copy()

    for key, value in override_config.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value

    return result


# ============================================================================
# 训练函数
# ============================================================================


def train(config: Dict[str, Any], resume_from: Optional[str] = None) -> None:
    """训练 Question Generation Agent"""

    # 设置实验名称（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config["trainer"]["experiment_name"] = f"question_generation_{timestamp}"

    # 如果恢复训练，更新模型路径
    if resume_from:
        config["actor_rollout_ref"]["model"]["path"] = resume_from
        config["trainer"]["experiment_name"] = f"question_generation_resumed_{timestamp}"

    # 创建 Agent
    agent = LitQuestionGenerationAgent(
        trained_agents=r"generate_question",
        max_turns=1,
        response_truncate=4096,
    )

    # 创建算法
    algorithm = agl.VERL(config)

    # 创建训练器
    trainer = agl.Trainer(
        n_runners=5,
        algorithm=algorithm,
    )

    # 加载数据
    train_data = load_data(config["data"]["train_files"])
    val_data = load_data(config["data"]["val_files"])

    print("=" * 70)
    print("Question Generation Agent Training")
    print("=" * 70)
    print(f"Model:            {config['actor_rollout_ref']['model']['path']}")
    print(f"GPUs:             {config['trainer']['n_gpus_per_node']}")
    print(f"Nodes:            {config['trainer']['nnodes']}")
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Batch size:       {config['data']['train_batch_size']}")
    print(f"Epochs:           {config['trainer']['total_epochs']}")
    print(f"Learning rate:    {config['actor_rollout_ref']['actor']['optim']['lr']}")
    print(f"Rollouts per sample: {config['actor_rollout_ref']['rollout']['n']}")
    print(f"Experiment:       {config['trainer']['experiment_name']}")
    print(f"Save path:        {config['trainer']['save_path']}")
    if resume_from:
        print(f"Resuming from:    {resume_from}")
    print("=" * 70)

    # 确保保存目录存在
    os.makedirs(config["trainer"]["save_path"], exist_ok=True)

    # 保存当前配置
    config_save_path = os.path.join(config["trainer"]["save_path"], f"config_{timestamp}.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"Config saved to: {config_save_path}")

    # 开始训练
    trainer.fit(agent, train_dataset=train_data, val_dataset=val_data)


def dev_mode(config: Dict[str, Any]) -> None:
    """开发模式：快速测试"""

    agent = LitQuestionGenerationAgent(
        max_turns=1,
        response_truncate=4096,
    )

    # 获取 API 端点
    endpoint = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
    model = os.environ.get("MODEL", "gpt-4.1-mini")

    trainer = agl.Trainer(
        n_workers=1,
        initial_resources={
            "main_llm": agl.LLM(
                endpoint=endpoint,
                model=model,
                sampling_parameters={"temperature": 0.7},
            )
        },
    )

    # 检查是否存在数据文件
    val_file = config["data"]["val_files"]
    if not os.path.exists(val_file):
        print(f"Validation file not found: {val_file}")
        print("Creating sample data files...")
        create_sample_data()

    # 只用少量数据测试
    val_data = load_data(val_file)[:3]

    print("=" * 70)
    print("Development Mode - Quick Test")
    print("=" * 70)
    print(f"API Endpoint: {endpoint}")
    print(f"Model:        {model}")
    print(f"Testing with {len(val_data)} samples")
    print("=" * 70)

    trainer.dev(agent, val_data)


def evaluate(config: Dict[str, Any], checkpoint_path: Optional[str] = None, output_path: Optional[str] = None) -> None:
    """评估模式"""

    if checkpoint_path:
        config["actor_rollout_ref"]["model"]["path"] = checkpoint_path

    agent = LitQuestionGenerationAgent(
        max_turns=1,
        response_truncate=4096,
        val_temperature=0.0,  # 评估时使用贪婪解码
    )

    algorithm = agl.VERL(config)
    trainer = agl.Trainer(
        n_runners=5,
        algorithm=algorithm,
    )

    val_data = load_data(config["data"]["val_files"])

    print("=" * 70)
    print("Evaluation Mode")
    print("=" * 70)
    print(f"Model: {config['actor_rollout_ref']['model']['path']}")
    print(f"Evaluating on {len(val_data)} samples")
    if output_path:
        print(f"Results will be saved to: {output_path}")
    print("=" * 70)

    results = trainer.evaluate(agent, val_dataset=val_data)

    # 保存评估结果
    if output_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_path if output_path.endswith(".json") else f"{output_path}/eval_results_{timestamp}.json"
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Evaluation results saved to: {output_file}")


def benchmark(config: Dict[str, Any]) -> None:
    """基准测试：比较不同配置的性能"""

    print("=" * 70)
    print("Benchmark Mode")
    print("=" * 70)

    # 测试不同的 temperature 设置
    temperatures = [0.0, 0.3, 0.5, 0.7, 1.0]

    agent_base = LitQuestionGenerationAgent(
        max_turns=1,
        response_truncate=4096,
    )

    endpoint = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")
    model = os.environ.get("MODEL", "gpt-4.1-mini")

    val_file = config["data"]["val_files"]
    if not os.path.exists(val_file):
        create_sample_data()

    val_data = load_data(val_file)[:5]  # 使用少量样本

    results = {}

    for temp in temperatures:
        print(f"\nTesting temperature = {temp}")

        trainer = agl.Trainer(
            n_workers=1,
            initial_resources={
                "main_llm": agl.LLM(
                    endpoint=endpoint,
                    model=model,
                    sampling_parameters={"temperature": temp},
                )
            },
        )

        try:
            # 运行评估
            scores = []
            for item in val_data:
                result = trainer.dev(agent_base, [item])
                if result:
                    scores.append(result)

            avg_score = sum(scores) / len(scores) if scores else 0
            results[temp] = {
                "avg_score": avg_score,
                "num_samples": len(scores),
            }
            print(f"  Average score: {avg_score:.4f}")
        except Exception as e:
            print(f"  Error: {e}")
            results[temp] = {"error": str(e)}

    print("\n" + "=" * 70)
    print("Benchmark Results")
    print("=" * 70)
    for temp, result in results.items():
        if "error" in result:
            print(f"Temperature {temp}: Error - {result['error']}")
        else:
            print(f"Temperature {temp}: Avg Score = {result['avg_score']:.4f}")


# ============================================================================
# 主函数
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Question Generation Agent for Scenario-based Math Problems",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 默认训练（8卡配置）
  python train_question_generation_agent.py

  # 开发模式（快速测试）
  python train_question_generation_agent.py --dev

  # 使用小规模配置
  python train_question_generation_agent.py --small

  # 评估模式
  python train_question_generation_agent.py --evaluate --checkpoint /path/to/checkpoint

  # 使用自定义配置
  python train_question_generation_agent.py --config custom_config.yaml

  # 创建示例数据
  python train_question_generation_agent.py --create-sample-data
        """,
    )

    # 模式选择
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dev",
        action="store_true",
        help="Run in development mode (quick test with API)",
    )
    mode_group.add_argument(
        "--evaluate",
        action="store_true",
        help="Run evaluation on validation set",
    )
    mode_group.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark tests with different configurations",
    )
    mode_group.add_argument(
        "--create-sample-data",
        action="store_true",
        help="Create sample data files for testing",
    )

    # 配置选项
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom YAML configuration file",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use small configuration (fewer resources)",
    )

    # 数据选项
    parser.add_argument(
        "--train-file",
        type=str,
        default=None,
        help="Training data file path (JSON)",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=None,
        help="Validation data file path (JSON)",
    )

    # 训练选项
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path for evaluation or resuming training",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint",
    )

    # 输出选项
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for evaluation results",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Path to save checkpoints",
    )

    # 模型选项
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the model",
    )
    parser.add_argument(
        "--n-gpus",
        type=int,
        default=None,
        help="Number of GPUs per node",
    )

    args = parser.parse_args()

    # 处理创建示例数据的请求
    if args.create_sample_data:
        create_sample_data()
        return

    # 选择基础配置
    if args.small:
        config = SMALL_CONFIG.copy()
    else:
        config = RL_TRAINING_CONFIG.copy()

    # 加载自定义配置文件
    if args.config:
        custom_config = load_config(args.config)
        config = merge_configs(config, custom_config)

    # 应用命令行参数覆盖
    if args.train_file:
        config["data"]["train_files"] = args.train_file
    if args.val_file:
        config["data"]["val_files"] = args.val_file
    if args.epochs:
        config["trainer"]["total_epochs"] = args.epochs
    if args.batch_size:
        config["data"]["train_batch_size"] = args.batch_size
    if args.lr:
        config["actor_rollout_ref"]["actor"]["optim"]["lr"] = args.lr
    if args.save_path:
        config["trainer"]["save_path"] = args.save_path
    if args.model_path:
        config["actor_rollout_ref"]["model"]["path"] = args.model_path
    if args.n_gpus:
        config["trainer"]["n_gpus_per_node"] = args.n_gpus

    # 执行相应模式
    if args.dev:
        dev_mode(config)
    elif args.evaluate:
        evaluate(config, args.checkpoint, args.output)
    elif args.benchmark:
        benchmark(config)
    else:
        train(config, args.resume)


if __name__ == "__main__":
    main()
