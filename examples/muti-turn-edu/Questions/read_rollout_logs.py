#!/usr/bin/env python3
"""
读取和分析 Rollout JSONL 日志文件

Usage:
    python read_rollout_logs.py rollouts_log.jsonl                    # 显示所有 rollouts
    python read_rollout_logs.py rollouts_log.jsonl --count            # 统计 rollouts 数量
    python read_rollout_logs.py rollouts_log.jsonl --summary          # 显示摘要统计
    python read_rollout_logs.py rollouts_log.jsonl --filter train     # 只显示训练模式的 rollouts
    python read_rollout_logs.py rollouts_log.jsonl --rollout-id 5     # 显示特定 rollout
    python read_rollout_logs.py rollouts_log.jsonl --top-k 10         # 显示奖励最高的 10 个
    python read_rollout_logs.py rollouts_log.jsonl --bottom-k 10      # 显示奖励最低的 10 个
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional


def load_rollouts(file_path: str) -> List[Dict[str, Any]]:
    """加载 JSONL 文件中的所有 rollouts"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    rollouts = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rollouts.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse line: {e}")

    return rollouts


def print_rollout(rollout: Dict[str, Any], detailed: bool = False):
    """打印单个 rollout 的信息"""
    print("=" * 100)
    print(f"🚀 Rollout ID: {rollout['rollout_id']} | Mode: {rollout['mode'].upper()}")
    print(f"⏰ Timestamp: {rollout['rollout_timestamp']}")
    print("-" * 100)

    # 任务
    print(f"📝 Task Question: {rollout['task']['question']}")
    print()

    # 生成的题目
    response = rollout['generation']['response']
    response_length = rollout['generation']['response_length']
    print(f"📤 Generated Question ({response_length} chars):")
    print(response[:500] if not detailed else response)
    if not detailed and len(response) > 500:
        print(f"... ({len(response) - 500} more chars)")
    print()

    # 评估结果
    eval_data = rollout['evaluation']
    reward = eval_data['reward']
    total_score = eval_data['total_score']

    print(f"⭐ Evaluation Results:")
    print(f"   📊 Total Score: {total_score:.2f}/25.0")
    print(f"   🎯 Normalized Score: {reward:.4f}/1.0")
    print(f"   💰 Final Reward: {reward:.4f}")
    print()

    # 详细评分
    if detailed and 'scores' in eval_data:
        scores = eval_data['scores']
        score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]
        print("   Detailed Scores:")
        for key in score_keys:
            if key in scores:
                score_info = scores[key]
                if isinstance(score_info, dict):
                    score = score_info.get("score", 0)
                    reason = score_info.get("reason", "N/A")
                    print(f"     {key}: {score}/5.0 - {reason}")
                else:
                    print(f"     {key}: {score_info}/5.0")
        print()

    # 性能统计
    perf = rollout['performance']
    print(f"⏱️  Performance:")
    print(f"    Generation: {perf['generation_time']:.2f}s")
    print(f"    Evaluation: {perf['evaluation_time']:.2f}s")
    print(f"    Total: {perf['total_time']:.2f}s")

    print()


def show_summary(rollouts: List[Dict[str, Any]]):
    """显示统计摘要"""
    if not rollouts:
        print("No rollouts found.")
        return

    print("=" * 100)
    print("📊 ROLLOUT STATISTICS SUMMARY")
    print("=" * 100)

    # 基本统计
    total_rollouts = len(rollouts)
    train_count = sum(1 for r in rollouts if r['mode'] == 'train')
    val_count = sum(1 for r in rollouts if r['mode'] == 'val')

    print(f"📈 Total Rollouts: {total_rollouts}")
    print(f"   Train: {train_count}")
    print(f"   Validation: {val_count}")
    print()

    # 奖励统计
    rewards = [r['evaluation']['reward'] for r in rollouts]
    total_scores = [r['evaluation']['total_score'] for r in rollouts]

    print(f"💰 Reward Statistics:")
    print(f"   Mean Reward: {sum(rewards) / len(rewards):.4f}")
    print(f"   Min Reward: {min(rewards):.4f}")
    print(f"   Max Reward: {max(rewards):.4f}")
    print(f"   Mean Total Score: {sum(total_scores) / len(total_scores):.2f}/25.0")
    print()

    # 时间统计
    total_times = [r['performance']['total_time'] for r in rollouts]
    gen_times = [r['performance']['generation_time'] for r in rollouts]
    eval_times = [r['performance']['evaluation_time'] for r in rollouts]

    print(f"⏱️  Time Statistics:")
    print(f"   Mean Total Time: {sum(total_times) / len(total_times):.2f}s")
    print(f"   Mean Generation Time: {sum(gen_times) / len(gen_times):.2f}s")
    print(f"   Mean Evaluation Time: {sum(eval_times) / len(eval_times):.2f}s")
    print()

    # 响应长度统计
    resp_lengths = [r['generation']['response_length'] for r in rollouts]
    print(f"📝 Response Length Statistics:")
    print(f"   Mean Length: {sum(resp_lengths) / len(resp_lengths):.0f} chars")
    print(f"   Min Length: {min(resp_lengths)} chars")
    print(f"   Max Length: {max(resp_lengths)} chars")
    print()

    # Top K
    sorted_by_reward = sorted(rollouts, key=lambda x: x['evaluation']['reward'], reverse=True)
    print(f"🏆 Top 5 Rollouts (by reward):")
    for i, r in enumerate(sorted_by_reward[:5], 1):
        rid = r['rollout_id']
        reward = r['evaluation']['reward']
        print(f"   {i}. Rollout {rid}: {reward:.4f}")
    print()

    print(f"📉 Bottom 5 Rollouts (by reward):")
    for i, r in enumerate(sorted_by_reward[-5:], 1):
        rid = r['rollout_id']
        reward = r['evaluation']['reward']
        print(f"   {i}. Rollout {rid}: {reward:.4f}")
    print()

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Read and analyze rollout logs in JSONL format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("file", help="Path to the JSONL log file")
    parser.add_argument("--count", action="store_true", help="Show count of rollouts")
    parser.add_argument("--summary", action="store_true", help="Show detailed statistics summary")
    parser.add_argument("--filter", choices=["train", "val"], help="Filter by mode")
    parser.add_argument("--rollout-id", type=int, help="Show specific rollout by ID")
    parser.add_argument("--top-k", type=int, help="Show top K rollouts by reward")
    parser.add_argument("--bottom-k", type=int, help="Show bottom K rollouts by reward")
    parser.add_argument("--detailed", action="store_true", help="Show detailed output")

    args = parser.parse_args()

    # 加载 rollouts
    rollouts = load_rollouts(args.file)

    if args.count:
        print(f"Total rollouts: {len(rollouts)}")
        return

    if args.summary:
        show_summary(rollouts)
        return

    # 过滤
    if args.filter:
        rollouts = [r for r in rollouts if r['mode'] == args.filter]

    # 排序
    if args.top_k:
        rollouts = sorted(rollouts, key=lambda x: x['evaluation']['reward'], reverse=True)[:args.top_k]
    elif args.bottom_k:
        rollouts = sorted(rollouts, key=lambda x: x['evaluation']['reward'])[:args.bottom_k]

    # 显示特定 rollout
    if args.rollout_id is not None:
        rollouts = [r for r in rollouts if r['rollout_id'] == args.rollout_id]
        if not rollouts:
            print(f"Rollout {args.rollout_id} not found.")
            return

    # 显示所有选中的 rollouts
    print(f"\n📄 Found {len(rollouts)} rollouts\n")
    for i, rollout in enumerate(rollouts, 1):
        print_rollout(rollout, detailed=args.detailed)


if __name__ == "__main__":
    main()