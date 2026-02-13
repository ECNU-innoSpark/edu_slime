#!/usr/bin/env python3
"""
Generate conversation training data in OpenAI messages format.

This script converts single-turn Q&A into multi-turn conversations
with natural user follow-ups and assistant adaptive responses.

Support multiple conversation formats:
1. Simple 2-turn Q&A with automatic clarification
2. Multi-turn Q&A with natural user feedback
3. Scenario-based educational dialogues
"""

import json
import random
from typing import List, Dict, Tuple, Optional


class ConversationGenerator:
    """
    Generate Role Content (OpenAI messages) format conversation data.

    Output format:
    [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."},
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ]
    """

    def __init__(self):
        # System prompt for educational assistant
        self.system_prompt = """你是一个耐心且专业的教育领域专家，擅长用通俗易懂的语言解释复杂概念。
当学生表示不理解时，你会用更详细的解释、具体的例子和生动的比喻来帮助理解。
你的回答应该：
1. 准确严谨，包含关键知识点
2. 层次清晰，先概述再细节
3. 适合学生当前的理解水平
4. 在追问时能给出更深入或更通俗的解释
5. 适度使用比喻、例子和图示说明
"""

        # Natural user follow-ups
        self.confused_follow_ups = [
            "我没听懂，可以再详细解释一下吗？",
            "还是不太明白，能用更简单的语言说吗？",
            "这个概念有点抽象，能举个例子吗？",
            "能不能用生活中的例子来说明？",
            "请问能详细讲讲[某某部分]吗？",
            "我还是有些困惑，能不能换个角度解释？",
            "这个概念和[另一个概念]有什么区别？",
            "能不能用更通俗的方式再说一遍？"
        ]

        self.understood_follow_ups = [
            "明白了，谢谢！那么[引申问题]呢？",
            "懂了。我还想问一下[相关话题]",
            "理解了。能不能再讲讲[深层话题]？",
            "讲得很清楚，我还想知道[应用场景]"
        ]

    def generate_basic_turn(self, question: str, answer: str,
                           force_confusion: bool = False,
                           max_turns: int = 3) -> List[Dict[str, str]]:
        """
        Generate multi-turn conversation from Q&A.

        Args:
            question: Initial user question
            answer: Assistant's complete answer
            force_confusion: Whether to enforce a "confusion" scenario
            max_turns: Maximum conversation turns

        Returns:
            List of message dicts
        """
        messages = []

        # 1. System message
        messages.append({
            "role": "system",
            "content": self.system_prompt
        })

        # 2. Initial user question
        messages.append({
            "role": "user",
            "content": question
        })

        # 3. Split answer into parts based on detail level
        # Strategy: First give concise answer, then expand upon follow-up
        if force_confusion or random.random() < 0.6:
            # 60% chance of confusion scenario

            # Initial concise response (first half of answer)
            initial_answer = self._split_answer(answer, part="first")
            messages.append({
                "role": "assistant",
                "content": initial_answer
            })

            # User follow-up (confused)
            confused_prompt = self._generate_confused_follow_up(question, answer)
            messages.append({
                "role": "user",
                "content": confused_prompt
            })

            # Assistant detailed response (second half + more details)
            detailed_answer = self._split_answer(answer, part="second")
            enhanced_answer = self._enhance_with_details(detailed_answer, question)
            messages.append({
                "role": "assistant",
                "content": enhanced_answer
            })

            # Optional: Third turn if user still confused or want more
            if max_turns >= 3 and random.random() < 0.4:
                if random.random() < 0.5:
                    # Still confused
                    second_follow_up = self._generate_confused_follow_up(question, answer, depth=2)
                    messages.append({
                        "role": "user",
                        "content": second_follow_up
                    })

                    # Assistant provides very detailed / alternative explanation
                    final_answer = self._generate_alternative_explanation(question, answer)
                    messages.append({
                        "role": "assistant",
                        "content": final_answer
                    })
                else:
                    # Understood, but want more
                    extended_prompt = self._generate_extended_question(question, answer)
                    messages.append({
                        "role": "user",
                        "content": extended_prompt
                    })

                    extended_answer = self._extend_scope(question, answer)
                    messages.append({
                        "role": "assistant",
                        "content": extended_answer
                    })

        else:
            # 40%: Smooth scenario - answer properly once
            messages.append({
                "role": "assistant",
                "content": answer
            })

            # User may ask follow-up anyway
            if max_turns >= 2 and random.random() < 0.5:
                extended_prompt = self._generate_extended_question(question, answer)
                messages.append({
                    "role": "user",
                    "content": extended_prompt
                })

                extended_answer = self._extend_scope(question, answer)
                messages.append({
                    "role": "assistant",
                    "content": extended_answer
                })

        return messages

    def _split_answer(self, answer: str, part: str = "first") -> str:
        """
        Split answer into first (concise) and second (detailed) parts.

        Strategy:
        - First part: Short overview, key point
        - Second part: Detailed explanation, examples
        """
        # Simple sentence-level split
        sentences = answer.split('。')

        if part == "first":
            # Take first 40-50% of sentences
            cutoff = max(1, len(sentences) // 2 - 1)
            return '。'.join(sentences[:cutoff]) + '。'
        else:
            # Take the rest
            cutoff = max(1, len(sentences) // 2 - 1)
            return '。'.join(sentences[cutoff:]) + '。'

    def _enhance_with_details(self, answer: str, question: str) -> str:
        """
        Add additional details, examples, analogies to basic answer.
        """
        # Simple enhancement strategy
        enhancements = [
            "\n\n让我用一个具体的例子来说明：",
            "\n\n换句话说：",
            "\n\n为了更好地理解，我们可以这样想：",
            "\n\n关键在于：",
            "\n\n这就像：",
            "\n\n从另一个角度看："
        ]

        if random.random() < 0.5:
            enhancement = random.choice(enhancements)
            # Add some common examples
            if "热胀冷缩" in answer:
                return answer + enhancement + "就像冬天水管会冻裂一样，材料在温度变化时会膨胀或收缩。"
            elif "摩擦力" in answer:
                return answer + enhancement + "想象一下在冰面上走路和在水泥地上走路的区别，冰面摩擦力小所以容易滑倒。"
            elif "惯性" in answer:
                return answer + enhancement + "公交车启动时，你的身体想保持静止状态，但脚被车带着往前走，所以会向后倾。"

        return answer + random.choice(enhancements) + "关键在于理解其内在机制。"

    def _generate_confused_follow_up(self, question: str, answer: str, depth: int = 1) -> str:
        """
        Generate user follow-up indicating confusion.
        """
        if depth == 1:
            follow_ups = [
                "我没听懂，可以再详细解释一下吗？",
                "还是不太明白，能用更简单的语言说吗？",
                "这个概念有点抽象，能举个例子吗？",
                "能不能用生活中的例子来说明？"
            ]
            return random.choice(follow_ups)
        else:
            # More specific confusion
            follow_ups = [
                "我还是有些困惑，[关键概念]到底是什么意思？",
                "能不能解释一下[某某术语]？",
                "这跟[相似概念]有什么区别吗？",
                "我还是不太理解为什么[某个点]，能再讲讲吗？"
            ]
            return random.choice(follow_ups)

    def _generate_extended_question(self, question: str, answer: str) -> str:
        """
        Generate user follow-up asking for related topic.
        """
        follow_ups = [
            "明白了，除了这个，还有哪些类似的应用？",
            "懂了。那么具体应该怎么做呢？",
            "理解了。有没有实际例子可以分享？",
            "讲得很清楚。我还想知道更多相关的知识。"
        ]
        return random.choice(follow_ups)

    def _generate_alternative_explanation(self, question: str, answer: str) -> str:
        """
        Generate alternative explanation approach.
        """
        return f"好的，让我换一个角度来解释。{answer}"

    def _extend_scope(self, question: str, answer: str) -> str:
        """
        Extend answer to cover related topics.
        """
        return answer + f"\n\n此外，这还引申到更广泛的应用领域。如果你理解了基本概念，可以进一步探索。"

    def serialize_messages_for_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        Convert messages list to string format for import into generate function.

        Format:
        system: ...content...
        user: ...content...
        assistant: ...content...
        """
        lines = []
        for msg in messages:
            role = msg['role']
            content = msg['content'].strip()
            lines.append(f"{role}: {content}")

        return "\n".join(lines)


def load_jsonl_data(filepath: str) -> List[Dict]:
    """
    Load existing JSONL dataset.
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def generate_conversation_dataset(
    input_file: str,
    output_file: str,
    n_samples: int = 100,
    conversation_per_question: int = 3,
    seed: int = 42
):
    """
    Generate conversation dataset from JSONL Q&A data.

    Args:
        input_file: Path to input JSONL with 'prompt' and 'answer'
        output_file: Path to output JSONL with conversations
        n_samples: Number of questions to use
        conversation_per_question: Number of conversation variants per question
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    print(f"Loading data from {input_file}")
    data = load_jsonl_data(input_file)
    print(f"Loaded {len(data)} questions")

    generator = ConversationGenerator()

    # Construct output dataset
    output_data = []

    for i, sample in enumerate(data[:n_samples]):
        print(f"Processing {i+1}/{min(n_samples, len(data))}...", end='\r')

        # Extract initial question and answer
        # Handle different prompt formats
        if isinstance(sample['prompt'], list):
            # OpenAI messages format
            question = sample['prompt'][0]['content']
        else:
            # Plain text
            question = sample['prompt']

        answer = sample['answer']

        # Generate multiple conversation variants per question
        for variant in range(conversation_per_question):
            # 60% force confusion, 40% natural
            force_confusion = variant < conversation_per_question - 1

            messages = generator.generate_basic_turn(
                question=question,
                answer=answer,
                force_confusion=force_confusion,
                max_turns=random.choice([2, 3, 3, 4])
            )

            # Serialize to string format for prompt
            prompt_string = generator.serialize_messages_for_prompt(messages)

            # Create output sample
            output_sample = {}
            output_sample['prompt'] = prompt_string  # String conversation

            # Store messages in metadata for clarity
            output_sample['messages'] = messages

            # Copy original metadata if available
            if 'metadata' in sample:
                output_sample['metadata'] = sample['metadata'].copy()
                output_sample['metadata']['conversation_variant'] = variant
                output_sample['metadata']['n_messages'] = len(messages)
                output_sample['metadata']['orig_question'] = question

                # Check for simulated confusion scenario
                user_contents = [m['content'] for m in messages if m['role'] == 'user']
                if any('没听懂' in c or '不明白' in c or '详细' in c for c in user_contents[1:]):
                    output_sample['metadata']['simulated_confusion'] = True
                else:
                    output_sample['metadata']['simulated_confusion'] = False

            output_data.append(output_sample)

    print(f"\nGenerated {len(output_data)} conversation samples")

    # Save to JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in output_data:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"Saved to {output_file}")

    # Show samples
    print("\n" + "="*60)
    print("Sample conversations generated")
    print("="*60)
    for i in range(min(2, len(output_data))):
        print(f"\n【对话类型 {i+1}】")
        print(output_data[i]['prompt'][:300] + "...")
        print(f"Metadata: {output_data[i]['metadata']}")


if __name__ == "__main__":
    # Example usage
    import os

    input_path = "/inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/data.jsonl"
    output_path = "/inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/conversation_data.jsonl"

    # Generate 50 questions × 3 variants = 150 conversations
    generate_conversation_dataset(
        input_file=input_path,
        output_file=output_path,
        n_samples=50,
        conversation_per_question=3,
        seed=42
    )

    print("✅ Completed!")