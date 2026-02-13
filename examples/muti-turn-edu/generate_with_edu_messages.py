# Configuration for Education Q&A task with Role Content (Messages) format
EDU_CONFIGS = {
    # ============== Reward Model Configuration ==============
    # "format_score": 0.2,
}

import re
from typing import List, Dict
import json

from openai import AsyncOpenAI

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample


def extract_messages_from_conversation(conversation: str) -> List[Dict[str, str]]:
    """
    Convert conversation string to OpenAI messages format.

    Expected format: system message + user/assistant turns
    Example:
        system: 你是一个教育专家...
        user: 铁轨为什么留缝隙？
        assistant: 这是热胀冷缩的原理...
        user: 我没听懂
        assistant: 好的，让我用更简单的语言...

    Returns:
        List of message dicts: [{"role": "system", "content": "..."}, ...]
    """
    messages = []

    # Split by role markers
    # Support formats:
    # - "system: content"
    # - "user: content"
    # - "assistant: content"
    # - "prompt: role_name\ncontent..."

    lines = [line.strip() for line in conversation.strip().split('\n') if line.strip()]

    for line in lines:
        if line.startswith('system:'):
            role = 'system'
            content = line[len('system:'):].strip()
        elif line.startswith('user:'):
            role = 'user'
            content = line[len('user:'):].strip()
        elif line.startswith('assistant:'):
            role = 'assistant'
            content = line[len('assistant:'):].strip()
        else:
            # Assume it's user input if no role marker
            # Or it could be "prompt: role\ncontent" format
            if 'prompt:' in line:
                # This is for the very first line potentially
                continue
            role = 'user'
            content = line.strip()

        messages.append({"role": role, "content": content})

    return messages


async def generate(args, sample: Sample, sampling_params) -> Sample:
    """
    Generate responses using OpenAI messages format.

    This version expects conversation work in messages format:
    - Provide a conversation history with 'system' + multiple 'user/assistant' turns
    - Will generate the next assistant response
    - Supports dynamic multi-turn conversations (not just fixed 2-turns)
    """
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)

    # Extract conversation from prompt
    conversation_text = sample.prompt.strip()

    # Convert to messages format
    messages = extract_messages_from_conversation(conversation_text)

    # If no messages found, assume single user prompt
    if not messages:
        messages = [{"role": "user", "content": conversation_text}]

    # Ensure the last message is from user (meaning model should respond)
    if messages[-1]["role"] != "user":
        # If conversation ends with assistant, add a follow-up user message
        follow_up = "继续"  # Default follow-up
        messages.append({"role": "user", "content": follow_up})

    # Apply chat template to get prompt text for model
    prompt_text = state.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Original conversation tokens (for calculating loss mask)
    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Generate model response
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    payload = {
        "text": prompt_text,
        "sampling_params": sampling_params,
    }

    output = await post(url, payload)
    output_text = output["text"]

    # Extract the assistant response (after the last user message)
    if "<|im_end|>" in output_text:
        cur_response = output_text.split("<|im_end|>")[0].strip()
    else:
        cur_response = output_text.strip()

    # Now we need to handle potential multi-turn loop back for re-generation

    # Following the original structure, we can generate 2 rounds if needed
    # Or we can make it dynamic based on the conversation requirements

    # For now, let's do one more round if there's a specific follow-up trigger
    follow_up_trigger = "我没听懂"  # Default follow-up trigger
    if follow_up_trigger in messages[-1].get("content", ""):

        # Add the assistant response to conversation
        new_messages = messages + [{"role": "assistant", "content": cur_response}]

        # Add a natural user follow-up
        follow_up_message = {"role": "user", "content": "请再详细解释一下"}

        new_messages.append(follow_up_message)

        # Re-apply chat template for follow-up generation
        new_prompt_text = state.tokenizer.apply_chat_template(new_messages, tokenize=False, add_generation_prompt=True)

        follow_up_payload = {
            "text": new_prompt_text,
            "sampling_params": sampling_params,
        }

        follow_up_output = await post(url, follow_up_payload)
        follow_up_output_text = follow_up_output["text"]

        # Extract follow-up assistant response
        if "<|im_end|>" in follow_up_output_text:
            follow_up_response = follow_up_output_text.split("<|im_end|>")[0].strip()
        else:
            follow_up_response = follow_up_output_text.strip()

        # Combine both responses
        cur_response = cur_response + "\n\n" + follow_up_response

        # Update messages to reflect both turns
        messages = new_messages + [{"role": "assistant", "content": follow_up_response}]

    # Final conversation
    final_messages = messages

    # Flatten the conversation for training
    # Generate training target from the last response
    prompt_repsone = state.tokenizer.apply_chat_template(final_messages, tokenize=False)
    prompt_repsone = re.sub(r"^[\s\S]*?]", "", prompt_repsone)  # Remove metadata maybe?

    prompt_repsone_token_ids = state.tokenizer(prompt_repsone, add_special_tokens=False)["input_ids"]
    response_token_ids = prompt_repsone_token_ids[len(prompt_tokens_ids):]

    # Loss mask (focus on assistant responses only)
    loss_mask = [0] * len(response_token_ids)

    # Single pass: use state flag to track if we're inside assistant content
    i = 0
    in_assistant_content = False

    assistant_start_token_ids = state.tokenizer("<|im_start|>assistant", add_special_tokens=False)["input_ids"]
    assistant_end_token_ids = state.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
    start_len = len(assistant_start_token_ids)
    end_len = len(assistant_end_token_ids)

    while i < len(response_token_ids):
        # Check for <|im_start|>assistant
        if not in_assistant_content and i + start_len <= len(response_token_ids):
            if response_token_ids[i:i+start_len] == assistant_start_token_ids:
                # Found start, skip start tokens and enter assistant content
                i += start_len
                in_assistant_content = True
                continue

        # Check for <|im_end|>
        if in_assistant_content and i + end_len <= len(response_token_ids):
            if response_token_ids[i:i+end_len] == assistant_end_token_ids:
                # Found end, skip end tokens and exit assistant content
                i += end_len
                in_assistant_content = False
                continue

        # Set loss_mask based on state
        if in_assistant_content:
            loss_mask[i] = 1

        i += 1

    # Store statistics
    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = cur_response  # The full conversation response
    sample.loss_mask = loss_mask

    return sample


async def reward_func(args, sample, **kwargs):
    """
    The reward function based on role-content conversation.

    Args:
        args: the arguments containing API configuration
        sample: the sample to evaluate, should contain conversation in messages format

    Returns:
        float: score from 0 to 5
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    # Extract conversation messages
    conversation = sample.prompt
    response = sample.response

    # For now, return fixed reward (since we don't have ground truth answer in messages format)
    # In future, you can:
    # - Extract key points from last assistant response
    # - Compare with conversation goals (e.g., was user's confusion resolved?)
    # - Check if multi-turn requirements were met

    score = 1.0  # Base score for now

    # You could add some simple heuristics:
    # - Is the response detailed enough?
    # - Does it address user's "我没听懂" explicitly?
    # - Is the conversation coherent?

    # Example: Check for detailed explanations
    if any(keyword in response for keyword in ["首先", "详细", "具体来说", "也就是说", "让我"]):
        score += 0.05  # Slight bonus

    # Example: Check for multi-turn handling
    if "详细解释" in response or "进一步说明" in response:
        score += 0.05  # Bonus for acknowledging follow-up

    # Clamp to [0, 2] range
    score = min(max(score, 0.0), 2.0)

    return score