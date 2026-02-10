# Configuration for Education Q&A task
EDU_CONFIGS = {
    # ============== Reward Model Configuration ==============
    # "format_score": 0.2,
}

import re
from typing import List, Dict

from openai import AsyncOpenAI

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




async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

   
    # Plain text format - extract question from text and convert to messages format
    question_text = extract_question_from_text(sample.prompt)
    # Convert plain text to messages format
    messages = [{"role": "user", "content": question_text}] #可自定义修改为自己的messages
    # Apply chat template to get initial prompt text
    prompt_text = state.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Fixed follow-up question for education Q&A task
    follow_up_question = "我没听懂，请你再详细解释一下"
    
    # Generate responses: 1 normal + 2 follow-ups
    for turn_idx in range(2):
        # For turns 1 and 2 (index 1 and 2), add fixed follow-up question before model response
        if turn_idx > 0:
            # Add follow-up question as user message
            messages.append({"role": "user", "content": follow_up_question})
            
            # Re-apply chat template
            prompt_text = state.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            
        
        # Generate model response
        payload = {
            "text": prompt_text,
            "sampling_params": sampling_params,
        }

        output = await post(url, payload)

        # # Break if generation is aborted or reaches max length
        # if output["meta_info"]["finish_reason"]["type"] in ["abort", "length"]:
        #     break

        # Extract content before <|im_end|> if present
        output_text = output["text"]
        

        if "<|im_end|>" in output_text:
            cur_response = output_text.split("<|im_end|>")[0].strip()
        else:
            cur_response = output_text.strip()

        # Update messages for next turn
        # Add assistant response to messages
        messages.append({"role": "assistant", "content": cur_response})
        # Re-apply chat template for next turn (will be used if there's a next turn)
        # prompt_text = state.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    prompt_repsone = state.tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_repsone = re.sub(r"<think>[\s\S]*?</think>\n\n", "", prompt_repsone)

    prompt_repsone_token_ids = state.tokenizer(prompt_repsone, add_special_tokens=False)["input_ids"]
    response_token_ids = prompt_repsone_token_ids[len(prompt_tokens_ids):]
    
    # Get token ids for <|im_start|>assistant and <|im_end|>
    assistant_start_token_ids = state.tokenizer("<|im_start|>assistant", add_special_tokens=False)["input_ids"]
    assistant_end_token_ids = state.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
    start_len = len(assistant_start_token_ids)
    end_len = len(assistant_end_token_ids)
    
    # Initialize loss_mask with all zeros
    loss_mask = [0] * len(response_token_ids)
    
    # Single pass: use state flag to track if we're inside assistant content
    i = 0
    in_assistant_content = False
    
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
    

    # Store statistics for wandb logging
    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = prompt_repsone[len(sample.prompt):]
    sample.loss_mask = loss_mask

    return sample



async def reward_func(args, sample, **kwargs):
    """The reward function for education Q&A task using LLM as judge.

    Args:
        args: the arguments containing API configuration
        sample: the sample to evaluate
    
    Returns:
        float: score from 0 to 5
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    score = 1.0

    return score