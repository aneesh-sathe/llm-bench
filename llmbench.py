from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import traceback
from typing import Any, Dict, List, Tuple
import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
import threading
import time
import random
import argparse
import json
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers import PreTrainedTokenizer

# Global variables to store results
"""
{
    0 : [
            {
                "role": "user",
                "content": "Hello!"
            },
            {
                "role": "assistant",
                "content": "Hello! How can I assist you today?"
            }
    ],
    1 : [
            {
                "role": "user",
                "content": "What is the capital of France?"
            },
            {
                "role": "assistant",
                "content": "The capital of France is Paris."
            }
    ],
    ...
}
"""
chat_sessions_per_user = defaultdict(list)
results_data = []


with open("prompt.txt", "r") as fp:
    long_prompt = fp.read()

with open("prompts.json", "r") as fp:
    ta_prompts = json.load(fp)


with open("questions.txt", "r") as fp:
    questions = [line.strip("\n") for line in fp.readlines()]


def send_request(openai_client: OpenAI, messages: List[Dict[str, Any]], model: str, max_tokens: int) -> Tuple[float, float, Dict[str, str]]:
    """Send a request to the OpenAI API and measure TTFT."""
    start_time = time.time()
    
    messages_param: List[ChatCompletionMessageParam] = [ChatCompletionMessageParam(role=message["role"], content=message["content"]) for message in messages] # type: ignore

    response = openai_client.chat.completions.create(
        model=model, messages=messages_param, max_tokens=max_tokens, stream=True # Stream should be always true
    )

    first_token_time = float('inf')
    response_message = ""
    first_flag = False
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            if not first_flag:
                first_token_time = time.time() - start_time
                first_flag = True
            response_message += chunk.choices[0].delta.content

    total_time = time.time() - start_time

    return first_token_time, total_time, {"role": "assistant", "content": response_message}


def ta_send_request(openai_client: OpenAI, prompts, model: str, max_tokens: int) -> Tuple[float, List[str]]:
    """Send a request to the OpenAI API and measure TTFT."""
    start_time = time.time()
    
    completions = openai_client.completions.create(
        model=model,
        prompt=prompts,
        # logprobs=2,
        temperature=1.0,
        top_p=1.0,
        max_tokens=max_tokens,
        stream=False
    )

    total_time = time.time() - start_time
    answers = [choice.text for choice in completions.choices]
        
    return total_time, answers


def worker(user_id: int, args: argparse.Namespace):
    """Thread worker function to send multiple requests."""
    # Initial system prompt
    chat_sessions_per_user[user_id].append({'role': 'system', 'content': long_prompt})
    openai_client = openai.OpenAI(api_key=args.api_key, base_url=args.api_base)

    for _ in tqdm(range(args.num_req_per_user), desc=f"User {user_id}"):
        user_message = "Answer this question with verbose explanation. DON'T GENERATE STOP TOKEN: \n" + random.choice(questions)
        chat_sessions_per_user[user_id].append({'role': 'user', 'content': user_message})

        if args.send_history:
            messages = chat_sessions_per_user[user_id]
        else:
            messages = [{'role': 'user', 'content': user_message}]

        ttft, e2e, response = send_request(openai_client, messages=messages, model=args.model, max_tokens=args.max_tokens)
        chat_sessions_per_user[user_id].append(response)

        results_data.append({
            "user_id": user_id,
            "ttft": ttft,
            "e2e": e2e,
        })


def ta_worker(user_id: int, args: argparse.Namespace, tokenizer: PreTrainedTokenizer, n_parallel: int = 10):
    """Thread worker function to send multiple requests."""
    global results_data

    try:
        openai_client = openai.OpenAI(api_key=args.api_key, base_url=args.api_base)

        prompt_id = random.randint(0, len(ta_prompts) - 1)
        system_prompt: str = ta_prompts[prompt_id]["system"]
        questions = ta_prompts[prompt_id]["questions"]
        
        chat_sessions_per_user[user_id].append({'role': 'system', 'content': system_prompt})

        for idx in tqdm(range(min(args.num_req_per_user, len(questions))), desc=f"User {user_id}"):
            
            question = questions[idx]
            chat_sessions_per_user[user_id].append({'role': 'user', 'content': question})

            prompt_in_text = tokenizer.apply_chat_template(chat_sessions_per_user[user_id], tokenize=False, add_generation_prompt=True)
        
            # completion_init = openai_client.completions.create(
            #     model=args.model,
            #     prompt=prompt_in_text,
            #     max_tokens=1,
            #     logprobs=n_parallel,
            #     temperature=1.0,
            #     top_p=1.0,
            # )
            prompt_in_text += "Plan: \n"

            # top_tokens_full = completion_init.choices[0].logprobs.top_logprobs[0]
            top_tokens_full = ["Certainly", "Absolutely", "Regarding", "Indeed", "Sure", "Typically", "Of course", "Generally", "Yes", "Here's"]

            prompts = [prompt_in_text + token for token in top_tokens_full]

            total_time, answers = ta_send_request(openai_client, prompts, args.model, args.max_tokens - 1)
            # assert len(answers) == n_parallel, f"Expected {n_parallel} answers, got {len(answers)}"

            chat_sessions_per_user[user_id].append({'role': 'assistant', 'content': answers[0]})

            results_data.extend([{
                "user_id": user_id,
                "ttft": total_time,
                "e2e": total_time,
            }] * n_parallel)
    
    except Exception as e:
        print(traceback.format_exc())



def main(args: argparse.Namespace):
    """Main function to handle threading and calculation of metrics."""
    threads = []
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    start_time = time.time()

    # Create thread pool
    for user_id in range(args.num_concurrent_users):
        thread = threading.Thread(target=ta_worker, args=(
            user_id, args, tokenizer))
        threads.append(thread)
        thread.start()

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    total_time = time.time() - start_time
    total_requests = len(results_data)
    requests_per_minute = (total_requests / total_time) * 60

    avg_ttft = sum(data["ttft"] for data in results_data) / total_requests
    avg_e2e = sum(data["e2e"] for data in results_data) / total_requests

    print(f"Average TTFT: {avg_ttft:.4f} seconds")
    print(f"Average E2E: {avg_e2e:.4f} seconds")
    print(f"Requests per minute: {requests_per_minute:.2f}")

    if args.save_responses:
        for user_id in chat_sessions_per_user:
            chat_sessions_per_user[user_id][0] = {'role': 'system', 'content': "<SYSTEM_PROMPT>"}
        with open("responses.json", "w") as fp:
            json.dump(chat_sessions_per_user, fp, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load test OpenAI API with multiple users.")
    parser.add_argument("--api_key", type=str,
                        required=True, help="OpenAI API key")
    parser.add_argument("--api_base", type=str,
                        required=True, help="API base URL")
    parser.add_argument("--model", type=str,
                        required=True, help="Model to use")
    parser.add_argument("--num_concurrent_users", type=int,
                        required=True, help="Number of concurrent users (threads)")
    parser.add_argument("--num_req_per_user", type=int,
                        required=True, help="Number of requests per user")
    parser.add_argument("--send_history", action="store_true",
                        help="Flag to send full chat history with each request")
    parser.add_argument("--max_tokens", type=int,
                        required=True, help="Maximum number of tokens model needs to generate per turn")
    parser.add_argument("--save_responses", action="store_true",
                        required=False, default=False, help="Flag to save responses to a file")

    args = parser.parse_args()
    print(args)
    main(args)
