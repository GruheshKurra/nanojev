"""Shared vLLM setup and prompts for the teacher. Only the .venv-vllm environment imports this."""

import string

LETTERS = string.ascii_uppercase
MAX_TEACHER_OPTIONS = 12


def load_teacher(teacher):
    from vllm import LLM

    return LLM(
        model=teacher["repo"],
        max_model_len=teacher["max_model_len"],
        gpu_memory_utilization=teacher["gpu_memory_utilization"],
        seed=teacher["seed"],
        trust_remote_code=False,
    )


def chat_prompt(tokenizer, user_text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def decision_prompt(question, order):
    """order[i] is the original index of the option shown under letter i."""
    lines = [f"State:\n{question.state}", f"\nQuestion: {question.text}", "\nOptions:"]
    for letter, index in zip(LETTERS, order):
        lines.append(f"{letter}. {question.options[index].text()}")
    lines.append("\nAnswer with the letter of the best option and nothing else.")
    return "\n".join(lines)
