from typing import List

def build_sat_prompt_template(
    question: str,
    options: List[str],
) -> str:
    """
    Build the full prompt string for a given question type.

    Args:
        question: The question to be answered.
        options: The answer options for the question.
    Returns:
        The full prompt string to be fed into the model.
    """
    # if len(options) == 0:
    #     return (
    #         "You are given a science or coding question based on the given image.\n"
    #         f"Question: {question}\n"
    #     )
    return (
        "You are given a spatial understanding question based on the given image.\n"  
        "Your final answer should be one of the provided options.\n"
        f"Question: {question}\n"
        f"Options: {options}\n"
    )