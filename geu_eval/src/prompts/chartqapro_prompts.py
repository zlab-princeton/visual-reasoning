from __future__ import annotations

from typing import Literal


QuestionType = Literal[
    "Factoid",
    "Multi Choice",
    "Hypothetical",
    "Fact Checking",
    "Conversational",
]


_TEMPLATES = {
    "Factoid": (
        "You are given a factoid question that you need to answer based on the provided image.\n"
        "Your answer should be a single word, number, or phrase. If the question is unanswerable based on\n"
        "the information in the provided image, your answer should be unanswerable. Do not generate units.\n"
        "But if numerical units such as million, m, billion, B, or K are required, use the exact notation\n"
        "shown in the chart.\n"
        "If there are multiple answers, put them in brackets using this format [’Answer1’, ’Answer2’].\n"
        "Remember to generate the final answer only without any additional text!\n"
        "Question: <question>"
    ),
    "Multi Choice": (
        "You are given a question along with different possible answers. You need to select the correct answer\n"
        "from them based on the provided image.\n"
        "Your answer should be one of the options letters only: a, b, c or d (just the letter itself without any\n"
        "additional text). If the question is unanswerable based on the information in the provided image, your\n"
        "answer should be unanswerable.\n"
        "If there are multiple answers, put them in brackets using this format [’Answer1’, ’Answer2’].\n"
        "Remember to generate the final answer only without any additional text!\n"
        "Question: <question>"
    ),
    "Hypothetical": (
        "You are given a hypothetical question that you need to answer based on the provided image.\n"
        "Your answer should be a single word, number, or phrase. If the question is unanswerable based on\n"
        "the information in the provided image, your answer should be unanswerable. Do not generate units.\n"
        "But if numerical units such as million, m, billion, B, or K are required, use the exact notation\n"
        "shown in the chart.\n"
        "If there are multiple answers, put them in brackets using this format [’Answer1’, ’Answer2’].\n"
        "Remember to generate the final answer only without any additional text!\n"
        "Question: <question>"
    ),
    "Fact Checking": (
        "You are given a fact statement that you need to assess based on the provided image.\n"
        "Your answer should be either true or false (without any additional text). If the question is\n"
        "unanswerable based on the information in the provided image, your answer should be unanswerable.\n"
        "If there are multiple answers, put them in brackets using this format [’Answer1’, ’Answer2’].\n"
        "Remember to generate the final answer only without any additional text!\n"
        "Question: <question>"
    ),
    "Conversational": (
        "You are given a multi-turn conversation, and your job is to answer the final question based on the\n"
        "conversation history and the information in the provided image.\n"
        "Your answer should be a single word, number, or phrase. If the question is unanswerable based on\n"
        "the information in the provided image, your answer should be unanswerable. Do not generate units.\n"
        "But if numerical units such as million, m, billion, B, or K are required, use the exact notation\n"
        "shown in the chart.\n"
        "If there are multiple answers, put them in brackets using this format [’Answer1’, ’Answer2’].\n"
        "Remember to generate the final answer only without any additional text!\n"
        "Conversation: <conversation> Question: <question>"
    ),
}


def build_chartqapro_prompt_template(
    qtype: str,
    question: str,
    *,
    conversation: str | None = None,
) -> str:
    """
    Build the full prompt string for a given question type.

    Args:
        qtype: One of {"Factoid","Multi Choice","Hypothetical","Fact Checking","Conversational"}.
        question: The question text to insert.
        conversation: Required only when qtype == "Conversational".

    Returns:
        A prompt string with placeholders filled.

    Raises:
        ValueError: if qtype is unknown or required fields are missing.
    """
    if qtype not in _TEMPLATES:
        raise ValueError(f"Unknown qtype={qtype!r}. Must be one of: {sorted(_TEMPLATES.keys())}")

    tpl = _TEMPLATES[qtype]

    # question = question
    # if qtype == "Conversational":
    #     if not conversation:
    #         raise ValueError("conversation is required when qtype == 'Conversational'")
    #     return tpl.replace("<conversation>", conversation).replace("<question>", question)

    return tpl.replace("<question>", question)


