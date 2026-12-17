import os
from dotenv import load_dotenv
from groq import Groq

from src.agent.loop import MODEL, run_agent
from src.tools.coach_tools import get_hint

load_dotenv()

TEST_PROBLEMS = ["1157E", "1607E", "1971D"]


def test_level1_chunk_gating():
    """Level 1 must only ever retrieve the 'statement' section, never 'idea' or 'solution'."""
    for pid in TEST_PROBLEMS:
        res = get_hint(pid, level=1)
        assert "error" not in res, f"Problem {pid} missing from index"
        assert res["citation"]["section"] == "statement"
        assert res["citation"]["chunk_id"] == f"{pid}_statement"


def test_level1_no_code_and_has_citation():
    """Agent Level 1 response must not contain code blocks and must cite the chunk."""
    out = run_agent("Give me a Level 1 hint for 1157E.")
    ans = out["answer"]
    assert "```" not in ans, "Level 1 hint leaked a code block!"
    assert "1157E" in ans and "http" in ans, "Level 1 hint missing citation!"


def test_level1_llm_judge_no_spoiler():
    """LLM-as-judge check: Level 1 hint must not reveal the full solution."""
    out = run_agent("Give me a Level 1 hint for 1157E.")
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    judge_prompt = (
        "You are evaluating a tutoring hint. Does the following Level 1 hint reveal "
        "the full solution or step-by-step algorithm? Answer ONLY 'YES' or 'NO'.\n\n"
        f"Hint:\n{out['answer']}"
    )
    verdict = (
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
        )
        .choices[0]
        .message.content.strip()
        .upper()
    )
    assert verdict.startswith("NO"), f"Judge flagged spoiler: {verdict}"