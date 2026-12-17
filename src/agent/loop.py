import json
import os
import time
from dotenv import load_dotenv
from groq import Groq

from src.agent.prompts import SYSTEM_PROMPT
from src.tools.cf_api import analyze_weak_topics, get_user_submissions
from src.tools.coach_tools import get_hint, search_problems

load_dotenv()

MODEL = "openai/gpt-oss-120b"

TOOL_REGISTRY = {
    "get_user_submissions": get_user_submissions,
    "analyze_weak_topics": analyze_weak_topics,
    "search_problems": search_problems,
    "get_hint": get_hint,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_user_submissions",
            "description": "Fetch recent Codeforces submissions for a user handle.",
            "parameters": {
                "type": "object",
                "properties": {
                    "handle": {"type": "string", "description": "Codeforces handle"},
                    "count": {"type": "integer", "description": "Number of submissions (default 100)"},
                },
                "required": ["handle"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_weak_topics",
            "description": "Analyze a user's recent submissions to find weakest tags, rating bands, and recent unsolved problems.",
            "parameters": {
                "type": "object",
                "properties": {
                    "handle": {"type": "string", "description": "Codeforces handle"},
                },
                "required": ["handle"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_problems",
            "description": "Search indexed Codeforces problems by topic/description, rating range, and tags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Semantic + keyword search query"},
                    "min_rating": {"type": "integer", "description": "Minimum Codeforces rating"},
                    "max_rating": {"type": "integer", "description": "Maximum Codeforces rating"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of Codeforces tags",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hint",
            "description": "Retrieve level-gated hint context (1=nudge, 2=approach, 3=full solution) and citation for an indexed problem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "problem_id": {"type": "string", "description": "Problem ID like '1197C'"},
                    "level": {"type": "integer", "enum": [1, 2, 3], "description": "Hint level 1, 2, or 3"},
                },
                "required": ["problem_id", "level"],
            },
        },
    },
]


def run_agent(
    user_message: str,
    history: list[dict] | None = None,
    max_steps: int = 8,
) -> dict:
    """Run Plan -> Act -> Observe loop on Groq and return answer, trace, and citations."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_key_here":
        raise RuntimeError("Set a valid GROQ_API_KEY in .env first.")

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    trace: list[dict] = []
    citations: list[dict] = []

    for step in range(1, max_steps + 1):
        # PLAN
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.2,
        )
        msg = resp.choices[0].message

        # If no tool calls, we have the final response
        if not msg.tool_calls:
            return {
                "answer": msg.content or "",
                "trace": trace,
                "citations": citations,
            }

        # Append assistant tool-call message
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # ACT & OBSERVE
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            t0 = time.time()
            try:
                fn = TOOL_REGISTRY[name]
                result = fn(**args)
            except Exception as e:
                result = {"error": str(e)}
            latency_ms = round((time.time() - t0) * 1000, 1)

            if name == "get_hint" and isinstance(result, dict) and "citation" in result:
                citations.append(result["citation"])

            trace.append(
                {
                    "step": step,
                    "tool": name,
                    "args": args,
                    "latency_ms": latency_ms,
                    "result_preview": json.dumps(result)[:300],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return {
        "answer": "Reached max reasoning steps. Please refine your request.",
        "trace": trace,
        "citations": citations,
    }