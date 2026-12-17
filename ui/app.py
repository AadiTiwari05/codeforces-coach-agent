import httpx
import streamlit as st

API_URL = "http://127.0.0.1:8000/coach"

st.set_page_config(page_title="Codeforces Coach Agent", page_icon="🏆", layout="wide")
st.title("🏆 Codeforces Coach Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_trace" not in st.session_state:
    st.session_state.last_trace = []


def send_to_coach(prompt: str):
    st.session_state.messages.append({"role": "user", "content": prompt})
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]
    with st.spinner("Coach is thinking..."):
        resp = httpx.post(
            API_URL,
            json={"message": prompt, "history": history},
            timeout=90.0,
        )
        resp.raise_for_status()
        data = resp.json()

    st.session_state.last_trace = data.get("trace", [])
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": data["answer"],
            "citations": data.get("citations", []),
        }
    )


with st.sidebar:
    st.header("Profile & Quick Actions")
    handle = st.text_input("Codeforces Handle", placeholder="e.g. purplewave")
    if st.button("Analyze & Recommend", use_container_width=True) and handle.strip():
        send_to_coach(
            f"Analyze handle {handle.strip()} and recommend 3 problems targeting my weak topics."
        )
        st.rerun()

    st.divider()
    st.subheader("Graduated Hints")
    pid = st.text_input("Problem ID", placeholder="e.g. 1157E")
    col1, col2, col3 = st.columns(3)
    if col1.button("L1 Nudge") and pid.strip():
        send_to_coach(f"Give me a Level 1 hint for {pid.strip()}")
        st.rerun()
    if col2.button("L2 Idea") and pid.strip():
        send_to_coach(f"Give me a Level 2 hint for {pid.strip()}")
        st.rerun()
    if col3.button("L3 Sol") and pid.strip():
        send_to_coach(f"Give me a Level 3 full solution for {pid.strip()}")
        st.rerun()

    st.divider()
    with st.expander("🔍 Last Agent Trace", expanded=True):
        if not st.session_state.last_trace:
            st.caption("No tool calls yet.")
        for t in st.session_state.last_trace:
            st.markdown(f"**Step {t['step']} — `{t['tool']}`** ({t['latency_ms']} ms)")
            st.json(t["args"])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("citations"):
            with st.expander("📚 Retrieved Citations"):
                for c in m["citations"]:
                    st.markdown(
                        f"- `{c['chunk_id']}` ({c['section']}) — "
                        f"[Problem]({c['problem_url']}) | [Editorial]({c['editorial_url']})"
                    )

if user_input := st.chat_input("Ask for weak-topic analysis, problems, or hints..."):
    send_to_coach(user_input)
    st.rerun()