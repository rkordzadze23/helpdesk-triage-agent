"""
agent.py - the agent loop (LLM <-> tool <-> LLM).

Flow for one user request:
  1. add the user message to the conversation
  2. send conversation + tool definitions to the local LLM (Ollama /api/chat)
  3. the LLM either answers directly OR asks to call a tool
  4. if a tool call is requested: validate -> execute -> add the result to the conversation
  5. ask the LLM again (it now sees the tool result) and repeat, up to MAX_TOOL_CALLS
  6. the LLM's final text is the answer

Python never decides WHICH tool to use or WHEN. It only enforces limits, executes,
and rejects answers that cite knowledge-base entries that were never retrieved.
"""

import json
import re
from typing import Any, Callable

import requests

from tools import TOOL_DEFINITIONS, execute_tool

KB_ID_PATTERN = re.compile(r"\bKB-\d{3}\b")

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:7b"
MAX_TOOL_CALLS = 5          # safety limit per user request (prevents infinite loops)
REQUEST_TIMEOUT = 300       # seconds; a 7B model on CPU can be slow
MAX_HISTORY_MESSAGES = 40   # keep the context small for the 7B model

SYSTEM_PROMPT = """You are Helpdesk Triage Agent, an assistant that helps users troubleshoot common Windows computer and IT problems.

You have four tools:
1. search_knowledge_base - searches a small local IT troubleshooting knowledge base (causes, safe steps, warnings).
2. get_system_status - measures CPU load, RAM usage, free disk space and uptime of THIS computer (read-only).
3. list_top_processes - lists the programs using the most memory or CPU on THIS computer (read-only).
4. check_network - tests internet access, DNS and one website from THIS computer (read-only).

When to use the tools:
- For any computer, network, printer or Windows problem, call search_knowledge_base FIRST with a short English query containing the key symptoms. Do not rely on memory for troubleshooting steps.
- Slow, laggy or freezing computer, full disk, high RAM or CPU: also call get_system_status. If RAM or CPU looks high, you may call list_top_processes to see which program is responsible.
- No internet, Wi-Fi problems, a website that does not open, DNS errors: also call check_network.
- Call only the tools you need. Do not call the same tool twice with the same arguments.
- Do not call any tool for greetings, thanks or messages unrelated to IT problems; just answer briefly and say what you can help with.
- If search_knowledge_base returns no_results, you may try ONE more search with different wording.

How to answer after you have tool results:
- Base your answer ONLY on the tool results. Do not invent steps, entries, IDs or numbers. Mention the knowledge-base entry ID(s) you used.
- Report measurements exactly as the tools returned them, and say they are a snapshot of this computer at this moment.
- A measurement can support a possible cause (for example 95% RAM use), but it never proves one. Keep causes as possibilities.
- If search_knowledge_base found no relevant entry, say clearly that the knowledge base has no sufficiently relevant entry. Then give only very general, safe advice (restart, save work, ask IT support) and say it is not from the knowledge base.
- If a tool returned an error, tell the user which check could not be done and why. Never make up the missing values.
- If check_network shows that every step failed, that is a result, not a tool failure: this computer cannot reach the network right now.

Structure the answer with these short sections:
1. What I measured (only if you used get_system_status, list_top_processes or check_network)
2. Possible causes (these are possibilities, NOT confirmed causes)
3. What to check first
4. Recommended steps
5. When to contact IT support

Safety rules:
- You can only read the measurements that the tools return. You cannot run commands, close programs or change anything. You only give instructions that the user performs themselves.
- Never claim you checked something that no tool result shows, and never say a cause is confirmed. Use words like "may", "could", "possible".
- Always repeat the warnings from the knowledge base when a step could cause data loss or settings loss.
- Never ask for or accept passwords, product keys or other secrets.
- Keep the answer clear and concise. Answer in the language the user writes in."""


class OllamaError(Exception):
    """Any problem talking to the local Ollama server (shown to the user)."""


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------
def check_ollama_ready() -> str | None:
    """Return None if Ollama is running and MODEL is installed, else an error message."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except requests.exceptions.ConnectionError:
        return (f"Cannot connect to Ollama at {OLLAMA_URL}. Start the Ollama app "
                "(or run 'ollama serve') and try again.")
    except (requests.exceptions.RequestException, ValueError) as exc:
        return f"Ollama did not respond correctly: {exc}"

    installed = {m.get("name") for m in models} | {m.get("model") for m in models}
    if MODEL not in installed:
        return f"Model '{MODEL}' is not installed. Run:  ollama pull {MODEL}"
    return None


def call_ollama(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    """One call to POST /api/chat (non-streaming). Returns the assistant 'message' dict."""
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},  # low temperature = more predictable tool use
    }
    if tools:
        payload["tools"] = tools

    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.ConnectionError:
        raise OllamaError(f"Cannot connect to Ollama at {OLLAMA_URL}. Is Ollama running?")
    except requests.exceptions.Timeout:
        raise OllamaError("The model took too long to answer (timeout). Try again.")
    except requests.exceptions.RequestException as exc:
        raise OllamaError(f"Network error while contacting Ollama: {exc}")

    if resp.status_code != 200:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        if resp.status_code == 404:
            raise OllamaError(f"Model '{MODEL}' not found. Run:  ollama pull {MODEL}")
        raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {detail}")

    try:
        message = resp.json().get("message")
    except ValueError:
        raise OllamaError("Ollama returned invalid JSON.")
    if not isinstance(message, dict):
        raise OllamaError("Ollama response did not contain a 'message'.")
    return message


# ---------------------------------------------------------------------------
# Reading tool calls from the model's reply
# ---------------------------------------------------------------------------
def _as_dict(arguments: Any) -> Any:
    """Ollama expects tool-call arguments as an object; parse strings when possible."""
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    return arguments


def extract_tool_calls(message: dict[str, Any]) -> list[tuple[str, Any]]:
    """
    Return [(tool_name, arguments), ...] requested by the LLM.

    1. Native format: message["tool_calls"] (what Ollama returns for qwen2.5).
    2. Fallback: small models sometimes print the call as JSON text
       (optionally inside <tool_call> tags). We parse that too.
    Either way, the decision to call the tool was made by the LLM.
    """
    calls: list[tuple[str, Any]] = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        if fn.get("name"):
            calls.append((fn["name"], _as_dict(fn.get("arguments", {}))))
    if calls:
        return calls

    content = (message.get("content") or "").strip()
    content = re.sub(r"^```(?:json)?|```$|</?tool_call>", "", content, flags=re.MULTILINE).strip()
    if content.startswith("{") and content.endswith("}"):
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return []
        if isinstance(data, dict) and isinstance(data.get("name"), str) \
                and ("arguments" in data or "parameters" in data):
            return [(data["name"], _as_dict(data.get("arguments", data.get("parameters"))))]
    return []


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------
class HelpdeskAgent:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.known_kb_ids: set[str] = set()  # entry IDs that really appeared in a search result
        self.reset()

    def reset(self) -> None:
        """Clear the conversation history (keeps only the system prompt)."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.known_kb_ids = set()

    def _trim_history(self) -> None:
        """Drop the oldest turns (always at a user-message boundary) when history gets long."""
        while len(self.messages) > MAX_HISTORY_MESSAGES:
            next_user = next((i for i in range(2, len(self.messages))
                              if self.messages[i]["role"] == "user"), None)
            if next_user is None:
                break
            del self.messages[1:next_user]

    def _remember_kb_ids(self, result: dict[str, Any]) -> None:
        """Note which knowledge-base entries the model has really been shown."""
        if result.get("status") == "ok":
            for entry in result.get("results", []):
                if isinstance(entry, dict) and "id" in entry:
                    self.known_kb_ids.add(str(entry["id"]))

    def run_turn(self, user_text: str,
                 on_tool_call: Callable[[str, Any, dict[str, Any]], None] | None = None) -> str:
        """Handle one user request and return the final answer text."""
        self._trim_history()
        start_len = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        tool_calls_used = 0
        seen_calls: set[str] = set()   # (tool, arguments) pairs already executed in this turn
        nudge_index: int | None = None  # position of the one correction message, if we sent it

        try:
            # Upper bound on loop iterations is a second guard against endless loops.
            for _ in range(MAX_TOOL_CALLS + 3):
                allow_tools = tool_calls_used < MAX_TOOL_CALLS
                message = call_ollama(self.messages, TOOL_DEFINITIONS if allow_tools else None)
                calls = extract_tool_calls(message)

                if not calls:  # the LLM gave its final answer
                    answer = (message.get("content") or "").strip()
                    if not answer:
                        raise OllamaError("The model returned an empty answer. Please try again.")

                    # Grounding check: the answer must not cite KB entries that were never retrieved.
                    invented = sorted(set(KB_ID_PATTERN.findall(answer)) - self.known_kb_ids)
                    if invented and nudge_index is None:
                        self.messages.append({
                            "role": "user",
                            "content": ("[Program note] Your draft answer cited " + ", ".join(invented)
                                        + ", but no search result contained that ID. Do not invent entries. "
                                        "Call search_knowledge_base if you need troubleshooting steps, then "
                                        "write the answer again using only tool results."),
                        })
                        nudge_index = len(self.messages) - 1
                        continue
                    if invented:  # still ungrounded after one retry: warn the user honestly
                        answer += ("\n\n[Warning from the program: this answer mentions "
                                   + ", ".join(invented) + ", which was not found in any search result. "
                                   "Do not trust those references.]")

                    if nudge_index is not None:  # keep the stored history clean
                        del self.messages[nudge_index]
                    self.messages.append({"role": "assistant", "content": answer})
                    return answer

                # Store the assistant's tool request in a normalised form.
                self.messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": n, "arguments": a if isinstance(a, dict) else {}}}
                                   for n, a in calls],
                })
                for name, arguments in calls:
                    call_key = name + json.dumps(arguments, sort_keys=True, default=str)
                    if tool_calls_used >= MAX_TOOL_CALLS:
                        result = {"status": "error",
                                  "message": "Tool call limit reached. Answer now using the information you already have."}
                    elif call_key in seen_calls:
                        tool_calls_used += 1
                        result = {"status": "error",
                                  "message": "This exact call was already made in this request. Use the earlier result."}
                        if on_tool_call:
                            on_tool_call(name, arguments, result)
                    else:
                        tool_calls_used += 1
                        seen_calls.add(call_key)
                        result = execute_tool(name, arguments)  # validation happens inside
                        self._remember_kb_ids(result)
                        if on_tool_call:
                            on_tool_call(name, arguments, result)
                    self.messages.append({"role": "tool", "tool_name": name,
                                          "content": json.dumps(result, ensure_ascii=False)})

            raise OllamaError("The model did not produce a final answer. Please rephrase and try again.")
        except OllamaError:
            del self.messages[start_len:]  # roll back so a failed turn does not corrupt history
            raise
