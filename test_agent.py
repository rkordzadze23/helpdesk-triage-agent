"""
Offline tests for the agent LOOP (agent.py) using a scripted fake model.

The fake model replaces call_ollama, so no Ollama is needed. These tests check
the Python code around the LLM (limits, error handling, rollback, grounding
check). They do NOT test how well the real qwen2.5:7b model behaves.
Run: python -m unittest -v
"""
import unittest
from unittest import mock

import agent
from agent import HelpdeskAgent, OllamaError


def tool_call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def text(content):
    return {"role": "assistant", "content": content}


class FakeModel:
    """Returns the scripted messages one by one and records every request."""
    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def __call__(self, messages, tools):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(script, user_text="my pc is slow"):
    fake = FakeModel(*script)
    seen = []
    a = HelpdeskAgent()
    with mock.patch.object(agent, "call_ollama", fake):
        try:
            answer = a.run_turn(user_text, on_tool_call=lambda n, args, res: seen.append((n, res)))
        except OllamaError as exc:
            answer = exc
    return a, fake, seen, answer


class AgentLoopTests(unittest.TestCase):
    def test_direct_answer_without_tool(self):
        a, fake, seen, answer = run([text("Hello! I help with IT problems.")], "hello")
        self.assertEqual(seen, [])
        self.assertEqual(answer, "Hello! I help with IT problems.")

    def test_tool_call_then_answer(self):
        a, fake, seen, answer = run([
            tool_call("search_knowledge_base", {"query": "high ram usage"}),
            text("Possible causes (KB-001): too many programs."),
        ])
        self.assertEqual(seen[0][0], "search_knowledge_base")
        self.assertEqual(seen[0][1]["status"], "ok")
        roles = [m["role"] for m in a.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
        self.assertIn("KB-001", a.known_kb_ids)

    def test_several_different_tools_in_one_turn(self):
        a, fake, seen, answer = run([
            tool_call("search_knowledge_base", {"query": "slow computer"}),
            tool_call("get_system_status", {}),
            tool_call("list_top_processes", {"sort_by": "memory", "limit": 3}),
            text("Done."),
        ])
        self.assertEqual([n for n, _ in seen], ["search_knowledge_base", "get_system_status", "list_top_processes"])

    def test_unknown_tool_name_gives_error_and_model_can_recover(self):
        a, fake, seen, answer = run([
            tool_call("run_command", {"cmd": "dir"}),
            text("Sorry, I cannot run commands."),
        ])
        self.assertEqual(seen[0][1]["status"], "error")
        self.assertIn("Available tools", seen[0][1]["message"])
        self.assertEqual(answer, "Sorry, I cannot run commands.")

    def test_wrong_arguments_give_error_not_crash(self):
        a, fake, seen, answer = run([
            tool_call("list_top_processes", {"sort_by": "disk"}),
            tool_call("list_top_processes", {"sort_by": "cpu"}),
            text("ok"),
        ])
        self.assertEqual(seen[0][1]["status"], "error")
        self.assertNotEqual(seen[1][1]["status"], "error")

    def test_repeated_identical_call_is_not_executed_twice(self):
        same = tool_call("get_system_status", {})
        a, fake, seen, answer = run([same, same, text("ok")])
        self.assertEqual(seen[0][1]["status"], "ok")
        self.assertEqual(seen[1][1]["status"], "error")
        self.assertIn("already made", seen[1][1]["message"])

    def test_tool_call_limit_disables_tools(self):
        calls = [tool_call("search_knowledge_base", {"query": f"printer problem {i}"}) for i in range(agent.MAX_TOOL_CALLS)]
        a, fake, seen, answer = run(calls + [text("final")])
        self.assertEqual(len(seen), agent.MAX_TOOL_CALLS)
        self.assertIsNone(fake.requests[-1]["tools"])  # last request offered no tools
        self.assertEqual(answer, "final")

    def test_model_that_never_stops_calling_tools_is_cut_off(self):
        endless = [tool_call("search_knowledge_base", {"query": f"x{i} printer"}) for i in range(20)]
        a, fake, seen, answer = run(endless)
        self.assertIsInstance(answer, OllamaError)
        self.assertEqual(a.messages[-1]["role"], "system")  # history rolled back

    def test_ollama_error_rolls_back_history(self):
        a, fake, seen, answer = run([OllamaError("Cannot connect to Ollama")])
        self.assertIsInstance(answer, OllamaError)
        self.assertEqual(len(a.messages), 1)

    def test_empty_answer_is_an_error(self):
        a, fake, seen, answer = run([text("   ")])
        self.assertIsInstance(answer, OllamaError)

    def test_fallback_parser_for_tool_call_printed_as_text(self):
        a, fake, seen, answer = run([
            {"role": "assistant", "content": '{"name": "check_network", "arguments": {"hostname": "example.com"}}'},
            text("done"),
        ])
        self.assertEqual(seen[0][0], "check_network")


class GroundingCheckTests(unittest.TestCase):
    def test_invented_kb_id_triggers_one_retry_and_note_is_removed(self):
        a, fake, seen, answer = run([
            text("This is KB-009, restart."),                      # cites an entry it never retrieved
            tool_call("search_knowledge_base", {"query": "high cpu usage"}),
            text("Based on KB-009: close heavy programs."),         # now KB-009 was really retrieved
        ])
        self.assertIn("[Program note]", fake.requests[1]["messages"][-1]["content"])
        self.assertEqual(seen[0][1]["status"], "ok")
        self.assertFalse(any("[Program note]" in str(m.get("content")) for m in a.messages))
        self.assertNotIn("Warning from the program", answer)

    def test_still_invented_after_retry_adds_warning(self):
        a, fake, seen, answer = run([text("KB-007 says so."), text("Really, KB-007 says so.")])
        self.assertIn("Warning from the program", answer)
        self.assertIn("KB-007", answer)

    def test_real_citation_passes_without_retry(self):
        a, fake, seen, answer = run([
            tool_call("search_knowledge_base", {"query": "printer offline"}),
            text("See KB-007."),
        ])
        self.assertEqual(len(fake.requests), 2)
        self.assertNotIn("Warning", answer)

    def test_reset_forgets_known_ids(self):
        a, *_ = run([tool_call("search_knowledge_base", {"query": "printer offline"}), text("KB-007")])
        self.assertTrue(a.known_kb_ids)
        a.reset()
        self.assertFalse(a.known_kb_ids)


if __name__ == "__main__":
    unittest.main()
