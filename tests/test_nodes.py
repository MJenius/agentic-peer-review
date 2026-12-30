import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from graph import nodes
from graph.workflow import app


class NodeRegressionTests(unittest.TestCase):
    def setUp(self):
        self.state = {"messages": [HumanMessage(content="A research idea")], "debate_round": 2}

    def test_all_specialists_consume_a_turn(self):
        model = Mock()
        model.invoke.side_effect = lambda _: AIMessage(content="review")
        model.bind_tools.return_value = model
        with patch.object(nodes, "_model", return_value=model):
            for fn in (nodes.proponent_node, nodes.critic_node, nodes.librarian_node,
                       nodes.novelty_node, nodes.methodology_node):
                with self.subTest(fn=fn.__name__):
                    result = fn(self.state)
                    self.assertEqual(result["debate_round"], 3)
                    self.assertEqual(result["current_speaker"], result["messages"][0].name)

    def test_turn_counter_defaults_to_zero(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content="review")
        with patch.object(nodes, "_model", return_value=model):
            self.assertEqual(nodes.proponent_node({"messages": []})["debate_round"], 1)

    def test_hard_stop_does_not_call_provider(self):
        with patch.object(nodes, "_model") as model:
            result = nodes.supervisor_node({**self.state, "debate_round": nodes.MAX_DEBATE_TURNS})
            self.assertEqual(result["next_speaker"], "End")
            model.assert_not_called()

    def test_empty_conversation_ends(self):
        with patch.object(nodes, "_model") as model:
            self.assertEqual(nodes.supervisor_node({"messages": []})["next_speaker"], "End")
            model.assert_not_called()

    def test_supervisor_ends_on_provider_error_or_unsupported_route(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = RuntimeError("offline")
        with patch.object(nodes, "_model", return_value=model):
            self.assertEqual(nodes.supervisor_node(self.state)["next_speaker"], "End")

        with patch.object(nodes, "_model", side_effect=RuntimeError("provider unavailable")):
            self.assertEqual(nodes.supervisor_node(self.state)["next_speaker"], "End")

        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = SimpleNamespace(
            next_speaker="Unexpected_Node",
        )
        with patch.object(nodes, "_model", return_value=model):
            self.assertEqual(nodes.supervisor_node(self.state)["next_speaker"], "End")

    def test_supervisor_routes_valid_speaker_before_limit(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = SimpleNamespace(
            next_speaker="Critic",
        )
        with patch.object(nodes, "_model", return_value=model):
            result = nodes.supervisor_node({
                **self.state,
                "debate_round": nodes.MAX_DEBATE_TURNS - 1,
            })
        self.assertEqual(result["next_speaker"], "Critic")

    def test_unknown_and_failed_calls_produce_matching_tool_messages(self):
        failed_tool = Mock()
        failed_tool.name = "failed"
        failed_tool.invoke.side_effect = RuntimeError("sensitive exception detail")
        successful_tool = Mock()
        successful_tool.name = "available"
        successful_tool.invoke.return_value = [{"title": "A paper"}]
        calls = SimpleNamespace(tool_calls=[
            {"name": "missing", "args": {}, "id": "id1"},
            {"name": "failed", "args": {}, "id": "id2"},
            {"name": "available", "args": {"query": "paper"}, "id": "id3"},
        ])
        messages = nodes.execute_tools_inline(calls, [failed_tool, successful_tool])
        self.assertEqual([m.tool_call_id for m in messages], ["id1", "id2", "id3"])
        self.assertTrue(all(isinstance(message, ToolMessage) for message in messages))
        self.assertIn("unknown tool", messages[0].content)
        self.assertIn("No evidence retrieved", messages[1].content)
        self.assertNotIn("sensitive exception detail", messages[1].content)
        self.assertIn("A paper", messages[2].content)
        successful_tool.invoke.assert_called_once_with({"query": "paper"})

    def test_librarian_synthesis_uses_unbound_model_and_matching_tool_result(self):
        model = Mock()
        bound = model.bind_tools.return_value
        bound.invoke.return_value = AIMessage(content="", tool_calls=[
            {"name": "missing", "args": {}, "id": "tool1"},
        ])
        model.invoke.return_value = AIMessage(content="search inconclusive")
        with patch.object(nodes, "_model", return_value=model):
            result = nodes.librarian_node(self.state)
        self.assertEqual(result["messages"][0].content, "search inconclusive")
        self.assertEqual(result["messages"][0].name, "Librarian")
        self.assertEqual(result["debate_round"], 3)
        bound.invoke.assert_called_once()
        model.invoke.assert_called_once()
        synthesis_messages = model.invoke.call_args.args[0]
        self.assertTrue(any(isinstance(message, ToolMessage) for message in synthesis_messages))
        self.assertTrue(any(
            isinstance(message, SystemMessage) and "missing search results" in message.content
            for message in synthesis_messages
        ))

    def test_novelty_synthesis_failure_is_inconclusive(self):
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[{"name": "search_arxiv", "args": {}, "id": "tool1"}],
        )
        model.invoke.return_value = AIMessage(
            content="", tool_calls=[{"name": "search_arxiv", "args": {}, "id": "tool2"}],
        )
        with patch.object(nodes, "_model", return_value=model), patch.object(
            nodes, "execute_tools_inline", return_value=[
                ToolMessage(tool_call_id="tool1", content="no results", name="search_arxiv"),
            ],
        ):
            result = nodes.novelty_node(self.state)
        self.assertEqual(
            result["messages"][0].content,
            "Literature search response was inconclusive; no supported conclusion can be drawn.",
        )
        self.assertEqual(result["messages"][0].name, "Novelty_Detector")
        model.invoke.assert_called_once()

    def test_empty_response_without_tool_call_is_inconclusive(self):
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(content="")
        with patch.object(nodes, "_model", return_value=model):
            result = nodes.librarian_node(self.state)
        self.assertIn("inconclusive", result["messages"][0].content)
        model.invoke.assert_not_called()

    def test_search_provider_and_synthesis_errors_return_inconclusive_turns(self):
        with patch.object(nodes, "_model", side_effect=RuntimeError("provider unavailable")):
            result = nodes.librarian_node(self.state)
        self.assertIn("request failed", result["messages"][0].content)
        self.assertEqual(result["debate_round"], 3)

        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[{"name": "unknown", "args": {}, "id": "tool1"}],
        )
        model.invoke.side_effect = RuntimeError("synthesis unavailable")
        with patch.object(nodes, "_model", return_value=model):
            result = nodes.novelty_node(self.state)
        self.assertIn("inconclusive", result["messages"][0].content)
        self.assertEqual(result["messages"][0].name, "Novelty_Detector")
        self.assertEqual(result["debate_round"], 3)

    def test_compiled_graph_terminates_after_maximum_specialist_turns(self):
        class FakeModel:
            def __init__(self):
                self.routing_calls = 0

            def with_structured_output(self, _schema):
                return self

            def invoke(self, messages):
                if isinstance(messages[0], SystemMessage) and "Debate Supervisor" in messages[0].content:
                    self.routing_calls += 1
                    return SimpleNamespace(next_speaker="Proponent")
                return AIMessage(content="specific, testable review")

        model = FakeModel()
        with patch.object(nodes, "_model", return_value=model):
            final_state = app.invoke({"messages": [HumanMessage(content="Research proposal")]})
        self.assertEqual(final_state["debate_round"], nodes.MAX_DEBATE_TURNS)
        self.assertEqual(len(final_state["messages"]), nodes.MAX_DEBATE_TURNS + 1)
        self.assertEqual(model.routing_calls, nodes.MAX_DEBATE_TURNS)


if __name__ == "__main__":
    unittest.main()
