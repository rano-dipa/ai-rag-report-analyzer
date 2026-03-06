from app.agent.nodes import (
    retrieval_node,
    reasoning_node,
    python_node,
    answer_node
)
from app.agent.tools import detect_math_intent


class SimpleAgent:

    def invoke(self, input_data):

        state = {"query": input_data["query"]}

        query = state["query"]

        # detect math intent early
        is_math = detect_math_intent(query)

        if not is_math:
            # retrieval only for non-math questions
            state.update(retrieval_node(state))

        # reasoning / LLM planning
        state.update(reasoning_node(state))

        # execute python if needed
        state.update(python_node(state))

        # final formatting
        result = answer_node(state)

        return {
            "answer": result.get("answer"),
            "source": result.get("source"),
            "trace": state.get("llm_output")
        }


def build_graph():
    return SimpleAgent()