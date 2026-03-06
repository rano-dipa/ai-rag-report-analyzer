from app.agent.graph import build_agent

# instantiate agent once for the app process
_agent = build_agent()

def query_agent(query: str):
    """
    Simple wrapper used by FastAPI route.
    Returns dict: {"query":..., "answer":..., "source":...}
    """
    return _agent(query)