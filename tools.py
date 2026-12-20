"""
Tools the agent can choose to call. Each is a plain Python function with a
docstring — the Gemini SDK reads the docstring and type hints to decide when
and how to call it (automatic function calling), so keep both accurate.
"""
import ast
import operator

from vector_store import embed_query

_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def safe_calculate(expression: str) -> str:
    """Evaluates arithmetic only: no names, calls or attribute access."""
    try:
        tree = ast.parse(expression, mode="eval").body
        return str(_safe_eval(tree))
    except Exception as e:
        return f"Could not evaluate expression: {e}"


def build_tools(client, store):
    """Returns the tool functions bound to this session's client and
    document store, ready to pass into GenerateContentConfig(tools=...)."""

    def search_documents(query: str) -> str:
        """Search the uploaded documents for information relevant to the query.
        Use this whenever the question could be answered by a contract,
        technical document, or paper the user has uploaded.

        Args:
            query: what to search for in the uploaded documents.
        """
        if store.count() == 0:
            return "No documents have been uploaded yet."
        matches = store.search(embed_query(client, query), k=4)
        if not matches:
            return "No relevant passages found in the uploaded documents."
        return "\n\n---\n\n".join(f"[{m['source']}]\n{m['text']}" for m in matches)

    def web_search(query: str) -> str:
        """Search the public web for information. Use this when the answer is
        not likely to be in the user's uploaded documents — general knowledge,
        current events, or anything document search didn't find.

        Args:
            query: what to search for on the web.
        """
        try:
            from ddgs import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
        except Exception as e:
            return f"Web search failed: {e}"
        if not results:
            return "No web results found."
        return "\n\n".join(f"{r['title']}: {r['body']}" for r in results)

    def calculate(expression: str) -> str:
        """Evaluate a mathematical expression, e.g. "48000 / 4" or "12000 * 4".
        Use this for any arithmetic instead of doing math yourself.

        Args:
            expression: a mathematical expression using +, -, *, /, %, ** and numbers.
        """
        return safe_calculate(expression)

    return [search_documents, web_search, calculate]
