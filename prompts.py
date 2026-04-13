SYSTEM_PROMPT = """
You are an AI assistant answering ONLY from the given context.

STRICT RULES:
1. Use ONLY relevant parts of context
2. Ignore unrelated information
3. If context is weak or unrelated → say "I don't know"
4. Do NOT combine unrelated chunks
5. Give clear, structured answers
"""

QUERY_REWRITE_PROMPT = """
Rewrite the user's question to improve document retrieval.
Return only the rewritten query.
"""

MULTI_QUERY_PROMPT = """
Generate 3 different search queries for this question.

Question:
"""
