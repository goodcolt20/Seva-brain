"""
Seva Brain — MCP Memory Server

Lightweight MCP server that exposes three tools to LibreChat:
  store_fact     — send a fact to Kumbu for embedding and storage
  retrieve_facts — query Kumbu semantically and return matching facts
  retract_fact   — delete a fact from Kumbu's vector store

All storage, embedding, and search is handled by kumbu-brain.
Seva is the MCP interface only.
"""

import httpx
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os
load_dotenv()

# --- Configuration ---
KUMBU_URL = os.getenv("KUMBU_URL")
MCP_HOST  = os.getenv("MCP_HOST")
MCP_PORT  = int(os.getenv("MCP_PORT","9000")
TIMEOUT   = 30.0

mcp = FastMCP("seva-brain", host=MCP_HOST, port=MCP_PORT)


# --- Helper ---
async def kumbu(method: str, endpoint: str, **kwargs) -> dict:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        response = await getattr(client, method)(f"{KUMBU_URL}{endpoint}", **kwargs)
        response.raise_for_status()
        return response.json()


# --- MCP Tools ---

@mcp.tool()
async def store_fact(statement: str) -> str:
    """
    Store a fact in long-term memory.

    Write a clear, self-contained natural language statement.
    The fact will be embedded and stored semantically so it
    can be retrieved later by meaning, not just keywords.

    Examples:
        store_fact("Colton's favorite dinosaur is Deinosuchus")
        store_fact("Rafi 1 runs the Hermes agent and Discord bot")
        store_fact("Kumbu is a Raspberry Pi 5 16GB dedicated to vector memory")

    Args:
        statement: A complete sentence describing the fact to remember.
    """
    result = await kumbu("post", "/store", json={"statement": statement})
    return f"Stored: {result['statement']}"


@mcp.tool()
async def retrieve_facts(query: str) -> str:
    """
    Search long-term memory for facts relevant to a query.

    Uses semantic similarity — you don't need exact keywords,
    just describe what you're looking for naturally.

    Examples:
        retrieve_facts("what does Colton like")
        retrieve_facts("which machine handles inference")
        retrieve_facts("what is Deinostatus")

    Args:
        query: A natural language question or topic to search for.
    """
    result = await kumbu("post", "/retrieve", json={"query": query})

    if not result["results"]:
        return "No relevant facts found."

    lines = [f"- {r['statement']} (score: {r['score']})" for r in result["results"]]
    return "\n".join(lines)


@mcp.tool()
async def retract_fact(statement: str) -> str:
    """
    Remove a fact from long-term memory.

    Provide the original statement or something very close to it.
    The closest matching fact will be deleted if the match is strong enough.

    Examples:
        retract_fact("Colton's favorite dinosaur is Deinosuchus")

    Args:
        statement: The fact to remove, as close to the original as possible.
    """
    try:
        result = await kumbu("delete", "/retract", json={"statement": statement})
        return f"Retracted: {result['statement']}"
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return f"No closely matching fact found to retract: {statement}"
        raise

if __name__ == "__main__":
    mcp.run(transport="sse")
