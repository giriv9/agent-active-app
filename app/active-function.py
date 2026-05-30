import os
import json
import uuid
import asyncio
import httpx
import psycopg2
import psycopg2.extras
import nest_asyncio
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, create_model
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool, StructuredTool
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("LOCAL_MODEL", "llama3.2")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "active")
DB_USER = os.getenv("DB_USER", "active")
DB_PASSWORD = os.getenv("DB_PASSWORD", "active")


# ---------------------------------------------------------------------------
# Minimal async MCP client over Streamable HTTP transport
# ---------------------------------------------------------------------------

class _MCPSession:
    """Thin MCP client that speaks JSON-RPC over Streamable HTTP (SSE)."""

    def __init__(self, url: str):
        self.url = url
        self._session_id: Optional[str] = None

    async def _post(self, client: httpx.AsyncClient, payload: dict) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        if self._session_id:
            headers["mcp-session-id"] = self._session_id

        async with client.stream("POST", self.url, json=payload, headers=headers) as response:
            response.raise_for_status()
            if "mcp-session-id" in response.headers:
                self._session_id = response.headers["mcp-session-id"]

            content_type = response.headers.get("content-type", "")
            if "text/event-stream" in content_type:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        if "result" in data:
                            return data["result"]
                        if "error" in data:
                            raise RuntimeError(f"MCP error: {data['error']}")
            else:
                body = await response.aread()
                data = json.loads(body)
                if "result" in data:
                    return data["result"]
                if "error" in data:
                    raise RuntimeError(f"MCP error: {data['error']}")
        return {}

    async def _notify(self, client: httpx.AsyncClient, method: str) -> None:
        headers = {"Content-Type": "application/json"}
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        await client.post(self.url, json={"jsonrpc": "2.0", "method": method}, headers=headers)

    async def initialize(self, client: httpx.AsyncClient) -> None:
        await self._post(client, {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "local-ai-agent", "version": "1.0"},
            },
        })
        await self._notify(client, "notifications/initialized")

    async def list_tools(self, client: httpx.AsyncClient) -> list:
        result = await self._post(client, {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/list",
        })
        return result.get("tools", [])

    async def call_tool(self, client: httpx.AsyncClient, name: str, arguments: dict) -> str:
        result = await self._post(client, {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        content = result.get("content", [])
        return "\n".join(
            item.get("text", str(item)) for item in content if isinstance(item, dict)
        ) or json.dumps(result)


def _mcp_coroutine(name: str):
    """Return an async coroutine that calls the named tool on the MCP server."""
    async def _call(**kwargs) -> str:
        async with httpx.AsyncClient(timeout=30) as client:
            session = _MCPSession(MCP_SERVER_URL)
            await session.initialize(client)
            return await session.call_tool(client, name, kwargs)
    _call.__name__ = name
    return _call


def _schema_to_pydantic(name: str, input_schema: dict):
    """Convert a JSON Schema object to a Pydantic model for LangChain StructuredTool."""
    type_map = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list}
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    fields = {}
    for prop, info in properties.items():
        py_type = type_map.get(info.get("type", "string"), str)
        if prop in required:
            fields[prop] = (py_type, ...)
        else:
            fields[prop] = (py_type, info.get("default", ""))
    return create_model(f"{name}_args", **fields) if fields else None


async def _load_mcp_tools() -> list:
    """Fetch tools from the MCP server and return them as LangChain StructuredTools."""
    async with httpx.AsyncClient(timeout=10) as client:
        session = _MCPSession(MCP_SERVER_URL)
        await session.initialize(client)
        raw_tools = await session.list_tools(client)

    langchain_tools = []
    for t in raw_tools:
        name = t.get("name", "")
        args_schema = _schema_to_pydantic(name, t.get("inputSchema") or {})
        langchain_tools.append(StructuredTool(
            name=name,
            description=t.get("description", ""),
            coroutine=_mcp_coroutine(name),
            args_schema=args_schema,
        ))
    return langchain_tools


# ---------------------------------------------------------------------------
# PostgreSQL tools
# ---------------------------------------------------------------------------

def _get_db_conn():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT,
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
    )


@tool
def get_events_schema() -> str:
    """Get the column names and types of the events table from the RDS PostgreSQL database at localhost:5432."""
    try:
        conn = _get_db_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_name = 'events'
            ORDER BY ordinal_position
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        if not rows:
            return "No 'events' table found in the database."
        return json.dumps([{"column": r[0], "type": r[1], "nullable": r[2]} for r in rows], indent=2)
    except Exception as e:
        return f"Error fetching events schema: {e}"


@tool
def get_events(event_type: str = "", limit: int = 50) -> str:
    """
    Query events from the RDS PostgreSQL database at localhost:5432.
    Optionally filter by event_type substring. Returns up to limit rows as JSON.
    """
    try:
        conn = _get_db_conn()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if event_type:
            cur.execute(
                "SELECT * FROM events WHERE event_type ILIKE %s LIMIT %s",
                (f"%{event_type}%", limit),
            )
        else:
            cur.execute("SELECT * FROM events LIMIT %s", (limit,))
        rows = [dict(r) for r in cur.fetchall()]
        cur.close()
        conn.close()
        return json.dumps(rows, default=str, indent=2)
    except Exception as e:
        return f"Error querying events: {e}"


# ---------------------------------------------------------------------------
# LLM + agent
# ---------------------------------------------------------------------------

try:
    llm = ChatOllama(model=MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    print(f"Language model initialized: {MODEL} via {OLLAMA_BASE_URL}")
except Exception as e:
    print(f"Error initializing language model: {e}")
    llm = None

agent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful local AI agent. Rundida tools are loaded live from an MCP server — "
        "use them for any Rundida-related requests. "
        "Use get_events_schema to understand the events table structure, "
        "then get_events to retrieve event records from the PostgreSQL database.",
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])


async def run_agent(query: str) -> str:
    """Load MCP tools at runtime, combine with DB tools, and invoke the agent."""
    if not llm:
        return "Agent unavailable: language model failed to initialize."

    try:
        mcp_tools = await _load_mcp_tools()
        print(f"Loaded {len(mcp_tools)} tool(s) from MCP server: {[t.name for t in mcp_tools]}")
    except Exception as e:
        print(f"Warning: MCP server at {MCP_SERVER_URL} unreachable — {e}")
        mcp_tools = []

    all_tools = mcp_tools + [get_events_schema, get_events]
    agent = create_tool_calling_agent(llm, all_tools, agent_prompt)
    executor = AgentExecutor(agent=agent, tools=all_tools, verbose=True)
    response = await executor.ainvoke({"input": query})
    return response.get("output", "")


if __name__ == "__main__":
    nest_asyncio.apply()

    async def main():
        test_queries = [
            "What Rundida tools are available?",
            "Show me the events table schema.",
            "Get the latest events from the database.",
        ]
        for q in test_queries:
            print(f"\n{'=' * 60}\nQuery: {q}\n{'=' * 60}")
            print(f"Answer: {await run_agent(q)}")

    asyncio.run(main())