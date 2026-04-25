"""
Seva Brain — MCP Memory Server

Lightweight MCP server that exposes tools to LibreChat:
  store_fact     — send a fact to Kumbu for embedding and storage
  retrieve_facts — query Kumbu semantically and return matching facts
  retract_fact   — delete a fact from Kumbu's vector store

  create_project      — create a named project to track work
  add_step            — append a step to a project
  complete_step       — mark a step done
  list_projects       — summarise all active projects
  get_project         — full detail on one project
  update_project_status — archive or close a project

All Kumbu storage/search is handled by kumbu-brain.
Todo data is stored locally in a JSON file on disk.
"""

import json
import time
from datetime import datetime, timezone

import httpx
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os
load_dotenv()

# --- Configuration ---
KUMBU_URL = os.getenv("KUMBU_URL")
MCP_HOST  = os.getenv("MCP_HOST")
MCP_PORT  = int(os.getenv("MCP_PORT", "9000"))
TIMEOUT   = 30.0
TODO_FILE = os.getenv("TODO_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "todo_data.json"))

mcp = FastMCP(
    "seva-brain",
    host=MCP_HOST,
    port=MCP_PORT,
    instructions=(
        "seva-brain provides two categories of tools.\n\n"
        "MEMORY TOOLS — long-term semantic memory backed by a vector store:\n"
        "  store_fact      — save any fact, preference, or piece of information to memory\n"
        "  retrieve_facts  — search memory by meaning to recall stored facts\n"
        "  retract_fact    — permanently delete a fact from memory\n\n"
        "PROJECT / TODO TOOLS — local task and checklist tracking:\n"
        "  create_project        — start a new project, task list, or goal to track\n"
        "  add_step              — append a todo item or action step to a project\n"
        "  complete_step         — mark a todo item or step as done\n"
        "  list_projects         — show all active projects and their progress\n"
        "  get_project           — show every step and detail for one project\n"
        "  update_project_status — archive, complete, or reactivate a project\n\n"
        "Always prefer these tools over trying to answer from context when the user "
        "asks to remember something, track a task, manage a todo list, or check on "
        "a project's progress."
    ),
)


# --- Todo helpers ---

def _load_todos() -> dict:
    if not os.path.exists(TODO_FILE):
        return {"projects": {}}
    with open(TODO_FILE, "r") as f:
        return json.load(f)

def _save_todos(data: dict) -> None:
    with open(TODO_FILE, "w") as f:
        json.dump(data, f, indent=2)

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Kumbu helper ---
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

@mcp.tool()
async def create_project(name: str, description: str = "") -> str:
    """
    Create a new project or todo list to track a multi-step piece of work.

    Use this whenever the user wants to start tracking a goal, task list,
    project, or set of action items. Returns the project ID — pass it to
    add_step to add todos/steps, or to list_projects/get_project to review progress.

    Examples:
        create_project("Build Rafi 2 hardware", "Assemble and configure the second node")
        create_project("Migrate Kumbu to SSD")
        create_project("Weekend tasks", "Errands and chores to complete")

    Args:
        name: Short human-readable project or task-list name.
        description: Optional longer description of the goal or context.
    """
    data = _load_todos()
    pid = f"proj_{int(time.time() * 1000)}"
    data["projects"][pid] = {
        "id": pid,
        "name": name,
        "description": description,
        "created_at": _now(),
        "status": "active",
        "steps": [],
    }
    _save_todos(data)
    return f"Created project '{name}' with ID: {pid}"


@mcp.tool()
async def add_step(project_id: str, title: str, notes: str = "") -> str:
    """
    Add a todo item or action step to an existing project.

    Use this to append any task, subtask, checklist item, or action to a project.
    Steps are added in order and start as pending. Returns the step ID.

    Examples:
        add_step("proj_1713600000000", "Order NVMe drive", "Need 1TB PCIe Gen 4")
        add_step("proj_1713600000000", "Flash OS image")
        add_step("proj_1713600000000", "Buy groceries", "Milk, eggs, bread")

    Args:
        project_id: The project ID returned by create_project.
        title: Short description of the todo item or action step.
        notes: Optional extra context, details, or sub-items.
    """
    data = _load_todos()
    project = data["projects"].get(project_id)
    if not project:
        return f"Project not found: {project_id}"
    sid = f"step_{int(time.time() * 1000)}"
    project["steps"].append({
        "id": sid,
        "title": title,
        "notes": notes,
        "status": "pending",
        "created_at": _now(),
        "completed_at": None,
    })
    _save_todos(data)
    return f"Added step '{title}' with ID: {sid}"


@mcp.tool()
async def complete_step(project_id: str, step_id: str) -> str:
    """
    Mark a todo item or step as done/completed.

    Use this when the user says a task is finished, checked off, or done.
    Timestamps the completion automatically.

    Examples:
        complete_step("proj_1713600000000", "step_1713600001000")

    Args:
        project_id: The project containing the step.
        step_id: The step ID returned by add_step.
    """
    data = _load_todos()
    project = data["projects"].get(project_id)
    if not project:
        return f"Project not found: {project_id}"
    for step in project["steps"]:
        if step["id"] == step_id:
            step["status"] = "done"
            step["completed_at"] = _now()
            _save_todos(data)
            return f"Completed step: {step['title']}"
    return f"Step not found: {step_id}"


@mcp.tool()
async def list_projects(include_completed: bool = False) -> str:
    """
    List all active projects, todo lists, and their step/task progress.

    Use this when the user asks what tasks or projects are in progress,
    wants an overview of their todo lists, or asks "what am I tracking?"
    By default only shows active projects. Set include_completed=True
    to also see completed and archived projects.

    Examples:
        list_projects()
        list_projects(include_completed=True)

    Args:
        include_completed: If True, include completed and archived projects too.
    """
    data = _load_todos()
    projects = list(data["projects"].values())
    if not include_completed:
        projects = [p for p in projects if p["status"] == "active"]
    if not projects:
        return "No projects found."
    lines = []
    for p in projects:
        done = sum(1 for s in p["steps"] if s["status"] == "done")
        total = len(p["steps"])
        lines.append(f"[{p['id']}] {p['name']} ({p['status']}) — {done}/{total} steps done")
        if p["description"]:
            lines.append(f"    {p['description']}")
    return "\n".join(lines)


@mcp.tool()
async def get_project(project_id: str) -> str:
    """
    Get full details for a project or todo list, including every step and its status.

    Use this when the user asks for details on a specific project, wants to
    see all their tasks for a goal, or needs to know which steps are done vs pending.

    Examples:
        get_project("proj_1713600000000")

    Args:
        project_id: The project ID to inspect (from create_project or list_projects).
    """
    data = _load_todos()
    project = data["projects"].get(project_id)
    if not project:
        return f"Project not found: {project_id}"
    lines = [
        f"Project: {project['name']} [{project['status']}]",
        f"ID: {project['id']}",
        f"Created: {project['created_at']}",
    ]
    if project["description"]:
        lines.append(f"Description: {project['description']}")
    lines.append(f"Steps ({len(project['steps'])}):")
    for i, s in enumerate(project["steps"], 1):
        mark = "x" if s["status"] == "done" else " "
        lines.append(f"  {i}. [{mark}] {s['title']} ({s['id']})")
        if s["notes"]:
            lines.append(f"       Notes: {s['notes']}")
        if s["completed_at"]:
            lines.append(f"       Completed: {s['completed_at']}")
    return "\n".join(lines)


@mcp.tool()
async def update_project_status(project_id: str, status: str) -> str:
    """
    Mark a project or todo list as completed, archived, or reopen it as active.

    Use 'completed' when all tasks/steps are done and the goal is achieved.
    Use 'archived' to hide a project without deleting it (e.g. abandoned work).
    Use 'active' to reopen or unarchive a project.

    Examples:
        update_project_status("proj_1713600000000", "completed")
        update_project_status("proj_1713600000000", "archived")

    Args:
        project_id: The project or todo list to update.
        status: One of 'active', 'completed', or 'archived'.
    """
    valid = {"active", "completed", "archived"}
    if status not in valid:
        return f"Invalid status '{status}'. Must be one of: {', '.join(sorted(valid))}"
    data = _load_todos()
    project = data["projects"].get(project_id)
    if not project:
        return f"Project not found: {project_id}"
    project["status"] = status
    _save_todos(data)
    return f"Project '{project['name']}' status set to '{status}'"


if __name__ == "__main__":
    mcp.run(transport="sse")
