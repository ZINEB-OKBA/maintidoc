"""Client MCP synchrone : lance le serveur de maintenance en sous-processus (stdio) pour UN utilisateur donné."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from . import config


class MaintenanceClient:
    """Chaque appel ouvre une session courte (prototype). Ne lève jamais : renvoie {"ok": False, ...} en cas de panne."""

    def __init__(self, user: str, timeout: float = 30.0, extra_env: dict | None = None):
        self.user = user
        self.timeout = timeout
        self.extra_env = extra_env or {}

    def _params(self):
        from mcp import StdioServerParameters
        env = {"MAINTIDOC_USER": self.user}
        for key in ("MAINTIDOC_DB", "MAINTIDOC_APPROVAL_SECRET", "SYSTEMROOT", "PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(self.extra_env)
        return StdioServerParameters(command=sys.executable, args=["-m", "maintenance_server.server"],
                                     env=env, cwd=str(config.ROOT))

    async def _call(self, tool: str, arguments: dict) -> dict:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        async with stdio_client(self._params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await asyncio.wait_for(session.call_tool(tool, arguments), timeout=self.timeout)
        is_error = getattr(result, "is_error", getattr(result, "isError", False))
        texts = [c.text for c in result.content if getattr(c, "text", None)]
        if is_error:
            return {"ok": False, "error": "tool_error", "message": " ".join(texts) or "erreur d'outil"}
        structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
        if isinstance(structured, dict) and structured:
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        try:
            return json.loads(texts[0])
        except (IndexError, json.JSONDecodeError):
            return {"ok": False, "error": "bad_response", "message": "Réponse MCP illisible."}

    def call(self, tool: str, arguments: dict) -> dict:
        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._call(tool, arguments))
            with ThreadPoolExecutor(max_workers=1) as pool:     # une boucle tourne déjà (Jupyter) : thread dédié
                return pool.submit(asyncio.run, self._call(tool, arguments)).result()
        except Exception as ex:                                  # serveur absent, délai dépassé, ...
            return {"ok": False, "error": "mcp_unavailable", "message": f"{type(ex).__name__}: {ex}"}
