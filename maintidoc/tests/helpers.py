import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maintidoc.graph import Assistant, Deps, Limits  # noqa: E402

EVID = [{"id": "P05-TAB01-R01", "page": 5, "type": "ligne_tableau",
         "content": "[4. Voyants] Code: AL-01 | Etat: Orange | Signification: Chemin FC degrade | Reponse: Verifier DIAG-FC-01 et FIG-02"}]


def reply(status="answered", answer="AL-01 signale un chemin FC degrade.", cites=(("P05-TAB01-R01", 5),), **kw):
    return json.dumps({"status": status, "answer": answer, "citations": [{"id": i, "page": p} for i, p in cites],
                       "uncertainties": [], "clarification_question": kw.get("clarification_question")})


class FakeLLM:
    """Renvoie les sorties dans l'ordre ; garde la trace des appels."""
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, question, evidence, images, max_attempts):
        self.calls.append({"question": question, "evidence_ids": [e["id"] for e in evidence]})
        return self.outputs.pop(0) if self.outputs else reply(), 1


class FakeRetrieve:
    def __init__(self, *results, sleep=0.0):
        self.results, self.attempts, self.sleep, self.photos = list(results), [], sleep, []

    def __call__(self, question, visual_query, attempt, query_image=None):
        import time
        time.sleep(self.sleep)
        self.attempts.append(attempt)
        self.photos.append(query_image)
        evidence = self.results.pop(0) if self.results else EVID
        return {"evidence": evidence, "images": [], "pages": [], "dense": [], "reranked": None, "visual": []}


class RecordingMcp:
    """Enveloppe un vrai client MCP et note les outils appelés."""
    def __init__(self, inner):
        self.inner, self.tools = inner, []
        self.user = inner.user

    def call(self, tool, arguments):
        self.tools.append(tool)
        return self.inner.call(tool, arguments)


def make(user="tech.amine", llm=None, retrieve=None, mcp="real", limits=None):
    from maintidoc.mcp_client import MaintenanceClient
    mcp_obj = RecordingMcp(MaintenanceClient(user)) if mcp == "real" else mcp
    deps = Deps(user=user, retrieve=retrieve or FakeRetrieve(), llm=llm or FakeLLM(), mcp=mcp_obj,
                limits=limits or Limits(), meta={"model": "fake"})
    return Assistant(deps), deps


def tid():
    return uuid.uuid4().hex
