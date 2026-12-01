"""Tests for opt-in Hermes CuendillarMemoryProvider plugin."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest

PLUGIN_INIT = pathlib.Path("/home/tussie/.hermes/plugins/cuendillar_memory/__init__.py")


def _load_provider_module():
    spec = importlib.util.spec_from_file_location("cuendillar_memory_plugin", PLUGIN_INIT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestHermesCuendillarProvider(unittest.TestCase):
    def test_provider_lifecycle_tools_and_prefetch(self) -> None:
        mod = _load_provider_module()
        prov = mod.CuendillarMemoryProvider()
        self.assertEqual(prov.name, "cuendillar_memory")
        self.assertTrue(prov.is_available())
        self.assertEqual(
            {s["name"] for s in prov.get_tool_schemas()},
            {"cuendillar_remember", "cuendillar_recall", "cuendillar_archive", "cuendillar_stats"},
        )

        with tempfile.TemporaryDirectory() as td:
            prov.initialize("sess-1", hermes_home=td, agent_context="primary")
            try:
                rem = json.loads(
                    prov.handle_tool_call(
                        "cuendillar_remember",
                        {"content": "Vi installerte solcellepanel og 12V litiumbatteri på familiehytta for belysning og strøm uten strømnett.", "category": "project", "tags": ["hytte", "solcelle"]},
                    )
                )
                self.assertEqual(rem["action"], "stored")

                rec = json.loads(prov.handle_tool_call("cuendillar_recall", {"query": "avkoblet strømforsyning på feriestedet"}))
                self.assertEqual(rec["count"], 1)
                self.assertEqual(rec["results"][0]["id"], rem["id"])

                pref = prov.prefetch("Husker du hvordan vi fikset strøm på hytta?")
                self.assertIn("<cuendillar_memory_recall>", pref)
                self.assertIsNotNone(prov.recall_status())

                st = json.loads(prov.handle_tool_call("cuendillar_stats", {}))
                self.assertEqual(st["active"], 1)

                arc = json.loads(prov.handle_tool_call("cuendillar_archive", {"memory_id": rem["id"]}))
                self.assertTrue(arc["archived"])
            finally:
                prov.shutdown()


if __name__ == "__main__":
    unittest.main()
