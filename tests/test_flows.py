"""Unit tests for guided support flows and follow-up mappings."""

from __future__ import annotations

import unittest

from voice_agent.flows import FLOWS_BY_ID, build_flow_prompts, build_followup_map


class FlowsTests(unittest.TestCase):
    def test_build_flow_prompts_includes_all_filled_fields(self) -> None:
        display, search = build_flow_prompts(
            "troubleshoot",
            {
                "stage": "Auth / Keys",
                "symptom": "401 Unauthorized on /crawl",
                "tried": "Checked .env",
            },
        )
        self.assertIn("Troubleshoot an error", display)
        self.assertIn("401 Unauthorized on /crawl", display)
        self.assertIn("Auth / Keys", search)
        self.assertIn("Checked .env", search)

    def test_build_followup_map_limits_to_three_items(self) -> None:
        mapping = build_followup_map(["One", "Two", "Three", "Four"])
        self.assertEqual(len(mapping), 3)
        self.assertTrue(all(k.startswith(":material/") for k in mapping))
        self.assertIn("troubleshoot", FLOWS_BY_ID)


if __name__ == "__main__":
    unittest.main()
