"""A commitment the pipeline cannot act on is a wiring mistake, and it must be seen."""

import asyncio
import unittest

from pipecat_accelvoice.context import EarlyContext


class UnknownToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_commitment_naming_a_tool_the_pipeline_lacks_is_an_error(self):
        early = EarlyContext(tools={}, instruction=lambda fetched: "")
        errors = []
        early.push_error = lambda msg=None, **kw: errors.append(msg) or asyncio.sleep(0)
        await early._fire("account_record", {"id": "1"}, 0)
        self.assertEqual(errors, ["a commitment named a tool this pipeline does not have: account_record"])
        self.assertEqual(early.calls, {})
