#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gemini Live model turn parts handling."""

import unittest
from types import SimpleNamespace

from pipecat.frames.frames import LLMFullResponseStartFrame, LLMThoughtEndFrame, LLMThoughtStartFrame
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService


class _FakeService:
    def __init__(self):
        self.frames = []
        self._bot_is_responding = True
        self._sample_rate = 16000
        self._bot_text_buffer = ""
        self._search_result_buffer = ""
        self._bot_audio_buffer = bytearray()
        self._accumulated_grounding_metadata = None

    async def stop_ttfb_metrics(self):
        pass

    async def _set_bot_is_responding(self, responding):
        self._bot_is_responding = responding

    async def push_frame(self, frame):
        self.frames.append(frame)


class TestGeminiLiveModelTurnParts(unittest.IsolatedAsyncioTestCase):
    async def test_processes_parts_after_a_thought_part(self):
        service = _FakeService()
        thought = SimpleNamespace(text="thinking", thought=True, inline_data=None)
        audio = SimpleNamespace(
            text=None,
            thought=None,
            inline_data=SimpleNamespace(mime_type="audio/pcm;rate=16000", data=b"\x01\x02"),
        )
        msg = SimpleNamespace(
            server_content=SimpleNamespace(
                model_turn=SimpleNamespace(parts=[thought, audio]),
                grounding_metadata=None,
                turn_complete=False,
                interrupted=False,
            )
        )
        await GeminiLiveLLMService._handle_msg_model_turn(service, msg)
        frame_types = [type(f) for f in service.frames]
        self.assertIn(LLMThoughtStartFrame, frame_types)
        self.assertIn(LLMThoughtEndFrame, frame_types)
        self.assertTrue(any(hasattr(f, "audio") for f in service.frames))
        self.assertEqual(bytes(service._bot_audio_buffer), b"\x01\x02")
