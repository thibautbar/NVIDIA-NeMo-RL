# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Bind each Mirror prompt to one remote, terminally graded OpenEnv session."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any, ClassVar, Literal

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from nemo_gym.server_runtime import BaseSeedSessionRequest, ResourcesSeedRejectedError
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from pydantic import Field, PrivateAttr

from beam_mirror.prepare import membership
from beam_openenv import (
    Command,
    TB2Config,
    TB2ResourcesServer,
    TB2Session,
)

SPLITS = membership()


class MirrorSeed(BaseSeedSessionRequest):
    mirror_id: str
    mirror_split: Literal["train", "test"]
    responses_create_params: dict


class MirrorConfig(TB2Config):
    max_sessions: int = Field(default=128, gt=0)
    verdict_log: Path


class MirrorResourcesServer(TB2ResourcesServer):
    config: MirrorConfig
    seed_request_model: ClassVar = MirrorSeed
    _slots: asyncio.BoundedSemaphore = PrivateAttr()
    _owners: set[str] = PrivateAttr(default_factory=set)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._slots = asyncio.BoundedSemaphore(self.config.max_sessions)
        self.config.verdict_log.parent.mkdir(parents=True, exist_ok=True)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/bash")(self.bash)
        return app

    async def initialize_session_state(self, session_id: str, body: MirrorSeed) -> None:
        if SPLITS.get(body.mirror_id) != body.mirror_split:
            raise ResourcesSeedRejectedError("Task outside the frozen split")
        messages = body.responses_create_params.get("input")
        if (
            not isinstance(messages, list)
            or not messages
            or not isinstance(messages[-1], dict)
        ):
            raise ResourcesSeedRejectedError("Missing Mirror prompt")
        prompt = messages[-1].get("content")
        if (
            messages[-1].get("role") != "user"
            or not isinstance(prompt, str)
            or not prompt
        ):
            raise ResourcesSeedRejectedError("Invalid Mirror instruction")
        # Reserve capacity before opening the socket. Failed resets also need cleanup.
        await self._slots.acquire()
        self._owners.add(session_id)
        await self._reset_session(session_id, {"task_id": body.mirror_id}, prompt)

    async def release_session_state(self, session_id: str) -> None:
        try:
            await super().release_session_state(session_id)
        finally:
            if session_id in self._owners:
                self._owners.remove(session_id)
                self._slots.release()

    async def bash(self, request: Request, body: Command) -> PlainTextResponse:
        # SimpleAgent reads the raw response body into the next tool message.
        result = await self._handle_step(request, body)
        return PlainTextResponse(result["output"] or "(no output)")

    async def _grade(self, session: TB2Session) -> dict:
        verdict = await super()._grade(session)
        # The parent retains this verdict. A /verify retry cannot grade twice.
        record = {
            "timestamp": time.time(),
            "task_id": session.task_id,
            "split": SPLITS[session.task_id],
            "commands": session.step_count,
            "reward": None if verdict.get("mask_sample") else verdict["reward"],
        }
        with self.config.verdict_log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return verdict


if __name__ == "__main__":
    MirrorResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MirrorResourcesServer.run_webserver()
