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

"""NeMo Gym OpenEnv adapter for remote, terminally graded TB2 sessions."""

from fastapi import Request
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    lost_session_verification,
)
from pydantic import BaseModel, Field
from resources_servers.openenv.app import (
    OpenEnvResourcesServer,
    OpenEnvResourcesServerConfig,
    SessionState,
)
from websockets.exceptions import ConnectionClosed

# OpenEnv reports server-side WebSocket error frames as RuntimeError.
_ENV_ERRORS = (TimeoutError, ConnectionError, ConnectionClosed, RuntimeError)


class Command(BaseModel, extra="forbid"):
    command: str = Field(min_length=1)


class TB2Session(SessionState):
    task_id: str


class TB2Config(OpenEnvResourcesServerConfig):
    base_url: str
    message_timeout_s: float = 3600
    max_output_chars: int = Field(default=6000, gt=0)


class TB2ResourcesServer(OpenEnvResourcesServer):
    config: TB2Config

    async def initialize_session_state(
        self, session_id: str, body: BaseSeedSessionRequest
    ) -> None:
        await self._reset_session(session_id, self.config.reset_kwargs)

    async def _reset_session(
        self, session_id: str, reset_kwargs: dict, instruction: str | None = None
    ) -> None:
        env = self._env_class(
            base_url=self.config.base_url,
            message_timeout_s=self.config.message_timeout_s,
        )
        # Gym owns cleanup even when the initial WebSocket exchange fails.
        session = TB2Session(
            env=env, initialized=False, task_id=reset_kwargs["task_id"]
        )
        self._sessions[session_id] = session
        try:
            result = await env.reset(**reset_kwargs)
        except _ENV_ERRORS as exc:
            raise ResourcesSessionLostError("OpenEnv reset failed") from exc
        obs = result.observation
        if (
            not obs.success
            or result.done
            or obs.task_id != reset_kwargs["task_id"]
            or (instruction is not None and obs.instruction != instruction)
        ):
            raise ResourcesSessionLostError("OpenEnv did not reset the requested task")
        session.initialized = True

    async def release_session_state(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            await session.env.close()
            del self._sessions[session_id]

    async def _handle_step(self, request: Request, body: Command) -> dict:
        # The inherited route uses a synchronous env. Serialize awaits per cookie.
        async with self.session_lock(request.session[SESSION_ID_KEY]):
            session = self._open_session(request)
            if session.done:
                raise ResourcesSessionLostError("OpenEnv episode ended before grading")
            action = self._action_class(action_type="exec", command=body.command)
            try:
                result = await session.env.step(action)
            except _ENV_ERRORS as exc:
                # A command may already have taken effect. Never replay it.
                session.done = True
                raise ResourcesSessionLostError("OpenEnv command interrupted") from exc
            obs = result.observation
            if not obs.success or result.done:
                session.done = True
                raise ResourcesSessionLostError("OpenEnv could not execute this step")
            session.step_count += 1
            limit = self.config.max_output_chars
            return {
                "output": obs.output[:limit],
                "exit_code": obs.info["exit_code"],
                "timed_out": obs.info.get("timed_out"),
                "truncated": len(obs.output) > limit or bool(obs.info.get("truncated")),
            }

    async def _grade(self, session: TB2Session) -> dict:
        if session.done:
            return lost_session_verification("OpenEnv episode ended before grading")
        action = self._action_class(action_type="evaluate")
        try:
            result = await session.env.step(action)
        except _ENV_ERRORS:
            return lost_session_verification("OpenEnv grading interrupted")
        obs = result.observation
        if (
            obs.success
            and not getattr(obs, "error", None)
            and result.done
            and obs.info.get("evaluation_status") == "graded"
            and obs.info.get("harness") == "tests/test.sh"
            and result.reward in (0, 1)
        ):
            return {"reward": float(result.reward)}
        return lost_session_verification("Missing or invalid TB2 verdict")

    async def verify(
        self, request: Request, body: BaseVerifyRequest
    ) -> BaseVerifyResponse:
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                verdict = lost_session_verification("No live OpenEnv session")
            elif verification.is_live:
                session = self._sessions[session_id]
                verdict = await self._grade(session)
                verification.retain(verdict)
            else:
                verdict = verification.retained
            return BaseVerifyResponse(**(body.model_dump() | verdict))
