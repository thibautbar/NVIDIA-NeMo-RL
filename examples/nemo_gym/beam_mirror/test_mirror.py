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

"""Offline checks for the frozen split, Gym tool schema and TB2 sessions."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from beam_mirror.prepare import SPLIT_PATH, gym_rows, membership
from fastapi.testclient import TestClient
from nemo_gym.client import ServerClient
from nemo_gym.server_runtime import (
    ResourcesSeedRejectedError,
    ResourcesSessionLostError,
)
from resources_servers.mirror_openenv.app import (
    MirrorConfig,
    MirrorResourcesServer,
    MirrorSeed,
)
from responses_api_agents.simple_agent.app import SimpleAgentRunRequest


def _catalog():
    return {
        "tasks": [
            {
                "task_id": task_id,
                "split": split,
                "instruction": f"Fix {task_id}",
                "verifier_files": {"test.sh": "secret"},
            }
            for task_id, split in membership().items()
        ]
    }


def test_frozen_split_and_schema():
    rows = gym_rows(_catalog())
    assert [len(rows[key]) for key in ("train", "test")] == [53, 14]
    assert "secret" not in json.dumps(rows)
    for row in rows["train"] + rows["test"]:
        request = SimpleAgentRunRequest.model_validate(row)
        assert [t["name"] for t in request.responses_create_params.tools] == ["bash"]


@pytest.mark.parametrize("error", ["missing", "duplicate", "split", "excluded"])
def test_invalid_catalog(error):
    catalog = _catalog()
    tasks = catalog["tasks"]
    if error == "missing":
        tasks.pop()
    elif error == "duplicate":
        tasks.append(tasks[0])
    elif error == "split":
        tasks[0]["split"] = "test"
    else:
        tasks[0]["task_id"] = json.loads(SPLIT_PATH.read_text())["excluded"][0]
    with pytest.raises(ValueError):
        gym_rows(catalog)


def _server(tmp_path):
    log = tmp_path / "verdicts.jsonl"
    server = MirrorResourcesServer(
        config=MirrorConfig(
            host="127.0.0.1",
            port=8088,
            name="mirror_tools",
            entrypoint="app.py",
            env_class="unittest.mock.AsyncMock",
            action_class="types.SimpleNamespace",
            base_url="http://test",
            max_sessions=1,
            verdict_log=log,
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    return server, log


@pytest.mark.parametrize("split,score", [("train", 1), ("test", 0), ("test", None)])
def test_task_routing_and_retained_verdict(tmp_path, split, score):
    server, log = _server(tmp_path)
    row = gym_rows(_catalog())[split][-1]
    task_id = row["mirror_id"]
    env = AsyncMock()
    server._env_class = MagicMock(return_value=env)
    env.reset.return_value = SimpleNamespace(
        observation=SimpleNamespace(
            success=True, task_id=task_id, instruction=f"Fix {task_id}"
        ),
        done=False,
    )
    env.step.side_effect = [
        SimpleNamespace(
            observation=SimpleNamespace(
                success=True, output="ok", info={"exit_code": 0}
            ),
            done=False,
        ),
        SimpleNamespace(
            observation=SimpleNamespace(
                success=True,
                info={"evaluation_status": "graded", "harness": "tests/test.sh"},
            ),
            done=True,
            reward=score,
        ),
    ]
    verify = {
        "responses_create_params": row["responses_create_params"],
        "response": {
            "id": "test",
            "output": [],
            "created_at": 0,
            "model": "test",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        },
    }
    with TestClient(server.setup_webserver()) as client:
        client.post("/seed_session", json=row).raise_for_status()
        env.reset.assert_awaited_once_with(task_id=task_id)
        assert server._slots.locked()
        assert (
            client.post(
                "/bash", json={"command": "pwd", "task_id": "other"}
            ).status_code
            == 422
        )
        assert client.post("/bash", json={"command": "pwd"}).text == "ok"
        for _ in range(2):
            response = client.post("/verify", json=verify)
            response.raise_for_status()
            assert response.json()["mask_sample"] is (score is None)
            assert response.json()["reward"] == (score or 0)

    assert not server._slots.locked()
    assert not server._sessions
    env.close.assert_awaited_once()
    assert [a.args[0].action_type for a in env.step.await_args_list] == [
        "exec",
        "evaluate",
    ]
    record = json.loads(log.read_text())
    assert record["task_id"] == task_id
    assert record["commands"] == 1
    assert record["reward"] == score
    assert record["split"] == split


@pytest.mark.parametrize("mismatch", ["split", "task", "instruction", "timeout"])
def test_failed_seed_releases_capacity(tmp_path, mismatch):
    server, log = _server(tmp_path)
    row = gym_rows(_catalog())["train"][0]
    env = AsyncMock()
    server._env_class = MagicMock(return_value=env)
    if mismatch == "split":
        row["mirror_split"] = "test"
    if mismatch == "timeout":
        env.reset.side_effect = TimeoutError()
    else:
        env.reset.return_value = SimpleNamespace(
            observation=SimpleNamespace(
                success=True,
                task_id="wrong" if mismatch == "task" else row["mirror_id"],
                instruction="wrong"
                if mismatch == "instruction"
                else f"Fix {row['mirror_id']}",
            ),
            done=False,
        )
    error = (
        ResourcesSeedRejectedError if mismatch == "split" else ResourcesSessionLostError
    )
    with pytest.raises(error):
        asyncio.run(server._initialize_session("id", MirrorSeed.model_validate(row)))
    if mismatch == "split":
        server._env_class.assert_not_called()
    else:
        env.close.assert_awaited_once()
    assert not server._slots.locked()
    assert not server._sessions
    assert not log.exists()
