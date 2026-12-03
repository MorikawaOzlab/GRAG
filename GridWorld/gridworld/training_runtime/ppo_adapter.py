"""学習画面用のエージェントとGRAGのセッション保存。"""

import base64
from copy import deepcopy
from io import BytesIO
from itertools import islice
import zlib

import torch

from agents.grag import GRAG
from agents.ppo_agent import PPOAgent


class GRAGSession(GRAG):
    display_name = "GRAG"
    CHECKPOINT_VERSION = "gridworld-grag-2"
    LEGACY_CHECKPOINT_VERSION = "gridworld-grag-1"

    def __init__(self, settings):
        self.validate_contrastive_epochs(settings.get("grag_contrastive_epochs", 1))
        super().__init__(settings)

    @staticmethod
    def validate_contrastive_epochs(value):
        if type(value) is not int or not 1 <= value <= 1000:
            raise ValueError("対照学習のエポック数は1〜1,000の整数にしてください。")
        return value

    def _copy_goal_observation(self, observation):
        # GridWorldの目標エンコーダーが読む座標だけを保持する。
        return {key: observation[key].copy() for key in ("goal", "position")}

    def evaluation_copy(self):
        clone = type(self)(self.settings.copy())
        clone.actor = deepcopy(self.actor)
        clone._network_spec = self._network_spec
        clone.observation_encoder = deepcopy(self.observation_encoder)
        return clone

    @classmethod
    def supports_checkpoint(cls, checkpoint: dict | None) -> bool:
        return isinstance(checkpoint, dict) and checkpoint.get("schema_version") in (
            cls.CHECKPOINT_VERSION, cls.LEGACY_CHECKPOINT_VERSION
        )

    def _pack_memory(self):
        # Save a tensor per block instead of one PyTorch storage per transition.
        history = iter(self.memory)
        blocks = []
        while rows := list(islice(history, 4096)):
            fields = [row.copy() for row in rows]
            states = torch.stack([row.pop("state") for row in fields])
            blocks.append((states, fields))
        return blocks

    def checkpoint(self) -> dict:
        if self.pending is not None:
            raise ValueError("行動のlearn()が終わってから状態を保存してください。")
        state = {
            "actor": self.actor.state_dict(),
            "sa_encoder": self.sa_encoder.state_dict(),
            "goal_encoder": self.goal_encoder.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "contrastive_optimizer": self.contrastive_optimizer.state_dict(),
            "generator": self._generator.get_state(),
            "episode_id": self._episode_id,
            "epsilon": self.epsilon,
            "episode_has_steps": self._episode_has_steps,
            "memory_blocks": self._pack_memory(),
            "update_batch": self._update_batch,
            "contrastive_pending": self._contrastive_pending,
            "positive_goal_counts": self.cumulative_positive_goal_counts,
            "policy_loss": self.policy_loss,
            "contrastive_loss": self.contrastive_loss,
        }
        with BytesIO() as stream:
            torch.save(state, stream)
            data = zlib.compress(stream.getbuffer(), level=1)
        return {"schema_version": self.CHECKPOINT_VERSION,
                "state": base64.b64encode(data).decode("ascii")}

    def load_checkpoint(self, checkpoint: dict) -> None:
        if not self.supports_checkpoint(checkpoint):
            raise ValueError("このGRAGの学習状態は現在のバージョンで復元できません。")
        data = base64.b64decode(checkpoint["state"])
        if checkpoint["schema_version"] == self.CHECKPOINT_VERSION:
            data = zlib.decompress(data)
        with BytesIO(data) as stream:
            state = torch.load(stream, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(state["actor"])
        self.sa_encoder.load_state_dict(state["sa_encoder"])
        self.goal_encoder.load_state_dict(state["goal_encoder"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.contrastive_optimizer.load_state_dict(state["contrastive_optimizer"])
        self._generator.set_state(state["generator"])
        self._episode_id = state["episode_id"]
        self.epsilon = state["epsilon"]
        self._episode_has_steps = state.get("episode_has_steps", bool(state.get("trajectory")))
        self._update_batch = state["update_batch"]
        self._contrastive_pending = state["contrastive_pending"][-self.UPDATE_INTERVAL:]
        self.memory.clear()
        if "memory_blocks" in state:
            blocks = state["memory_blocks"]
            skip = max(0, sum(len(fields) for _, fields in blocks) - self.memory.maxlen)
            for states, fields in blocks:
                if skip >= len(fields):
                    skip -= len(fields)
                    continue
                self.memory.extend({**row, "state": tensor} for tensor, row in
                                   zip(states[skip:].unbind(), fields[skip:]))
                skip = 0
        else:
            history = state.get("memory")
            if history is None:
                history = [row for episode in state.get("episodes", ()) for row in episode]
                history.extend(state.get("trajectory", ()))
                if not history:
                    history = state["contrastive_pending"] + self._update_batch
            self.memory.extend(history[-self.memory.maxlen:])
        if "trajectory" in state:
            for row in self._update_batch + self._contrastive_pending:
                for key in ("observation", "next_observation"):
                    row[key] = self._copy_goal_observation(row[key])
        self.cumulative_positive_goal_counts = state["positive_goal_counts"]
        self.policy_loss = state["policy_loss"]
        self.contrastive_loss = state["contrastive_loss"]


class PPOAgentSession(PPOAgent):
    display_name = "PPOエージェント"
