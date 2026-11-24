"""行動確率の正しさ、読み取り時の副作用、AIと環境の独立性を検証する。"""

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agents.grag import GRAG
from agents.ppo_agent import PPOAgent
from agents.q_learning import ACTIONS, QLearningAgent
from gridworld import storage
from gridworld import training_app
from gridworld.training_runtime import TrainingSession
from gridworld.training_runtime.ppo_adapter import GRAGSession, PPOAgentSession
from . import test_api, test_live_training
from .test_session import MAP, SETTINGS, CountingAgent


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
PPO_SETTINGS = {**SETTINGS, "seed": 7, "max_steps": 6, "ppo_hidden_size": 8,
                "ppo_epochs": 1, "ppo_rollout_steps": 4, "ppo_minibatch_size": 4}


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
class GRAGValueInspectionTests(unittest.TestCase):
    def test_training_snapshot_accumulates_her_positives_once_per_batch_by_goal(self):
        import torch

        session = TrainingSession(MAP, {**PPO_SETTINGS, "grag_contrastive_epochs": 2}, GRAGSession)
        agent = session.agent
        self.assertNotIn("cumulative_positive_goal_counts", session.result(compact=True))
        state = agent._prepare_state(session.world.observation())
        batch = [{"episode_id": i, "state": state, "action": i} for i in range(3)]
        goals = torch.tensor([[1., 0.], [1., 0.], [1., 2.]])
        with patch.object(agent, "_sample_hindsight_goals", return_value=goals):
            self.assertTrue(agent._update_contrastive(batch))
        self.assertEqual(session.result(compact=True)["cumulative_positive_goal_counts"], [
            {"goal": [1, 0], "count": 2}, {"goal": [1, 2], "count": 1},
        ])
        self.assertFalse(agent._update_contrastive(batch[:1]))
        self.assertEqual(session.result(compact=True)["cumulative_positive_goal_counts"], [
            {"goal": [1, 0], "count": 2}, {"goal": [1, 2], "count": 1},
        ])
        next_goals = torch.tensor([[1., 0.], [0., 0.]])
        with patch.object(agent, "_sample_hindsight_goals", return_value=next_goals):
            self.assertTrue(agent._update_contrastive(batch[1:2]))
        self.assertEqual(session.result(checkpoint=True)["cumulative_positive_goal_counts"], [
            {"goal": [0, 0], "count": 1}, {"goal": [1, 0], "count": 3}, {"goal": [1, 2], "count": 1},
        ])

    def test_policy_probabilities_follow_requested_destination(self):
        import torch
        session = TrainingSession(MAP, {**PPO_SETTINGS, "grag_device": "cpu"}, GRAGSession)
        agent = session.agent
        cells = MAP["rows"] * MAP["cols"]
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                parameter.zero_()
            agent.actor[1].weight[0, cells + 0] = 2
            agent.actor[3].weight[0, 0] = 2
            agent.actor[5].weight[0, 0] = 2
        first = session.inspect_policy([0, 0], [0, 0])
        second = session.inspect_policy([0, 0], [1, 0])
        self.assertEqual(first["selected_goal"], [0, 0])
        self.assertEqual(second["selected_goal"], [1, 0])
        self.assertGreater(first["probabilities"]["up"], second["probabilities"]["up"])
        self.assertEqual(session.world.map["goal"], MAP["goal"])

    def test_policy_goal_changes_observation_without_changing_training_state(self):
        import torch
        session = TrainingSession(MAP, {**PPO_SETTINGS, "grag_device": "cpu"}, GRAGSession)
        agent = session.agent
        original_map = deepcopy(session.world.map)
        original_rng = agent._generator.get_state().clone()
        original_pending = agent.pending
        goal = [1, 0]
        position = [0, 0]
        observation = {**session.world.observation(), "position": position, "goal": goal}
        expected = agent.action_probabilities(observation)
        actual = session.inspect_policy(position, goal)
        self.assertEqual(actual["selected_goal"], goal)
        self.assertEqual(actual["probabilities"], expected)
        self.assertEqual(session.world.map, original_map)
        self.assertIs(agent.pending, original_pending)
        self.assertTrue(torch.equal(agent._generator.get_state(), original_rng))
        for invalid in ([0, 1], [-1, 0], [True, 0]):
            with self.subTest(goal=invalid), self.assertRaises(ValueError):
                session.inspect_policy(position, invalid)

    def test_selected_goal_is_used_by_actor_and_critic_without_changing_session(self):
        import torch
        session = TrainingSession(MAP, PPO_SETTINGS, GRAGSession)
        agent = session.agent
        goal = [1, 0]
        before_map = deepcopy(session.world.map)
        before_rng = agent._generator.get_state().clone()
        snapshot = session.inspect_grag_values(goal)
        observation = {**session.world.observation(), "goal": goal}
        state = agent._prepare_state(observation).reshape(1, -1)
        with torch.no_grad():
            q = agent.q_values(state, torch.tensor([goal], dtype=torch.float32))[0]
            probabilities = agent.actor(state).softmax(-1)[0]
        row, col = observation["position"]
        cell = snapshot["values"][row][col]
        self.assertEqual(snapshot["goal"], goal)
        self.assertAlmostEqual(cell["value"], (probabilities * q).sum().item(), places=5)
        for i, action in enumerate(agent.actions):
            self.assertAlmostEqual(cell["q_values"][action], q[i].item(), places=5)
        self.assertEqual(session.world.map, before_map)
        self.assertTrue(torch.equal(before_rng, agent._generator.get_state()))
        self.assertEqual(session.inspect_grag_values()["goal"], MAP["goal"])

    def test_goal_rejects_out_of_bounds_or_wall(self):
        session = TrainingSession(MAP, PPO_SETTINGS, GRAGSession)
        for goal in ([0, 1], [-1, 0], [2, 0], [0, True], "0,0", [0]):
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                session.inspect_grag_values(goal)

    def test_values_match_current_q_and_leave_training_state_unchanged(self):
        import torch
        session = TrainingSession(MAP, PPO_SETTINGS, GRAGSession)
        agent = session.agent
        rng = agent._generator.get_state().clone()
        snapshot = session.inspect_grag_values()
        observation = session.world.observation()
        state = agent._prepare_state(observation).reshape(1, -1)
        goal = agent.target_goal_encoder(observation).reshape(1, -1)
        with torch.no_grad():
            q = agent.q_values(state, goal)[0]
            probabilities = agent.actor(state).softmax(-1)[0]
            value = (q * probabilities).sum().item()
        row, col = observation["position"]
        cell = snapshot["values"][row][col]
        self.assertAlmostEqual(cell["value"], value, places=5)
        for index, action in enumerate(agent.actions):
            self.assertAlmostEqual(cell["advantages"][action], q[index].item() - value, places=5)
            self.assertAlmostEqual(cell["q_values"][action], q[index].item(), places=5)
        self.assertTrue(torch.equal(rng, agent._generator.get_state()))
        self.assertIsNone(agent.pending)


class QPolicyTests(unittest.TestCase):
    def test_ai_configuration_is_separate_and_limit_uses_public_method(self):
        session = TrainingSession(MAP, SETTINGS)
        session.agent.settings["discount_factor"] = 0.01
        self.assertEqual(session.settings["discount_factor"], SETTINGS["discount_factor"])
        self.assertEqual(SETTINGS["discount_factor"], 0.95)
        session.set_max_steps(7)
        self.assertEqual(session.agent.settings["max_steps"], SETTINGS["max_steps"])
        session.step()
        self.assertEqual(session.agent.settings["max_steps"], 7)

    def test_probabilities_include_exploration_and_agree_with_actual_sampling(self):
        agent = QLearningAgent({**SETTINGS, "epsilon": 0.2})
        agent.q[(1, 0)] = [3.0, 3.0, 0.0, 0.0]
        observation = {**MAP, "position": [1, 0]}
        before = deepcopy(agent.checkpoint())
        probabilities = agent.action_probabilities(observation)
        self.assertEqual(agent.checkpoint(), before)
        self.assertAlmostEqual(probabilities["up"], 0.85)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        sampled = QLearningAgent(SETTINGS.copy())
        sampled.load_checkpoint(before)
        counts = dict.fromkeys(ACTIONS, 0)
        for _ in range(10000):
            counts[sampled.choose_action(observation)] += 1
        for action in ACTIONS:
            self.assertAlmostEqual(counts[action] / 10000, probabilities[action], delta=0.015)

    def test_unvisited_state_inspection_does_not_create_q_values_or_consume_rng(self):
        agent = QLearningAgent({**SETTINGS, "epsilon": 1.0})
        before = deepcopy(agent.checkpoint())
        self.assertEqual(agent.action_probabilities({**MAP, "position": [1, 1]}),
                         dict.fromkeys(ACTIONS, 0.25))
        self.assertEqual(agent.checkpoint(), before)

    def test_cell_validation_wall_goal_and_unsupported_ai(self):
        session = TrainingSession(MAP, SETTINGS)
        before = deepcopy(session.result(checkpoint=True))
        wall = session.inspect_policy([0, 1])
        self.assertTrue(wall["wall"])
        self.assertIsNone(wall["probabilities"])
        goal = session.inspect_policy(MAP["goal"])
        self.assertTrue(goal["goal"])
        self.assertTrue(goal["supported"])
        self.assertIn("right", goal["blocked_actions"])
        self.assertEqual(session.result(checkpoint=True), before)
        for bad in (None, [], [0], [True, 0], [0.0, 0], [-1, 0], [0, 3], "0,0"):
            with self.subTest(position=bad):
                with self.assertRaises(ValueError):
                    session.inspect_policy(bad)
        unsupported = TrainingSession(MAP, SETTINGS, CountingAgent).inspect_policy([1, 0])
        self.assertFalse(unsupported["supported"])

    def test_invalid_ai_probabilities_are_rejected(self):
        class InvalidAgent(CountingAgent):
            def action_probabilities(self, observation):
                return dict.fromkeys(ACTIONS, float("nan"))
        with self.assertRaises(ValueError):
            TrainingSession(MAP, SETTINGS, InvalidAgent).inspect_policy([1, 0])


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
class NeuralPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_zero_training_inspection_preserves_model_and_future_random_actions(self):
        for agent_type in (GRAGSession, PPOAgentSession):
            with self.subTest(agent=agent_type.__name__):
                session = TrainingSession(MAP, PPO_SETTINGS, agent_type)
                control = TrainingSession(MAP, PPO_SETTINGS, agent_type)
                before = deepcopy(session.result(checkpoint=True))
                rng = self.torch.random.get_rng_state().clone()
                probabilities = session.inspect_policy([1, 0])["probabilities"]
                self.assertEqual(session.result(checkpoint=True), before)
                self.assertTrue(self.torch.equal(self.torch.random.get_rng_state(), rng))
                self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
                self.assertTrue(all(0 < value < 1 for value in probabilities.values()))
                self.assertEqual(session.inspect_policy([1, 0])["probabilities"], probabilities)
                session.run_batch(3)
                control.run_batch(3)
                self.assertEqual(session.agent.checkpoint(), control.agent.checkpoint())
                self.assertEqual(session.history, control.history)

    def test_initialized_policy_inspection_preserves_pending_action_and_rollout(self):
        for agent_type in (GRAGSession, PPOAgentSession):
            with self.subTest(agent=agent_type.__name__):
                session = TrainingSession(MAP, PPO_SETTINGS, agent_type)
                session.step()
                before = deepcopy(session.result(checkpoint=True))
                probabilities = session.inspect_policy([1, 1])["probabilities"]
                self.assertEqual(session.result(checkpoint=True), before)
                observation = {**MAP, "position": [1, 1]}
                action = session.agent.choose_action(observation)
                is_grag = isinstance(session.agent, GRAGSession)
                pending = deepcopy(session.agent.pending if is_grag else session.agent._pending)
                generator = session.agent._generator.get_state().clone()
                again = session.agent.action_probabilities(observation)
                self.assertGreater(again[action], 0)
                if is_grag:
                    current = session.agent.pending.copy()
                    self.torch.testing.assert_close(current.pop("state"), pending.pop("state"))
                    self.assertEqual(current, pending)
                else:
                    self.assertAlmostEqual(again[action], math.exp(pending[2]), places=6)
                    self.assertEqual(session.agent._pending, pending)
                self.assertEqual(again, probabilities)
                self.assertTrue(self.torch.equal(generator, session.agent._generator.get_state()))
                session.agent.learn(observation, action, 0, observation, False)

    def test_agents_can_import_and_run_without_environment_modules(self):
        source = """
import importlib.abc, sys
class RejectEnvironment(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"gridworld", "world", "storage", "training", "training_app", "training_runtime", "web_common"}:
            raise AssertionError("AI imported environment: " + fullname)
sys.meta_path.insert(0, RejectEnvironment())
from agents.grag import GRAG
from agents.ppo_agent import PPOAgent
from agents.q_learning import QLearningAgent
import torch
torch.set_num_threads(1)
settings = {"seed": 7, "epsilon": 0.2, "learning_rate": 0.1, "discount_factor": 0.95,
            "epsilon_decay": 0.9, "min_epsilon": 0.05, "ppo_hidden_size": 8, "ppo_epochs": 1}
observation = {"name": "AI standalone", "rows": 2, "cols": 3, "start": [0, 0],
               "goal": [1, 2], "obstacles": [[0, 1]], "position": [0, 0]}
for kind in (GRAG, PPOAgent, QLearningAgent):
    agent = kind(settings.copy())
    probabilities = agent.action_probabilities(observation)
    assert abs(sum(probabilities.values()) - 1) < 1e-5
    action = agent.choose_action(observation)
    agent.learn(observation, action, 0, observation, False)
    agent.end_episode()
    saved = agent.checkpoint()
    restored = kind(settings.copy())
    restored.load_checkpoint(saved)
    assert restored.action_probabilities(observation) == agent.action_probabilities(observation)
print("AI_ISOLATED")
"""
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", source],
                                cwd=Path(__file__).resolve().parents[3],
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("AI_ISOLATED", result.stdout)


class PolicyApiTests(unittest.TestCase):
    setUp = test_api.SessionApiTests.setUp
    tearDown = test_api.SessionApiTests.tearDown
    get = test_api.SessionApiTests.get
    post = test_api.SessionApiTests.post
    wait = test_api.SessionApiTests.wait

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
    def test_grag_goal_reachability_respects_time_limit_and_collisions(self):
        import torch

        sid = "d" * 32
        session = TrainingSession(MAP, {**PPO_SETTINGS, "max_steps": 1}, GRAGSession)
        with torch.no_grad():
            for parameter in session.agent.actor.parameters():
                parameter.zero_()
        rng = session.agent._generator.get_state().clone()
        training_app.learning_sessions[sid] = {"mode": "grag", "session": session}
        request = {"session_id": sid, "mode": "grag", "map_name": MAP["name"]}

        one_step = self.post("/api/train/goal-reachability", request)
        self.assertEqual(one_step["goal"], MAP["goal"])
        self.assertEqual(one_step["probabilities"], [[0., None, .25], [0., .25, 1.]])

        session.set_max_steps(2)
        two_steps = self.post("/api/train/goal-reachability", request)
        self.assertEqual(two_steps["max_steps"], 2)
        self.assertEqual(two_steps["probabilities"], [[0., None, .4375], [.0625, .375, 1.]])

        session.set_goal([1, 0])
        changed = self.post("/api/train/goal-reachability", request)
        self.assertEqual(changed["goal"], [1, 0])
        self.assertEqual(changed["probabilities"][1][0], 1.)
        self.assertEqual(session.total_steps, 0)
        self.assertTrue(torch.equal(session.agent._generator.get_state(), rng))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
    def test_grag_policy_api_uses_selected_goal(self):
        sid = "c" * 32
        session = TrainingSession(MAP, {**PPO_SETTINGS, "grag_device": "cpu"}, GRAGSession)
        training_app.learning_sessions[sid] = {"mode": "grag", "session": session}
        request = {"session_id": sid, "mode": "grag", "map_name": MAP["name"],
                   "position": [0, 0], "goal": [1, 0]}
        before = deepcopy(session.world.map)
        result = self.post("/api/train/policy", request)
        expected = session.agent.action_probabilities({**session.world.observation(), "goal": [1, 0]})
        self.assertEqual(result["selected_goal"], [1, 0])
        self.assertEqual(result["probabilities"], expected)
        self.assertEqual(session.world.map, before)
        with self.assertRaises(HTTPError) as error:
            self.post("/api/train/policy", {**request, "goal": [0, 1]})
        self.assertEqual(error.exception.code, 400)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
    def test_grag_value_failure_returns_warning(self):
        sid = "a" * 32
        session = TrainingSession(MAP, PPO_SETTINGS, GRAGSession)
        training_app.learning_sessions[sid] = {"mode": "grag", "session": session}
        with patch.object(session, "inspect_grag_values", side_effect=RuntimeError("unavailable")):
            result = self.post("/api/train/grag-values", {
                "session_id": sid, "mode": "grag", "map_name": MAP["name"]})
        self.assertIsNone(result["values"])
        self.assertIn("warning", result)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
    def test_grag_values_api_selects_and_validates_goal(self):
        sid = "b" * 32
        session = TrainingSession(MAP, PPO_SETTINGS, GRAGSession)
        training_app.learning_sessions[sid] = {"mode": "grag", "session": session}
        request = {"session_id": sid, "mode": "grag", "map_name": MAP["name"], "goal": [1, 0]}
        result = self.post("/api/train/grag-values", request)
        self.assertEqual(result["goal"], [1, 0])
        self.assertIsNotNone(result["values"][0][0])
        with self.assertRaises(HTTPError) as error:
            self.post("/api/train/grag-values", {**request, "goal": [0, 1]})
        self.assertEqual(error.exception.code, 400)

    def test_saved_policy_inspection_does_not_start_jobs_write_files_or_cache_models(self):
        result = self.wait(self.post("/api/train", {"map_name": MAP["name"], "episodes": 2}))
        sid = result["session_id"]
        saved_path = training_app.saved_session_path(sid)
        before_file = saved_path.read_bytes()
        before_status = deepcopy(self.get("/api/train/status"))
        training_app.learning_sessions.clear()
        with patch.object(training_app.executor, "submit") as submit, \
             patch.object(training_app, "write_json") as write:
            policy = self.post("/api/train/policy", {
                "session_id": sid, "mode": "q_learning", "map_name": MAP["name"], "position": [1, 0]})
        self.assertEqual(policy["completed_episodes"], 2)
        self.assertEqual(set(policy["probabilities"]), set(ACTIONS))
        submit.assert_not_called()
        write.assert_not_called()
        self.assertEqual(training_app.learning_sessions, {})
        self.assertEqual(saved_path.read_bytes(), before_file)
        self.assertEqual(self.get("/api/train/status"), before_status)
        bad = [
            {"position": [False, 0]}, {"position": [4, 0]}, {"position": None},
            {"session_id": "../bad"}, {"mode": "grag"},
            {"mode": []}, {"map_name": "different"},
        ]
        for fields in bad:
            with self.subTest(fields=fields):
                with self.assertRaises(HTTPError) as error:
                    self.post("/api/train/policy", {"session_id": sid, "mode": "q_learning",
                              "map_name": MAP["name"], "position": [1, 0], **fields})
                self.assertEqual(error.exception.code, 400)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required")
class LivePolicyApiTests(unittest.TestCase):
    setUp = test_api.SessionApiTests.setUp
    tearDown = test_live_training.LiveApiTests.tearDown
    get = test_api.SessionApiTests.get
    post = test_api.SessionApiTests.post
    state_when = test_live_training.LiveApiTests.state_when
    change = test_live_training.LiveApiTests.change

    def test_live_agents_publish_cell_probabilities_without_changing_learning(self):
        for mode in ("q_learning", "ppo", "grag"):
            with self.subTest(mode=mode):
                job = self.post("/api/train", {"map_name": MAP["name"], "mode": mode,
                                "execution": "observe", "step_delay_ms": 2000,
                                "training_settings": {key: value for key, value in PPO_SETTINGS.items() if key != "episodes"}})
                self.state_when(lambda item: item.get("preview", {}).get("total_steps", 0) >= 1)
                self.change("pause")
                state = self.state_when(lambda item: item["status"] == "paused")
                session = training_app.learning_sessions[job["session_id"]]["session"]
                before = deepcopy(session.result(checkpoint=True))
                with patch.object(session.agent, "choose_action", side_effect=AssertionError("Inspection chose an action")), \
                     patch.object(training_app, "write_json") as write:
                    result = self.post("/api/train/policy", {"session_id": job["session_id"],
                                       "mode": mode, "map_name": MAP["name"], "position": [1, 0]})
                self.assertEqual(result["total_steps"], state["preview"]["total_steps"])
                self.assertEqual(result["position"], [1, 0])
                self.assertEqual(result["blocked_actions"], ["down", "left"])
                self.assertEqual(session.result(checkpoint=True), before)
                write.assert_not_called()
