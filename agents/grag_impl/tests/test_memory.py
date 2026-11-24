import unittest
from unittest.mock import patch

import torch

from agents.grag_impl.grag import GRAG


class MemoryTests(unittest.TestCase):
    def test_memory_keeps_latest_transitions_across_updates_and_episodes(self):
        self.assertEqual(GRAG({}).memory.maxlen, 300_000)
        agent = GRAG({"seed": 4, "actions": (0,), "grag_update_interval": 3,
                      "grag_memory_capacity": 2})
        agent.initialize_networks(1, 1)
        with patch.object(agent, "_update_networks") as update:
            for step in range(4):
                action = agent.choose_action([step])
                agent.learn([step], action, step, [step + 1], step == 3)
                if step == 2:
                    agent.end_episode()

        update.assert_called_once()
        self.assertEqual(len(update.call_args.args[0]), 3)
        self.assertEqual([row["reward"] for row in agent.memory], [2, 3])
        self.assertEqual([row["episode_id"] for row in agent.memory], [0, 1])
        self.assertTrue(agent.memory[-1]["reached_goal"])
        agent.choose_action([4], greedy=True)
        self.assertEqual([row["reward"] for row in agent.memory], [2, 3])

    def test_configured_update_interval_controls_timing(self):
        agent = GRAG({"seed": 4, "actions": (0, 1), "grag_update_interval": 3})
        agent.initialize_networks(2, 1)
        with patch.object(agent, "_update_networks") as update:
            for step in range(3):
                action = agent.choose_action([1, 2])
                agent.learn([1, 2], action, 0, [2, 3], False)
                if step == 0:
                    agent.end_episode()
                self.assertEqual(update.call_count, int(step == 2))
            agent.end_episode()
            self.assertEqual(update.call_count, 1)
            self.assertEqual(len(update.call_args.args[0]), 3)

    def test_updates_every_128_steps_across_episodes(self):
        agent = GRAG({"seed": 4, "actions": (0, 1), "grag_update_interval": 128})
        agent.initialize_networks(2, 1)
        with patch.object(agent, "_update_networks") as update:
            for step in range(256):
                action = agent.choose_action([1, 2])
                agent.learn([1, 2], action, 0, [2, 3], False)
                if step == 49:
                    agent.end_episode()
                if step == 127:
                    self.assertEqual(update.call_count, 1)
                    agent.end_episode()
                    batch = update.call_args.args[0]
                    self.assertEqual([row["episode_id"] for row in batch], [0] * 50 + [1] * 78)
            self.assertEqual(update.call_count, 2)
            self.assertEqual(agent._update_batch, [])
            self.assertFalse(hasattr(agent, "trajectory"))
            self.assertFalse(hasattr(agent, "episodes"))

    def test_transitions_and_episode_boundaries(self):
        agent = GRAG({"seed": 3, "actions": ("a", "b")})
        agent.initialize_networks(2, 1)
        observation, next_observation = [1., 2.], [3., 4.]
        probabilities = agent.action_probabilities(observation)
        action = agent.choose_action(observation)
        agent.learn(observation, action, 1, next_observation, True)
        observation[0] = 99
        next_observation[0] = 99
        record = agent._update_batch[0]
        self.assertEqual(set(record), {"state", "action", "log_prob", "epsilon", "episode_id", "next_state"})
        self.assertTrue(torch.equal(record["state"], torch.tensor([1., 2.])))
        self.assertTrue(torch.equal(record["next_state"], torch.tensor([3., 4.])))
        self.assertAlmostEqual(record["log_prob"], torch.tensor(probabilities[action]).log().item(), places=6)
        agent.end_episode()
        action = agent.choose_action([0., 0.])
        agent.learn([0., 0.], action, 0, [0., 1.], False)
        agent.end_episode()  # time limit, not goal
        self.assertEqual([row["episode_id"] for row in agent._update_batch], [0, 1])
        self.assertEqual(agent._episode_id, 2)

    def test_waiting_for_negatives_keeps_at_most_one_batch(self):
        agent = GRAG({"seed": 3, "actions": ("a",), "grag_update_interval": 2})
        agent.initialize_networks(1, 1)
        for step in range(12):
            action = agent.choose_action([0.])
            agent.learn([0.], action, 0, [float(step)], False)
            agent.end_episode()
            self.assertLessEqual(len(agent._contrastive_pending), 2)
        self.assertEqual([row["episode_id"] for row in agent._contrastive_pending], [10, 11])
        self.assertIsNone(agent.contrastive_loss)

    def test_pending_and_evaluation(self):
        agent = GRAG({"seed": 4, "actions": (0, 1)})
        agent.initialize_networks(2, 1)
        agent.choose_action([1, 2], greedy=True)
        self.assertIsNone(agent.pending)
        action = agent.choose_action([1, 2])
        with self.assertRaises(RuntimeError):
            agent.choose_action([1, 2])
        with self.assertRaises(RuntimeError):
            agent.end_episode()
        with self.assertRaises(RuntimeError):
            agent.learn([1, 2], 1 - action, 0, [2, 3], False)
        agent.choose_action([2, 3], greedy=True)
        agent.learn([1, 2], action, 0, [2, 3], False)
        self.assertIsNone(agent.pending)


if __name__ == "__main__":
    unittest.main()
