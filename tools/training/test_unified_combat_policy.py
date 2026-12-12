"""Shape and shared-gradient tests for the unified sequence policy."""

import unittest

import numpy as np
import torch

from unified_combat_policy import (
    ATTACK_TARGET,
    END_SEQUENCE,
    MOVE_TO_CELL,
    WAIT,
    UnifiedCombatPolicy,
    count_non_neutral_commands,
    command_family_indices,
    _build_action_class_weights,
    split_by_combat_episode,
    _select_action_index,
)


class UnifiedCombatPolicyTests(unittest.TestCase):
    def test_command_family_split_distinguishes_move_attack_and_hold(self):
        command_ids = np.asarray([
            [0, 2, 3, 0, 2, 4, 0],
            [1, 1, 1, 0, 1, 1, 1],
            [3, 1, 1, 0, 5, 2, 0],
            [1, 2, 3, 0, 3, 1, 1],
        ], dtype=np.int64)
        groups = command_family_indices(command_ids)
        self.assertEqual(groups["move_to_point"].tolist(), [])
        self.assertEqual(groups["attack_target"].tolist(), [1])
        self.assertEqual(groups["retreat"].tolist(), [])
        self.assertEqual(groups["left_flank"].tolist(), [0])
        self.assertEqual(groups["right_flank"].tolist(), [3])
        self.assertEqual(groups["hold_ranged_preferred"].tolist(), [2])

    def test_legacy_conversion_neutral_rows_do_not_count_as_command_supervision(self):
        command_ids = np.zeros((3, 7), dtype=np.int64)
        command_values = np.zeros((3, 5), dtype=np.float32)
        command_values[:, 4] = 1.0 / 72000.0
        self.assertEqual(count_non_neutral_commands(command_ids, command_values), (0, 3))
        command_ids[1, 1] = 1
        self.assertEqual(count_non_neutral_commands(command_ids, command_values), (1, 2))

    def test_command_conditioning_adds_five_encoder_tokens(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            command_conditioning_enabled=True,
        )
        states = torch.zeros(1, input_size)
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)
        command_ids = torch.tensor([[2, 1, 1, 5, 3, 2, 0]])
        command_values = torch.tensor([[0.25, -0.25, 0.35, 0.9, 200.0 / 72000.0]])

        memory, padding, _, _, _ = model.encode_environment(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            command_ids=command_ids,
            command_values=command_values,
        )

        self.assertEqual(memory.shape[1], 1 + 32 + 289 + 4 + 5)
        self.assertEqual(padding.shape, memory.shape[:2])
        self.assertFalse(padding[0, -5:].any())

    def test_command_context_is_injected_into_every_decoder_position(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            command_conditioning_enabled=True,
        )
        decoder_inputs = torch.zeros(2, 3, 24)
        memory = torch.randn(2, 1 + 32 + 289 + 4 + 5, 24)
        conditioned = model._apply_command_decoder_context(decoder_inputs, memory)
        self.assertEqual(conditioned.shape, decoder_inputs.shape)
        self.assertTrue(torch.all(conditioned[:, 0, :] == conditioned[:, 1, :]))
        self.assertFalse(torch.equal(conditioned, decoder_inputs))

    def test_command_conditioning_requires_command_tensors(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            command_conditioning_enabled=True,
        )
        with self.assertRaisesRegex(ValueError, "command_ids"):
            model.encode_environment(
                torch.zeros(1, input_size),
                torch.zeros(1, 32, dtype=torch.long),
                torch.zeros(1, 289, 3, dtype=torch.long),
                torch.zeros(1, 4, dtype=torch.long),
                torch.zeros(1, 4),
            )

    def test_legacy_entity_layout_remains_supported(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=2,
            terrain_block_vocabulary_size=2,
            equipment_vocabulary_size=2,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        self.assertEqual(model.entity_feature_count, 12)
        self.assertEqual(model.entity_projection.in_features, 12)

    def test_logit_noise_can_mutate_the_greedy_action(self):
        logits = torch.tensor([[0.0, 0.0]])
        selected_actions = set()
        for seed in range(100):
            torch.manual_seed(seed)
            selected_actions.add(_select_action_index(logits, False, 4.0))

        self.assertEqual(selected_actions, {0, 1})

    def test_logit_noise_cannot_select_a_masked_action(self):
        logits = torch.tensor([[0.0, -torch.inf]])
        for seed in range(10):
            torch.manual_seed(seed)
            selected_action = _select_action_index(logits, False, 100.0)
            self.assertEqual(selected_action, 0)

    def test_logit_noise_rejects_invalid_scale(self):
        with self.assertRaises(ValueError):
            _select_action_index(torch.tensor([[0.0, 1.0]]), False, -0.1)

    def test_stochastic_generation_returns_a_well_formed_sequence(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        states = torch.zeros(1, input_size)
        entity_start = 17
        states[0, entity_start] = 1.0
        states[0, entity_start + 7] = 1.0
        terrain_start = entity_start + 32 * 16
        states[0, terrain_start] = 1.0
        states[0, terrain_start + 3] = 1.0
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)

        actions = model.generate(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            stochastic=True,
        )

        self.assertGreaterEqual(len(actions), 1)
        self.assertLessEqual(len(actions), 3)
        self.assertEqual(actions[-1]["actionType"], "END_SEQUENCE")

    def test_hostile_observation_cannot_end_before_an_action(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        model.action_type_head.weight.data.zero_()
        model.action_type_head.bias.data.zero_()
        model.action_type_head.bias.data[END_SEQUENCE] = 100.0

        states = torch.zeros(1, input_size)
        entity_start = 17
        states[0, entity_start] = 1.0
        states[0, entity_start + 7] = 1.0
        states[0, entity_start + 9] = 0.0
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)

        actions = model.generate(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            stochastic=False,
        )

        self.assertNotEqual(actions[0]["actionType"], "END_SEQUENCE")
        self.assertTrue(model.last_generation_diagnostics[0][0]["endSequenceMasked"])
        self.assertEqual(model.last_generation_diagnostics[0][0]["validTargetCount"], 1)

    def test_hostile_observation_cannot_wait_as_first_action(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        model.action_type_head.weight.data.zero_()
        model.action_type_head.bias.data.zero_()
        model.action_type_head.bias.data[WAIT] = 100.0
        model.action_type_head.bias.data[END_SEQUENCE] = 90.0

        states = torch.zeros(1, input_size)
        entity_start = 17
        states[0, entity_start] = 1.0
        states[0, entity_start + 7] = 1.0
        states[0, entity_start + 9] = 0.0
        actions = model.generate(
            states,
            torch.zeros(1, 32, dtype=torch.long),
            torch.zeros(1, 289, 3, dtype=torch.long),
            torch.zeros(1, 4, dtype=torch.long),
            torch.zeros(1, 4),
            stochastic=False,
        )

        self.assertEqual(actions[0]["actionType"], "ATTACK_TARGET")
        diagnostic = model.last_generation_diagnostics[0][0]
        self.assertEqual(diagnostic["waitMasked"], 1)
        self.assertEqual(diagnostic["endSequenceMasked"], 1)

    def test_no_target_observation_can_end_immediately(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        model.action_type_head.weight.data.zero_()
        model.action_type_head.bias.data.zero_()
        model.action_type_head.bias.data[END_SEQUENCE] = 100.0
        states = torch.zeros(1, input_size)
        actions = model.generate(
            states,
            torch.zeros(1, 32, dtype=torch.long),
            torch.zeros(1, 289, 3, dtype=torch.long),
            torch.zeros(1, 4, dtype=torch.long),
            torch.zeros(1, 4),
            stochastic=False,
        )

        self.assertEqual(actions[0]["actionType"], "END_SEQUENCE")
        self.assertFalse(model.last_generation_diagnostics[0][0]["endSequenceMasked"])

    def test_batched_generation_returns_independent_sequences(self):
        input_size = 17 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=17,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        states = torch.zeros(2, input_size)
        entity_start = 17
        states[:, entity_start] = 1.0
        states[:, entity_start + 7] = 1.0
        terrain_start = entity_start + 32 * 16
        states[:, terrain_start] = 1.0
        states[:, terrain_start + 3] = 1.0
        entity_types = torch.zeros(2, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(2, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(2, 4, dtype=torch.long)
        equipment_counts = torch.zeros(2, 4)

        actions = model.generate(
            states, entity_types, terrain_blocks, equipment_items, equipment_counts
        )
        self.assertEqual(len(actions), 2)
        self.assertTrue(
            all(sequence[-1]["actionType"] == "END_SEQUENCE" for sequence in actions)
        )
        self.assertTrue(all(1 <= len(sequence) <= 3 for sequence in actions))

    def test_invisible_entities_remain_in_attention_memory(self):
        input_size = 9 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        states = torch.zeros(1, input_size)
        entity_start = 9
        states[0, entity_start] = 1.0
        states[0, entity_start + 11] = 0.0
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)

        (
            _,
            memory_padding,
            history_tokens,
            history_padding,
            history_available,
        ) = model.encode_environment(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
        )

        self.assertFalse(memory_padding[0, 1].item())
        self.assertIsNone(history_tokens)
        self.assertIsNone(history_padding)
        self.assertIsNone(history_available)

    def test_memory_conditioned_policy_accepts_retrieved_context(self):
        input_size = 9 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            memory_size=64,
        )
        states = torch.zeros(1, input_size)
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)
        memory_context = torch.randn(1, 64)
        action_types = torch.tensor([[END_SEQUENCE]])
        move_x = torch.zeros(1, 1, dtype=torch.long)
        move_z = torch.zeros(1, 1, dtype=torch.long)
        targets = torch.full((1, 1), -1, dtype=torch.long)
        waits = torch.zeros(1, 1, dtype=torch.long)

        outputs = model(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            action_types,
            move_x,
            move_z,
            targets,
            waits,
            memory_context,
        )
        outputs["action_types"].sum().backward()

        self.assertTrue(torch.isfinite(outputs["action_types"]).all())
        self.assertIsNotNone(model.episodic_memory_projection.weight.grad)

    def test_recent_sequence_history_uses_gated_cross_attention(self):
        input_size = 9 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            recent_history_feature_size=16,
        )
        states = torch.zeros(1, input_size)
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)
        recent_history = torch.zeros(1, 30, 16)
        recent_history[0, -1, 8] = 0.25
        recent_history[0, -1, 6] = 0.5

        (
            memory,
            memory_padding,
            history_tokens,
            history_padding,
            history_available,
        ) = model.encode_environment(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            recent_history=recent_history,
        )

        self.assertEqual(memory.shape[1], 1 + 32 + 289 + 4)
        self.assertEqual(history_tokens.shape, (1, 30, 24))
        self.assertTrue(history_padding[0, :-1].all())
        self.assertFalse(history_padding[0, -1].item())
        self.assertTrue(history_available[0].item())
        self.assertTrue(memory_padding[:, 1:].all())
        self.assertTrue(torch.isfinite(memory).all())
        self.assertTrue(torch.isfinite(history_tokens).all())

        model.recent_history_gate.data.fill_(0.25)
        action_types = torch.tensor([[END_SEQUENCE]])
        zeros = torch.zeros(1, 1, dtype=torch.long)
        outputs = model(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            action_types,
            zeros,
            zeros,
            torch.full((1, 1), -1, dtype=torch.long),
            zeros,
            recent_history=recent_history,
        )
        outputs["action_types"].sum().backward()
        self.assertIsNotNone(model.recent_history_gate.grad)
        self.assertIsNotNone(model.recent_history_projection.weight.grad)
        self.assertIsNotNone(model.recent_history_attention.in_proj_weight.grad)

    def test_episode_split_keeps_each_combat_episode_together(self):
        game_times = np.asarray([0, 0, 20, 20, 2000, 2000, 2020, 2020])

        training, validation, mode, episode_count = split_by_combat_episode(
            game_times,
            validation_ratio=0.5,
            seed=7,
            episode_gap_ticks=100,
        )

        self.assertEqual(mode, "episode")
        self.assertEqual(episode_count, 2)
        self.assertEqual(set(training) | set(validation), set(range(len(game_times))))
        self.assertFalse(set(training) & set(validation))
        for game_time in np.unique(game_times):
            indices = set(np.flatnonzero(game_times == game_time).tolist())
            self.assertTrue(
                indices.issubset(set(training)) or indices.issubset(set(validation))
            )

    def test_single_contiguous_episode_uses_chronological_fallback(self):
        game_times = np.asarray([0, 20, 40, 60])

        training, validation, mode, episode_count = split_by_combat_episode(
            game_times,
            validation_ratio=0.25,
            seed=7,
            episode_gap_ticks=1200,
        )

        self.assertEqual(mode, "chronological_fallback")
        self.assertEqual(episode_count, 1)
        self.assertEqual([game_times[index] for index in validation], [60])
        self.assertTrue(
            max(game_times[index] for index in training)
            < min(game_times[index] for index in validation)
        )

    def test_rare_action_classes_receive_higher_bounded_weights(self):
        action_types = np.asarray(
            [
                [
                    MOVE_TO_CELL,
                    MOVE_TO_CELL,
                    MOVE_TO_CELL,
                    END_SEQUENCE,
                    ATTACK_TARGET,
                    WAIT,
                ]
            ]
        )
        action_mask = np.ones_like(action_types, dtype=np.bool_)

        weights, counts = _build_action_class_weights(
            action_types,
            action_mask,
            power=0.5,
            maximum=5.0,
            device=torch.device("cpu"),
        )

        self.assertEqual(counts.tolist(), [3, 1, 1, 1, 0, 0])
        self.assertGreater(float(weights[ATTACK_TARGET]), float(weights[MOVE_TO_CELL]))
        self.assertTrue(torch.isfinite(weights).all())

    def test_shared_decoder_predicts_all_sequence_token_types(self):
        batch_size = 2
        sequence_length = 4
        input_size = 9 + 32 * 16 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=5,
            terrain_block_vocabulary_size=7,
            equipment_vocabulary_size=6,
            inventory_slot_count=4,
            model_width=32,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )

        states = torch.zeros(batch_size, input_size)
        entity_types = torch.zeros(batch_size, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(batch_size, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(batch_size, 4, dtype=torch.long)
        equipment_counts = torch.zeros(batch_size, 4)
        action_types = torch.tensor(
            [
                [MOVE_TO_CELL, ATTACK_TARGET, WAIT, END_SEQUENCE],
                [ATTACK_TARGET, MOVE_TO_CELL, WAIT, END_SEQUENCE],
            ]
        )
        move_x = torch.tensor([[1, 0, 0, 0], [0, -1, 0, 0]])
        move_z = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]])
        targets = torch.tensor([[-1, 0, -1, -1], [1, -1, -1, -1]])
        waits = torch.tensor([[0, 0, 5, 0], [0, 0, 8, 0]])
        mask = torch.ones(batch_size, sequence_length, dtype=torch.bool)

        outputs = model(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            action_types,
            move_x,
            move_z,
            targets,
            waits,
        )
        batch = {
            "action_mask": mask,
            "action_types": action_types,
            "move_grid_x": move_x,
            "move_grid_z": move_z,
            "target_indices": targets,
            "wait_ticks": waits,
        }
        loss = model.sequence_loss(outputs, batch)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(
            outputs["action_types"].shape, (batch_size, sequence_length, 6)
        )
        self.assertEqual(
            outputs["move_cells"].shape, (batch_size, sequence_length, 289)
        )
        self.assertIsNotNone(model.environment_encoder.layers[0].linear1.weight.grad)
        self.assertIsNotNone(model.sequence_decoder.layers[0].linear1.weight.grad)


if __name__ == "__main__":
    unittest.main()
