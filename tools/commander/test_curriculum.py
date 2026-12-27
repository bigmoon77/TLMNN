import unittest

from curriculum import (
    ALL_ENEMY_KINDS, INITIAL_MAIN_TIER, MAX_TIER, STRENGTH_TIERS,
    CurriculumState, compose_curriculum, tier_of, update_curriculum,
)


class CurriculumTests(unittest.TestCase):
    def test_33_kinds_disjoint_tiers(self):
        self.assertEqual(len(ALL_ENEMY_KINDS), 33)
        self.assertEqual(len(set(ALL_ENEMY_KINDS)), 33)
        for tier in STRENGTH_TIERS:
            for enemy in tier:
                self.assertEqual(tier_of(enemy) >= 0, True)

    def test_composition_six_two_one(self):
        for main in range(len(STRENGTH_TIERS)):
            for round_index in range(4):
                chosen = compose_curriculum(main, round_index)
                self.assertEqual(len(chosen), 9)
                self.assertEqual(len(set(chosen)), 9)
                tiers = [tier_of(e) for e in chosen]
                if 0 < main < MAX_TIER:
                    self.assertEqual(tiers.count(main), 6)
                    self.assertEqual(tiers.count(main + 1), 2)
                    self.assertEqual(tiers.count(main - 1), 1)
                else:
                    self.assertGreaterEqual(tiers.count(main), 6)

    def test_promotion_needs_three_consecutive_evals_and_cooldown(self):
        state = CurriculumState(main_tier=INITIAL_MAIN_TIER)
        active = compose_curriculum(state.main_tier, 0)
        good = {e: {"eps": 20, "wins": 18} for e in active}
        events = [update_curriculum(state, good, active) for _ in range(3)]
        self.assertEqual([e["action"] for e in events],
                         ["none", "none", "promoted"])
        self.assertEqual(state.main_tier, INITIAL_MAIN_TIER + 1)
        self.assertEqual(state.cooldown_evals, 2)
        # Cooldown blocks immediate promotion even if thresholds hold.
        active2 = compose_curriculum(state.main_tier, 1)
        good2 = {e: {"eps": 20, "wins": 20} for e in active2}
        ev = update_curriculum(state, good2, active2)
        self.assertEqual(ev["action"], "none")
        self.assertEqual(state.cooldown_evals, 1)

    def test_min_arena_blocks_promotion(self):
        state = CurriculumState(main_tier=1)
        active = compose_curriculum(1, 0)
        mixed = {e: {"eps": 20, "wins": 18} for e in active}
        mixed[active[0]] = {"eps": 20, "wins": 5}
        for _ in range(4):
            ev = update_curriculum(state, mixed, active)
            self.assertEqual(ev["action"], "none")
        self.assertEqual(state.main_tier, 1)

    def test_rolling_history_keeps_non_active_enemies(self):
        state = CurriculumState(main_tier=1)
        active = compose_curriculum(1, 0)
        results = {e: {"eps": 10, "wins": 9} for e in active}
        results["resurrecttf:tm05"] = {"eps": 10, "wins": 10}
        update_curriculum(state, results, active)
        snapshot = state.rolling_history[0]
        self.assertIn("resurrecttf:tm05", snapshot)
        self.assertEqual(snapshot["resurrecttf:tm05"]["wins"], 10)

    def test_demotion_below_55(self):
        state = CurriculumState(main_tier=2)
        active = compose_curriculum(2, 0)
        bad = {e: {"eps": 20, "wins": 10} for e in active}
        ev = update_curriculum(state, bad, active)
        self.assertEqual(ev["action"], "demoted")
        self.assertEqual(state.main_tier, 1)


if __name__ == "__main__":
    unittest.main()
