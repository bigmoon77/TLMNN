package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.api.ILittleMaid;
import com.github.tartaricacid.touhoulittlemaid.api.LittleMaidExtension;
import com.github.tartaricacid.touhoulittlemaid.entity.task.TaskManager;

/**
 * Registers MaidMind's dedicated task in the Touhou Little Maid task list.
 */
@LittleMaidExtension
public final class MaidMindTlmExtension implements ILittleMaid {
    public MaidMindTlmExtension() {
    }

    @Override
    public void addMaidTask(TaskManager manager) {
        manager.add(new UnifiedCombatTask());
        manager.add(new NoisyReinforcementCombatTask());
        manager.add(new RandomizedReinforcementCombatTask());
    }
}
