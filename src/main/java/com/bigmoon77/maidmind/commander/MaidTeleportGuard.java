package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.integration.tlm.UnifiedCombatSequenceExecutor;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;

/**
 * Shared predicate for TLM automatic teleports that must yield while MaidMind
 * owns a maid's movement.
 *
 * <p>Commander control covers both globally enabled commanders and any
 * non-terminal order for the specific maid. Unified policy execution is
 * included so legacy policy runs retain the same teleport suppression.</p>
 */
public final class MaidTeleportGuard {
    private MaidTeleportGuard() {
    }

    public static boolean suppressesAutoTeleport(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) {
            return false;
        }
        boolean commanderControlled = RuleCommander.INSTANCE.isEnabled()
                || NeuralCommander.INSTANCE.isEnabled()
                || CommanderController.INSTANCE.state(maid.getUUID())
                        .map(state -> state.status() == CommanderController.Status.EXECUTING
                                || state.status() == CommanderController.Status.ACCEPTED
                                || state.status() == CommanderController.Status.INTERRUPTED)
                        .orElse(false);
        return commanderControlled
                || UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(maid.getUUID());
    }
}
