package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;

/**
 * Marker contract for TLM tasks controlled by the unified combat policy.
 */
public interface UnifiedPolicyAttackTask extends IAttackTask {
    /**
     * Returns the Gaussian logit-noise scale used for this task's inference.
     */
    double getExplorationNoiseScale();

    /**
     * Whether this task samples from the policy distribution during
     * continuous or batch learning, even when the default policy is greedy.
     */
    default boolean isStochasticExploration() {
        return false;
    }
}
