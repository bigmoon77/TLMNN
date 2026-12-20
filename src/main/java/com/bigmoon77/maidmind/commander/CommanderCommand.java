package com.bigmoon77.maidmind.commander;

import net.minecraft.world.phys.Vec3;
import java.util.UUID;

public record CommanderCommand(
        int schemaVersion, UUID commandId, UUID maidUuid, Type type,
        Vec3 destination, TargetMode targetMode, UUID followTargetUuid,
        long issuedTick, long expiresTick, float speedModifier, int closeEnoughDist, String role) {
    public static final int SCHEMA_VERSION = 1;
    public enum Type { MOVE, HOLD, CLEAR, ATTACK }
    public enum TargetMode { FIXED, FOLLOW }
    public CommanderCommand {
        if (schemaVersion != SCHEMA_VERSION) throw new IllegalArgumentException("unsupported schemaVersion: " + schemaVersion);
        if (commandId == null || maidUuid == null || type == null) throw new IllegalArgumentException("commandId, maidUuid, type required");
        if (expiresTick <= issuedTick) throw new IllegalArgumentException("expiresTick must be after issuedTick");
        if (type == Type.ATTACK && followTargetUuid == null)
            throw new IllegalArgumentException("followTargetUuid required for ATTACK");
        if (type == Type.MOVE) {
            if (targetMode == null) throw new IllegalArgumentException("targetMode required for MOVE");
            if (targetMode == TargetMode.FIXED && destination == null) throw new IllegalArgumentException("destination required for FIXED MOVE");
            if (targetMode == TargetMode.FOLLOW && followTargetUuid == null) throw new IllegalArgumentException("followTargetUuid required for FOLLOW MOVE");
        }
        if (!(speedModifier > 0.0F) || speedModifier > 2.0F) throw new IllegalArgumentException("speedModifier out of range");
        if (closeEnoughDist < 0 || closeEnoughDist > 16) throw new IllegalArgumentException("closeEnoughDist out of range");
    }
    public static CommanderCommand moveFixed(UUID maidUuid, Vec3 destination, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.MOVE,
                destination, TargetMode.FIXED, null, issuedTick, issuedTick + durationTicks, 1.0F, 1, "manual");
    }
    public static CommanderCommand attack(UUID maidUuid, UUID targetUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.ATTACK,
                null, TargetMode.FOLLOW, targetUuid, issuedTick, issuedTick + durationTicks, 1.0F, 1, "engage");
    }
    public CommanderCommand withRole(String newRole) {
        return new CommanderCommand(schemaVersion, commandId, maidUuid, type, destination,
                targetMode, followTargetUuid, issuedTick, expiresTick, speedModifier,
                closeEnoughDist, newRole);
    }
    public static CommanderCommand attackRanged(UUID maidUuid, UUID targetUuid, Vec3 firingPos,
                                                long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.ATTACK,
                firingPos, TargetMode.FOLLOW, targetUuid, issuedTick, issuedTick + durationTicks,
                1.0F, 1, "engage-ranged");
    }
    public static CommanderCommand hold(UUID maidUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.HOLD,
                null, null, null, issuedTick, issuedTick + durationTicks, 1.0F, 1, "rally");
    }
    public static CommanderCommand clear(UUID maidUuid, long issuedTick) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.CLEAR,
                null, null, null, issuedTick, issuedTick + 1, 1.0F, 1, "manual");
    }
}
