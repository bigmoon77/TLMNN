# Maid automatic respawn

## Purpose

Automatic maid respawning is controlled independently from neural-network learning. This allows maids to continue accumulating training experience in survival gameplay without coupling respawn behavior to the selected learning mode.

## Commands

All commands require operator permission (permission level 2).

```mcfunction
/maidmind respawn status
/maidmind respawn mode disabled
/maidmind respawn mode automatic
```

- `disabled`: deaths use normal Touhou Little Maid behavior.
- `automatic`: an owned maid is recreated after death at a randomly selected safe position 8–24 blocks from its death location.

The setting is server-session state and resets to `disabled` when the server starts. It is independent from `/maidmind learning mode`.

## Respawn flow

1. On `LivingDeathEvent`, the controller checks that automatic respawn is enabled and that the maid has an owner UUID.
2. The complete maid entity data is copied to NBT before TLM processes its death removal. This snapshot includes inventory, baubles, equipment, and backpack data.
3. When TLM attempts to add the corresponding tombstone, the entity-join handler identifies it by owner and nearby death position, discards it, and cancels its addition. TLM's tombstone tracking entry is removed as part of discarding the tombstone.
4. After a 20-tick delay, the server searches nearby loaded chunks for a position with sturdy ground, two blocks of collision-free headroom, no fluid, and no known hazardous blocks.
5. A new `EntityMaid` is created and loaded from the saved NBT. Its health is restored to maximum, its velocity is cleared, and it is added to the original dimension.
6. The new entity is registered by the normal entity-join event and becomes visible to the observation and inference systems.

The search checks up to 24 candidate columns per tick and continues retrying when no safe position is found. Already queued respawns finish even if the mode is switched off after the death event; the new mode applies to subsequent deaths.

## Current limitations

- Only owned/tamed maids are automatically recreated. Unowned maids retain normal TLM death behavior.
- The respawn mode is not persisted between server sessions.
- A queued respawn is held in server memory. Stopping the server during the short delay before respawn can discard that pending operation; avoid stopping the server immediately after a maid dies in automatic mode.
- The recreated maid receives a new entity UUID. Owner UUID and non-inventory TLM entity data are restored from NBT, but external systems that key data by the old entity UUID may treat it as a new entity.
- The safe-position search is intentionally limited to loaded chunks and nearby vertical space. It avoids common hazards, but cannot guarantee safety from every modded block or future environmental change.
