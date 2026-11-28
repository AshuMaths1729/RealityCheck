# Safety limits

The simulator enforces the real UR12e's safety configuration for the real-arm final. A motion that would
protective-stop the real arm also stops the simulated one, so a policy trained here does not learn it.

All positions are in the robot base frame: UR `base_link`, origin at the base centre on its mounting
plane, +x toward the table, +y to the robot's left, z up. The tabletop is at z = −0.187 m.

| Limit | Value | Applies to |
|---|---|---|
| Safety box, bottom | z ≥ −0.20 m | Every UR joint origin: shoulder, upper arm, elbow (forearm), wrist 1, wrist 2, wrist 3, flange (tool0). Not the gripper: the fingers may reach the table |
| Safety box, left / right | y ≤ +0.45 m, y ≥ −0.60 m | The same joint origins |
| Safety box, back / front | x ≥ −0.50 m, x ≤ +0.95 m | The same joint origins. There is no top plane |
| J1, shoulder pan | [−258°, −78°], HOME ± 90° (HOME −168°) | Joint position |
| J3, elbow | [−160°, −30°]: always bent the same way, never straight | Joint position |
| Tool speed | 0.6 m/s | Instantaneous linear speed of the flange (tool0 origin). Not scaled: it is a stop |
| Joint step | ±0.05 rad per 50 ms step, every joint | Clamped, not a stop ([RULES](RULES.md#action-boundary)) |

**Protective stop.** These limits are checked every 5 ms physics substep, in practice and in judged runs.
The first 50 ms step with any joint origin outside the box, J1 or J3 out of range, or the flange over
0.6 m/s is simulated in full and then ends the repetition: unsuccessful, scored on the state reached,
`end_reason: "protective_stop"`. The rest of an action chunk is not applied. `/step` `info.protective_stop`
is `{limit, value, step}`:

| `limit` | `value` |
|---|---|
| `plane:bottom`, `plane:left`, `plane:right`, `plane:back`, `plane:front` | The outside joint origin's base-frame coordinate, m |
| `joint:J1`, `joint:J3` | The joint position, degrees |
| `speed:tcp` | The flange speed, m/s |

Staying inside: keep one IK branch (the elbow bent as at HOME), reorient the gripper with wrist 3, and
take a two-finger grasp at whichever of yaw and yaw + 180° is nearer. With the tool level, wrist 2 is
about 0.35 m behind the grasp point, so a level approach near the left or right edge of the table can
reach a plane. The 0.05 rad per-step clamp alone does not keep the flange under 0.6 m/s: at long reach,
steps of 0.02–0.03 rad on a few joints can exceed it, so a policy must limit its own speed.

The real-arm final uses these same values.
