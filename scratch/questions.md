# FRA implementation assumptions

Slice 2 treats `PerformedThisTurn` as accepting every existing
`KeywordAction`. Library searches therefore use the same committed-event
history as scry and surveil. The search flag follows the five planned
player-turn columns. The preceding turn's immutable histories are shared
across forks, with its noncombat damage total exposed in the observation.

Slice 3 uses the first matching `AnyOf` alternative for context when several
alternatives match one event. Store the existing supertype restriction as a
boxed string to fit the signed toughness bound within the game's existing
inline size ceiling. The serialized supertype remains a string.
