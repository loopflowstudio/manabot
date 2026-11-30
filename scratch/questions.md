# FRA implementation assumptions

Slice 2 treats `PerformedThisTurn` as accepting every existing
`KeywordAction`. Library searches therefore use the same committed-event
history as scry and surveil. The search flag follows the five planned
player-turn columns. The preceding turn's immutable histories are shared
across forks, with its noncombat damage total exposed in the observation.
