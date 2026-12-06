"""Offline Foundations smoke deck shared by the runner and the live bridge fixture."""

from manabot.eval.forge.protocol import DeckCard


def smoke_fdn_deck() -> list[DeckCard]:
    return [
        DeckCard(name=name, count=count)
        for name, count in (
            ("Forest", 17),
            ("Llanowar Elves", 4),
            ("Dwynen's Elite", 4),
            ("Elvish Archdruid", 4),
            ("Elfsworn Giant", 4),
            ("Beast-Kin Ranger", 4),
            ("Giant Growth", 3),
        )
    ]
