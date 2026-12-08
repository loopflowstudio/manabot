"""Static abilities and additional costs reach the policy as learning tokens.

Each card's `statics` and `additional_costs` serialize into its characteristics
span of `managym.catalog_tokens`; the native guard in
`managym/cards/tests/cards/observability.rs` covers every variant exhaustively. This
checks the same tokens through the Python boundary, one real card per variant.
"""

from __future__ import annotations

import pytest

from manabot.semantic.learning import TOKEN_KINDS, token_value
import managym

VARIANTS = [
    ("Iroh, Grand Lotus", "StaticAbility::PlayPermission"),
    ("Iroh, Grand Lotus", "LeaveStack::Exile"),
    ("Great Divide Guide", "StaticAbility::GrantsAnyColorManaAbility"),
    ("June, Bounty Hunter", "StaticAbility::Restriction"),
    ("June, Bounty Hunter", "Restriction::CantBeBlocked"),
    ("Tiger-Dillo", "Restriction::CantAttackOrBlock"),
    ("Giant Cindermaw", "StaticAbility::PlayerHas"),
    ("Giant Cindermaw", "Modification::CantGainLife"),
    ("Drannith Magistrate", "Modification::CastOnlyFromHand"),
    ("Yuriko, Blade of the Mighty", "Modification::CantCastOrActivateNonmana"),
    ("Herald of Eternal Dawn", "StaticAbility::PlayerHas"),
    ("Herald of Eternal Dawn", "Modification::CantLoseAndOpponentsCantWin"),
    ("Proft, Sinister Mastermind", "StaticAbility::CastOnlyIf"),
    # Two tokens are named Spirit; the TLA face carries the restrictions.
    ("token.spirit", "BlockRestriction::CantBlock"),
    ("token.spirit", "BlockRestriction::CantBeBlockedBy"),
    ("Juggernaut", "Restriction::AttacksEachCombat"),
    ("Gran-Gran", "StaticAbility::CostModification"),
    ("Gran-Gran", "CostSubject::Spells"),
    ("Allies at Last", "StaticAbility::CostModification"),
    ("Allies at Last", "CostSubject::This"),
    ("Allies at Last", "CostChange::Reduce"),
    ("Kíli the Resourceful", "CostChange::Alternative"),
    ("Kíli the Resourceful", "TurnCount::EquipActivations"),
    ("Proft's Eidetic Memory", "StaticAbility::PlayerHas"),
    ("Proft's Eidetic Memory", "MaxHandSize::Unlimited"),
    ("Necrodominance", "MaxHandSize::Set"),
    ("First-Time Flyer", "StaticAbility::Continuous"),
    ("Suki, Kyoshi Warrior", "Modification::SetBasePt"),
    ("Waterfall Aerialist", "StaticAbility::Ward"),
    ("Deadly Precision", "AdditionalCost::Pay"),
    ("Deadly Precision", "PaymentCost::AnyOf"),
    ("Deadly Precision", "PaymentCost::Sacrifice"),
    ("Firebending Lesson", "AdditionalCost::Kicker"),
]


def _characteristics(
    catalog: managym.CatalogTokens, name: str
) -> list[tuple[int, int]]:
    """The characteristics span of the row with this key, or else this name."""
    if name in catalog["keys"]:
        row = catalog["keys"].index(name)
    else:
        row = catalog["registry_names"].index(name)
    start, end = catalog["definition_offsets"][row : row + 2]
    return list(
        zip(
            catalog["token_kind"][start:end],
            catalog["token_value"][start:end],
            strict=True,
        )
    )


@pytest.mark.parametrize("name,variant", VARIANTS)
def test_variant_token_is_in_the_card_characteristics(name: str, variant: str) -> None:
    tokens = _characteristics(managym.catalog_tokens(), name)
    assert (TOKEN_KINDS["variant"], token_value(variant)) in tokens


@pytest.mark.parametrize(
    "name,keyword,term_kind,term",
    [
        ("Rockalanche", "Flashback", "variant", "LeaveStack::Exile"),
        ("Twinned Vision", "Flashback", "variant", "PaymentCost::Discard"),
        ("Drogskol Infantry", "Disturb", "variant", "PlayFace::TransformedBack"),
        ("Spider-Islanders", "Mayhem", "field", "discarded_this_turn"),
        ("Oscorp Industries", "Mayhem", "field", "play_lands"),
    ],
)
def test_printed_play_permission_carries_keyword_and_terms(
    name: str, keyword: str, term_kind: str, term: str
) -> None:
    tokens = _characteristics(managym.catalog_tokens(), name)
    variant = TOKEN_KINDS["variant"]
    assert (variant, token_value("StaticAbility::PlayPermission")) in tokens
    assert (variant, token_value(f"PlayKeyword::{keyword}")) in tokens
    assert (TOKEN_KINDS[term_kind], token_value(term)) in tokens


def test_cards_without_statics_carry_no_static_tokens() -> None:
    tokens = _characteristics(managym.catalog_tokens(), "Gray Ogre")
    values = {value for kind, value in tokens if kind == TOKEN_KINDS["field"]}
    assert token_value("statics") not in values
    assert token_value("additional_costs") not in values
