"""A card outside the battlefield shows the public effects that follow it."""

from types import SimpleNamespace

from managym.experience import LegacyCardView
from managym.experience_projection import _attach_card_effects


def _effect(**values):
    base = dict(
        modification="AddKeywords",
        description=None,
        power=None,
        toughness=None,
        amount=None,
        keywords=["haste"],
        subtypes=[],
        color=None,
        duration="Indefinite",
        source_name="Suspend",
        timestamp=7,
    )
    return SimpleNamespace(**{**base, **values})


def _card(identity: int) -> dict:
    return {
        "id": identity,
        "registry_key": 1,
        "name": "Suspended Dragon",
        "zone": "EXILE",
        "owner_id": 0,
        "power": 3,
        "toughness": 3,
        "mana_value": 4,
        "types": {
            name: name == "is_creature"
            for name in (
                "is_creature",
                "is_land",
                "is_spell",
                "is_artifact",
                "is_enchantment",
                "is_planeswalker",
                "is_battle",
            )
        },
    }


def test_exiled_card_carries_its_granted_haste_and_others_stay_bare():
    shared = SimpleNamespace(
        effect=_effect(),
        members=[SimpleNamespace(target=SimpleNamespace(object_id=10))],
    )
    data = {
        "agent": {"exile": [_card(10), _card(11)]},
        "opponent": {"exile": []},
    }
    _attach_card_effects(data, SimpleNamespace(shared_effects=[shared]))

    suspended, other = data["agent"]["exile"]
    assert suspended["effects"] == [
        {
            "modification": "AddKeywords",
            "keywords": ["haste"],
            "duration": "Indefinite",
            "source": "Suspend",
            "timestamp": 7,
        }
    ]
    assert "effects" not in other
    assert LegacyCardView.model_validate(suspended).effects[0].keywords == ["haste"]
    assert LegacyCardView.model_validate(other).effects == []
