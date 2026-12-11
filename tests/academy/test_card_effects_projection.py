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


def test_exiled_card_carries_its_granted_effects_in_member_order():
    later = SimpleNamespace(
        effect=_effect(keywords=["haste"], timestamp=9),
        members=[SimpleNamespace(order=2, target=SimpleNamespace(object_id=10))],
    )
    earlier = SimpleNamespace(
        effect=_effect(keywords=["suspend"], timestamp=7),
        members=[SimpleNamespace(order=1, target=SimpleNamespace(object_id=10))],
    )
    data = {
        "agent": {"exile": [_card(10), _card(11)]},
        "opponent": {"exile": []},
    }
    _attach_card_effects(data, SimpleNamespace(shared_effects=[later, earlier]))

    suspended, other = data["agent"]["exile"]
    assert suspended["effects"] == [
        {
            "modification": "AddKeywords",
            "keywords": ["suspend"],
            "duration": "Indefinite",
            "source": "Suspend",
            "timestamp": 7,
        },
        {
            "modification": "AddKeywords",
            "keywords": ["haste"],
            "duration": "Indefinite",
            "source": "Suspend",
            "timestamp": 9,
        },
    ]
    assert "effects" not in other
    assert [e.keywords for e in LegacyCardView.model_validate(suspended).effects] == [
        ["suspend"],
        ["haste"],
    ]
    assert LegacyCardView.model_validate(other).effects == []
