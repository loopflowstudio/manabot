//! CR 707: copy effects and copiable values.

use crate::support::{
    game::move_to_hand,
    inspect::{permanent_of, zone_of},
    play::{cast_card, cast_clone_as, settle},
};
use managym::state::{
    ability::{Actor, Effect, ObjectSelector, Scope, TargetSpec},
    effect::{EffectDuration, Modification},
    game_object::Target,
    predicate::CardPredicate,
    zone::ZoneType,
};

#[test]
fn cr_707_2_clone_does_not_copy_a_resolved_power_modifier() {
    let mut s = super::response_priority_setup(&["Fumigate", "Clone", "Gray Ogre", "Hill Giant"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let source = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = move_to_hand(&mut s, "Fumigate");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
        Effect::ApplyContinuous {
            affected: ObjectSelector::each(
                Scope::controlled_by(Actor::Opponent),
                CardPredicate::creature(),
            ),
            modification: Modification::pump(-2, 0),
            duration: EffectDuration::EndOfTurn,
        },
    ];

    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert!(s.game().permanent_object(target).is_none());
    assert_eq!(s.game().characteristics(source).pt(), (1, 3));

    let clone = cast_clone_as(&mut s, source);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Battlefield));
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(s.game().characteristics(copy).pt(), (3, 3));
    assert_eq!(s.game().characteristics(source).pt(), (1, 3));
}

#[test]
fn cr_707_2_clone_takes_only_the_face_down_characteristics() {
    use crate::support::{game::pin_top, inspect::card_of};
    use managym::state::{card::Keyword, game_object::PlayerId};

    let mut s = super::response_priority_setup(&["Clone", "Shivan Dragon"]);
    let card = pin_top(&mut s, &["Shivan Dragon"])[0];
    assert!(s.game().state[card].keywords.has(Keyword::Flying));
    let face_down = s.game_mut().manifest(card, PlayerId(0));
    let source = s.game().lookup_current_permanent(face_down).unwrap();
    assert!(s.game().state[face_down].is_face_down());
    assert_eq!(s.game().characteristics(source).pt(), (2, 2));

    let clone = cast_clone_as(&mut s, source);
    let copy = permanent_of(&s, clone).unwrap();
    let view = s.game().characteristics(copy);
    assert!(view.name.is_empty());
    assert_eq!(view.pt(), (2, 2));
    assert!(!view.keywords.has(Keyword::Flying));
    assert!(!s.game().state[card_of(&s, copy)].is_face_down());
}

#[test]
fn cr_707_12_cast_enchantment_copy_keeps_its_linked_play_permission() {
    use crate::support::{
        game::{move_card, pin_library_top},
        inspect::{card_of, now, offered_cards},
        play::{castable, resolve_top, select_card},
    };
    use managym::state::{
        ability::{Ability, CastFrom, CastWindow, LinkedExile, PlayerSelector},
        card::{CardType, StaticAbility},
        game_object::ObjectKind,
        mana::ManaSpending,
        permission::{PlayLimit, PlayScope, PlayTerms, StaticPlay},
    };
    use std::sync::Arc;

    let mut s =
        super::response_priority_setup(&["Fumigate", "Pacifism", "Gray Ogre", "Hill Giant"]);
    let mine = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    let theirs = pin_library_top(&mut s, 1, &["Hill Giant"])[0];
    let enchantment = move_to_hand(&mut s, "Pacifism");
    let enchantment = move_card(&mut s, enchantment, ZoneType::Exile);
    let printed = &mut s.game_mut().state[enchantment];
    printed.subtypes.clear();
    printed.spell_effects.clear();
    printed.abilities = vec![Ability::enters(vec![Effect::ForPlayer {
        player: PlayerSelector::EachPlayer,
        effects: vec![Effect::exile_linked(
            ObjectSelector::LibraryTop(Box::new(1.into())),
            LinkedExile::WithSource,
        )],
    }])];
    printed.statics = vec![StaticAbility::PlayPermission(Arc::new(StaticPlay {
        who: Actor::AnyPlayer,
        limit: PlayLimit::OnceEachTurn,
        ..StaticPlay::new(
            PlayScope::ExiledWithSource,
            PlayTerms {
                own_turn_only: true,
                play_lands: true,
                spending: Some(ManaSpending::AnyColor),
                ..Default::default()
            },
        )
    }))];

    let spell = move_to_hand(&mut s, "Fumigate");
    s.game_mut().state[spell].spell_effects = vec![Effect::MayCast(
        CastWindow::new(CastFrom::CopiesOf(ObjectSelector::ZoneMatching {
            except: None,
            zone: ZoneType::Exile,
            owner: Actor::You,
            predicate: CardPredicate::card_type(CardType::Enchantment),
        }))
        .free(),
    )];

    cast_card(&mut s, spell);
    resolve_top(&mut s);
    let [copy]: [_; 1] = offered_cards(&s).try_into().unwrap();
    select_card(&mut s, copy);
    settle(&mut s);

    assert_eq!(zone_of(&s, enchantment), Some(ZoneType::Exile));
    let [token]: [_; 1] = s
        .battlefield_permanents_named(0, "Pacifism")
        .try_into()
        .unwrap();
    assert_eq!(s.game().state[card_of(&s, token)].kind(), ObjectKind::Token);
    for card in [mine, theirs] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        let current = now(&s, card);
        assert!(castable(&mut s, current));
    }
}
