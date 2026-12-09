//! Every token definition (`token.*`). Tokens are not cards (CR 108.2,
//! 111.1): each is a [`TokenDefinition`] whose [`PrintedCharacteristics`] are
//! the same type a card prints, so copy effects treat tokens and cards alike. Effects
//! create a token by its key, and each carries the Scryfall id of its first
//! token printing, or `None` when it has none.
use managym_cards_shared::{food_ability, tarmogoyf_printed};
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectSelector, PaymentCost, Per, PlayerSelector,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        default_token_name, ActivatedAbilityDefinition, ActivationRestrictions, BlockRestriction,
        CardType, CardTypes, CombatRule, Keyword, Keywords, ManaAbility, PrintedCharacteristics,
        Restriction, StaticAbility, StaticRestriction, StaticScope, TokenDefinition,
    },
    effect::Modification,
    mana::{Color, Colors, Mana, ManaCost, ManaRestriction},
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn tokens() -> Vec<TokenDefinition> {
    vec![
        ally(),
        servo_1_1_c(),
        elephant_3_3_g(),
        dinosaur_dragon_4_4_r_flying(),
        vehicle_3_2_c_crew_1(),
        zabu(),
        moloid(),
        axe(),
        bird_soldier_4_4_w_flying(),
        ballistic_boulder(),
        bat(),
        bear(),
        zombie_x_u(),
        wolf(),
        cat(),
        cat_2_2_w(),
        lifelink_cat(),
        clue(),
        dragon(),
        drake(),
        elf_warrior(),
        fish(),
        elf(),
        food(),
        goblin(),
        goblin_1_1_br(),
        faerie_1_1_ub_flying(),
        human(),
        human_soldier(),
        human_soldier_training(),
        boar_3_1_g(),
        mutagen(),
        mutant_2_2_r(),
        ninja_turtle_spirit_1_1_w(),
        ninja_1_1_b(),
        insect_warrior_1_1_b_flying(),
        komas_coil(),
        marit_lage(),
        monk(),
        plain_spirit(),
        flying_spirit(),
        spirit_4_4_w_flying(),
        spirit_cleric(),
        powerstone(),
        rabbit(),
        black_rat(),
        scion_of_the_deep(),
        soldier(),
        soldier_haste(),
        alien_1_1_r_haste(),
        hero_3_2_w_vigilance(),
        robot_1_1(),
        robot_2_2(),
        drone(),
        dinosaur_soldier_2_2_w(),
        robot_villain_2_2(),
        robot_1_1_flying(),
        robot_warrior_3_3_u(),
        horror_2_2_b(),
        doombot(),
        the_tiger_god(),
        white_soldier(),
        spirit(),
        treasure(),
        knight_3_3_w(),
        knight_2_2_w(),
        wizard_0_1_b(),
        bird_2_2_g_landfall(),
        angelo(),
        darkstar(),
        dragon_4_4_r_flying(),
        dragon_5_5_r_flying(),
        dragon_6_6_r_flying(),
        dwarf_2_2_r(),
        bear_2_2_g(),
        stone_boulder(),
        soldier_1_1_w(),
        elf_warrior_1_1_g(),
        insect_1_1_bg_flying(),
        pilot_1_1_c_crew_saddle(),
        faerie_1_1_u_flying(),
        zombie_2_2_b(),
        slug_1_1_b(),
        vampire_2_3_b_flying_lifelink(),
        dragon_illusion_x_r_flying_haste(),
        human_1_1_r(),
        human_citizen_1_1_gw(),
        illusion_villain_3_3_u(),
        dog_1_1_w(),
        beast_3_3_g(),
        beast_4_4_g(),
        beast_4_4_g_trample(),
        leviathan_8_8_u_hexproof(),
        leviathan_6_5_u_hexproof(),
        villain(),
        redwing(),
        galactus(),
        the_void(),
        sturdy_shield(),
        wall_0_4_defender(),
        squirrel_1_1_g(),
        zeppelin(),
        zombie(),
        cadet(),
        thopter_1_1_c_flying(),
        mowu(),
        sculpture_treasure(),
        lotus(),
        angel_3_3_u_flying(),
        fractal(),
        black_green_pest_attack(),
        heartwood(),
        forest_tentacle(),
        blue_red_elemental(),
        all_colors_elemental(),
        inkling(),
        red_white_spirit(),
        rat(),
        jace(),
        token(
            "token.hero",
            "d0657ce1-bf75-4007-ac1b-0623eb263357",
            creature(face([CardType::Creature], &["Hero"], ""), 1, 1, []),
        ),
        token(
            "token.frog",
            "e3c84944-23b8-40d7-9b25-c746b08b4dc4",
            creature(
                face([CardType::Creature], &["Frog"], ""),
                1,
                1,
                [Color::Green],
            ),
        ),
        token(
            "token.moogle",
            "295b78dc-b26d-4e92-8f75-916566c4db14",
            creature(
                PrintedCharacteristics {
                    keywords: Keywords::of(&[Keyword::Lifelink]),
                    ..face([CardType::Creature], &["Moogle"], "Lifelink")
                },
                1,
                2,
                [Color::White],
            ),
        ),
        token(
            "token.wolf_2_2_g",
            "d5f1e139-3054-4273-8a4d-faaaa9c383a8",
            creature(
                face([CardType::Creature], &["Wolf"], ""),
                2,
                2,
                [Color::Green],
            ),
        ),
        token(
            "token.goblin_army",
            "2e2028b1-34c0-40b6-8f65-79f79a279996",
            creature(
                face([CardType::Creature], &["Goblin", "Army"], ""),
                0,
                0,
                [Color::Black],
            ),
        ),
        token(
            "token.wolf_3_2_r",
            "001cc57e-f3fc-4790-a9e5-171b2e3e8739",
            creature(
                face([CardType::Creature], &["Wolf"], ""),
                3,
                2,
                [Color::Red],
            ),
        ),
        token(
            "token.insect_1_1_g",
            "f3ac66f8-4bb2-42bd-9a18-7da9c3839c8b",
            creature(
                face([CardType::Creature], &["Insect"], ""),
                1,
                1,
                [Color::Green],
            ),
        ),
        token(
            "token.spider_2_1_g_reach",
            "4a40f6e1-3545-4503-af3e-f0acfb735e3a",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Reach]),
                ..creature(
                    face([CardType::Creature], &["Spider"], "Reach"),
                    2,
                    1,
                    [Color::Green],
                )
            },
        ),
        token(
            "token.treefolk_3_4_g_reach",
            "82e01706-ab45-4e52-9ee1-7070567234fd",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Reach]),
                ..creature(
                    face([CardType::Creature], &["Treefolk"], "Reach"),
                    3,
                    4,
                    [Color::Green],
                )
            },
        ),
        token(
            "token.merfolk_1_1_u",
            "fb1b292b-2da6-4601-9f93-5eb273ce3a50",
            creature(
                face([CardType::Creature], &["Merfolk"], ""),
                1,
                1,
                [Color::Blue],
            ),
        ),
        token(
            "token.merfolk_1_1_wu",
            "4c5ad4e1-b489-4023-88ab-1200c5f26ffc",
            creature(
                face([CardType::Creature], &["Merfolk"], ""),
                1,
                1,
                [Color::White, Color::Blue],
            ),
        ),
        token(
            "token.kithkin_1_1_gw",
            "2ed11e1b-2289-48d2-8d96-ee7e590ecfd4",
            creature(
                face([CardType::Creature], &["Kithkin"], ""),
                1,
                1,
                [Color::Green, Color::White],
            ),
        ),
        token(
            "token.elf_2_2_bg",
            "39b36f22-21f9-44fe-8a49-bdc859503342",
            creature(
                face([CardType::Creature], &["Elf"], ""),
                2,
                2,
                [Color::Black, Color::Green],
            ),
        ),
        token(
            "token.shapeshifter_1_1_changeling",
            "1a7d89ca-8611-4bda-b5c8-0350ce091102",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Changeling]),
                ..creature(
                    face(
                        [CardType::Creature],
                        &["Shapeshifter"],
                        "Changeling (This token is every creature type.)",
                    ),
                    1,
                    1,
                    [],
                )
            },
        ),
        token(
            "token.ninja_2_1_u",
            "aeec04b1-475c-4e55-b72f-327ea5258146",
            creature(
                face([CardType::Creature], &["Ninja"], ""),
                2,
                1,
                [Color::Blue],
            ),
        ),
        token(
            "token.ajanis_pridemate",
            "b0819e8e-fb7e-43c7-a7cf-d768f43193ac",
            PrintedCharacteristics {
                abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                    ObjectSelector::This,
                    managym_state::permanent::CounterKind::PlusOnePlusOne,
                    1,
                ))],
                ..creature(
                    named_face(
                        "Ajani's Pridemate",
                        [CardType::Creature],
                        &["Cat", "Soldier"],
                        "Whenever you gain life, put a +1/+1 counter on this token.",
                    ),
                    2,
                    2,
                    [Color::White],
                )
            },
        ),
        token(
            "token.illusion_1_1_u",
            "7bda0b63-fd0f-495d-9eb0-20057571c0ee",
            creature(
                face([CardType::Creature], &["Illusion"], ""),
                1,
                1,
                [Color::Blue],
            ),
        ),
        phyrexian_goblin_1_1_r(),
        raccoon_3_3_g(),
        cat_beast_2_2_w(),
        saproling(),
        dwarf_berserker(),
        boo(),
        token(
            "token.tarmogoyf",
            "f26e1f55-284c-4540-bf5c-ebc7ab9687ab",
            tarmogoyf_printed(),
        ),
        blood(),
        token(
            "token.vampire_1_1_wb_lifelink",
            "7eee78d3-c65f-4454-bd3c-1c55388422f5",
            creature(
                PrintedCharacteristics {
                    keywords: Keywords::of(&[Keyword::Lifelink]),
                    ..face([CardType::Creature], &["Vampire"], "Lifelink")
                },
                1,
                1,
                [Color::White, Color::Black],
            ),
        ),
    ]
}

fn saproling() -> TokenDefinition {
    token(
        "token.saproling",
        "61587ac5-0cfe-4e5d-baa2-c9a458e40474",
        creature(
            face([CardType::Creature], &["Saproling"], ""),
            1,
            1,
            [Color::Green],
        ),
    )
}

fn dwarf_berserker() -> TokenDefinition {
    token(
        "token.dwarf_berserker",
        "142bbbe1-4446-4d80-b82d-0df8ef17eac1",
        creature(
            face([CardType::Creature], &["Dwarf", "Berserker"], ""),
            2,
            1,
            [Color::Red],
        ),
    )
}

fn boo() -> TokenDefinition {
    token(
        "token.boo",
        "c49e8e79-8673-41c2-a1ad-273c37e27aca",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Haste]),
            ..creature(
                named_face("Boo", [CardType::Creature], &["Hamster"], "Trample, haste"),
                1,
                1,
                [Color::Red],
            )
        },
    )
}

/// An unnamed token's type line and text, named for its subtypes (CR 111.4);
/// callers add the rest.
fn face(
    types: impl IntoIterator<Item = CardType>,
    subtypes: &[&str],
    text_box: &str,
) -> PrintedCharacteristics {
    let subtypes: Vec<String> = subtypes.iter().map(|&subtype| subtype.into()).collect();
    PrintedCharacteristics {
        name: default_token_name(&subtypes),
        types: CardTypes::new(types),
        subtypes,
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// A token its creating effect names (CR 111.4): "create a token named ...",
/// or a legendary token created by name.
fn named_face(
    name: &str,
    types: impl IntoIterator<Item = CardType>,
    subtypes: &[&str],
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        ..face(types, subtypes, text_box)
    }
}

fn token(
    key: &'static str,
    scryfall_id: &'static str,
    printed: PrintedCharacteristics,
) -> TokenDefinition {
    TokenDefinition {
        key,
        scryfall_id: Some(scryfall_id),
        printed,
    }
}

/// A creature token with printed power, toughness and colors.
fn creature(
    definition: PrintedCharacteristics,
    power: i32,
    toughness: i32,
    colors: impl IntoIterator<Item = Color>,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        power: Some(power),
        toughness: Some(toughness),
        color_override: Some(Colors::from_iter(colors)),
        ..definition
    }
}

fn jace() -> TokenDefinition {
    let text_box = "−1: Surveil 1. (Look at the top card of your library. You may put that card into your graveyard.)\n−3: Draw a card.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    token(
        "token.jace",
        "8d1e424f-6407-4f8c-bed2-eaf148237c81",
        PrintedCharacteristics {
            loyalty: Some(0),
            color_override: Some(Colors::from_iter([Color::Blue])),
            activated_abilities: vec![
                loyalty(-1, vec![Effect::surveil(1)]),
                loyalty(-3, vec![Effect::draw_cards(1.into())]),
            ],
            ..face([CardType::Planeswalker], &["Jace"], text_box)
        },
    )
}

fn goblin() -> TokenDefinition {
    token(
        "token.goblin_1_1_r",
        "fbd728ed-d5dc-44b3-9159-6c86cab3be0c",
        creature(
            face([CardType::Creature], &["Goblin"], ""),
            1,
            1,
            [Color::Red],
        ),
    )
}

fn goblin_1_1_br() -> TokenDefinition {
    token(
        "token.goblin_1_1_br",
        "6139a45d-ebc7-4bca-8c13-73c85ea5fe0d",
        creature(
            face([CardType::Creature], &["Goblin"], ""),
            1,
            1,
            [Color::Black, Color::Red],
        ),
    )
}

fn faerie_1_1_ub_flying() -> TokenDefinition {
    token(
        "token.faerie_1_1_ub_flying",
        "01524db2-c96f-4902-8394-bc7a7128e573",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Faerie"], "Flying"),
                1,
                1,
                [Color::Blue, Color::Black],
            )
        },
    )
}

fn cat() -> TokenDefinition {
    token(
        "token.cat_1_1_w",
        "5f458f39-27b6-4121-bda9-1a0d1b42f5fb",
        creature(
            face([CardType::Creature], &["Cat"], ""),
            1,
            1,
            [Color::White],
        ),
    )
}

fn cat_2_2_w() -> TokenDefinition {
    token(
        "token.cat_2_2_w",
        "5252ab51-43e8-4b24-9830-de0ad9b9d3dc",
        creature(
            face([CardType::Creature], &["Cat"], ""),
            2,
            2,
            [Color::White],
        ),
    )
}

fn lifelink_cat() -> TokenDefinition {
    let base = PrintedCharacteristics {
        keywords: Keywords::of(&[Keyword::Lifelink]),
        ..face([CardType::Creature], &["Cat"], "Lifelink")
    };
    token(
        "token.cat_1_1_w_lifelink",
        "af0086cd-56b5-450e-818c-e54f45d1a104",
        creature(base, 1, 1, [Color::White]),
    )
}

fn ally() -> TokenDefinition {
    let base = face([CardType::Creature], &["Ally"], "");
    token(
        "token.ally",
        "f842c52a-04b6-4625-ba58-45b043ada340",
        creature(base, 1, 1, [Color::White]),
    )
}

fn servo_1_1_c() -> TokenDefinition {
    token(
        "token.servo_1_1_c",
        "60842b1a-6ae7-4b3b-a23f-0d94a3d89884",
        creature(
            face([CardType::Artifact, CardType::Creature], &["Servo"], ""),
            1,
            1,
            [],
        ),
    )
}

fn elephant_3_3_g() -> TokenDefinition {
    token(
        "token.elephant_3_3_g",
        "540a3b26-ca61-46c6-9e75-981cae435b2e",
        creature(
            face([CardType::Creature], &["Elephant"], ""),
            3,
            3,
            [Color::Green],
        ),
    )
}

fn dinosaur_dragon_4_4_r_flying() -> TokenDefinition {
    token(
        "token.dinosaur_dragon_4_4_r_flying",
        "932aac56-2afa-4431-96fa-bd55d8bba983",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Dinosaur", "Dragon"], "Flying"),
                4,
                4,
                [Color::Red],
            )
        },
    )
}

fn vehicle_3_2_c_crew_1() -> TokenDefinition {
    token(
        "token.vehicle_3_2_c_crew_1",
        "a3803365-ed78-409f-8ca5-7aa3634faf76",
        PrintedCharacteristics {
            power: Some(3),
            toughness: Some(2),
            color_override: Some(Colors::default()),
            activated_abilities: vec![ActivatedAbilityDefinition::crew(1)],
            ..face([CardType::Artifact], &["Vehicle"], "Crew 1")
        },
    )
}

fn ballistic_boulder() -> TokenDefinition {
    let base = named_face(
        "Ballistic Boulder",
        [CardType::Creature, CardType::Artifact],
        &["Construct"],
        "Flying",
    );
    token(
        "token.ballistic_boulder",
        "b9d70342-9d3c-44cb-9026-db5e5941b9fc",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(base, 2, 1, [])
        },
    )
}

fn bat() -> TokenDefinition {
    let base = face([CardType::Creature], &["Bat"], "Flying");
    token(
        "token.bat",
        "89d7ed94-564b-415c-b590-d89c972384a1",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(base, 1, 1, [Color::Black])
        },
    )
}

fn bear() -> TokenDefinition {
    let base = face([CardType::Creature], &["Bear"], "");
    token(
        "token.bear",
        "ca3dae7d-3880-4c0a-acfb-8fd227cf9fab",
        creature(base, 4, 4, [Color::Green]),
    )
}

/// Redcap Gutter-Dweller's Rats (first token printing, WOE).
fn rat() -> TokenDefinition {
    let base = face([CardType::Creature], &["Rat"], "This token can't block.");
    token(
        "token.rat",
        "1e0205f2-25c1-403b-b408-56e3f2d63b4d",
        PrintedCharacteristics {
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            ..creature(base, 1, 1, [Color::Black])
        },
    )
}

fn clue() -> TokenDefinition {
    token(
        "token.clue",
        "f2c859e1-181e-44d1-afbd-bbd6e52cf42a",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            ..face(
                [CardType::Artifact],
                &["Clue"],
                "{2}, Sacrifice this token: Draw a card.",
            )
        },
    )
}

/// Blood (CR 111.10g): "{1}, {T}, Discard a card, Sacrifice this token:
/// Draw a card."
fn blood() -> TokenDefinition {
    token(
        "token.blood",
        "a6f374bc-cd29-469f-808a-6a6c004ee8aa",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Discard,
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            ..face(
                [CardType::Artifact],
                &["Blood"],
                "{1}, {T}, Discard a card, Sacrifice this token: Draw a card.",
            )
        },
    )
}

fn drake() -> TokenDefinition {
    let base = face([CardType::Creature], &["Drake"], "Flying");
    token(
        "token.drake",
        "f4a73034-e20f-4e7e-ac15-3460b1e9c69b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(base, 2, 2, [Color::Blue])
        },
    )
}

fn dragon() -> TokenDefinition {
    let text_box = "Flying, firebending 4 (Whenever this token attacks, add {R}{R}{R}{R} to your mana pool. This mana lasts until end of combat.)";
    let base = face([CardType::Creature], &["Dragon"], text_box);
    token(
        "token.dragon",
        "cddc0746-6d3e-441f-866f-28587bf54801",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::AddMana {
                    mana: Mana::parse("RRRR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }]
                .into(),
            }],
            ..creature(base, 4, 4, [Color::Red])
        },
    )
}

fn elf_warrior() -> TokenDefinition {
    let base = face([CardType::Creature], &["Elf", "Warrior"], "");
    token(
        "token.elf_warrior",
        "49180301-f72f-48ca-8be1-df295e89cdd7",
        creature(base, 1, 1, [Color::Green, Color::White]),
    )
}

fn food() -> TokenDefinition {
    token(
        "token.food",
        "bf36408d-ed85-497f-8e68-d3a922c388a0",
        PrintedCharacteristics {
            activated_abilities: vec![food_ability()],
            ..face(
                [CardType::Artifact],
                &["Food"],
                "{2}, {T}, Sacrifice this token: You gain 3 life.",
            )
        },
    )
}

fn human() -> TokenDefinition {
    let base = face([CardType::Creature], &["Human"], "");
    token(
        "token.human",
        "7d13a93a-a43d-4cf5-8300-8341f3b7f1b1",
        creature(base, 1, 1, [Color::White]),
    )
}

fn human_soldier() -> TokenDefinition {
    let base = face([CardType::Creature], &["Human", "Soldier"], "");
    token(
        "token.human_soldier",
        "d9cbf36e-4044-4f08-9bae-f0dcb2455716",
        creature(base, 1, 1, [Color::White]),
    )
}

/// Torens, Fist of the Angels's token (first token printing, VOW).
fn human_soldier_training() -> TokenDefinition {
    let text_box = "Training (Whenever this creature attacks with another creature with greater power, put a +1/+1 counter on this creature.)";
    let base = face([CardType::Creature], &["Human", "Soldier"], text_box);
    token(
        "token.human_soldier_training",
        "5f3c4810-7359-42b7-905f-4845f6d1daf6",
        PrintedCharacteristics {
            abilities: vec![Ability::training()],
            ..creature(base, 1, 1, [Color::Green, Color::White])
        },
    )
}

/// Rural Recruit's token (first token printing, VOW).
fn boar_3_1_g() -> TokenDefinition {
    token(
        "token.boar_3_1_g",
        "975c4329-418a-4ada-82fa-9286fb61d61a",
        creature(
            face([CardType::Creature], &["Boar"], ""),
            3,
            1,
            [Color::Green],
        ),
    )
}

fn komas_coil() -> TokenDefinition {
    let base = named_face("Koma's Coil", [CardType::Creature], &["Serpent"], "");
    token(
        "token.komas_coil",
        "54a1c6a9-3531-4432-9157-e4400dbc89fd",
        creature(base, 3, 3, [Color::Blue]),
    )
}

fn marit_lage() -> TokenDefinition {
    let base = named_face(
        "Marit Lage",
        [CardType::Creature],
        &["Avatar"],
        "Flying, indestructible",
    );
    token(
        "token.marit_lage",
        "8f5c3863-c876-48a8-9bc8-be20cd61074c",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Indestructible]),
            ..creature(base, 20, 20, [Color::Black])
        },
    )
}

fn monk() -> TokenDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)";
    let base = face([CardType::Creature], &["Monk"], text_box);
    token(
        "token.monk",
        "388180bd-cc96-4b18-9ddd-18a3f7e06282",
        PrintedCharacteristics {
            abilities: vec![Ability::prowess()],
            ..creature(base, 1, 1, [Color::Red])
        },
    )
}

fn rabbit() -> TokenDefinition {
    let base = face([CardType::Creature], &["Rabbit"], "");
    token(
        "token.rabbit",
        "22ca55e0-d269-4178-bc90-920a12066e4f",
        creature(base, 1, 1, [Color::White]),
    )
}

/// Frontline Heroism's Soldier has haste in its own characteristics.
fn alien_1_1_r_haste() -> TokenDefinition {
    let text_box = "Haste\nThis token attacks each combat if able.";
    let base = face([CardType::Creature], &["Alien"], text_box);
    TokenDefinition {
        key: "token.alien_1_1_r_haste",
        scryfall_id: Some("eca87cbb-5958-4775-93ce-b1d4c7ef3a99"),
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                unless: None,
                kind: Restriction::AttacksEachCombat,
            })],
            ..creature(base, 1, 1, [Color::Red])
        },
    }
}

fn soldier_haste() -> TokenDefinition {
    let base = face([CardType::Creature], &["Soldier"], "Haste");
    TokenDefinition {
        key: "token.soldier_haste",
        scryfall_id: None,
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            ..creature(base, 1, 1, [Color::Red])
        },
    }
}

fn soldier() -> TokenDefinition {
    let text_box = "Firebending 1 (Whenever this token attacks, add {R}. This mana lasts until end of combat.)";
    let base = face([CardType::Creature], &["Soldier"], text_box);
    token(
        "token.soldier",
        "2de43b03-9ac5-4292-ab29-2dc6210ef3d9",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }]
                .into(),
            }],
            ..creature(base, 2, 2, [Color::Red])
        },
    )
}

fn spirit() -> TokenDefinition {
    let text_box = "This token can't block or be blocked by non-Spirit creatures.";
    let base = face([CardType::Creature], &["Spirit"], text_box);
    let non_spirit = || CardPredicate::excluding(CardPredicate::subtype("Spirit"));
    token(
        "token.spirit",
        "f59eba51-458a-40e0-b754-999f91d5d839",
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::BlockRestriction(BlockRestriction::CantBlock(non_spirit())),
                StaticAbility::BlockRestriction(BlockRestriction::CantBeBlockedBy(non_spirit())),
            ],
            ..creature(base, 1, 1, [])
        },
    )
}

/// Cityscape Leveler's token (first token printing, BRO).
fn powerstone() -> TokenDefinition {
    token(
        "token.powerstone",
        "d45fe4b6-aeaf-4f84-b660-c7b482ed8512",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    ManaRestriction::ExceptNonartifactSpells,
                    [0, 0, 0, 0, 0, 1],
                ))],
                ..Default::default()
            }],
            ..face(
                [CardType::Artifact],
                &["Powerstone"],
                "{T}: Add {C}. This mana can't be spent to cast a nonartifact spell.",
            )
        },
    )
}

fn treasure() -> TokenDefinition {
    token(
        "token.treasure",
        "720f3e68-84c0-462e-a0d1-90236ccc494a",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::mana_choice(
                    ["W", "U", "B", "R", "G"].map(Mana::parse),
                )],
                ..Default::default()
            }],
            ..face(
                [CardType::Artifact],
                &["Treasure"],
                "{T}, Sacrifice this token: Add one mana of any color.",
            )
        },
    )
}

/// Plain colorless Spirit, first printed in the 2004 player rewards tokens.
fn plain_spirit() -> TokenDefinition {
    let base = face([CardType::Creature], &["Spirit"], "");
    token(
        "token.plain_spirit",
        "46b60d95-b9bc-40f8-b986-bfa8e3eb74f3",
        creature(base, 1, 1, []),
    )
}

/// Lita's named Vehicle token has no printed token card.
fn zeppelin() -> TokenDefinition {
    TokenDefinition {
        key: "token.zeppelin",
        scryfall_id: None,
        printed: PrintedCharacteristics {
            power: Some(5),
            toughness: Some(5),
            color_override: Some(Colors::default()),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition::crew(3)],
            ..named_face(
                "Zeppelin",
                [CardType::Artifact],
                &["Vehicle"],
                "Flying\nCrew 3",
            )
        },
    }
}

/// Dáin Ironfoot's colorless Equipment artifact token named Axe.
fn axe() -> TokenDefinition {
    token(
        "token.axe",
        "6f7a3999-e341-43bb-9b8f-6c1a05b98906",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 0)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            ..named_face(
                "Axe",
                [CardType::Artifact],
                &["Equipment"],
                "Equipped creature gets +1/+0.\nEquip {2}",
            )
        },
    )
}

fn bird_soldier_4_4_w_flying() -> TokenDefinition {
    token(
        "token.bird_soldier_4_4_w_flying",
        "9ed2d2f3-e1b0-41e0-a29d-31624e5e9004",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Bird", "Soldier"], "Flying"),
                4,
                4,
                [Color::White],
            )
        },
    )
}

fn knight_2_2_w() -> TokenDefinition {
    token(
        "token.knight_2_2_w",
        "a7758a0b-9e85-4b4a-bf1c-ffcc6761dbad",
        creature(
            face([CardType::Creature], &["Knight"], ""),
            2,
            2,
            [Color::White],
        ),
    )
}

fn wizard_0_1_b() -> TokenDefinition {
    let text_box =
        "Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.";
    let base = face([CardType::Creature], &["Wizard"], text_box);
    token(
        "token.wizard_0_1_b",
        "187fe54c-7d0c-4225-9d46-3affbead897d",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Players(PlayerSelector::EachOpponent),
                )]
                .into(),
            }],
            ..creature(base, 0, 1, [Color::Black])
        },
    )
}

fn bird_2_2_g_landfall() -> TokenDefinition {
    let text_box = "Whenever a land you control enters, this token gets +1/+0 until end of turn.";
    let base = face([CardType::Creature], &["Bird"], text_box);
    token(
        "token.bird_2_2_g_landfall",
        "1fbc471d-5948-47fc-b7cc-81cc13a4cd15",
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 0),
                )],
            )],
            ..creature(base, 2, 2, [Color::Green])
        },
    )
}

fn legendary_dog(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    power: i32,
    colors: [Color; 2],
) -> TokenDefinition {
    token(
        key,
        scryfall_id,
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..creature(
                named_face(name, [CardType::Creature], &["Dog"], ""),
                power,
                power,
                colors,
            )
        },
    )
}

fn angelo() -> TokenDefinition {
    legendary_dog(
        "token.angelo",
        "54347961-0a41-4f62-b47e-2afa0ca07b21",
        "Angelo",
        1,
        [Color::Green, Color::White],
    )
}

fn darkstar() -> TokenDefinition {
    legendary_dog(
        "token.darkstar",
        "19faca08-0eef-4da4-ab6f-c3aed63ac77b",
        "Darkstar",
        2,
        [Color::White, Color::Black],
    )
}

fn knight_3_3_w() -> TokenDefinition {
    token(
        "token.knight_3_3_w",
        "0d287806-07bb-4709-9260-b9ef34fe2a13",
        creature(
            face([CardType::Creature], &["Knight"], ""),
            3,
            3,
            [Color::White],
        ),
    )
}

fn dragon_4_4_r_flying() -> TokenDefinition {
    token(
        "token.dragon_4_4_r_flying",
        "cbb3e91d-9cae-49c8-ba92-087ad8171b9d",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Dragon"], "Flying"),
                4,
                4,
                [Color::Red],
            )
        },
    )
}

fn dragon_5_5_r_flying() -> TokenDefinition {
    token(
        "token.dragon_5_5_r_flying",
        "56c0fa29-fbcb-41fe-94ab-a39b1154c99b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Dragon"], "Flying"),
                5,
                5,
                [Color::Red],
            )
        },
    )
}

fn soldier_1_1_w() -> TokenDefinition {
    token(
        "token.soldier_1_1_w",
        "b159b57d-bc52-4cef-ac7a-e364e40c3d03",
        creature(
            face([CardType::Creature], &["Soldier"], ""),
            1,
            1,
            [Color::White],
        ),
    )
}

fn elf_warrior_1_1_g() -> TokenDefinition {
    token(
        "token.elf_warrior_1_1_g",
        "27b171ac-b2ef-4a80-92d1-6d9e71f3e3ca",
        creature(
            face([CardType::Creature], &["Elf", "Warrior"], ""),
            1,
            1,
            [Color::Green],
        ),
    )
}

fn pilot_1_1_c_crew_saddle() -> TokenDefinition {
    token(
        "token.pilot_1_1_c_crew_saddle",
        "8672d795-04f9-4089-9c92-6d6ff628da12",
        PrintedCharacteristics {
            statics: vec![StaticAbility::CombatRule {
                scope: StaticScope::This,
                rule: CombatRule::CrewSaddlePowerBonus(2),
                condition: None,
            }],
            ..creature(
                face(
                    [CardType::Creature],
                    &["Pilot"],
                    "This token saddles Mounts and crews Vehicles as though its power were 2 greater.",
                ),
                1,
                1,
                [],
            )
        },
    )
}

fn insect_1_1_bg_flying() -> TokenDefinition {
    token(
        "token.insect_1_1_bg_flying",
        "377f1a20-b270-4b07-9892-7170cd0bee38",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Insect"], "Flying"),
                1,
                1,
                [Color::Black, Color::Green],
            )
        },
    )
}

fn faerie_1_1_u_flying() -> TokenDefinition {
    token(
        "token.faerie_1_1_u_flying",
        "bcd82cb0-ff4b-4f4d-b3d0-3ac53883b099",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Faerie"], "Flying"),
                1,
                1,
                [Color::Blue],
            )
        },
    )
}

fn zombie_2_2_b() -> TokenDefinition {
    token(
        "token.zombie_2_2_b",
        "8e7b5995-ee8b-40d1-b157-8df96c02cc5b",
        creature(
            face([CardType::Creature], &["Zombie"], ""),
            2,
            2,
            [Color::Black],
        ),
    )
}

fn slug_1_1_b() -> TokenDefinition {
    token(
        "token.slug_1_1_b",
        "6e2ae34f-4558-46e0-95c5-e00d813fa355",
        creature(
            face([CardType::Creature], &["Slug"], ""),
            1,
            1,
            [Color::Black],
        ),
    )
}

/// Sorin the Mirthless's token.
fn vampire_2_3_b_flying_lifelink() -> TokenDefinition {
    token(
        "token.vampire_2_3_b_flying_lifelink",
        "ebd12ac1-d1b2-4e22-9a17-8f3964294e35",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
            ..creature(
                face([CardType::Creature], &["Vampire"], "Flying, lifelink"),
                2,
                3,
                [Color::Black],
            )
        },
    )
}

/// "an X/X red Dragon Illusion" (Manaform Hellkite): its creator defines
/// its size, so the definition's 0/0 is only the unset base.
fn dragon_illusion_x_r_flying_haste() -> TokenDefinition {
    token(
        "token.dragon_illusion_x_r_flying_haste",
        "e04ca01e-d2ff-45ce-bf6f-9f756808c8fb",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            ..creature(
                face(
                    [CardType::Creature],
                    &["Dragon", "Illusion"],
                    "Flying, haste",
                ),
                0,
                0,
                [Color::Red],
            )
        },
    )
}

fn human_1_1_r() -> TokenDefinition {
    token(
        "token.human_1_1_r",
        "5da1ef9d-878a-49d8-afe5-86ad18e30c3d",
        creature(
            face([CardType::Creature], &["Human"], ""),
            1,
            1,
            [Color::Red],
        ),
    )
}

fn human_citizen_1_1_gw() -> TokenDefinition {
    token(
        "token.human_citizen_1_1_gw",
        "398fbcd8-fac7-4396-9c69-5c72695121a9",
        creature(
            face([CardType::Creature], &["Human", "Citizen"], ""),
            1,
            1,
            [Color::Green, Color::White],
        ),
    )
}

fn illusion_villain_3_3_u() -> TokenDefinition {
    token(
        "token.illusion_villain_3_3_u",
        "f67d6b6d-c57e-431f-ae80-a9658d628827",
        creature(
            face([CardType::Creature], &["Illusion", "Villain"], ""),
            3,
            3,
            [Color::Blue],
        ),
    )
}

fn dog_1_1_w() -> TokenDefinition {
    token(
        "token.dog_1_1_w",
        "4f8107b3-8539-4b9c-8d0d-c512c940838f",
        creature(
            face([CardType::Creature], &["Dog"], ""),
            1,
            1,
            [Color::White],
        ),
    )
}

fn beast_4_4_g() -> TokenDefinition {
    token(
        "token.beast_4_4_g",
        "ce45e037-5efb-4735-afee-12d7dc3127d1",
        creature(
            face([CardType::Creature], &["Beast"], ""),
            4,
            4,
            [Color::Green],
        ),
    )
}

fn beast_4_4_g_trample() -> TokenDefinition {
    token(
        "token.beast_4_4_g_trample",
        "859bda9a-fa90-4ad3-b0c1-6fc62e27c12f",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            ..creature(
                face([CardType::Creature], &["Beast"], "Trample"),
                4,
                4,
                [Color::Green],
            )
        },
    )
}

fn leviathan_6_5_u_hexproof() -> TokenDefinition {
    token(
        "token.leviathan_6_5_u_hexproof",
        "71211c95-8698-4570-abf7-3579988a329e",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            ..creature(
                face([CardType::Creature], &["Leviathan"], "Hexproof"),
                6,
                5,
                [Color::Blue],
            )
        },
    )
}

fn leviathan_8_8_u_hexproof() -> TokenDefinition {
    token(
        "token.leviathan_8_8_u_hexproof",
        "a4339d5a-7c07-4326-b0e6-d2519332803d",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            ..creature(
                face([CardType::Creature], &["Leviathan"], "Hexproof"),
                8,
                8,
                [Color::Blue],
            )
        },
    )
}

fn beast_3_3_g() -> TokenDefinition {
    token(
        "token.beast_3_3_g",
        "d02d5670-fff3-4011-8e45-e6843e4e8988",
        creature(
            face([CardType::Creature], &["Beast"], ""),
            3,
            3,
            [Color::Green],
        ),
    )
}
fn villain() -> TokenDefinition {
    let base = face([CardType::Creature], &["Villain"], "Menace");
    token(
        "token.villain",
        "cd76092f-0f5e-4890-996c-33f4f47c659c",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            ..creature(base, 2, 1, [Color::Black])
        },
    )
}

fn redwing() -> TokenDefinition {
    let text_box = "Flying\nWhenever Redwing attacks, surveil 1.";
    let base = named_face(
        "Redwing",
        [CardType::Creature],
        &["Bird", "Scout"],
        text_box,
    );
    token(
        "token.redwing",
        "905bbfdf-17c4-4493-a842-3112947d8e13",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::surveil(1)].into(),
            }],
            ..creature(base, 1, 1, [Color::Blue])
        },
    )
}

fn galactus() -> TokenDefinition {
    let text_box = "Flying, trample\nWhenever Galactus attacks, destroy target land.";
    let base = named_face(
        "Galactus",
        [CardType::Creature],
        &["Elder", "Alien"],
        text_box,
    );
    token(
        "token.galactus",
        "d911f8c6-88a5-4f66-a400-4df72b49c351",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                ))]
                .into(),
            }],
            ..creature(base, 16, 16, [Color::Black])
        },
    )
}

fn the_void() -> TokenDefinition {
    let text_box = "Flying, indestructible\nThe Void attacks each combat if able.";
    let base = named_face(
        "The Void",
        [CardType::Creature],
        &["Horror", "Villain"],
        text_box,
    );
    token(
        "token.the_void",
        "d656b085-fb86-4d2f-a4fc-b65f6ed9f001",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Indestructible]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                unless: None,
                kind: Restriction::AttacksEachCombat,
            })],
            ..creature(base, 5, 5, [Color::Black])
        },
    )
}

fn sturdy_shield() -> TokenDefinition {
    let text_box = "Equipped creature gets +1/+2.\nEquip {2}";
    token(
        "token.sturdy_shield",
        "da23a10f-7ac6-4cdc-a35c-ef6bba6b6b6f",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 2)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            ..named_face(
                "Sturdy Shield",
                [CardType::Artifact],
                &["Equipment"],
                text_box,
            )
        },
    )
}

fn wall_0_4_defender() -> TokenDefinition {
    token(
        "token.wall_0_4_defender",
        "82d35a61-3c87-405d-b857-cf43067cb1c4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            ..creature(face([CardType::Creature], &["Wall"], "Defender"), 0, 4, [])
        },
    )
}

fn squirrel_1_1_g() -> TokenDefinition {
    token(
        "token.squirrel_1_1_g",
        "abf24a09-0a54-4e1d-a515-ed5ae99294be",
        creature(
            face([CardType::Creature], &["Squirrel"], ""),
            1,
            1,
            [Color::Green],
        ),
    )
}

fn flying_spirit() -> TokenDefinition {
    let base = face([CardType::Creature], &["Spirit"], "Flying");
    token(
        "token.flying_spirit",
        "14ef4815-3dfe-47b3-ad81-1506925280d3",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(base, 1, 1, [Color::White])
        },
    )
}

/// Dorothea's Retribution's token (first token printing, VOW).
fn spirit_4_4_w_flying() -> TokenDefinition {
    let base = face([CardType::Creature], &["Spirit"], "Flying");
    token(
        "token.spirit_4_4_w_flying",
        "b61e7f44-c112-4501-8850-0565fc857397",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(base, 4, 4, [Color::White])
        },
    )
}

/// Hallowed Haunting's token (first token printing, VOW): a `*/*` whose
/// characteristic-defining ability counts the Spirits its controller
/// controls, itself included (CR 604.3).
fn spirit_cleric() -> TokenDefinition {
    let spirits = ObjectSelector::each_you_control(CardPredicate::subtype("Spirit")).count();
    token(
        "token.spirit_cleric",
        "5212bae5-d768-45ab-aba8-94c4f9fabc79",
        PrintedCharacteristics {
            color_override: Some(Colors::from_iter([Color::White])),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(spirits.clone()),
                toughness: Some(spirits),
            }])],
            ..face(
                [CardType::Creature],
                &["Spirit", "Cleric"],
                "This creature's power and toughness are each equal to the number of Spirits you control.",
            )
        },
    )
}

fn fish() -> TokenDefinition {
    let base = face([CardType::Creature], &["Fish"], "");
    token(
        "token.fish",
        "297fc694-08f6-4477-b898-60ec641a0757",
        creature(base, 1, 1, [Color::Blue]),
    )
}

fn black_rat() -> TokenDefinition {
    let base = face([CardType::Creature], &["Rat"], "");
    token(
        "token.black_rat",
        "1a85fe9d-ef18-46c4-88b0-cf2e222e30e4",
        creature(base, 1, 1, [Color::Black]),
    )
}

fn scion_of_the_deep() -> TokenDefinition {
    let base = named_face("Scion of the Deep", [CardType::Creature], &["Octopus"], "");
    token(
        "token.scion_of_the_deep",
        "26c478f7-b426-4055-8d06-e5782226c826",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..creature(base, 8, 8, [Color::Blue])
        },
    )
}
fn inkling() -> TokenDefinition {
    token(
        "token.inkling",
        "bab52920-9d67-4cd4-9015-6e645ff9764f",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Inkling"], "Flying"),
                1,
                1,
                [Color::White, Color::Black],
            )
        },
    )
}

fn zombie() -> TokenDefinition {
    let base = face([CardType::Creature], &["Zombie"], "");
    token(
        "token.zombie",
        "e29a360b-11fd-42ba-82ba-de8f7e136c20",
        creature(base, 2, 2, [Color::Black]),
    )
}

/// "an X/X blue Zombie": its creator defines its size (Geralf, Visionary
/// Stitcher), so the definition's 0/0 is only the unset base.
fn zombie_x_u() -> TokenDefinition {
    let base = face([CardType::Creature], &["Zombie"], "");
    token(
        "token.zombie_x_u",
        "d791c7af-1ba7-45ab-ad0c-be9ebc9e51f9",
        creature(base, 0, 0, [Color::Blue]),
    )
}

fn white_soldier() -> TokenDefinition {
    let base = face([CardType::Creature], &["Soldier"], "");
    token(
        "token.white_soldier",
        "7ddd5153-2d16-4a4e-b9bc-f20313d322da",
        creature(base, 2, 2, [Color::White]),
    )
}

fn elf() -> TokenDefinition {
    let base = face([CardType::Creature], &["Elf"], "");
    token(
        "token.elf",
        "761c7c31-c6c5-44e2-a845-f590542b6eda",
        creature(base, 1, 1, [Color::Green]),
    )
}

fn cadet() -> TokenDefinition {
    token(
        "token.cadet",
        "8f4534d8-2783-484f-8ebf-a47b1cc4c6df",
        creature(
            named_face("Cadet", [CardType::Creature], &["Wizard", "Soldier"], ""),
            2,
            2,
            [],
        ),
    )
}

fn heartwood() -> TokenDefinition {
    token(
        "token.heartwood",
        "eb4bf635-04d7-4994-9f70-4ff573a767e7",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(["R", "G"].map(Mana::parse))],
                ..Default::default()
            }],
            color_override: Some(Colors::from_iter([Color::Red, Color::Green])),
            ..face([CardType::Artifact], &["Heartwood"], "{T}: Add {R} or {G}.")
        },
    )
}

fn thopter_1_1_c_flying() -> TokenDefinition {
    token(
        "token.thopter_1_1_c_flying",
        "8f4e230e-f604-4803-9cbd-fd08d2863db4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face(
                    [CardType::Artifact, CardType::Creature],
                    &["Thopter"],
                    "Flying",
                ),
                1,
                1,
                [],
            )
        },
    )
}

fn mowu() -> TokenDefinition {
    token(
        "token.mowu",
        "5868190d-18f6-43b6-af83-9e0ef585687d",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..creature(
                named_face("Mowu", [CardType::Creature], &["Dog"], ""),
                3,
                3,
                [Color::Green],
            )
        },
    )
}

fn sculpture_treasure() -> TokenDefinition {
    token(
        "token.sculpture_treasure",
        "a0fec445-c6fb-4ca2-b63f-1d608c418a22",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            ..creature(
                face(
                    [CardType::Artifact, CardType::Creature],
                    &["Sculpture", "Treasure"],
                    "{T}, Sacrifice this token: Add one mana of any color.",
                ),
                1,
                1,
                [],
            )
        },
    )
}

fn lotus() -> TokenDefinition {
    token(
        "token.lotus",
        "c59b7223-00a9-4c0d-896d-1cd463860c40",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::mana_choice(
                    ["WWW", "UUU", "BBB", "RRR", "GGG"].map(Mana::parse),
                )],
                ..Default::default()
            }],
            ..named_face(
                "Lotus",
                [CardType::Artifact],
                &[],
                "{T}, Sacrifice this token: Add three mana of any one color.",
            )
        },
    )
}

fn angel_3_3_u_flying() -> TokenDefinition {
    token(
        "token.angel_3_3_u_flying",
        "5165055a-89e1-471b-ac96-732e593c910b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Angel"], "Flying"),
                3,
                3,
                [Color::Blue],
            )
        },
    )
}

fn all_colors_elemental() -> TokenDefinition {
    token(
        "token.all_colors_elemental",
        "fe592a5c-5e6e-40ed-8818-f4651bcf2fe8",
        creature(
            face(
                [CardType::Creature],
                &["Elemental"],
                "This token is all colors.",
            ),
            2,
            2,
            [
                Color::White,
                Color::Blue,
                Color::Black,
                Color::Red,
                Color::Green,
            ],
        ),
    )
}

fn blue_red_elemental() -> TokenDefinition {
    token(
        "token.blue_red_elemental",
        "57b98846-85e3-47c7-a903-29953d0b0e8a",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Elemental"], "Flying"),
                3,
                3,
                [Color::Blue, Color::Red],
            )
        },
    )
}

fn red_white_spirit() -> TokenDefinition {
    token(
        "token.red_white_spirit",
        "877f7ddb-ed70-41a0-b845-d9bf8ac65f9b",
        creature(
            face([CardType::Creature], &["Spirit"], ""),
            2,
            2,
            [Color::Red, Color::White],
        ),
    )
}

fn fractal() -> TokenDefinition {
    token(
        "token.fractal",
        "910f48ab-b04e-4874-b31d-a86a7bc5af14",
        creature(
            face([CardType::Creature], &["Fractal"], ""),
            0,
            0,
            [Color::Green, Color::Blue],
        ),
    )
}

fn black_green_pest_attack() -> TokenDefinition {
    token(
        "token.black_green_pest_attack",
        "ba854032-6ad2-4654-990a-64006e7f92fd",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::gain_life(1)].into(),
            }],
            ..creature(
                face(
                    [CardType::Creature],
                    &["Pest"],
                    "Whenever this token attacks, you gain 1 life.",
                ),
                1,
                1,
                [Color::Black, Color::Green],
            )
        },
    )
}

fn phyrexian_goblin_1_1_r() -> TokenDefinition {
    token(
        "token.phyrexian_goblin_1_1_r",
        "3663e79b-2bf9-44af-a638-c0ad9067d8d4",
        creature(
            face([CardType::Creature], &["Phyrexian", "Goblin"], ""),
            1,
            1,
            [Color::Red],
        ),
    )
}

fn raccoon_3_3_g() -> TokenDefinition {
    token(
        "token.raccoon_3_3_g",
        "af257e8b-9bed-4c6b-9510-11fe950fa80e",
        creature(
            face([CardType::Creature], &["Raccoon"], ""),
            3,
            3,
            [Color::Green],
        ),
    )
}

fn cat_beast_2_2_w() -> TokenDefinition {
    token(
        "token.cat_beast_2_2_w",
        "e2c91781-acf9-4cff-be1a-85148ad2a683",
        creature(
            face([CardType::Creature], &["Cat", "Beast"], ""),
            2,
            2,
            [Color::White],
        ),
    )
}

fn forest_tentacle() -> TokenDefinition {
    let subtypes = vec!["Forest".into(), "Tentacle".into()];
    TokenDefinition {
        key: "token.forest_tentacle",
        scryfall_id: Some("fc924972-5014-45d1-9676-6a76d862b205"),
        printed: PrintedCharacteristics {
            name: default_token_name(&subtypes),
            types: CardTypes::new([CardType::Land, CardType::Creature]),
            subtypes,
            mana_abilities: vec![ManaAbility { mana: Mana::parse("G") }],
            color_override: Some(Colors::from_iter([Color::Green])),
            power: Some(3),
            toughness: Some(3),
            text_box: "(This token has \"{T}: Add {G}.\" It's affected by summoning sickness until your next turn.)".into(),
            ..Default::default()
        },
    }
}

fn wolf() -> TokenDefinition {
    let base = face([CardType::Creature], &["Wolf"], "");
    token(
        "token.wolf",
        "a53f8031-aaa8-424c-929a-5478538a8cc6",
        creature(base, 2, 2, [Color::Green]),
    )
}

fn dragon_6_6_r_flying() -> TokenDefinition {
    token(
        "token.dragon_6_6_r_flying",
        "84310f84-3e5f-4db8-bff1-16bef64de1a0",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Dragon"], "Flying"),
                6,
                6,
                [Color::Red],
            )
        },
    )
}

/// Dwarven Shortsword's token.
fn dwarf_2_2_r() -> TokenDefinition {
    token(
        "token.dwarf_2_2_r",
        "9fcb3a3f-c0d4-43d4-8549-826a38bfa27d",
        creature(
            face([CardType::Creature], &["Dwarf"], ""),
            2,
            2,
            [Color::Red],
        ),
    )
}

/// Dancing from Dark to Dawn's 2/2 green Bear, beside the 4/4 `token.bear`.
fn bear_2_2_g() -> TokenDefinition {
    token(
        "token.bear_2_2_g",
        "c879d4a6-cef5-48f1-8c08-f5b59ec850de",
        creature(
            face([CardType::Creature], &["Bear"], ""),
            2,
            2,
            [Color::Green],
        ),
    )
}

/// Stone-Giant of High Pass's colorless Wall artifact creature token.
fn stone_boulder() -> TokenDefinition {
    let base = named_face(
        "Stone Boulder",
        [CardType::Artifact, CardType::Creature],
        &["Wall"],
        "Defender",
    );
    token(
        "token.stone_boulder",
        "3440e247-a733-4609-9d80-d4a5fc58ae46",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            ..creature(base, 3, 1, [])
        },
    )
}

fn hero_3_2_w_vigilance() -> TokenDefinition {
    token(
        "token.hero_3_2_w_vigilance",
        "e4a64831-eec5-4fc9-8904-19523af3ca42",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            ..creature(
                face([CardType::Creature], &["Hero"], "Vigilance"),
                3,
                2,
                [Color::White],
            )
        },
    )
}

fn zabu() -> TokenDefinition {
    let base = named_face(
        "Zabu",
        [CardType::Creature],
        &["Cat"],
        "Landfall \u{2014} Whenever a land you control enters, put a +1/+1 counter on Zabu.",
    );
    token(
        "token.zabu",
        "8ff55043-379e-400c-9847-30b75e4a1322",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            ..creature(base, 2, 2, [Color::Green])
        },
    )
}

fn moloid() -> TokenDefinition {
    let base = named_face(
        "Moloid",
        [CardType::Creature],
        &["Minion"],
        "Whenever this token attacks, you may mill a card.",
    );
    token(
        "token.moloid",
        "57bcf5f4-da1e-4b6a-85ef-aad91d2276cf",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::choose_one(vec![vec![Effect::mill(1)], vec![]])].into(),
            }],
            ..creature(base, 1, 1, [Color::Green])
        },
    )
}

fn the_tiger_god() -> TokenDefinition {
    let base = named_face(
        "The Tiger God",
        [CardType::Creature],
        &["Cat", "God"],
        "The Tiger God can't be blocked by more than one creature.",
    );
    token(
        "token.the_tiger_god",
        "4d1ca2ed-c987-4f92-ad7b-991d7a64d145",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBeBlockedByMoreThanOne,
            )],
            ..creature(base, 4, 4, [Color::Green])
        },
    )
}

fn robot_1_1() -> TokenDefinition {
    token(
        "token.robot_1_1",
        "08497fc5-1c0e-4c3c-a356-bf4b34bd4c45",
        creature(
            face([CardType::Artifact, CardType::Creature], &["Robot"], ""),
            1,
            1,
            [],
        ),
    )
}

fn robot_2_2() -> TokenDefinition {
    token(
        "token.robot_2_2",
        "c46f9a07-005c-44b7-8057-b2f00b274dd6",
        creature(
            face([CardType::Artifact, CardType::Creature], &["Robot"], ""),
            2,
            2,
            [],
        ),
    )
}

fn dinosaur_soldier_2_2_w() -> TokenDefinition {
    token(
        "token.dinosaur_soldier_2_2_w",
        "f8845523-62d5-451c-aa20-780c64bb44b3",
        creature(
            face([CardType::Creature], &["Dinosaur", "Soldier"], ""),
            2,
            2,
            [Color::White],
        ),
    )
}

fn robot_villain_2_2() -> TokenDefinition {
    token(
        "token.robot_villain_2_2",
        "8eb1de03-fc45-45bd-bd1f-5b164104426e",
        creature(
            face(
                [CardType::Artifact, CardType::Creature],
                &["Robot", "Villain"],
                "",
            ),
            2,
            2,
            [],
        ),
    )
}

fn robot_1_1_flying() -> TokenDefinition {
    token(
        "token.robot_1_1_flying",
        "15796c4b-6041-4e0a-bc4f-0518d165549e",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face(
                    [CardType::Artifact, CardType::Creature],
                    &["Robot"],
                    "Flying",
                ),
                1,
                1,
                [],
            )
        },
    )
}

fn robot_warrior_3_3_u() -> TokenDefinition {
    token(
        "token.robot_warrior_3_3_u",
        "c2b4e93b-6b27-4dd3-a6dd-a75d6fab14dc",
        creature(
            face(
                [CardType::Artifact, CardType::Creature],
                &["Robot", "Warrior"],
                "",
            ),
            3,
            3,
            [Color::Blue],
        ),
    )
}

fn horror_2_2_b() -> TokenDefinition {
    token(
        "token.horror_2_2_b",
        "ddcf50c2-24f5-46b4-bfe9-c636bb51bae5",
        creature(
            face([CardType::Creature], &["Horror"], ""),
            2,
            2,
            [Color::Black],
        ),
    )
}

fn doombot() -> TokenDefinition {
    token(
        "token.doombot",
        "452680b5-5032-413a-bb5a-3fc8cfe88be9",
        creature(
            named_face(
                "Doombot",
                [CardType::Artifact, CardType::Creature],
                &["Robot", "Villain"],
                "",
            ),
            3,
            3,
            [],
        ),
    )
}

fn mutagen() -> TokenDefinition {
    token(
        "token.mutagen",
        "6559c423-449c-4e8e-8384-3ce78183e317",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }],
                ..Default::default()
            }],
            ..face(
                [CardType::Artifact],
                &["Mutagen"],
                "{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.",
            )
        },
    )
}

fn mutant_2_2_r() -> TokenDefinition {
    token(
        "token.mutant_2_2_r",
        "51e33613-7a24-461c-8d9f-12680af4b92a",
        creature(
            face([CardType::Creature], &["Mutant"], ""),
            2,
            2,
            [Color::Red],
        ),
    )
}

fn ninja_turtle_spirit_1_1_w() -> TokenDefinition {
    token(
        "token.ninja_turtle_spirit_1_1_w",
        "98c32288-8676-44d0-b480-7eddcac1a0e4",
        creature(
            face([CardType::Creature], &["Ninja", "Turtle", "Spirit"], ""),
            1,
            1,
            [Color::White],
        ),
    )
}

fn ninja_1_1_b() -> TokenDefinition {
    token(
        "token.ninja_1_1_b",
        "a7b76498-d696-40d1-b7c7-91657525b44f",
        creature(
            face([CardType::Creature], &["Ninja"], ""),
            1,
            1,
            [Color::Black],
        ),
    )
}

fn insect_warrior_1_1_b_flying() -> TokenDefinition {
    token(
        "token.insect_warrior_1_1_b_flying",
        "86e41be4-d555-4e35-b9b0-1e937ac5edce",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                face([CardType::Creature], &["Insect", "Warrior"], "Flying"),
                1,
                1,
                [Color::Black],
            )
        },
    )
}

fn drone() -> TokenDefinition {
    token(
        "token.drone",
        "3fcf8950-117a-4587-8522-79001dffa500",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::excluding(CardPredicate::keyword(
                    Keyword::Flying,
                ))),
            )],
            ..creature(
                face(
                    [CardType::Artifact, CardType::Creature],
                    &["Drone"],
                    "Flying\nThis token can block only creatures with flying.",
                ),
                1,
                1,
                [],
            )
        },
    )
}
