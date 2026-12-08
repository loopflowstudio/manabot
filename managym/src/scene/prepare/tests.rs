use super::super::{nodes, packed::SceneTable, project_with_offer_limit, vocabulary_words};
use super::*;
use crate::state::{
    ability::DayNight,
    effect::{Affected, EffectDuration, Modification},
    game_object::PlayerId,
};
use crate::{cards::tokens::TokenKind, Game, PlayerConfig};
use std::collections::BTreeMap;

const INT: u16 = TokenKind::Integer as u16;
const DEF: u16 = TokenKind::DefinitionRef as u16;
const KIND: Word = (TokenKind::Variant as u16, 77);
const EDGE: Word = (TokenKind::Variant as u16, -11);
const LABEL: Word = (TokenKind::Field as u16, 23);

fn table_range(slabs: &Slabs, name: &str, dtype: usize) -> Range<usize> {
    let array = slabs.arrays.iter().find(|a| a.name == name).unwrap();
    assert_eq!(array.dtype, dtype);
    array.start..array.start + array.shape.iter().product::<usize>()
}

fn indexes<'a>(slabs: &'a Slabs, name: &str) -> &'a [i64] {
    &slabs.indexes[table_range(slabs, name, 1)]
}

fn floats<'a>(slabs: &'a Slabs, name: &str) -> &'a [f32] {
    let range = table_range(slabs, name, 0);
    assert_eq!(range.start % 16, 0);
    &slabs.floats[range]
}

fn table_bytes(packed: &PackedScenes) -> [Vec<u8>; 8] {
    SceneTable::ALL.map(|table| {
        packed
            .table_words(table)
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect()
    })
}

fn fixture() -> (ScenePreparer, PackedScenes) {
    let catalog = Arc::new(
        SceneCatalog::new(
            HashMap::from([
                (KIND, 0),
                (EDGE, 1),
                (LABEL, 2),
                ((INT, 0), 3),
                ((DEF, 0), 4),
            ]),
            vec![
                vec![vec![(INT, 2), (DEF, 1)], vec![]],
                vec![vec![(INT, 3), (DEF, 0)]],
            ],
            Vec::new(),
        )
        .unwrap(),
    );
    let preparer = ScenePreparer::new(
        catalog,
        vec![(
            KIND,
            ["as_is", "log", "rank", "one_hot:2", "steps:2"]
                .map(str::to_owned)
                .to_vec(),
        )],
        (KIND, 0),
        false,
    )
    .unwrap();
    let packed = PackedScenes {
        scenes: vec![[0, 2, 0, 2, 0, 2, 1, 0, 0, 0]],
        nodes: vec![
            [
                i32::from(KIND.0),
                KIND.1,
                0,
                0,
                1,
                0,
                5,
                1.0f32.to_bits() as i32,
            ],
            [
                i32::from(KIND.0),
                KIND.1,
                1,
                1,
                1,
                5,
                10,
                2.0f32.to_bits() as i32,
            ],
        ],
        values: vec![[1], [-511], [16], [4], [1], [0], [0], [0], [-1], [-1]],
        node_programs: vec![[0]],
        edges: vec![
            [
                0,
                1,
                i32::from(EDGE.0),
                EDGE.1,
                8,
                0,
                1,
                2,
                i32::from(LABEL.0),
                LABEL.1,
                1,
                0,
            ],
            [1, 0, i32::from(EDGE.0), EDGE.1, 2, 0, 2, 3, 0, 0, 2, 1],
        ],
        actions: vec![[1, 0], [2, 0]],
        program_offsets: vec![[0], [3], [4], [4]],
        tokens: vec![
            [i32::from(INT), 1],
            [i32::from(DEF), 0],
            [i32::from(INT), 9],
            [i32::from(INT), 9],
        ],
    };
    (preparer, packed)
}

#[test]
fn definition_spans_keep_scene_order_and_card_cycles() {
    let (preparer, packed) = fixture();
    let tables = table_bytes(&packed);
    let copied = PackedScenes::from_raw_bytes(tables.each_ref().map(Vec::as_slice)).unwrap();
    assert_eq!(table_bytes(&copied), tables);
    for encoder in [Encoder::Gru, Encoder::SeparateGru, Encoder::Transformer] {
        let out = preparer
            .prepare_rows(
                &[&packed, &copied],
                &[(1, 0), (0, 0), (1, 0)],
                3,
                encoder,
                true,
            )
            .unwrap();
        let slabs = &out.slabs;
        assert_eq!(out.node_lengths, [2, 2, 2]);
        assert_eq!(out.card_definitions, [0, 1]);
        assert_eq!(indexes(slabs, "node_text"), [1, 1, 1]);
        assert_eq!(indexes(slabs, "node_card"), [2, 3, 2, 3, 2, 3]);
        assert_eq!(indexes(slabs, "edge_source"), [0, 1, 2, 3, 4, 5]);
        assert_eq!(indexes(slabs, "edge_target"), [1, 0, 3, 2, 5, 4]);
        assert_eq!(indexes(slabs, "offer_slots"), [0, 1, 3, 4, 6, 7]);
        assert_eq!(indexes(slabs, "viewer_players"), [0, 2, 4]);
        assert_eq!(indexes(slabs, "turns"), [1, 3, 5]);
        assert_eq!(
            slabs.masks[table_range(slabs, "legal", 2)],
            [1, 1, 0, 1, 1, 0, 1, 1, 0]
        );
        assert_eq!(
            floats(slabs, "node_values/0")[..9],
            [
                1.0,
                -(511f64.ln_1p() / 10.0) as f32,
                0.125,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0
            ]
        );
        assert_eq!(indexes(slabs, "edge_span"), [4, 5, 4, 5, 4, 5]);
        if encoder == Encoder::SeparateGru {
            assert_eq!(indexes(slabs, "edge_literal"), [5, 0, 5, 0, 5, 0]);
            assert_eq!(indexes(slabs, "edge_label"), [6, 0, 6, 0, 6, 0]);
            assert_eq!(indexes(slabs, "programs/gather"), [0, 5, 1, 6, 2, 7, 3, 4]);
            assert_eq!(out.program_steps, [2, 2, 2, 1, 1]);
        } else {
            assert_eq!(indexes(slabs, "edge_literal"), [6, 0, 6, 0, 6, 0]);
            assert_eq!(indexes(slabs, "edge_label"), [7, 0, 7, 0, 7, 0]);
            assert_eq!(indexes(slabs, "programs/words"), [3, 3, 3, 4, 3, 3, 2]);
            assert_eq!(
                indexes(slabs, "programs/pool_tokens"),
                [0, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6]
            );
            assert_eq!(
                indexes(slabs, "programs/pool_offsets"),
                [0, 0, 5, 5, 5, 8, 9, 10, 11]
            );
            assert_eq!(
                floats(slabs, "programs/divisor"),
                [1., 5., 1., 1., 3., 1., 1., 1.]
            );
        }
        assert_eq!(indexes(slabs, "cards/program_rows"), [1, 0, 2]);
        assert_eq!(indexes(slabs, "cards/card_slots"), [0, 0, 1]);
        assert_eq!(
            indexes(slabs, "cards/programs/words"),
            [3, 3, 3, 4, 3, 3, 3, 4]
        );
        // Equal-length GRU sequences stay in their original order.
        let gather = if encoder == Encoder::Transformer {
            [0, 1, 2, 3, 4, 5, 6, 7]
        } else {
            [0, 4, 1, 5, 2, 6, 3, 7]
        };
        assert_eq!(indexes(slabs, "cards/programs/gather"), gather);
        let (standalone, steps) = preparer
            .catalog
            .prepare_card_batch(&[0, 1, 0], encoder)
            .unwrap();
        assert_eq!(indexes(&standalone, "cards/program_rows"), [1, 0, 2, 1, 0]);
        assert_eq!(indexes(&standalone, "cards/card_slots"), [0, 0, 1, 2, 2]);
        assert_eq!(Some(steps), out.card_steps);
        assert_eq!(indexes(&standalone, "cards/programs/gather"), gather);
    }
}

#[test]
fn packed_scene_errors_are_reported_before_writing() {
    let check = |edit: fn(&mut PackedScenes), expected: &str| {
        let (preparer, mut packed) = fixture();
        edit(&mut packed);
        let error = preparer
            .prepare_rows(&[&packed], &[(0, 0)], 2, Encoder::Gru, true)
            .err()
            .unwrap();
        assert_eq!(error, expected);
    };
    check(
        |packed| packed.scenes[0][9] = 1,
        "Scene rows and vocabulary have different card frame layouts",
    );
    check(
        |packed| packed.nodes[0][1] = 0,
        "Scene node kind is absent from the vocabulary layout",
    );
    check(
        |packed| packed.edges[0][7] = 4,
        "Scene instruction outside its source text",
    );
    check(
        |packed| packed.nodes[0][2] = 2,
        "unadmitted Scene definition reference 2",
    );
    check(
        |packed| packed.tokens[1][1] = -1,
        "unadmitted Scene definition reference -1",
    );
    check(
        |packed| packed.tokens[0] = [6, 123],
        "unadmitted Scene program word (6, 123)",
    );
    check(
        |packed| packed.scenes[0][1] = -1,
        "invalid Scene table range",
    );
    check(
        |packed| packed.edges[0][11] = 2,
        "invalid Scene offered action index",
    );
    check(
        |packed| packed.node_programs[0][0] = 3,
        "invalid Scene program index",
    );
    let (preparer, packed) = fixture();
    let capped = preparer
        .prepare_rows(&[&packed], &[(0, 0)], 1, Encoder::Gru, false)
        .unwrap();
    assert_eq!(
        capped.slabs.masks[table_range(&capped.slabs, "legal", 2)],
        [1]
    );
    assert!(capped.card_steps.is_none());
    let tables = table_bytes(&packed);
    let mut bytes = tables.each_ref().map(Vec::as_slice);
    bytes[0] = &bytes[0][1..];
    assert_eq!(
        PackedScenes::from_raw_bytes(bytes).err().unwrap(),
        "invalid Scene scenes table length"
    );
}

#[test]
fn prepares_projected_runtime_effects_in_both_card_layouts() {
    let deck = BTreeMap::from([("Island".to_owned(), 24)]);
    let mut game = Game::new(
        ["first", "second"]
            .map(|seat| PlayerConfig::new(seat, deck.clone()))
            .to_vec(),
        609,
        false,
    );
    game.keep_opening_hands();
    let actor = game.action_space().unwrap().player.unwrap();
    let creature = game
        .scenario_force_battlefield(actor, "Island", true)
        .unwrap();
    let object = game.permanent_object(creature).unwrap();
    game.apply_continuous(
        None,
        actor,
        [Affected::Object(object)],
        Modification::Harnessed,
        EffectDuration::Indefinite,
    );
    game.apply_continuous(
        None,
        PlayerId(1 - actor.0),
        [Affected::Player(actor)],
        Modification::NextCreatureCastFlash,
        EffectDuration::EndOfTurn,
    );
    game.set_day_night(DayNight::Day);
    game.scenario_refresh_priority().unwrap();
    for card_frames in [false, true] {
        let scene = project_with_offer_limit(&game, usize::MAX, card_frames)
            .unwrap()
            .admit()
            .unwrap();
        let packed = PackedScenes::from_scenes([&scene]);
        let mut words = vocabulary_words();
        words.extend(packed.tokens.iter().filter_map(|&[kind, value]| {
            let kind = kind as u16;
            if kind == DEF {
                None
            } else {
                Some((
                    kind,
                    if kind == INT || kind == TokenKind::Boolean as u16 {
                        0
                    } else {
                        value
                    },
                ))
            }
        }));
        words.sort_unstable();
        words.dedup();
        let definition_count = packed.nodes.iter().map(|node| node[2]).max().unwrap() + 1;
        let catalog = SceneCatalog::new(
            words
                .into_iter()
                .enumerate()
                .map(|(row, word)| (word, row as i64))
                .collect(),
            vec![vec![vec![(INT, 1)]]; definition_count as usize],
            vec![0.0],
        )
        .unwrap();
        let mut viewer = None;
        let columns = nodes::columns(card_frames)
            .into_iter()
            .map(|(kind, fields)| {
                if let Some(column) = fields.iter().position(|(name, ..)| *name == "is_viewer") {
                    viewer = Some((kind, column));
                }
                let readings = vec!["as_is".to_owned(); fields.len()];
                (kind, readings)
            })
            .collect();
        let preparer =
            ScenePreparer::new(Arc::new(catalog), columns, viewer.unwrap(), card_frames).unwrap();
        let actions = scene.action_metadata.len();
        let out = preparer
            .prepare_rows(&[&packed], &[(0, 0)], actions, Encoder::Transformer, true)
            .unwrap();
        assert_eq!(out.node_lengths, [scene.nodes.len()]);
        assert_eq!(indexes(&out.slabs, "turns"), [scene.turn as i64]);
        assert_eq!(
            indexes(&out.slabs, "offer_slots"),
            (0..actions as i64).collect::<Vec<_>>()
        );
        assert_eq!(indexes(&out.slabs, "viewer_players").len(), 1);
    }
}
