use super::{Options, Projection, ProjectionConfig};
use crate::agent::{
    observation_encoder::ObservationEncoderConfig,
    observation_layout::{configured_arrays, ObservationLayoutConfig},
    observation_rows::PackedRows,
};
use crate::policy_input::{Admission, RecordVocabulary, Table};
use crate::{Env, PlayerConfig};
use std::sync::Arc;

#[test]
fn prepare_reserves_the_aligned_float_slab() {
    let config = ObservationEncoderConfig {
        layout: ObservationLayoutConfig {
            policy_history: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let layout = configured_arrays(&config.layout).unwrap();
    let readings = layout
        .iter()
        .filter(|(_, array)| !array.columns.is_empty())
        .map(|(key, array)| {
            let readings = array
                .columns
                .iter()
                .map(|column| match column.name {
                    "attached_to" => "gather".into(),
                    _ => "as_is".into(),
                })
                .collect();
            (key.clone(), readings)
        })
        .collect();
    let projection = Projection::new(
        &layout,
        ProjectionConfig {
            explicit_joins: false,
            slices: Default::default(),
            readings,
            vocabulary: Arc::new(RecordVocabulary {
                names: vec![],
                tokens: vec![],
                token_namespace: 0,
                name_namespace: 0,
                restriction_namespace: 0,
                ordinal_ids: vec![],
                name_ids: vec![],
                named_details: vec![],
                restriction: 0,
                programs: vec![],
                effect_program_tokens: vec![],
            }),
            name_rows: vec![],
            token_rows: vec![],
            number_rows: vec![],
            record_buckets: 32,
            fact_counts: vec![],
            fact_divisors: Default::default(),
            fact_kinds: i32::MAX,
            log_counts: vec![],
            rank_scale: 128.0,
            min_bucket: 8,
            min_fact_bucket: 64,
        },
    )
    .unwrap();
    let admission =
        Admission::new(&layout, None, usize::MAX, vec![], None, false, false, false).unwrap();
    let (opening, _) = Env::new(7, false, false)
        .reset(
            ["hero", "villain"]
                .map(|name| PlayerConfig::new(name, [("Plains".into(), 60)].into()))
                .to_vec(),
        )
        .unwrap();

    for (rows, facts, belief_width) in [
        (1, "padded", 0),
        (255, "padded", 0),
        (3, "padded", 256),
        (1, "bucketed_live_rows", 0),
    ] {
        let mut batch = PackedRows::new(&layout);
        for _ in 0..rows {
            batch.append(&opening, &config).unwrap();
        }
        let offsets: Vec<Vec<u8>> = batch
            .tables
            .values()
            .map(|table| table.offsets.iter().flat_map(|n| n.to_ne_bytes()).collect())
            .collect();
        let tables = batch
            .tables
            .iter()
            .zip(&offsets)
            .map(|((key, table), offsets)| {
                let count = *table.offsets.last().unwrap() as usize;
                let stride = match key.as_str() {
                    "action_focus" => config.layout.focus_objects * size_of::<i32>(),
                    _ => table.values.len().checked_div(count).unwrap_or(1),
                };
                (
                    key.as_str(),
                    Table {
                        capacity: layout[key].shape[usize::from(table.seat_axis)].unwrap(),
                        stride,
                        offsets,
                        values: &table.values,
                    },
                )
            })
            .collect();
        // `prepare` checks in Rust tests that the slab keeps its initial capacity.
        projection
            .prepare(
                &tables,
                &admission,
                rows,
                &Options {
                    capacities: Default::default(),
                    remap: None,
                    attention: "padded".into(),
                    facts: facts.into(),
                    value_token: false,
                    memory: false,
                    select_programs: false,
                    belief: (belief_width > 0)
                        .then(|| (belief_width, vec![vec![(true, false); belief_width]; rows])),
                },
            )
            .unwrap();
    }
}
