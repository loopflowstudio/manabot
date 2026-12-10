//! Ability loss is easy to forget: a rule that reads printed abilities off a
//! face keeps working on a permanent that has lost them. `flow/` rules ask
//! `Characteristics` (`printed_triggers`, `printed_replacements`, `enchant`,
//! `granted_triggers`) instead of reading the flag.

use std::{collections::BTreeMap, fs, path::Path};

fn count_flag_accesses(directory: &Path, root: &Path, found: &mut BTreeMap<String, usize>) {
    for entry in fs::read_dir(directory).expect("flow directory") {
        let path = entry.expect("flow entry").path();
        if path.is_dir() {
            count_flag_accesses(&path, root, found);
            continue;
        }
        let name = path.strip_prefix(root).expect("under flow");
        let name = name.to_str().expect("utf-8 path");
        if !name.ends_with(".rs") || name.ends_with("_tests.rs") {
            continue;
        }
        let count = fs::read_to_string(&path)
            .expect("flow source")
            .matches(".abilities_lost")
            .count();
        if count > 0 {
            found.insert(name.to_owned(), count);
        }
    }
}

#[test]
fn only_the_owners_of_ability_loss_read_the_flag() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/flow");
    let mut found = BTreeMap::new();
    count_flag_accesses(&root, &root, &mut found);
    let expected = BTreeMap::from([
        // The identity projection copies the flag.
        ("identity.rs".to_owned(), 1),
        // Layer 6 writes it.
        ("layers.rs".to_owned(), 1),
        // The `Characteristics` accessors and `source_keeps_abilities`.
        ("statics.rs".to_owned(), 4),
    ]);
    assert_eq!(
        found, expected,
        "ask a `Characteristics` accessor rather than reading `abilities_lost`"
    );
}
