//! Printed ability, mode and targeting-clause programs in catalog coordinates.

use super::{rules_tokens, ContentError, ContentPack, SpellProgram};
use crate::state::{
    ability::{effect_target_clause_indexes, Effect, TargetRequirement},
    card::SpellProfile,
};

/// Packed keys use the definition ID, program kind, ability or spell profile,
/// then one-based mode and clause (zero selects the enclosing program).
pub(crate) type CatalogSliceKey = [i32; 5];
pub(crate) type CatalogSlice = (CatalogSliceKey, Vec<(u16, i32)>);
pub(crate) const ACTIVATION_SLICE: i32 = 1;
pub(crate) const TRIGGER_SLICE: i32 = 2;
pub(crate) const SPELL_SLICE: i32 = 3;

pub(crate) fn catalog_slices(pack: &ContentPack) -> Result<Vec<CatalogSlice>, ContentError> {
    let mut slices = Vec::new();
    for (definition, row) in pack.definition_entries() {
        for (index, ability) in row.activated_abilities.iter().enumerate() {
            let key = [definition.0 as i32, ACTIVATION_SLICE, index as i32, 0, 0];
            slices.push((key, rules_tokens(ability, pack)?));
            clause_slices(pack, &mut slices, key, &ability.effects, &[])?;
        }
        for (index, ability) in row.abilities.iter().enumerate() {
            let mut key = [definition.0 as i32, TRIGGER_SLICE, index as i32, 0, 0];
            slices.push((key, rules_tokens(ability, pack)?));
            let rule = ability.trigger_rule();
            if let Some(Effect::TriggerModes { modes, .. }) = rule.modes() {
                for index in 0..modes.len() {
                    key[3] = index as i32 + 1;
                    slices.push((key, rules_tokens(&rule.shown(Some(&[index])), pack)?));
                    clause_slices(
                        pack,
                        &mut slices,
                        key,
                        &rule.effects_for_modes(Some(&[index])),
                        &[],
                    )?;
                }
            } else {
                clause_slices(pack, &mut slices, key, rule.effects, &[])?;
            }
        }
        for profile in [
            SpellProfile::Front,
            SpellProfile::Adventure,
            SpellProfile::Omen,
            SpellProfile::BackFace,
        ] {
            let Some(printing) = pack.catalog_spell(definition, profile) else {
                continue;
            };
            let mut key = [
                definition.0 as i32,
                SPELL_SLICE,
                i32::from(crate::agent::observation::spell_profile_code(profile)),
                0,
                0,
            ];
            let spell = SpellProgram::of(printing);
            slices.push((key, rules_tokens(&spell, pack)?));
            clause_slices(pack, &mut slices, key, spell.effects, spell.targeting)?;
            if let Some(modes) = printing.spell_modes() {
                for index in 0..modes.len() {
                    key[3] = index as i32 + 1;
                    let effects = printing.spell_effects_for_mode(Some(index));
                    let mode = SpellProgram {
                        effects: &effects,
                        ..SpellProgram::of(printing)
                    };
                    slices.push((key, rules_tokens(&mode, pack)?));
                    clause_slices(pack, &mut slices, key, mode.effects, mode.targeting)?;
                }
            }
        }
    }
    Ok(slices)
}

fn clause_slices(
    pack: &ContentPack,
    slices: &mut Vec<CatalogSlice>,
    mut key: CatalogSliceKey,
    effects: &[Effect],
    targeting: &[TargetRequirement],
) -> Result<(), ContentError> {
    if targeting.is_empty() {
        for (index, effect) in effect_target_clause_indexes(effects).enumerate() {
            key[4] = index as i32 + 1;
            slices.push((key, rules_tokens(&effects[effect], pack)?));
        }
    } else {
        for (index, clause) in targeting.iter().enumerate() {
            key[4] = index as i32 + 1;
            slices.push((key, rules_tokens(clause, pack)?));
        }
    }
    Ok(())
}
