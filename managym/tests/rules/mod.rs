pub mod attack_targets;
pub mod cr_101_golden_rules;
pub mod cr_103_game_start;
pub mod cr_106_mana;
pub mod cr_107_numbers;
pub mod cr_117_priority;
mod cr_202_mana_cost;
mod cr_205_types;
pub mod cr_305_lands;
pub mod cr_400_identity;
pub mod cr_405_stack;
pub mod cr_508_attackers;
pub mod cr_509_blockers;
pub mod cr_510_combat_damage;
pub mod cr_514_cleanup;
pub mod cr_601_casting;
pub mod cr_602_activated_abilities;
pub mod cr_603_trigger_examples;
pub mod cr_603_triggers;
pub mod cr_605_mana_abilities;
pub mod cr_608_resolution;
mod cr_609_effects;
pub mod cr_613_continuous_effects;
pub mod cr_614_replacement;
mod cr_700_general;
pub mod cr_702_keywords;
pub mod cr_704_sba;
pub mod cr_712_modal_faces;
mod cr_examples_ledger;
pub mod decision_group;
pub mod decklist_disclosure;
pub mod engine_events;
pub mod event_observations;
mod external_scenarios_ledger;
mod ledger_guard;
pub mod presentation_events;
pub mod structured_attacker_offers;
pub mod structured_offers;

/// Retain an active-player priority window in each step with trivial skipping on.
fn combat_priority_setup(names: &[&str]) -> crate::support::game::Scenario {
    let mut scenario = crate::support::game::five_color_setup(names);
    scenario.game_mut().skip_trivial = true;
    scenario.force_permanent_on_battlefield(0, "Mountain");
    scenario.allow_priority_floats();
    scenario
}
