import json
from pathlib import Path

cases = {
    '567fed385d69': ('redirect_lightning_rechecks_legal_replacements_without_changing_an_unreplaceable_target', 'Choose a legal new target on resolution if possible. Otherwise keep the original, even if it is illegal.'),
    '776cad4ff30e': ('redirect_lightning_counts_chosen_slots_not_distinct_or_still_legal_targets', 'Repeated targets occupy multiple slots, so Redirect Lightning cannot target their spell or ability.'),
    'd5b89364f70e': ('redirect_lightning_counts_chosen_slots_not_distinct_or_still_legal_targets', 'A spell or ability with multiple chosen targets cannot be targeted, even if just one is still legal.'),
    '810a9ad0efba': ('secret_tunnel_makes_two_creatures_sharing_a_type_unblockable', 'The creatures must share a creature type, not just a card type or supertype.'),
    'cd47f11797c0': ('secret_tunnel_survivor_shares_with_the_departed_target', 'If one target leaves before resolution, the survivor still cannot be blocked if it shares a creature type with the departed target as it last existed.'),
    '067a6308177d': ('crashing_wave_waterbends_x_taps_up_to_x_and_distributes_three_stun_counters', 'Choose the stun counter distribution on resolution among all tapped opposing creatures, including those already tapped.'),
    '72edbbef8102': ('crashing_wave_with_no_legal_targets_does_not_place_stun_counters', 'If all chosen targets become illegal, Crashing Wave does not resolve or distribute counters.'),
    '8fde21aac444': ('heartless_act_never_switches_modes_after_its_target_becomes_illegal', 'If a counter change makes the target illegal for the chosen mode, Heartless Act does not resolve or switch modes.'),
    'd3ebb1bb9574': ('hog_monkey_gives_menace_to_a_creature_with_a_counter_at_combat', 'The target needs a +1/+1 counter when the trigger is put on the stack, before anyone can respond.'),
    '474afa93d698': ('disciple_rechecks_power_and_its_effect_expires', 'A target with power 3 or greater at resolution is illegal. Raising its power after resolution does not let it be blocked.'),
    '98dfe410b59a': ('iroh_tea_master_targets_before_choosing_and_needs_both_targets', 'Choose the opponent and permanent when the combat trigger goes on the stack, then decide whether to give away the permanent on resolution.'),
    '9b4475cd827d': ('iroh_tea_master_targets_before_choosing_and_needs_both_targets', 'If either the player or the permanent becomes an illegal target, the ability offers no gift and does nothing.'),
    '9a7deaf1bfcb': ('dai_li_targets_same_land_twice_then_drains_for_creatures_with_counters', 'Count creatures you control with +1/+1 counters on resolution, not when the attack trigger goes on the stack.'),
    '03cc94744991': ('jet_entry_damage_and_death_choose_up_to_two_distinct_creatures', 'Jet counts only creatures you control as the enters ability resolves.'),
    'aa968195d572': ('kyoshi_island_plaza_still_searches_and_shuffles_with_zero_shrines', 'Count Shrines on resolution. With none, still search and shuffle without taking a land.'),
    '2a03745a762c': ('team_avatar_discards_from_hand_to_deal_damage_per_creature', 'Count creatures for the activated ability’s damage as it resolves.'),
    'be3fb86f0a34': ('team_avatar_locks_in_its_attack_bonus_on_resolution', 'Count creatures as the attack trigger resolves, then keep the same bonus until end of turn.'),
    '7b741b69d649': ('kyoshi_chapter_one_reads_greatest_power_at_resolution_and_draws_at_least_zero', 'Check greatest power on resolution and draw nothing if it is zero or negative.'),
    'e678e26733e6': ('the_legend_of_yangchen_exiles_chosen_permanents_and_airbends_on_the_second_spell', 'Choose the opponent as chapter II goes on the stack. Decide whether they draw as it resolves.'),
    '04652fabafd9': ('fire_lord_sozin_targets_any_number_of_zero_value_creatures_even_at_the_cap', 'The targets may have a total mana value up to X, including any number of zero-value creatures even at the cap.'),
    '117c434698d5': ('the_rise_of_sozin_destroys_names_and_reanimates_as_fire_lord_sozin', 'Choose the opponent before priority, but name the card only as chapter II resolves.'),
    '0cb4aef77b61': ('allies_at_last_affinity_and_two_attackers', 'Affinity for Allies reduces only the generic cost, so the green mana must still be paid.'),
    'dfdb15d0880a': ('serpent_of_the_pass_is_cheaper_per_graveyard_spell_and_flashes_with_three_lessons', 'The discount cannot reduce the two blue mana in the cost.'),
    '7a99c970a2f1': ('cards::eld::epic_downfall_uses_zero_for_x_on_the_battlefield', 'Treat X as zero in a battlefield creature’s mana cost.'),
    'd7ebf838cb47': ('planetarium_casts_the_top_card_free_after_a_scry_once_each_turn', 'The top card must be cast while the trigger resolves. Declining does not grant permission to cast it later.'),
    '39ae06bf593d': ('azula_has_the_opponent_exile_and_casts_with_any_mana', 'Casting the exiled card moves it to the stack, so the permission cannot cast it again.'),
    'a882f591e235': ('zuko_exiles_the_top_card_and_may_play_it_this_turn', 'Playing the exiled card follows normal timing and casting a spell still costs its normal cost.'),
    '21973f8c542b': ('joo_dee_surveils_copies_its_copiable_values_then_sacrifices_a_chosen_creature', 'With no other artifact or creature, sacrifice either Joo Dee or the new token.'),
    'ae737b8e8e77': ('joo_dee_surveils_copies_its_copiable_values_then_sacrifices_a_chosen_creature', 'The sacrifice is part of the same resolution as the copy and cannot be responded to.'),
    'a17e700ea649': ('phoenix_fleet_airship_copies_itself_as_it_last_existed_after_leaving', 'If the Airship leaves before resolution, the token uses the Airship’s last known copiable values.'),
    'e265dde38aa6': ('phoenix_fleet_airship_copies_itself_as_it_last_existed_after_leaving', 'The token has the original’s abilities and can make its own copies on later turns.'),
    '5987e841a90d': ('ember_island_production_copies_either_side_with_its_exceptions', 'Copy an existing copy effect’s copiable values and apply Ember Island Production’s exceptions.'),
    'be380c462339': ('ember_island_production_copies_either_side_with_its_exceptions', 'Copy the characteristics defined when the original token was created, with Ember Island Production’s exceptions.'),
}
for hash_, name in [('ca4f122f2776', 'Kuruk'), ('291f7640bd81', 'Kyoshi'), ('55a256e0177c', 'Roku'), ('fbfe617262a0', 'Yangchen')]:
    cases[hash_] = ('single_faced_copies_of_avatar_sagas_exile_without_returning_transformed', f'A single-faced card cannot enter transformed. A single-faced copy of The Legend of {name} stays in exile after chapter III.')

p=Path("managym/tests/fixtures/oracle_rulings.jsonl")
rows=[json.loads(l) for l in p.read_text().splitlines()]
missing={r['ruling_hash']:r for r in map(json.loads,Path(".lf/scratch/tla_missing.jsonl").read_text().splitlines())}
existing={(r['card'],r['ruling_hash']) for r in rows}
for hash_, (test, summary) in cases.items():
    stub=missing[hash_]
    if (stub['card'],hash_) in existing:
        continue
    rows.append(dict(card=stub['card'], published_at=stub['published_at'], ruling_hash=hash_, status='tested', test=test if '::' in test else f'cards::tla::{test}', summary=summary.replace("’", "'")))
rows.sort(key=lambda r:(r['card'],r['published_at'],r['ruling_hash']))
p.write_text(''.join(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n' for r in rows))
