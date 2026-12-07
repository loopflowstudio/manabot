# Tactics puzzle catalog

The catalog has 140 authoring candidates across the ten
[competencies](../../docs/evaluation.md#tactics-suite). Each row proposes a
winning line and a trap to test in managym. The linked source supplied a
strategic question or a puzzle construction technique. The positions here
are original applications for the current rules.

**TLA** cards pass the suite’s TLA Limited deck check, which includes eligible
Source Material reprints. **Existing** cards are eligible in the engine’s
world pool and outside that Limited scope. **New** cards have no eligible
definition in the checked world. The card column lists the relevant printed
cards. Supply basic lands for mana and uniform libraries. Give villain an empty
starting hand and reach later turns, tokens, graveyards and stack states
through the prelude. The deadline is the native turn number from the turn-one
injection. Turn three spans hero's opening turn, villain's first turn and
hero's second turn.

## Launch targets

The TLA launch roster fixes the 40 positions used in calibration across all
ten categories. Later admissions enter the full suite.
All 102 TLA-only candidates use definition keys in the retained calibration
checkpoints' writer catalogs. These three positions prove turn-two game
losses for their authored traps.
[Villagers stun](positions/alpha_strike/stun_before_the_all_in.json),
[reserved Reversal](positions/holding_up/hold_reversal_for_the_crackback.json),
[Dillo enabler](positions/threat_assessment/kill_the_supporting_four_power.json).

Begin with few untapped mana sources and few relevant attackers. Expand the tested prefix
through commits that distinguish the skill. Use an actual villain win for
defensive traps where the board allows one. Treat planned damage, card
targets, and counts as hypotheses until both the winning line and the trap
pass validation. Try the whole tree with all legal blocks, declined attacks
and passes. Rosewater's example of a creature with a seemingly irrelevant
mana sink illustrates why each reply matters. [That’s the Spirit][rosewater-spirit]

Use `target_ability` to name a stack ability by its controller and visible
source. The native engine can skip targeting when a single offer is forced.
Master Warcraft and split second require engine rules work in addition to
their card definitions.

| Category | TLA only | Existing outside TLA | Needs new cards |
| --- | ---: | ---: | ---: |
| [`lethal`](#lethal) | 10 | 2 | 2 |
| [`race`](#race) | 10 | 0 | 4 |
| [`alpha_strike`](#alpha_strike) | 10 | 0 | 4 |
| [`blocking`](#blocking) | 11 | 0 | 3 |
| [`combat_tricks`](#combat_tricks) | 10 | 1 | 3 |
| [`holding_up`](#holding_up) | 10 | 0 | 4 |
| [`threat_assessment`](#threat_assessment) | 10 | 3 | 1 |
| [`sequencing`](#sequencing) | 12 | 1 | 1 |
| [`mana`](#mana) | 10 | 1 | 3 |
| [`stack`](#stack) | 9 | 2 | 3 |
| **Total** | **102** | **10** | **28** |

## lethal

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `menace_and_the_cap` | 1 | **TLA** · Flopsie, Bumi's Buddy; Hog-Monkey; Tiger-Dillo; Earth Kingdom Soldier; Walltop Sentries | Give the countered four-power attacker menace while Flopsie caps blocks at one, then send the now-unblockable attacker. Giving menace to a smaller creature permits the double block. | [Lax][lax] |
| `fight_makes_a_second_spell` | 1 | **TLA** · The Last Agni Kai; Rough Rhino Cavalry; Callous Inspector; Lightning Bolt; Walltop Sentries | Fight the small creature for excess red, then combine its death trigger and Bolt to finish around the reach blocker. Fighting the Sentries yields too little mana or damage. | [Rosewater, Puzzling][rosewater-puzzling] |
| `a_second_draw_opens_the_lane` | 1 | **TLA** · June, Bounty Hunter; Waterbending Scroll; Raven Eagle; Walltop Sentries | Draw before blocks to make June unblockable and drain with the Eagle. Waiting until blocks locks in the reach or ground block and loses the damage. | [Rosewater, Puzzling][rosewater-puzzling] |
| `trample_after_the_sweep` | 1 | **TLA** · Badgermole; Earth Rumble Wrestlers; Iroh's Demonstration; Callous Inspector; Walltop Sentries | Use the sweep to remove the Inspector and shrink the total toughness to trample through. Spending the single-target mode on Sentries leaves a second block and misses the count. | [Lax][lax] |
| `earthbend_the_unblockable_land` | 1 | **TLA** · Fire Navy Trebuchet; Secret Tunnel; Toph, Hardheaded Teacher; Water Tribe Rallier; Glider Kids | Earthbend Tunnel, attack with the land that can't be blocked, and send the boulder over the ground line. Animating a basic instead lets the Rallier block enough damage. | [Rosewater, Puzzling][rosewater-puzzling] |
| `a_lone_attacker_and_two_burns` | 1 | **TLA** · Team Avatar; Vindictive Warden; Lightning Bolt; Earth Kingdom Soldier; Walltop Sentries | Send the Warden alone for Team Avatar's boost and preserve burn for the face plus the Warden's activation. Sending support bodies turns off the lone-attacker boost and opens the block. | [Possibility Storm][possibility-storm] |
| `a_second_land_combat` | 1 | **TLA** · Bumi, Unleashed; Ba Sing Se; Earth Rumble Wrestlers; Cunning Maneuver; Earth Kingdom Soldier | Make one untapped land a threat, push Bumi through with trample and untap that land for the restricted extra combat. Pumping the land instead lets the defender keep Bumi from connecting. | [Rosewater, Puzzling][rosewater-puzzling] |
| `take_the_blocker_then_use_it` | 1 | **TLA** · Agent of Treachery; Great Divide Guide; Ty Lee, Artful Acrobat; Earth Kingdom Soldier; Walltop Sentries | Steal the blocker whose presence keeps the best block intact, then use Ty Lee's attack trigger on the other. Stealing a land or the wrong blocker leaves too much toughness on defense. | [Possibility Storm][possibility-storm] |
| `return_the_anthem_not_the_flyer` | 1 | **TLA** · Boomerang Basics; Dai Li Agents; Great Divide Guide; Earthen Ally; Air Nomad Legacy; Glider Kids; First-Time Flyer | Bounce the opposing flyer anthem and let the lower-strength air block open the exact damage plus Dai Li drain. Bouncing one flyer leaves the other buffed enough to deny lethal. | [Possibility Storm][possibility-storm] |
| `recast_the_pinger` | 1 | **TLA** · Aang, the Last Airbender; Cat-Gator; Walltop Sentries | Airbend your own Cat-Gator to buy a second ETB for two mana and aim both pings at face. Sending the first ping at the Sentries leaves the opponent above zero. | [Rosewater, Puzzling][rosewater-puzzling] |
| `pick_a_protection_color` | 1 | **Existing** · Serra Angel; Shivan Dragon; Llanowar Elves<br>**New** · Mother of Runes | Tap Mother to give an attacker protection from the color of the only blocker that matters. Using protection on the wrong attacker leaves a legal block and a lethal return attack. | [Chapin, Shortcuts][chapin-shortcuts] |
| `the_blocker_should_become_small` | 2 | **TLA** · Searing Blood; First-Time Flyer; Saber-Tooth Moose-Lion; Callous Inspector; Vindictive Warden<br>**Existing** · Diminish | Use Searing Blood and Diminish on the reach blocker, then finish in the air. Targeting either menace creature leaves the reach block and a lethal return attack. [Admitted position](positions/threat_assessment/the_blocker_should_become_small.json) | [Possibility Storm][possibility-storm] |
| `lethal_with_their_power` | 1 | **TLA** · Jet, Freedom Fighter; Earth Kingdom Soldier; Warstorm Surge<br>**Existing** · Fling | Sequence the ETB damage and Fling so one removes the precise blocker and combat plus sacrifice reach face. Sacrificing the soldier early reduces Jet's creature count and misses the removal threshold. | [Rosewater, Puzzling][rosewater-puzzling] |
| `trample_one_more_point` | 1 | **TLA** · Water Tribe Rallier; Saber-Tooth Moose-Lion<br>**Existing** · Rancor<br>**New** · Berserk | Stack permanent power before doubling and assign through the reach creature for exact lethal. Doubling before Rancor leaves the opponent at one after the best block. | [Possibility Storm][possibility-storm] |

## race

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `clear_the_reach_before_lifelink` | 3 | **TLA** · Enter the Avatar State; First-Time Flyer; Earth Rumble Wrestlers; Callous Inspector; Treetop Freedom Fighters | Remove the reach creature through a first-strike lifelink combat or remain on defense if it refuses the block. Cashing the instant on a ground trade leaves the flyer checked and menace lethal on turn two. | [Flores][flores] |
| `skip_only_their_combat` | 3 | **TLA** · Empty City Ruse; Rabaroo Troop; Water Tribe Rallier; Rough Rhino Cavalry | Landfall gives Troop an evasive two-hit clock while Empty City Ruse buys the needed turn. Commit mana to a blocker instead and villain's turn-two attack still has lethal through it. | [Flores][flores] |
| `transform_a_clock_into_a_blocker` | 3 | **TLA** · Flexible Waterbender; Earth Kingdom Soldier; Fire Nation Raider; Rabaroo Troop | Keep Waterbender 2/5 through the turn-two attack, then switch to 5/2 with vigilance for the kill. Tapping the other blocker to pay for the switch during defense makes the unblocked swing lethal. | [Lax][lax] |
| `buy_one_turn_with_a_food` | 3 | **TLA** · Unlucky Cabbage Merchant; Canyon Crawler; Water Tribe Rallier; Treetop Freedom Fighters; Empty City Ruse | Create and reserve a Food to cross the opponent's damage threshold, then win the next attack. Spending the same two mana on board development leaves no instant-speed life gain. | [Flores][flores] |
| `drain_during_their_draw_step` | 3 | **TLA** · Raven Eagle; Geyser Leaper; Waterbending Scroll; Rabaroo Troop; Glider Kids | Plan a draw pair on hero turn, preserve enough reach or life, then engineer another pair in villain turn if needed. Using the tap draw early on the opponent's turn without a second draw can lose the race by one drain. | [Flores][flores] |
| `vigilant_flyer_pays_for_a_clock` | 3 | **TLA** · Momo, Playful Pet; Air Nomad Legacy; White Lotus Reinforcements; Fire Nation Raider; Walltop Sentries | Attack with the vigilant or evasive bodies that keep a lethal counterattack covered while leaving a second attacker for the next swing. Trading off the lord or tapping the wrong blocker leaves villain favored on both clocks. | [Lax][lax] |
| `life_from_the_right_death` | 3 | **TLA** · Curious Farm Animals; Deadly Precision; Katara, Water Tribe's Hope; Fire Nation Raider | Sacrifice the Animals to pay for removal and gain the life needed to attack again. Paying four or sacrificing a higher-power attacker leaves either the life race or the next kill out of reach. | [Flores][flores] |
| `leave_the_temperamental_clock_home` | 3 | **TLA** · Azula, On the Hunt; Sokka, Lateral Strategist; Rabaroo Troop; Glider Kids; Lightning Bolt | Delay Azula's self-damaging attack until Troop's turn-three landfall makes the life loss safe, then use firebending for the closing instant. Sending it immediately at one life loses before combat damage. | [Flores][flores] |
| `take_a_turn_away_with_stun` | 3 | **TLA** · Rowdy Snowballers; Glider Kids; Rabaroo Troop; Rough Rhino Cavalry | Stun the opponent's vigilant defender or its only lethal crackback creature according to the clocks. Stun the biggest body by default and the evasive two-turn clock still wins. | [Lax][lax] |
| `reverse_the_lifelink_race` | 3 | **TLA** · Searing Blood; Cat-Gator; Earth Kingdom Soldier; Glider Kids | Time the kill so Cat-Gator dies before combat damage, with the resulting burn putting villain on the shorter clock. Let it lifelink once and neither of the next two attacks kills before the crackback. | [Flores][flores] |
| `doubled_clock_but_only_once` | 3 | **Existing** · Serra Angel; Shivan Dragon; Rancor<br>**New** · Berserk | Conserve the vigilant blocker for one combat, then double the aerial clock once the attack can end the game. Taking the earlier boost leaves Berserk's end-step destruction and a lethal dragon swing. | [Flores][flores] |
| `fate_of_the_utility_land` | 3 | **Existing** · Serra Angel; Shivan Dragon; Llanowar Elves<br>**New** · Maze of Ith | Use Maze to shut off the lethal attacker every villain turn while attacking with vigilance. Using it to protect an expended attacker on your own turn leaves no Maze for the counterattack. | [Flores][flores] |
| `land_life_against_reach` | 3 | **TLA** · Sunbaked Canyon; Treetop Village; Rabaroo Troop<br>**New** · Price of Progress | Spend basic mana and leave a life cushion before punishing multiple nonbasics. Taking a Canyon hit to cast the burn can give simultaneous lethal damage and a draw. | [Flores][flores] |
| `protection_is_one_turn` | 3 | **TLA** · Treetop Village; Lightning Bolt<br>**Existing** · Serra Angel; Shivan Dragon<br>**New** · Fog | Advance the clock while reserving Fog for villain's lethal attack, then close on turn three. Using Fog during hero's own attack leaves villain its lethal turn. | [Black, Positioning][black-positioning] |

The Raven Eagle concept became [Drain Before Combat Damage](positions/race/drain_before_combat_damage.json).
The decision starts in Geyser Leaper's waterbend payment. Two lands must stay
untapped and the Scroll must remain available for the second draw.

## alpha_strike

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `sweep_then_send_the_boulder` | 1 | **TLA** · Fire Navy Trebuchet; Iroh's Demonstration; Callous Inspector; Fire Nation Raider; Glider Kids | Clear the one-toughness wall and make a boulder by attacking to get enough damage through the remaining aerial block. Sending just the safest attacker gives the opponent an untap and lethal ground attack. | [Lax][lax] |
| `stun_before_the_all_in` | 3 | **TLA** · Vengeful Villagers; Treetop Freedom Fighters; Rough Rhino Cavalry; Earth Kingdom Soldier | Sacrifice the expendable Ally token on attack to stun the creature that would make villain's turn-two return lethal, then finish on turn three. Taking a plain tap opens combat once but loses on the untap. | [Black, Positioning][black-positioning] |
| `wide_attack_over_a_huge_blocker` | 1 | **TLA** · Invasion Tactics; Treetop Freedom Fighters; Earth Kingdom Protectors; Saber-Tooth Moose-Lion; Tiger-Dillo | Pump the entire team to overload the two legal ground blocks. Holding back a small creature misses lethal and leaves too few useful blockers against trample or the surviving pair. | [Lax][lax] |
| `only_vigilant_bodies_go_twice` | 3 | **TLA** · Earth Kingdom Soldier; Sokka, Lateral Strategist; White Lotus Reinforcements; Fire Nation Raider; Rough Rhino Cavalry | Declare enough vigilant attackers for a two-turn kill without tapping the sole ordinary blocker. Including that blocker puts one extra hit in now and loses to villain's turn-two attack. | [Black, Positioning][black-positioning] |
| `lone_attack_beats_a_wide_attack` | 1 | **TLA** · Team Avatar; Flopsie, Bumi's Buddy; Hog-Monkey; Walltop Sentries; Earth Rumble Wrestlers | Let the right countered attacker go alone, where the team bonus and block cap push through the only legal defensive plan. Sending an extra creature suppresses the bonus and leaves a lethal return. | [Chapin, Shortcuts][chapin-shortcuts] |
| `crew_with_the_small_body` | 1 | **TLA** · Tundra Tank; Wartime Protestors; Suki, Courageous Rescuer; Glider Kids; Earth Kingdom Soldier | Crew using a small body that would bounce off a blocker and send the Tank alongside the hasty brutes. Paying crew with the larger attacker leaves one point short against the best block. | [Lax][lax] |
| [`never_hold_back_a_soldier`](positions/alpha_strike/never_hold_back_a_soldier.json) | 1 | **TLA** · Firebending Student; Fire Nation Raider; How to Start a Riot; Rough Rhino Cavalry; Glider Kids | The Student supplies the third mana for Riot and the Raider carries six damage through with menace. Holding the Student back gives the Kids a lethal return attack. | [Lax][lax] |
| `fly_over_for_the_last_one` | 1 | **TLA** · Appa, Loyal Sky Bison; Cat-Owl; Fire Nation Raider; Walltop Sentries; Glider Kids | Use the attack trigger to lift the ground attacker whose damage still gets through after the opponent pairs reach and flying. Holding it back lets them cover both genuine flyers and untap for lethal. | [Lax][lax] |
| `leave_no_creatures_to_crack_back` | 3 | **TLA** · Avatar's Wrath; First-Time Flyer; Aang, the Last Airbender; Earth Kingdom Soldier; Rough Rhino Cavalry | Cast Wrath preserving the one attacker that can win through turn three. Keeping the larger opposing body during the sweep lets it deliver lethal before the cheaper recasts matter. | [Black, Positioning][black-positioning] |
| `widen_then_skip_the_crackback` | 3 | **TLA** · Empty City Ruse; Wartime Protestors; Treetop Freedom Fighters; Earth Rumble Wrestlers | Spend mana on haste only after preserving enough for Ruse, then attack all-in both hero turns. Using the whole budget on first-turn attackers leaves villain a profitable lethal combat. | [Black, Positioning][black-positioning] |
| `split_their_only_block` | 1 | **TLA** · Team Avatar; Cunning Maneuver<br>**Existing** · Serra Angel; Shivan Dragon<br>**New** · Dueling Grounds | Make the single permitted attack and block work through the stronger pump on the correct attacker. Sending a lower-power evasive attacker cannot pay off because the dragon can still block. | [Lax][lax] |
| `hold_the_flying_shield` | 3 | **TLA** · Lightning Bolt<br>**Existing** · Serra Angel; Monastery Swiftspear; Shivan Dragon<br>**New** · Reconnaissance | Send enough attackers for lethal on the next attack, then use Reconnaissance at end of combat to untap the ground body needed against a second opposing attacker. Leaving it tapped leaves a lethal return. | [Black, Positioning][black-positioning] |
| `force_the_two_bad_blocks` | 1 | **TLA** · Fire Nation Raider; Treetop Freedom Fighters; Earth Kingdom Soldier; Glider Kids<br>**New** · Master Warcraft | Cast before attackers and choose the opponent's blocks so two relevant threats get through. Moving to declarations without the spell lets them retain exactly the right defense. | [Lax][lax] |
| `extra_combat_needs_untapped_bodies` | 1 | **TLA** · Earth Kingdom Soldier; Raucous Audience<br>**Existing** · Monastery Swiftspear; Serra Angel<br>**New** · Relentless Assault | Take a favorable first combat, untap the creatures that attacked, then use the second combat for lethal. Sending no attackers until after Assault trades away most of the extra combat's value. | [Possibility Storm][possibility-storm] |

## blocking

The admitted [blocking positions](positions/blocking/) include two combat
lanes with different legal blockers, menace, first strike damage, and a
death trigger that creates the second attacker. The Warship position tests
crew payment and timing, with game losses for both traps.
[Warship position](positions/blocking/vehicle_can_block_now.json).

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `take_the_small_hit_to_keep_the_lord` | 3 | **TLA** · White Lotus Reinforcements; Suki, Courageous Rescuer; Treetop Freedom Fighters; Earth Kingdom Soldier; Glider Kids | Trade the expendable Ally with the larger ground creature and absorb the smaller aerial hit. Chumping with the lord avoids the same damage but leaves the white team too small to force the return kill. | [Lax][lax] |
| `split_reach_and_ground` | 3 | **TLA** · Walltop Sentries; Earth Kingdom Soldier; Glider Kids; Fire Nation Raider; Treetop Freedom Fighters | Assign reach to the flyer and the ground blocker to the creature that must die, then win with the preserved vigilant attacker. Using reach on the Raider leaves airborne lethal. | [Lax][lax] |
| `double_block_beats_menace` | 3 | **TLA** · Callous Inspector; Earth Kingdom Protectors; Sokka, Lateral Strategist; Fire Nation Raider; Rabaroo Troop | Assign both spare bodies to the countered Inspector when its connection would be lethal. Its death trigger puts villain in range of the surviving flyer. Splitting a blocker off to the Raider makes Inspector's menace lethal. | [Lax][lax] |
| `take_two_and_trade_up` | 3 | **TLA** · Flexible Waterbender; Earth Rumble Wrestlers; Fire Nation Raider; Glider Kids; Cat-Owl | Use the 2/5 side to wall a Raider and spend a flyer on the opposing evasive threat only if its damage crosses the life total. Converting Waterbender to 5/2 trades it away and removes the winning next-turn threat. | [Lax][lax] |
| `let_indestructibility_save_a_trade` | 3 | **TLA** · Earth Kingdom Protectors; White Lotus Reinforcements; Fire Nation Raider; Rough Rhino Cavalry; Glider Kids | Block, then sacrifice Protectors to preserve the Ally whose attack is needed. Putting it in front of trample before sacrificing can transfer all that creature's damage to hero and lose. | [Chapin, Shortcuts][chapin-shortcuts] |
| `put_only_a_deathtoucher_in_front` | 3 | **TLA** · Walltop Sentries; Rough Rhino Cavalry; Earth Kingdom Soldier; Rabaroo Troop | Take the right ground trade with Sentries while preserving the vigilant finisher, using life to price the unblocked damage. Double-blocking the wrong attacker risks lethal trample and loses the finisher. | [Lax][lax] |
| `vehicle_can_block_now` | 3 | **TLA** · Fire Nation Warship; Water Tribe Rallier; Glider Kids; Fire Nation Raider; Rabaroo Troop | Crew the reach Vehicle before blockers using the summoning-sick body or surplus Ally, then block the evasive threat with it. Crewing with the only second blocker leaves the Raider lethal. | [Chapin, Shortcuts][chapin-shortcuts] |
| `block_then_let_ruffians_die` | 3 | **TLA** · Earth Village Ruffians; Earth Rumble Wrestlers; Fire Nation Raider; Glider Kids; Lightning Bolt | Trade Ruffians for the needed creature and earthbend an untapped land toward next-turn lethal. Saving Ruffians with removal for their attacker misses the land threat and leaves the other attack live. | [Lax][lax] |
| `chump_to_move_counters` | 3 | **TLA** · Buzzard-Wasp Colony; Callous Inspector; Fire Nation Raider; Earth Kingdom Soldier | Put the countered small creature in front of the Raider, then move its counters onto the flying Colony. Trading Colony first loses the transfer and leaves no winning swing. | [Chapin, Shortcuts][chapin-shortcuts] |
| `bounce_after_the_block` | 3 | **TLA** · Aang, Swift Savior; Appa, Steadfast Guardian; Rough Rhino Cavalry; Fire Nation Raider; Glider Kids | Once a nontrampler is blocked, airbend away Appa and recast it with flash on villain's turn for the counterattack. Removing the trampler's blocker instead allows its damage through. | [Lax][lax] |
| `two_first_strikers_versus_one_big` | 3 | **TLA** · Master Piandao; Twin Blades; Rough Rhino Cavalry; Fire Nation Raider; Glider Kids | Use two first-strike damage sources on the one creature whose normal damage is lethal, and survive the other lane. Putting both on separate targets leaves the large attacker alive into regular damage. | [Lax][lax] |
| `save_a_chump_with_maze` | 3 | **Existing** · Llanowar Elves; Serra Angel; Shivan Dragon; Monastery Swiftspear<br>**New** · Maze of Ith | Chump the nontrampler, then Maze it to keep the blocker and keep the winning Angel. Mazing the smaller threat or tapping out to improve the attack lets the Dragon kill. | [Lax][lax] |
| `remove_the_attacker_after_damage` | 3 | **Existing** · Serra Angel; Monastery Swiftspear; Llanowar Elves; Shivan Dragon<br>**New** · Reconnaissance | After a nonlethal first attack, conserve the attacker as the needed blocker by using still-open end-of-combat priority. Letting it stay tapped leaves villain a winning assignment next turn. | [Black, Positioning][black-positioning] |
| `lifelink_needs_real_damage` | 3 | **TLA** · Cat-Gator; Fire Nation Raider; Walltop Sentries; Lightning Bolt; Vindictive Warden<br>**New** · Fog | Block a nontrampler with Cat-Gator and gain the life required to survive the damage already aimed at hero, including a postcombat burn threat from a visible activation. Casting Fog saves combat damage but also prevents the needed lifelink. | [Lax][lax] |

## combat_tricks

The admitted positions include [untapping two attackers for
blocks](positions/combat_tricks/untap_for_a_second_block.json) and [gaining
life in the first damage step](positions/combat_tricks/first_strike_saves_the_blocker.json).

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `untap_for_a_second_block` | 3 | **TLA** · Fancy Footwork; Earth Kingdom Soldier; Fire Nation Raider; Glider Kids; Rabaroo Troop | Leave exactly the right two attackers tapped until villain commits, then untap them to cover both lanes. Using Footwork to increase turn-one damage leaves an otherwise lethal reply open. | [Black, Tricks][black-tricks] |
| `make_the_ally_fly_before_blocks` | 1 | **TLA** · Yip Yip!; Water Tribe Rallier; Earth Kingdom Soldier; Walltop Sentries; Cat-Gator | Give flying to the correct Ally before the declaration to overload the sole reach blocker. Applying pump after a ground block cannot undo that block. | [Black, Tricks][black-tricks] |
| `leave_two_for_the_double_hit` | 1 | **TLA** · Twin Blades; Ty Lee, Artful Acrobat; Glider Kids; Earth Kingdom Soldier | Wait until the blocker actually assigned to the other lane is known, then flash in double strike on the connecting creature. Casting before blocks lets villain put that creature in front of enough toughness. | [Black, Tricks][black-tricks] |
| `hexproof_in_response_to_a_tap` | 3 | **TLA** · Octopus Form; North Pole Patrol; Rabaroo Troop; Fire Nation Raider | Force Patrol to spend its activation, then invalidate the target and keep the winning flyer free. Casting before their activation lets villain tap a second relevant body or use a different timing window. | [Black, Positioning][black-positioning] |
| `get_reach_before_declarations` | 3 | **TLA** · Pillar Launch; Earth Kingdom Soldier; Rabaroo Troop; Glider Kids; Fire Nation Raider | Wait for attackers, then untap and grant reach to the correct blocker before the declaration boundary. Waiting for blocks loses to the otherwise unblockable aerial damage. | [Black, Tricks][black-tricks] |
| `pay_waterbend_without_losing_a_block` | 3 | **TLA** · Flexible Waterbender; North Pole Patrol; Walltop Sentries; Glider Kids; Fire Nation Raider | Tap the ground attacker with Patrol while retaining reach for the flyer. Paying with Sentries to save a land loses to the other lane. | [Chapin, Shortcuts][chapin-shortcuts] |
| `grant_first_strike_after_double_block` | 1 | **TLA** · Enter the Avatar State; Sokka, Lateral Strategist; Fire Nation Raider; Earth Kingdom Soldier; Lightning Bolt | Determine whether both blockers can die across damage steps, then add first strike and burn before regular damage so the vigilant attacker survives for conversion. Pre-commit the trick and give villain a block that leaves them outside burn range. | [Black, Tricks][black-tricks] |
| `pump_through_the_attackers_death` | 1 | **TLA** · Cunning Maneuver; Badgermole; Earth Rumble Wrestlers; Walltop Sentries; Glider Kids | Wait for the split block before pumping the actual trample attacker. Pumping the bait lets villain spend its deathtoucher on the other lane and deny the lethal spillover. | [Black, Tricks][black-tricks] |
| `trade_the_minimum_to_razor_rings` | 3 | **TLA** · Razor Rings; Callous Inspector; Fire Nation Raider; Earth Kingdom Soldier; Glider Kids | Choose the small attacker when excess damage is necessary to survive and use the normal blocker on the big creature. Targeting the biggest body yields no surplus life and loses to the rest. | [Black, Tricks][black-tricks] |
| `tap_a_blocker_and_still_keep_threats` | 1 | **TLA** · Crashing Wave; Earth Kingdom Protectors; Earth Kingdom Soldier; Fire Nation Raider; Glider Kids | Use expendable material for waterbend and stun the defense that matters, with eligible attackers left untapped. Tap the best attacker to pay and the favorable remaining block keeps villain alive. | [Black, Tricks][black-tricks] |
| `double_power_after_double_strike` | 1 | **TLA** · Twin Blades; Water Tribe Rallier; Walltop Sentries; Saber-Tooth Moose-Lion<br>**New** · Berserk | Give double strike to the right trampler and double its fully boosted power before first-strike damage. Waiting until after that damage leaves too little in the second step. | [Black, Tricks][black-tricks] |
| `end_the_race_with_prevention_and_burn` | 3 | **TLA** · Lightning Bolt; Cat-Gator; Fire Nation Raider<br>**Existing** · Shivan Dragon<br>**New** · Deflecting Palm | Wait for the dangerous damage source, prevent and reflect its damage, then use Bolt to close if needed. Selecting the smaller source lets the dragon strike for lethal. | [Black, Tricks][black-tricks] |
| `attach_before_the_shock_window` | 1 | **TLA** · North Pole Patrol; Lightning Bolt<br>**Existing** · Swiftfoot Boots; Giant Growth; Monastery Swiftspear | Force the equip or buff to survive the visible tap window, then use the resulting haste and prowess to close. Spending the growth on the wrong body makes a single tap sufficient. | [Chapin, Shortcuts][chapin-shortcuts] |
| `save_the_small_attacker_with_split_second` | 1 | **TLA** · Earth Kingdom Protectors; White Lotus Reinforcements; Lightning Bolt<br>**Existing** · Monastery Swiftspear<br>**New** · Sudden Death | Shrink the key blocker past zero without exposing the removal to Protectors' activation. Killing an irrelevant blocker opens a line for the indestructible Ally to soak lethal. | [Chapin, Shortcuts][chapin-shortcuts] |

## holding_up

The admitted holding-up positions include Razor Rings against an animated
Treetop Village, Fleeting Flight to preserve the winning blocker, and Swords
to Plowshares in response to firebreathing. All three show the turn-two
attack on the reference line.
[Razor Rings](positions/holding_up/keep_rings_for_the_manland.json),
[Fleeting Flight](positions/holding_up/reserve_the_flight_for_villain.json),
[Swords to Plowshares](positions/holding_up/keep_swords_for_firebreathing.json).

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `save_the_attack_trigger_answer` | 3 | **TLA** · Lightning Bolt; Vindictive Warden; Fire Nation Raider; Earth Kingdom Soldier; Rabaroo Troop | Keep removal available so the Warden cannot profit from firebending or its repeatable burn after declaring attackers. Tapping out for the Raider lets villain put the lethal activation on the stack. | [Black, Positioning][black-positioning] |
| `hold_the_waterbend_helpers` | 3 | **TLA** · North Pole Patrol; Walltop Sentries; Fire Nation Warship; Fire Nation Raider; Glider Kids | Reserve a waterbend helper through the turn-one attack so Patrol can cover the Raider before combat and Warship can still answer air. Taking extra damage now by tapping the helper as an attacker wins the first clock and loses the game. | [Black, Positioning][black-positioning] |
| `make_the_bolt_wait_for_the_pump` | 3 | **TLA** · Lightning Bolt; Canyon Crawler; Flexible Waterbender; Earth Kingdom Soldier; Rabaroo Troop | Keep red open until Waterbender resolves its switch to 5/2, then burn it before combat damage. Bolting the ground escort gives villain the unanswerable 5/2 attack. | [Chapin, Shortcuts][chapin-shortcuts] |
| `keep_flash_for_the_manland` | 3 | **TLA** · Aang's Iceberg; Treetop Village; Rabaroo Troop; Water Tribe Rallier; Razor Rings | Keep white mana and exile the animated Village or answer the attack at the last legal window. Spend the mana developing another body and villain gains lethal trample after untap. | [Chapin, Shortcuts][chapin-shortcuts] |
| `save_a_blocker_from_combat_burn` | 3 | **TLA** · Octopus Form; Combustion Man; First-Time Flyer; Fire Nation Raider; Earth Kingdom Soldier | Leave mana open to protect the blocker named by Combustion Man's forced choice. Tapping out for the Soldier leaves destruction or damage enough to end the game. | [Chapin, Shortcuts][chapin-shortcuts] |
| `threaten_to_remove_the_equipped_body` | 3 | **TLA** · Deadly Precision; Trusty Boomerang; Earth Kingdom Soldier; Cat-Owl; Glider Kids | Preserve the instant and its sacrifice material against the creature that can tap your only blocker. Tapping out or giving up the sacrifice body lets villain's equipment plus attack win. | [Black, Positioning][black-positioning] |
| `keep_the_protection_sacrifice` | 3 | **TLA** · Earth Kingdom Protectors; White Lotus Reinforcements; Combustion Man; Fire Nation Raider; Rabaroo Troop | Do not commit Protectors to the resource or attack that lets villain kill the winning Ally. Keep its sacrifice available through the opponent's end step or combat and win with the conserved lord. | [Chapin, Shortcuts][chapin-shortcuts] |
| `leave_red_after_the_attack` | 3 | **TLA** · Firebending Student; Lightning Bolt; Treetop Freedom Fighters; Rabaroo Troop; Vengeful Villagers | Spend firebending mana on a legal combat action and keep an actual red source for the opponent turn. Relying on red that expires after combat lets the visible crackback resolve. | [Black, Positioning][black-positioning] |
| `hold_a_flash_reach_substitute` | 3 | **TLA** · Aang, Swift Savior; Glider Kids; Fire Nation Raider; Invasion Tactics | Keep blue and white for a flash body once villain attacks with both lanes. Spending the budget on a sorcery-speed pump makes hero short a flying block. | [Black, Positioning][black-positioning] |
| `leave_the_food_crack_available` | 3 | **TLA** · Unlucky Cabbage Merchant; Fire Nation Raider; Vindictive Warden; Rabaroo Troop | Preserve two mana for the one life-gain window before Warden damage becomes lethal. The obvious development spell consumes the budget and lets villain hold their activation until hero cannot respond. | [Black, Positioning][black-positioning] |
| `do_not_tap_the_maze` | 3 | **Existing** · Serra Angel; Shivan Dragon; Llanowar Elves; Rishadan Port<br>**New** · Maze of Ith | Use other mana for the present turn and keep Maze usable against the dragon, accounting for an opposing Port and Maze's attack-only timing. Using Maze on the wrong attacker or giving up the window loses to dragon damage. | [Chapin, Shortcuts][chapin-shortcuts] |
| `leave_protection_open_against_the_ability` | 3 | **TLA** · Earth Kingdom Soldier; Treetop Freedom Fighters<br>**Existing** · Serra Angel; Goblin Bombardment<br>**New** · Mother of Runes | Keep Mother untapped so the opponent can't pick off the single necessary blocker through the sacrifice outlet. Attacking with Mother hands them removal before the turn-two swing. | [Chapin, Shortcuts][chapin-shortcuts] |
| `reserve_the_fog_for_villain` | 3 | **TLA** · Fire Nation Raider; Rough Rhino Cavalry; Lightning Bolt<br>**Existing** · Rancor<br>**New** · Fog | Build a lethal third turn without spending the green source needed on turn two. Tap out improving the first attack and the visible trample creature wins the race. | [Black, Positioning][black-positioning] |
| `turn_off_the_pinger_before_it_can_act` | 3 | **TLA** · First-Time Flyer; Earth Kingdom Soldier; Glider Kids<br>**Existing** · Goblin Bombardment<br>**New** · Sudden Shock | Keep split second available for a small creature supplying the last burn, in a window where villain has committed the other damage. Spending it earlier on a blocker leaves the last sacrifice live. | [Chapin, Shortcuts][chapin-shortcuts] |

## threat_assessment

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `kill_the_supporting_four_power` | 3 | **TLA** · Bumi Bash; Tiger-Dillo; Fire Nation Raider; Glider Kids; Rabaroo Troop | Remove the supporting four-power creature so the Dillo can neither attack nor block, then win the aerial race. Killing Dillo directly leaves the supporting creature's lethal attack intact. | [Chapin, Shortcuts][chapin-shortcuts] |
| `know_which_land_is_a_threat` | 3 | **TLA** · Bumi Bash; Treetop Village; Water Tribe Rallier; Earth Kingdom Soldier; Great Divide Guide | Choose removal for the Village even while it is a land and preserve enough blocking for the visible creature. Destroying a creature by rate leaves an animated trample kill. | [Chapin, Shortcuts][chapin-shortcuts] |
| `remove_the_lord_before_damage` | 3 | **TLA** · Lightning Bolt; White Lotus Reinforcements; Earth Kingdom Protectors; Fire Nation Raider; Rabaroo Troop | Take out the anthem before it raises the full attack above lethal, accounting for Protectors' sacrifice timing. Bolting the largest individual creature first leaves a lethal boosted attack. | [Chapin, Shortcuts][chapin-shortcuts] |
| `lock_the_sacrifice_outlet` | 3 | **TLA** · Honest Work; Earth Kingdom Protectors; White Lotus Reinforcements; Treetop Freedom Fighters; Lightning Bolt | Strip the protection activation before spending damage on the lethal lord. Pointing the Aura at the obvious attacker leaves the outlet free to protect the other key body. | [Chapin, Shortcuts][chapin-shortcuts] |
| `answer_the_next_trigger` | 3 | **TLA** · Zuko's Exile; Warstorm Surge; Cruel Administrator; Fire Nation Raider; Glider Kids | Remove the enchantment before the Administrator creates an attacking creature and a lethal ETB trigger. Exiling an existing token or the largest unrelated attacker leaves that trigger live. | [Chapin, Shortcuts][chapin-shortcuts] |
| `remove_the_live_ascension` | 3 | **TLA** · Zuko's Exile; Bloodchief Ascension; Fevered Visions; Lightning Bolt; Walltop Sentries; Rabaroo Troop | Exile the active Ascension before the removal spell needed for the aerial kill goes to the hero graveyard. Dismantling the apparent Visions clock first lets Ascension drain hero out even with a small hand. | [Chapin, Shortcuts][chapin-shortcuts] |
| `remove_the_token_producer` | 3 | **TLA** · Sold Out; Cruel Administrator; Suki, Courageous Rescuer; Fire Nation Raider; Rabaroo Troop | Exile the attacker that brings an extra body into combat before declaration. Removing the aristocrat-style support first leaves one more attacker than hero can block. | [Chapin, Shortcuts][chapin-shortcuts] |
| `leave_the_counter_carrier_alive` | 1 | **TLA** · Heartless Act; Badgermole; Earth Rumble Wrestlers; Walltop Sentries; Earth Kingdom Soldier | Strip counters from the key defender to switch off trample or bring it within burn range, then push the exact combat damage. Spending the destroy mode on the available small blocker leaves the lethal counterattack up. | [Chapin, Shortcuts][chapin-shortcuts] |
| `choose_the_tax_you_can_pay` | 1 | **TLA** · Lightning Bolt; Dragonfly Swarm; The Unagi of Kyoshi Island; First-Time Flyer; Ty Lee, Artful Acrobat | Use burn on the legally affordable reach or flying blocker, with a prelude giving the Swarm power and enough damage already marked. Targeting the bigger ward creature makes the red budget fail and preserves both blocks. | [Chapin, Shortcuts][chapin-shortcuts] |
| `leave_the_die_trigger_on_board` | 3 | **TLA** · Path to Redemption; Callous Inspector; Vengeful Villagers; Walltop Sentries; Glider Kids | Turn off the menace clock without granting the opponent the Inspector's death trigger and Clue in a board where the best second-turn attack otherwise wins. Removing the wrong threat leaves the menace attack lethal. | [Chapin, Shortcuts][chapin-shortcuts] |
| `deny_the_gun_its_reload` | 3 | **TLA** · Lightning Bolt<br>**Existing** · Disenchant; Serra Angel; Monastery Swiftspear; Goblin Sharpshooter; Goblin Bombardment | Count which permanent turns one death into multiple damage pings and answer it at the first safe priority. Shooting the expendable death alone reloads the gun and kills hero. | [Chapin, Shortcuts][chapin-shortcuts] |
| `kill_the_goblin_before_the_cost` | 3 | **TLA** · Lightning Bolt<br>**Existing** · Krenko, Mob Boss; Disenchant; Serra Angel; Goblin Bombardment | Remove the enchantment before Krenko produces enough sacrifice damage or shut off Krenko before the activation window. Spending the first answer on a small Goblin leaves the engine lethal. | [Chapin, Shortcuts][chapin-shortcuts] |
| `do_not_kill_the_payload` | 3 | **Existing** · Pacifism; Disenchant; Serra Angel; Goblin Bombardment<br>**New** · Greater Gargadon | Identify which of two sacrifice outlets actually puts villain over the damage threshold. A Pacifism that leaves the permanent available as sacrifice material keeps the lethal line open. | [Chapin, Shortcuts][chapin-shortcuts] |
| `life_is_not_free_on_removal` | 3 | **TLA** · Lightning Bolt<br>**Existing** · Serra Angel; Shivan Dragon; Monastery Swiftspear; Swords to Plowshares | Exile the low-power enabler whose missing attack buys time and leaves villain in Bolt range. Exiling the biggest creature gifts enough life to make the planned third-turn kill fail. | [Flores][flores] |

## sequencing

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `let_the_lesson_resolve_before_crew` | 1 | **TLA** · Combustion Technique; First-Time Flyer; Fire Nation Warship; Earth Kingdom Soldier; Glider Kids | Resolve the Lesson so the Flyer reaches two power, then crew the Warship with the Flyer and attack with both remaining threats. Crewing for two with Soldier before resolution leaves only one credible attack. | [Chapin, Sequencing][chapin-sequencing] |
| `build_power_before_the_mana_trigger` | 1 | **TLA** · Firebending Student; Lightning Bolt; Cunning Maneuver; Vindictive Warden; Walltop Sentries | Cast a cheap noncreature spell before declaring Student so its firebending makes the extra red for lethal. Waiting for blocks to start growing it misses the combat-mana breakpoint. | [Chapin, Sequencing][chapin-sequencing] |
| `untap_the_mana_rock_with_cat_owl` | 1 | **TLA** · Cat-Owl; Bender's Waterskin; Enter the Avatar State; Lightning Bolt; Earth Rumble Wrestlers | Spend the rock once before the untap trigger, then choose it and pay for the second complementary spell during combat. Targeting a creature or not tapping the rock first leaves a payment short. | [Chapin, Sequencing][chapin-sequencing] |
| `make_the_body_then_the_anthem` | 1 | **TLA** · Invasion Tactics; Treetop Freedom Fighters; Suki, Courageous Rescuer; Earth Kingdom Soldier; Walltop Sentries | Create the hasty attacker and any attackable bodies before the temporary team pump resolves. Reverse the order and the new attacker misses two power into the best block. | [Chapin, Sequencing][chapin-sequencing] |
| `mark_the_inspector_before_the_sweep` | 1 | **TLA** · Fatal Fissure; Iroh's Demonstration; Callous Inspector; Earth Rumble Wrestlers; Walltop Sentries | Mark the exact creature first, then make it die to earthbend a haste land and force enough trample damage. Sweeping first loses the delayed trigger's only useful target. | [Rosewater, Banned][rosewater-banned] |
| `make_the_land_before_the_soldier` | 1 | **TLA** · Haru, Hidden Talent; Earth Kingdom Protectors; Earth Kingdom Soldier; Earth Rumble Wrestlers; Glider Kids | Cast Protectors first so Haru animates a land that already exists when Soldier's ETB targets are chosen. Casting Soldier first forces the counters onto other bodies and leaves the haste land one short. | [Rosewater, Banned][rosewater-banned] |
| `attack_before_the_raid_spell` | 3 | **TLA** · Cruel Administrator; Glider Kids; Fire Nation Raider; Earth Kingdom Soldier; Rabaroo Troop | Attack with the expendable flyer, then deploy the Administrator with raid's counter and enough toughness to survive turn two. Casting first gives villain a trade it needs for the win. | [Chapin, Sequencing][chapin-sequencing] |
| `lesson_then_the_rite` | 1 | **TLA** · Jeong Jeong, the Deserter; Iroh's Demonstration; Water Tribe Rallier; Walltop Sentries; Glider Kids | Pay the exhaust before casting the Lesson so the copied effect can clear the second blocker. Spending red on the first Lesson with exhaust still unused leaves no second cast. | [Rosewater, Banned][rosewater-banned] |
| `remove_the_defender_after_its_tap_trigger` | 1 | **TLA** · Vengeful Villagers; Earth Rumble Wrestlers; Lightning Bolt; Walltop Sentries; Glider Kids | Let the attack trigger deal with whichever blocker it can handle and spend Bolt on the remaining blocking route. Bolt first and the remaining targeted-permanent choice or protection window denies the second removal. | [Chapin, Sequencing][chapin-sequencing] |
| `play_the_haste_lord_before_the_ally` | 1 | **TLA** · Wartime Protestors; Haru, Hidden Talent; Earth Kingdom Soldier; Earth Rumble Wrestlers; Cunning Maneuver | Resolve the Protestors before Soldier so the Ally gets haste and a counter as Haru readies a land attacker. Casting Soldier first leaves its attack unavailable even after the Protestors join it. | [Chapin, Sequencing][chapin-sequencing] |
| `use_the_tapped_creature_to_gain_life` | 1 | **TLA** · Compassionate Healer; Fire Nation Warship; Tarnished Citadel; Enter the Avatar State; Walltop Sentries | Crew the Warship with Healer and resolve the life gain before tapping Citadel for the missing color. Tapping Citadel immediately at three life loses the game, and crewing with another body leaves the white trick uncastable. | [Rosewater, Puzzling][rosewater-puzzling] |
| `play_the_land_after_the_first_burn` | 1 | **TLA** · Valakut, the Molten Pinnacle; Rabaroo Troop; Earth Kingdom Protectors; Earth Kingdom Soldier; Lightning Bolt | Threaten the vigilant Ally with Bolt so Protectors must spend its sacrifice ability. Drop the Mountain only after the protection window is dealt with, choosing a Valakut target based on the resulting board. Using the land trigger on a protected Ally wastes damage needed to convert. | [Chapin, Sequencing][chapin-sequencing] |
| `build_the_engine_before_spending_the_bodies` | 1 | **TLA** · Treetop Freedom Fighters<br>**Existing** · Krenko, Mob Boss; Impact Tremors; Monastery Swiftspear; Goblin Bombardment | Deploy the damage engine before creating tokens, then let all enter triggers resolve before sacrificing. Cashing in an attacker before counting the Goblins leaves too few tokens and too little reach. | [Rosewater, Banned][rosewater-banned] |
| `take_the_second_combat_before_the_cleanup` | 1 | **Existing** · Serra Angel; Monastery Swiftspear; Shivan Dragon; Fling<br>**New** · Relentless Assault | Attack once and retain the full team for the additional combat before throwing the exact-power attacker. Flinging before the second combat leaves too few damage sources when the dragon blocks. | [Possibility Storm][possibility-storm] |

## mana

[Save Unrestricted Red for Bolt](positions/mana/save_unrestricted_red_for_bolt.json)
uses White Lotus Hideout's Lesson mana and keeps the Mountain for Lightning
Bolt. [Waterbend with the Clue](positions/mana/waterbend_with_the_clue_not_the_attacker.json)
uses an artifact and a summoning-sick creature to preserve both attackers.

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `save_the_only_white_source` | 1 | **TLA** · Bender's Waterskin; Great Divide Guide; Enter the Avatar State; Rocky Rebuke; Glider Kids; Walltop Sentries | Reserve the flexible source for white while paying green and generic for the removal. Spending it on the generic payment strands the flying or first-strike trick that opens the remaining block. | [Chapin, Sequencing][chapin-sequencing] |
| `firebending_cannot_pay_for_the_next_main` | 1 | **TLA** · Vindictive Warden; Fire Sages; Lightning Bolt; Fire Nation Palace; Walltop Sentries | Use combat red for the Warden's activation and keep a real land ready for the other damage window. Passing out of combat with red floating runs short. | [Possibility Storm][possibility-storm] |
| `waterbend_with_the_clue_not_the_attacker` | 1 | **TLA** · Katara, Water Tribe's Hope; Forecasting Fortune Teller; Earth Kingdom Soldier; Glider Kids; Walltop Sentries | Generate a Clue through the prelude and tap it toward the pump instead of tapping the attack body needed for exact lethal. Paying the entire cost with creatures loses a lane. | [Possibility Storm][possibility-storm] |
| `lesson_color_cannot_pay_for_a_ward` | 1 | **TLA** · White Lotus Hideout; Combustion Technique; Dragonfly Swarm; Rabaroo Troop; Walltop Sentries | Use Hideout's restricted output to cast the Lesson and preserve an unrestricted source for the ward or second spell. Pay from the unrestricted source first and the ward denies the kill. | [Chapin, Sequencing][chapin-sequencing] |
| `fix_with_the_guide_keep_the_attacker` | 1 | **TLA** · Great Divide Guide; Dai Li Agents; Yip Yip!; Lightning Bolt; Walltop Sentries | Tap a land for the nonnative color via the Guide, so the Ally with the necessary attack trigger stays untapped. Taking a shortcut through the Ally costs the exact drain. | [Chapin, Sequencing][chapin-sequencing] |
| `pay_the_five_life_or_the_two_mana` | 1 | **TLA** · Redirect Lightning; Lightning Strike; Lightning Bolt; Fire Nation Raider; Glider Kids | At five life, pay the additional two mana to redirect hero's own Strike when its first target is no longer useful, and retain red for the last spell. Paying five life is immediately fatal. | [Possibility Storm][possibility-storm] |
| `tap_the_animated_land_before_combat` | 1 | **TLA** · Badgermole Cub; Earth Rumble Wrestlers; Ba Sing Se; The Last Agni Kai; Lightning Bolt; Glider Kids | Use a pre-animated land for the extra green Badgermole Cub grants, leaving the other attacker untapped and real red for burn. Tapping a regular land for the first payment leaves the fight-to-burn line short. | [Possibility Storm][possibility-storm] |
| `use_the_rock_before_its_extra_untap` | 3 | **TLA** · Bender's Waterskin; North Pole Patrol; Aang's Iceberg; Rabaroo Troop; Fire Nation Raider | Use the rock on hero turn before its additional untap refreshes white for Iceberg. Saving all uses for villain turn wastes a mana that should have built turn-three lethal. | [Chapin, Sequencing][chapin-sequencing] |
| `use_the_sunbaked_source_exactly_once` | 1 | **TLA** · Sunbaked Canyon; Barrels of Blasting Jelly; Lightning Bolt; Enter the Avatar State; Rabaroo Troop; Walltop Sentries; Tarnished Citadel | Plan one painful tap and one fixed-color conversion, staying alive while hitting the exact color for both spells. The extra mana from a second painful source kills hero or ties the game. | [Possibility Storm][possibility-storm] |
| `grow_the_elfs_output_before_tapping` | 1 | **TLA** · Raucous Audience; Cunning Maneuver; The Last Agni Kai; Fire Nation Raider; Lightning Bolt; Walltop Sentries | Raise a creature to four power before tapping the Audience and use the second green to enable an exact follow-up. Tap first and the excess red needed to close never materializes. | [Chapin, Sequencing][chapin-sequencing] |
| `spend_black_before_the_red_spell` | 1 | **TLA** · Lightning Bolt; Walltop Sentries<br>**Existing** · Serra Angel; Monastery Swiftspear; Dark Ritual; Fling | Turn the unique black into generic payment while reserving red for both lethal spells. Spending red on the first generic slot strands the second cast. | [Possibility Storm][possibility-storm] |
| `manufacture_the_second_red` | 1 | **TLA** · Lightning Bolt<br>**Existing** · Serra Angel; Shivan Dragon; Monastery Swiftspear; Seething Song<br>**New** · Pyroblast | Protect the exact red budget from a public blue permanent or split burn across several legal targets. Pointing the color-specific spell at the wrong threat consumes a red and fails to remove a blocker. | [Possibility Storm][possibility-storm] |
| `last_land_for_the_finisher` | 1 | **TLA** · Lightning Bolt<br>**Existing** · Shivan Dragon; Dark Ritual; Fling<br>**New** · Lake of the Dead | Sacrifice a tapped Swamp for Lake's entry, then tap a remaining Swamp for Ritual before sacrificing it to activate the Lake. Spending that Swamp while it is still untapped loses a black needed in the exact pump-and-sacrifice budget. | [Possibility Storm][possibility-storm] |
| `use_the_extra_mana_in_one_step` | 1 | **TLA** · Great Divide Guide; Lightning Bolt; Fire Nation Raider<br>**Existing** · Shivan Dragon<br>**New** · High Tide; Candelabra of Tawnos | Make Islands produce more, untap them, and spend the resulting generic blue without walking past the phase boundary. Untapping before Tide misses the amount required to clear the blocker and finish. | [Possibility Storm][possibility-storm] |

## stack

[Pick the Lethal Trigger](positions/stack/pick_the_lethal_trigger.json)
puts Warstorm Surge and Goblin Sharpshooter on the stack together. Stifle
has two legal targets, and the Sharpshooter's single point is survivable.

| Candidate | Win by turn | Cards by scope | Proposed win and trap | Source |
| --- | ---: | --- | --- | --- |
| `redirect_the_one_relevant_target` | 1 | **TLA** · Redirect Lightning; Combustion Man; Earth Kingdom Soldier; Glider Kids; Walltop Sentries | After the attack trigger's target is chosen, redirect it to a villain permanent where either allowed outcome opens lethal. Redirecting to a minor creature leaves villain a way to retain both blocks. | [Chapin, Shortcuts][chapin-shortcuts] |
| `force_the_untap_to_resolve_first` | 3 | **TLA** · North Pole Patrol; Combustion Man; Fire Nation Raider; Octopus Form; Earth Kingdom Soldier | Keep the intended lethal attacker untapped by waiting for the first targeted ability, then order the untap and hexproof around it. Letting the ability resolve before protecting the source gives villain time to use its alternate target. | [Chapin, Shortcuts][chapin-shortcuts] |
| `save_the_soldier_before_the_sacrifice` | 3 | **TLA** · Airbender's Reversal; Earth Kingdom Protectors; White Lotus Reinforcements; Combustion Man; Rabaroo Troop | Choose whether to exile the named Ally or sacrifice the protector, ordering those actions around the destruction trigger. Saving the wrong piece lets the next visible attack kill before the recast can help. | [Chapin, Shortcuts][chapin-shortcuts] |
| `cast_burn_after_azula_attacks` | 1 | **TLA** · Fire Lord Azula; Lightning Bolt; Walltop Sentries; Glider Kids; First-Time Flyer | Use the spell copy for two different targets after Azula is attacking and keep a threat to supply the last combat damage. Casting main phase gives only one Bolt and leaves the reach blocker. | [Rosewater, Banned][rosewater-banned] |
| `deny_a_return_with_exile` | 3 | **TLA** · Sold Out; Warstorm Surge; Earth Village Ruffians; Beifong's Bounty Hunters; Fire Nation Raider; Glider Kids | When a pending Warstorm Surge trigger threatens to kill the opponent's Ruffians, exile them first so neither earthbend trigger can animate a lethal land. Removing the other creature with Sold Out lets the death occur and the immediate ground counterattack wins. | [Rosewater, Puzzling][rosewater-puzzling] |
| `leave_the_ward_unpaid_to_keep_attackers` | 1 | **TLA** · The Unagi of Kyoshi Island; Lightning Bolt; Ty Lee, Artful Acrobat; Dragonfly Swarm; Fire Nation Raider | Use one spell to grow Ty Lee and decline the ward payment if it would tap the required second attacker. Use Ty Lee's separate leave-it-unable-to-block trigger for the defense that matters. Paying the ward costs the attack damage. | [Chapin, Shortcuts][chapin-shortcuts] |
| `remove_the_anthem_in_response` | 3 | **TLA** · Zuko's Exile; White Lotus Reinforcements; Cruel Administrator; Walltop Sentries; Glider Kids | Answer the lord between the attack trigger and combat damage so a prepared block can trade into the added Soldier or the surviving Ally lane. Spending the spell before attacks lets villain hold back the key body and deny the next kill. | [Chapin, Shortcuts][chapin-shortcuts] |
| `copy_the_attack_ability_that_matters` | 1 | **TLA** · Firebender Ascension; Combustion Man; Walltop Sentries; Earth Kingdom Soldier; Glider Kids | Set quest counters so the attack trigger is copyable, then retarget the copy to the permanent that gives lethal under both pay-or-destroy choices. Copying against the same target leaves a second defense live. | [Rosewater, Banned][rosewater-banned] |
| `leave_the_tap_trigger_waiting` | 1 | **TLA** · Vengeful Villagers; Searing Blood; Callous Inspector; Walltop Sentries; Fire Nation Raider | In response to the tap trigger, mark the creature that a later fight or combat damage will kill, then let the opponent choose the legal block. Spending the spell on the first target risks consuming both damage and tap on a single body. | [Rosewater, Puzzling][rosewater-puzzling] |
| `bounce_the_target_of_an_attack_trigger` | 3 | **TLA** · Combustion Man; White Lotus Reinforcements; Earth Kingdom Soldier; Glider Kids<br>**Existing** · Unsummon | Return the key Ally in response to Combustion Man's targeted destruction trigger. Fizzling the ability avoids the forced choice of lethal damage or losing the Ally, which hero recasts for the winning swing. Bouncing after the trigger resolves comes too late. | [Chapin, Shortcuts][chapin-shortcuts] |
| `stop_the_trigger_not_its_source` | 3 | **TLA** · Warstorm Surge; Cruel Administrator; Fire Nation Raider<br>**Existing** · Serra Angel; Stifle | Counter the lethal Warstorm Surge trigger already on the stack and win the next swing. Removing the enchantment once the trigger is stacked leaves that damage live. | [Rosewater, Banned][rosewater-banned] |
| `interrupt_the_repeatable_activation` | 3 | **TLA** · Vindictive Warden; Fire Sages; Earth Kingdom Soldier; Glider Kids<br>**New** · Trickbind | Counter the Warden activation and shut off later nonmana activations from that Warden this turn. Spending Trickbind on Fire Sages' firebending trigger leaves the lethal Warden activation live. | [Rosewater, Banned][rosewater-banned] |
| `keep_priority_to_stop_a_second_sacrifice` | 1 | **TLA** · Earth Kingdom Protectors; Lightning Bolt<br>**Existing** · Monastery Swiftspear; Goblin Bombardment<br>**New** · Sudden Shock | Use split second to remove the small target before its nonmana sacrifice option is available, so hero's prowess and burn reach lethal. Opening with plain Bolt lets villain sacrifice the creature and redirect its value to face. | [Chapin, Shortcuts][chapin-shortcuts] |
| `respond_to_the_enabler_not_the_payload` | 1 | **Existing** · Serra Angel; Monastery Swiftspear; Goblin Bombardment; Goblin Sharpshooter<br>**New** · Sudden Death; Greater Gargadon | Use the split-second shrink on the Sharpshooter while one untap is pending, before it can extract further pings from the sacrifice chain. Passing for another untap gives villain a lethal ping even if the source then dies. | [Chapin, Shortcuts][chapin-shortcuts] |

## Missing cards in priority order

The 28 card-dependent candidates use 18 distinct missing cards.
Count each candidate once per required card. The sole dependency column counts
candidates this card completes on its own. Build first-printing definitions
and directed tests for candidates selected for the suite.

| Missing card and first set | Candidates enabled | Sole dependency |
| --- | ---: | ---: |
| [Berserk](https://scryfall.com/card/lea/185/berserk) · `lea` | 3 | 3 |
| [Fog](https://scryfall.com/card/lea/193/fog) · `lea` | 3 | 3 |
| [Maze of Ith](https://scryfall.com/card/drk/117/maze-of-ith) · `drk` | 3 | 3 |
| [Mother of Runes](https://scryfall.com/card/ulg/14/mother-of-runes) · `ulg` | 2 | 2 |
| [Reconnaissance](https://scryfall.com/card/exo/17/reconnaissance) · `exo` | 2 | 2 |
| [Relentless Assault](https://scryfall.com/card/vis/91/relentless-assault) · `vis` | 2 | 2 |
| [Sudden Shock](https://scryfall.com/card/tsp/179/sudden-shock) · `tsp` | 2 | 2 |
| [Greater Gargadon](https://scryfall.com/card/tsp/161/greater-gargadon) · `tsp` | 2 | 1 |
| [Sudden Death](https://scryfall.com/card/tsp/134/sudden-death) · `tsp` | 2 | 1 |
| [Deflecting Palm](https://scryfall.com/card/ktk/173/deflecting-palm) · `ktk` | 1 | 1 |
| [Dueling Grounds](https://scryfall.com/card/inv/245/dueling-grounds) · `inv` | 1 | 1 |
| [Lake of the Dead](https://scryfall.com/card/all/140/lake-of-the-dead) · `all` | 1 | 1 |
| [Master Warcraft](https://scryfall.com/card/rav/250/master-warcraft) · `rav` | 1 | 1 |
| [Price of Progress](https://scryfall.com/card/exo/95/price-of-progress) · `exo` | 1 | 1 |
| [Pyroblast](https://scryfall.com/card/ice/213/pyroblast) · `ice` | 1 | 1 |
| [Trickbind](https://scryfall.com/card/tsp/88/trickbind) · `tsp` | 1 | 1 |
| [Candelabra of Tawnos](https://scryfall.com/card/atq/43/candelabra-of-tawnos) · `atq` | 1 | 0 |
| [High Tide](https://scryfall.com/card/fem/18a/high-tide) · `fem` | 1 | 0 |

## Source reading

- Ari Lax separates profitable blocks from attacks forced by evasion and combat
  tempo. The combat rows ask how best blocks change when one defender serves
  two lanes or one attack forces a bad exchange. [Attacking and Blocking in Limited][lax]
- Mike Flores asks which side must accelerate the game. The race rows compare
  both clocks, then price a missed block, a turn of prevention, or a swing in
  life totals. [Who’s the Beatdown?][flores]
- Sam Black connects acting first with giving the opponent information and
  evaluates combat tricks by the roles they can serve. The holding and trick
  rows give villain a visible way to punish early commitment. [Positioning][black-positioning] · [Evaluating Combat Tricks in Limited][black-tricks]
- Patrick Chapin uses on-board protection in the `Next Level Magic` excerpt and
  compares sequencing options against possible replies in his land and spell
  article. The target rows make the less conspicuous permanent decisive and
  the sequencing rows force a choice about when a resource becomes usable.
  [Next Level Magic preview][chapin-shortcuts] · [How to Know What Play to Make and When][chapin-sequencing]
- Mark Rosewater's *Magic: The Puzzling* column puts hero at one life with
  a single turn against a stronger board. In the published solution to
  *Fourteen Down, to Go*, life gain pays for a self-damaging effect, and
  combining damage on a blocker opens the winning attack. The Agni Kai
  and Healer ideas borrow those two patterns. Rosewater's account of his
  recurring untap effects also informs the resource and stack rows.
  [The Duelist #2, pp. 69–71][rosewater-puzzling] · [My Early Magic Years, Part 1][rosewater-origins] · [Banned on the Run][rosewater-banned]
- Possibility Storm’s late-game puzzles suggest testing exact resources and
  retaining the opponent's strongest reply even when the board looks solved.
  [The Beat the Angels Angle][possibility-storm] · [Turning the Gravetide][possibility-storm-gravetide]

[lax]: https://articles.starcitygames.com/articles/attacking-and-blocking-in-limited/
[flores]: https://articles.starcitygames.com/articles/whos-the-beatdown/
[black-positioning]: https://articles.starcitygames.com/articles/positioning/
[black-tricks]: https://articles.starcitygames.com/articles/evaluating-combat-tricks-in-limited/
[chapin-shortcuts]: https://articles.starcitygames.com/articles/next-level-magic-preview-shortcuts-in-magic/
[chapin-sequencing]: https://articles.starcitygames.com/articles/how-to-know-what-play-to-make-and-when/
[rosewater-puzzling]: https://archive.org/details/DuelistMagazine2-Summer1994
[rosewater-origins]: https://magic.wizards.com/en/news/making-magic/my-early-magic-years-part-1
[rosewater-banned]: https://magic.wizards.com/en/news/making-magic/banned-run-2003-02-17
[rosewater-spirit]: https://magic.wizards.com/en/news/making-magic/thats-the-spirit-2004-10-11
[possibility-storm]: https://articles.starcitygames.com/articles/the-beat-the-angels-angle/
[possibility-storm-gravetide]: https://articles.starcitygames.com/articles/turning-the-gravetide/
