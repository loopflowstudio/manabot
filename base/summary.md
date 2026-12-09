# Stress States

Commit `229871abdfcf7692d0d82eac79b3e6ccfa9c8911`

293 states across 24 suites, 0 failed

Work counts are the cross-machine measure. Timing is in seconds per run and milliseconds per benchmark cell.

## Suites

| Suite | Passed | Wall s | Max ms (cell) | Work peaks |
| --- | ---: | ---: | --- | --- |
| core | 105/105 | 10.580 | 125.46 (way-grants[16]/priority/search) | calls=48926, states=34430, max_plan_calls=8282, boards=5826, trigger_sources=8956, coupled_forks=1503, plans=1326, simulations=552, cap_hits=552 |
| dft | 6/6 | 0.406 | 1.50 (dft-speed-board[16]/resolution-harrier/search) | boards=376, trigger_sources=226, plans=53, simulations=76, cap_hits=76 |
| dft_second | 8/8 | 0.901 | 13.88 (dft-redshift-exhaust[16]/priority/search) | calls=871, states=659, max_plan_calls=8, boards=801, trigger_sources=2217, plans=390, simulations=68, cap_hits=68 |
| ecl | 5/5 | 0.437 | 5.01 (blight-behold-costs[16]/blight/search) | boards=455, trigger_sources=42, plans=142, simulations=132, cap_hits=132 |
| ecl_2 | 5/5 | 0.431 | 12.30 (convoke-tap-statics[16]/payment/search) | calls=2027, states=1276, max_plan_calls=21, boards=319, trigger_sources=384, plans=220, simulations=88, cap_hits=88 |
| eoe | 7/7 | 0.702 | 9.14 (eoe-targets[16]/continuation/search) | calls=13, states=12, max_plan_calls=6, boards=694, trigger_sources=1073, plans=217, simulations=84, cap_hits=84 |
| fin | 9/9 | 0.671 | 6.80 (opera-love-song-exile-grants-and-end-steps[16]/postcombat-grants/search) | calls=338, states=206, max_plan_calls=40, boards=1409, trigger_sources=2880, plans=196, simulations=80, cap_hits=80 |
| fin_casting | 11/11 | 3.413 | 54.32 (fca-mana[16]/priority/search) | calls=4395, states=2737, max_plan_calls=40, boards=1608, trigger_sources=128, coupled_forks=6857, plans=229, simulations=320, cap_hits=320 |
| fin_equipment | 10/10 | 0.779 | 13.51 (ultima-blight-lands[16]/blight-target/search) | calls=222, states=144, max_plan_calls=26, boards=1038, trigger_sources=2176, plans=135, simulations=76, cap_hits=76 |
| fin_faces | 10/10 | 0.801 | 13.62 (firion-equipment-copies[16]/equip-pricing/search) | boards=785, trigger_sources=4032, plans=127, simulations=76, cap_hits=76 |
| fin_history | 7/7 | 0.520 | 7.18 (fin-live-count-statics[16]/priority/search) | calls=1567, states=451, max_plan_calls=16, boards=728, trigger_sources=515, plans=280, simulations=144, cap_hits=144 |
| hob | 19/19 | 1.674 | 15.92 (orcrist-treasures[16]/choose-advisor/search) | calls=273, states=11, max_plan_calls=4, boards=3316, trigger_sources=3742, plans=244, simulations=244, cap_hits=244 |
| hob_history | 6/6 | 0.689 | 29.28 (bolgs-company-goblin-payment[16]/priority/search) | calls=425, states=425, max_plan_calls=1, boards=848, trigger_sources=3160, coupled_forks=3040, plans=125, simulations=76, cap_hits=76 |
| msh | 6/6 | 0.447 | 3.86 (adaptoid-counters[16]/attack-target/search) | calls=789, states=446, max_plan_calls=12, boards=648, trigger_sources=1504, plans=483, simulations=128, cap_hits=128 |
| msh_batch | 6/6 | 0.679 | 16.83 (baxter-building-combo[4]/colors/search) | calls=2861, states=2275, max_plan_calls=25, boards=1792, trigger_sources=862, plans=273, simulations=280, cap_hits=280 |
| msh_connive | 7/7 | 0.637 | 7.59 (mind-stone-blink[16]/second-blink-target/search) | calls=1715, states=999, max_plan_calls=17, boards=975, trigger_sources=904, plans=410, simulations=72, cap_hits=72 |
| msh_final | 10/10 | 0.974 | 20.60 (marvel-armor-grants[16]/priority/search) | boards=1150, trigger_sources=678, plans=825, simulations=184, cap_hits=183 |
| msh_history | 9/9 | 0.769 | 3.83 (photon-barrage-targets[16]/retarget-6/search) | boards=1614, trigger_sources=348, plans=66, simulations=64, cap_hits=64 |
| sos | 6/6 | 0.403 | 4.08 (infusion-life-history[16]/resolution/search) | calls=2419, states=1916, max_plan_calls=30, boards=1385, trigger_sources=352, plans=216, simulations=100, cap_hits=100 |
| spg | 5/5 | 0.356 | 3.75 (mind-twist-necro[16]/x/search) | boards=2584, trigger_sources=1888, plans=114, simulations=72, cap_hits=72 |
| spm | 4/4 | 0.238 | 1.84 (electro-unspent-mana[16]/choose-x/search) | boards=731, trigger_sources=36, plans=76, simulations=72, cap_hits=72 |
| spm_final | 6/6 | 0.529 | 13.31 (superior-black-cat[16]/graveyard-copy/search) | calls=13675, states=10059, max_plan_calls=69, boards=2248, trigger_sources=52, plans=1084, simulations=132, cap_hits=132 |
| tmt | 9/9 | 0.698 | 21.37 (tmt-improvised-arsenal-copies[16]/priority/search) | boards=1615, trigger_sources=174, plans=398, simulations=140, cap_hits=140 |
| vow | 17/17 | 1.267 | 22.10 (syncopate-payment[16]/announce-x/search) | boards=1053, trigger_sources=3008, plans=351, simulations=196, cap_hits=196 |

## States

| Suite | State | Result | Wall s | Max ms (cell) | Work peaks | Instructions retired |
| --- | --- | --- | ---: | --- | --- | ---: |
| core | web-slinging-payment | ok | 0.065 | 0.79 (web-slinging-payment[16]/cast-choice/search) | boards=144, coupled_forks=116, plans=12, simulations=8, cap_hits=8 | 706065640 |
| core | mayhem-graveyard | ok | 0.040 | 0.57 (mayhem-graveyard[16]/priority/search) | boards=188, plans=6, simulations=8, cap_hits=8 | 419293570 |
| core | skyward-modified | ok | 0.062 | 2.19 (skyward-modified[16]/cast-choice/search) | boards=512, trigger_sources=1024, plans=72, simulations=72, cap_hits=72 | 642069299 |
| hob | hone-equipment | ok | 0.050 | 0.53 (hone-equipment[16]/priority/search) | boards=51, trigger_sources=8, plans=6, simulations=8, cap_hits=8 | 429931679 |
| hob | inside-information | ok | 0.065 | 1.75 (inside-information[16]/grants/search) | calls=273, max_plan_calls=3, boards=384, plans=108, simulations=56, cap_hits=30 | 526977103 |
| hob | burglars-plot | ok | 0.077 | 1.45 (burglars-plot[16]/first-target/search) | boards=253, trigger_sources=174, plans=53, simulations=28, cap_hits=28 | 714104984 |
| hob | staff-prowess | ok | 0.050 | 1.04 (staff-prowess[4]/order/search) | boards=328, trigger_sources=36, plans=11, simulations=64, cap_hits=64 | 494880826 |
| hob | thorin-equipment | ok | 0.108 | 1.99 (thorin-equipment[16]/first-equipment/search) | boards=45, trigger_sources=8, plans=6, simulations=68, cap_hits=68 | 703265526 |
| hob | thranduil-elves | ok | 0.124 | 6.28 (thranduil-elves[16]/after-exile/search) | calls=6, states=3, max_plan_calls=2, boards=512, trigger_sources=90, plans=118, simulations=48, cap_hits=48 | 1334100882 |
| hob | forest-gate | ok | 0.118 | 0.93 (forest-gate[16]/land-12/search) | boards=156, trigger_sources=650, plans=4, simulations=68, cap_hits=68 | 1439527209 |
| hob | last-light | ok | 0.103 | 4.72 (last-light[16]/library/search) | boards=1017, trigger_sources=66, plans=63, simulations=68, cap_hits=68 | 1128108360 |
| hob | getaway-barrel | ok | 0.050 | 0.33 (getaway-barrel[8]/resolution/search) | boards=163, plans=8, simulations=8, cap_hits=8 | 383783277 |
| hob | part-in-friendship | ok | 0.051 | 0.63 (part-in-friendship[4]/resolution/search) | boards=147, trigger_sources=47, plans=7, simulations=8, cap_hits=8 | 406583922 |
| hob | riddles-piles | ok | 0.064 | 0.33 (riddles-piles[4]/face-up-0/search) | boards=108, plans=6, simulations=8, cap_hits=8 | 615633833 |
| hob | settle-wreckage | ok | 0.311 | 5.24 (settle-wreckage[16]/land-12/search) | boards=836, trigger_sources=3742, plans=7, simulations=164, cap_hits=164 | 4535434181 |
| hob | orcrist-treasures | ok | 0.173 | 15.92 (orcrist-treasures[16]/choose-advisor/search) | calls=25, states=11, max_plan_calls=4, boards=3316, trigger_sources=522, plans=244, simulations=244, cap_hits=244 | 2222299272 |
| hob | bard-draw-chain | ok | 0.054 | 0.38 (bard-draw-chain[4]/resolution/search) | boards=156, plans=4, simulations=8, cap_hits=8 | 461517641 |
| hob | amass-army-choice | ok | 0.052 | 1.67 (amass-army-choice[16]/army/search) | boards=509, plans=55, simulations=64, cap_hits=64 | 530185430 |
| hob | along-crooked-way-mass-exile | ok | 0.055 | 0.44 (along-crooked-way-mass-exile[4]/triggers/search) | boards=328, trigger_sources=12, plans=6, simulations=64, cap_hits=64 | 440471728 |
| hob | head-of-hunt-wrath | ok | 0.053 | 0.45 (head-of-hunt-wrath[16]/wolves/search) | boards=328, plans=6, simulations=64, cap_hits=64 | 480766719 |
| hob | gandalf-spark-division | ok | 0.063 | 1.89 (gandalf-spark-division[16]/targets/search) | boards=348, trigger_sources=8, plans=34, simulations=76, cap_hits=76 | 602847887 |
| hob | eagles-kicked-bounce | ok | 0.053 | 0.74 (eagles-kicked-bounce[16]/upkeep/search) | boards=113, trigger_sources=1, plans=8, simulations=8, cap_hits=8 | 503909991 |
| core | disturb-offers | ok | 0.051 | 1.14 (disturb-offers[16]/priority/search) | boards=148, trigger_sources=14, plans=22, simulations=24, cap_hits=24 | 539676567 |
| core | rallier-attack | ok | 0.035 | 0.24 (rallier-attack[16]/attack/search) | boards=33, trigger_sources=16, simulations=8, cap_hits=8 | 315857943 |
| core | katilda-protection | ok | 0.102 | 4.70 (katilda-protection[16]/olivia-targets/search) | boards=520, plans=72, simulations=72, cap_hits=72 | 1090706901 |
| core | comber-aura | ok | 0.085 | 2.23 (comber-aura[16]/order/search) | boards=388, trigger_sources=368, plans=16, simulations=76, cap_hits=76 | 1081786752 |
| core | fleeting-exile | ok | 0.102 | 3.35 (fleeting-exile[16]/exile-2/search) | boards=1118, trigger_sources=6, coupled_forks=266, plans=36, simulations=64, cap_hits=64 | 1091023202 |
| vow | exploit-watchers | ok | 0.117 | 3.75 (exploit-watchers[16]/exploit/search) | boards=1053, trigger_sources=2669, plans=6, simulations=84, cap_hits=84 | 1357110239 |
| vow | training-attack | ok | 0.039 | 0.54 (training-attack[16]/training-order/search) | boards=388, trigger_sources=152, simulations=76, cap_hits=76 | 408574971 |
| vow | initiate-payment | ok | 0.073 | 2.09 (initiate-payment[16]/first-counter/search) | boards=431, plans=64, simulations=64, cap_hits=64 | 720536525 |
| vow | crawler-exile | ok | 0.051 | 2.31 (crawler-exile[16]/priority/search) | boards=120, trigger_sources=14, plans=122, simulations=64, cap_hits=64 | 539705655 |
| vow | necroduality-copies | ok | 0.074 | 1.06 (necroduality-copies[16]/after-copies/search) | boards=156, trigger_sources=2002, plans=9, simulations=12, cap_hits=12 | 728583356 |
| vow | pummeler-blockers | ok | 0.066 | 2.97 (pummeler-blockers[16]/payoff-target/search) | boards=1012, simulations=68, cap_hits=68 | 777779344 |
| vow | window-attack | ok | 0.066 | 1.15 (window-attack[16]/last-attacker/search) | boards=148, trigger_sources=3008, plans=7, simulations=8, cap_hits=8 | 727915844 |
| vow | syncopate-payment | ok | 0.161 | 22.10 (syncopate-payment[16]/announce-x/search) | boards=702, plans=351, simulations=196, cap_hits=196 | 2289286739 |
| vow | survey-selection | ok | 0.074 | 1.12 (survey-selection[8]/first-land/search) | boards=541, trigger_sources=760, plans=6, simulations=32, cap_hits=32 | 706511068 |
| vow | swarm-attack | ok | 0.062 | 0.68 (swarm-attack[4]/mill/search) | boards=129, trigger_sources=262, plans=7, simulations=8, cap_hits=8 | 563632129 |
| vow | cathars-targets | ok | 0.079 | 1.77 (cathars-targets[16]/target-2/search) | boards=617, plans=64, simulations=64, cap_hits=64 | 818178693 |
| vow | cleave-hand | ok | 0.066 | 2.13 (cleave-hand[16]/priority/search) | boards=91, plans=45, simulations=36, cap_hits=36 | 598201033 |
| vow | prowler-exile | ok | 0.077 | 2.21 (prowler-exile[4]/priority/search) | boards=206, trigger_sources=1150, plans=73, simulations=40, cap_hits=40 | 827922141 |
| vow | toxrill-slime | ok | 0.062 | 1.04 (toxrill-slime[4]/resolution/search) | boards=200, trigger_sources=198, plans=21, simulations=32, cap_hits=32 | 633308994 |
| vow | grolnok-croak | ok | 0.066 | 2.98 (grolnok-croak[16]/priority/search) | boards=408, trigger_sources=273, plans=121, simulations=72, cap_hits=72 | 666845364 |
| vow | kaya-tokens | ok | 0.060 | 0.97 (kaya-tokens[16]/priority/search) | boards=357, plans=25, simulations=20, cap_hits=20 | 658620205 |
| vow | dollhouse-constructs | ok | 0.075 | 1.50 (dollhouse-constructs[16]/exile-choice/search) | boards=172, plans=20, simulations=20, cap_hits=20 | 836172006 |
| core | blood-payment | ok | 0.065 | 1.60 (blood-payment[16]/priority/search) | boards=195, trigger_sources=100, plans=34, simulations=20, cap_hits=20 | 677352701 |
| core | forebear-graveyard | ok | 0.092 | 4.44 (forebear-graveyard[16]/priority/search) | boards=195, trigger_sources=100, plans=34, simulations=20, cap_hits=20 | 1088672158 |
| core | blood-listeners | ok | 0.063 | 0.62 (blood-listeners[8]/priority/search) | boards=351, trigger_sources=370, plans=13, simulations=72, cap_hits=72 | 571166624 |
| core | olivia-grants | ok | 0.114 | 4.73 (olivia-grants[16]/resolution/search) | boards=72, trigger_sources=42, plans=7, simulations=8, cap_hits=8 | 1646542627 |
| core | dominating-vampire | ok | 0.052 | 0.65 (dominating-vampire[16]/after-resolution/search) | boards=139, trigger_sources=8, plans=7, simulations=12, cap_hits=12 | 569460021 |
| core | voldaren-estates | ok | 0.063 | 3.91 (voldaren-estates[16]/priority/search) | calls=907, states=823, max_plan_calls=23, boards=82, trigger_sources=4, plans=105, simulations=12, cap_hits=12 | 706426151 |
| core | krothuss-attack | ok | 0.064 | 0.62 (krothuss-attack[4]/resolution/search) | boards=83, trigger_sources=64, plans=4, simulations=12, cap_hits=12 | 647204567 |
| core | authority-entry | ok | 0.051 | 0.64 (authority-entry[16]/after-resolution/search) | boards=328, trigger_sources=128, plans=6, simulations=64, cap_hits=64 | 585152251 |
| core | duplicate-lands | ok | 0.057 | 0.44 (duplicate-lands[16]/priority/search) | boards=145, plans=8, simulations=8, cap_hits=8 | 398236632 |
| core | herbalist | ok | 0.062 | 1.06 (herbalist[16]/cast-choice/search) | calls=15, states=5, max_plan_calls=1, boards=246, trigger_sources=13, plans=45, simulations=16, cap_hits=16 | 678152422 |
| core | paid-filter | ok | 0.042 | 0.24 (paid-filter[16]/priority/search) | calls=3, max_plan_calls=1, boards=102, plans=17, simulations=4, cap_hits=4 | 291241650 |
| core | counted-tap | ok | 0.268 | 29.36 (counted-tap[16]/cast-choice/search) | calls=48926, states=34430, max_plan_calls=95, boards=74, trigger_sources=352, plans=929, simulations=8, cap_hits=8 | 3785960016 |
| core | waterbend-x | ok | 0.053 | 0.57 (waterbend-x[4]/priority/search) | calls=13, max_plan_calls=2, boards=45, trigger_sources=4, plans=21, simulations=12, cap_hits=12 | 468069150 |
| core | kuruk-waterbend | ok | 0.049 | 0.73 (kuruk-waterbend[4]/priority/search) | boards=135, trigger_sources=29, plans=9, simulations=12, cap_hits=12 | 393490704 |
| core | kuruk-waterbend-ozai | ok | 0.048 | 0.44 (kuruk-waterbend-ozai[4]/priority/search) | boards=168, trigger_sources=37, plans=9, simulations=12, cap_hits=12 | 391897432 |
| core | duplicate-creatures | ok | 0.061 | 0.69 (duplicate-creatures[16]/damage/search) | boards=163, plans=8, simulations=8, cap_hits=8 | 734353015 |
| core | herald-healthy | ok | 0.099 | 5.49 (herald-healthy[16]/cast-choice/search) | boards=527, trigger_sources=8, plans=64, simulations=64, cap_hits=64 | 1323063157 |
| core | herald-statics | ok | 0.096 | 5.52 (herald-statics[16]/cast-choice/search) | boards=527, trigger_sources=8, plans=64, simulations=64, cap_hits=64 | 1286507015 |
| core | duplicate-tokens | ok | 0.065 | 0.78 (duplicate-tokens[16]/attack/search) | boards=171, plans=8, simulations=8, cap_hits=8 | 750529033 |
| core | diverse-mana | ok | 0.112 | 7.66 (diverse-mana[8]/cast-choice/search) | calls=28481, states=3617, max_plan_calls=1979, boards=122, trigger_sources=33, plans=134, simulations=28, cap_hits=28 | 1364354685 |
| core | restricted-filter | ok | 0.087 | 3.45 (restricted-filter[3]/priority/search) | calls=6371, states=2271, max_plan_calls=262, boards=132, trigger_sources=29, plans=300, simulations=20, cap_hits=20 | 1023635310 |
| core | distinct-restrictions | ok | 0.075 | 2.80 (distinct-restrictions[4]/priority/search) | calls=5026, states=2354, max_plan_calls=205, boards=101, trigger_sources=25, plans=282, simulations=20, cap_hits=20 | 887751386 |
| core | counted-buffs | ok | 0.047 | 1.29 (counted-buffs[16]/block/search) | boards=208, simulations=20, cap_hits=19 | 589843859 |
| core | diverse-statics | ok | 0.088 | 4.03 (diverse-statics[16]/cast-choice/search) | boards=463, trigger_sources=8, plans=56, simulations=56, cap_hits=56 | 1198241645 |
| core | control-auras | ok | 0.074 | 1.48 (control-auras[16]/resolution/search) | boards=140, plans=7, simulations=8, cap_hits=8 | 898972509 |
| core | joraga-blocks | ok | 0.166 | 4.74 (joraga-blocks[16]/block-0/search) | boards=168, plans=7, simulations=32, cap_hits=32 | 2476399751 |
| core | quality-targets | ok | 0.198 | 4.55 (quality-targets[16]/cast-Lightning Strike/search) | boards=208, plans=92, simulations=52, cap_hits=52 | 2872216483 |
| core | attachments | ok | 0.341 | 38.07 (attachments[16]/cast-choice/search) | boards=1048, trigger_sources=8956, plans=128, simulations=128, cap_hits=128 | 5627005592 |
| core | face-down | ok | 0.105 | 5.02 (face-down[16]/cast-choice/search) | boards=1113, plans=136, simulations=136, cap_hits=136 | 1428612353 |
| core | triggers | ok | 0.089 | 1.79 (triggers[16]/damage/search) | boards=328, trigger_sources=6784, plans=8, simulations=64, cap_hits=64 | 1283699926 |
| core | hare-apparent | ok | 0.050 | 0.32 (hare-apparent[16]/resolution/search) | boards=88, trigger_sources=4, plans=7, simulations=8, cap_hits=8 | 487322450 |
| core | collector-food | ok | 0.061 | 1.30 (collector-food[4]/after-resolution/search) | boards=328, trigger_sources=192, plans=7, simulations=64, cap_hits=64 | 589585564 |
| core | angel-life-gain | ok | 0.058 | 0.77 (angel-life-gain[16]/resolution/search) | boards=87, plans=7, simulations=8, cap_hits=8 | 609964621 |
| core | giada-entry | ok | 0.099 | 3.45 (giada-entry[16]/after-resolution/search) | boards=1304, plans=6, simulations=16, cap_hits=16 | 1328350559 |
| core | banner-choice | ok | 0.173 | 14.27 (banner-choice[16]/type-group/search) | boards=5826, plans=5, simulations=244, cap_hits=244 | 2612755041 |
| core | mixed-life-gain | ok | 0.052 | 0.66 (mixed-life-gain[4]/after-resolution/search) | boards=328, trigger_sources=205, plans=6, simulations=64, cap_hits=64 | 557757849 |
| core | fumigate-panda | ok | 0.075 | 2.80 (fumigate-panda[16]/after-resolution/search) | boards=629, trigger_sources=3127, plans=8, simulations=36, cap_hits=36 | 893667956 |
| core | venom-team | ok | 0.052 | 0.32 (venom-team[16]/resolution/search) | boards=89, trigger_sources=1, plans=7, simulations=8, cap_hits=8 | 499452541 |
| core | karn-twobrid | ok | 0.050 | 0.58 (karn-twobrid[4]/hybrid/search) | boards=47, trigger_sources=2, plans=2, simulations=8, cap_hits=8 | 444355490 |
| core | loot-variable-mana | ok | 0.038 | 0.52 (loot-variable-mana[4]/priority/search) | calls=34, states=20, max_plan_calls=3, boards=45, plans=27, simulations=8, cap_hits=8 | 370606157 |
| core | molten-mountains | ok | 0.051 | 0.47 (molten-mountains[16]/priority/search) | boards=213, trigger_sources=8, plans=8, simulations=8, cap_hits=8 | 468113830 |
| core | uldaros-graveyard | ok | 0.050 | 1.59 (uldaros-graveyard[8]/graveyard-targets/search) | boards=407, trigger_sources=59, plans=23, simulations=28, cap_hits=28 | 537167712 |
| core | thalia-omnipresence | ok | 0.062 | 2.77 (thalia-omnipresence[16]/priority/search) | boards=182, plans=16, simulations=16, cap_hits=16 | 650955415 |
| core | tam-proliferate | ok | 0.052 | 0.95 (tam-proliferate[16]/proliferate/search) | boards=67, trigger_sources=5, plans=41, simulations=80, cap_hits=80 | 529937697 |
| core | extrapolate-sideboard | ok | 0.063 | 1.09 (extrapolate-sideboard[16]/outside-game/search) | boards=651, plans=8, simulations=36, cap_hits=36 | 577555853 |
| core | hall-of-echoes | ok | 0.064 | 0.64 (hall-of-echoes[4]/copy-targets/search) | boards=86, plans=15, simulations=16, cap_hits=16 | 509351093 |
| core | karn-batch-entry | ok | 0.062 | 1.05 (karn-batch-entry[16]/resolution/search) | boards=223, trigger_sources=72, plans=8, simulations=8, cap_hits=8 | 607486891 |
| core | return-auras | ok | 0.063 | 3.74 (return-auras[16]/attach-aura/search) | boards=178, plans=6, simulations=64, cap_hits=64 | 809132616 |
| core | behold-hand-board | ok | 0.049 | 1.02 (behold-hand-board[16]/priority/search) | boards=207, trigger_sources=196, plans=12, simulations=16, cap_hits=16 | 517264263 |
| core | warrior-equip-counters | ok | 0.051 | 0.27 (warrior-equip-counters[16]/equip-targets/search) | boards=54, plans=14, simulations=8, cap_hits=8 | 420981570 |
| core | blast-discard | ok | 0.074 | 2.55 (blast-discard[8]/after-resolution/search) | calls=294, states=216, max_plan_calls=12, boards=675, trigger_sources=208, plans=131, simulations=36, cap_hits=36 | 826210363 |
| core | myojin-discard | ok | 0.073 | 1.85 (myojin-discard[16]/resolution/search) | boards=219, trigger_sources=260, plans=12, simulations=8, cap_hits=8 | 806209941 |
| core | lathril-elves | ok | 0.089 | 0.64 (lathril-elves[10]/tapped-5/search) | boards=221, trigger_sources=17, plans=28, simulations=48, cap_hits=48 | 1148130980 |
| core | entry-cascade | ok | 0.100 | 2.64 (entry-cascade[16]/cast-choice/search) | boards=395, trigger_sources=240, plans=48, simulations=48, cap_hits=48 | 1370998256 |
| core | storm-copies | ok | 0.593 | 9.78 (storm-copies[16]/retarget-15/search) | boards=842, trigger_sources=118, plans=118, simulations=128, cap_hits=128 | 11395889380 |
| core | entry-choices | ok | 0.327 | 35.82 (entry-choices[16]/cast-choice/search) | calls=2330, states=1891, max_plan_calls=35, boards=373, trigger_sources=2, plans=270, simulations=168, cap_hits=168 | 4782977898 |
| core | changeling-anthems | ok | 0.345 | 30.37 (changeling-anthems[16]/cast-choice/search) | calls=4093, states=3021, max_plan_calls=67, boards=590, plans=149, simulations=80, cap_hits=80 | 5001271991 |
| core | genesis-wave | ok | 0.062 | 1.60 (genesis-wave[16]/after-resolution/search) | boards=431, plans=7, simulations=68, cap_hits=68 | 636341454 |
| core | ventmaw-pools | ok | 0.052 | 0.45 (ventmaw-pools[16]/priority/search) | boards=98, trigger_sources=80, plans=9, simulations=8, cap_hits=8 | 485162084 |
| core | mixed-pools | ok | 0.124 | 7.70 (mixed-pools[4]/pooled/search) | calls=12518, states=9121, max_plan_calls=29, boards=27, trigger_sources=9, plans=313, simulations=32, cap_hits=32 | 1306050135 |
| core | zones | ok | 0.088 | 0.96 (zones[16]/damage/search) | boards=130, trigger_sources=14, plans=15, simulations=8, cap_hits=8 | 1091464365 |
| core | mixed | ok | 0.135 | 7.71 (mixed[16]/cast-choice/search) | calls=488, states=312, max_plan_calls=13, boards=150, trigger_sources=4, plans=79, simulations=56, cap_hits=56 | 1693139612 |
| core | choices | ok | 0.062 | 0.48 (choices[8]/cast-choice/search) | boards=116, plans=13, simulations=12, cap_hits=12 | 723573320 |
| core | names | ok | 0.086 | 6.42 (names[16]/name/search) | boards=1675, simulations=212, cap_hits=212 | 1073749925 |
| core | convoke-duplicates | ok | 0.075 | 2.17 (convoke-duplicates[16]/priority/search) | boards=26, plans=2, simulations=12, cap_hits=12 | 747665010 |
| core | convoke-diverse | ok | 0.158 | 18.53 (convoke-diverse[16]/cast-choice/search) | calls=3706, states=2314, max_plan_calls=40, boards=36, trigger_sources=10, plans=342, simulations=68, cap_hits=68 | 2013364779 |
| core | delve-graveyard | ok | 0.052 | 0.97 (delve-graveyard[16]/cast-choice/search) | boards=174, trigger_sources=4, plans=4, simulations=44, cap_hits=44 | 522831821 |
| core | improvise-artifacts | ok | 0.099 | 7.77 (improvise-artifacts[16]/cast-choice/search) | calls=2292, states=1580, max_plan_calls=43, boards=326, plans=143, simulations=64, cap_hits=64 | 1214104004 |
| core | float-origins | ok | 0.211 | 14.61 (float-origins[16]/cast-choice/search) | calls=31972, states=9257, max_plan_calls=8282, boards=134, trigger_sources=4, plans=588, simulations=68, cap_hits=68 | 2928146824 |
| core | crew-saddle | ok | 0.064 | 1.22 (crew-saddle[16]/station/search) | boards=43, trigger_sources=10, plans=50, simulations=40, cap_hits=40 | 669100774 |
| core | bargain-forage | ok | 0.088 | 2.01 (bargain-forage[16]/bargain/search) | calls=1037, states=661, max_plan_calls=27, boards=115, plans=194, simulations=28, cap_hits=28 | 969377478 |
| core | wolfrider-payment | ok | 0.084 | 2.78 (wolfrider-payment[16]/exile/search) | calls=5931, states=4026, max_plan_calls=54, boards=628, plans=174, simulations=68, cap_hits=68 | 996248459 |
| core | wolfrider-shortfall | ok | 0.077 | 2.50 (wolfrider-shortfall[16]/payment/search) | calls=5413, states=3678, max_plan_calls=51, boards=168, coupled_forks=89, plans=156, simulations=12, cap_hits=12 | 922818777 |
| core | feed-delve | ok | 0.136 | 16.27 (feed-delve[16]/delve/search) | boards=1766, trigger_sources=72, plans=104, simulations=72, cap_hits=72 | 2038737768 |
| core | thrill-payment | ok | 0.062 | 1.27 (thrill-payment[16]/payment/search) | boards=526, trigger_sources=22, plans=22, simulations=28, cap_hits=28 | 685297910 |
| core | reap-payment | ok | 0.053 | 0.42 (reap-payment[16]/payment/search) | boards=180, plans=12, simulations=12, cap_hits=12 | 454235862 |
| core | villager-night | ok | 0.052 | 0.37 (villager-night[4]/priority/search) | boards=172, plans=8, simulations=8, cap_hits=8 | 454126373 |
| core | villager-night-static | ok | 0.051 | 0.53 (villager-night-static[16]/resolution/search) | boards=188, plans=8, simulations=8, cap_hits=8 | 481343557 |
| core | bargain-delve-crowded | ok | 0.195 | 12.59 (bargain-delve-crowded[16]/bargain/search) | calls=4443, states=3070, max_plan_calls=27, boards=498, trigger_sources=27, coupled_forks=1503, plans=376, simulations=28, cap_hits=28 | 2418565740 |
| core | militant-mill | ok | 0.078 | 3.36 (militant-mill[16]/after-resolution/search) | boards=1276, plans=8, simulations=64, cap_hits=64 | 846134350 |
| core | graveyard-routes | ok | 0.097 | 2.84 (graveyard-routes[16]/granted/search) | calls=175, states=137, max_plan_calls=16, boards=365, trigger_sources=22, plans=113, simulations=48, cap_hits=48 | 1028899756 |
| core | play-permissions | ok | 0.073 | 2.96 (play-permissions[16]/priority/search) | calls=13, states=11, max_plan_calls=13, boards=239, trigger_sources=8, plans=83, simulations=52, cap_hits=52 | 863137508 |
| core | profile-hand | ok | 0.099 | 6.22 (profile-hand[16]/priority/search) | calls=2573, states=2299, max_plan_calls=585, boards=112, trigger_sources=13, plans=141, simulations=52, cap_hits=52 | 1216807995 |
| core | prepared-copies | ok | 0.173 | 13.36 (prepared-copies[16]/cast-choice/search) | boards=1331, plans=205, simulations=72, cap_hits=72 | 2730630774 |
| core | unprepared-copies | ok | 0.051 | 0.77 (unprepared-copies[16]/block/search) | boards=151, simulations=12, cap_hits=12 | 524398881 |
| core | way-grants | ok | 0.787 | 125.46 (way-grants[16]/priority/search) | boards=1567, trigger_sources=2294, plans=1326, simulations=552, cap_hits=552 | 12331677204 |
| core | divided-damage | ok | 0.052 | 1.32 (divided-damage[16]/divide/search) | boards=557, plans=29, simulations=28, cap_hits=28 | 566640923 |
| core | keep-one-each-type | ok | 0.064 | 1.79 (keep-one-each-type[16]/priority/search) | boards=154, trigger_sources=73, plans=23, simulations=16, cap_hits=16 | 600926959 |
| core | attack-planeswalkers | ok | 0.070 | 0.75 (attack-planeswalkers[16]/attack/search) | boards=201, trigger_sources=86, plans=11, simulations=32, cap_hits=32 | 756078475 |
| core | command-emblems | ok | 0.064 | 0.74 (command-emblems[16]/attack/search) | boards=91, trigger_sources=6, plans=6, simulations=8, cap_hits=8 | 609962700 |
| core | bloom-tender-coupled | ok | 0.065 | 3.37 (bloom-tender-coupled[16]/priority/search) | calls=169, states=99, max_plan_calls=4, boards=85, coupled_forks=290, plans=36, simulations=8, cap_hits=8 | 670155009 |
| core | memorial-wide-combat | ok | 0.113 | 8.54 (memorial-wide-combat[16]/block/search) | boards=528, plans=36, simulations=68, cap_hits=36 | 1786621629 |
| core | fiend-artisan-search | ok | 0.212 | 10.10 (fiend-artisan-search[16]/announce-x/search) | boards=2767, coupled_forks=1420, plans=31, simulations=164, cap_hits=164 | 2825780736 |
| core | paradise-druid-taps | ok | 0.077 | 3.30 (paradise-druid-taps[16]/priority/search) | boards=224, plans=14, simulations=72, cap_hits=72 | 898193128 |
| core | paradise-druid-control | ok | 0.063 | 2.49 (paradise-druid-control[16]/priority/search) | boards=30, plans=14, simulations=72, cap_hits=72 | 817577254 |
| core | embercleave-wide-attack | ok | 0.052 | 0.51 (embercleave-wide-attack[16]/after-resolution/search) | boards=134, trigger_sources=8, plans=7, simulations=12, cap_hits=12 | 588576884 |
| core | tutelage-mill-chain | ok | 0.062 | 0.69 (tutelage-mill-chain[16]/priority/search) | boards=218, trigger_sources=35, plans=13, simulations=8, cap_hits=8 | 582035605 |
| spg | necro-pay-life | ok | 0.064 | 1.85 (necro-pay-life[16]/payment/search) | boards=2584, trigger_sources=106, plans=5, simulations=20, cap_hits=4 | 709580868 |
| spg | consign-replicate | ok | 0.088 | 3.09 (consign-replicate[16]/copy-targets/search) | boards=435, trigger_sources=1088, plans=68, simulations=72, cap_hits=72 | 1042130776 |
| spg | flesh-duplicate-vanishing | ok | 0.076 | 0.95 (flesh-duplicate-vanishing[16]/priority/search) | boards=308, trigger_sources=1888, plans=9, simulations=60, cap_hits=60 | 762771548 |
| spg | mind-twist-necro | ok | 0.064 | 3.75 (mind-twist-necro[16]/x/search) | boards=554, trigger_sources=599, plans=114, simulations=68, cap_hits=68 | 729945991 |
| spg | splinter-twin-board | ok | 0.064 | 1.15 (splinter-twin-board[16]/end-step/search) | boards=357, plans=12, simulations=12, cap_hits=12 | 657448781 |
| msh | teamwork-elves | ok | 0.065 | 1.10 (teamwork-elves[16]/mana/search) | boards=114, plans=23, simulations=20, cap_hits=20 | 683188787 |
| msh | wonder-man-power-up | ok | 0.104 | 3.29 (wonder-man-power-up[16]/priority/search) | boards=58, plans=158, simulations=56, cap_hits=56 | 1137720258 |
| msh | adaptoid-counters | ok | 0.088 | 3.86 (adaptoid-counters[16]/attack-target/search) | calls=789, states=446, max_plan_calls=12, boards=215, trigger_sources=147, plans=483, simulations=64, cap_hits=64 | 1035832824 |
| msh | heroes-entry | ok | 0.064 | 0.64 (heroes-entry[2]/revealed/search) | boards=328, trigger_sources=250, plans=15, simulations=64, cap_hits=64 | 654788378 |
| msh | heroes-entry-observers | ok | 0.075 | 0.98 (heroes-entry-observers[16]/entry-triggers/search) | boards=648, trigger_sources=1504, plans=15, simulations=128, cap_hits=128 | 799195055 |
| msh | shield-blockers | ok | 0.052 | 0.42 (shield-blockers[2]/replacement/search) | boards=93, trigger_sources=1, plans=7, simulations=8, cap_hits=8 | 477203887 |
| msh_connive | squirrel-girl-swarm | ok | 0.074 | 0.68 (squirrel-girl-swarm[16]/priority/search) | boards=122, trigger_sources=164, plans=15, simulations=12, cap_hits=12 | 700047969 |
| msh_connive | leader-replacements | ok | 0.102 | 4.38 (leader-replacements[16]/discard/search) | calls=243, max_plan_calls=3, boards=459, trigger_sources=320, plans=123, simulations=72, cap_hits=72 | 1291655805 |
| msh_connive | simultaneous-connivers | ok | 0.075 | 0.70 (simultaneous-connivers[16]/seat-1-order/search) | calls=57, max_plan_calls=3, boards=256, trigger_sources=70, plans=26, simulations=32, cap_hits=32 | 805382358 |
| msh_connive | mind-stone-blink | ok | 0.136 | 7.59 (mind-stone-blink[16]/second-blink-target/search) | boards=975, trigger_sources=904, plans=66, simulations=72, cap_hits=72 | 1558408013 |
| msh_connive | swordsman-attach | ok | 0.099 | 5.08 (swordsman-attach[16]/creature/search) | boards=484, trigger_sources=11, plans=66, simulations=72, cap_hits=72 | 1335671259 |
| msh_connive | arc-reactor-improvise | ok | 0.086 | 2.55 (arc-reactor-improvise[16]/tap-artifact/search) | calls=1715, states=999, max_plan_calls=16, boards=302, plans=410, simulations=36, cap_hits=36 | 987916834 |
| msh_connive | under-siege-treasures | ok | 0.065 | 1.31 (under-siege-treasures[16]/resolution/search) | calls=1111, states=691, max_plan_calls=17, boards=105, trigger_sources=319, plans=106, simulations=12, cap_hits=12 | 677376064 |
| msh_batch | baxter-building-combo | ok | 0.224 | 16.83 (baxter-building-combo[4]/colors/search) | calls=2861, states=2275, max_plan_calls=23, boards=1792, plans=273, simulations=280, cap_hits=280 | 3148981603 |
| msh_batch | msh-batch-triggers | ok | 0.108 | 1.64 (msh-batch-triggers[16]/priority/search) | boards=341, trigger_sources=862, plans=28, simulations=20, cap_hits=20 | 1248334695 |
| msh_batch | wolverine-damage-replacements | ok | 0.084 | 0.55 (wolverine-damage-replacements[16]/damage-assignment/search) | boards=104, trigger_sources=1, plans=9, simulations=16, cap_hits=16 | 1103076058 |
| msh_batch | doc-samson-counters | ok | 0.076 | 1.20 (doc-samson-counters[16]/resolution-entry/search) | calls=42, states=18, max_plan_calls=25, boards=449, trigger_sources=103, plans=45, simulations=20, cap_hits=20 | 692346005 |
| msh_batch | shang-chi-haste-mana | ok | 0.075 | 2.01 (shang-chi-haste-mana[16]/priority/search) | calls=407, states=333, max_plan_calls=24, boards=34, trigger_sources=5, plans=108, simulations=32, cap_hits=32 | 855548376 |
| msh_batch | titania-bullseye-anyof | ok | 0.112 | 5.27 (titania-bullseye-anyof[16]/priority/search) | boards=452, trigger_sources=69, plans=224, simulations=104, cap_hits=104 | 1454028794 |
| msh_history | avengers-turn-history | ok | 0.086 | 2.54 (avengers-turn-history[16]/with-entry-history/search) | boards=299, trigger_sources=116, plans=13, simulations=16, cap_hits=16 | 955000627 |
| msh_history | ordinary-entry-history | ok | 0.049 | 0.35 (ordinary-entry-history[16]/with-entry-history/search) | boards=129, plans=7, simulations=8, cap_hits=8 | 448292215 |
| msh_history | photon-barrage-targets | ok | 0.124 | 3.83 (photon-barrage-targets[16]/retarget-6/search) | boards=1614, plans=60, simulations=64, cap_hits=64 | 1761656703 |
| msh_history | photon-barrage-copies | ok | 0.149 | 2.97 (photon-barrage-copies[10]/retarget-10/search) | boards=1537, plans=44, simulations=48, cap_hits=48 | 2231434447 |
| msh_history | multiversal-entry | ok | 0.049 | 0.43 (multiversal-entry[16]/resolution-entry/search) | boards=62, trigger_sources=348, plans=4, simulations=8, cap_hits=8 | 402737622 |
| msh_history | heroic-feast-targets | ok | 0.088 | 0.68 (heroic-feast-targets[12]/pick-1/search) | boards=235, trigger_sources=11, plans=11, simulations=52, cap_hits=52 | 1054111843 |
| msh_history | cosmic-cube-window | ok | 0.072 | 1.10 (cosmic-cube-window[6]/first-cast/search) | boards=439, trigger_sources=18, plans=58, simulations=32, cap_hits=32 | 682392068 |
| msh_history | doom-cast-window | ok | 0.089 | 1.48 (doom-cast-window[5]/first-cast/search) | boards=416, trigger_sources=1, plans=66, simulations=28, cap_hits=28 | 882066639 |
| msh_history | hawkeye-payment | ok | 0.062 | 0.83 (hawkeye-payment[16]/pay-three/search) | boards=183, trigger_sources=77, plans=22, simulations=28, cap_hits=28 | 620785245 |
| fin | choco-bird-flock-and-memories-pool | ok | 0.085 | 1.76 (choco-bird-flock-and-memories-pool[16]/private-look/search) | boards=298, trigger_sources=105, plans=10, simulations=68, cap_hits=68 | 977806572 |
| fin | zodiark-large-board-half-sacrifice | ok | 0.064 | 1.14 (zodiark-large-board-half-sacrifice[16]/commit-sacrifices/search) | boards=188, trigger_sources=1224, plans=6, simulations=64, cap_hits=64 | 703679500 |
| fin | garnet-saga-subset-selection | ok | 0.051 | 1.60 (garnet-saga-subset-selection[16]/saga-selection/search) | boards=250, trigger_sources=2880, simulations=68, cap_hits=68 | 632434604 |
| fin | opera-love-song-exile-grants-and-end-steps | ok | 0.102 | 6.80 (opera-love-song-exile-grants-and-end-steps[16]/postcombat-grants/search) | calls=36, states=24, max_plan_calls=7, boards=950, trigger_sources=236, plans=196, simulations=72, cap_hits=72 | 1070618522 |
| fin | vivi-high-power-payment | ok | 0.072 | 2.65 (vivi-high-power-payment[16]/combination/search) | calls=338, states=206, max_plan_calls=18, boards=59, trigger_sources=14, plans=80, simulations=68, cap_hits=68 | 697440109 |
| fin | yshtola-end-steps-and-genji-combats | ok | 0.076 | 5.99 (yshtola-end-steps-and-genji-combats[16]/blink-target/search) | boards=1409, trigger_sources=1352, simulations=72, cap_hits=72 | 811733044 |
| fin | balthier-fran-vehicles-and-crew | ok | 0.048 | 0.62 (balthier-fran-vehicles-and-crew[16]/attack/search) | boards=36, trigger_sources=6, plans=10, simulations=12, cap_hits=12 | 458961707 |
| fin | cargo-freya-restricted-mana-pricing | ok | 0.063 | 3.81 (cargo-freya-restricted-mana-pricing[16]/priority/search) | boards=44, trigger_sources=32, plans=80, simulations=80, cap_hits=80 | 715082974 |
| fin | blitzball-legendary-combat-and-realm-reborn | ok | 0.109 | 5.93 (blitzball-legendary-combat-and-realm-reborn[16]/postcombat/search) | calls=177, states=157, max_plan_calls=40, boards=65, plans=26, simulations=28, cap_hits=28 | 1459178659 |
| fin_casting | fca-mana | ok | 0.978 | 54.32 (fca-mana[16]/priority/search) | calls=4395, states=2737, max_plan_calls=40, boards=993, coupled_forks=6857, plans=42, simulations=52, cap_hits=52 | 14048332941 |
| fin_casting | fca-mana-control | ok | 0.972 | 51.34 (fca-mana-control[16]/priority/search) | calls=1893, states=997, max_plan_calls=32, boards=944, coupled_forks=6538, plans=32, simulations=52, cap_hits=52 | 13692135966 |
| fin_casting | fca-mana-copies | ok | 0.820 | 42.87 (fca-mana-copies[4]/priority/search) | calls=4395, states=2737, max_plan_calls=40, boards=993, coupled_forks=6857, plans=42, simulations=52, cap_hits=52 | 10789497103 |
| fin_casting | fca-library | ok | 0.063 | 0.55 (fca-library[16]/scry-one/search) | boards=112, plans=19, simulations=16, cap_hits=16 | 617947708 |
| fin_casting | fin_tiered_hand | ok | 0.064 | 2.38 (fin_tiered_hand[16]/ice-target/search) | boards=111, trigger_sources=1, plans=122, simulations=64, cap_hits=64 | 713720337 |
| fin_casting | fin_kicker_land_sacrifice | ok | 0.088 | 3.18 (fin_kicker_land_sacrifice[16]/sacrifice/search) | boards=168, plans=24, simulations=40, cap_hits=40 | 905968447 |
| fin_casting | fin_chocobo_etb_doubler | ok | 0.075 | 3.40 (fin_chocobo_etb_doubler[16]/hideaway-order/search) | boards=1608, trigger_sources=128, plans=24, simulations=320, cap_hits=320 | 868825270 |
| fin_casting | fin_noctis_graveyard_artifacts | ok | 0.120 | 6.78 (fin_noctis_graveyard_artifacts[16]/after-graveyard-cast/search) | calls=4011, states=1329, max_plan_calls=9, boards=780, trigger_sources=19, plans=229, simulations=92, cap_hits=92 | 1314487414 |
| fin_casting | fin_relentless_min_blockers | ok | 0.062 | 2.51 (fin_relentless_min_blockers[16]/declare-blockers/search) | boards=168, trigger_sources=10, plans=15, simulations=32, cap_hits=32 | 589494777 |
| fin_casting | fin_exile_play_grants | ok | 0.086 | 2.85 (fin_exile_play_grants[16]/priority/search) | boards=502, trigger_sources=53, plans=107, simulations=80, cap_hits=80 | 1050843778 |
| fin_casting | fin_town_affinity_pricing | ok | 0.085 | 4.55 (fin_town_affinity_pricing[16]/fate-target/search) | boards=708, trigger_sources=19, plans=156, simulations=64, cap_hits=64 | 911082643 |
| fin_faces | gogo-ping-copies | ok | 0.124 | 6.72 (gogo-ping-copies[16]/last-copy/search) | boards=785, plans=87, simulations=76, cap_hits=76 | 1731745319 |
| fin_faces | phoenix-graveyard-targets | ok | 0.074 | 2.10 (phoenix-graveyard-targets[16]/first-target/search) | boards=385, trigger_sources=215, plans=50, simulations=68, cap_hits=68 | 693780362 |
| fin_faces | sin-land-copies | ok | 0.058 | 0.99 (sin-land-copies[16]/priority/search) | boards=350, trigger_sources=5, plans=8, simulations=8, cap_hits=8 | 535299362 |
| fin_faces | esper-terra-saga-copies | ok | 0.098 | 2.64 (esper-terra-saga-copies[16]/chapter-burst/search) | boards=393, trigger_sources=4032, plans=14, simulations=16, cap_hits=16 | 1314025180 |
| fin_faces | knights-of-round-combat | ok | 0.051 | 0.44 (knights-of-round-combat[16]/last-attacker/search) | boards=123, trigger_sources=6, plans=6, simulations=8, cap_hits=8 | 507577680 |
| fin_faces | kefka-hand-choices | ok | 0.063 | 1.82 (kefka-hand-choices[16]/discard-seat-1/search) | boards=407, trigger_sources=128, plans=77, simulations=64, cap_hits=64 | 722446328 |
| fin_faces | sephiroth-emblem-deaths | ok | 0.072 | 1.11 (sephiroth-emblem-deaths[16]/emblem-drains/search) | boards=172, trigger_sources=760, plans=7, simulations=68, cap_hits=68 | 725880488 |
| fin_faces | bahamut-mega-flare | ok | 0.052 | 0.33 (bahamut-mega-flare[16]/resolution/search) | boards=93, plans=7, simulations=8, cap_hits=8 | 451222376 |
| fin_faces | clive-red-devotion | ok | 0.049 | 0.60 (clive-red-devotion[16]/priority/search) | boards=175, trigger_sources=35, plans=18, simulations=12, cap_hits=12 | 487017818 |
| fin_faces | firion-equipment-copies | ok | 0.159 | 13.62 (firion-equipment-copies[16]/equip-pricing/search) | boards=530, trigger_sources=34, plans=127, simulations=72, cap_hits=72 | 2009483036 |
| fin_equipment | beatrix-equipment-attach | ok | 0.077 | 2.41 (beatrix-equipment-attach[16]/target/search) | boards=176, trigger_sources=8, plans=42, simulations=68, cap_hits=68 | 852230417 |
| fin_equipment | quina-doubled-tokens | ok | 0.097 | 5.37 (quina-doubled-tokens[16]/last-job-select/search) | boards=227, plans=12, simulations=16, cap_hits=16 | 1217491413 |
| fin_equipment | masamune-emblem-deaths | ok | 0.064 | 0.99 (masamune-emblem-deaths[16]/priority/search) | boards=106, trigger_sources=2176, plans=22, simulations=16, cap_hits=16 | 631383991 |
| fin_equipment | adamantoise-damage-redirect | ok | 0.049 | 0.66 (adamantoise-damage-redirect[16]/damage/search) | boards=89, trigger_sources=172, plans=7, simulations=8, cap_hits=8 | 502362213 |
| fin_equipment | ultima-blight-lands | ok | 0.123 | 13.51 (ultima-blight-lands[16]/blight-target/search) | calls=222, states=144, max_plan_calls=26, boards=309, trigger_sources=3, plans=53, simulations=76, cap_hits=76 | 1691766108 |
| fin_equipment | zack-fair-equipment-lki | ok | 0.100 | 5.51 (zack-fair-equipment-lki[16]/recipient/search) | boards=625, plans=122, simulations=68, cap_hits=68 | 1254160920 |
| fin_equipment | cloud-equip-discount | ok | 0.090 | 4.85 (cloud-equip-discount[16]/equip-target/search) | boards=487, plans=135, simulations=72, cap_hits=72 | 1077857598 |
| fin_equipment | magitek-crew-choices | ok | 0.052 | 0.77 (magitek-crew-choices[16]/excess-crew/search) | boards=53, plans=27, simulations=64, cap_hits=64 | 546812333 |
| fin_equipment | darkness-crystal-exile | ok | 0.075 | 2.63 (darkness-crystal-exile[16]/exile-target/search) | boards=1038, trigger_sources=112, plans=124, simulations=64, cap_hits=64 | 746602402 |
| fin_equipment | machinist-arsenal-artifacts | ok | 0.052 | 1.01 (machinist-arsenal-artifacts[16]/attack/search) | boards=128, plans=7, simulations=8, cap_hits=8 | 572465762 |
| fin_history | cloud-equipment-triggers | ok | 0.081 | 3.85 (cloud-equipment-triggers[16]/priority/search) | boards=648, trigger_sources=128, plans=180, simulations=128, cap_hits=128 | 1018949254 |
| fin_history | ether-mana-search | ok | 0.076 | 2.66 (ether-mana-search[16]/priority/search) | calls=1567, states=451, max_plan_calls=16, boards=85, plans=280, simulations=32, cap_hits=32 | 816004204 |
| fin_history | cid-artificer-layers | ok | 0.075 | 1.41 (cid-artificer-layers[16]/after-land/search) | boards=129, trigger_sources=14, plans=28, simulations=16, cap_hits=16 | 751890044 |
| fin_history | fin-live-count-statics | ok | 0.124 | 7.18 (fin-live-count-statics[16]/priority/search) | boards=264, plans=137, simulations=84, cap_hits=84 | 1444994118 |
| fin_history | bartz-bird-damage | ok | 0.053 | 0.53 (bartz-bird-damage[16]/priority/search) | boards=85, trigger_sources=54, plans=15, simulations=12, cap_hits=12 | 543573181 |
| fin_history | aerith-minwu-lifelink | ok | 0.062 | 1.14 (aerith-minwu-lifelink[16]/order-triggers/search) | boards=728, trigger_sources=515, plans=6, simulations=144, cap_hits=144 | 595775202 |
| fin_history | cactuar-tifa-power | ok | 0.049 | 0.48 (cactuar-tifa-power[16]/priority/search) | boards=135, trigger_sources=13, plans=8, simulations=12, cap_hits=12 | 482936206 |
| hob_history | storied-bifur-dwarves | ok | 0.111 | 8.14 (storied-bifur-dwarves[16]/priority/search) | boards=140, trigger_sources=2490, plans=81, simulations=76, cap_hits=76 | 1400861125 |
| hob_history | dain-attack-tax | ok | 0.062 | 0.68 (dain-attack-tax[8]/joint-tax/search) | boards=133, plans=15, simulations=12, cap_hits=12 | 665200320 |
| hob_history | bolgs-company-goblin-payment | ok | 0.245 | 29.28 (bolgs-company-goblin-payment[16]/priority/search) | calls=425, states=425, max_plan_calls=1, boards=848, trigger_sources=1, coupled_forks=3040, plans=11, simulations=64, cap_hits=64 | 3160579889 |
| hob_history | kili-mauler-equip-pricing | ok | 0.087 | 4.22 (kili-mauler-equip-pricing[16]/equip-target/search) | boards=202, trigger_sources=1, plans=125, simulations=72, cap_hits=72 | 972903593 |
| hob_history | elrond-mana-triggers-and-bee-wipe | ok | 0.099 | 9.01 (elrond-mana-triggers-and-bee-wipe[16]/choose-x/search) | boards=649, trigger_sources=3160, plans=95, simulations=72, cap_hits=72 | 1215563326 |
| hob_history | gollum-modes-and-key-legendaries | ok | 0.086 | 3.68 (gollum-modes-and-key-legendaries[16]/namesakes/search) | boards=413, trigger_sources=2197, plans=100, simulations=64, cap_hits=64 | 879048774 |
| sos | colorstorm-stallion | ok | 0.050 | 0.79 (colorstorm-stallion[4]/order-triggers/search) | boards=328, trigger_sources=352, plans=6, simulations=64, cap_hits=64 | 564193733 |
| sos | emeritus-graveyard-exile | ok | 0.074 | 3.56 (emeritus-graveyard-exile[16]/exile-last/search) | boards=1385, trigger_sources=19, simulations=100, cap_hits=100 | 924479672 |
| sos | tester-tangential-x | ok | 0.052 | 1.57 (tester-tangential-x[16]/choose-x/search) | boards=335, trigger_sources=8, plans=38, simulations=72, cap_hits=72 | 542286129 |
| sos | spiritcall-token-batch | ok | 0.060 | 0.62 (spiritcall-token-batch[16]/order-triggers/search) | boards=168, trigger_sources=122, plans=6, simulations=16, cap_hits=16 | 610546699 |
| sos | archaic-twobrid-converge | ok | 0.077 | 1.61 (archaic-twobrid-converge[4]/post-hybrid/search) | calls=2419, states=1916, max_plan_calls=30, boards=114, trigger_sources=22, plans=216, simulations=24, cap_hits=24 | 713007095 |
| sos | infusion-life-history | ok | 0.090 | 4.08 (infusion-life-history[16]/resolution/search) | boards=389, trigger_sources=77, plans=7, simulations=8, cap_hits=8 | 1193432838 |
| msh_final | worlds-within-worlds | ok | 0.076 | 2.24 (worlds-within-worlds[16]/priority/search) | boards=234, trigger_sources=2, plans=106, simulations=68, cap_hits=68 | 846531603 |
| msh_final | zemo-boast | ok | 0.125 | 5.47 (zemo-boast[16]/cast-copy/search) | boards=998, trigger_sources=678, plans=222, simulations=72, cap_hits=72 | 1407444966 |
| msh_final | ant-man-counters | ok | 0.074 | 3.78 (ant-man-counters[16]/choose-count/search) | boards=1150, trigger_sources=104, plans=132, simulations=68, cap_hits=68 | 743900367 |
| msh_final | serum-equipment | ok | 0.074 | 2.04 (serum-equipment[16]/equipment-targets/search) | boards=173, trigger_sources=5, plans=11, simulations=68, cap_hits=64 | 748624332 |
| msh_final | ultron-copies | ok | 0.137 | 7.16 (ultron-copies[16]/animated-copies/search) | boards=152, trigger_sources=48, plans=22, simulations=12, cap_hits=12 | 1844290350 |
| msh_final | speedball-retarget | ok | 0.074 | 2.87 (speedball-retarget[16]/retarget-first/search) | boards=811, trigger_sources=60, plans=60, simulations=68, cap_hits=68 | 912193844 |
| msh_final | marvel-armor-grants | ok | 0.224 | 20.60 (marvel-armor-grants[16]/priority/search) | boards=400, trigger_sources=116, plans=825, simulations=184, cap_hits=183 | 3276068189 |
| msh_final | klaw-reveal | ok | 0.062 | 1.13 (klaw-reveal[16]/choose-discard/search) | boards=281, trigger_sources=36, plans=36, simulations=64, cap_hits=64 | 641758393 |
| msh_final | civil-war-targets | ok | 0.077 | 2.66 (civil-war-targets[16]/first-target/search) | boards=818, trigger_sources=7, plans=60, simulations=68, cap_hits=68 | 962462299 |
| msh_final | namor-merfolk | ok | 0.052 | 0.72 (namor-merfolk[16]/priority/search) | boards=136, trigger_sources=16, plans=16, simulations=12, cap_hits=12 | 493275929 |
| tmt | tmt-sneak-blockers | ok | 0.075 | 5.52 (tmt-sneak-blockers[16]/return-attacker/search) | boards=1615, plans=64, simulations=64, cap_hits=64 | 872842461 |
| tmt | tmt-mutagen-board | ok | 0.063 | 5.88 (tmt-mutagen-board[16]/priority/search) | boards=563, trigger_sources=1, plans=126, simulations=68, cap_hits=68 | 654717998 |
| tmt | tmt-weirdness-combat | ok | 0.086 | 3.87 (tmt-weirdness-combat[16]/second-blocker/search) | boards=918, trigger_sources=1, plans=60, simulations=68, cap_hits=68 | 1021200968 |
| tmt | tmt-ooze-wipe | ok | 0.062 | 0.61 (tmt-ooze-wipe[16]/resolution-entry/search) | boards=328, trigger_sources=158, plans=11, simulations=64, cap_hits=64 | 645705319 |
| tmt | tmt-improvised-arsenal-copies | ok | 0.139 | 21.37 (tmt-improvised-arsenal-copies[16]/priority/search) | boards=671, plans=398, simulations=140, cap_hits=140 | 1984059448 |
| tmt | tmt-don-raph-affinity | ok | 0.077 | 2.57 (tmt-don-raph-affinity[16]/stacked-grants/search) | boards=190, trigger_sources=32, plans=22, simulations=12, cap_hits=12 | 929872283 |
| tmt | tmt-michelangelo-technique-select | ok | 0.052 | 1.18 (tmt-michelangelo-technique-select[8]/look-and-select/search) | boards=740, simulations=36, cap_hits=36 | 463620397 |
| tmt | tmt-rat-king-sac-three | ok | 0.069 | 2.04 (tmt-rat-king-sac-three[16]/sacrifice-1/search) | boards=434, trigger_sources=174, plans=68, simulations=68, cap_hits=68 | 835328304 |
| tmt | tmt-prehistoric-pet-skulk | ok | 0.076 | 3.80 (tmt-prehistoric-pet-skulk[16]/widest-blocker/search) | boards=642, plans=60, simulations=64, cap_hits=64 | 722991752 |
| spm | sinister-six-targets | ok | 0.074 | 1.43 (sinister-six-targets[16]/target-3/search) | boards=459, plans=32, simulations=36, cap_hits=36 | 929957347 |
| spm | spider-ham-lords | ok | 0.052 | 0.72 (spider-ham-lords[16]/priority/search) | boards=55, plans=6, simulations=8, cap_hits=8 | 433904670 |
| spm | anti-venom-great-power-combat | ok | 0.051 | 0.57 (anti-venom-great-power-combat[16]/damage/search) | boards=238, plans=7, simulations=8, cap_hits=8 | 422870371 |
| spm | electro-unspent-mana | ok | 0.062 | 1.84 (electro-unspent-mana[16]/choose-x/search) | boards=731, trigger_sources=36, plans=76, simulations=72, cap_hits=72 | 591564792 |
| spm_final | impostor-riot | ok | 0.073 | 0.87 (impostor-riot[16]/first-riot/search) | boards=328, trigger_sources=12, plans=6, simulations=64, cap_hits=64 | 749129553 |
| spm_final | ultimate-counters | ok | 0.127 | 9.77 (ultimate-counters[16]/first-counter/search) | calls=13675, states=10059, max_plan_calls=69, boards=138, plans=188, simulations=64, cap_hits=64 | 1587802243 |
| spm_final | web-watch-convoke | ok | 0.099 | 6.85 (web-watch-convoke[16]/two-top-routes/search) | calls=570, states=439, max_plan_calls=5, boards=437, trigger_sources=4, plans=1084, simulations=80, cap_hits=80 | 1195548196 |
| spm_final | superior-black-cat | ok | 0.121 | 13.31 (superior-black-cat[16]/graveyard-copy/search) | boards=2248, plans=150, simulations=132, cap_hits=132 | 1680943378 |
| spm_final | kraven-friendly-wipe | ok | 0.047 | 0.37 (kraven-friendly-wipe[16]/resolution/search) | boards=116, trigger_sources=8, plans=7, simulations=8, cap_hits=8 | 396843746 |
| spm_final | maximum-carnage-attack | ok | 0.060 | 1.99 (maximum-carnage-attack[16]/attack/search) | boards=459, trigger_sources=52, plans=12, simulations=12, cap_hits=12 | 608684358 |
| ecl | morcant-elves | ok | 0.109 | 1.79 (morcant-elves[16]/tap-1/search) | boards=206, trigger_sources=42, plans=110, simulations=132, cap_hits=132 | 1243488748 |
| ecl | rhys-counters | ok | 0.061 | 0.94 (rhys-counters[16]/first-removal/search) | boards=121, trigger_sources=1, plans=14, simulations=68, cap_hits=68 | 534213162 |
| ecl | prismabasher-targets | ok | 0.110 | 2.74 (prismabasher-targets[16]/target-4/search) | boards=455, trigger_sources=7, plans=66, simulations=88, cap_hits=88 | 1446436861 |
| ecl | vivid-hand-prices | ok | 0.059 | 0.86 (vivid-hand-prices[16]/priority/search) | boards=64, plans=23, simulations=20, cap_hits=20 | 531021502 |
| ecl | blight-behold-costs | ok | 0.098 | 5.01 (blight-behold-costs[16]/blight/search) | boards=251, trigger_sources=11, plans=142, simulations=72, cap_hits=72 | 1217487977 |
| dft | dft-insect-wipe | ok | 0.052 | 0.69 (dft-insect-wipe[4]/death-triggers/search) | boards=376, trigger_sources=163, plans=7, simulations=64, cap_hits=64 | 573048447 |
| dft | dft-pilot-payment | ok | 0.084 | 1.45 (dft-pilot-payment[16]/saddle/search) | boards=62, trigger_sources=62, plans=18, simulations=76, cap_hits=76 | 888868058 |
| dft | dft-vanilla-payment | ok | 0.062 | 1.09 (dft-vanilla-payment[16]/saddle/search) | boards=54, trigger_sources=62, plans=17, simulations=76, cap_hits=76 | 751595817 |
| dft | dft-speed-board | ok | 0.094 | 1.50 (dft-speed-board[16]/resolution-harrier/search) | boards=98, trigger_sources=28, plans=53, simulations=20, cap_hits=20 | 881987016 |
| dft | dft-discard-batch | ok | 0.052 | 0.30 (dft-discard-batch[16]/resolution/search) | boards=167, trigger_sources=143, plans=9, simulations=8, cap_hits=8 | 438395354 |
| dft | dft-end-step-untap | ok | 0.063 | 0.52 (dft-end-step-untap[16]/resolution-beastrider/search) | boards=105, trigger_sources=226, plans=7, simulations=8, cap_hits=8 | 581389956 |
| eoe | eoe-routes | ok | 0.075 | 4.49 (eoe-routes[16]/priority/search) | boards=408, trigger_sources=22, plans=109, simulations=36, cap_hits=36 | 891762303 |
| eoe | eoe-warp | ok | 0.089 | 3.21 (eoe-warp[16]/priority/search) | boards=416, trigger_sources=33, plans=93, simulations=64, cap_hits=64 | 1081480175 |
| eoe | eoe-station | ok | 0.120 | 5.37 (eoe-station[16]/continuation/search) | calls=13, states=12, max_plan_calls=6, boards=229, plans=163, simulations=84, cap_hits=84 | 1674917933 |
| eoe | eoe-second | ok | 0.062 | 0.94 (eoe-second[16]/continuation/search) | boards=334, trigger_sources=271, plans=16, simulations=68, cap_hits=68 | 711248750 |
| eoe | eoe-targets | ok | 0.133 | 9.14 (eoe-targets[16]/continuation/search) | boards=421, trigger_sources=17, plans=165, simulations=84, cap_hits=84 | 1745036528 |
| eoe | eoe-names | ok | 0.076 | 1.82 (eoe-names[16]/priority/search) | boards=191, trigger_sources=15, plans=104, simulations=28, cap_hits=28 | 786968394 |
| eoe | eoe-loot | ok | 0.146 | 6.12 (eoe-loot[16]/navigator-loot/search) | boards=694, trigger_sources=1073, plans=217, simulations=76, cap_hits=76 | 1906209642 |
| ecl_2 | evoke-hybrid-hand | ok | 0.064 | 2.45 (evoke-hybrid-hand[16]/priority/search) | calls=645, states=372, max_plan_calls=21, boards=85, trigger_sources=6, plans=113, simulations=28, cap_hits=28 | 706334873 |
| ecl_2 | behold-three-flashback | ok | 0.118 | 3.27 (behold-three-flashback[16]/behold-1/search) | boards=179, trigger_sources=19, plans=134, simulations=76, cap_hits=76 | 1411799595 |
| ecl_2 | convoke-tap-statics | ok | 0.123 | 12.30 (convoke-tap-statics[16]/payment/search) | calls=2027, states=1276, max_plan_calls=15, boards=319, plans=220, simulations=88, cap_hits=88 | 1579213141 |
| ecl_2 | wither-combat-batch | ok | 0.064 | 1.14 (wither-combat-batch[16]/damage/search) | boards=105, trigger_sources=6, plans=24, simulations=12, cap_hits=12 | 655184852 |
| ecl_2 | bloodline-bidding-board | ok | 0.062 | 1.00 (bloodline-bidding-board[16]/choose-type/search) | boards=128, trigger_sources=384, plans=20, simulations=24, cap_hits=24 | 578765015 |
| dft_second | dft-mendicant-chain | ok | 0.101 | 2.14 (dft-mendicant-chain[16]/priority/search) | boards=191, trigger_sources=2217, plans=20, simulations=12, cap_hits=12 | 1211820524 |
| dft_second | dft-redshift-exhaust | ok | 0.151 | 13.88 (dft-redshift-exhaust[16]/priority/search) | calls=871, states=659, max_plan_calls=8, boards=210, plans=390, simulations=68, cap_hits=68 | 2000786759 |
| dft_second | dft-samut-speed | ok | 0.087 | 1.98 (dft-samut-speed[16]/priority-speed-1/search) | boards=311, trigger_sources=26, plans=53, simulations=24, cap_hits=24 | 909504360 |
| dft_second | dft-howlsquad-combats | ok | 0.236 | 10.08 (dft-howlsquad-combats[16]/boc-order/search) | calls=47, states=29, max_plan_calls=3, boards=328, trigger_sources=1535, plans=39, simulations=64, cap_hits=64 | 3551570912 |
| dft_second | dft-skycycle-division | ok | 0.076 | 1.82 (dft-skycycle-division[16]/target-1/search) | boards=107, trigger_sources=204, plans=54, simulations=64, cap_hits=64 | 787658654 |
| dft_second | dft-howler-triggers | ok | 0.074 | 1.08 (dft-howler-triggers[16]/first-strike-draws/search) | boards=328, trigger_sources=7, plans=8, simulations=64, cap_hits=64 | 869515792 |
| dft_second | dft-repurposing-search | ok | 0.099 | 4.22 (dft-repurposing-search[16]/library-search/search) | calls=1, states=1, max_plan_calls=1, boards=801, trigger_sources=76, plans=115, simulations=68, cap_hits=68 | 1079515485 |
| dft_second | dft-glidecar-taps | ok | 0.077 | 1.43 (dft-glidecar-taps[16]/tap-1/search) | boards=127, plans=88, simulations=64, cap_hits=64 | 822598169 |
