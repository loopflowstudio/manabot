//! Constructed game workloads through the same measurement layers. Recipes use
//! catalog cards; checkpoints are reached by ordinary actions with trivial
//! skipping enabled. Setup and restoration are outside each timed operation.
//! JSON lines retain deterministic work beside the median of three timings.
//! `--allocations` instead counts one operation per row, without timing it;
//! setup and forks remain outside the counted region.
#[path = "bench_states/hob.rs"]
mod hob;
#[path = "bench_states/vow.rs"]
mod vow;

use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
        observation::Observation,
        observation_encoder::{relation_count, ObservationEncoderConfig},
        observation_layout::configured_arrays,
        observation_rows::PackedRows,
        player_policy::PlayerPolicy,
        vector_env::VectorEnv,
    },
    allocator, benchmark_layers, benchmark_payments,
    cards::content_pack::default_content_pack,
    flow::{event::GameEvent, turn::StepKind},
    state::{
        game_object::{AttachmentTarget, PlayerId, Target},
        permanent::CounterKind,
        player::{GameSetup, ManaFloats, PlayerConfig},
        predicate::GraveyardArrival,
        zone::ZoneType,
    },
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, hint::black_box, sync::Mutex, time::Instant};

const STATES: &[(&str, &str)] = &[
    ("web-slinging-payment", "Spider-Man, Web-Slinger beside a Plains and N ready Llanowar Elves; inspect the mana offers while a tapped return is owed"),
    ("mayhem-graveyard", "N Spider-Islanders in the graveyard, every other copy discarded this turn, with mana for mayhem"),
    ("skyward-modified", "N Skyward Spiders with no counters or attachments; every flying condition checks modified on a cold board"),
    ("hone-equipment", "Dwalin beside N creatures each carrying honed Equipment, including Sting; priority action scans grow faster than N even with ordinary Equipment"),
    ("inside-information", "Inside Information exiles N mixed opposing cards (N >= 4) at four life; land and life-payment offers widen the grant-window search"),
    ("burglars-plot", "Bilbo's Adventure chooses two permanents sharing a card type among N mixed nonlands (N >= 4)"),
    ("staff-prowess", "Crash Through beside N Guttersnipes each wearing a Wizard's Staff; order 4N triggers, with a search rollout for each offer in each world. Defaults 1,2,4"),
    ("thorin-equipment", "Thorin enters beside six creatures and N Equipment; search widens at each sequential Equipment pick"),
    ("thranduil-elves", "Thranduil inherits abilities from N graveyard Elves (N >= 2); Soul-Guide Lantern exiles a donor; search widens before and after the move"),
    ("forest-gate", "Through the Forest Gate selects N distinct lands among twenty beside two landfall observers (1..20)"),
    ("last-light", "Last Light of Durin's Day searches a library with N distinct Dragons, then the hand"),
    ("getaway-barrel", "Getaway Barrel reveals a library of N cards (1..13), finds a creature and randomly bottoms the rest"),
    ("part-in-friendship", "Part in Friendship reveals a creature at depth N and randomly bottoms the preceding cards"),
    ("riddles-piles", "Riddles in the Dark splits four cards each of five ways, determinizing N worlds per split"),
    ("settle-wreckage", "Settle the Wreckage exiles N attackers and puts N tapped basics onto the battlefield beside two landfall observers"),
    ("orcrist-treasures", "Orcrist on Gray Ogre hits a player beside N Advisors, Fateful Discovery and Ravenhill Flock"),
    ("bard-draw-chain", "Prosperity for X = N under Bard, King of Dale and Eruth, Tormented Prophet; every draw, and each draw Bard's replacement makes, chooses between the two replacements"),
    ("amass-army-choice", "Rage into the Valley amasses Goblins 2 among N Goblin Armies with distinct counter counts"),
    ("along-crooked-way-mass-exile", "Lantern of the Lost exiles N creature cards from the graveyard under Along the Crooked Way; N leave-graveyard triggers each amass Goblins 1"),
    ("head-of-hunt-wrath", "Day of Judgment beside Head of the Hunt destroys N distinct opposing creatures; each is exiled instead and makes a reflexive Wolf"),
    ("gandalf-spark-division", "Gandalf, Spark Starter enters facing N distinct opposing creatures; choose up to three targets, then divide 3 damage"),
    ("eagles-kicked-bounce", "Kicked The Eagles Are Coming! returns N distinct creatures beside Bard, King of Dale; the next upkeep makes 2N Bird Soldiers"),
    ("disturb-offers", "N graveyard cards cycling five disturb Auras, eight creatures and mana for each back face"),
    ("rallier-attack", "N Militia Ralliers, N Gray Ogres and two Flamewake Phoenixes declaring attackers"),
    ("katilda-protection", "Katilda and her disturbed Aura among N Spirits, facing N Vampires and Changelings plus Olivia Voldaren"),
    ("comber-aura", "Radiant Grace targets Brine Comber under two Brinebound Gifts, Ghastly Mimicry and N Hallowed Hauntings; resolve a Spirit Cleric trigger beside two Nurturing Presences. Each Haunting grants flying and vigilance to the same five creatures at priority"),
    ("fleeting-exile", "Fleeting Spirit pays with three sequential picks among N distinct graveyard cards"),
    ("exploit-watchers", "Rot-Tide Gargantua exploits among N Zombies beside Skull Skaab, two Headless Riders and Necroduality"),
    ("training-attack", "Torens, Savior, Cloaked Cadet, a 5/5 and N training Soldiers attack together"),
    ("initiate-payment", "Hopeful Initiate removes two counters from among N creatures"),
    ("crawler-exile", "Patchwork Crawler has the activated abilities of N linked creature cards, distinct through N=16"),
    ("necroduality-copies", "Two Necrodualities copy each of N Wretched Throngs beside Archghoul and Headless Rider"),
    ("pummeler-blockers", "N Gray Ogres under two Gratuitous Violences block a six-counter Magma Pummeler"),
    ("window-attack", "N Gray Ogres attack into N Boarded Windows, each giving every attacker -1/-0"),
    ("syncopate-payment", "Syncopate with X = N counters its caster's own Gray Ogre; pay {X} from N Islands and N Honored Heirlooms"),
    ("survey-selection", "Cartographer's Survey sees min(N, 7) slow and basic lands among its seven cards beside Crawling Infestation"),
    ("swarm-attack", "Screaming Swarm, Dawnhart Disciple and N Gray Ogres attack beside Crawling Infestation; the Swarm mills that many"),
    ("cathars-targets", "Arm the Cathars chooses three distinct targets among N Gray Ogres"),
    ("cleave-hand", "N cleave cards in hand cycling Fierce Retribution, Lantern Flare, Alchemist's Retrieval, Wash Away and Path of Peril, eight lands, four creatures per side and a floating pool; every card offers both profiles"),
    ("prowler-exile", "The four Cemetery creatures with N exiled cards cycling every card type linked among them, and a hand of each type; spell-cost pricing reads the links"),
    ("toxrill-slime", "Toxrill facing N opposing creatures with distinct slime counts; the end step adds one to each, kills some and makes a Slug for each"),
    ("grolnok-croak", "Grolnok and N owned permanent cards in exile with croak counters; every exiled card is a play offer"),
    ("kaya-tokens", "Kaya's −6 under its −2 doubling record exiles N cards across both graveyards for 2N Spirits"),
    ("dollhouse-constructs", "Dollhouse of Horrors after N activations, each Construct copying a creature card and counting every Construct, with N creature cards left to exile"),
    ("blood-payment", "Restless Bloodseeker, N Blood, N cards in hand and one graveyard Falkenrath Forebear; reserve two Blood"),
    ("forebear-graveyard", "Same Blood payment with N graveyard Falkenrath Forebears"),
    ("blood-listeners", "Sacrifice a Blood among N Gluttonous Guests beside Blood Hypnotist, Sanguine Statuette, Welcoming Vampire and Voldaren Bloodcaster"),
    ("olivia-grants", "Edgar and N Bloodsworn Squires, one transformed, each carrying Olivia's state trigger and a Gift of Fangs"),
    ("dominating-vampire", "Dominating Vampire enters beside N Vampires facing N Gray Ogres; enumerate targets within its dynamic mana-value limit"),
    ("voldaren-estates", "N Voldaren Estates and N Vampires, with a Vampire and a colored non-Vampire in hand"),
    ("krothuss-attack", "Krothuss, Olivia and Alluring Suitor attack with N other creatures into an opposing planeswalker; choose the defender for an entering attacker"),
    ("authority-entry", "Authority of the Consuls beside N creatures; Rise of the Dark Realms returns N opposing creatures"),
    ("duplicate-lands", "Forest + Airship Engine Room; interchangeable sources, unpayable Sokka"),
    ("herbalist", "Forest + Hermitic Herbalist; modal and Lesson-only output"),
    ("paid-filter", "Forest + Prophetic Prism; nested unpayable payment"),
    ("counted-tap", "Forest, Supportive Parents, Compassionate Healer; counted tap scans stop once a single use is funded. Residual rollout replanning spans changing tapped resources and saved callers; sharing answers across steps needs a separate cache/invalidation design"),
    ("waterbend-x", "Forest, Katara, Bender's Waterskin, Herbalist; one payment per X"),
    ("kuruk-waterbend", "Avatar Kuruk, Islands and Swamps, then Gran-Gran, Ty Lee and Spirits as space permits. Ty Lee keeps an opposing Gray Ogre tapped. N untapped sources at priority, N+1 after playing a Swamp. Exhaust costs Waterbend {20}"),
    ("kuruk-waterbend-ozai", "Same sources as kuruk-waterbend, with opposing Ozai, the Phoenix King, whose abilities depend on unspent mana. Defaults 4,6,8"),
    ("duplicate-creatures", "Gray Ogre on both sides; attack, block and damage checkpoints"),
    ("herald-healthy", "Same battlefield as herald-statics, with both seats at starting life"),
    ("herald-statics", "One Herald of Eternal Dawn per seat among a growing cycle of static abilities; protection checks during combat"),
    ("duplicate-tokens", "Ally tokens on both sides; observation and combat rows"),
    ("diverse-mana", "cycle of seven modal/fixed/filter/restricted sources; diversity saturates at seven. Avoids counted-tap scans on ordinary activations; residual nested-filter branches need an exact bound accounting for upfront spending purposes and saved outputs"),
    ("restricted-filter", "Tea Shop, Hideout, Herbalist + Prism; expensive nested filters; defaults 2,3,4. Repeats three restrictions. Residual branch pruning must keep restricted mana that can fund a filter but not the parent; subtracting fees from gross output is not a safe bound"),
    ("distinct-restrictions", "2/3/4 pairwise-distinct restrictions + paid Prism: Powerstone, Tea Shop, Hideout, Herbalist. Catalog maximum four; cannot construct arbitrary N or claim 2^(N+1) growth. Nested filters retain the same pruning limitation as restricted-filter"),
    ("counted-buffs", "N Tempest Djinn and Blanchwood Armor buffs across both seats, over sixteen basic lands"),
    ("diverse-statics", "White Lotus Reinforcements, Earth King's Lieutenant, Kyoshi Warriors, Badgermole Cub; diversity saturates at four"),
    ("control-auras", "Each Confiscate controls one opposing Gray Ogre"),
    ("joraga-blocks", "Joraga Invocation on a mixed flying and ground attack against reach and ground blockers"),
    ("quality-targets", "Eight targeting spells against a battlefield of Knights, Elenda and ordinary creatures"),
    ("attachments", "Gray Ogre + Kyoshi Battle Fan + Avatar Destiny, attached, with counters"),
    ("face-down", "N manifests from the library beside N Gray Ogres on both sides; hidden-card aliases in observation, combat and search"),
    ("triggers", "many Airbender Ascensions; Ally enters, ordering checkpoint"),
    ("hare-apparent", "One entering Hare Apparent creates N Rabbits beside N other Hares"),
    ("collector-food", "N Cat Collectors and N Foods; resolve one Food and order first-gain triggers"),
    ("angel-life-gain", "Food's gain under N Angels of Vitality, including the last choice that commits the batch"),
    ("giada-entry", "Rise of the Dark Realms returns N Angels under four Giadas and Sakashima, including the last choice that commits the batch"),
    ("banner-choice", "Banner of Kinship enters beside N Elves and offers every creature type in two decisions"),
    ("mixed-life-gain", "Same Food activation with N listeners cycling Cat Collector, Fiendish Panda, Vanguard Seraph and Exemplar of Light"),
    ("fumigate-panda", "Fumigate destroys Panda and N Ogres, leaves N indestructible Oozes, then offers eligible graveyard targets within Panda's last power. Pre-batch listener checks grow quadratically across the departures"),
    ("venom-team", "Venom Connoisseur with N Gray Ogres and two entering Allies; resolve the second ability and grant the whole team deathtouch"),
    ("karn-twobrid", "Karn announces its five hybrid symbols with basic lands in all five colors and N spare Forests"),
    ("loot-variable-mana", "Loot and N creatures with repeated and distinct powers competing to fund a cast"),
    ("molten-mountains", "A prepared Pyre Rhymer and N Mountains; Molten Tide's bonus applies throughout the next payment"),
    ("uldaros-graveyard", "Cast Uldaros and weigh up to one target per card type amid N graveyard cards"),
    ("thalia-omnipresence", "N cards in hand, Omnipresence and an opposing Thalia; free routes still owe a spell tax"),
    ("tam-proliferate", "Tam, two planeswalker types and N creatures with two counter kinds"),
    ("extrapolate-sideboard", "Extrapolate choosing two distinct names from the sideboard and handing the reveal to the opponent"),
    ("hall-of-echoes", "Hall of Echoes chooses among N creatures, then becomes a legendary copy without opening a legend choice"),
    ("karn-batch-entry", "Return to the Light Realms returns Karn with N entry-trigger creatures and counter replacements"),
    ("return-auras", "Return to the Light Realms bringing back N Auras with legal attachments on the existing battlefield"),
    ("behold-hand-board", "Theorist's Sanctum entering with one Jace in hand, one already on the board and N creatures in hand and on the board"),
    ("warrior-equip-counters", "Warrior's Blades targeting N creatures with mixed +1/+1 counts and one available mana"),
    ("blast-discard", "Incinerating Blast damages an Ogre; N individually selectable cards remain in hand beside decline"),
    ("myojin-discard", "Myojin of Night's Reach makes an opponent simultaneously discard N Wilt-Leaf Lieges and N Gray Ogres"),
    ("lathril-elves", "Lathril and N other untapped Elves with distinct +1/+1 counter counts; the planner checks a complete payment per next tap. Defaults 10,11,12"),
    ("entry-cascade", "Arahbo, Impact Tremors, Doubling Season, Gratuitous Violence and Goblin Oriflamme beside N creatures cycling Helpful Hunter, Ajani's Pridemate, Hinterland Sanctifier, Felidar Savior and Fog Bank; a Cat token's entry orders Tremors and N/5 Sanctifiers, whose life gains trigger every Pridemate (rules-quadratic); Fog Bank's prevention competes with Violence's doubling in combat"),
    ("storm-copies", "Thousand-Year Storm after N earlier Pillar Launch casts, with 2N creatures available for each copy"),
    ("entry-choices", "N Secluded Courtyards with distinct chosen creature types beside up to 8 differently chosen Heraldic Banners and Adaptive Automatons; payment restrictions and layer evaluation"),
    ("changeling-anthems", "N Three Tree Mascots (Changeling) per side under up to 8 differently chosen Adaptive Automatons and Ballyrush Banneret"),
    ("genesis-wave", "Genesis Wave cast for X = N over N+3 Forests; X-cost offer, top-N library reveal/selection and simultaneous battlefield/graveyard split"),
    ("ventmaw-pools", "N attacking Savage Ventmaws floating N EndOfTurn {R}{R}{R}{G}{G}{G} pools alongside lands and spells in hand"),
    ("mixed-pools", "Savage Ventmaw (EndOfTurn), Firebending Student (EndOfCombat), Mountain (Step), Pyromancer's Goggles (CopySpell), Carnelian Orb of Dragonkind (SpellGainsKeyword) and Animal Attendant beside N Prophetic Prisms; mixed expiry and spend-effect classes in payment search"),
    ("zones", "large hands/graveyards and a stack of Pillar Launch spells; target choices"),
    ("mixed", "Gray Ogre + cycle of statics and mana sources on both sides; avoids ordinary-activation tap scans. Residual many-small-plan rollout cost needs cross-step payment caching keyed by resources, pools, life and saved obligations; not a per-plan explosion"),
    ("choices", "Azula Always Lies modes and targets; Joo Dee chosen sacrifice among many creatures"),
    ("names", "The Rise of Sozin chapter II; catalog-wide bounded naming groups beside a large graveyard"),
    ("convoke-duplicates", "Guardian of Vitu-Ghazi + Appeal to Eirdu; one convoke offer covers N identical Guardians beside N Forests"),
    ("convoke-diverse", "Guardian of Vitu-Ghazi + Appeal to Eirdu; N creatures cycling eight color mixes (two are mana sources) and N lands cycling four kinds. The payment step grows with N squared and a search reply with N cubed: a step asks a number of payment plans that grows with N, each over the whole board, and search tries one tap per source. One payment model answers every tap offer of a decision"),
    ("delve-graveyard", "Teval, Sire of Seven Deaths, three lands and N graveyard cards cycling eight names; one exile offer per card, no payment search"),
    ("improvise-artifacts", "Ironheart, one Island and N artifacts cycling Treasure, Prism, Waterskin, Scarecrow Guide and Battle Fan; the payment step and search grow as in convoke-diverse, beside one plan per mana ability"),
    ("float-origins", "diverse-mana with mana_floats = all; the floated checkpoint has every mana ability used at priority, so the pool holds one origin per unit and a clone copies each unit's class"),
    ("crew-saddle", "Cultivator's Caravan, Alacrian Jaguar and Lumen-Class Frigate with N creatures cycling eight names; crew, saddle and station tap choices, one offer per creature"),
    ("bargain-forage", "Archon's Glory + Feed the Cycle; N artifacts and tokens cycling five kinds and N graveyard cards; bargain's sacrifice and forage's exile are single picks among N, never subsets"),
    ("wolfrider-payment", "Kessig Wolfrider, N Clones of Sculpture Treasure, two lands and N graveyard cards"),
    ("wolfrider-shortfall", "Same activation with two graveyard cards; a Clone sacrificed for mana must supply the third"),
    ("feed-delve", "Feed the Cycle under Teval with one Swamp, N Copy Artifacts copying Food and N graveyard cards"),
    ("thrill-payment", "Thrill of Possibility among seven hand cards and N Mountains"),
    ("reap-payment", "Altar's Reap with N creatures and N Swamps"),
    ("villager-night", "Resolve Fearful Villager at night on a board of N permanents (at least four)"),
    ("villager-night-static", "Same entry under a static removing all creature abilities"),
    ("bargain-delve-crowded", "Archon's Glory under Teval and an opposing Thalia; one Plains, N artifacts and tokens, and N graveyard cards available for delve"),
    ("militant-mill", "Dread Summons mills eight cards from each library with N Dryad Militants on the battlefield"),
    ("graveyard-routes", "Muldrotha and Zul Ashur over N graveyard cards cycling artifact, creature, Zombie and land kinds; the granted checkpoint overlaps Zul's exact-object grant with Muldrotha's type routes on one Zombie"),
    ("play-permissions", "Omniscience and Omnipresence overlap on hand casts, Vizier admits a creature from the top, and Iroh and Muldrotha admit N mixed graveyard cards including printed flashback"),
    ("profile-hand", "N hand cards cycling Omen and Adventure creatures, N + 6 lands cycling basics and two restricted sources, N opposing Gray Ogres; every card offers two profiles, each inset spell targets every Ogre. Offers stay linear; search grows about N cubed only through the restricted sources' payment search (with basics alone it makes no payment calls), the residual of restricted-filter"),
    ("prepared-copies", "N Emergency Phytomedics entered prepared, each holding its own Seed Suture copy in exile, N Plains and N Gray Ogres per side; one cast offer per copy, each targeting every creature. Size 64 exceeds the harness's 4096 fact rows (5376); 32 is the largest"),
    ("unprepared-copies", "prepared-copies' board with the Phytomedics forced onto the battlefield unprepared; the zero-link control"),
    ("way-grants", "4 granting Ways + N Avatar of Burgeoning Echoes granting loyalty abilities across 6 planeswalkers; measures granted abilities x holders in activation enumeration and layer rebuild"),
    ("divided-damage", "Chandra, Flameshaper (-4) facing N Gray Ogres; measures linear target and sequential division offers"),
    ("keep-one-each-type", "Liliana, Dreadhorde General (-9) facing 2N + 4 mixed and multi-type permanents (artifact creatures, creatures, artifacts, lands, enchantments, planeswalkers); measures per-type keep choices"),
    ("attack-planeswalkers", "N Gray Ogres facing 6 distinct opposing planeswalkers; measures per-attacker defender choices, combat preview, observation, and search across attackers x planeswalkers"),
    ("command-emblems", "Vivien Reid static anthem emblem and Kaito, Cunning Infiltrator cast-trigger emblem in the command zone beside N Gray Ogres per side; measures command-zone layers, triggers, observation and search"),
    ("bloom-tender-coupled", "N Bloom Tenders beside Progenitus and a Treasure; five-color mana output and payment for a second Progenitus"),
    ("memorial-wide-combat", "Akroma's Memorial over N Gray Ogres facing N red, black and green blockers"),
    ("fiend-artisan-search", "Fiend Artisan beside N creatures, N creature cards in the graveyard and forty library creatures; announce X, reserve a sacrifice and search"),
    ("paradise-druid-taps", "N Paradise Druids paying for Grim Tutor; cold hexproof views before and after tapping a Druid"),
    ("paradise-druid-control", "N Bender's Waterskins paying for Grim Tutor, matching the Druid's mana output without a tap-dependent static"),
    ("embercleave-wide-attack", "Embercleave discounted by N attackers with Condemn available to the defender"),
    ("tutelage-mill-chain", "Sphinx's Tutelage after a draw, with 2N blue nonlands on top of the opposing library"),
];
struct State {
    name: &'static str,
    description: &'static str,
    sizes: &'static [usize],
}

impl State {
    const fn new(name: &'static str, description: &'static str) -> Self {
        Self::sized(name, description, &[4, 8, 16])
    }

    const fn sized(name: &'static str, description: &'static str, sizes: &'static [usize]) -> Self {
        Self {
            name,
            description,
            sizes,
        }
    }
}

struct Cohort {
    suite: &'static str,
    states: &'static [State],
    seats: fn(&str, usize, &mut [Seat; 2]),
    prepare: fn(&Recipe, &mut Env),
    checkpoints: fn(&Env, &Recipe) -> Vec<(String, Env)>,
}

macro_rules! cohorts {
    ($($module:ident => $path:literal),+ $(,)?) => {
        $(
            #[path = $path]
            mod $module;
        )+
        const COHORTS: &[Cohort] = &[
            $(Cohort {
                suite: stringify!($module),
                states: $module::STATES,
                seats: $module::seats,
                prepare: $module::prepare,
                checkpoints: $module::checkpoints,
            },)+
        ];
    };
}

include!("bench_states/cohorts.rs");

fn states() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    let inline = STATES.iter().map(|&(name, description)| {
        let suite = match name {
            name if hob::is_state(name) => "hob",
            name if vow::is_state(name) => "vow",
            _ => "core",
        };
        (name, description, suite)
    });
    inline.chain(COHORTS.iter().flat_map(|cohort| {
        cohort
            .states
            .iter()
            .map(|state| (state.name, state.description, cohort.suite))
    }))
}

fn cohort_state(name: &str) -> Option<(&'static Cohort, &'static State)> {
    COHORTS.iter().find_map(|cohort| {
        cohort
            .states
            .iter()
            .find(|state| state.name == name)
            .map(|state| (cohort, state))
    })
}

const LAYERS: &[&str] = &[
    "actions",
    "step:cast",
    "step:activate",
    "step:land",
    "step:attack",
    "step:block",
    "step:damage",
    "step:resolve",
    "step:choice",
    "characteristics",
    "triggers",
    "observe",
    "vector",
    "clone",
    "search",
];
const MANA: &[&str] = &[
    "Forest",
    "Island",
    "Airship Engine Room",
    "Hermitic Herbalist",
    "Prophetic Prism",
    "Jasmine Dragon Tea Shop",
    "White Lotus Hideout",
];
const CREATURES: &[&str] = &[
    "White Lotus Reinforcements",
    "Kyoshi Warriors",
    "Badgermole Cub",
    "Hermitic Herbalist",
    "Gray Ogre",
    "Earth King's Lieutenant",
    "Supportive Parents",
    "Tiger-Seal",
];
const ARTIFACTS: &[&str] = &[
    "token.treasure",
    "Prophetic Prism",
    "Bender's Waterskin",
    "Scarecrow Guide",
    "Kyoshi Battle Fan",
];
const GRAVEYARD: &[&str] = &[
    "Gray Ogre",
    "Forest",
    "Pillar Launch",
    "Badgermole Cub",
    "Island",
    "Kyoshi Warriors",
    "Prophetic Prism",
    "Tiger-Seal",
];
const CASCADE: &[&str] = &[
    "Helpful Hunter",
    "Ajani's Pridemate",
    "Hinterland Sanctifier",
    "Felidar Savior",
    "Fog Bank",
];
const CASCADE_ENGINES: &[&str] = &[
    "Arahbo, the First Fang",
    "Impact Tremors",
    "Doubling Season",
    "Gratuitous Violence",
    "Goblin Oriflamme",
];
const STATICS: &[&str] = &[
    "White Lotus Reinforcements",
    "Earth King's Lieutenant",
    "Kyoshi Warriors",
    "Badgermole Cub",
];

#[derive(Clone, Debug, Default, Serialize)]
struct Seat {
    battlefield: Vec<String>,
    hand: Vec<String>,
    graveyard: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    sideboard: Vec<String>,
    tokens: Vec<String>,
    /// Library cards manifested face down after the named permanents enter.
    manifests: usize,
    /// Moved from hand to the battlefield through the zone move, so entry
    /// replacements ("enters prepared") apply.
    entered: Vec<String>,
    /// Stacked on top of the library in this order, last card drawn first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    library_top: Vec<String>,
}
impl Seat {
    fn add(&mut self, name: &str, count: usize) {
        self.battlefield
            .extend(std::iter::repeat_n(name.to_string(), count));
    }
    /// `size` permanents cycling `names`; a `token.` name is a token key.
    fn cycle(&mut self, names: &[&str], size: usize) {
        for &name in names.iter().cycle().take(size) {
            if name.starts_with("token.") {
                self.tokens.push(name.into());
            } else {
                self.add(name, 1);
            }
        }
    }
    /// `size` graveyard cards cycling `GRAVEYARD`.
    fn fill_graveyard(&mut self, size: usize) {
        let cards = GRAVEYARD.iter().cycle().take(size);
        self.graveyard.extend(cards.map(|name| name.to_string()));
    }
}
#[derive(Clone, Debug, Serialize)]
struct Recipe {
    state: String,
    size: usize,
    seats: [Seat; 2],
}
fn inline_seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    match name {
        name if hob::is_state(name) => hob::seats(name, size, seats),
        "web-slinging-payment" => {
            seats[0].add("Plains", 1);
            seats[0].add("Llanowar Elves", size);
            seats[0].hand.push("Spider-Man, Web-Slinger".into());
        }
        "mayhem-graveyard" => {
            seats[0].graveyard = vec!["Spider-Islanders".into(); size];
            seats[0].add("Mountain", 2);
        }
        "skyward-modified" => {
            seats[0].add("Skyward Spider", size);
            seats[0].add("Mountain", 1);
            seats[0].hand.push("Lightning Bolt".into());
        }
        "disturb-offers" => {
            seats[0].graveyard = [
                "Lantern Bearer",
                "Drogskol Infantry",
                "Kindly Ancestor",
                "Binding Geist",
                "Brine Comber",
            ]
            .into_iter()
            .cycle()
            .take(size)
            .map(String::from)
            .collect();
            seats[0].add("Plains", 3);
            seats[0].add("Island", 3);
            seats[0].cycle(&["Gray Ogre", "Hill Giant"], 8);
        }
        "rallier-attack" => {
            seats[0].add("Militia Rallier", size);
            seats[0].add("Gray Ogre", size);
            seats[0].add("Flamewake Phoenix", 2);
        }
        "katilda-protection" => {
            seats[0].add("Katilda, Dawnhart Martyr", 2);
            seats[0].add("Gray Ogre", 1);
            seats[0].add("Drogskol Infantry", size);
            seats[1].cycle(&["Vampire Nighthawk", "Taurean Mauler"], size);
            seats[1].add("Olivia Voldaren", 1);
            seats[1].add("Mountain", 2);
        }
        "comber-aura" => {
            seats[0].add("Brine Comber", 5); // The last two become Brinebound Gift.
            seats[0].add("Mirrorhall Mimic", 1);
            seats[0].add("Stormchaser Drake", 2);
            seats[0].add("Hallowed Haunting", size);
            seats[0].add("Nurturing Presence", 2);
            seats[0].add("Plains", 1);
            seats[0].hand.push("Radiant Grace".into());
        }
        "fleeting-exile" => {
            seats[0].add("Fleeting Spirit", 1);
            seats[0].add("Plains", 1);
            seats[0].graveyard = default_content_pack()
                .definitions()
                .filter(|d| d.key.starts_with("fdn."))
                .take(size)
                .map(|d| d.printed.name.clone())
                .collect();
        }
        name if vow::is_state(name) => vow::seats(name, size, seats),
        "blood-payment" | "forebear-graveyard" => {
            seats[0].add("Restless Bloodseeker", 1);
            seats[0].add("Swamp", 1);
            seats[0].cycle(&["token.blood"], size);
            seats[0].hand = vec!["Plains".into(); size];
            let forebears = if name == "forebear-graveyard" {
                size
            } else {
                1
            };
            seats[0].graveyard = vec!["Falkenrath Forebear".into(); forebears];
        }
        "blood-listeners" => {
            seats[0].add("Gluttonous Guest", size);
            seats[0].hand.push("Blood Fountain".into());
            for card in [
                "Blood Hypnotist",
                "Sanguine Statuette",
                "Welcoming Vampire",
                "Voldaren Bloodcaster",
                "Swamp",
            ] {
                seats[0].add(card, 1);
            }
            seats[0].cycle(&["token.blood"], 1);
            seats[0].hand.push("Plains".into());
            seats[1].add("Gray Ogre", 1);
        }
        "olivia-grants" => {
            seats[0].add("Olivia, Crimson Bride", 1);
            seats[0].add("Edgar, Charmed Groom", 1);
            seats[0].add("Bloodsworn Squire", size);
            seats[0].add("Swamp", 1);
            seats[0].hand.push("Blood Fountain".into());
            seats[0].add("Gift of Fangs", size);
        }
        "dominating-vampire" => {
            seats[0].add("Belligerent Guest", size);
            seats[1].add("Gray Ogre", size);
            seats[0].add("Mountain", 3);
            seats[0].hand.push("Dominating Vampire".into());
        }
        "voldaren-estates" => {
            seats[0].add("Voldaren Estate", size);
            seats[0].add("Belligerent Guest", size);
            seats[0]
                .hand
                .extend(["Voldaren Epicure".into(), "Lightning Bolt".into()]);
        }
        "krothuss-attack" => {
            for card in ["Runo Stromkirk", "Olivia, Crimson Bride", "Alluring Suitor"] {
                seats[0].add(card, 1);
            }
            seats[0].cycle(&["Cephalid Inkmage", "Belligerent Guest"], size);
            seats[0].graveyard.push("Gray Ogre".into());
            seats[1].add("Ajani, Caller of the Pride", 1);
        }
        "authority-entry" => {
            seats[0].add("Swamp", 9);
            seats[0].hand.push("Rise of the Dark Realms".into());
            seats[0].graveyard = vec!["Gray Ogre".into(); size];
            seats[1].add("Authority of the Consuls", 1);
            seats[1].add("Gray Ogre", size);
        }
        "bloom-tender-coupled" => {
            seats[0].add("Bloom Tender", size);
            seats[0].add("Progenitus", 1);
            seats[0].cycle(&["token.treasure"], 1);
            seats[0].hand.push("Progenitus".into());
        }
        "memorial-wide-combat" => {
            seats[0].add("Akroma's Memorial", 1);
            seats[0].add("Gray Ogre", size);
            seats[0].add("Mountain", 1);
            seats[0].hand.push("Lightning Bolt".into());
            seats[1].cycle(&["Gray Ogre", "Knight of Malice", "Giant Spider"], size);
        }
        "fiend-artisan-search" => {
            let seat = &mut seats[0];
            seat.add("Fiend Artisan", 1);
            seat.cycle(&["Llanowar Elves", "Gray Ogre"], size);
            seat.cycle(&["token.treasure"], 1);
            seat.graveyard = vec!["Gray Ogre".into(); size];
            seat.library_top = ["Llanowar Elves", "Gray Ogre", "Wind Drake", "Giant Spider"]
                .into_iter()
                .cycle()
                .take(40)
                .map(String::from)
                .collect();
        }
        "paradise-druid-taps" | "paradise-druid-control" => {
            let source = if name == "paradise-druid-taps" {
                "Paradise Druid"
            } else {
                "Bender's Waterskin"
            };
            seats[0].add(source, size);
            seats[0].hand.push("Grim Tutor".into());
        }
        "embercleave-wide-attack" => {
            seats[0].cycle(&["Gray Ogre", "Hill Giant", "Bear Cub"], size);
            seats[0].add("Mountain", 2);
            seats[0].hand.push("Embercleave".into());
            seats[1].add("Gray Ogre", size);
            seats[1].add("Plains", 1);
            seats[1].hand.push("Condemn".into());
        }
        "tutelage-mill-chain" => {
            seats[0].add("Sphinx's Tutelage", 1);
            seats[0].add("Island", 2);
            seats[0].hand.push("Think Twice".into());
            seats[1].library_top = vec!["Wind Drake".into(); 2 * size];
        }
        "joraga-blocks" => {
            seats[0].cycle(&["Wind Drake", "Gray Ogre"], size);
            seats[1].cycle(&["Giant Spider", "Gray Ogre"], size);
            seats[0].add("Forest", 6);
            seats[0].hand.push("Joraga Invocation".into());
            // Give each seat a priority stop so the root is before combat.
            seats[1].add("Mountain", 1);
            seats[1].hand.push("Lightning Bolt".into());
        }
        "quality-targets" => {
            seats[1].cycle(
                &["Knight of Grace", "Knight of Malice", "Gray Ogre"],
                size.saturating_sub(1),
            );
            seats[1].add("Elenda, Saint of Dusk", 1);
            seats[0].cycle(&["Plains", "Swamp", "Forest", "Mountain", "Island"], 10);
            seats[0].hand.extend(
                [
                    "Stab",
                    "Giant Growth",
                    "Luminous Rebuke",
                    "Adamant Will",
                    "Unsummon",
                    "Lightning Strike",
                    "Fleeting Flight",
                    "Feed the Swarm",
                ]
                .map(String::from),
            );
        }
        "duplicate-lands" | "herbalist" | "paid-filter" | "counted-tap" | "waterbend-x" => {
            let seat = &mut seats[0];
            seat.add("Forest", size);
            seat.hand.push("Sokka, Bold Boomeranger".into());
            match name {
                "duplicate-lands" => seat.add("Airship Engine Room", 1),
                "herbalist" => {
                    seat.add("Hermitic Herbalist", 1);
                    seat.hand.extend([
                        "Crashing Wave".into(),
                        "Waterbending Lesson".into(),
                        "Dragonfly Swarm".into(),
                    ]);
                }
                "paid-filter" => seat.add("Prophetic Prism", 1),
                "counted-tap" => {
                    seat.add("Supportive Parents", 1);
                    seat.add("Compassionate Healer", size);
                }
                _ => {
                    for card in [
                        "Katara, Water Tribe's Hope",
                        "Bender's Waterskin",
                        "Hermitic Herbalist",
                    ] {
                        seat.add(card, 1);
                    }
                }
            }
        }
        "kuruk-waterbend" | "kuruk-waterbend-ozai" => {
            let seat = &mut seats[0];
            seat.add("The Legend of Kuruk", 1);
            seat.cycle(&["Island", "Swamp"], size / 2);
            let other_creatures = size.div_ceil(2) - 1;
            let named = ["Gran-Gran", "Ty Lee, Chi Blocker"];
            for name in named.iter().take(other_creatures) {
                seat.add(name, 1);
            }
            seat.cycle(
                &["token.spirit"],
                other_creatures.saturating_sub(named.len()),
            );
            // A castable instant keeps priority with this seat after the land drop.
            seat.hand.extend(["Swamp".into(), "Unsummon".into()]);
            let opponent = if name == "kuruk-waterbend-ozai" {
                "Ozai, the Phoenix King"
            } else {
                "Gray Ogre"
            };
            seats[1].add(opponent, 1);
        }
        "storm-copies" => {
            for seat in seats.iter_mut() {
                seat.cycle(&["token.spirit"], size);
            }
            seats[0].add("Forest", size + 2);
            seats[0].hand = vec!["Pillar Launch".into(); size + 2];
            seats[0].graveyard.push("Thousand-Year Storm".into());
        }
        "entry-choices" => {
            let seat = &mut seats[0];
            seat.add("Secluded Courtyard", size);
            let anthems = size.min(8);
            seat.add("Heraldic Banner", anthems);
            seat.add("Adaptive Automaton", anthems);
            for creature in [
                "Gray Ogre",
                "Helpful Hunter",
                "Spectral Sailor",
                "Three Tree Mascot",
            ] {
                seat.add(creature, 1);
            }
            seat.hand.extend([
                "Three Tree Mascot".into(),
                "Gray Ogre".into(),
                "Helpful Hunter".into(),
                "Pillar Launch".into(),
            ]);
            seats[1].add("Gray Ogre", 2);
            seats[1].add("Forest", 2);
            seats[1].hand.push("Pillar Launch".into());
        }
        "changeling-anthems" => {
            for seat in seats.iter_mut() {
                seat.add("Three Tree Mascot", size);
                seat.add("Adaptive Automaton", size.min(8));
                seat.add("Ballyrush Banneret", 1);
                seat.add("Secluded Courtyard", 2);
                seat.add("Forest", 2);
                seat.hand.push("Pillar Launch".into());
            }
            seats[0].hand.push("Three Tree Mascot".into());
        }
        "genesis-wave" => {
            seats[0].add("Forest", size + 3);
            seats[0].hand.push("Genesis Wave".into());
            seats[1].add("Mountain", 1);
            seats[1].hand.push("Lightning Bolt".into());
        }
        "ventmaw-pools" => {
            seats[0].add("Savage Ventmaw", size);
            seats[0].add("Forest", 2);
            seats[0].add("Mountain", 2);
            seats[0].hand.extend([
                "Sokka, Bold Boomeranger".into(),
                "Pillar Launch".into(),
                "Genesis Wave".into(),
            ]);
            seats[1].add("Mountain", 1);
            seats[1].hand.push("Lightning Bolt".into());
        }
        "mixed-pools" => {
            for card in [
                "Savage Ventmaw",
                "Firebending Student",
                "Mountain",
                "Pyromancer's Goggles",
                "Carnelian Orb of Dragonkind",
                "Animal Attendant",
            ] {
                seats[0].add(card, 1);
            }
            seats[0].add("Prophetic Prism", size);
            seats[0].hand.extend([
                "Arcane Epiphany".into(),
                "Claws Out".into(),
                "Abandon Attachments".into(),
                "Pillar Launch".into(),
            ]);
            seats[1].add("Mountain", 1);
            seats[1].hand.push("Lightning Bolt".into());
        }
        "hare-apparent" => {
            seats[0].add("Hare Apparent", size);
            seats[0].add("Plains", 2);
            seats[0].hand.push("Hare Apparent".into());
        }
        "giada-entry" => {
            seats[0].add("Sakashima of a Thousand Faces", 1);
            seats[0].add("Giada, Font of Hope", 4);
            seats[0].add("Swamp", 9);
            seats[0].hand.push("Rise of the Dark Realms".into());
            seats[0]
                .graveyard
                .extend(std::iter::repeat_n("Serra Angel".into(), size));
        }
        "banner-choice" => {
            seats[0].add("Llanowar Elves", size);
            seats[0].add("Forest", 5);
            seats[0].hand.push("Banner of Kinship".into());
        }
        "collector-food" | "mixed-life-gain" | "angel-life-gain" => {
            let seat = &mut seats[0];
            seat.add("Plains", 2);
            if name == "collector-food" {
                seat.add("Cat Collector", size);
            } else if name == "angel-life-gain" {
                seat.add("Angel of Vitality", size);
            } else {
                seat.cycle(
                    &[
                        "Cat Collector",
                        "Fiendish Panda",
                        "Vanguard Seraph",
                        "Exemplar of Light",
                    ],
                    size,
                );
            }
            seat.cycle(&["token.food"], size);
        }
        "fumigate-panda" => {
            seats[0].add("Fiendish Panda", 1);
            seats[0].add("Plains", 5);
            seats[0].hand.push("Fumigate".into());
            let creatures = [
                "Felidar Cub",
                "Hill Giant",
                "Fog Bank",
                "Steel Hellkite",
                "Helpful Hunter",
                "Vanguard Seraph",
                "Heartfire Immolator",
                "High-Society Hunter",
                "Hinterland Sanctifier",
                "Felidar Savior",
                "Spectral Sailor",
                "Exemplar of Light",
                "Ajani's Pridemate",
                "Cat Collector",
                "Venom Connoisseur",
                "Cackling Prowler",
            ];
            seats[0]
                .graveyard
                .extend(creatures.iter().cycle().take(size).map(|s| s.to_string()));
            seats[1].add("Gray Ogre", size);
            seats[1].add("Predator Ooze", size);
        }
        "venom-team" => {
            seats[0].add("Venom Connoisseur", 1);
            seats[0].add("Gray Ogre", size);
        }
        "militant-mill" => {
            seats[0].add("Swamp", 10);
            seats[0].hand.push("Dread Summons".into());
            seats[1].add("Dryad Militant", size);
        }
        "karn-twobrid" => {
            seats[0].cycle(&["Plains", "Island", "Swamp", "Mountain", "Forest"], 5);
            seats[0].add("Forest", size);
            seats[0].hand.push("Karn, Gilded Guardian".into());
        }
        "loot-variable-mana" => {
            seats[0].add("Loot, the Nexus", 1);
            seats[0].add("Gray Ogre", size);
            seats[0].hand.push("Lightning Strike".into());
            seats[0].add("Mountain", 1);
        }
        "molten-mountains" => {
            seats[0].entered.push("Pyre Rhymer".into());
            seats[0].add("Mountain", size.max(2));
        }
        "uldaros-graveyard" => {
            seats[0].hand.push("Uldaros Theorix".into());
            seats[0].add("Island", 4);
            seats[0].add("Swamp", 2);
            seats[0].fill_graveyard(size);
        }
        "thalia-omnipresence" => {
            seats[0].add("Omnipresence", 1);
            seats[0].add("Gray Ogre", 3);
            seats[0].add("Island", 1);
            seats[0].hand.extend(
                ["Burst Lightning", "Opt", "Lightning Strike"]
                    .iter()
                    .cycle()
                    .take(size)
                    .map(|name| name.to_string()),
            );
            seats[1].add("Thalia, the Survivor", 1);
        }
        "tam-proliferate" => {
            seats[0].add("Tam, the Possibility", 1);
            seats[0].add("Ajani Resolute", 1);
            seats[0].add("Chandra, Chill of Compliance", 1);
            for land in ["Plains", "Island", "Swamp", "Mountain", "Forest"] {
                seats[0].add(land, 1);
            }
            seats[1].add("Gray Ogre", size);
        }
        "extrapolate-sideboard" => {
            seats[0].add("Swamp", 2);
            seats[0].hand.push("Extrapolate the Impossible".into());
            seats[0].sideboard.extend(
                CREATURES
                    .iter()
                    .cycle()
                    .take(size.max(2))
                    .map(|&name| name.into()),
            );
        }
        "hall-of-echoes" => {
            seats[0].add("Hall of Echoes", 1);
            seats[0].add("Loot, the Anomaly", 1);
            seats[0].add("Plains", 5);
            seats[0].cycle(&["Gray Ogre", "Bear Cub", "Hill Giant"], size);
        }
        "karn-batch-entry" => {
            seats[0].add("Plains", 9);
            seats[0].hand.push("Return to the Light Realms".into());
            seats[0].graveyard.push("Karn, Argent Defender".into());
            seats[0].graveyard.extend(
                ["Dark Matter Manipulator", "Mossborn Hydra"]
                    .into_iter()
                    .cycle()
                    .take(size)
                    .map(String::from),
            );
        }
        "return-auras" => {
            seats[0].add("Plains", 9);
            seats[0].hand.push("Return to the Light Realms".into());
            seats[0]
                .graveyard
                .extend(std::iter::repeat_n("Pacifism".into(), size));
            seats[1].cycle(&["Gray Ogre", "Bear Cub"], size.max(2));
        }
        "behold-hand-board" => {
            seats[0].add("The Theorist, Jace Beleren", 1);
            seats[0].add("Gray Ogre", size);
            seats[0].hand.push("Theorist's Sanctum".into());
            seats[0].hand.push("The Theorist, Jace Beleren".into());
            seats[0]
                .hand
                .extend(std::iter::repeat_n("Hill Giant".into(), size));
        }
        "warrior-equip-counters" => {
            seats[0].add("Warrior's Blades", 1);
            seats[0].add("Mountain", 1);
            seats[0].add("Gray Ogre", size.max(4));
        }
        "blast-discard" => {
            seats[0].add("Mountain", 5);
            seats[0].hand.push("Incinerating Blast".into());
            seats[0]
                .hand
                .extend(GRAVEYARD.iter().cycle().take(size).map(|s| s.to_string()));
            seats[1].add("Gray Ogre", 1);
        }
        "myojin-discard" => {
            seats[0].add("Myojin of Night's Reach", 1);
            seats[1]
                .hand
                .extend(std::iter::repeat_n("Wilt-Leaf Liege".into(), size));
            seats[1]
                .hand
                .extend(std::iter::repeat_n("Gray Ogre".into(), size));
        }
        "lathril-elves" => {
            seats[0].add("Lathril, Blade of the Elves", 1);
            seats[0].cycle(&["token.elf_warrior_1_1_g"], size);
        }
        "convoke-duplicates" | "convoke-diverse" => {
            let seat = &mut seats[0];
            if name == "convoke-duplicates" {
                seat.add("Guardian of Vitu-Ghazi", size);
                seat.add("Forest", size);
            } else {
                seat.cycle(CREATURES, size);
                seat.cycle(&["Forest", "Plains", "Airship Engine Room", "Island"], size);
            }
            seat.hand
                .extend(["Guardian of Vitu-Ghazi".into(), "Appeal to Eirdu".into()]);
        }
        "delve-graveyard" => {
            let seat = &mut seats[0];
            for card in ["Teval, Arbiter of Virtue", "Swamp", "Forest", "Island"] {
                seat.add(card, 1);
            }
            seat.hand.push("Sire of Seven Deaths".into());
            seat.fill_graveyard(size);
        }
        "improvise-artifacts" => {
            let seat = &mut seats[0];
            seat.add("Island", 1);
            seat.cycle(ARTIFACTS, size);
            seat.hand.push("Ironheart, Clever Champion".into());
        }
        "crew-saddle" => {
            let seat = &mut seats[0];
            for card in [
                "Cultivator's Caravan",
                "Alacrian Jaguar",
                "Lumen-Class Frigate",
            ] {
                seat.add(card, 1);
            }
            seat.cycle(CREATURES, size);
        }
        "bargain-forage" => {
            seats[1].add("Gray Ogre", 1);
            let seat = &mut seats[0];
            for card in ["Gray Ogre", "Plains", "Swamp", "Swamp", "Swamp"] {
                seat.add(card, 1);
            }
            seat.cycle(
                &[
                    "token.food",
                    "token.treasure",
                    "Prophetic Prism",
                    "Kyoshi Battle Fan",
                    "token.ally",
                ],
                size,
            );
            seat.hand
                .extend(["Archon's Glory".into(), "Feed the Cycle".into()]);
            seat.fill_graveyard(size);
        }
        "wolfrider-payment" | "wolfrider-shortfall" | "feed-delve" => {
            let seat = &mut seats[0];
            let food = name == "feed-delve";
            if food {
                seat.add("Teval, Arbiter of Virtue", 1);
                seat.add("Swamp", 1);
                seat.add("Copy Artifact", size);
                seat.hand.push("Feed the Cycle".into());
            } else {
                seat.add("Kessig Wolfrider", 1);
                seat.add("Swamp", 2);
                seat.add("Clone", size);
            }
            let count = if name == "wolfrider-shortfall" {
                2
            } else {
                size
            };
            seat.graveyard.extend(
                GRAVEYARD
                    .iter()
                    .chain(CASCADE)
                    .chain(&["Plains", "Mountain", "Swamp"])
                    .cycle()
                    .take(count)
                    .map(|&name| name.to_owned()),
            );
            seats[1].cycle(
                &[if food {
                    "token.food"
                } else {
                    "token.sculpture_treasure"
                }],
                1,
            );
        }
        "thrill-payment" => {
            seats[0].add("Mountain", size);
            seats[0].hand.extend(
                [
                    "Thrill of Possibility",
                    "Plains",
                    "Island",
                    "Swamp",
                    "Forest",
                    "Mountain",
                    "Plains",
                ]
                .map(str::to_owned),
            );
        }
        "reap-payment" => {
            seats[0].add("Swamp", size);
            seats[0].cycle(&["Gray Ogre", "Hill Giant", "Giant Spider"], size);
            seats[0].hand.push("Altar's Reap".into());
        }
        "villager-night" | "villager-night-static" => {
            seats[0].add("Mountain", 3);
            seats[0].add("Gray Ogre", size.saturating_sub(4));
            seats[0].hand.push("Fearful Villager".into());
        }
        "bargain-delve-crowded" => {
            seats[1].add("Thalia, the Survivor", 1);
            let seat = &mut seats[0];
            seat.add("Teval, Arbiter of Virtue", 1);
            seat.add("Plains", 1);
            seat.cycle(
                &["token.treasure", "Prophetic Prism", "Kyoshi Battle Fan"],
                size,
            );
            seat.hand.push("Archon's Glory".into());
            seat.fill_graveyard(size);
        }
        "graveyard-routes" => {
            let seat = &mut seats[0];
            for card in ["Muldrotha, the Gravetide", "Zul Ashur, Lich Lord"] {
                seat.add(card, 1);
            }
            for land in ["Swamp", "Forest", "Island"] {
                seat.add(land, 3);
            }
            let kinds = [
                "Cityscape Leveler",
                "Hungry Ghoul",
                "Prophetic Prism",
                "Forest",
                "Suspicious Shambler",
                "Gray Ogre",
                "Kyoshi Battle Fan",
            ];
            seat.graveyard
                .extend(kinds.iter().cycle().take(size).map(|name| name.to_string()));
        }
        "play-permissions" => {
            let seat = &mut seats[0];
            for card in [
                "Omniscience",
                "Omnipresence",
                "Vizier of the Menagerie",
                "Iroh, Grand Lotus",
                "Muldrotha, the Gravetide",
            ] {
                seat.add(card, 1);
            }
            for land in ["Forest", "Island", "Swamp", "Mountain"] {
                seat.add(land, 2);
            }
            seat.hand
                .extend(["Gray Ogre".into(), "Lightning Bolt".into()]);
            seat.library_top.push("Gray Ogre".into());
            let cards = [
                "Prophetic Prism",
                "Badgermole Cub",
                "Forest",
                "Revenge of the Rats",
                "Inspiration from Beyond",
                "Lightning Bolt",
            ];
            seat.graveyard
                .extend(cards.iter().cycle().take(size).map(|name| name.to_string()));
        }
        "profile-hand" => {
            let cards = [
                "Twinmaw Stormbrood",
                "Smaug, the Great Calamity",
                "Sagu Wildling",
                "Dirgur Island Dragon",
                "Bofur, Reliable Guardian",
                "Disruptive Stormbrood",
            ];
            seats[0]
                .hand
                .extend(cards.iter().cycle().take(size).map(|name| name.to_string()));
            seats[0].cycle(
                &[
                    "Mountain",
                    "Island",
                    "Forest",
                    "Plains",
                    "Jasmine Dragon Tea Shop",
                    "White Lotus Hideout",
                ],
                size + 6,
            );
            seats[1].add("Gray Ogre", size);
        }
        "prepared-copies" | "unprepared-copies" => {
            for seat in seats.iter_mut() {
                seat.add("Gray Ogre", size);
                seat.add("Plains", size);
            }
            let medics = std::iter::repeat_n("Emergency Phytomedic".to_string(), size);
            if name == "prepared-copies" {
                seats[0].entered.extend(medics);
            } else {
                seats[0].battlefield.extend(medics);
            }
        }
        "diverse-mana" | "restricted-filter" | "distinct-restrictions" | "float-origins" => {
            let names = if matches!(name, "diverse-mana" | "float-origins") {
                MANA
            } else {
                &[
                    "Jasmine Dragon Tea Shop",
                    "White Lotus Hideout",
                    "Hermitic Herbalist",
                ]
            };
            let count = if name == "distinct-restrictions" {
                assert!(
                    (2..=4).contains(&size),
                    "distinct-restrictions supports sizes 2..4: the catalog has four restrictions"
                );
                seats[0].tokens.push("token.powerstone".into());
                size - 1
            } else {
                size
            };
            for i in 0..count {
                seats[0].add(names[i % names.len()], 1);
            }
            seats[0].add("Prophetic Prism", 1);
            seats[0].hand.extend([
                "Sokka, Bold Boomeranger".into(),
                "Dragonfly Swarm".into(),
                "Waterbending Lesson".into(),
            ]);
        }
        "counted-buffs" => {
            for (i, seat) in seats.iter_mut().enumerate() {
                seat.add("Island", 4);
                seat.add("Forest", 4);
                let count = (size + 1 - i) / 2;
                seat.add("Tempest Djinn", count.div_ceil(2));
                seat.add("Blanchwood Armor", count / 2);
            }
        }
        "duplicate-creatures"
        | "herald-statics"
        | "herald-healthy"
        | "duplicate-tokens"
        | "diverse-statics"
        | "control-auras"
        | "attachments"
        | "face-down"
        | "triggers"
        | "entry-cascade"
        | "zones"
        | "mixed" => {
            for seat in seats.iter_mut() {
                match name {
                    "duplicate-tokens" => seat.tokens = vec!["token.ally".into(); size],
                    "diverse-statics" | "herald-statics" | "herald-healthy" => {
                        for i in 0..size {
                            seat.add(STATICS[i % STATICS.len()], 1);
                        }
                        if name != "diverse-statics" {
                            seat.add("Herald of Eternal Dawn", 1);
                        }
                    }
                    "entry-cascade" => {
                        seat.cycle(CASCADE, size);
                        for engine in CASCADE_ENGINES {
                            seat.add(engine, 1);
                        }
                    }
                    "triggers" => {
                        seat.add("Airbender Ascension", size);
                        seat.add("Gray Ogre", 1);
                    }
                    "mixed" => {
                        for i in 0..size {
                            seat.add(
                                if i % 2 == 0 {
                                    "Gray Ogre"
                                } else {
                                    STATICS[(i / 2) % STATICS.len()]
                                },
                                1,
                            );
                            seat.add(MANA[i % MANA.len()], 1);
                        }
                    }
                    "zones" => {
                        seat.add("Gray Ogre", size);
                        seat.add("Forest", size);
                        seat.hand
                            .extend(std::iter::repeat_n("Pillar Launch".into(), size));
                        seat.graveyard
                            .extend(std::iter::repeat_n("Gray Ogre".into(), size));
                    }
                    "face-down" => {
                        seat.add("Gray Ogre", size);
                        seat.manifests = size;
                    }
                    _ => seat.add("Gray Ogre", size),
                }
                if name == "control-auras" {
                    seat.add("Confiscate", size);
                    seat.add("Plains", 2);
                    seat.hand.push("Disenchant".into());
                    continue;
                }
                if name == "attachments" {
                    seat.add("Kyoshi Battle Fan", size);
                    seat.add("Avatar Destiny", size);
                }
                seat.add("Forest", 2);
                seat.hand.push("Pillar Launch".into());
            }
        }
        "choices" | "names" => {
            for seat in seats.iter_mut() {
                seat.add("Gray Ogre", size);
                seat.add("Swamp", 4);
                seat.graveyard
                    .extend(std::iter::repeat_n("Gray Ogre".into(), size));
            }
            if name == "names" {
                seats[0].add("The Rise of Sozin", 1);
            } else {
                seats[0].add("Joo Dee, One of Many", 1);
                seats[0].hand.push("Azula Always Lies".into());
            }
        }
        "way-grants" => {
            let seat = &mut seats[0];
            for way in [
                "Way of the Cryomancer",
                "Way of the Deathbringer",
                "Way of the Pyromancer",
                "Way of the Healer",
            ] {
                seat.add(way, 1);
            }
            seat.add("Avatar of Burgeoning Echoes", size);
            for walker in [
                "Ajani, Caller of the Pride",
                "Chandra, Flameshaper",
                "Liliana, Dreadhorde General",
                "Vivien Reid",
                "Kaito, Cunning Infiltrator",
                "Jace, Reality Sculptor",
            ] {
                seat.add(walker, 1);
            }
            seats[1].add("Gray Ogre", 2);
        }
        "divided-damage" => {
            seats[0].add("Chandra, Flameshaper", 1);
            seats[1].add("Gray Ogre", size);
        }
        "keep-one-each-type" => {
            seats[0].add("Liliana, Dreadhorde General", 1);
            seats[1].cycle(
                &[
                    "token.ballistic_boulder",
                    "Gray Ogre",
                    "Prophetic Prism",
                    "Plains",
                ],
                size * 2,
            );
            seats[1].add("Way of the Mentor", 1);
            seats[1].add("Way of the Warlord", 1);
            seats[1].add("Ajani, Caller of the Pride", 1);
            seats[1].add("Chandra, Flameshaper", 1);
        }
        "attack-planeswalkers" => {
            seats[0].add("Gray Ogre", size);
            seats[0].add("Forest", 2);
            seats[0].hand.push("Pillar Launch".into());
            for walker in [
                "Ajani, Caller of the Pride",
                "Chandra, Flameshaper",
                "Liliana, Dreadhorde General",
                "Vivien Reid",
                "Kaito, Cunning Infiltrator",
                "Jace, Reality Sculptor",
            ] {
                seats[1].add(walker, 1);
            }
            seats[1].add("Gray Ogre", 2);
            seats[1].add("Forest", 2);
            seats[1].hand.push("Pillar Launch".into());
        }
        "command-emblems" => {
            seats[0].add("Vivien Reid", 1);
            seats[0].add("Kaito, Cunning Infiltrator", 1);
            for seat in seats.iter_mut() {
                seat.add("Gray Ogre", size);
                seat.add("Forest", 2);
                seat.hand.push("Pillar Launch".into());
            }
        }
        _ => panic!("unknown state {name}; use --list"),
    }
}
fn recipe(name: &str, size: usize) -> Recipe {
    let mut seats = [Seat::default(), Seat::default()];
    if let Some((cohort, _)) = cohort_state(name) {
        (cohort.seats)(name, size, &mut seats);
    } else {
        inline_seats(name, size, &mut seats);
    }

    // A real response keeps the opponent's final priority pass visible.
    if matches!(
        name,
        "web-slinging-payment"
            | "mayhem-graveyard"
            | "skyward-modified"
            | "collector-food"
            | "mixed-life-gain"
            | "angel-life-gain"
            | "giada-entry"
            | "villager-night"
            | "villager-night-static"
            | "hare-apparent"
            | "banner-choice"
            | "fumigate-panda"
            | "venom-team"
            | "blast-discard"
            | "myojin-discard"
            | "militant-mill"
            | "molten-mountains"
            | "uldaros-graveyard"
            | "tam-proliferate"
            | "extrapolate-sideboard"
            | "return-auras"
            | "hall-of-echoes"
            | "karn-batch-entry"
            | "fiend-artisan-search"
            | "tutelage-mill-chain"
            | "dominating-vampire"
            | "authority-entry"
            | "comber-aura"
            | "krothuss-attack"
            | "blood-listeners"
            | "olivia-grants"
    ) {
        seats[1].add("Mountain", 1);
        seats[1].hand.push("Lightning Bolt".into());
    }
    Recipe {
        state: name.into(),
        size,
        seats,
    }
}
fn build(recipe: &Recipe) -> Env {
    let players: Vec<_> = recipe
        .seats
        .iter()
        .enumerate()
        .map(|(i, seat)| {
            let mut deck = BTreeMap::from([("Plains".into(), 24)]);
            for name in seat
                .battlefield
                .iter()
                .chain(&seat.hand)
                .chain(&seat.graveyard)
                .chain(&seat.entered)
                .chain(&seat.library_top)
            {
                *deck.entry(name.clone()).or_default() += 1;
            }
            let mut sideboard = BTreeMap::new();
            for name in &seat.sideboard {
                *sideboard.entry(name.clone()).or_default() += 1;
            }
            PlayerConfig::new(format!("seat {i}"), deck).with_sideboard(sideboard)
        })
        .collect();
    let mut setup = GameSetup::from(players);
    if matches!(
        recipe.state.as_str(),
        "bolgs-company-goblin-payment"
            | "vivi-high-power-payment"
            | "float-origins"
            | "shang-chi-haste-mana"
            | "baxter-building-combo"
            | "mixed-pools"
            | "paradise-druid-taps"
            | "paradise-druid-control"
            | "ether-mana-search"
            | "fca-mana"
            | "fca-mana-control"
            | "fca-mana-copies"
    ) {
        setup.mana_floats[0] = ManaFloats::All;
    }
    let mut env = Env::new(7, true, false);
    env.reset(setup).unwrap();
    for _ in 0..2 {
        let keep = actions(&mut env)
            .iter()
            .position(|action| matches!(action, Action::ChooseMode { mode: 0, .. }))
            .expect("opening hand offers keep");
        env.step(keep as i64).unwrap();
    }
    for (i, seat) in recipe.seats.iter().enumerate() {
        env.scenario_clear_hand(i).unwrap();
        for name in &seat.battlefield {
            env.scenario_force_battlefield(i, name, true).unwrap();
        }
        for name in &seat.hand {
            env.scenario_force_card_in_hand(i, name).unwrap();
        }
        for name in &seat.graveyard {
            env.scenario_force_card_in_hand(i, name).unwrap();
            let game = env.fixture_game_mut();
            let card = *game
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(i))
                .last()
                .unwrap();
            let state = &mut *game.state;
            state
                .zones
                .move_object(&state.objects, card, PlayerId(i), ZoneType::Graveyard);
        }
        for name in &seat.entered {
            env.scenario_force_card_in_hand(i, name).unwrap();
            let game = env.fixture_game_mut();
            let card = *game
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(i))
                .last()
                .unwrap();
            game.move_object(card, ZoneType::Battlefield);
        }
        if !seat.library_top.is_empty() {
            // Remove every named copy before stacking, so repeated names stay distinct.
            for name in &seat.library_top {
                env.scenario_force_card_in_hand(i, name).unwrap();
            }
            let game = env.fixture_game_mut();
            let player = PlayerId(i);
            let hand = game.state.zones.zone_objects(ZoneType::Hand, player);
            let top: Vec<_> = hand
                .iter()
                .skip(hand.len() - seat.library_top.len())
                .copied()
                .collect();
            for card in top {
                game.state.place_object(card, player, ZoneType::Library);
            }
        }
        for (index, token) in seat.tokens.iter().enumerate() {
            let game = env.fixture_game_mut();
            let id = game.create_token(token, PlayerId(i)).unwrap();
            let permanent = game.state.permanents[id].as_mut().unwrap();
            permanent.without_continuous_control = false;
            if matches!(
                recipe.state.as_str(),
                "blood-payment" | "forebear-graveyard"
            ) {
                // Keep two distinct sacrifice offers despite trivial-decision skipping.
                permanent.tapped = index % 2 == 1;
            }
            if recipe.state == "lathril-elves" {
                permanent.change_counters(CounterKind::PlusOnePlusOne, index as i32);
            }
        }
        for _ in 0..seat.manifests {
            let game = env.fixture_game_mut();
            let top = *game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(i))
                .last()
                .expect("library card to manifest");
            let manifested = game.manifest(top, PlayerId(i));
            let id = game.lookup_current_permanent(manifested).unwrap();
            game.state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
        }
    }
    if recipe.state == "web-slinging-payment" {
        env.fixture_game_mut().mana_payment[0] = managym::state::player::ManaPayment::Manual;
    }
    if recipe.state == "mayhem-graveyard" {
        let state = &mut *env.fixture_game_mut().state;
        let cards = state.zones.zone_objects(ZoneType::Graveyard, PlayerId(0));
        for &object in cards.iter().step_by(2) {
            state
                .turn
                .record_graveyard_arrival(object, GraveyardArrival::Discarded);
        }
    }
    if matches!(
        recipe.state.as_str(),
        "attachments" | "control-auras" | "counted-buffs"
    ) {
        let creature = if recipe.state == "counted-buffs" {
            "Tempest Djinn"
        } else {
            "Gray Ogre"
        };
        let swap = recipe.state == "control-auras";
        let game = env.fixture_game_mut();
        for i in 0..2 {
            let creatures: Vec<_> = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| {
                    let card = &game.state[p.object];
                    card.owner == PlayerId(if swap { 1 - i } else { i }) && card.name == creature
                })
                .map(|p| p.object)
                .collect();
            let targets: Vec<_> = creatures
                .iter()
                .map(|card| game.state.live(*card).unwrap())
                .collect();
            let mut index = 0;
            let state = &mut *game.state;
            let roles: Vec<_> = state
                .permanents
                .iter()
                .map(|p| {
                    p.as_ref().map(|p| {
                        let object = &state[p.object];
                        (
                            object.owner,
                            object.name == creature,
                            object.types.is_land(),
                        )
                    })
                })
                .collect();
            for (p, role) in state.permanents.iter_mut().zip(roles) {
                let (Some(p), Some((owner, ogre, land))) = (p.as_mut(), role) else {
                    continue;
                };
                if owner == PlayerId(i) {
                    if ogre && recipe.state == "attachments" {
                        p.change_counters(CounterKind::PlusOnePlusOne, 1);
                    } else if !ogre && !land {
                        p.attached_to =
                            Some(AttachmentTarget::Permanent(targets[index % targets.len()]));
                        index += 1;
                    }
                }
            }
        }
    }
    if let Some((name, counter)) = match recipe.state.as_str() {
        "names" => Some(("The Rise of Sozin", CounterKind::Lore)),
        "myojin-discard" => Some(("Myojin of Night's Reach", CounterKind::Divinity)),
        _ => None,
    } {
        let game = env.fixture_game_mut();
        let id = game
            .state
            .permanents
            .iter()
            .enumerate()
            .find_map(|(i, p)| {
                p.as_ref()
                    .filter(|p| game.state[p.object].name == name)
                    .map(|_| i)
            })
            .unwrap();
        game.state.permanents[managym::state::game_object::PermanentId(id)]
            .as_mut()
            .unwrap()
            .change_counters(counter, 1);
    }
    if matches!(recipe.state.as_str(), "comber-aura" | "katilda-protection") {
        let game = env.fixture_game_mut();
        let (host_name, auras): (&str, &[(&str, usize, bool)]) = if recipe.state == "comber-aura" {
            // Keep three Combers on their front face. Attach both Gifts to the target.
            (
                "Brine Comber",
                &[
                    ("Brine Comber", 3, true),
                    ("Mirrorhall Mimic", 0, true),
                    ("Nurturing Presence", 0, false),
                ],
            )
        } else {
            ("Gray Ogre", &[("Katilda, Dawnhart Martyr", 1, true)])
        };
        let objects = game.state.zones.battlefield_objects(PlayerId(0)).to_vec();
        let host = objects
            .iter()
            .copied()
            .find(|&o| game.state[o].name == host_name)
            .unwrap();
        let attachment = AttachmentTarget::Permanent(game.state.live(host).unwrap());
        for &(name, keep, transform) in auras {
            let auras: Vec<_> = objects
                .iter()
                .copied()
                .filter(|&o| game.state[o].name == name)
                .skip(keep)
                .map(|o| game.state.permanent_of(o).unwrap())
                .collect();
            for id in auras {
                if transform {
                    game.transform_permanent(id, managym::flow::zones::TransformCause::Instruction);
                }
                game.state.permanents[id].as_mut().unwrap().attached_to = Some(attachment);
            }
        }
    }
    if recipe.state == "olivia-grants" {
        use managym::state::{
            ability::{Ability, Effect, Program},
            effect::Modification,
        };
        let game = env.fixture_game_mut();
        let named = |name: &str| {
            game.state
                .permanents
                .iter()
                .flatten()
                .filter(|p| game.state[p.object].name == name)
                .map(|p| p.object)
                .collect::<Vec<_>>()
        };
        let source = named("Olivia, Crimson Bride")[0];
        let pairs = named("Bloodsworn Squire")
            .into_iter()
            .zip(named("Gift of Fangs"));
        let Ability::Triggered {
            program: Program::Effects(effects),
            ..
        } = &game.state[source].abilities[0]
        else {
            unreachable!("Olivia has a non-modal trigger")
        };
        let Effect::TargetClause { effects, .. } = &effects[0] else {
            unreachable!()
        };
        let Effect::ApplyContinuous {
            modification: Modification::GrantTriggered(ability),
            duration,
            ..
        } = &effects[1]
        else {
            unreachable!()
        };
        let grant = Modification::GrantTriggered(ability.clone());
        let duration = *duration;
        for (index, (squire, aura)) in pairs.enumerate() {
            let id = game.lookup_current_permanent(squire).unwrap();
            if index == 0 {
                game.transform_permanent(id, managym::flow::zones::TransformCause::Instruction);
            }
            let affected = game.affected_permanent(id).unwrap();
            game.apply_continuous(
                Some(source),
                PlayerId(0),
                [affected],
                grant.clone(),
                duration,
            );
            let attachment = game.lookup_current_permanent(aura).unwrap();
            game.state.permanents[attachment]
                .as_mut()
                .unwrap()
                .attached_to = game.state.live(squire).map(AttachmentTarget::Permanent);
        }
    }
    if recipe.state == "krothuss-attack" {
        let game = env.fixture_game_mut();
        let runo = game
            .state
            .permanents
            .iter()
            .flatten()
            .find(|p| game.state[p.object].name == "Runo Stromkirk")
            .unwrap()
            .object;
        game.transform_permanent(
            game.lookup_current_permanent(runo).unwrap(),
            managym::flow::zones::TransformCause::Instruction,
        );
    }
    if matches!(
        recipe.state.as_str(),
        "behold-hand-board" | "warrior-equip-counters" | "loot-variable-mana"
    ) {
        let state = &mut *env.fixture_game_mut().state;
        let mut creatures = 0;
        for permanent in state.permanents.iter_mut().flatten() {
            match state.objects[permanent.object.slot()].name.as_str() {
                "The Theorist, Jace Beleren" => {
                    permanent.change_counters(CounterKind::Loyalty, 3);
                }
                "Gray Ogre"
                    if matches!(
                        recipe.state.as_str(),
                        "warrior-equip-counters" | "loot-variable-mana"
                    ) =>
                {
                    permanent.change_counters(CounterKind::PlusOnePlusOne, creatures % 4);
                    creatures += 1;
                }
                _ => {}
            }
        }
    }
    if recipe.state == "tam-proliferate" {
        let state = &mut *env.fixture_game_mut().state;
        for permanent in state.permanents.iter_mut().flatten() {
            match state.objects[permanent.object.slot()].name.as_str() {
                "Ajani Resolute" | "Chandra, Chill of Compliance" => {
                    permanent.change_counters(CounterKind::Loyalty, 3);
                }
                "Gray Ogre" => {
                    permanent.change_counters(CounterKind::PlusOnePlusOne, 1);
                    permanent.change_counters(CounterKind::Stun, 1);
                }
                _ => {}
            }
        }
        state.players[1].counters.change(CounterKind::Poison, 1);
    }
    if recipe.state == "herald-statics" {
        env.fixture_game_mut().state.players[0].life = 0;
    }
    if matches!(
        recipe.state.as_str(),
        "way-grants"
            | "divided-damage"
            | "keep-one-each-type"
            | "attack-planeswalkers"
            | "krothuss-attack"
            | "command-emblems"
    ) {
        let game = env.fixture_game_mut();
        let state = &mut *game.state;
        let loyalties: Vec<_> = state
            .permanents
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let perm = slot.as_ref()?;
                let loyalty = state[perm.object].loyalty?;
                let target = match recipe.state.as_str() {
                    "keep-one-each-type" | "command-emblems" => 9,
                    "way-grants" => 10,
                    "krothuss-attack" => loyalty,
                    _ => loyalty.max(6),
                };
                Some((idx, target))
            })
            .collect();
        for (idx, target) in loyalties {
            if let Some(perm) =
                state.permanents[managym::state::game_object::PermanentId(idx)].as_mut()
            {
                perm.change_counters(CounterKind::Loyalty, target);
            }
        }
    }
    if matches!(
        recipe.state.as_str(),
        "entry-choices" | "changeling-anthems"
    ) {
        use managym::state::{mana::Color, permanent::ValueChoice};
        const CHOSEN_TYPES: &[&str] = &[
            "Elf", "Goblin", "Ally", "Dragon", "Human", "Soldier", "Wizard", "Cat", "Angel",
            "Demon", "Spirit", "Zombie", "Beast", "Bird", "Warrior", "Knight",
        ];
        let mut courtyard = [0usize; 2];
        let mut automaton = [0usize; 2];
        let mut banner = [0usize; 2];
        let next = |counts: &mut [usize; 2], seat: usize| {
            let i = counts[seat];
            counts[seat] += 1;
            i
        };
        let state = &mut *env.fixture_game_mut().state;
        for permanent in state.permanents.iter_mut().flatten() {
            let seat = permanent.controller.0;
            let choice = match state.objects[permanent.object.slot()].name.as_str() {
                "Secluded Courtyard" => {
                    let i = next(&mut courtyard, seat);
                    Some(ValueChoice::CreatureType(
                        CHOSEN_TYPES[i % CHOSEN_TYPES.len()].into(),
                    ))
                }
                "Adaptive Automaton" => {
                    let i = next(&mut automaton, seat);
                    Some(ValueChoice::CreatureType(
                        CHOSEN_TYPES[i % CHOSEN_TYPES.len()].into(),
                    ))
                }
                "Heraldic Banner" => {
                    let i = next(&mut banner, seat);
                    Some(ValueChoice::Color(Color::COLORS[i % Color::COLORS.len()]))
                }
                _ => None,
            };
            if let Some(choice) = choice {
                permanent.chosen = Some(std::sync::Arc::new(choice));
            }
        }
    }
    if matches!(
        recipe.state.as_str(),
        "wolfrider-payment" | "wolfrider-shortfall" | "feed-delve"
    ) {
        use managym::state::card::ReplacementEffect;
        let state = &mut *env.fixture_game_mut().state;
        let [source] = *state.zones.battlefield_objects(PlayerId(1)) else {
            unreachable!()
        };
        let template = state[source].clone();
        let battlefield = state.zones.battlefield_objects(PlayerId(0)).to_vec();
        for (index, card) in battlefield.into_iter().enumerate() {
            if let [ReplacementEffect::EntersAsCopy { exceptions, .. }] =
                &state[card].replacement_effects[..]
            {
                let exceptions = exceptions.clone();
                state[card].become_copy_of(&template, &exceptions);
                // Tapped and untapped Foods give forage two distinct sacrifice choices.
                if recipe.state == "feed-delve" && index % 2 == 1 {
                    let id = state.permanent_of(card).unwrap();
                    state.permanents[id].as_mut().unwrap().tapped = true;
                }
            }
        }
    }
    if matches!(
        recipe.state.as_str(),
        "villager-night" | "villager-night-static"
    ) {
        use managym::state::{
            ability::DayNight,
            card::{StaticAbility, StaticScope},
            effect::Modification,
            predicate::CardPredicate,
        };
        let game = env.fixture_game_mut();
        if recipe.state == "villager-night-static" {
            let [mountain] = *game.state.zones.battlefield_objects(PlayerId(1)) else {
                unreachable!()
            };
            game.state[mountain].statics.push(StaticAbility::continuous(
                StaticScope::all(CardPredicate::creature()),
                None,
                vec![Modification::LoseAllAbilities],
            ));
        }
        game.scenario_set_day_night(DayNight::Night);
    }
    if recipe.state.starts_with("kuruk-waterbend") {
        benchmark_payments::prepare_kuruk(env.fixture_game_mut());
    }
    if hob::is_state(&recipe.state) {
        hob::prepare(recipe, &mut env);
    }
    vow::prepare(recipe, &mut env);
    if let Some((cohort, _)) = cohort_state(&recipe.state) {
        (cohort.prepare)(recipe, &mut env);
    }
    env.scenario_refresh().unwrap();
    env
}
fn actions(env: &mut Env) -> Vec<Action> {
    env.fixture_game_mut()
        .action_space()
        .unwrap()
        .actions
        .clone()
}
fn first_action(env: &mut Env, kind: &str) -> Option<usize> {
    nth_action(env, kind, 0)
}
fn nth_action(env: &mut Env, kind: &str, nth: usize) -> Option<usize> {
    let offered = actions(env);
    let matching = offered.iter().enumerate().filter(|(_, a)| match kind {
        "cast" => matches!(a, Action::CastSpell { .. }),
        "adventure" => matches!(
            a,
            Action::CastSpell {
                profile: managym::state::card::SpellProfile::Adventure,
                ..
            }
        ),
        "land" => matches!(a, Action::PlayLand { .. }),
        "activate" => matches!(
            a,
            Action::ActivateAbility { .. } | Action::ActivateCardAbility { .. }
        ),
        "attack" => matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        ),
        "block" => matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        ),
        "damage" | "resolve" => matches!(a, Action::PassPriority { .. }),
        "choice" => !matches!(
            a,
            Action::PassPriority { .. }
                | Action::CastSpell { .. }
                | Action::PlayLand { .. }
                | Action::ActivateAbility { .. }
                | Action::ActivateCardAbility { .. }
                | Action::DeclareAttacker { .. }
                | Action::DeclareBlocker { .. }
        ),
        _ => false,
    });
    matching.map(|(index, _)| index).nth(nth)
}
/// The decision a cost choice is made at: each step of `path` takes the nth
/// offered action of a kind. Fixture preparation only.
fn follow(root: &Env, path: &[(&str, usize)]) -> Env {
    let mut env = root.fork().unwrap();
    for &(kind, nth) in path {
        let index = nth_action(&mut env, kind, nth)
            .unwrap_or_else(|| panic!("no {kind} action {nth} on the way to a cost choice"));
        env.step(index as i64).unwrap();
    }
    env
}
/// Tap every mana source at priority, taking the first offer of each choice
/// an ability asks, so the pool holds every unit the board can float.
fn float_everything(root: &Env) -> Env {
    let mut env = root.fork().unwrap();
    for _ in 0..256 {
        let index = if env.action_space_kind() == Some(ActionSpaceKind::Priority) {
            let offered = actions(&mut env);
            let game = env.fixture_game_mut();
            let source = offered.iter().position(|a| match a {
                Action::TapForMana { .. } => true,
                Action::ActivateAbility {
                    permanent,
                    ability_index,
                    ..
                } => game.characteristics(*permanent).activated_abilities[*ability_index]
                    .mana_choices()
                    .is_some(),
                _ => false,
            });
            match source {
                Some(index) => index,
                None => return env,
            }
        } else {
            0
        };
        env.step(index as i64).unwrap();
    }
    panic!("mana sources were still offered after 256 decisions")
}
/// Activate the first permanent ability (Zul Ashur's) and take the first
/// target, returning to priority with its grant in place.
fn granted(root: &Env) -> Env {
    let mut env = root.fork().unwrap();
    let index = actions(&mut env)
        .iter()
        .position(|a| matches!(a, Action::ActivateAbility { .. }))
        .expect("Zul Ashur's ability is offered");
    env.step(index as i64).unwrap();
    for _ in 0..16 {
        if env.action_space_kind() == Some(ActionSpaceKind::Priority)
            && env.fixture_game_mut().state.stack_objects.is_empty()
        {
            return env;
        }
        let pass = actions(&mut env)
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        env.step(pass as i64).unwrap();
    }
    panic!("Zul Ashur's grant never resolved")
}
/// Reach combat by passing priority and declaring every attacker. Bound the
/// preparation trace, not the rules search; error if it never reaches combat.
fn combat(root: &Env, block: bool) -> Option<Env> {
    let mut env = root.fork().unwrap();
    for _ in 0..256 {
        if env.is_game_over() {
            return None;
        }
        let kind = env.action_space_kind().unwrap();
        if kind
            == if block {
                ActionSpaceKind::DeclareBlocker
            } else {
                ActionSpaceKind::DeclareAttacker
            }
        {
            return Some(env);
        }
        let options = actions(&mut env);
        let index = if kind == ActionSpaceKind::DeclareAttacker {
            options.iter().position(|a| {
                matches!(
                    a,
                    Action::DeclareAttacker {
                        attack: Some(_),
                        ..
                    }
                )
            })
        } else {
            options
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
        };
        env.step(index? as i64).unwrap();
        if env.is_game_over() || env.fixture_game_mut().state.turn.turn_number > 1 {
            return None;
        }
    }
    panic!("combat preparation exceeded 256 decisions")
}
/// Finish declarations and stop one pass before combat damage. Both hands
/// retain an instant, so ordinary trivial skipping leaves this priority open.
fn damage(root: &Env) -> Option<Env> {
    use managym::flow::turn::StepKind;
    let mut env = combat(root, true)?;
    // One blocker per attacker: a gang block would stop the measured step
    // at the attacker's damage assignment instead of dealing damage.
    let mut blocked = Vec::new();
    for _ in 0..256 {
        if env.action_space_kind() != Some(ActionSpaceKind::DeclareBlocker) {
            break;
        }
        let offered = actions(&mut env);
        let index = offered
            .iter()
            .position(|action| {
                matches!(action, Action::DeclareBlocker { attacker: Some(attacker), .. }
                    if !blocked.contains(attacker))
            })
            .or_else(|| {
                offered.iter().position(|action| {
                    matches!(action, Action::DeclareBlocker { attacker: None, .. })
                })
            })
            .unwrap_or(0);
        if let Action::DeclareBlocker {
            attacker: Some(attacker),
            ..
        } = offered[index]
        {
            blocked.push(attacker);
        }
        env.step(index as i64).unwrap();
        if env.is_game_over() {
            return None;
        }
    }
    if env.action_space_kind() != Some(ActionSpaceKind::Priority) {
        return None;
    }
    if env.fixture_game_mut().state.priority.consecutive_passes == 0 {
        let index = first_action(&mut env, "damage").unwrap();
        env.step(index as i64).unwrap();
        if env.is_game_over() {
            return None;
        }
    }
    (env.fixture_game_mut().state.turn.current_step_kind() == StepKind::DeclareBlockers)
        .then_some(env)
}

/// Resolve by passing priority and taking the first offered continuation.
/// This is fixture preparation only, never an automation policy for play.
fn reach(root: &Env, label: &str) -> Env {
    use managym::flow::decision::Decision;
    let mut env = root.fork().unwrap();
    let start_turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..1024 {
        let game = env.fixture_game_mut();
        let decision = game.state.suspended_decision.as_ref().map(|p| &p.decision);
        let reached = match label {
            "end-step-trigger" => {
                game.state.turn.current_step_kind() == StepKind::End
                    && !game.state.stack_objects.is_empty()
                    && env.action_space_kind() == Some(ActionSpaceKind::Priority)
            }
            "upkeep-triggers" => {
                game.state.turn.turn_number > start_turn
                    && game.active_player() == PlayerId(0)
                    && game.state.turn.current_step_kind() == StepKind::Upkeep
                    && !game.state.stack_objects.is_empty()
            }
            "retarget" => matches!(decision, Some(Decision::Retarget { .. })),
            "name" => matches!(decision, Some(Decision::NameCard { .. })),
            "object" => matches!(decision, Some(Decision::ChooseObject { .. })),
            "order" => env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers),
            _ => false,
        };
        if reached {
            return env;
        }
        let index = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::PassPriority { .. }
                        | Action::DeclareAttacker { attack: None, .. }
                        | Action::DeclareBlocker { attacker: None, .. }
                )
            })
            .unwrap_or(0);
        env.step(index as i64).unwrap();
        assert!(!env.is_game_over(), "game ended before {label}");
    }
    panic!("fixture never reached {label} in 1024 decisions")
}

/// Stop at the real response to a single stack object. In the Connoisseur
/// position its first resolution must already have recorded the ordinal.
fn before_resolution(mut env: Env, after_first: bool) -> Env {
    let turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..32 {
        let game = env.fixture_game_mut();
        assert_eq!(game.state.turn.turn_number, turn, "missed resolution");
        let ready = game.state.stack_objects.len() == 1
            && game.state.priority.consecutive_passes == 1
            && (!after_first
                || game
                    .state
                    .turn
                    .ability_resolutions_this_turn
                    .iter()
                    .any(|(_, n)| n == 1));
        if ready && env.action_space_kind() == Some(ActionSpaceKind::Priority) {
            return env;
        }
        let next = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("never reached the final resolution pass");
}

// Only pass priority or take the first continuation on this turn. Stop at a
// witnessed decision so trivial skipping cannot silently move the benchmark.
fn advance_to(mut env: Env, kind: ActionSpaceKind) -> Env {
    let turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..256 {
        assert!(!env.is_game_over() && env.fixture_game_mut().state.turn.turn_number == turn);
        if env.action_space_kind() == Some(kind) {
            return env;
        }
        let next = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("missed the {kind:?} checkpoint");
}

/// Resolve the stack, taking the first offer of each choice, until priority
/// returns with nothing on it.
fn settle(mut env: Env) -> Env {
    for _ in 0..256 {
        if env.action_space_kind() == Some(ActionSpaceKind::Priority)
            && env.fixture_game_mut().state.stack_objects.is_empty()
        {
            return env;
        }
        let next = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("fixture never settled");
}

// Pass both seats through turn boundaries, declining combat with other creatures.
fn until(mut env: Env, label: &str, ready: impl Fn(&mut Env) -> bool) -> Env {
    for _ in 0..1024 {
        if ready(&mut env) {
            return env;
        }
        let index = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::PassPriority { .. }
                        | Action::DeclareAttacker { attack: None, .. }
                        | Action::DeclareBlocker { attacker: None, .. }
                )
            })
            .unwrap_or(0);
        env.step(index as i64).unwrap();
        assert!(!env.is_game_over(), "game ended before {label}");
    }
    panic!("missed {label}")
}

fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    if let Some((cohort, _)) = cohort_state(&recipe.state) {
        return (cohort.checkpoints)(root, recipe);
    }
    if hob::is_state(&recipe.state) {
        return hob::checkpoints(recipe, root);
    }
    let mut result = vec![("priority".into(), root.fork().unwrap())];
    match recipe.state.as_str() {
        "web-slinging-payment" => {
            let mut pay = follow(root, &[("cast", 0)]);
            if matches!(
                pay.fixture_game_mut().pending_choice,
                Some(managym::flow::game::PendingChoice::CastCostChoice { .. })
            ) {
                msh::choose(&mut pay, |action| matches!(action, Action::PayCost { .. }));
            }
            assert!(actions(&mut pay)
                .iter()
                .any(|action| matches!(action, Action::TapForMana { .. })));
            result.push(("payment".into(), pay));
        }
        "wolfrider-payment"
        | "wolfrider-shortfall"
        | "feed-delve"
        | "thrill-payment"
        | "reap-payment" => {
            let wolfrider = recipe.state.starts_with("wolfrider");
            let mut pay = root.fork().unwrap();
            let index = if wolfrider {
                let offered = actions(&mut pay);
                let game = pay.fixture_game_mut();
                offered.iter().position(|a| {
                    matches!(a, Action::ActivateAbility { permanent, .. }
                    if game.characteristics(*permanent).name == "Kessig Wolfrider")
                })
            } else {
                first_action(&mut pay, "cast")
            };
            let Some(index) = index else { return result };
            pay.step(index as i64).unwrap();
            // A small board can skip every forced payment choice.
            if !matches!(
                pay.fixture_game_mut().pending_choice,
                Some(managym::flow::game::PendingChoice::Pay { .. })
            ) {
                return result;
            }
            result.push(("payment".into(), pay.fork().unwrap()));
            if wolfrider {
                // Pay with the two lands and a Sculpture before choosing the first exile.
                for _ in 0..6 {
                    if pay.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                        break;
                    }
                    let offered = actions(&mut pay);
                    let index = offered
                        .iter()
                        .position(|a| {
                            matches!(
                                a,
                                Action::TapForMana { .. }
                                    | Action::PayCost { .. }
                                    | Action::ChooseMode { mode: 3, .. }
                            )
                        })
                        .unwrap_or(0);
                    pay.step(index as i64).unwrap();
                }
                assert_eq!(
                    pay.action_space_kind(),
                    Some(ActionSpaceKind::LookAndSelect)
                );
                result.push(("exile".into(), pay));
            } else if recipe.state == "feed-delve"
                && pay.action_space_kind() == Some(ActionSpaceKind::LookAndSelect)
            {
                let delve = follow(&pay, &[("choice", 0)]);
                assert_eq!(delve.action_space_kind(), Some(ActionSpaceKind::PayOrNot));
                result.push(("delve".into(), delve));
            }
            return result;
        }
        "disturb-offers" => {
            let targets = follow(root, &[("cast", 0)]);
            assert_eq!(
                targets.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            result.push(("aura-targets".into(), targets));
            return result;
        }
        "rallier-attack" => {
            let attack = combat(root, false).expect("Militia Rallier declaration");
            result.push(("attack".into(), attack));
            return result;
        }
        "katilda-protection" => {
            let response = follow(root, &[("resolve", 0)]);
            assert_eq!(response.current_agent_index(), Some(1));
            let targets = follow(&response, &[("activate", 0)]);
            assert_eq!(
                targets.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            result.push(("olivia-priority".into(), response));
            result.push(("olivia-targets".into(), targets));
            result.push((
                "block".into(),
                combat(root, true).expect("Vampire block declaration"),
            ));
            return result;
        }
        "comber-aura" => {
            let mut targets = follow(root, &[("cast", 0)]);
            let Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } = actions(&mut targets)[0]
            else {
                panic!("expected the enchanted Comber as the first Aura target");
            };
            let game = targets.fixture_game_mut();
            assert_eq!(
                game.permanent_object(id),
                game.state
                    .zones
                    .battlefield_objects(PlayerId(0))
                    .first()
                    .copied()
            );
            result.push(("aura-targets".into(), targets.fork().unwrap()));
            targets.step(0).unwrap();
            let mut triggers = reach(&targets, "order");
            assert_eq!(actions(&mut triggers).len(), recipe.size + 3);
            result.push(("order".into(), triggers.fork().unwrap()));
            // Stop on the last pass before a Haunting creates a Spirit Cleric.
            for _ in 0..(4 * recipe.size + 32) {
                let game = triggers.fixture_game_mut();
                if game.state.priority.consecutive_passes == 1
                    && game
                        .state
                        .stack_objects
                        .last()
                        .and_then(|top| top.source_object())
                        .is_some_and(|id| game.state[id].name == "Hallowed Haunting")
                    && triggers.action_space_kind() == Some(ActionSpaceKind::Priority)
                {
                    result.push(("resolution".into(), triggers));
                    return result;
                }
                let index = first_action(&mut triggers, "resolve").unwrap_or(0);
                triggers.step(index as i64).unwrap();
            }
            panic!("missed the Spirit Cleric trigger");
        }
        "fleeting-exile" => {
            if recipe.size >= 3 {
                let mut pick = follow(root, &[("activate", 0)]);
                for n in 0..3 {
                    if pick.action_space_kind() != Some(ActionSpaceKind::LookAndSelect) {
                        break; // A forced last pick may be skipped.
                    }
                    assert_eq!(actions(&mut pick).len(), recipe.size - n);
                    result.push((format!("exile-{}", n + 1), pick.fork().unwrap()));
                    pick = follow(&pick, &[("choice", 0)]);
                }
            }
            return result;
        }
        name if vow::is_state(name) => {
            result.extend(vow::checkpoints(recipe, root));
            return result;
        }
        "karn-twobrid" => {
            let hybrid = follow(root, &[("cast", 0)]);
            assert_eq!(hybrid.action_space_kind(), Some(ActionSpaceKind::Modal));
            result.push(("hybrid".into(), hybrid));
            return result;
        }
        "molten-mountains" => {
            let cast = follow(root, &[("cast", 0)]);
            let resolution = before_resolution(cast, false);
            let mut funded = follow(&resolution, &[("resolve", 0)]);
            assert!(funded
                .fixture_game_mut()
                .state
                .delayed_triggers
                .iter()
                .any(|trigger| { trigger.is_mana_trigger().is_some() }));
            result.push(("delayed-mana".into(), funded));
            return result;
        }
        "uldaros-graveyard" => {
            let cast = follow(root, &[("cast", 0)]);
            let resolution = before_resolution(cast, false);
            let targets = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                targets.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            result.push(("graveyard-targets".into(), targets));
            return result;
        }
        "hall-of-echoes" => {
            let mut targets = follow(root, &[("activate", 0)]);
            assert_eq!(
                targets.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            let loot = {
                let game = targets.fixture_game_mut();
                game.state
                    .zones
                    .zone_objects(ZoneType::Battlefield, PlayerId(0))
                    .iter()
                    .filter_map(|&object| game.state.permanent_of(object))
                    .find(|&id| game.characteristics(id).name == "Loot, the Anomaly")
                    .unwrap()
            };
            let index = actions(&mut targets)
                .iter()
                .position(|action| {
                    matches!(action, Action::ChooseTarget {
                    target: managym::state::game_object::Target::Permanent(id), ..
                } if *id == loot)
                })
                .unwrap();
            let mut cast = targets.fork().unwrap();
            cast.step(index as i64).unwrap();
            let resolution = before_resolution(cast, false);
            result.push(("copy-targets".into(), targets));
            result.push(("resolution".into(), resolution));
            return result;
        }
        "karn-batch-entry" | "villager-night" | "villager-night-static" => {
            let cast = follow(root, &[("cast", 0)]);
            let resolution = before_resolution(cast, false);
            result.push(("resolution".into(), resolution));
            return result;
        }
        "tam-proliferate" | "extrapolate-sideboard" | "return-auras" => {
            let (action, label, expected) = match recipe.state.as_str() {
                "tam-proliferate" => ("activate", "proliferate", ActionSpaceKind::ChooseTarget),
                "extrapolate-sideboard" => ("cast", "outside-game", ActionSpaceKind::LookAndSelect),
                _ => ("cast", "attach-aura", ActionSpaceKind::ChooseTarget),
            };
            let started = follow(root, &[(action, 0)]);
            let pending = before_resolution(started, false);
            let choice = follow(&pending, &[("resolve", 0)]);
            assert_eq!(choice.action_space_kind(), Some(expected));
            if recipe.state == "extrapolate-sideboard" {
                let opponent = follow(&choice, &[("choice", 0), ("choice", 0)]);
                assert_eq!(
                    opponent.action_space_kind(),
                    Some(ActionSpaceKind::LookAndSelect)
                );
                result.push(("revealed".into(), opponent));
            }
            result.push((label.into(), choice));
            return result;
        }
        "loot-variable-mana" | "thalia-omnipresence" => return result,

        "behold-hand-board" => {
            result.push(("behold".into(), follow(root, &[("land", 0)])));
            return result;
        }
        "warrior-equip-counters" => {
            result.push(("equip-targets".into(), follow(root, &[("activate", 0)])));
            return result;
        }
        "kuruk-waterbend" | "kuruk-waterbend-ozai" | "bloom-tender-coupled" => return result,
        "blood-payment" | "forebear-graveyard" if recipe.size < 4 => return result,
        "blood-payment" | "forebear-graveyard" => {
            let mut first = root.fork().unwrap();
            let activate = actions(&mut first)
                .iter()
                .position(|a| matches!(a, Action::ActivateCardAbility { .. }))
                .expect("Forebear can return");
            first.step(activate as i64).unwrap();
            let second = follow(&first, &[("choice", 0)]);
            for (label, mut env) in [("sacrifice-first", first), ("sacrifice-second", second)] {
                assert!(actions(&mut env)
                    .iter()
                    .any(|a| matches!(a, Action::SelectCard { .. })));
                result.push((label.into(), env));
            }
            return result;
        }
        "blood-listeners" => {
            let activated = follow(root, &[("activate", 0)]);
            result.push(("sacrifice-order".into(), reach(&activated, "order")));
            let fountain = before_resolution(follow(root, &[("cast", 0)]), false);
            let create = before_resolution(follow(&fountain, &[("resolve", 0)]), false);
            result.push(("resolution".into(), create));
            return result;
        }
        "voldaren-estates" => return result,
        "krothuss-attack" => {
            use managym::flow::decision::Decision;
            let mut env = combat(root, false).expect("attackers");
            result.push(("attack".into(), env.fork().unwrap()));
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let i = first_action(&mut env, "attack").expect("attack the defending player");
                env.step(i as i64).unwrap();
            }
            // Krothuss copies an Octopus twice; Olivia returns the Ogre.
            let mut defenders = 0;
            let mut resolving = false;
            for _ in 0..64 {
                let options = actions(&mut env);
                let game = env.fixture_game_mut();
                let decision = game.state.suspended_decision.as_ref().map(|d| &d.decision);
                if matches!(decision, Some(Decision::EnterAttacking { .. })) {
                    defenders += 1;
                    result.push((format!("enter-attacking-{defenders}"), env.fork().unwrap()));
                    if defenders == 3 {
                        return result;
                    }
                } else if !resolving
                    && !game.state.stack_objects.is_empty()
                    && game.state.priority.consecutive_passes == 1
                    && env.action_space_kind() == Some(ActionSpaceKind::Priority)
                {
                    resolving = true;
                    result.push(("resolution".into(), env.fork().unwrap()));
                }
                let game = env.fixture_game_mut();
                let index = options
                    .iter()
                    .position(|a| match a {
                        Action::ChooseTarget {
                            target: managym::state::target::Target::Permanent(id),
                            ..
                        } => game.state.permanents[*id]
                            .as_ref()
                            .is_some_and(|p| game.state[p.object].name == "Cephalid Inkmage"),
                        _ => false,
                    })
                    .or_else(|| {
                        options
                            .iter()
                            .position(|a| matches!(a, Action::PassPriority { .. }))
                    })
                    .unwrap_or(0);
                env.step(index as i64).unwrap();
            }
            panic!("expected defender choices for two copies and one reanimated creature");
        }
        "fiend-artisan-search" => {
            let mut x_choice = follow(root, &[("activate", 0)]);
            assert_eq!(x_choice.action_space_kind(), Some(ActionSpaceKind::Modal));
            let max_x = actions(&mut x_choice)
                .iter()
                .enumerate()
                .filter_map(|(i, action)| match action {
                    Action::ChooseMode { mode, .. } => Some((*mode, i)),
                    _ => None,
                })
                .max()
                .expect("Fiend Artisan offers X");
            let mut sacrifice = x_choice.fork().unwrap();
            sacrifice.step(max_x.1 as i64).unwrap();
            assert_eq!(
                sacrifice.action_space_kind(),
                Some(ActionSpaceKind::LookAndSelect)
            );
            let resolution = before_resolution(follow(&sacrifice, &[("choice", 0)]), false);
            let search = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                search.action_space_kind(),
                Some(ActionSpaceKind::LookAndSelect)
            );
            result.extend([
                ("announce-x".into(), x_choice),
                ("sacrifice".into(), sacrifice),
                ("resolution".into(), resolution),
                ("search-library".into(), search),
            ]);
            return result;
        }
        "paradise-druid-taps" | "paradise-druid-control" => {
            let mut tapped = follow(root, &[("activate", 0)]);
            if tapped.action_space_kind() != Some(ActionSpaceKind::Priority) {
                tapped = follow(&tapped, &[("choice", 0)]);
            }
            assert!(tapped
                .fixture_game_mut()
                .state
                .permanents
                .iter()
                .flatten()
                .any(|permanent| permanent.tapped));
            result.push(("after-tap".into(), tapped));
            return result;
        }
        "embercleave-wide-attack" => {
            let mut attacking = combat(root, false).expect("declare attackers");
            while attacking.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let index = first_action(&mut attacking, "attack").unwrap_or(0);
                attacking.step(index as i64).unwrap();
            }
            let state = &attacking.fixture_game_mut().state;
            assert_eq!(state.turn.current_step_kind(), StepKind::DeclareAttackers);
            assert_eq!(
                state.combat.as_ref().unwrap().attackers().len(),
                recipe.size
            );
            let resolution = before_resolution(follow(&attacking, &[("cast", 0)]), false);
            let attach = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                attach.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            result.extend([
                ("attackers-declared".into(), attacking),
                ("resolution".into(), resolution),
                ("after-resolution".into(), attach),
            ]);
            return result;
        }
        "tutelage-mill-chain" => {
            let draw = before_resolution(follow(root, &[("cast", 0)]), false);
            let after_draw = follow(&draw, &[("resolve", 0)]);
            let resolution = before_resolution(after_draw, false);
            let mut milled = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                milled
                    .fixture_game_mut()
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, PlayerId(1))
                    .len(),
                // After the blue pairs, two Plains end the repeat.
                recipe.size * 2 + 2
            );
            result.extend([
                ("resolution".into(), resolution),
                ("after-resolution".into(), milled),
            ]);
            return result;
        }
        "joraga-blocks" => {
            let cast = follow(root, &[("cast", 0)]);
            let resolution = before_resolution(cast, false);
            let resolved = follow(&resolution, &[("resolve", 0)]);
            let Some(mut env) = combat(&resolved, true) else {
                // Trivial declarations are skipped in ordinary play.
                return result;
            };
            let mut step = 0;
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareBlocker) {
                result.push((format!("block-{step}"), env.fork().unwrap()));
                env.step(0).unwrap();
                step += 1;
            }
            return result;
        }
        "quality-targets" => {
            // One fork per spell so every enumeration sees the same battlefield.
            let mut priority = root.fork().unwrap();
            for (index, action) in actions(&mut priority).iter().enumerate() {
                let Action::CastSpell { object, .. } = action else {
                    continue;
                };
                let name = priority.fixture_game_mut().state[*object].name.clone();
                let mut cast = root.fork().unwrap();
                cast.step(index as i64).unwrap();
                if cast.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                    result.push((format!("cast-{name}"), cast));
                }
            }
            return result;
        }
        "hare-apparent" => {
            let spell = before_resolution(follow(root, &[("cast", 0)]), false);
            let trigger = before_resolution(follow(&spell, &[("resolve", 0)]), false);
            let mut resolved = follow(&trigger, &[("resolve", 0)]);
            let game = resolved.fixture_game_mut();
            let rabbit = default_content_pack()
                .token_id("token.rabbit")
                .expect("Hare Apparent's Rabbit token is registered");
            let rabbits = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| game.state[p.object].definition_id == rabbit)
                .count();
            assert_eq!(rabbits, recipe.size);
            result.push(("resolution".into(), trigger));
            result.push(("after-resolution".into(), resolved));
            return result;
        }
        "olivia-grants" | "dominating-vampire" | "authority-entry" | "angel-life-gain"
        | "giada-entry" | "banner-choice" | "collector-food" | "mixed-life-gain"
        | "fumigate-panda" | "venom-team" | "blast-discard" | "genesis-wave" | "myojin-discard"
        | "control-auras" | "militant-mill" => {
            let env = match recipe.state.as_str() {
                "militant-mill" => follow(root, &[("cast", 0), ("choice", 8)]),
                "angel-life-gain" | "collector-food" | "mixed-life-gain" | "myojin-discard" => {
                    follow(root, &[("activate", 0)])
                }
                "venom-team" => {
                    let mut env = root.fork().unwrap();
                    for _ in 0..2 {
                        env.fixture_game_mut()
                            .create_token("token.ally", PlayerId(0))
                            .unwrap();
                    }
                    // Injection left a pass-only priority. Start measurement
                    // where the two actual Connoisseur triggers need ordering.
                    let order = reach(&env, "order");
                    result = vec![("order".into(), order.fork().unwrap())];
                    order
                }
                "genesis-wave" => {
                    let mut cast = follow(root, &[("cast", 0)]);
                    // Pick X = size (the highest offered X value) so the top `size`
                    // library cards are revealed and offered for selection.
                    let max_x = actions(&mut cast)
                        .iter()
                        .enumerate()
                        .filter_map(|(i, a)| match a {
                            Action::ChooseMode { mode, .. } => Some((i, *mode)),
                            _ => None,
                        })
                        .max_by_key(|&(_, v)| v)
                        .expect("Genesis Wave offers X choices")
                        .0;
                    cast.step(max_x as i64).unwrap();
                    cast
                }
                _ => follow(root, &[("cast", 0)]),
            };
            let resolution = before_resolution(env, recipe.state == "venom-team");
            let resolved = follow(&resolution, &[("resolve", 0)]);
            if recipe.state == "banner-choice" {
                result.push(("type-group".into(), follow(&resolved, &[("choice", 0)])));
            }
            if matches!(recipe.state.as_str(), "giada-entry" | "angel-life-gain") {
                let mut current = resolved.fork().unwrap();
                while current.action_space_kind() == Some(ActionSpaceKind::Modal) {
                    let next = follow(&current, &[("choice", 0)]);
                    if next.action_space_kind() != Some(ActionSpaceKind::Modal) {
                        result.push(("last-replacement".into(), current));
                        break;
                    }
                    current = next;
                }
            }
            result.push(("resolution".into(), resolution));
            result.push(("after-resolution".into(), resolved));
            return result;
        }
        "ventmaw-pools" | "mixed-pools" => {
            // Declare every attacker and resolve attack triggers so non-step
            // mana pools (EndOfTurn, and EndOfCombat for mixed-pools) are
            // populated at combat priority.
            let mut env = combat(root, false).expect("pool state reaches DeclareAttackers");
            for _ in 0..256 {
                if env.action_space_kind() == Some(ActionSpaceKind::Priority)
                    && env.fixture_game_mut().state.stack_objects.is_empty()
                    && !env.fixture_game_mut().state.players[0]
                        .mana_pool
                        .mana()
                        .classes()
                        .is_empty()
                {
                    if recipe.state == "mixed-pools" {
                        // Float zero-cost fixed taps (Mountain, Goggles, Orb)
                        // so Step, EndOfCombat, EndOfTurn and SpendEffect
                        // classes coexist in the pool beside untapped Prisms.
                        for _ in 0..16 {
                            let offered = actions(&mut env);
                            let Some(index) = offered
                                .iter()
                                .position(|a| matches!(a, Action::TapForMana { .. }))
                            else {
                                break;
                            };
                            env.step(index as i64).unwrap();
                        }
                    }
                    result.push(("pooled".into(), env));
                    return result;
                }
                let offered = actions(&mut env);
                let index = offered
                    .iter()
                    .position(|a| {
                        matches!(
                            a,
                            Action::DeclareAttacker {
                                attack: Some(_),
                                ..
                            }
                        )
                    })
                    .or_else(|| {
                        offered
                            .iter()
                            .position(|a| matches!(a, Action::PassPriority { .. }))
                    })
                    .unwrap_or(0);
                env.step(index as i64).unwrap();
            }
            panic!("{} never resolved its attack triggers", recipe.state);
        }
        "lathril-elves" => {
            if recipe.size >= 10 {
                let mut payment = follow(root, &[("activate", 0)]);
                for tapped in 0..10 {
                    if !actions(&mut payment)
                        .iter()
                        .any(|a| matches!(a, Action::SelectCard { .. }))
                    {
                        break; // Native skipping can pay the last forced tap.
                    }
                    result.push((format!("tapped-{tapped}"), payment.fork().unwrap()));
                    payment = follow(&payment, &[("choice", 0)]);
                }
            }
            return result;
        }
        _ => {}
    }
    if recipe.state == "names" {
        return vec![("name".into(), reach(root, "name"))];
    }
    if let Some(token) = match recipe.state.as_str() {
        "triggers" => Some("token.ally"),
        "entry-cascade" => Some("token.cat_1_1_w"),
        _ => None,
    } {
        let mut entered = root.fork().unwrap();
        entered
            .fixture_game_mut()
            .create_token(token, PlayerId(0))
            .unwrap();
        result.push(("order".into(), reach(&entered, "order")));
    }
    let cost_choices: &[(&str, &[(&str, usize)])] = match recipe.state.as_str() {
        "crew-saddle" => &[
            ("crew", &[("activate", 0)]),
            ("saddle", &[("activate", 1)]),
            ("station", &[("activate", 2)]),
        ],
        "bargain-forage" => &[
            ("bargain", &[("cast", 0), ("choice", 0), ("choice", 0)]),
            ("forage", &[("cast", 1), ("choice", 0)]),
        ],
        "bargain-delve-crowded" => &[
            ("target", &[("cast", 0), ("choice", 0)]),
            ("bargain", &[("cast", 0), ("choice", 0), ("choice", 0)]),
        ],
        _ => &[],
    };
    for (label, path) in cost_choices {
        result.push(((*label).into(), follow(root, path)));
    }
    if recipe.state == "graveyard-routes" {
        result.push(("granted".into(), granted(root)));
    }
    if recipe.state == "float-origins" {
        result.push(("floated".into(), float_everything(root)));
    }
    if recipe.state == "choices" {
        let mut activated = root.fork().unwrap();
        let index = first_action(&mut activated, "activate").unwrap();
        activated.step(index as i64).unwrap();
        result.push(("object".into(), reach(&activated, "object")));
    }
    if recipe.state == "divided-damage" {
        // Activate Chandra's -4 (ability index 2), pick 2 targets, then inspect division offer.
        let mut env = root.fork().unwrap();
        let idx = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::ActivateAbility {
                        ability_index: 2,
                        ..
                    }
                )
            })
            .expect("Chandra -4 offered");
        env.step(idx as i64).unwrap();
        result.push(("target".into(), env.fork().unwrap()));
        // Pick two distinct targets, then decline to enter division.
        for _ in 0..2 {
            let pick = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::ChooseTarget { .. }))
                .expect("target offered");
            env.step(pick as i64).unwrap();
        }
        let decline = actions(&mut env)
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
            .expect("decline offered");
        env.step(decline as i64).unwrap();
        result.push(("divide".into(), env));
    }
    if recipe.state == "keep-one-each-type" {
        // Activate Liliana's -9 (ability index 2) and resolve to opponent's first type pick.
        let mut env = root.fork().unwrap();
        let idx = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::ActivateAbility {
                        ability_index: 2,
                        ..
                    }
                )
            })
            .expect("Liliana -9 offered");
        env.step(idx as i64).unwrap();
        while env.action_space_kind() == Some(ActionSpaceKind::Priority) {
            let pass = first_action(&mut env, "resolve").unwrap();
            env.step(pass as i64).unwrap();
        }
        assert_eq!(
            env.action_space_kind(),
            Some(ActionSpaceKind::LookAndSelect),
            "keep-one-each-type reaches Liliana's type-keep choice"
        );
        result.push(("keep-choice".into(), env));
    }
    if recipe.state == "command-emblems" {
        // Resolve Vivien (-8) and Kaito (-9) ultimates so both static and
        // triggered emblems live in the command zone at priority.
        let mut env = root.fork().unwrap();
        for walker in ["Vivien Reid", "Kaito, Cunning Infiltrator"] {
            let offered = actions(&mut env);
            let idx = {
                let game = env.fixture_game_mut();
                offered
                    .iter()
                    .position(|a| {
                        matches!(
                            a,
                            Action::ActivateAbility {
                                permanent,
                                ability_index: 2,
                                ..
                            } if game.state.permanents[*permanent]
                                .as_ref()
                                .is_some_and(|p| game.state[p.object].name == walker)
                        )
                    })
                    .unwrap_or_else(|| panic!("{walker} ultimate offered"))
            };
            env.step(idx as i64).unwrap();
            while !env.fixture_game_mut().state.stack_objects.is_empty() {
                let pass = first_action(&mut env, "resolve").unwrap();
                env.step(pass as i64).unwrap();
            }
        }
        assert_eq!(
            env.fixture_game_mut()
                .state
                .zones
                .zone_objects(ZoneType::Command, PlayerId(0))
                .len(),
            2,
            "command-emblems creates both emblems"
        );
        result = vec![("emblems".into(), env.fork().unwrap())];
        for (label, block) in [("attack", false), ("block", true)] {
            if let Some(c) = combat(&env, block) {
                result.push((label.into(), c));
            }
        }
        return result;
    }
    if matches!(recipe.state.as_str(), "zones" | "storm-copies") {
        let mut stack = root.fork().unwrap();
        for _ in 0..recipe.size {
            let index =
                first_action(&mut stack, "cast").expect("stack recipe has a payable instant");
            stack.step(index as i64).unwrap();
            while stack.action_space_kind() != Some(ActionSpaceKind::Priority) {
                stack.step(0).unwrap();
            }
        }
        if recipe.state == "storm-copies" {
            stack
                .scenario_force_battlefield(0, "Thousand-Year Storm", true)
                .unwrap();
            stack.scenario_refresh().unwrap();
            let index = first_action(&mut stack, "cast").expect("triggering Pillar Launch");
            stack.step(index as i64).unwrap();
            let mut copy = reach(&stack, "retarget");
            for ordinal in 1..=recipe.size {
                assert_eq!(
                    copy.action_space_kind(),
                    Some(ActionSpaceKind::ChooseTarget)
                );
                result.push((format!("retarget-{ordinal}"), copy.fork().unwrap()));
                let keep = actions(&mut copy)
                    .iter()
                    .position(|a| matches!(a, Action::Decline { .. }))
                    .expect("keep the copied target");
                copy.step(keep as i64).unwrap();
            }
            return result;
        }
        result.push(("stack".into(), stack));
    }
    for (label, block) in [("attack", false), ("block", true)] {
        if let Some(env) = combat(root, block) {
            result.push((label.into(), env));
        }
    }
    if let Some(env) = damage(root) {
        result.push(("damage".into(), env));
    }
    let mut env = root.fork().unwrap();
    if let Some(index) = first_action(&mut env, "cast") {
        env.step(index as i64).unwrap();
        if !env.is_game_over() && env.action_space_kind() != Some(ActionSpaceKind::Priority) {
            result.push(("cast-choice".into(), env));
        }
    }
    result
}
fn config(obs: &Observation) -> ObservationEncoderConfig {
    let mut config = ObservationEncoderConfig::default();
    let limits = &mut config.layout.limits;
    limits.cards_per_player = obs.agent_cards.len().max(obs.opponent_cards.len()).max(60);
    // Keep the benchmark corpus in its original object coordinates.
    limits.permanents_per_player = obs
        .agent_permanents
        .len()
        .max(obs.opponent_permanents.len())
        .max(40);
    limits.actions = obs.action_space.actions.len().max(512);
    let permanents = obs.agent_permanents.iter().chain(&obs.opponent_permanents);
    limits.relations = limits
        .relations
        .max(relation_count(&obs.continuation, permanents));
    limits.facts = 4096;
    limits.events = obs.recent_events.len().max(32);
    config
}
fn surface(env: &mut Env) -> Value {
    json!({"actions": actions(env), "state": env.state_digest().unwrap()})
}
// Hold computed results until the timer stops; JSON formatting is not part
// of action enumeration, search, or observation construction.
#[derive(Serialize)]
#[serde(untagged)]
enum Output {
    Actions {
        actions: Vec<Action>,
    },
    Views {
        views: usize,
    },
    Triggers {
        pending: usize,
    },
    Observation {
        cards: usize,
        permanents: usize,
        actions: usize,
    },
    Steps {
        steps: usize,
    },
    Clone {},
    Search {
        simulations: u64,
        cap_hits: u64,
        scores: Vec<f64>,
    },
}

fn run(
    recipe: &Recipe,
    checkpoint: &str,
    root: &Env,
    layers: &[String],
    allocations: bool,
    digest: &mut blake3::Hasher,
) {
    let actor = root.current_agent_index().unwrap();
    let obs = root.observation_for_player(actor).unwrap();
    let mut config = config(&obs);
    if matches!(recipe.state.as_str(), "last-light" | "settle-wreckage") {
        // The next vector step can expose the searched library.
        for player in root.player_configs() {
            let deck_size = player.deck.main.values().sum();
            config.layout.limits.cards_per_player =
                config.layout.limits.cards_per_player.max(deck_size);
        }
    }
    if matches!(
        recipe.state.as_str(),
        "esper-terra-saga-copies" | "sephiroth-emblem-deaths"
    ) {
        // A response can add a spell above the whole batch of chapters or drains.
        config.layout.limits.stack_objects = config
            .layout
            .limits
            .stack_objects
            .max(obs.stack_objects.len() + 1);
    }
    if recipe.state == "eoe-second" {
        // Each Monitor produces two Drones before Zenith counters the creatures.
        // Each countered creature can put a Terrasymbiosis trigger on the stack.
        config.layout.limits.stack_objects =
            config.layout.limits.stack_objects.max(3 * recipe.size + 5);
    }
    if recipe.state == "storm-copies" {
        // The final retarget leaves N earlier casts, the triggering spell and N copies.
        config.layout.limits.stack_objects =
            config.layout.limits.stack_objects.max(2 * recipe.size + 1);
    }
    if recipe.state == "orcrist-treasures" {
        config.layout.limits.permanents_per_player = config
            .layout
            .limits
            .permanents_per_player
            .max(obs.agent_permanents.len() + recipe.size);
    }
    if recipe.state == "necroduality-copies" {
        // The vector step can put the last copy or the land in hand onto the board.
        config.layout.limits.permanents_per_player += 1;
    }
    if recipe.state == "ultron-copies" {
        // Paying for the last entry creates two animated copies under Doubling Season.
        config.layout.limits.permanents_per_player += 2;
    }
    if recipe.state == "mathemagics-draw-triggers" && checkpoint == "resolution" {
        // The vector step draws 64 cards and offers every draw's triggers.
        let limits = &mut config.layout.limits;
        limits.cards_per_player = limits.cards_per_player.max(65);
        limits.actions = limits.actions.max(64 * recipe.size);
        limits.relations = limits.relations.max(64 * recipe.size + 1);
    }
    let arrays = configured_arrays(&config.layout).unwrap();
    for &layer in LAYERS {
        if !layers.is_empty()
            && !layers
                .iter()
                .any(|v| v == layer || (v == "step" && layer.starts_with("step:")))
        {
            continue;
        }
        let cast_targets = (recipe.state == "quality-targets" && checkpoint.starts_with("cast-"))
            || (recipe.state == "fin_tiered_hand" && checkpoint == "ice-target");
        if layer == "actions"
            && !cast_targets
            && !matches!(
                root.action_space_kind(),
                Some(ActionSpaceKind::Priority | ActionSpaceKind::DeclareBlocker)
            )
        {
            continue;
        }
        if (layer == "step:damage" && checkpoint != "damage")
            || (layer == "step:resolve"
                && !(recipe.state == "mar-massacre" && checkpoint.starts_with("resolution-wave-"))
                && !(recipe.state.starts_with("dft-") && checkpoint.starts_with("resolution-"))
                && !matches!(
                    checkpoint,
                    "resolution"
                        | "before-expiry"
                        | "later-gain"
                        | "horror-resolution"
                        | "resolve-look-five"
                        | "resolve-scry-one"
                        | "resolution-trigger"
                        | "resolution-entry"
                        | "resolution-wipe"
                ))
            || (layer == "step:land"
                && !recipe.state.starts_with("kuruk-waterbend")
                && recipe.state != "fin_exile_play_grants")
        {
            continue;
        }
        let mut probe = root.fork().unwrap();
        let index = match (recipe.state.as_str(), checkpoint, layer) {
            (
                "photon-barrage-copies" | "photon-barrage-targets" | "heroic-feast-targets",
                _,
                "step:choice",
            ) => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::ChooseTarget { .. })),
            ("dft-speed-board", "last-engine-entry", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::SelectCard { .. })),
            ("hawkeye-payment", "choose-x", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode: 3, .. })),
            ("hawkeye-payment", "pay-three", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::PayCost { .. })),
            ("cosmic-cube-window" | "doom-cast-window", _, "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::SelectCard { .. })),
            ("doc-samson-counters", "commit-proliferate", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::Decline { .. })),
            ("heroes-entry" | "heroes-entry-observers", "commit-entry", "step:choice") => {
                actions(&mut probe).iter().position(|a| {
                    if recipe.state == "heroes-entry" && recipe.size == 8 {
                        matches!(a, Action::SelectCard { .. })
                    } else {
                        matches!(a, Action::Decline { .. })
                    }
                })
            }
            ("elrond-mana-triggers-and-bee-wipe", "choose-x", "step:choice") => {
                Some(hob_history::zenith_x(&mut probe, recipe.size))
            }
            ("gogo-ping-copies", "choose-x", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode, .. } if *mode == recipe.size)),
            ("esper-terra-saga-copies", "extra-lore", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode: 2, .. })),
            ("clive-red-devotion", "discard-and-draw", "step:choice") => actions(&mut probe)
                .iter()
                .position(|a| matches!(a, Action::PayCost { .. })),
            ("burglars-plot", _, "step:cast") => first_action(&mut probe, "adventure"),
            _ => layer
                .strip_prefix("step:")
                .and_then(|kind| first_action(&mut probe, kind)),
        };
        if layer.starts_with("step:") && index.is_none() {
            continue;
        }
        let mut times = Vec::new();
        let mut work = Value::Null;
        let mut clone_bytes = None;
        let samples = if allocations { 1 } else { 3 };
        let mut traffic = None;
        for sample in 0..samples {
            let mut env = root.fork().unwrap();
            let mut vector = VectorEnv::new(1, 7, true, [PlayerPolicy::Agent; 2]);
            let mut buffer = Mutex::new(PackedRows::new(&arrays));
            if layer == "vector" {
                vector.reset_all(root.player_configs().to_vec()).unwrap();
                vector.benchmark_load_root(root).unwrap();
            }
            // Cold characteristics attribution: a conservative state write
            // invalidates the cloned caches, without changing any value.
            if layer == "characteristics" {
                let _ = &mut *env.fixture_game_mut().state;
            }
            // Cold payment attribution: preparation already answered these
            // questions, and the fork carries their cached answers.
            if layer == "actions" {
                benchmark_payments::clear_cache(env.fixture_game_mut());
            }
            benchmark_layers::reset();
            benchmark_payments::reset();
            if allocations {
                allocator::start();
            }
            let start = Instant::now();
            let output = match layer {
                "actions" => Output::Actions {
                    actions: if cast_targets {
                        benchmark_layers::cast_targets(env.fixture_game_mut())
                    } else {
                        benchmark_layers::actions(env.fixture_game_mut(), PlayerId(actor))
                    },
                },
                "characteristics" => Output::Views {
                    views: benchmark_layers::characteristics(env.fixture_game_mut()),
                },
                "triggers" => {
                    let game = env.fixture_game_mut();
                    // Feed one controlled entry event to the ordinary indexed
                    // matcher. On the trigger recipe every Ascension sees it.
                    let source = game
                        .state
                        .permanents
                        .iter()
                        .flatten()
                        .find(|p| {
                            matches!(
                                game.state[p.object].name.as_str(),
                                "Gray Ogre" | "Helpful Hunter"
                            )
                        })
                        .or_else(|| game.state.permanents.iter().flatten().next())
                        .map(|p| p.object);
                    if let Some(card) = source {
                        benchmark_layers::triggers(
                            game,
                            GameEvent::CardMoved {
                                object_id: game.state.live(card).expect("battlefield appearance"),
                                departed: None,
                                from: Some(ZoneType::Hand),
                                to: ZoneType::Battlefield,
                                controller: PlayerId(actor),
                                face_down: false,
                                discarded: false,
                                public_source: false,
                                visible: true,
                            },
                        );
                    }
                    Output::Triggers {
                        pending: game.state.pending_triggers.len(),
                    }
                }
                "observe" => {
                    let rows = buffer.get_mut().unwrap();
                    env.append_observation_for_player(actor, rows, &config)
                        .unwrap();
                    let count = |table: &str| *rows.table(table).offsets.last().unwrap() as usize;
                    black_box(&rows);
                    Output::Observation {
                        cards: count("agent_cards") + count("opponent_cards")
                            - obs.agent_sideboard.len(),
                        permanents: count("agent_permanents") + count("opponent_permanents"),
                        actions: count("actions"),
                    }
                }
                "clone" => {
                    black_box(env.fork().unwrap());
                    Output::Clone {}
                }
                "vector" => {
                    let result = vector
                        .step_isolated_packed(&[0], &[true], false, |_, obs, _, _, _| {
                            obs.append_to(&mut buffer.lock().unwrap(), &config)?;
                            Ok(())
                        })
                        .unwrap();
                    if result[0].contains_key("game_error") {
                        panic!("vector failed: {:?}", result[0]);
                    }
                    Output::Steps { steps: 1 }
                }
                "search" => {
                    let scores = env.flat_mc_scores(4, 1, 23, 4).unwrap();
                    Output::Search {
                        simulations: scores.simulations,
                        cap_hits: scores.cap_hits,
                        scores: scores.scores,
                    }
                }
                _ => {
                    env.step(index.unwrap() as i64).unwrap();
                    Output::Steps { steps: 1 }
                }
            };
            if allocations {
                traffic = Some(allocator::stop());
            } else {
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
            let output = serde_json::to_value(output).unwrap();
            let payment = benchmark_payments::snapshot();
            let counters = benchmark_layers::snapshot();
            work = json!({"plans":payment.plans,"calls":payment.calls,"states":payment.states,"max_plan_calls":payment.max_plan_calls,"cache_hits":payment.cache_hits,"cache_misses":payment.cache_misses,"witness_digest":payment.witness_digest,
                "coupled_forks":payment.coupled_forks,"coupled_source_models":payment.coupled_source_models,
                "supply_indexes":payment.supply_indexes,"reserved_source_copies":payment.reserved_source_copies,
                "boards":counters.boards,"source_plans":counters.source_plans,"comparisons":counters.comparisons,"trigger_sources":counters.trigger_sources,"triggers_found":counters.triggers_found});
            if sample == 0 {
                digest.update(
                    &serde_json::to_vec(&(
                        recipe.state.as_str(),
                        recipe.size,
                        checkpoint,
                        layer,
                        &output,
                        payment.witness_digest,
                    ))
                    .unwrap(),
                );
                if layer.starts_with("step:") {
                    digest.update(
                        &serde_json::to_vec(&(
                            env.is_game_over(),
                            env.winner_index(),
                            env.state_digest().unwrap(),
                        ))
                        .unwrap(),
                    );
                    if !env.is_game_over() {
                        digest.update(&serde_json::to_vec(&surface(&mut env)).unwrap());
                    }
                }
                // Clone bytes are allocation traffic, measured separately.
                if layer == "clone" {
                    allocator::start();
                    black_box(root.fork().unwrap());
                    let (_, bytes) = allocator::stop();
                    clone_bytes = Some(bytes);
                }
            }
            if sample == samples - 1 {
                work["output"] = match layer {
                    "search" => {
                        let mut summary = output.clone();
                        summary.as_object_mut().unwrap().remove("scores");
                        summary
                    }
                    "actions" => json!({"actions": output["actions"].as_array().unwrap().len()}),
                    _ => output,
                };
            }
        }
        if let Some(bytes) = clone_bytes {
            work["allocated_bytes"] = json!(bytes);
        }
        let mut row = json!({"state":recipe.state,"size":recipe.size,"checkpoint":checkpoint,"layer":layer,"work":work});
        if let Some((count, bytes)) = traffic {
            row["allocations"] = json!(count);
            row["allocated_bytes"] = json!(bytes);
        } else {
            times.sort_by(f64::total_cmp);
            row["ms"] = json!(times[1]);
        }
        println!("{row}");
    }
}
fn default_sizes(name: &str) -> &'static [usize] {
    if let Some((_, state)) = cohort_state(name) {
        return state.sizes;
    }
    match name {
        "staff-prowess" | "fca-mana-copies" => &[1, 2, 4],
        "getaway-barrel" => &[4, 8, 13],
        "lathril-elves" => &[10, 11, 12],
        "kuruk-waterbend-ozai" => &[4, 6, 8],
        "restricted-filter" | "distinct-restrictions" | "mixed-pools" => &[2, 3, 4],
        _ => &[4, 8, 16],
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut names = Vec::new();
    let mut sizes: Option<Vec<usize>> = None;
    let mut layers = Vec::new();
    let mut recipes = false;
    let mut allocations = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--list" => {
                for (name, description, _) in states() {
                    println!("{name}: {description}");
                }
                return;
            }
            "--list-json" => {
                for (name, _, suite) in states() {
                    println!("{}", json!({"state": name, "suite": suite}));
                }
                return;
            }
            "--recipes" => recipes = true,
            "--allocations" => allocations = true,
            "--sizes" | "--layers" => {
                let option = &args[i];
                i += 1;
                let value = args.get(i).expect("option requires comma-separated values");
                if option == "--sizes" {
                    let given: Vec<usize> = value
                        .split(',')
                        .map(|s| s.parse().expect("positive size"))
                        .collect();
                    assert!(
                        given.iter().all(|&s| s > 0 && s <= 64),
                        "sizes must be 1..64"
                    );
                    sizes = Some(given);
                } else {
                    layers = value.split(',').map(str::to_string).collect();
                    assert!(
                        layers
                            .iter()
                            .all(|s| s == "step" || LAYERS.contains(&s.as_str())),
                        "unknown layer in {value}; layers are step, {}",
                        LAYERS.join(", ")
                    );
                }
            }
            name => {
                assert!(
                    states().any(|(state, _, _)| state == name),
                    "unknown state {name}; --list names the states"
                );
                names.push(args[i].clone());
            }
        }
        i += 1;
    }
    let mut digest = blake3::Hasher::new();
    for (name, _, _) in states() {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }
        for &size in sizes.as_deref().unwrap_or_else(|| default_sizes(name)) {
            let recipe = recipe(name, size);
            let root = build(&recipe);
            for (checkpoint, mut env) in checkpoints(&root, &recipe) {
                if recipes {
                    let actor = env.current_agent_index().unwrap();
                    let observation = env.observation_for_player(actor).unwrap();
                    let capture = env.capture_decision(actor, 0).unwrap();
                    println!(
                        "{}",
                        json!({
                            "recipe": recipe,
                            "checkpoint": checkpoint,
                            "observation": observation.to_json(),
                            "continuation": serde_json::to_string(&observation.continuation).unwrap(),
                            "capture": serde_json::to_string(&capture).unwrap(),
                        })
                    );
                } else {
                    digest.update(&serde_json::to_vec(&surface(&mut env)).unwrap());
                    run(
                        &recipe,
                        &checkpoint,
                        &env,
                        &layers,
                        allocations,
                        &mut digest,
                    );
                }
            }
        }
    }
    if !recipes {
        println!("{}", json!({"digest":digest.finalize().to_hex().as_str()}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use managym::state::card::Keyword;

    #[test]
    fn bargain_delve_playouts_fund_mana_before_exiling_the_sacrifice() {
        let recipe = recipe("bargain-delve-crowded", 10);
        let (_, mut target) = checkpoints(&build(&recipe), &recipe)
            .into_iter()
            .find(|(label, _)| label == "target")
            .unwrap();
        let choices = actions(&mut target).len();
        let scores = target.flat_mc_scores(4, 1, 23, 4).unwrap();
        assert_eq!(scores.simulations, (4 * choices) as u64);
    }

    #[test]
    fn benchmark_state_names_are_unique() {
        let mut names = std::collections::BTreeSet::new();
        for (name, _, _) in states() {
            assert!(names.insert(name), "duplicate benchmark state {name}");
        }
    }

    #[test]
    fn benchmark_states_cover_every_suite() {
        let listed: BTreeMap<_, _> = states().map(|(name, _, suite)| (name, suite)).collect();
        assert_eq!(listed["duplicate-lands"], "core");
        assert_eq!(listed["hone-equipment"], "hob");
        assert_eq!(listed["crawler-exile"], "vow");
        for cohort in COHORTS {
            assert!(!cohort.states.is_empty(), "empty suite {}", cohort.suite);
            for state in cohort.states {
                assert_eq!(listed[state.name], cohort.suite);
            }
        }
    }

    #[test]
    fn maximum_copy_states_fit_the_next_vector_observation() {
        for name in ["storm-copies", "ultron-copies"] {
            let recipe = recipe(name, 16);
            let layers = ["vector".to_string()];
            let mut digest = blake3::Hasher::new();
            for (label, env) in checkpoints(&build(&recipe), &recipe) {
                run(&recipe, &label, &env, &layers, false, &mut digest);
            }
        }
    }

    #[test]
    fn patchwork_crawler_can_inherit_every_donors_ability() {
        let recipe = recipe("crawler-exile", 16);
        assert!(!checkpoints(&build(&recipe), &recipe).is_empty());
    }

    #[test]
    fn hare_apparent_rabbit_entries_visit_no_trigger_sources() {
        let recipe = recipe("hare-apparent", 16);
        let (_, mut trigger) = checkpoints(&build(&recipe), &recipe)
            .into_iter()
            .find(|(label, _)| label == "resolution")
            .unwrap();
        let pass = nth_action(&mut trigger, "resolve", 0).unwrap();
        benchmark_layers::reset();
        trigger.step(pass as i64).unwrap();
        assert_eq!(benchmark_layers::snapshot().trigger_sources, 0);
    }

    #[test]
    fn doc_samson_returning_hydras_visit_no_landfall_sources() {
        let recipe = recipe("doc-samson-counters", 16);
        let (_, mut entry) = checkpoints(&build(&recipe), &recipe)
            .into_iter()
            .find(|(label, _)| label == "resolution-entry")
            .unwrap();
        let pass = nth_action(&mut entry, "resolve", 0).unwrap();
        benchmark_layers::reset();
        entry.step(pass as i64).unwrap();
        let counts = benchmark_layers::snapshot();
        assert_eq!(hob::battlefield_named(&mut entry, 0, "Mossborn Hydra"), 16);
        assert_eq!(counts.triggers_found, 0);
        assert_eq!(counts.trigger_sources, 0);
    }

    #[test]
    fn authority_taps_every_ogre_returned_together() {
        for size in [4, 8, 16] {
            let root = build(&recipe("authority-entry", size));
            let resolving = before_resolution(follow(&root, &[("cast", 0)]), false);
            let mut after = follow(&resolving, &[("resolve", 0)]);
            let game = after.fixture_game_mut();
            let returned: Vec<_> = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| p.controller == PlayerId(0) && game.state[p.object].name == "Gray Ogre")
                .collect();
            assert_eq!(returned.len(), size);
            assert!(returned.iter().all(|p| p.tapped));
            assert_eq!(
                after.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(actions(&mut after).len(), size);
        }
    }

    #[test]
    fn kuruk_land_drop_offers_exhaust_at_twenty_sources() {
        for (name, size) in [
            ("kuruk-waterbend", 18),
            ("kuruk-waterbend", 19),
            ("kuruk-waterbend", 25),
            ("kuruk-waterbend-ozai", 18),
            ("kuruk-waterbend-ozai", 19),
        ] {
            let mut before = build(&recipe(name, size));
            let mut after = follow(&before, &[("land", 0)]);
            for (env, sources) in [(&mut before, size), (&mut after, size + 1)] {
                let game = env.fixture_game_mut();
                let target = game.state.zones.battlefield_objects(PlayerId(1))[0];
                let target = game.state.permanent_of(target).unwrap();
                assert!(game.state.permanents[target].as_ref().unwrap().tapped);
                assert!(game.doesnt_untap(target));
                assert_eq!(env.current_agent_index(), Some(0));
                assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Priority));
                let exhaust = actions(env).into_iter().any(|action| {
                    matches!(action, Action::ActivateAbility { permanent, .. }
                        if env.fixture_game_mut().characteristics(permanent).name == "Avatar Kuruk")
                });
                assert_eq!(exhaust, sources >= 20, "{name} with {sources} sources");
            }
        }
    }

    #[test]
    fn history_positions_reach_the_measured_choices() {
        for (name, kind, count) in [
            ("collector-food", ActionSpaceKind::OrderTriggers, 4),
            ("mixed-life-gain", ActionSpaceKind::OrderTriggers, 4),
            ("fumigate-panda", ActionSpaceKind::ChooseTarget, 2),
            ("blast-discard", ActionSpaceKind::LookAndSelect, 5),
            ("venom-team", ActionSpaceKind::Priority, 2),
        ] {
            let recipe = recipe(name, 4);
            let points = checkpoints(&build(&recipe), &recipe);
            assert!(
                points
                    .iter()
                    .all(|(_, env)| env.action_count().unwrap() > 1),
                "{name}"
            );
            let (_, env) = points
                .iter()
                .find(|(label, _)| label == "after-resolution")
                .unwrap();
            assert_eq!(env.action_space_kind(), Some(kind), "{name}");
            assert_eq!(env.action_count().unwrap(), count, "{name}");
            if name == "venom-team" {
                let view = env.observation_for_player(0).unwrap();
                assert_eq!(view.agent_permanents.len(), 7);
                assert!(view
                    .agent_permanents
                    .iter()
                    .all(|p| p.characteristics.keywords.has(Keyword::Deathtouch)));
            }
        }
        for size in [10, 12] {
            let recipe = recipe("lathril-elves", size);
            let points = checkpoints(&build(&recipe), &recipe);
            let counts: Vec<_> = points
                .iter()
                .skip(1)
                .map(|(_, env)| env.action_count().unwrap())
                .collect();
            assert_eq!(
                counts,
                (0..10)
                    .map(|n| size - n)
                    .take_while(|&n| n > 1)
                    .collect::<Vec<_>>()
            );
        }
    }
    fn assert_choices_at_every_size(name: &str) {
        for &size in default_sizes(name) {
            let recipe = recipe(name, size);
            let points = checkpoints(&build(&recipe), &recipe);
            assert!(points.len() > 1, "{name} at {size}");
            for (label, env) in &points {
                assert!(env.action_count().unwrap() > 1, "{name} {label} at {size}");
            }
        }
    }

    #[test]
    fn msh_boards_reach_each_mechanic_at_size() {
        for state in msh::STATES.iter().chain(msh_connive::STATES) {
            let name = state.name;
            let sizes = if name == "heroes-entry" {
                &[1, 2, 4, 8]
            } else {
                state.sizes
            };
            for &size in sizes {
                let recipe = recipe(name, size);
                let points = checkpoints(&build(&recipe), &recipe);
                assert!(points.len() >= 3, "{name} at {size}");
            }
        }
    }

    #[test]
    fn msh_history_boards_reach_their_mechanic() {
        for state in msh_history::STATES {
            let name = state.name;
            let recipe = recipe(name, 4);
            let points = checkpoints(&build(&recipe), &recipe);
            assert!(!points.is_empty(), "{name}");
            assert!(
                points
                    .iter()
                    .all(|(_, env)| env.action_count().unwrap() > 1),
                "{name}"
            );
        }
    }

    #[test]
    fn msh_batch_stress_shapes_reach_their_choices_at_every_size() {
        for state in msh_batch::STATES {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn msh_final_stress_shapes_reach_their_mechanics() {
        for state in msh_final::STATES {
            assert_choices_at_every_size(state.name);
        }
    }

    #[test]
    fn spg_stress_shapes_reach_their_choices_at_every_size() {
        for state in spg::STATES {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn fin_stress_shapes_reach_their_choices_at_every_size() {
        for state in fin::STATES
            .iter()
            .chain(fin_faces::STATES)
            .chain(fin_equipment::STATES)
            .chain(fin_history::STATES)
        {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn fin_casting_boards_reach_their_choices() {
        for state in fin_casting::STATES {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn hob_history_stress_shapes_reach_their_choices_at_every_size() {
        for state in hob_history::STATES {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn tdm_uncommon_stress_shapes_reach_their_choices_at_every_size() {
        for name in [
            "stalwart-mass-counters",
            "host-mass-death-counters",
            "veteran-counter-kinds",
            "hybrid-payment-search",
            "formation-breaker-blockers",
            "armament-counter-division",
            "stormscale-scion-storm",
            "elspeth-dragonback-landfall",
            "taigam-multi-suspend-upkeep",
            "ureni-damage-division",
            "dragonfire-blade-equip-choices",
            "eerie-ultimatum-graveyard-selection",
            "new-way-forward-source-choice",
        ] {
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn sos_stress_shapes_reach_their_choices_at_every_size() {
        for state in sos::STATES {
            let name = state.name;
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn hob_stress_shapes_reach_their_choices_at_every_size() {
        for name in [
            "bard-draw-chain",
            "amass-army-choice",
            "along-crooked-way-mass-exile",
            "head-of-hunt-wrath",
            "gandalf-spark-division",
            "eagles-kicked-bounce",
        ] {
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn vow_stress_shapes_reach_their_choices_at_every_size() {
        for name in [
            "cleave-hand",
            "prowler-exile",
            "toxrill-slime",
            "grolnok-croak",
            "kaya-tokens",
            "dollhouse-constructs",
        ] {
            assert_choices_at_every_size(name);
        }
    }

    #[test]
    fn recipes_reach_large_boards_and_real_combat_choices() {
        for (name, _, _) in states() {
            let recipe = recipe(name, 4);
            let root = build(&recipe);
            let mut again = build(&recipe);
            let mut first = root.fork().unwrap();
            assert_eq!(surface(&mut first), surface(&mut again), "{name}");
            let points = checkpoints(&root, &recipe);
            if name == "convoke-duplicates" {
                let (_, payment) = points
                    .iter()
                    .find(|(label, _)| label == "cast-choice")
                    .expect("duplicate convoke reaches a payment choice");
                let mut env = payment.fork().unwrap();
                let game = env.fixture_game_mut();
                let mut taps = game
                    .action_space()
                    .unwrap()
                    .actions
                    .iter()
                    .enumerate()
                    .filter_map(|(index, action)| match action {
                        Action::WaterbendTap { permanent, .. } => Some((index, *permanent)),
                        _ => None,
                    });
                let (offer, permanent) = taps.next().expect("a convoke tap");
                assert!(taps.next().is_none());
                let guardians: std::collections::BTreeSet<_> = game
                    .state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| game.state[p.object].name == "Guardian of Vitu-Ghazi")
                    .map(|p| p.object)
                    .collect();
                assert_eq!(guardians.len(), recipe.size);
                let represented = std::iter::once(game.permanent_object(permanent).unwrap())
                    .chain(
                        game.action_aliases()
                            .iter()
                            .filter(|(index, _)| *index == offer)
                            .map(|(_, object)| *object),
                    )
                    .collect();
                assert_eq!(guardians, represented);
            }
            if name == "duplicate-creatures" {
                assert!(points.iter().any(|(label, _)| label == "attack"));
                assert!(points.iter().any(|(label, _)| label == "block"));
                let (_, damage) = points
                    .iter()
                    .find(|(label, _)| label == "damage")
                    .expect("combat damage checkpoint");
                let mut env = damage.fork().unwrap();
                let before = env
                    .observation_for_player(env.current_agent_index().unwrap())
                    .unwrap();
                let index = first_action(&mut env, "damage").unwrap();
                let after = env.step(index as i64).unwrap().0;
                assert!(
                    after.game_over
                        || after.agent_permanents.len() + after.opponent_permanents.len()
                            < before.agent_permanents.len() + before.opponent_permanents.len()
                );
            }
        }
    }
}
