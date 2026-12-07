//! Scene terms constructed outside the serialized rules programs.
use super::{field, variant, Word};

macro_rules! scene_words {
    ($name:ident { $($variant:ident => $word:expr),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum $name {
            $($variant),+
        }

        impl $name {
            #[cfg(any(feature = "python", test))]
            pub(super) const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub(super) fn word(self) -> Word {
                match self {
                    $(Self::$variant => $word),+
                }
            }
        }
    };
}

scene_words!(AnswerLabel {
    Ability => field("ability"),
    Accepting => field("accepting"),
    Beheld => field("beheld"),
    By => field("by"),
    Cards => field("cards"),
    Chosen => field("chosen"),
    Context => field("context"),
    Controller => field("controller"),
    CountersOnDecline => field("counters_on_decline"),
    Damage => field("damage"),
    Defender => field("defender"),
    DiscardController => field("discard_controller"),
    Discarded => field("discarded"),
    ExiledObject => field("exiled_object"),
    From => field("from"),
    Grantee => field("grantee"),
    Grantor => field("grantor"),
    Inherited => field("inherited"),
    Looked => field("looked"),
    Opponent => field("opponent"),
    Order => field("order"),
    Owner => field("owner"),
    Payment => field("payment"),
    Player => field("player"),
    Recipient => field("recipient"),
    Remaining => field("remaining"),
    Remembered => field("remembered"),
    Resolving => field("resolving"),
    Returned => field("returned"),
    Sacrificed => field("sacrificed"),
    Selected => field("selected"),
    Tapped => field("tapped"),
    Target => field("target"),
    Watched => field("watched"),
});

scene_words!(AskTerm {
    AdditionalCosts => field("additional_costs"),
    AttachedTo => field("attached_to"),
    Chosen => field("chosen"),
    Counters => field("counters"),
    DistinctNames => field("distinct_names"),
    Division => field("division"),
    Hybrid => field("hybrid"),
    Name => field("name"),
    Order => field("order"),
    Revealed => field("revealed"),
    X => field("x"),
    Behold => variant("CostComponent::Behold"),
    ExileFromHand => variant("CostComponent::ExileFromHand"),
    Mana => variant("CostComponent::Mana"),
    ReturnToHand => variant("CostComponent::ReturnToHand"),
    Sacrifice => variant("CostComponent::Sacrifice"),
    Tap => variant("CostComponent::Tap"),
    TapPays => variant("CostComponent::TapPays"),
    TapPower => variant("CostComponent::TapPower"),
    AddCounters => variant("Effect::AddCounters"),
    AddMana => variant("Effect::AddMana"),
    CastSpell => variant("Effect::CastSpell"),
    ChoosePile => variant("Effect::ChoosePile"),
    Discard => variant("Effect::Discard"),
    ExileLinked => variant("Effect::ExileLinked"),
    Learn => variant("Effect::Learn"),
    ManifestDread => variant("Effect::ManifestDread"),
    MayPay => variant("Effect::MayPay"),
    Modal => variant("Effect::Modal"),
    PartitionPiles => variant("Effect::PartitionPiles"),
    Proliferate => variant("Effect::Proliferate"),
    Scry => variant("Effect::Scry"),
    SelectCards => variant("Effect::SelectCards"),
    Surveil => variant("Effect::Surveil"),
    Bottom => variant("LibraryEnd::Bottom"),
    ObjectSelectorChosen => variant("ObjectSelector::Chosen"),
    EntersAsCopy => variant("ReplacementEffect::EntersAsCopy"),
    Attackers => variant("Rule::Attackers"),
    Blockers => variant("Rule::Blockers"),
    CombatDamage => variant("Rule::CombatDamage"),
    LegendRule => variant("Rule::LegendRule"),
    Mulligan => variant("Rule::Mulligan"),
    Priority => variant("Rule::Priority"),
    Replacements => variant("Rule::Replacements"),
    Triggers => variant("Rule::Triggers"),
    Battlefield => variant("ZoneType::Battlefield"),
    Library => variant("ZoneType::Library"),
});

scene_words!(TextTerm {
    AnswerTerm => field("answer_term"),
    CountersOnDecline => field("counters_on_decline"),
    CounterPutThisTurn => field("counter_put_this_turn"),
    EffectiveCharacteristics => field("effective_characteristics"),
    EnteredThisTurn => field("entered_this_turn"),
    Face => field("face"),
    FaceDown => field("face_down"),
    FaceUp => field("face_up"),
    First => field("first"),
    Free => field("free"),
    Group => field("group"),
    Inherited => field("inherited"),
    Kept => field("kept"),
    NextAnswerTerm => field("next_answer_term"),
    OnceEachTurn => field("once_each_turn"),
    Permission => field("permission"),
    Pile => field("pile"),
    PowerUpActivations => field("power_up_activations"),
    Prepared => field("prepared"),
    Revealed => field("revealed"),
    Second => field("second"),
    Source => field("source"),
    Waterbend => field("waterbend"),
    ActivateAbility => variant("Action::ActivateAbility"),
    CastSpell => variant("Action::CastSpell"),
    Decline => variant("Action::Decline"),
    Foretell => variant("Action::Foretell"),
    LearnTakeLesson => variant("Action::LearnTakeLesson"),
    PassPriority => variant("Action::PassPriority"),
    PayCost => variant("Action::PayCost"),
    PlayLand => variant("Action::PlayLand"),
    TurnFaceUp => variant("Action::TurnFaceUp"),
    ReturnToHand => variant("CostComponent::ReturnToHand"),
    Sacrifice => variant("CostComponent::Sacrifice"),
    Discard => variant("Effect::Discard"),
    Tap => variant("Effect::Tap"),
    Bottom => variant("LibraryEnd::Bottom"),
    Copy => variant("Modification::Copy"),
    PrintedFlashback => variant("PlayRoute::PrintedFlashback"),
    GrantedFlashback => variant("PlayRoute::GrantedFlashback"),
    Mulligan => variant("Rule::Mulligan"),
    Battlefield => variant("ZoneType::Battlefield"),
});
