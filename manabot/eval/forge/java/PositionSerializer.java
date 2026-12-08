import forge.card.CardStateName;
import forge.game.CardTraitBase;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

// Explicit wire projection. Never serialize Forge game objects or their toString() output.
final class PositionSerializer {
    record Ref(String kind, int id) {}
    record TargetGroup(int min, int max, List<Ref> candidates) {}
    record Announced(List<List<Ref>> target_groups, boolean kicked, Integer x, List<Integer> modes) {}
    record ActivationCost(String mana, boolean tap, Integer crew) {}
    record AbilityRef(String kind, boolean printed, String trigger_mode, ActivationCost cost, int target_group_count) {}
    record Option(String kind, Ref source, Ref target, String name, List<TargetGroup> target_groups,
                  AbilityRef ability, String cast_route) {
        Option(String kind, Ref source, Ref target, String name, List<TargetGroup> target_groups) {
            this(kind, source, target, name, target_groups, null, null);
        }
    }
    record VisibleCard(
        int id, String name, int owner, int controller, String zone, boolean token, boolean face_down,
        boolean tapped, boolean summoning_sick, int damage, Map<String, Integer> counters,
        Ref attached_to, Integer power, Integer toughness, int color_mask, String types,
        List<String> keywords, boolean entered_this_turn, boolean attacked_this_turn,
        boolean dealt_damage_this_turn, boolean dealt_combat_damage_this_turn
    ) {}
    record Seat(
        int id, int life, int poison, int hand_size, int library_size, int lands_played,
        List<Integer> mana_pool, int cards_drawn, int spells_cast, int life_gained, int life_lost
    ) {}
    record StackItem(int id, String kind, Integer controller, Ref source, Announced announced, AbilityRef ability) {}
    record PendingTrigger(Ref source, AbilityRef ability, List<TargetGroup> target_groups, Integer mode_count) {}
    record Attack(Ref attacker, Ref defender, List<Ref> blockers, boolean blocked) {}
    record Position(
        int viewer, int turn, String phase, Integer active_player, Integer priority_player,
        List<Seat> seats, List<VisibleCard> cards, List<StackItem> stack, StackItem resolving, List<Attack> combat,
        List<PendingTrigger> pending_triggers
    ) {}

    static final List<ZoneType> PUBLIC_ZONES = List.of(
        ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Stack, ZoneType.Command
    );

    private PositionSerializer() {}

    static Ref ref(GameEntity entity) {
        return new Ref(entity instanceof Player ? "player" : "card", entity.getId());
    }

    static boolean visible(Card card, Player viewer) {
        return !card.isImmutable() && ((card.isInZone(ZoneType.Hand) && card.getOwner().equals(viewer))
            || PUBLIC_ZONES.stream().anyMatch(card::isInZone));
    }

    static String visibleName(Card card, Player viewer) {
        if (!visible(card, viewer) || (card.isFaceDown() && !card.mayPlayerLook(viewer))) {
            return null;
        }
        return card.getPaperCard() == null ? card.getName() : card.getPaperCard().getName();
    }

    static Ref visibleRef(GameObject target, Player viewer) {
        if (target instanceof Card card && !visible(card, viewer)) {
            return null;
        }
        if (target instanceof GameEntity entity) {
            return ref(entity);
        }
        if (target instanceof SpellAbility ability) {
            return new Ref("stack", ability.getId());
        }
        return null;
    }

    private static Integer seat(Player player) {
        return player == null ? null : player.getId();
    }

    private static VisibleCard card(Card card, Player viewer, ZoneType zone) {
        var counters = new LinkedHashMap<String, Integer>();
        card.getCounters().entrySet().forEach(c -> counters.put(c.getElement().getName(), c.getCount()));
        boolean battlefield = zone == ZoneType.Battlefield;
        boolean creature = battlefield && card.isCreature();
        boolean hideCharacteristics = !battlefield && card.isFaceDown() && !card.mayPlayerLook(viewer);
        var history = card.getDamageHistory();
        return new VisibleCard(
            card.getId(), visibleName(card, viewer), card.getOwner().getId(), card.getController().getId(),
            zone.name(), card.isToken(), card.isFaceDown(), battlefield && card.isTapped(),
            battlefield && card.hasSickness(), battlefield ? card.getDamage() : 0, counters,
            visibleRef(card.getAttachedTo(), viewer),
            creature ? card.getNetPower() : null, creature ? card.getNetToughness() : null,
            hideCharacteristics ? 0 : card.getColor().getColor(),
            hideCharacteristics ? "" : card.getType().toString(),
            battlefield ? card.getKeywords().stream().map(k -> k.getOriginal()).toList() : List.of(),
            battlefield && card.getTurnInZone() == card.getGame().getPhaseHandler().getTurn(),
            battlefield && history.getCreatureAttacksThisTurn() > 0,
            battlefield && card.getTotalDamageDoneBy() > 0,
            battlefield && history.getDamageDoneThisTurn(null, true, null, null, card, card.getController(), null) > 0
        );
    }

    static List<SpellAbility> targetingParts(SpellAbility ability) {
        var parts = new ArrayList<SpellAbility>();
        for (var part = ability; part != null; part = part.getSubAbility()) {
            if (part.usesTargeting()) {
                parts.add(part);
            }
        }
        return parts;
    }

    static boolean splitDifferentControllers(SpellAbility part) {
        // Managym expresses a fixed pair (Run Away Together) as two ordered
        // singleton clauses, with the second controller depending on the first.
        var restriction = part.getTargetRestrictions();
        return restriction.isDifferentControllers() && "2".equals(restriction.getMinTargets())
            && "2".equals(restriction.getMaxTargets()) && !part.isDividedAsYouChoose();
    }

    private static String triggerMode(Trigger trigger) {
        return switch (trigger.getMode()) {
            case ChangesZone, ChangesZoneAll -> {
                String origin = trigger.getOriginalParam("Origin");
                String destination = trigger.getOriginalParam("Destination");
                if ("Battlefield".equals(destination)) yield "enters";
                if ("Battlefield".equals(origin) && "Graveyard".equals(destination)) yield "dies";
                if ("Battlefield".equals(origin) && "Any".equals(destination)) yield "leaves";
                yield null;
            }
            case Phase -> trigger.getOriginalParam("Phase");
            default -> trigger.getMode().name();
        };
    }

    static AbilityRef abilityRef(SpellAbility ability, Card source, int clauses) {
        if (ability.isSpell() || ability.isLandAbility()) {
            return null;
        }
        var trigger = ability.getTrigger();
        var original = ability.getOriginalAbility();
        CardTraitBase printedTrait = trigger != null ? trigger : original != null ? original : ability;
        var keyword = printedTrait.getKeyword();
        Integer crew = null;
        boolean prowess = false;
        boolean printed = source != null && !source.isImmutable() && !source.isCloned()
            && !source.isFaceDown() && !ability.isCopied() && printedTrait.isIntrinsic()
            && printedTrait.getCardStateName() == CardStateName.Original
            && (trigger == null ? ability.isIntrinsic() : trigger.getSpawningAbility() == null);
        if (printed && keyword != null) {
            var face = source.getOriginalState(CardStateName.Original);
            boolean intrinsic = keyword.isIntrinsic() && face.hasIntrinsicKeyword(keyword.getOriginal());
            prowess = intrinsic && trigger != null && "Prowess".equals(keyword.getOriginal());
            if (intrinsic && trigger == null && ability.isCrew()
                    && ("Crew:" + keyword.getAmount()).equals(keyword.getOriginal())) {
                crew = keyword.getAmount();
            }
            printed = prowess || crew != null;
        }
        var costs = printed && trigger == null && ability.isActivatedAbility()
            ? ((SpellAbility) printedTrait).getPayCosts() : null;
        return new AbilityRef(ability.isTrigger() ? "trigger" : "ability", printed,
            prowess ? "Prowess" : printed && trigger != null ? triggerMode(trigger) : null,
            costs == null ? null : new ActivationCost(
                costs.hasNoManaCost() ? "" : costs.getTotalMana().toString(), costs.hasTapCost(), crew),
            clauses);
    }

    private static StackItem stackItem(SpellAbility ability, Card source, Player viewer) {
        var parts = targetingParts(ability);
        var groups = new ArrayList<List<Ref>>();
        boolean targetsVisible = true;
        for (var part : parts) {
            var targets = new ArrayList<Ref>();
            boolean split = splitDifferentControllers(part);
            for (var target : part.getTargets()) {
                var reference = visibleRef(target, viewer);
                targetsVisible &= reference != null;
                if (split) {
                    groups.add(reference == null ? List.of() : List.of(reference));
                } else if (reference != null) {
                    targets.add(reference);
                }
            }
            if (!split) {
                groups.add(targets);
            }
        }
        var identity = abilityRef(ability, source != null && visible(source, viewer) ? source : null, groups.size());
        if (source != null && source.isImmutable()) {
            source = source.getEffectSource();
        }
        var modeChoices = ability.getAdditionalAbilityList("Choices");
        var modes = ability.getChosenList() == null ? List.<Integer>of()
            : ability.getChosenList().stream().map(chosen -> {
                if (modeChoices == null) {
                    return -1;
                }
                for (int i = 0; i < modeChoices.size(); i++) {
                    if (modeChoices.get(i).getMapParams().equals(chosen.getMapParams())) {
                        return i;
                    }
                }
                return -1;
            }).toList();
        if (identity != null && (modes.contains(-1) || !targetsVisible)) {
            identity = new AbilityRef(identity.kind(), false, identity.trigger_mode(), identity.cost(), groups.size());
            modes = List.of();
        }
        return new StackItem(
            ability.getId(), ability.isSpell() ? "spell" : ability.isTrigger() ? "trigger" : "ability",
            seat(ability.getActivatingPlayer()), visibleRef(source, viewer),
            new Announced(groups, ability.isKicked(), ability.getXManaCostPaid(), modes), identity
        );
    }

    static Position capture(Player viewer, List<PendingTrigger> pending) {
        var game = viewer.getGame();
        var phase = game.getPhaseHandler();
        var seats = new ArrayList<Seat>();
        var cards = new ArrayList<VisibleCard>();
        for (Player player : game.getRegisteredPlayers()) {
            var mana = new ArrayList<Integer>();
            player.getManaPool().forEach(m -> mana.add((int) m.getColor()));
            seats.add(new Seat(
                player.getId(), player.getLife(), player.getPoisonCounters(),
                player.getCardsIn(ZoneType.Hand).size(), player.getCardsIn(ZoneType.Library).size(),
                player.getLandsPlayedThisTurn(), mana, player.getNumDrawnThisTurn(),
                player.getSpellsCastThisTurn(), player.getLifeGainedThisTurn(), player.getLifeLostThisTurn()
            ));
        }
        var liveStack = game.getStack();
        var resolvingAbility = liveStack.isResolving() ? liveStack.getResolvingAbility() : null;
        var resolving = resolvingAbility == null ? null
            : stackItem(resolvingAbility, resolvingAbility.getHostCard(), viewer);
        var stack = new ArrayList<StackItem>();
        for (var instance : liveStack) {
            var ability = instance.getSpellAbility();
            // Forge removes the resolving instance only after its callbacks.
            if (resolving == null || ability.getId() != resolving.id()) {
                stack.add(stackItem(ability, instance.getSourceCard(), viewer));
            }
        }
        var stackedCards = new HashSet<Ref>();
        for (var item : stack) {
            if ("spell".equals(item.kind())) {
                stackedCards.add(item.source());
            }
        }
        if (resolving != null && "spell".equals(resolving.kind())) {
            stackedCards.add(resolving.source());
        }
        viewer.getCardsIn(ZoneType.Hand).stream().filter(c -> visible(c, viewer))
            .forEach(c -> cards.add(card(c, viewer, ZoneType.Hand)));
        for (ZoneType zone : PUBLIC_ZONES) {
            for (Card c : game.getCardsIn(zone)) {
                if (visible(c, viewer) && (zone != ZoneType.Stack || stackedCards.contains(ref(c)))) {
                    cards.add(card(c, viewer, zone));
                }
            }
        }

        var combat = new ArrayList<Attack>();
        Combat liveCombat = game.getCombat();
        if (liveCombat != null) {
            for (Card attacker : liveCombat.getAttackers()) {
                combat.add(new Attack(
                    ref(attacker), ref(liveCombat.getDefenderByAttacker(attacker)),
                    liveCombat.getBlockers(attacker).stream().map(PositionSerializer::ref).toList(),
                    liveCombat.isBlocked(attacker)
                ));
            }
        }
        return new Position(viewer.getId(), phase.getTurn(), phase.getPhase() == null ? null : phase.getPhase().name(),
            seat(phase.getPlayerTurn()), seat(phase.getPriorityPlayer()), seats, cards, stack, resolving, combat, pending);
    }
}
