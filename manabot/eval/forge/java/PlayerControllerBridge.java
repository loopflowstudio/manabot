import forge.LobbyPlayer;
import forge.ai.ComputerUtilAbility;
import forge.ai.ComputerUtilCost;
import forge.ai.PlayerControllerAi;
import forge.card.ColorSet;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.cost.Cost;
import forge.game.keyword.Keyword;
import forge.game.player.DelayedReveal;
import forge.game.player.Player;
import forge.game.player.PlayerActionConfirmMode;
import forge.game.replacement.ReplacementEffect;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.Spell;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import forge.util.collect.FCollectionView;
import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

final class PlayerControllerBridge extends PlayerControllerAi {
    private final BridgeRunner.Decisions decisions;
    private SpellAbility selectedPlay;
    private List<PositionSerializer.Ref> selectedTargets = List.of();
    private boolean passAfterRejection;

    PlayerControllerBridge(Game game, Player player, LobbyPlayer lobby, BridgeRunner.Decisions decisions) {
        super(game, player, lobby);
        this.decisions = decisions;
    }

    private String name(Card card) {
        return card == null ? null : PositionSerializer.visibleName(card, player);
    }

    private <T> T delegate(String method, Card card, String reason, Supplier<T> choose) {
        if ("rejected_reply".equals(reason) || "illegal_declaration".equals(reason)) {
            decisions.rejected();
        }
        decisions.fallback(player, method, name(card), reason);
        return choose.get();
    }

    private <T> T unsupported(String method, SpellAbility ability, Supplier<T> choose) {
        return delegate(method, ability == null ? null : ability.getHostCard(), "unsupported_prompt", choose);
    }

    private static String declineReason(BridgeRunner.Reply reply) {
        if (!"fallback".equals(reply.action())) {
            return "rejected_reply";
        }
        return reply.reason() == null ? "policy_declined" : reply.reason();
    }

    private PositionSerializer.Option cardOption(String kind, Card card) {
        return new PositionSerializer.Option(kind, PositionSerializer.ref(card), null, name(card), List.of());
    }

    private static SpellAbility targetingPart(SpellAbility ability) {
        for (var part = ability; part != null; part = part.getSubAbility()) {
            if (part.usesTargeting()) {
                return part;
            }
        }
        return null;
    }

    private List<GameEntity> targetMenu(SpellAbility part) {
        return part == null ? List.of() : part.getTargetRestrictions().getAllCandidates(part).stream()
            .filter(entity -> PositionSerializer.visibleRef(entity, player) != null).toList();
    }

    @Override
    public List<SpellAbility> chooseSpellAbilityToPlay() {
        if (passAfterRejection) {
            passAfterRejection = false;
            return null;
        }
        var cards = new CardCollection(player.getCardsIn(ZoneType.Hand));
        for (var zone : PositionSerializer.PUBLIC_ZONES) {
            if (zone != ZoneType.Stack) {
                cards.addAll(getGame().getCardsIn(zone));
            }
        }

        var abilities = new ArrayList<SpellAbility>();
        var options = new ArrayList<PositionSerializer.Option>();
        for (var card : cards) {
            for (var ability : card.getAllPossibleAbilities(player, true)) {
                if (ability.isManaAbility() || !ability.canPlay()
                        || !ComputerUtilCost.canPayCost(ability, player, false)
                        || !ComputerUtilAbility.isFullyTargetable(ability)) {
                    continue;
                }
                abilities.add(ability);
                var targets = targetMenu(targetingPart(ability)).stream().map(PositionSerializer::ref).toList();
                options.add(new PositionSerializer.Option(
                    ability.isLandAbility() ? "land" : ability.isSpell() ? "spell" : "ability",
                    PositionSerializer.ref(card), null, name(card), targets
                ));
            }
        }

        if (options.isEmpty()) {
            decisions.autoPass();
            return null;
        }
        String method = "chooseSpellAbilityToPlay";
        var reply = decisions.ask(player, method, options, 0, 1);
        if ("pass".equals(reply.action())) {
            decisions.accepted();
            return null;
        }
        int index = reply.choices().size() == 1 ? reply.choices().get(0) : -1;
        if ("play".equals(reply.action()) && index >= 0 && index < abilities.size()
                && options.get(index).targets().containsAll(reply.targets())) {
            var part = targetingPart(abilities.get(index));
            if (part != null && targetingPart(part.getSubAbility()) != null) {
                return delegate(method, part.getHostCard(), "multiple_target_groups", super::chooseSpellAbilityToPlay);
            }
            selectedPlay = abilities.get(index);
            selectedTargets = reply.targets();
            return List.of(selectedPlay);
        }
        return delegate(method, null, declineReason(reply), super::chooseSpellAbilityToPlay);
    }

    @Override
    public boolean playChosenSpellAbility(SpellAbility ability) {
        if (ability != selectedPlay) {
            return super.playChosenSpellAbility(ability);
        }
        List<PositionSerializer.Ref> targets = selectedTargets;
        selectedPlay = null;
        selectedTargets = List.of();

        boolean played;
        if (ability.isLandAbility()) {
            played = ability.canPlay();
            if (played) {
                ability.resolve();
            }
        } else {
            var part = targetingPart(ability);
            if (part != null && (targets.size() < part.getMinTargets() || targets.size() > part.getMaxTargets())) {
                played = false;
            } else {
                played = playWithRollback(ability, part == null ? null : cast -> {
                    var targeting = targetingPart(cast);
                    if (targeting == null) {
                        return;
                    }
                    targeting.resetTargets();
                    var legal = targetMenu(targeting);
                    for (var target : targets) {
                        legal.stream().filter(e -> PositionSerializer.ref(e).equals(target)).findFirst()
                            .ifPresent(e -> targeting.getTargets().add(e));
                    }
                });
            }
        }
        if (played) {
            decisions.accepted();
        } else {
            decisions.rejected();
            passAfterRejection = true;
        }
        return played;
    }

    private static boolean validSelection(BridgeRunner.Reply reply, int options, int min, int max) {
        var indices = reply.choices();
        return "select".equals(reply.action()) && indices.size() >= min && indices.size() <= max
            && new HashSet<>(indices).size() == indices.size()
            && indices.stream().allMatch(index -> index >= 0 && index < options);
    }

    private CardCollection selectCards(String method, Card source, List<Card> cards, int min, int max,
                                       Supplier<CardCollection> stock) {
        if (cards.isEmpty()) {
            return new CardCollection();
        }
        var options = cards.stream().map(c -> cardOption("card", c)).toList();
        var reply = decisions.ask(player, method, options, min, max);
        if (!validSelection(reply, cards.size(), min, max)) {
            return delegate(method, source, declineReason(reply), stock);
        }
        var selected = new CardCollection();
        reply.choices().forEach(i -> selected.add(cards.get(i)));
        decisions.accepted();
        return selected;
    }

    @Override
    public boolean mulliganKeepHand(Player firstPlayer, int cardsToReturn) {
        String method = "mulliganKeepHand";
        var reply = decisions.ask(player, method,
            List.of(new PositionSerializer.Option("first_player", null, PositionSerializer.ref(firstPlayer), null, List.of())),
            cardsToReturn, cardsToReturn);
        if ("keep".equals(reply.action()) || "mulligan".equals(reply.action())) {
            decisions.accepted();
            return "keep".equals(reply.action());
        }
        return delegate(method, null, declineReason(reply), () -> super.mulliganKeepHand(firstPlayer, cardsToReturn));
    }

    @Override
    public CardCollectionView tuckCardsViaMulligan(CardCollectionView hand, int cardsToReturn) {
        return selectCards("tuckCardsViaMulligan", null, List.copyOf(hand), cardsToReturn, cardsToReturn,
            () -> new CardCollection(super.tuckCardsViaMulligan(hand, cardsToReturn)));
    }

    private ImmutablePair<CardCollection, CardCollection> arrange(
            String method, CardCollection top, Supplier<ImmutablePair<CardCollection, CardCollection>> stock) {
        // Forge explicitly lets this seat look at these cards, but not the rest of its library.
        var options = top.stream().map(c ->
            new PositionSerializer.Option("card", PositionSerializer.ref(c), null, c.getName(), List.of())
        ).toList();
        var reply = decisions.ask(player, method, options, 0, top.size());
        if (!validSelection(reply, top.size(), 0, top.size())) {
            return delegate(method, null, declineReason(reply), stock);
        }
        var leave = new CardCollection();
        reply.choices().forEach(i -> leave.add(top.get(i)));
        var move = new CardCollection(top);
        move.removeAll(leave);
        decisions.accepted();
        return ImmutablePair.of(leave, move);
    }

    @Override
    public ImmutablePair<CardCollection, CardCollection> arrangeForScry(CardCollection top) {
        return arrange("arrangeForScry", top, () -> super.arrangeForScry(top));
    }

    @Override
    public ImmutablePair<CardCollection, CardCollection> arrangeForSurveil(CardCollection top) {
        return arrange("arrangeForSurveil", top, () -> super.arrangeForSurveil(top));
    }

    @Override
    public CardCollectionView chooseCardsToDiscardToMaximumHandSize(int count) {
        return selectCards("chooseCardsToDiscardToMaximumHandSize", null,
            List.copyOf(player.getCardsIn(ZoneType.Hand)), count, count,
            () -> new CardCollection(super.chooseCardsToDiscardToMaximumHandSize(count)));
    }

    @Override
    public CardCollection chooseCardsToDiscardFrom(Player who, SpellAbility sa, CardCollection cards,
            int min, int max, CardCollectionView visibleToChooser) {
        if (who != player) {
            return unsupported("chooseCardsToDiscardFrom", sa,
                () -> super.chooseCardsToDiscardFrom(who, sa, cards, min, max, visibleToChooser));
        }
        return selectCards("chooseCardsToDiscardFrom", sa.getHostCard(), List.copyOf(cards), min, max,
            () -> super.chooseCardsToDiscardFrom(who, sa, cards, min, max, visibleToChooser));
    }

    @Override
    public CardCollectionView choosePermanentsToSacrifice(SpellAbility sa, int min, int max,
            CardCollectionView cards, String message) {
        return selectCards("choosePermanentsToSacrifice", sa.getHostCard(), List.copyOf(cards), min, max,
            () -> new CardCollection(super.choosePermanentsToSacrifice(sa, min, max, cards, message)));
    }

    private record Assignment(Card creature, GameEntity target) {
        PositionSerializer.Option option() {
            return new PositionSerializer.Option("assign", PositionSerializer.ref(creature),
                PositionSerializer.ref(target), null, List.of());
        }
    }

    @Override
    public void declareAttackers(Player attacker, Combat combat) {
        String method = "declareAttackers";
        var menu = new ArrayList<Assignment>();
        for (Card creature : attacker.getCardsIn(ZoneType.Battlefield)) {
            for (GameEntity defender : combat.getDefenders()) {
                if (CombatUtil.canAttack(creature, defender)) {
                    menu.add(new Assignment(creature, defender));
                }
            }
        }
        var reply = decisions.ask(player, method, menu.stream().map(Assignment::option).toList(), 0, menu.size());
        String reason = declineReason(reply);
        if (validSelection(reply, menu.size(), 0, menu.size())) {
            var selected = reply.choices().stream().map(menu::get).toList();
            if (selected.stream().map(Assignment::creature).distinct().count() == selected.size()) {
                selected.forEach(a -> combat.addAttacker(a.creature(), a.target()));
                if (CombatUtil.validateAttackers(combat)) {
                    decisions.accepted();
                    return;
                }
                selected.forEach(a -> combat.removeFromCombat(a.creature()));
                reason = "illegal_declaration";
            }
        }
        delegate(method, null, reason, () -> {
            super.declareAttackers(attacker, combat);
            return null;
        });
    }

    @Override
    public void declareBlockers(Player defender, Combat combat) {
        String method = "declareBlockers";
        var menu = new ArrayList<Assignment>();
        for (var attacker : combat.getAttackers()) {
            if (defender.equals(combat.getDefenderPlayerByAttacker(attacker))) {
                for (var blocker : defender.getCardsIn(ZoneType.Battlefield)) {
                    if (CombatUtil.canBlock(attacker, blocker, combat)) {
                        menu.add(new Assignment(blocker, attacker));
                    }
                }
            }
        }
        var reply = decisions.ask(player, method, menu.stream().map(Assignment::option).toList(), 0, menu.size());
        String reason = declineReason(reply);
        if (validSelection(reply, menu.size(), 0, menu.size())) {
            var selected = reply.choices().stream().map(menu::get).toList();
            boolean individuallyLegal = true;
            for (var assignment : selected) {
                Card attacker = (Card) assignment.target();
                if (!CombatUtil.canBlock(attacker, assignment.creature(), combat)) {
                    individuallyLegal = false;
                    break;
                }
                combat.addBlocker(attacker, assignment.creature());
            }
            if (individuallyLegal && CombatUtil.validateBlocks(combat, defender) == null) {
                decisions.accepted();
                return;
            }
            selected.forEach(a -> combat.undoBlockingAssignment(a.creature()));
            reason = "illegal_declaration";
        }
        delegate(method, null, reason, () -> {
            super.declareBlockers(defender, combat);
            return null;
        });
    }

    @Override
    public Map<Card, Integer> assignCombatDamage(Card attacker, CardCollectionView blockers,
            CardCollectionView remaining, int damage, GameEntity defender, boolean overrideOrder) {
        var assigned = super.assignCombatDamage(attacker, blockers, remaining, damage, defender, overrideOrder);
        // A blocked nontrampler also receives the defending entity from Forge.
        // Null means Forge deferred this attacker until another assignment, not a policy decision.
        if (assigned != null && damage > 0 && (blockers.size() > 1
                || (blockers.size() == 1 && defender != null && attacker.hasKeyword(Keyword.TRAMPLE)
                    && damage > lethalForAssignment(attacker, blockers.getFirst())))) {
            decisions.fallback(player, "assignCombatDamage", name(attacker), "unsupported_prompt");
        }
        return assigned;
    }

    private static int lethalForAssignment(Card attacker, Card blocker) {
        int lethal = Math.max(0, blocker.getLethalDamage());
        return attacker.hasKeyword(Keyword.DEATHTOUCH) ? Math.min(1, lethal) : lethal;
    }

    @Override
    public CardCollectionView chooseCardsForEffect(CardCollectionView cards, SpellAbility sa, String title,
            int min, int max, boolean optional, Map<String, Object> params) {
        if (max > 0 && !cards.isEmpty() && (optional || min < cards.size())) {
            return unsupported("chooseCardsForEffect", sa,
                () -> super.chooseCardsForEffect(cards, sa, title, min, max, optional, params));
        }
        return super.chooseCardsForEffect(cards, sa, title, min, max, optional, params);
    }

    @Override
    public <T extends GameEntity> T chooseSingleEntityForEffect(FCollectionView<T> options, DelayedReveal reveal,
            SpellAbility sa, String title, boolean optional, Player related, Map<String, Object> params) {
        if (options.size() > (optional ? 0 : 1)) {
            return unsupported("chooseSingleEntityForEffect", sa,
                () -> super.chooseSingleEntityForEffect(options, reveal, sa, title, optional, related, params));
        }
        return super.chooseSingleEntityForEffect(options, reveal, sa, title, optional, related, params);
    }

    @Override
    public Card chooseSingleCardForZoneChange(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
            CardCollection cards, DelayedReveal reveal, String title, boolean optional, Player related) {
        if (!cards.isEmpty() && (cards.size() > 1 || optional || origin.contains(ZoneType.Library))) {
            return unsupported("chooseSingleCardForZoneChange", sa,
                () -> super.chooseSingleCardForZoneChange(destination, origin, sa, cards, reveal, title, optional, related));
        }
        return super.chooseSingleCardForZoneChange(destination, origin, sa, cards, reveal, title, optional, related);
    }

    @Override
    public CardCollectionView orderMoveToZoneList(CardCollectionView cards, ZoneType zone, SpellAbility sa) {
        if (zone == ZoneType.Library && cards.size() > 1) {
            return unsupported("orderMoveToZoneList", sa, () -> super.orderMoveToZoneList(cards, zone, sa));
        }
        return super.orderMoveToZoneList(cards, zone, sa);
    }

    @Override
    public String chooseSomeType(String kind, SpellAbility sa, Collection<String> options, boolean optional) {
        return unsupported("chooseSomeType", sa, () -> super.chooseSomeType(kind, sa, options, optional));
    }

    @Override
    public byte chooseColor(String title, SpellAbility sa, ColorSet colors) {
        return unsupported("chooseColor", sa, () -> super.chooseColor(title, sa, colors));
    }

    @Override
    public boolean chooseCardsPile(SpellAbility sa, CardCollectionView first, CardCollectionView second,
            String title) {
        return unsupported("chooseCardsPile", sa, () -> super.chooseCardsPile(sa, first, second, title));
    }

    @Override
    public boolean playSaFromPlayEffect(SpellAbility ability) {
        if (ability instanceof Spell && (!ability.getPayCosts().isMandatory() || targetingPart(ability) != null)) {
            return unsupported("playSaFromPlayEffect", ability, () -> super.playSaFromPlayEffect(ability));
        }
        return super.playSaFromPlayEffect(ability);
    }

    @Override
    public boolean payCostToPreventEffect(Cost cost, SpellAbility sa, boolean alreadyPaid,
            FCollectionView<Player> payers) {
        return unsupported("payCostToPreventEffect", sa, () -> super.payCostToPreventEffect(cost, sa, alreadyPaid, payers));
    }

    @Override
    public ReplacementEffect chooseSingleReplacementEffect(List<ReplacementEffect> replacements) {
        if (replacements.size() > 1) {
            decisions.fallback(player, "chooseSingleReplacementEffect", null, "unsupported_prompt");
        }
        return super.chooseSingleReplacementEffect(replacements);
    }

    @Override
    public boolean confirmReplacementEffect(ReplacementEffect replacement, SpellAbility sa, GameEntity affected,
            String question) {
        return unsupported("confirmReplacementEffect", sa,
            () -> super.confirmReplacementEffect(replacement, sa, affected, question));
    }

    @Override
    public List<SpellAbility> orderSimultaneousSa(List<SpellAbility> abilities) {
        if (abilities.size() > 1) {
            decisions.fallback(player, "orderSimultaneousSa", null, "unsupported_prompt");
        }
        return super.orderSimultaneousSa(abilities);
    }

    @Override
    public void orderAndPlaySimultaneousSa(List<SpellAbility> abilities) {
        for (var ability : abilities) {
            if (ability.isCopied() && ability.isMayChooseNewTargets() && !ability.getAllTargetChoices().isEmpty()) {
                decisions.fallback(player, "chooseNewTargetsForCopy", name(ability.getHostCard()), "unsupported_prompt");
            } else if (ability.isTrigger() && !ability.isCopied()) {
                noteStockTrigger("orderAndPlaySimultaneousSa", ability);
            }
        }
        super.orderAndPlaySimultaneousSa(abilities);
    }

    @Override
    public boolean playTrigger(Card card, WrappedAbility trigger, boolean mandatory) {
        noteStockTrigger("playTrigger", trigger);
        return super.playTrigger(card, trigger, mandatory);
    }

    private void noteStockTrigger(String method, SpellAbility trigger) {
        // Stock AI chooses targets here without calling chooseTargetsFor unless TargetingPlayer is set.
        if (targetingPart(trigger) != null && !trigger.hasParam("TargetingPlayer")) {
            decisions.fallback(player, method, name(trigger.getHostCard()), "unsupported_trigger_targets");
        }
    }

    @Override
    public List<AbilitySub> chooseModeForAbility(SpellAbility sa, List<AbilitySub> possible, int min, int max,
            boolean allowRepeat) {
        return unsupported("chooseModeForAbility", sa, () -> super.chooseModeForAbility(sa, possible, min, max, allowRepeat));
    }

    @Override
    public boolean chooseTargetsFor(SpellAbility sa) {
        return unsupported("chooseTargetsFor", sa, () -> super.chooseTargetsFor(sa));
    }

    @Override
    public boolean confirmAction(SpellAbility sa, PlayerActionConfirmMode mode, String message, List<String> options,
            Card card, Map<String, Object> params) {
        return unsupported("confirmAction", sa, () -> super.confirmAction(sa, mode, message, options, card, params));
    }

    @Override
    public boolean confirmTrigger(WrappedAbility wrapper) {
        return unsupported("confirmTrigger", wrapper, () -> super.confirmTrigger(wrapper));
    }
}
