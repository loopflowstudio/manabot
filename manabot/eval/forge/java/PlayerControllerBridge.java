import forge.LobbyPlayer;
import forge.ai.ComputerUtil;
import forge.ai.ComputerUtilAbility;
import forge.ai.ComputerUtilCost;
import forge.ai.PlayerControllerAi;
import forge.card.ColorSet;
import forge.game.Game;
import forge.game.GameActionUtil;
import forge.game.GameEntity;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.ability.effects.CharmEffect;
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
import forge.game.spellability.OptionalCost;
import forge.game.spellability.Spell;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetChoices;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import forge.util.collect.FCollectionView;
import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

final class PlayerControllerBridge extends PlayerControllerAi {
    private record Play(SpellAbility ability, List<TargetChoices> targets, List<Integer> modes) {}

    private final BridgeRunner.Decisions decisions;
    private Play selectedPlay;
    private Play castingPlay;
    private boolean passAfterRejection;
    private boolean stockTriggerBatch;

    PlayerControllerBridge(Game game, Player player, LobbyPlayer lobby, BridgeRunner.Decisions decisions) {
        super(game, player, lobby);
        this.decisions = decisions;
    }

    private String name(Card card) {
        return card == null ? null : PositionSerializer.visibleName(card, player);
    }

    private void fallback(String method, Card card, String reason) {
        if ("rejected_reply".equals(reason) || "illegal_declaration".equals(reason)) {
            decisions.rejected();
        }
        decisions.fallback(player, method, name(card), reason);
    }

    private void unsupported(String method, SpellAbility ability) {
        decisions.fallback(player, method, ability == null ? null : name(ability.getHostCard()), "unsupported_prompt");
    }

    private static String declineReason(BridgeRunner.Reply reply) {
        if (!"fallback".equals(reply.action())) {
            return "rejected_reply";
        }
        return reply.reason() == null ? "policy_declined" : reply.reason();
    }

    private PositionSerializer.Option cardOption(Card card) {
        return new PositionSerializer.Option("card", PositionSerializer.ref(card), null, name(card), List.of());
    }

    private List<GameEntity> targetMenu(SpellAbility part) {
        return part.getTargetRestrictions().getAllCandidates(part).stream()
            .filter(entity -> PositionSerializer.visibleRef(entity, player) != null).toList();
    }

    private List<PositionSerializer.TargetGroup> targetGroups(SpellAbility ability) {
        var groups = new ArrayList<PositionSerializer.TargetGroup>();
        for (var part : PositionSerializer.targetingParts(ability)) {
            var candidates = targetMenu(part).stream().map(PositionSerializer::ref).toList();
            if (PositionSerializer.splitDifferentControllers(part)) {
                var slot = new PositionSerializer.TargetGroup(1, 1, candidates);
                groups.add(slot);
                groups.add(slot);
            } else {
                groups.add(new PositionSerializer.TargetGroup(part.getMinTargets(), part.getMaxTargets(), candidates));
            }
        }
        return groups;
    }

    private static String castRoute(Card card, SpellAbility ability) {
        if (!ability.isSpell() && !ability.isLandAbility()) {
            return null;
        }
        if (card.isInZone(ZoneType.Graveyard) && ability.isFlashback()) {
            return "flashback";
        }
        if (card.isInZone(ZoneType.Hand) && !ability.isAdventure()
                && ability.getAlternativeCost() == null && ability.getMayPlayOption() == null) {
            return "hand";
        }
        return "unsupported";
    }

    private SpellAbility announcedPlay(SpellAbility offered, PositionSerializer.Announced announced) {
        if (announced == null || announced.target_groups() == null || announced.modes() == null) {
            return null;
        }
        var ability = offered.copy(player);
        if (announced.kicked() && !ability.isKicked()) {
            var kicker = GameActionUtil.getOptionalCostValues(ability).stream()
                .filter(cost -> cost.getType() == OptionalCost.Kicker1).toList();
            if (kicker.size() != 1) {
                return null;
            }
            ability = GameActionUtil.addOptionalCosts(ability, kicker);
        }
        if (ability.isLandAbility()) {
            return announced.kicked() || announced.x() != null || !announced.modes().isEmpty()
                ? null : ability;
        }
        if (ability.isKicked() != announced.kicked()) {
            return null;
        }
        var mana = ability.getPayCosts().getCostMana();
        Integer x = announced.x();
        if (mana != null && mana.getMana().countX() > 0) {
            if (x == null || x < mana.getXMin() || x > 255) {
                return null;
            }
        } else if (x != null) {
            return null;
        }
        ability.setXManaCostPaid(x);
        return ability;
    }

    private static List<AbilitySub> announcedModes(SpellAbility ability, List<AbilitySub> possible,
            List<Integer> indices, int min, int max, boolean allowRepeat) {
        var choices = ability.<AbilitySub>getAdditionalAbilityList("Choices");
        if (allowRepeat || choices == null || indices.size() < min || indices.size() > max
                || new HashSet<>(indices).size() != indices.size()) {
            return null;
        }
        var selected = new ArrayList<AbilitySub>();
        for (int index : indices) {
            if (index < 0 || index >= choices.size() || !possible.contains(choices.get(index))) {
                return null;
            }
            selected.add(choices.get(index));
        }
        return selected;
    }

    private List<TargetChoices> announcedTargets(SpellAbility ability, PositionSerializer.Announced announced) {
        // WrappedAbility.copy(Player) shares the wrapper's delegate.
        var preview = triggerBody(ability).copy(player);
        if (preview.getApi() == ApiType.Charm) {
            if (preview.hasParam("Chooser") || preview.hasParam("Optional") || preview.hasParam("Random")
                    || preview.isEntwine()) {
                return null;
            }
            var card = preview.getHostCard();
            var max = preview.getParamOrDefault("CharmNum", "1");
            var min = preview.getParamOrDefault("MinCharmNum", max);
            preview.setSubAbility(null);
            var modes = announcedModes(preview, CharmEffect.makePossibleOptions(preview), announced.modes(),
                AbilityUtils.calculateAmount(card, min, preview), AbilityUtils.calculateAmount(card, max, preview),
                preview.hasParam("CanRepeatModes"));
            if (modes == null) {
                return null;
            }
            CharmEffect.chainAbilities(preview, modes);
        } else if (!announced.modes().isEmpty()) {
            return null;
        }
        var groups = announced.target_groups().iterator();
        var selected = new ArrayList<TargetChoices>();
        for (var part : PositionSerializer.targetingParts(preview)) {
            part.resetTargets();
            if (part.isDividedAsYouChoose()) {
                return null;
            }
            boolean split = PositionSerializer.splitDifferentControllers(part);
            int min = split ? 1 : part.getMinTargets();
            int max = split ? 1 : part.getMaxTargets();
            for (int i = 0; i < (split ? 2 : 1); i++) {
                var group = groups.hasNext() ? groups.next() : null;
                if (group == null || group.size() < min || group.size() > max) {
                    return null;
                }
                // Forge checks later targets against the earlier targets on this part.
                for (var ref : group) {
                    var target = targetMenu(part).stream()
                        .filter(e -> PositionSerializer.ref(e).equals(ref)).findFirst().orElse(null);
                    if (target == null || !part.canTarget(target) || !part.getTargets().add(target)) {
                        return null;
                    }
                }
            }
            selected.add(part.getTargets().clone());
        }
        return groups.hasNext() ? null : selected;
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
            if (!PositionSerializer.visible(card, player)) {
                continue;
            }
            for (var ability : card.getAllPossibleAbilities(player, true)) {
                if (ability.isManaAbility() || !ability.canPlay()
                        || !ComputerUtilCost.canPayCost(ability, player, false)
                        || !ComputerUtilAbility.isFullyTargetable(ability)) {
                    continue;
                }
                abilities.add(ability);
                var groups = targetGroups(ability);
                options.add(new PositionSerializer.Option(
                    ability.isLandAbility() ? "land" : ability.isSpell() ? "spell" : "ability",
                    PositionSerializer.ref(card), null, name(card), groups,
                    PositionSerializer.abilityRef(ability, card, groups.size()), castRoute(card, ability)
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
        if ("play".equals(reply.action()) && index >= 0 && index < abilities.size()) {
            var offered = abilities.get(index);
            var ability = announcedPlay(offered, reply.announced());
            var targets = ability == null ? null : announcedTargets(ability, reply.announced());
            if (targets == null) {
                fallback(method, offered.getHostCard(), "rejected_reply");
                return super.chooseSpellAbilityToPlay();
            }
            selectedPlay = new Play(ability, targets, reply.announced().modes());
            return List.of(ability);
        }
        fallback(method, null, declineReason(reply));
        return super.chooseSpellAbilityToPlay();
    }

    @Override
    public boolean playChosenSpellAbility(SpellAbility ability) {
        if (selectedPlay == null || ability != selectedPlay.ability()) {
            return super.playChosenSpellAbility(ability);
        }
        Play play = selectedPlay;
        selectedPlay = null;

        boolean played;
        if (ability.isLandAbility()) {
            played = ability.canPlay();
            if (played) {
                ability.resolve();
            }
        } else {
            castingPlay = play;
            try {
                played = playWithRollback(ability, play.targets().isEmpty() ? null
                    : cast -> installTargets(cast, play.targets()));
            } finally {
                castingPlay = null;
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
        var options = cards.stream().map(this::cardOption).toList();
        var reply = decisions.ask(player, method, options, min, max);
        if (!validSelection(reply, cards.size(), min, max)) {
            fallback(method, source, declineReason(reply));
            return stock.get();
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
        fallback(method, null, declineReason(reply));
        return super.mulliganKeepHand(firstPlayer, cardsToReturn);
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
            fallback(method, null, declineReason(reply));
            return stock.get();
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
            unsupported("chooseCardsToDiscardFrom", sa);
            return super.chooseCardsToDiscardFrom(who, sa, cards, min, max, visibleToChooser);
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
        fallback(method, null, reason);
        super.declareAttackers(attacker, combat);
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
        fallback(method, null, reason);
        super.declareBlockers(defender, combat);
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
            unsupported("chooseCardsForEffect", sa);
        }
        return super.chooseCardsForEffect(cards, sa, title, min, max, optional, params);
    }

    @Override
    public <T extends GameEntity> T chooseSingleEntityForEffect(FCollectionView<T> options, DelayedReveal reveal,
            SpellAbility sa, String title, boolean optional, Player related, Map<String, Object> params) {
        if (options.size() > (optional ? 0 : 1)) {
            unsupported("chooseSingleEntityForEffect", sa);
        }
        return super.chooseSingleEntityForEffect(options, reveal, sa, title, optional, related, params);
    }

    @Override
    public Card chooseSingleCardForZoneChange(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
            CardCollection cards, DelayedReveal reveal, String title, boolean optional, Player related) {
        if (!cards.isEmpty() && (cards.size() > 1 || optional || origin.contains(ZoneType.Library))) {
            unsupported("chooseSingleCardForZoneChange", sa);
        }
        return super.chooseSingleCardForZoneChange(destination, origin, sa, cards, reveal, title, optional, related);
    }

    @Override
    public CardCollectionView orderMoveToZoneList(CardCollectionView cards, ZoneType zone, SpellAbility sa) {
        if (zone == ZoneType.Library && cards.size() > 1) {
            unsupported("orderMoveToZoneList", sa);
        }
        return super.orderMoveToZoneList(cards, zone, sa);
    }

    @Override
    public String chooseSomeType(String kind, SpellAbility sa, Collection<String> options, boolean optional) {
        unsupported("chooseSomeType", sa);
        return super.chooseSomeType(kind, sa, options, optional);
    }

    @Override
    public byte chooseColor(String title, SpellAbility sa, ColorSet colors) {
        if (castingPlay != null && sa != null && sa.getRootAbility().isManaAbility()) {
            decisions.delegatedPayment();
        } else if (colors.countColors() > 1) {
            unsupported("chooseColor", sa);
        }
        return super.chooseColor(title, sa, colors);
    }

    @Override
    public boolean chooseCardsPile(SpellAbility sa, CardCollectionView first, CardCollectionView second,
            String title) {
        unsupported("chooseCardsPile", sa);
        return super.chooseCardsPile(sa, first, second, title);
    }

    @Override
    public boolean playSaFromPlayEffect(SpellAbility ability) {
        if (ability instanceof Spell && (!ability.getPayCosts().isMandatory() || !PositionSerializer.targetingParts(ability).isEmpty())) {
            unsupported("playSaFromPlayEffect", ability);
        }
        return super.playSaFromPlayEffect(ability);
    }

    @Override
    public boolean payCostToPreventEffect(Cost cost, SpellAbility sa, boolean alreadyPaid,
            FCollectionView<Player> payers) {
        unsupported("payCostToPreventEffect", sa);
        return super.payCostToPreventEffect(cost, sa, alreadyPaid, payers);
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
        unsupported("confirmReplacementEffect", sa);
        return super.confirmReplacementEffect(replacement, sa, affected, question);
    }

    private static SpellAbility triggerBody(SpellAbility ability) {
        return ability instanceof WrappedAbility wrapped ? wrapped.getWrappedAbility() : ability;
    }

    private static boolean hasTriggerChoice(SpellAbility ability) {
        return ability.getApi() == ApiType.Charm || !PositionSerializer.targetingParts(ability).isEmpty();
    }

    private static void installTargets(SpellAbility ability, List<TargetChoices> targets) {
        var parts = PositionSerializer.targetingParts(ability);
        for (int i = 0; i < targets.size(); i++) {
            parts.get(i).setTargets(targets.get(i));
        }
    }

    private static void installTrigger(Play play) {
        var ability = triggerBody(play.ability());
        if (ability.getApi() == ApiType.Charm) {
            var choices = ability.<AbilitySub>getAdditionalAbilityList("Choices");
            var modes = new ArrayList<AbilitySub>();
            for (int index : play.modes()) {
                modes.add(choices.get(index));
            }
            ability.setSubAbility(null);
            CharmEffect.chainAbilities(ability, modes);
            ability.setChosenList(modes);
        }
        installTargets(ability, play.targets());
    }

    private List<Play> triggerBatch(String method, List<SpellAbility> abilities) {
        var source = abilities.get(0).getHostCard();
        var pending = new ArrayList<PositionSerializer.PendingTrigger>();
        for (var ability : abilities) {
            var body = triggerBody(ability);
            if (ability.isCopied() && ability.isMayChooseNewTargets()) {
                unsupported("chooseNewTargetsForCopy", ability);
                return null;
            }
            if (!ability.isTrigger() || ability.isCopied() || !player.equals(ability.getActivatingPlayer())
                    || (!"chooseTargetsFor".equals(method) && ability.hasParam("TargetingPlayer"))
                    || !ability.getPayCosts().isFree() || ability.getXManaCostPaid() != null
                    || ability.getAllTargetChoices().stream().anyMatch(targets -> !targets.isEmpty())
                    || (body.getChosenList() != null && !body.getChosenList().isEmpty())) {
                unsupported(method, ability);
                return null;
            }
            var card = ability.getHostCard();
            if (name(card) == null) {
                fallback(method, card, "unmatched_pending_trigger");
                return null;
            }
            var groups = targetGroups(body);
            var modes = body.getAdditionalAbilityList("Choices");
            pending.add(new PositionSerializer.PendingTrigger(
                PositionSerializer.visibleRef(card, player),
                PositionSerializer.abilityRef(ability, card, groups.size()), groups,
                body.getApi() == ApiType.Charm && modes != null ? modes.size() : null));
        }
        var reply = decisions.ask(player, method, List.of(), 0, 0, pending);
        if (!"place_triggers".equals(reply.action()) || reply.triggers() == null
                || reply.triggers().size() != abilities.size()) {
            fallback(method, source, declineReason(reply));
            return null;
        }
        var seen = new HashSet<Integer>();
        var plays = new ArrayList<Play>();
        for (var trigger : reply.triggers()) {
            int index = trigger.index();
            var announced = trigger.announced();
            if (index < 0 || index >= abilities.size() || !seen.add(index) || announced == null
                    || announced.kicked() || announced.x() != null || announced.modes() == null
                    || announced.target_groups() == null) {
                fallback(method, source, "rejected_reply");
                return null;
            }
            var ability = abilities.get(index);
            var targets = announcedTargets(ability, announced);
            if (targets == null) {
                fallback(method, ability.getHostCard(), "rejected_reply");
                return null;
            }
            plays.add(new Play(ability, targets, announced.modes()));
        }
        return plays;
    }

    @Override
    public List<SpellAbility> orderSimultaneousSa(List<SpellAbility> abilities) {
        if (!stockTriggerBatch && abilities.size() > 1) {
            if (abilities.stream().noneMatch(PlayerControllerBridge::hasTriggerChoice)) {
                var plays = triggerBatch("orderSimultaneousSa", abilities);
                if (plays != null) {
                    decisions.accepted();
                    return plays.stream().map(Play::ability).toList();
                }
            } else {
                unsupported("orderSimultaneousSa", abilities.get(0));
            }
        }
        return super.orderSimultaneousSa(abilities);
    }

    @Override
    public void orderAndPlaySimultaneousSa(List<SpellAbility> abilities) {
        String method = "orderAndPlaySimultaneousSa";
        if (abilities.size() > 1 || abilities.stream().anyMatch(PlayerControllerBridge::hasTriggerChoice)) {
            var plays = triggerBatch(method, abilities);
            if (plays != null) {
                // Validate the entire batch before touching Forge's pending abilities.
                plays.forEach(PlayerControllerBridge::installTrigger);
                boolean placed = true;
                for (var play : plays) {
                    placed &= ComputerUtil.playStack(play.ability(), player, getGame());
                }
                if (placed) {
                    decisions.accepted();
                } else {
                    fallback(method, abilities.get(0).getHostCard(), "illegal_declaration");
                }
                return;
            }
        }
        boolean wasStock = stockTriggerBatch;
        stockTriggerBatch = true;
        try {
            super.orderAndPlaySimultaneousSa(abilities);
        } finally {
            stockTriggerBatch = wasStock;
        }
    }

    @Override
    public boolean playTrigger(Card card, WrappedAbility trigger, boolean mandatory) {
        if (mandatory && hasTriggerChoice(trigger)) {
            var plays = triggerBatch("playTrigger", List.of(trigger));
            if (plays != null) {
                installTrigger(plays.get(0));
                boolean played = ComputerUtil.playNoStack(trigger.getActivatingPlayer(), trigger, getGame(), true);
                if (played) {
                    decisions.accepted();
                } else {
                    fallback("playTrigger", card, "illegal_declaration");
                }
                return played;
            }
        } else if (hasTriggerChoice(trigger)) {
            unsupported("playTrigger", trigger);
        }
        return super.playTrigger(card, trigger, mandatory);
    }

    @Override
    public List<AbilitySub> chooseModeForAbility(SpellAbility sa, List<AbilitySub> possible, int min, int max,
            boolean allowRepeat) {
        if (castingPlay != null && sa.getApi() == ApiType.Charm
                && castingPlay.ability().getHostCard().getId() == sa.getHostCard().getId()) {
            var modes = announcedModes(sa, possible, castingPlay.modes(), min, max, allowRepeat);
            if (modes != null) {
                sa.setChosenList(List.copyOf(modes));
                return modes;
            }
        }
        String method = "chooseModeForAbility";
        if (castingPlay == null && sa.getApi() == ApiType.Charm && sa.isTrigger() && sa.getParent() == null
                && !getGame().getStack().isResolving() && !allowRepeat && !sa.usesTargeting()
                && !sa.hasParam("Chooser") && !sa.hasParam("Optional") && !sa.hasParam("Random")) {
            if (max == 0) {
                return new ArrayList<>();
            }
            var plays = triggerBatch(method, List.of(sa));
            if (plays != null) {
                var play = plays.get(0);
                var modes = announcedModes(sa, possible, play.modes(), min, max, false);
                if (modes != null) {
                    // CharmEffect chains copies of these modes after the callback.
                    modes.sort(Comparator.comparingInt(mode -> mode.getSVarInt("CharmOrder")));
                    var selected = new ArrayList<AbilitySub>();
                    var parts = new ArrayList<SpellAbility>();
                    for (var mode : modes) {
                        var copy = (AbilitySub) mode.copy(player);
                        selected.add(copy);
                        parts.addAll(PositionSerializer.targetingParts(copy));
                    }
                    if (parts.size() == play.targets().size()) {
                        for (int i = 0; i < parts.size(); i++) {
                            parts.get(i).setTargets(play.targets().get(i));
                        }
                        sa.setChosenList(selected);
                        decisions.accepted();
                        return selected;
                    }
                }
                fallback(method, sa.getHostCard(), "rejected_reply");
            }
        } else {
            unsupported(method, sa);
        }
        return super.chooseModeForAbility(sa, possible, min, max, allowRepeat);
    }

    @Override
    public boolean chooseTargetsFor(SpellAbility sa) {
        var body = triggerBody(sa);
        if (sa.isTrigger() && player.equals(body.getTargetingPlayer()) && body.getApi() != ApiType.Charm) {
            var plays = triggerBatch("chooseTargetsFor", List.of(sa));
            if (plays != null) {
                installTrigger(plays.get(0));
                decisions.accepted();
                return true;
            }
        } else {
            unsupported("chooseTargetsFor", sa);
        }
        return super.chooseTargetsFor(sa);
    }

    @Override
    public boolean confirmAction(SpellAbility sa, PlayerActionConfirmMode mode, String message, List<String> options,
            Card card, Map<String, Object> params) {
        unsupported("confirmAction", sa);
        return super.confirmAction(sa, mode, message, options, card, params);
    }

    @Override
    public boolean confirmTrigger(WrappedAbility wrapper) {
        if (wrapper.isMandatory()) {
            return true;
        }
        String method = "confirmTrigger";
        var liveStack = getGame().getStack();
        var resolving = liveStack.isResolving() ? liveStack.getResolvingAbility() : null;
        var body = wrapper.getWrappedAbility();
        var cost = body.getPayCosts();
        var card = wrapper.getHostCard();
        if (resolving != null && resolving.getId() == wrapper.getId()
                && player.equals(wrapper.getActivatingPlayer()) && name(card) != null) {
            boolean mana = cost != null && cost.isOnlyManaCost() && !cost.isFree();
            boolean search = cost != null && cost.isFree() && body.getApi() == ApiType.ChangeZone
                && "Library".equals(body.getParam("Origin")) && "Hand".equals(body.getParam("Destination"))
                && !body.hasParam("Defined") && !body.usesTargeting();
            if (mana || search) {
                var reply = decisions.askTriggerConfirmation(player,
                    new BridgeRunner.TriggerConfirmation(mana ? cost.getTotalMana().toString() : null));
                if (validSelection(reply, 2, 1, 1)
                        && (reply.choices().get(0) == 0 || !mana
                            || ComputerUtilCost.canPayCost(body, player, false))) {
                    decisions.accepted();
                    return reply.choices().get(0) == 1;
                }
                fallback(method, card, declineReason(reply));
                return super.confirmTrigger(wrapper);
            }
        }
        unsupported(method, wrapper);
        return super.confirmTrigger(wrapper);
    }
}
