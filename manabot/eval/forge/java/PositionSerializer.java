import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

// Explicit wire projection. Never serialize Forge game objects or their toString() output.
final class PositionSerializer {
    record Ref(String kind, int id) {}
    record Option(String kind, Ref source, Ref target, String name, List<Ref> targets) {}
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
    record StackItem(int id, String kind, Integer controller, Ref source, List<Ref> targets,
                     boolean kicked, Integer x, int chosen_mode_count) {}
    record Attack(Ref attacker, Ref defender, List<Ref> blockers, boolean blocked) {}
    record Position(
        int viewer, int turn, String phase, Integer active_player, Integer priority_player,
        List<Seat> seats, List<VisibleCard> cards, List<StackItem> stack, List<Attack> combat
    ) {}

    static final List<ZoneType> PUBLIC_ZONES = List.of(
        ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Stack, ZoneType.Command
    );

    private PositionSerializer() {}

    static Ref ref(GameEntity entity) {
        return new Ref(entity instanceof Player ? "player" : "card", entity.getId());
    }

    static boolean visible(Card card, Player viewer) {
        return (card.isInZone(ZoneType.Hand) && card.getOwner().equals(viewer))
            || PUBLIC_ZONES.stream().anyMatch(card::isInZone);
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

    static Position capture(Player viewer) {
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
        viewer.getCardsIn(ZoneType.Hand).forEach(c -> cards.add(card(c, viewer, ZoneType.Hand)));
        for (ZoneType zone : PUBLIC_ZONES) {
            game.getCardsIn(zone).forEach(c -> cards.add(card(c, viewer, zone)));
        }

        var stack = new ArrayList<StackItem>();
        for (var instance : game.getStack()) {
            SpellAbility ability = instance.getSpellAbility();
            var targets = new ArrayList<Ref>();
            for (var part = ability; part != null; part = part.getSubAbility()) {
                for (var target : part.getTargets()) {
                    Ref ref = visibleRef(target, viewer);
                    if (ref != null) {
                        targets.add(ref);
                    }
                }
            }
            stack.add(new StackItem(
                ability.getId(), ability.isSpell() ? "spell" : ability.isTrigger() ? "trigger" : "ability",
                seat(ability.getActivatingPlayer()), visibleRef(instance.getSourceCard(), viewer),
                targets, ability.isKicked(), ability.getXManaCostPaid(),
                ability.getChosenList() == null ? 0 : ability.getChosenList().size()
            ));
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
            seat(phase.getPlayerTurn()), seat(phase.getPriorityPlayer()), seats, cards, stack, combat);
    }
}
