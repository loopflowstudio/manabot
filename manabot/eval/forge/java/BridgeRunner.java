import com.google.common.eventbus.Subscribe;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import forge.GuiDesktop;
import forge.StaticData;
import forge.ai.LobbyPlayerAi;
import forge.deck.Deck;
import forge.game.Game;
import forge.game.GameRules;
import forge.game.GameStage;
import forge.game.GameType;
import forge.game.Match;
import forge.game.event.EventValueChangeType;
import forge.game.event.GameEventGameStarted;
import forge.game.event.GameEventZone;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.game.zone.ZoneType;
import forge.gui.GuiBase;
import forge.item.PaperCard;
import forge.model.FModel;
import forge.util.MyRandom;
import forge.view.TimeLimitedCodeBlock;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicReference;

public final class BridgeRunner {
    private static final int VERSION = 1;
    private static final int MAX_LINE = 4 * 1024 * 1024;
    private static final int DECISION_TIMEOUT_MS = 30_000;
    private static final Gson JSON = new GsonBuilder().serializeNulls().create();

    record Hello(String type, int version, String token) {}
    record DeckCard(String name, int count) {}
    record Request(String type, long seed, int seat, List<List<DeckCard>> decks,
                   String forge_mc, int game_timeout_seconds) {}
    record Prompt(String type, String method, PositionSerializer.Position position,
                  List<PositionSerializer.Option> options, int min, int max,
                  TriggerConfirmation trigger_confirmation) {}
    record TriggerConfirmation(String mana) {}
    record TriggerPlay(int index, PositionSerializer.Announced announced) {}
    record Reply(String type, String action, List<Integer> choices, PositionSerializer.Announced announced,
                 List<TriggerPlay> triggers, String reason) {}
    record Fallback(String method, String card, String phase, String reason) {}
    record Result(String type, String outcome, int turns, int bridged_decisions, int auto_pass_no_options,
                  List<Fallback> fallbacks, int translation_errors, int delegated_payments,
                  Boolean opening_deal_mirrored, String opening) {}
    record OpeningDeal(long seed, int seat, int first, List<List<String>> hands, List<List<String>> libraries) {
        boolean mirrors(OpeningDeal other) {
            return other != null && seed == other.seed && seat != other.seat && first != other.first
                && hands.get(0).equals(other.hands.get(1)) && hands.get(1).equals(other.hands.get(0))
                && libraries.get(0).equals(other.libraries.get(1)) && libraries.get(1).equals(other.libraries.get(0));
        }

        String digest() {
            byte[] deal = JSON.toJson(List.of(first, hands, libraries)).getBytes(StandardCharsets.UTF_8);
            try {
                return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(deal));
            } catch (NoSuchAlgorithmException e) {
                throw new AssertionError(e);
            }
        }
    }

    private static final class InitialDeal {
        private final Request request;
        private final Game game;
        private Integer first;
        private OpeningDeal dealt;

        InitialDeal(Request request, Game game) {
            this.request = request;
            this.game = game;
        }

        @Subscribe
        public void started(GameEventGameStarted event) {
            first = event.firstTurn().getId();
        }

        @Subscribe
        public void drew(GameEventZone event) {
            if (dealt == null && first != null && game.getAge() == GameStage.Mulligan
                    && event.zoneType() == ZoneType.Hand && event.mode() == EventValueChangeType.Added
                    && game.getRegisteredPlayers().stream().allMatch(
                        player -> player.getCardsIn(ZoneType.Hand).size() == player.getStartingHandSize())) {
                // Forge draws both hands before asking either player whether to keep.
                dealt = openingDeal(request, game, first);
            }
        }
    }

    private final Socket socket;
    private final BufferedInputStream in;
    private final BufferedOutputStream out;

    private BridgeRunner(Socket socket) throws IOException {
        this.socket = socket;
        in = new BufferedInputStream(socket.getInputStream());
        out = new BufferedOutputStream(socket.getOutputStream());
    }

    private <T> T read(Class<T> type) throws IOException {
        var line = new ByteArrayOutputStream();
        for (int next; (next = in.read()) != '\n';) {
            if (next == -1) {
                if (line.size() == 0) {
                    return null;
                }
                throw new EOFException("Truncated Forge protocol message");
            }
            if (line.size() >= MAX_LINE) {
                throw new IOException("Forge protocol line too long");
            }
            line.write(next);
        }
        T message = JSON.fromJson(line.toString(StandardCharsets.UTF_8), type);
        if (message == null) {
            throw new IOException("Null Forge protocol message");
        }
        return message;
    }

    private synchronized void send(Object message) throws IOException {
        byte[] line = JSON.toJson(message).getBytes(StandardCharsets.UTF_8);
        if (line.length > MAX_LINE) {
            throw new IOException("Forge protocol line too long");
        }
        out.write(line);
        out.write('\n');
        out.flush();
    }

    final class Decisions {
        private final List<Fallback> fallbacks = new ArrayList<>();
        private int bridged;
        private int autoPasses;
        private int errors;
        private int delegatedPayments;

        Reply ask(Player viewer, String method, List<PositionSerializer.Option> options, int min, int max) {
            return ask(viewer, method, options, min, max, List.of());
        }

        Reply ask(Player viewer, String method, List<PositionSerializer.Option> options, int min, int max,
                  List<PositionSerializer.PendingTrigger> pending) {
            return ask(viewer, method, options, min, max, pending, null);
        }

        Reply askTriggerConfirmation(Player viewer, TriggerConfirmation confirmation) {
            return ask(viewer, "confirmTrigger", List.of(), 0, 1, List.of(), confirmation);
        }

        private Reply ask(Player viewer, String method, List<PositionSerializer.Option> options, int min, int max,
                          List<PositionSerializer.PendingTrigger> pending, TriggerConfirmation confirmation) {
            try {
                socket.setSoTimeout(DECISION_TIMEOUT_MS);
                send(new Prompt("decision", method, PositionSerializer.capture(viewer, pending),
                    options, min, max, confirmation));
                var reply = read(Reply.class);
                if (reply == null || !"reply".equals(reply.type()) || reply.action() == null
                        || reply.choices() == null) {
                    throw new IOException("Invalid reply to Forge decision");
                }
                return reply;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        synchronized void accepted() {
            bridged++;
        }

        synchronized void autoPass() {
            autoPasses++;
        }

        synchronized void fallback(Player player, String method, String card, String reason) {
            var phase = player.getGame().getPhaseHandler().getPhase();
            fallbacks.add(new Fallback(method, card, phase == null ? null : phase.name(), reason));
        }

        synchronized void rejected() {
            errors++;
        }

        synchronized void delegatedPayment() {
            delegatedPayments++;
        }

        synchronized Result result(String outcome, int turns, Boolean mirrored, String opening) {
            return new Result("result", outcome, turns, bridged, autoPasses, List.copyOf(fallbacks),
                errors, delegatedPayments, mirrored, opening);
        }
    }

    private static Deck deck(List<DeckCard> cards) {
        var deck = new Deck();
        for (var card : cards) {
            int before = deck.getMain().countByName(card.name());
            deck.getMain().add(card.name(), card.count());
            if (deck.getMain().countByName(card.name()) != before + card.count()) {
                throw new IllegalArgumentException("Forge could not load card: " + card.name());
            }
        }
        return deck;
    }

    private static OpeningDeal openingDeal(Request request, Game game, int first) {
        var hands = new ArrayList<List<String>>();
        var libraries = new ArrayList<List<String>>();
        for (var player : game.getRegisteredPlayers()) {
            hands.add(player.getCardsIn(ZoneType.Hand).stream().map(c -> c.getPaperCard().getName()).toList());
            libraries.add(player.getCardsIn(ZoneType.Library).stream().map(c -> c.getPaperCard().getName()).toList());
        }
        return new OpeningDeal(request.seed(), request.seat(), first, hands, libraries);
    }

    private void run() throws Exception {
        OpeningDeal previous = null;
        for (;;) {
            socket.setSoTimeout(0);
            Request request = read(Request.class);
            if (request == null) {
                return;
            }
            if (!"game".equals(request.type()) || request.seat() < 0 || request.seat() > 1
                    || request.decks().size() != 2 || !List.of("off", "on", "max").contains(request.forge_mc())
                    || request.game_timeout_seconds() < 1 || request.game_timeout_seconds() > 3600) {
                throw new IOException("Invalid Forge game request");
            }

            MyRandom.setRandom(new Random(request.seed()));
            var decisions = new Decisions();
            var opponent = new LobbyPlayerAi("Forge", null);
            opponent.setAiProfile("Default");
            var players = new ArrayList<RegisteredPlayer>();
            for (int seat = 0; seat < 2; seat++) {
                players.add(new RegisteredPlayer(deck(request.decks().get(seat)))
                    .setPlayer(seat == request.seat() ? new LobbyPlayerBridge(decisions) : opponent));
            }
            var rules = new GameRules(GameType.Constructed);
            rules.setAppliedVariants(EnumSet.of(GameType.Constructed));
            rules.setGamesPerMatch(1);
            var match = new Match(rules, players, "Manabot");
            var game = match.createGame();
            game.setNoGUIUser();
            game.AI_FLAT_MONTE_CARLO = !"off".equals(request.forge_mc());
            game.AI_FLAT_MONTE_CARLO_MAX = "max".equals(request.forge_mc());

            var initial = new InitialDeal(request, game);
            game.subscribeToEvents(initial);
            var opening = new AtomicReference<OpeningDeal>();
            try {
                TimeLimitedCodeBlock.runWithTimeout(
                    () -> match.startGame(game, () ->
                        opening.set(openingDeal(request, game, game.getStartingPlayer().getId()))),
                    request.game_timeout_seconds(), TimeUnit.SECONDS
                );
            } catch (TimeoutException timeout) {
                // Forge's interrupted thread need not have stopped. Do not reuse this worker.
                send(decisions.result("timeout_draw", 0, null, null));
                return;
            }
            if (!game.isGameOver()) {
                throw new IllegalStateException("Forge returned without a terminal outcome");
            }
            var result = game.getOutcome();
            String outcome = result.isDraw() ? "draw"
                : result.isWinner(players.get(request.seat())) ? "win" : "loss";
            var current = opening.get();
            Boolean mirrored = current == null || previous == null || previous.seed() != current.seed()
                || previous.seat() == current.seat() ? null : current.mirrors(previous);
            send(decisions.result(outcome, result.getLastTurnNumber(), mirrored,
                initial.dealt == null ? null : initial.dealt.digest()));
            previous = mirrored == null ? current : null;
        }
    }

    private static void connect(String port) throws Exception {
        String token = System.getenv("MANABOT_BRIDGE_TOKEN");
        if (token == null || token.isEmpty()) {
            throw new IllegalStateException("Missing MANABOT_BRIDGE_TOKEN");
        }

        try (var socket = new Socket("127.0.0.1", Integer.parseInt(port))) {
            socket.setTcpNoDelay(true);
            var runner = new BridgeRunner(socket);
            runner.send(new Hello("hello", VERSION, token));
            runner.run();
        }
    }

    public static void main(String[] args) {
        int exit = 0;
        try {
            System.setProperty("java.awt.headless", "true");
            GuiBase.setInterface(new GuiDesktop());
            FModel.initialize(null, null);
            if (args.length == 2 && "--card-catalog".equals(args[0])) {
                var names = StaticData.instance().getCommonCards().streamUniqueCards()
                    .map(PaperCard::getName).distinct().sorted().toList();
                Files.writeString(Path.of(args[1]), JSON.toJson(names));
            } else {
                connect(args[0]);
            }
        } catch (Exception | Error failure) {
            failure.printStackTrace(System.err);
            exit = 1;
        } finally {
            // The desktop model owns non-daemon executors, including a possible timed-out game.
            System.exit(exit);
        }
    }
}
