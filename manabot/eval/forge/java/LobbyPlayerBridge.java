import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.player.Player;
import forge.game.player.PlayerController;

final class LobbyPlayerBridge extends LobbyPlayerAi {
    private final BridgeRunner.Decisions decisions;

    LobbyPlayerBridge(BridgeRunner.Decisions decisions) {
        super("Manabot", null);
        setAiProfile("Default");
        this.decisions = decisions;
    }

    @Override
    public Player createIngamePlayer(Game game, int id) {
        var player = new Player(getName(), game, id);
        player.setFirstController(new PlayerControllerBridge(game, player, this, decisions));
        return player;
    }

    @Override
    public PlayerController createMindSlaveController(Player master, Player slave) {
        // This controller has authorization for its registered seat only.
        return super.createMindSlaveController(master, slave);
    }
}
