import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.player.Player;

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
}
