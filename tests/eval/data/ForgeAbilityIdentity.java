import forge.game.ability.AbilityFactory;
import forge.game.card.Card;
import forge.game.trigger.TriggerHandler;
import forge.game.trigger.WrappedAbility;
import forge.util.Localizer;

import java.util.Map;

class ForgeAbilityIdentity {
    public static void main(String[] args) {
        Localizer.getInstance().initialize("en-US", args[0]);
        var card = new Card(32, null);
        var face = card.getCurrentState();
        face.setSVar("TrigDraw", "DB$ Draw | NumCards$ 1");
        String script = "Mode$ ChangesZone | Origin$ Any | Destination$ Battlefield"
            + " | ValidCard$ Card.Self | Execute$ TrigDraw";
        for (boolean intrinsic : new boolean[] {true, false}) {
            var trigger = TriggerHandler.parseTrigger(script, card, intrinsic, face);
            var wrapped = new WrappedAbility(trigger, trigger.getOverridingAbility(), null);
            var identity = PositionSerializer.abilityRef(wrapped, card, 0);
            if (identity.printed() != intrinsic || (intrinsic && !"enters".equals(identity.trigger_mode()))) {
                throw new AssertionError(identity);
            }
        }

        var activation = AbilityFactory.getAbility(
            Map.of("AB", "Draw", "Cost", "2 R T", "NumCards", "1"),
            AbilityFactory.AbilityRecordType.Ability, face, face
        );
        activation.setIntrinsic(true);
        var identity = PositionSerializer.abilityRef(activation, card, 0);
        if (!identity.printed() || !"{2}{R}".equals(identity.cost().mana()) || !identity.cost().tap()) {
            throw new AssertionError(identity);
        }
    }
}
