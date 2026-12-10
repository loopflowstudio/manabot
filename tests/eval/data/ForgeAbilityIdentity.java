import forge.game.ability.AbilityFactory;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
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

        var crew = face.addIntrinsicKeyword("Crew:2", true).getAbilities().iterator().next();
        var crewIdentity = PositionSerializer.abilityRef(crew, card, 0);
        if (!crewIdentity.printed() || !Integer.valueOf(2).equals(crewIdentity.cost().crew())
                || crewIdentity.cost().tap()) {
            throw new AssertionError(crewIdentity);
        }

        var prowess = face.addIntrinsicKeyword("Prowess", true);
        var trigger = prowess.getTriggers().iterator().next();
        var wrapped = new WrappedAbility(trigger, trigger.getOverridingAbility(), null);
        var prowessIdentity = PositionSerializer.abilityRef(wrapped, card, 0);
        if (!prowessIdentity.printed() || !"Prowess".equals(prowessIdentity.trigger_mode())) {
            throw new AssertionError(prowessIdentity);
        }

        // Even on a card that has printed Prowess, a separate grant has its own provenance.
        var granted = Keyword.getInstance("Prowess");
        granted.createTraits(card, false);
        var grantedTrigger = granted.getTriggers().iterator().next();
        var grantedAbility = new WrappedAbility(grantedTrigger, grantedTrigger.getOverridingAbility(), null);
        if (PositionSerializer.abilityRef(grantedAbility, card, 0).printed()) {
            throw new AssertionError("Granted Prowess matched the printing");
        }
    }
}
