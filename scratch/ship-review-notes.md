# Ship-review feedback (2026-12-02)

Exact words from Jack Heart:

> so it's come to my attention that last night we ran out of Fable credits and then we started filing over to Saul. We did concept reviews on Saul, which then it's come to my which, yeah, Soul will tend to be a little bit nitpicky so I think it's worth doing a concept review on either Neon or Fable and making sure that we ended up with the right simplest first version here (or whether we added any sort of Yagnis or just went too far). I want to make sure that this initial version is minimalist in what I can and enables us to iterate without getting lost in a bunch of weeds

Follow-up decision from Jack Heart (2026-12-02, after Neon minimalism concept-review):

> Let's get to the simplest, the most minimal model and then I'll take a look

Radical question from Jack Heart (2026-12-02, during ship-review):

> ok, radical question. Do we need this at all, or should we be think about the board state that is presented at each decision to you as sufficient to encode the information given by the opponent?
>
> There are definitely some challenges that would come with that. Otherwise we'd have to deal with the fact that there are the trivial decisions, those steps that get skipped, that would be relevant points to consider  it becomes a little bit harder to reconstruct certain actions. You have to see what's in the graveyard or it's not totally obvious that every sort of action taken by the opponent always results in a visible state (if you're reconsidering only the sort of observations that you see at your actual decision point)  but yeah I just want to wonder: could we try to do it on only the observation points that you have naturally for your own decisions? If so would that allow you to have a richer encoding of those observations because you're able to reuse the existing board state observer? That is also faster because you get to dual-purpose use it.
>
> Again I have the concern there: you have to think about what about the points in between where you may not have any decisions and those get skipped, and so you wouldn't otherwise be running them. I'm not sure

On deleting `decision_memory` (Jack Heart, 2026-12-02):

> Also I think we can just totally delete decision memory and all code related to it in this diff since this is what would theoretically replace it and nothing's actually using decision memory right now

> We can have deleting decision memory be a separate PR. We don't have to block it on this but we can run it on auto mode

Ship decision from Jack Heart (2026-12-02):

> Otherwise yeah, I think we're good to ship this and start doing the next experiment
