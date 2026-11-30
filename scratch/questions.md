# Open questions (MTG-539)

- Read high-level play as mythic 17Lands ladder games for the primary sample
  and actual pro matches through archived feature coverage. No public
  action-level pro corpus surfaced in the survey.
- Use lethal turns as the first family. Earlier turning points need a
  different test of what constitutes the right play.
- Retain unresolved cards and mechanics verbatim as gaps. Survey engine edit
  opportunities without adding new state injection in this Task.
- Use the standalone Claude CLI for written coverage. The Doppler projects
  checked in planning lacked an OpenRouter key.
- Stack on MTG-535 for the one `Position` and `prove` implementation. A
  permanent identifies a card by name or a token by catalog key. A repeated
  token display name is an ambiguity because the source omits the variant.
- Try a later, pre-blocker decision when the whole-turn proof fails within
  budget. The recorded hero line remains in the candidate, and earlier choices
  in `Position.prelude` are reconstructed. Report the proof from that tested
  decision. The baseline full-turn probe established the need for the cut.
- Keep engine verification against the heuristic distinct from the universal
  opponent-response diagnostic and the suite difficulty gate. Basic lands
  preserve the opponent's hidden hand size. Fixed refuting-block scripts
  remain deferred because their offers can differ across continuations.
- Use a single `--source mixed` choice to combine the seed archives and
  bounded replay prefix. Include registered main decks in candidate rows
  and count sideboards in the decklist survey.
- Treat written excerpts as partial evidence. An exact excerpt supports
  attribution, while a source can still omit the lethal action or entry
  state. Skip an unavailable archive document and preserve file bytes and
  replies for offline reruns of available documents.
- Use both fresh cached wall times for scale estimates. Recreate the earlier
  full-turn Earthbending Lesson file from the emitted position and the exact
  retained controls in the report.
