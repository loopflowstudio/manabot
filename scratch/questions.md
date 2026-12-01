# MTG-554 choices

- Pending token copies use the same compact form as departed copies.
- A single-faced copy of a double-faced card writes the full definition.
  Fallback writes only pending extra exceptions. A meld-result row can compact
  through the same catalog match as other rows.
- Decision context requests text while building frames. Capture adds text to
  its frames after hashing the policy observation.
- The regressions use constructed positions. The original MTG-540 receipts at
  `c61dad81c` have not been replayed.
- The Lost Days regression checks frame payloads directly. MTG-584 owns fact
  capacity sizing.
- Payer snapshots are written only where the frame reads `Paid` (review 1a,
  taken headless). Open: is there a card whose frame needs the payer's
  last-known facts without reading `Paid`? None found yet.
