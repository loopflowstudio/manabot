# MTG-554 choices

- Pending token copies use the same compact form as departed copies.
- A single-faced copy of a double-faced card writes the full definition.
  Fallback writes only pending extra exceptions. A meld-result row can compact
  through the same catalog match as other rows.
- Decision context requests text while building frames. Capture adds text to
  its frames after hashing the policy observation.
- The regressions use constructed positions. The original MTG-540 receipts at
  `c61dad81c` have not been replayed.
- The Lost Days regression checks the frame payloads with the original 512-row
  fact limit. MTG-584 raised the default to 2,048 rows.
- Payer snapshots follow `ContextRead::PaidCost` (review option 1a, selected
  in the headless pass). A spell checks the program for its announced mode.
- The shared decision instruction list includes modal choices and the decline
  branch for casting from exile.
- Resolution payments keep their own contributions for the chooser. The
  `if_paid` branch uses `frame.spent`, which the payment never updates.
- Review question 3 (is a planned card reading what paid inside a choice?)
  is unanswered. The Chosen instruction regression uses a constructed test.
- Review question 1 at 082abd91c (card reading a resolution payment's own
  payer): took 1a, none known; no Task until a card needs it.
- The receipt writer checks for a paid-cost read only after it finds a payer
  to show. That choice keeps the policy path free of contribution-list copies.
