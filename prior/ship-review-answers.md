# Ship review answers (2026-12-02)

Jack Heart, on which old policies fail: "what old policies will fail - i mostly dont care"
(Reran: the shape failures are fresh small configs without a world, not saved checkpoints.)

Jack Heart: "1a 2 - can youbexplain what is taking more time and how itnaffects ournvigger gpu runs"
Jack Heart: "4a for 3 i need a tailscale link to look at ship review doc"
Jack Heart: "yeah lets rent an l4 on runpld and runna 10update experiment to compare its impact onnupdate speed"
Jack Heart: "the data model here isnsuper complex can you explain why we need wll this representation of frames and programs in the mdoel irself"
Jack Heart: "run two concept reviews on fable and neon and look for ways to simplify"
Jack Heart: "im wondering how things might be different if we tried to imagine more like representing how it would appear on arena visually to a player and less like how it exists in rust RAM"
Jack Heart: "and to be clear i suspect this would have implications somewhat beyond this narrow raskX this task just points st some of the gnarliest aspects of thwbcurrent design for facts and the staci andntriggers and stuff"
Jack Heart: "one test isnjust like thebsublime epiphany test - can the agent tell which mode correspnds to which target"

## Direction, 2026-12-02 (verbatim)

Jack Heart: "yes. i think we want to take these ideas and then start a new design task of just redesiging the whole observation format it's fine to keep anything that's already working but we should rebuild from scratch and just take the parts that we like and build around the idea. The core idea here is: how are we building a representation that is as rich as Arena shows you, it is clearly more than enough to train a super agent, a superhuman agent. It gets across that it is all equally rich as tabletop plus language maybe.

Uses the infrastructure of program tokens as sort of a core idea and card embeddings that can be where maybe learning can be shared across different parts of the system. Aims to have a relatively simple observation, as simple as we can get it, by trading off some amount (1% of a complete full explanation of the rules) to make the overall system way more learnable.

Questions, especially things like facts representations: I think pushing towards sort of having one shared attention layer rather than many streams is generally good. I think this is something where I want to have: let's start it with, let's say, Neon does the kickoff. Let's have Astra review the kickoff and then have Fable integrate the feedback into one updated plan and then we'll build from there. We can use this task to do it. We don't need to land anything from this. We can just throw away the old branch and start a new"
