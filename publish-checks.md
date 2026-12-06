# MTG-788 publication checks

The PR delivers the restart training path, Value Lens and pre-registered
experiment declaration. The production parent and forks have not run, and
there are no claims about calibration or playing strength. No GPU was rented.
The no-rent Colab quote could not confirm cost before assignment.

After syncing `main`, the rebuilt engine passed the public API snapshot check
and all 17 contract tests. On that build the documented two-update CPU smoke
captured 32 eligible roots each update. Update 2 completed one restart and sent
62 snapshot rows to critic loss and 16 to the actor. Fresh Brier logged at both
updates. The raw checkpoint produced four held-out fixture roots, eight pilot
continuations and sixteen scoring continuations without censoring. The cached
re-score table was byte-for-byte identical. These are fixture results only.

Changed-file Ruff, whitespace, Loopflow workflow validation, and Etude's offline
declaration check passed. The default cache now fails closed on a second writer.

The post-sync verifier rebuilt the engine and its pytest command reported 529
passes. The verifier did not write a receipt because the root-pack fix was
committed while it was compiling. Pytest started after that commit and ran
against the published tree. The public API checks and smoke ran independently
against the same rebuilt engine and final tree.

PR #813 is open, ready for review, and mergeable into main with auto-merge off.
