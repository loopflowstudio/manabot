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
