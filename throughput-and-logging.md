# Throughput comparison and logging direction

Jack Heart: "ok also do we thinknthebyue thing was a one off and we cannturn off thebslow logging"; "also how is our throughout comparing to previous experiments".

Yue was reproducible, not a one-off. MTG350 now verifies the repaired retained game through the first changed offer and a candidate-owned legal continuation in0.81ms, but its auto flow remains unlanded after unavailable-Claude account failure. No newly trained policy has exercised the repaired engine. Logging itself is optional; no actual current training remains to toggle (mana runs ended; combat running labels stale). For future ordinary training, keep slow continuous game journals disabled; retain aggregate timings/phase markers and existing failure capture, use bounded diagnostic journaling if a native stall recurs. This does not authorize a baseline restart or new training launch. Without pre-call durable game recording another hard native hang may have less replay evidence; say so rather than promise identical debugging coverage.

Exact receipts fetched from launcher/R2. First50update comparison, using completed learner transitions divided by training_seconds at that checkpoint:
- previous Small TLA59718fe34945:2279005/3127.1135=728.8transitions/s,52.1min;
- current baseline4218e16c4678:2469689/3883.2431=636.0/s,64.7min;
- originalmana9b87af18dcdb:2700570/19095.3219=141.4/s,318.3min;
- filteredoptimized30036323e3eb:2513530/5276.4590=476.4/s,87.9min.
Current baseline about12.7%lower early throughput than priorSmall; filteredabout34.6%lower; originalmanaabout80.6%lower. Decks134vs900/879, inputv9vsv10, seeds, actionmodes, sources and sharedhardware differ, so not causal or a controlled benchmark.

Full-run wall averages differ: previousSmall1952updates/193474.57s,82370334transitions=425.7/s; currentbaseline500/31062.50s,24577902=791.2/s; originalmana66/25580.70s=140.6/s; filtered169/18452.74s=487.2/s. Do not use those different training horizons to claim a systemwide1.86xspeedup; early comparable checkpoints show currentbaseline slower. Currentbaselinecollection66.2%of active; originalmana93.7%; filtered79.9%. Native sub-timers do not explain the whole collection total; logging/waiting overhead is not isolated by these cross-run differences.

Nov16 fresh update: Yue MTG350 complete, mergedPR551 after gate/landing. Logging540 publishedbb791a6c9 includes standalone managym statistics/recording and adapters; all nonrelease CI checks successful atread, not merged. Autotapper524 d702 still conflicts withmain; optimize stopped on privatePaymentStep serialization harness failure, no validatedoptimization published. Whole-search attribution1.17%chooser/+22.6%paymentcalls; recoveryoptimize graph launched torepairharness using losslessprivateencoding and continue onlyverifiedbehavior-preserving improvement. No baseline or other training restarted. User "ok yeah" follows normaltraining logging-off recommendation.
