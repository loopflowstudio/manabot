# MTG-544

The extra-turn test uses Temporal Manipulation and the opposing Avatar Kuruk's activation. Both use the same extra-turn rule, and different recipients make the order observable.

The stress recipes use 4, 8 and 16 as their default sizes. The Tutelage fixture grows the contiguous run of blue cards under one enchantment so its repeat cost can be read separately from trigger ordering. The mana fixtures use a Treasure for sacrifice mana.

The performance plan uses 4, 8 and 16 for before/after comparisons. The additional sampled sizes identify call stacks only. A size-64 Bloom Tender probe exposed one priority action and emitted no cast row, so it supplies no evidence about cast growth.

The two profiled changes are independent. This pass measures Bloom Tender first because its repeated scan can be removed without changing payment search.

For Paradise Druid, one native affordability search per equivalent group of mana sources preserves the solver's first witness. This uses the existing source-class cache and keeps every offered source in order.
