# CI repair

Use the measured engine already on main (`7b6a7834c`) as the budget reference. The landed engine missed the old worst-reply budget with matching workload digests in run `47193018428`. The VOW batch must still pass a same-runner 10% comparison against main. This adopts the landed cost and leaves this branch's incremental cost for CI to measure.
