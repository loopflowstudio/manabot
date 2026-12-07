//! Legal prefixes of a simultaneous block declaration (CR 509.1b–c).

use super::{game::Game, statics::LayerBoard};
use crate::state::{
    card::{Keyword, Restriction},
    effect::Modification,
    game_object::PermanentId,
};

#[derive(Clone, Copy, Default)]
struct BlockRequirements {
    first: usize,
    each: usize,
    /// Smallest legal blocker group once the attacker is blocked (0 = no minimum).
    min_blockers: usize,
    limited: bool,
}

impl BlockRequirements {
    fn capacity(self, committed: usize, able: usize) -> usize {
        if self.limited {
            1usize.saturating_sub(committed).min(able)
        } else {
            able
        }
    }

    fn next_reward(self, blockers: usize) -> usize {
        self.each + usize::from(blockers == 0) * self.first
    }
}

impl Game {
    fn block_requirements(&self, board: &LayerBoard, attacker: PermanentId) -> BlockRequirements {
        let mut rules = BlockRequirements {
            min_blockers: if board.view(attacker).keywords.has(Keyword::Menace) {
                2
            } else {
                0
            },
            limited: self
                .restriction_sources(board, attacker, Restriction::CantBeBlockedByMoreThanOne)
                .next()
                .is_some(),
            ..Default::default()
        };
        let printed = self
            .restriction_sources_where(board, attacker, |kind| {
                matches!(kind, Restriction::MinBlockers(_))
            })
            .filter_map(|(_, kind)| match kind {
                Restriction::MinBlockers(n) => Some(usize::from(n)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        rules.min_blockers = rules.min_blockers.max(printed);
        rules.first += self
            .restriction_sources(board, attacker, Restriction::MustBeBlocked)
            .count();
        for effect in self.effects_on(attacker) {
            match effect.modification {
                Modification::MustBeBlocked => rules.first += 1,
                Modification::MustBeBlockedByAllAble => rules.each += 1,
                _ => {}
            }
        }
        rules
    }

    pub(crate) fn blocks_are_coupled(&self, attacker: PermanentId) -> bool {
        let board = self.layer_board();
        let r = self.block_requirements(&board, attacker);
        r.first + r.each > 0 || r.min_blockers > 0 || r.limited || board.has_blocking_requirements()
    }

    pub(crate) fn block_actions(
        &self,
        player: crate::state::game_object::PlayerId,
        blocker: PermanentId,
    ) -> Vec<crate::agent::action::Action> {
        let remaining = &self
            .state
            .combat
            .as_ref()
            .expect("declaring blockers")
            .blockers_to_declare;
        self.block_options_with_declines(blocker, remaining, true)
            .into_iter()
            .map(|attacker| crate::agent::action::Action::DeclareBlocker {
                player,
                blocker,
                attacker,
            })
            .collect()
    }

    /// All choices for this blocker that extend to a legal declaration.
    /// Preview may ask about a later blocker first, with the others still free.
    pub(crate) fn block_options(
        &self,
        blocker: PermanentId,
        remaining: &[PermanentId],
    ) -> Vec<Option<PermanentId>> {
        self.block_options_with_declines(blocker, remaining, false)
    }

    /// Compute legal choices for `blocker`. When `respect_declines` is true
    /// (live sequential declaration), accounts for blocker decline-pruning:
    /// remaining blockers already suppressed by `combat.declined_blockers` are
    /// excluded from future capacity, declining `blocker` suppresses remaining
    /// copies interchangeable with `blocker`, and an already-suppressed
    /// `blocker` retains only `None` when declining is legal.
    fn block_options_with_declines(
        &self,
        blocker: PermanentId,
        remaining: &[PermanentId],
        respect_declines: bool,
    ) -> Vec<Option<PermanentId>> {
        let board = self.layer_board();
        let combat = self.state.combat.as_ref().expect("declaring blockers");
        let attackers: Vec<_> = combat.attackers().collect();
        let rules: Vec<_> = attackers
            .iter()
            .map(|&id| self.block_requirements(&board, id))
            .collect();
        let required = board.has_blocking_requirements();
        if !required
            && rules
                .iter()
                .all(|r| r.min_blockers == 0 && r.first + r.each == 0)
        {
            if respect_declines && self.declined_interchangeable_blocker(blocker) {
                return vec![None];
            }
            return attackers
                .iter()
                .copied()
                .filter(|&a| self.blocker_can_block_attacker(&board, blocker, a))
                .map(Some)
                .chain([None])
                .collect();
        }
        let options: Vec<_> = attackers
            .iter()
            .enumerate()
            .filter(|(_, &a)| self.blocker_can_block_attacker(&board, blocker, a))
            .map(|(i, _)| Some(i))
            .chain([None])
            .collect();
        let counts: Vec<_> = attackers
            .iter()
            .map(|a| combat.attacker_to_blockers.get(a).map_or(0, Vec::len))
            .collect();
        let (blocker_suppressed, active_remaining) =
            if respect_declines && !combat.declined_blockers.is_empty() {
                let mut query = Vec::with_capacity(1 + remaining.len());
                query.push(blocker);
                query.extend_from_slice(remaining);
                let suppressed =
                    self.interchangeable_with_any_permanent(&combat.declined_blockers, &query);
                let active = remaining
                    .iter()
                    .copied()
                    .zip(suppressed[1..].iter().copied())
                    .filter_map(|(id, is_suppressed)| (!is_suppressed).then_some(id))
                    .collect();
                (suppressed[0], active)
            } else {
                (false, remaining.to_vec())
            };
        let edges: Vec<Vec<usize>> = attackers
            .iter()
            .map(|&a| {
                active_remaining
                    .iter()
                    .enumerate()
                    .filter(|(_, &b)| self.blocker_can_block_attacker(&board, b, a))
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        // When `blocker_suppressed` is already true, every remaining blocker in
        // `blocker`'s equivalence class was already filtered from `active_remaining`.
        let decline_edges: Option<Vec<Vec<usize>>> =
            if respect_declines && !blocker_suppressed && !active_remaining.is_empty() {
                let suppressed_on_decline =
                    self.interchangeable_with_any_permanent(&[blocker], &active_remaining);
                suppressed_on_decline.iter().any(|&s| s).then(|| {
                    edges
                        .iter()
                        .map(|list| {
                            list.iter()
                                .copied()
                                .filter(|&idx| !suppressed_on_decline[idx])
                                .collect()
                        })
                        .collect()
                })
            } else {
                None
            };
        let general = || {
            let reward = |id| {
                if required {
                    self.blocker_requirements(&board, id)
                } else {
                    0
                }
            };
            let remaining_rewards: Vec<_> = active_remaining.iter().copied().map(reward).collect();
            general_best_choices(
                &rules,
                &edges,
                decline_edges.as_deref(),
                &counts,
                &options,
                &remaining_rewards,
                reward(blocker),
            )
        };
        let mut chosen = if required {
            general()
        } else if rules.iter().all(|r| r.min_blockers == 0) {
            let fast = no_minimum_best_choices(
                &rules,
                &edges,
                decline_edges.as_deref(),
                active_remaining.len(),
                &counts,
                &options,
            );
            #[cfg(debug_assertions)]
            if attackers.len() <= 16 {
                let slow = general();
                debug_assert_eq!(
                    fast, slow,
                    "no-minimum residual solver diverged from general bound"
                );
            }
            fast
        } else if let Some(choices) =
            uniform_group_choices(&rules, &edges, decline_edges.as_deref(), &counts, &options)
        {
            #[cfg(debug_assertions)]
            if attackers.len() <= 8 && active_remaining.len() <= 16 {
                debug_assert_eq!(
                    choices,
                    general(),
                    "uniform blocker groups diverged from matching"
                );
            }
            choices
        } else {
            general()
        };
        if blocker_suppressed && chosen.len() > 1 && chosen.contains(&None) {
            chosen.retain(Option::is_none);
        }
        chosen
            .into_iter()
            .map(|choice| choice.map(|i| attackers[i]))
            .collect()
    }
}

/// With identical eligibility, every group draws from the same supply.
fn uniform_group_choices(
    rules: &[BlockRequirements],
    edges: &[Vec<usize>],
    decline_edges: Option<&[Vec<usize>]>,
    counts: &[usize],
    options: &[Option<usize>],
) -> Option<Vec<Option<usize>>> {
    let first = rules.first()?.first;
    if first == 0
        || rules
            .iter()
            .any(|r| r.first != first || r.each != 0 || r.limited)
        || edges.iter().any(|eligible| eligible != &edges[0])
    {
        return None;
    }

    let mut unopened: Vec<_> = (0..rules.len()).filter(|&i| counts[i] == 0).collect();
    unopened.sort_unstable_by_key(|&i| rules[i].min_blockers.max(1));
    let started = rules.len() - unopened.len();
    let deficit: usize = rules
        .iter()
        .zip(counts)
        .filter(|(_, &count)| count > 0)
        .map(|(r, &count)| r.min_blockers.saturating_sub(count))
        .sum();
    // Declining removes the same blocker identities from every eligible list.
    let supply = edges[0].len();
    let on_decline = decline_edges.map_or(supply, |filtered| filtered[0].len());
    Some(maximizing_block_choices(options, |choice| {
        let (available, needed, mut groups) = match choice {
            Some(i) if counts[i] == 0 => (
                supply,
                deficit + rules[i].min_blockers.saturating_sub(1),
                started + 1,
            ),
            Some(i) => (
                supply,
                deficit - usize::from(counts[i] < rules[i].min_blockers),
                started,
            ),
            None => (on_decline, deficit, started),
        };
        // Finish every committed group first. Equal first-block rewards make
        // the cheapest unopened groups an optimal use of the remaining blockers.
        let mut left = available.checked_sub(needed)?;
        for &i in &unopened {
            if Some(i) == choice {
                continue;
            }
            let cost = rules[i].min_blockers.max(1);
            if cost > left {
                break;
            }
            left -= cost;
            groups += 1;
        }
        Some(groups)
    }))
}

fn general_best_choices(
    rules: &[BlockRequirements],
    edges: &[Vec<usize>],
    decline_edges: Option<&[Vec<usize>]>,
    counts: &[usize],
    options: &[Option<usize>],
    remaining_rewards: &[usize],
    current_reward: usize,
) -> Vec<Option<usize>> {
    let mut counts = counts.to_vec();
    let mut blocked = vec![None; rules.len()];
    maximizing_block_choices(options, |choice| {
        let choice_edges = match choice {
            Some(i) => {
                counts[i] += 1;
                edges
            }
            None => decline_edges.unwrap_or(edges),
        };
        let bound = block_requirement_bound(
            rules,
            choice_edges,
            &counts,
            &mut blocked,
            remaining_rewards,
        )
        .map(|score| score + usize::from(choice.is_some()) * current_reward);
        if let Some(i) = choice {
            counts[i] -= 1;
        }
        bound
    })
}

fn maximizing_block_choices(
    options: &[Option<usize>],
    mut bound: impl FnMut(Option<usize>) -> Option<usize>,
) -> Vec<Option<usize>> {
    let mut best = None;
    let mut legal = Vec::new();
    for &choice in options {
        let bound = bound(choice);
        if bound.is_some() && bound >= best {
            if bound > best {
                legal.clear();
                best = bound;
            }
            legal.push(choice);
        }
    }
    legal
}

fn no_minimum_matching(
    rules: &[BlockRequirements],
    edges: &[Vec<usize>],
    blockers: usize,
    counts: &[usize],
) -> (Vec<Option<usize>>, Vec<usize>, Vec<usize>, usize) {
    let mut slot_groups = Vec::with_capacity(rules.len() * 2);
    let mut capacity = Vec::with_capacity(rules.len());
    for (i, &r) in rules.iter().enumerate() {
        let cap = r.capacity(counts[i], edges[i].len());
        capacity.push(cap);
        if cap == 0 {
            continue;
        }
        if counts[i] == 0 && r.first > 0 {
            slot_groups.push((r.first + r.each, i, 1));
            if r.each > 0 && cap > 1 {
                slot_groups.push((r.each, i, cap - 1));
            }
        } else if r.each > 0 {
            slot_groups.push((r.each, i, cap));
        }
    }
    slot_groups.sort_unstable_by(|a, b| b.cmp(a));

    let mut assigned = vec![None; blockers];
    let mut matched = vec![0usize; rules.len()];
    let mut saturated = vec![false; rules.len()];
    let mut seen = vec![false; blockers];
    let mut score = 0usize;
    for (weight, attacker, count) in slot_groups {
        if saturated[attacker] {
            continue;
        }
        for _ in 0..count {
            seen.fill(false);
            if augment(attacker, edges, &mut assigned, &mut seen) {
                matched[attacker] += 1;
                score += weight;
            } else {
                saturated[attacker] = true;
                break;
            }
        }
    }
    (assigned, matched, capacity, score)
}

/// Evaluate all candidate choices for the current blocker when no attacker has
/// menace. Solve one baseline transversal-matroid matching for `remaining`
/// blockers, evaluate every `Some(a)` via a single residual reachability pass,
/// and evaluate `None` against `decline_edges` when declining suppresses
/// interchangeable remaining blockers.
///
/// Assigning the current blocker to attacker `a` increases committed score by
/// `direct = r.each + [c == 0] * r.first` and decreases the weight of at most
/// one baseline slot on `a` (from `first + each` to `0` if `limited`, or to
/// `each` if unblocked with `first > 0`). By matroid sensitivity analysis,
/// lowering a matched slot's weight replaces it with the highest-weight
/// unmatched slot reachable to `a` in the residual graph (`u -> v` when some
/// `b in edges[u]` is assigned to `v`), or keeps the slot at its new weight.
fn no_minimum_best_choices(
    rules: &[BlockRequirements],
    edges: &[Vec<usize>],
    decline_edges: Option<&[Vec<usize>]>,
    blockers: usize,
    counts: &[usize],
    options: &[Option<usize>],
) -> Vec<Option<usize>> {
    let (assigned, matched, capacity, baseline_score) =
        no_minimum_matching(rules, edges, blockers, counts);
    let decline_score = decline_edges.map_or(baseline_score, |de| {
        no_minimum_matching(rules, de, blockers, counts).3
    });

    // Highest-weight unmatched slot on each attacker, then one descending-weight
    // traversal in the residual graph to find the best replacement for every
    // matched attacker simultaneously in O(A log A + E).
    let mut sources = Vec::new();
    for (j, &r) in rules.iter().enumerate() {
        if matched[j] < capacity[j] {
            let weight = r.next_reward(counts[j] + matched[j]);
            if weight > 0 {
                sources.push((weight, j));
            }
        }
    }
    sources.sort_unstable_by(|a, b| b.cmp(a));

    let mut best_repl = vec![0usize; rules.len()];
    let mut visited = vec![false; rules.len()];
    let mut stack = Vec::new();
    for (weight, start) in sources {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        best_repl[start] = weight;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for &b in &edges[u] {
                if let Some(v) = assigned[b] {
                    if !visited[v] {
                        visited[v] = true;
                        best_repl[v] = weight;
                        stack.push(v);
                    }
                }
            }
        }
    }

    maximizing_block_choices(options, |choice| {
        let score = match choice {
            None => decline_score,
            Some(a) => {
                let r = rules[a];
                let c = counts[a];
                let delta = if c == 0 && (r.limited || r.first > 0) && matched[a] > 0 {
                    let new_weight = if r.limited { 0 } else { r.each };
                    best_repl[a].max(new_weight)
                } else {
                    r.next_reward(c)
                };
                baseline_score + delta
            }
        };
        Some(score)
    })
}

/// Match remaining blockers to slots on attackers. The first slot earns all
/// "must be blocked" requirements and every slot earns all lure requirements.
/// Slots matchable to distinct blockers form a transversal matroid: taking
/// the highest-value augmentable slot first maximizes total reward. Mandatory
/// slots (an attacker with a minimum group already committed to being blocked) go first.
///
/// A relaxed optimum with fewer blockers than the minimum on an undecided
/// attacker bounds both legal alternatives: leave it open, or insist on the
/// full group. Only those ambiguous attackers branch; ordinary declarations use one match.
fn block_requirement_bound(
    rules: &[BlockRequirements],
    edges: &[Vec<usize>],
    counts: &[usize],
    blocked: &mut [Option<bool>],
    rewards: &[usize],
) -> Option<usize> {
    let mut slots = Vec::new();
    let rewards_blockers = rewards.iter().any(|&reward| reward > 0);
    // Scores are scaled so a group of `min_blockers` earns the first-block
    // bonus in equal shares; a legal completion scores whole requirements.
    let scale = rules
        .iter()
        .filter(|r| r.min_blockers >= 2)
        .fold(2, |scale, r| lcm(scale, r.min_blockers));
    let mut score = 0;
    for (i, r) in rules.iter().enumerate() {
        let n = counts[i];
        score += scale * (usize::from(n > 0) * r.first + n * r.each);
        if blocked[i] == Some(false) {
            continue;
        }
        let grouped = r.min_blockers >= 2;
        let required = if grouped && (n > 0 || blocked[i] == Some(true)) {
            r.min_blockers.saturating_sub(n)
        } else {
            0
        };
        let capacity = r.capacity(n, edges[i].len());
        if required > capacity {
            return None;
        }
        if grouped && n + capacity < r.min_blockers {
            continue;
        }
        // The relaxation can use a share of the bonus, but a legal completion
        // scores whole requirements. Equal-weight slots on one attacker sort
        // together.
        for slot in 0..capacity {
            let first = if grouped {
                usize::from(n == 0 && slot < r.min_blockers) * r.first * (scale / r.min_blockers)
            } else {
                scale * usize::from(n + slot == 0) * r.first
            };
            let reward = scale * r.each + first;
            if !rewards_blockers && reward == 0 && slot >= required {
                break;
            }
            slots.push((slot < required, reward, i));
        }
    }
    slots.sort_unstable_by(|a, b| b.cmp(a));
    let mut assigned = vec![None; rewards.len()];
    let mut total = counts.to_vec();
    let mut seen = vec![false; rewards.len()];
    for (required, reward, attacker) in slots {
        seen.fill(false);
        if augment(attacker, edges, &mut assigned, &mut seen) {
            total[attacker] += 1;
            score += reward;
        } else if required {
            return None;
        }
    }
    if rewards_blockers {
        score += scale * best_blocker_reward(edges, counts, &total, rewards);
    }
    if let Some(i) = rules
        .iter()
        .enumerate()
        .position(|(i, r)| r.min_blockers >= 2 && total[i] > 0 && total[i] < r.min_blockers)
    {
        debug_assert_eq!(counts[i], 0);
        blocked[i] = Some(true);
        let mut best = block_requirement_bound(rules, edges, counts, blocked, rewards);
        if best != Some(score / scale) {
            blocked[i] = Some(false);
            best = best.max(block_requirement_bound(
                rules, edges, counts, blocked, rewards,
            ));
        }
        blocked[i] = None;
        best
    } else {
        Some(score / scale)
    }
}

fn lcm(a: usize, b: usize) -> usize {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    a / gcd(a, b) * b
}

/// Every matched attacker slot can stay matched while optimizing which
/// blockers fill those slots. The matched slots form a full-rank basis
/// because the first matching also considers slots with zero reward.
fn best_blocker_reward(
    edges: &[Vec<usize>],
    counts: &[usize],
    total: &[usize],
    rewards: &[usize],
) -> usize {
    let mut choices = vec![Vec::new(); rewards.len()];
    let mut slot = 0;
    for (attacker, edges) in edges.iter().enumerate() {
        for _ in counts[attacker]..total[attacker] {
            for &blocker in edges {
                choices[blocker].push(slot);
            }
            slot += 1;
        }
    }
    let mut required: Vec<_> = rewards
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, reward)| reward > 0)
        .collect();
    required.sort_unstable_by_key(|&(_, reward)| std::cmp::Reverse(reward));
    let mut assigned = vec![None; slot];
    let mut seen = vec![false; slot];
    let mut score = 0;
    for (blocker, reward) in required {
        seen.fill(false);
        if augment(blocker, &choices, &mut assigned, &mut seen) {
            score += reward;
        }
    }
    score
}

fn augment(
    attacker: usize,
    edges: &[Vec<usize>],
    assigned: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for &blocker in &edges[attacker] {
        if assigned[blocker].is_none() {
            assigned[blocker] = Some(attacker);
            return true;
        }
    }
    for &blocker in &edges[attacker] {
        if std::mem::replace(&mut seen[blocker], true) {
            continue;
        }
        if let Some(other) = assigned[blocker] {
            if augment(other, edges, assigned, seen) {
                assigned[blocker] = Some(attacker);
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exhaust all two-attacker / three-blocker edge sets and declarations,
    /// including fixed prefixes. Count each overlapping requirement separately.
    #[test]
    fn matching_agrees_with_all_small_block_declarations() {
        fn enumerate(
            rules: &[BlockRequirements],
            edges: &[Vec<usize>],
            counts: &mut [usize],
            left: usize,
            rewards: &[usize],
        ) -> Option<usize> {
            if left == 0 {
                return rules.iter().zip(counts.iter()).try_fold(0, |sum, (r, &n)| {
                    (!(r.min_blockers > 0 && n > 0 && n < r.min_blockers || r.limited && n > 1))
                        .then_some(sum + usize::from(n > 0) * r.first + n * r.each)
                });
            }
            let mut best = enumerate(rules, edges, counts, left - 1, rewards);
            for i in 0..rules.len() {
                if edges[i].contains(&(left - 1)) {
                    counts[i] += 1;
                    best = best.max(
                        enumerate(rules, edges, counts, left - 1, rewards)
                            .map(|score| score + rewards[left - 1]),
                    );
                    counts[i] -= 1;
                }
            }
            best
        }
        for mask in 0..256 {
            let edges: Vec<Vec<_>> = (0..2)
                .map(|i| (0..4).filter(|b| mask & (1 << (4 * i + b)) != 0).collect())
                .collect();
            // Per attacker: no minimum, menace (2), or "three or more".
            for flags in 0..36 {
                let rules: Vec<_> = (0..2)
                    .map(|i| BlockRequirements {
                        first: 2 - i,
                        each: i,
                        min_blockers: [0, 2, 3][(flags / [1, 3][i]) % 3],
                        limited: flags / 9 & (1 << i) != 0,
                    })
                    .collect();
                for mut counts in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                    for rewards in [[0, 0, 0, 0], [1, 0, 0, 0], [2, 1, 3, 1]] {
                        let expected = enumerate(&rules, &edges, &mut counts, 4, &rewards);
                        assert_eq!(
                            block_requirement_bound(
                                &rules,
                                &edges,
                                &counts,
                                &mut [None; 2],
                                &rewards,
                            ),
                            expected,
                            "edges={mask}, rules={flags}, counts={counts:?}, rewards={rewards:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn uniform_groups_preserve_all_maximizing_prefixes() {
        let rules = [3, 0, 2].map(|min_blockers| BlockRequirements {
            first: 2,
            min_blockers,
            ..Default::default()
        });
        let options = [Some(2), Some(0), Some(1), None];
        for supply in 0..=6 {
            // A common subset can contain holes after filtering blocker identities.
            let edges = vec![(0..supply).map(|i| 2 * i).collect::<Vec<_>>(); 3];
            let rewards = vec![0; supply * 2];
            for on_decline in 0..=supply {
                let decline = vec![edges[0][..on_decline].to_vec(); 3];
                for counts in [[0, 0, 0], [1, 0, 1], [2, 0, 0], [3, 1, 2], [4, 0, 1]] {
                    let expected = general_best_choices(
                        &rules,
                        &edges,
                        Some(&decline),
                        &counts,
                        &options,
                        &rewards,
                        0,
                    );
                    assert_eq!(
                        uniform_group_choices(&rules, &edges, Some(&decline), &counts, &options),
                        Some(expected),
                        "supply={supply}, on_decline={on_decline}, counts={counts:?}",
                    );
                }
            }
        }
        // Equal numbers of eligible blockers need not mean the same blockers.
        let different_edges = [vec![0], vec![1], vec![0]];
        assert!(uniform_group_choices(&rules, &different_edges, None, &[0; 3], &options).is_none());
    }

    /// Exhaust three-attacker / three-blocker no-minimum declarations across
    /// mixed first/each weights, limited flags, prefixes, and current-blocker
    /// option subsets to verify the residual solver against general re-solving.
    #[test]
    fn no_minimum_residual_solver_agrees_with_general_bound() {
        let rule_profiles = [
            BlockRequirements {
                first: 0,
                each: 0,
                min_blockers: 0,
                limited: false,
            },
            BlockRequirements {
                first: 1,
                each: 0,
                min_blockers: 0,
                limited: false,
            },
            BlockRequirements {
                first: 2,
                each: 0,
                min_blockers: 0,
                limited: true,
            },
            BlockRequirements {
                first: 0,
                each: 1,
                min_blockers: 0,
                limited: false,
            },
            BlockRequirements {
                first: 1,
                each: 1,
                min_blockers: 0,
                limited: false,
            },
            BlockRequirements {
                first: 2,
                each: 1,
                min_blockers: 0,
                limited: true,
            },
        ];
        // Test all 2^9 = 512 bipartite edge graphs on 3 attackers x 3 remaining blockers.
        for mask in 0..512usize {
            let edges: Vec<Vec<_>> = (0..3)
                .map(|i| (0..3).filter(|b| mask & (1 << (3 * i + b)) != 0).collect())
                .collect();
            for &(r0, r1, r2) in &[
                (1, 1, 1),
                (1, 2, 3),
                (2, 4, 5),
                (0, 4, 5),
                (3, 4, 2),
                (5, 5, 1),
            ] {
                let rules = [rule_profiles[r0], rule_profiles[r1], rule_profiles[r2]];
                for counts in [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1], [2, 0, 0]] {
                    if rules.iter().zip(counts).any(|(r, c)| r.limited && c > 1) {
                        continue;
                    }
                    let options: Vec<_> = (0..3)
                        .filter(|&i| !(rules[i].limited && counts[i] >= 1))
                        .map(Some)
                        .chain([None])
                        .collect();
                    let fast = no_minimum_best_choices(&rules, &edges, None, 3, &counts, &options);
                    let slow =
                        general_best_choices(&rules, &edges, None, &counts, &options, &[0; 3], 0);
                    assert_eq!(
                        fast, slow,
                        "mask={mask}, rules=({r0},{r1},{r2}), counts={counts:?}, options={options:?}"
                    );
                    // Also verify when declining suppresses blocker 0 (and blocker 1).
                    let decline_edges: Vec<Vec<usize>> = edges
                        .iter()
                        .map(|list| list.iter().copied().filter(|&b| b == 2).collect())
                        .collect();
                    let fast_d = no_minimum_best_choices(
                        &rules,
                        &edges,
                        Some(&decline_edges),
                        3,
                        &counts,
                        &options,
                    );
                    let slow_d = general_best_choices(
                        &rules,
                        &edges,
                        Some(&decline_edges),
                        &counts,
                        &options,
                        &[0; 3],
                        0,
                    );
                    assert_eq!(
                        fast_d, slow_d,
                        "decline mask={mask}, rules=({r0},{r1},{r2}), counts={counts:?}"
                    );
                }
            }
        }
    }
}
