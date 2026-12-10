/// Assign a candidate to a free slot, moving earlier candidates along an
/// augmenting path if necessary. Clear `seen` before each new candidate.
pub(super) fn augment<T: Copy, I: Iterator<Item = usize>>(
    candidate: T,
    slots: &impl Fn(T) -> I,
    assigned: &mut [Option<T>],
    seen: &mut [bool],
) -> bool {
    for slot in slots(candidate) {
        if assigned[slot].is_none() {
            assigned[slot] = Some(candidate);
            return true;
        }
    }
    for slot in slots(candidate) {
        if std::mem::replace(&mut seen[slot], true) {
            continue;
        }
        if let Some(other) = assigned[slot] {
            if augment(other, slots, assigned, seen) {
                assigned[slot] = Some(candidate);
                return true;
            }
        }
    }
    false
}
