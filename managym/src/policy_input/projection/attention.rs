use super::{bucket, Batch, Prepared, OBJECTS};

impl Batch<'_> {
    pub(super) fn attention(&self, out: &mut Prepared, valid: usize) -> Result<(), String> {
        let b = self.rows;
        let n = self.objects;
        match self.options.attention.as_str() {
            "padded" => (),
            "live_tokens" => {
                let width = n + usize::from(self.options.value_token);
                let mut indexes = Vec::new();
                let mut offsets = Vec::with_capacity(b + 1);
                offsets.push(0);
                for row in 0..b {
                    indexes.extend(
                        out.floats[valid + row * n..][..n]
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| **v != 0.0)
                            .map(|(slot, _)| (row * width + slot) as i64),
                    );
                    if self.options.value_token {
                        indexes.push((row * width + n) as i64);
                    }
                    offsets.push(indexes.len() as i64);
                }
                out.put_indexes("live_index", &indexes);
                out.put_indexes("live_offsets", &offsets);
                let max = offsets
                    .windows(2)
                    .map(|w| (w[1] - w[0]) as usize)
                    .max()
                    .unwrap_or(0);
                let batches = out.index("compact_attention/batches", &[indexes.len()], 0);
                let slots = out.index("compact_attention/slots", &[indexes.len()], 0);
                let mask = out.float(
                    "compact_attention/key_mask",
                    &[b, 1, 1, max],
                    f32::NEG_INFINITY,
                );
                for (row, pair) in offsets.windows(2).enumerate() {
                    let start = pair[0] as usize;
                    let count = (pair[1] - pair[0]) as usize;
                    out.floats[mask + row * max..][..count].fill(0.0);
                    out.indexes[batches + start..][..count].fill(row as i64);
                    for slot in 0..count {
                        out.indexes[slots + start + slot] = slot as i64;
                    }
                }
            }
            "used_columns" | "bucketed_columns" | "packed_groups" => {
                let mut used = vec![false; n];
                let mut start = 0;
                for key in OBJECTS {
                    let table = self.tables[key];
                    let end = (0..b).map(|i| table.count(i)).max().unwrap_or(0);
                    used[start..][..end].fill(true);
                    start += self.capacity(key);
                }
                // Unlike the native spans, belief validity can have holes.
                for slot in start..n {
                    used[slot] = (0..b).any(|row| out.floats[valid + row * n + slot] != 0.0);
                }
                let count = used.iter().filter(|&&v| v).count();
                if self.options.attention == "packed_groups"
                    && !self.options.value_token
                    && !self.options.memory
                    && self.pack_attention(out, valid, count)
                {
                    return Ok(());
                }
                let target = if self.options.attention == "bucketed_columns" {
                    bucket(count, n, self.plan.config.min_bucket)
                } else {
                    count
                };
                if count > 0 && target < n {
                    let mut extra = target - count;
                    let indexes: Vec<_> = used
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, present)| {
                            if present {
                                Some(i as i64)
                            } else if extra > 0 {
                                extra -= 1;
                                Some(i as i64)
                            } else {
                                None
                            }
                        })
                        .collect();
                    out.put_indexes("attention_columns", &indexes);
                }
            }
            _ => return Err("unknown attention layout".into()),
        }
        Ok(())
    }

    fn pack_attention(&self, out: &mut Prepared, valid: usize, used: usize) -> bool {
        let b = self.rows;
        let n = self.objects;
        if b < 2 {
            return false;
        }
        let lengths: Vec<_> = (0..b)
            .map(|row| {
                out.floats[valid + row * n..][..n]
                    .iter()
                    .filter(|v| **v != 0.0)
                    .count()
            })
            .collect();
        if lengths.contains(&0) {
            return false;
        }
        let mut order: Vec<usize> = (0..b).collect();
        order.sort_by_key(|&row| lengths[row]);
        let count = (b / 64).clamp(2, 4);
        let mut tail = 0;
        let parts: Vec<_> = (0..count)
            .map(|i| {
                let head = tail;
                tail += b / count + usize::from(i < b % count);
                (&order[head..tail], lengths[order[tail - 1]])
            })
            .collect();
        let total: usize = parts.iter().map(|(rows, width)| rows.len() * width).sum();
        if total >= b * used {
            return false;
        }
        let restore = out.group("packed_attention/restore", &[b, n], total as i32);
        let mut offset = 0;
        for (i, (rows, width)) in parts.into_iter().enumerate() {
            let gather = out.group(
                format!("packed_attention/groups/{i}"),
                &[rows.len(), width],
                -1,
            );
            for (r, &row) in rows.iter().enumerate() {
                let mut rank = 0;
                for slot in 0..n {
                    let original = row * n + slot;
                    if out.floats[valid + original] != 0.0 {
                        let packed = r * width + rank;
                        out.groups[gather + packed] = original as i32;
                        out.groups[restore + original] = (offset + packed) as i32;
                        rank += 1;
                    }
                }
            }
            offset += rows.len() * width;
        }
        true
    }
}
