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
            }
            "used_columns" | "bucketed_columns" => {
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
}
