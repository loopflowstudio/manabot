//! Compile saved logical column readings to operations on physical fields.

use super::Field;

#[derive(Clone, Copy)]
enum Reading {
    Copy,
    Log,
    Rank,
    OneHot(usize),
    Steps(usize),
    FactValue,
    Duration(usize),
    Ordinal,
}

#[derive(Clone, Copy)]
struct Column {
    field: Field,
    half: Option<u32>,
    reading: Reading,
    target: usize,
    fact_payload: bool,
}

pub(super) struct Readings {
    columns: Vec<Column>,
    pub width: usize,
}

#[derive(Default)]
pub(super) struct FactReading {
    pub divisor: f32,
    pub count: bool,
    pub program: bool,
    pub ordinal: u32,
}

impl Readings {
    pub fn bind(
        fields: &[(Field, Option<u32>)],
        readings: &[String],
        fact_payloads: usize,
    ) -> Result<Self, String> {
        if readings.len() > fields.len() {
            return Err("saved readings exceed the packed policy input layout".into());
        }
        let mut columns = Vec::new();
        let mut width = 0;
        for (index, name) in readings.iter().enumerate() {
            let sized = |size: &str| {
                size.parse::<usize>()
                    .ok()
                    .filter(|&size| size > 0)
                    .ok_or_else(|| format!("unknown policy input reading {name}"))
            };
            let reading = match name.as_str() {
                "as_is" | "fact_value_raw" => Reading::Copy,
                "log" => Reading::Log,
                "rank" => Reading::Rank,
                "fact_value" if fact_payloads > 0 => Reading::FactValue,
                "duration" => Reading::Duration(4),
                "duration_two" => Reading::Duration(2),
                "fact_id" => Reading::Ordinal,
                "lookup" | "mask" | "own" | "gather" => continue,
                name if name.starts_with("one_hot:") => Reading::OneHot(sized(&name[8..])?),
                name if name.starts_with("steps:") => Reading::Steps(sized(&name[6..])?),
                _ => return Err(format!("unknown policy input reading {name}")),
            };
            let (field, half) = fields[index];
            columns.push(Column {
                field,
                half,
                reading,
                target: width,
                fact_payload: index < fact_payloads,
            });
            width += match reading {
                Reading::OneHot(size) | Reading::Steps(size) => size + 1,
                Reading::Duration(size) => size,
                _ => 1,
            };
        }
        Ok(Self { columns, width })
    }

    pub fn read(
        &self,
        row: &[u8],
        out: &mut [f32],
        scales: &Scales,
        fact: Option<&FactReading>,
        suppress: Option<(usize, usize)>,
    ) {
        for column in &self.columns {
            if suppress.is_some_and(|(start, end)| (start..end).contains(&column.field.offset)) {
                continue;
            }
            let value = match column.half {
                Some(shift) => ((column.field.integer(row) as u32 >> shift) & 65535) as f32,
                None => column.field.number(row),
            };
            let value = if column.fact_payload {
                value / fact.expect("bound fact payload").divisor
            } else {
                value
            };
            let at = column.target;
            match column.reading {
                Reading::Copy => out[at] = value,
                Reading::FactValue => {
                    let fact = fact.expect("bound fact reading");
                    out[at] = if fact.program {
                        0.0
                    } else if fact.count {
                        scales.log(value)
                    } else {
                        value
                    };
                }
                Reading::Log => out[at] = scales.log(value),
                Reading::Rank => out[at] = value / scales.rank,
                Reading::Ordinal => {
                    out[at] = fact.map_or(0.0, |fact| fact.ordinal as f32 / scales.rank)
                }
                Reading::OneHot(size) => {
                    let code = (value as usize).min(size + 1);
                    if code > 0 {
                        out[at + code - 1] = 1.0;
                    }
                }
                Reading::Steps(size) => {
                    out[at] = value;
                    let count = (f64::from(value) * 10.0).round_ties_even() as usize;
                    let flags = count.min(size);
                    out[at + 1..at + 1 + flags].fill(1.0);
                }
                Reading::Duration(size) => {
                    let code = value as usize;
                    if (1..=size).contains(&code) {
                        out[at + code - 1] = 1.0;
                    }
                }
            }
        }
    }
}

pub(super) struct Scales {
    pub rank: f32,
    pub log_counts: Vec<f32>,
}

impl Scales {
    fn log(&self, value: f32) -> f32 {
        let magnitude = value.abs();
        let index = magnitude as usize;
        let log = if index < self.log_counts.len() && index as f32 == magnitude {
            self.log_counts[index]
        } else {
            (f64::from(magnitude).ln_1p() / 10.0) as f32
        };
        log.copysign(value)
    }
}
