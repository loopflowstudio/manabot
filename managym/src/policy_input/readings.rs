//! Compile saved logical column readings to operations on physical fields.

use super::Field;
use crate::{ReadingScales, ScalarReading};

#[derive(Clone, Copy)]
enum Reading {
    Scalar(ScalarReading),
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
            let reading = match name.as_str() {
                "fact_value" if fact_payloads > 0 => Reading::FactValue,
                "duration" => Reading::Duration(4),
                "duration_two" => Reading::Duration(2),
                "fact_id" => Reading::Ordinal,
                _ => match ScalarReading::parse(name) {
                    Some(ScalarReading::Skip) => continue,
                    Some(scalar) => Reading::Scalar(scalar),
                    None => return Err(format!("unknown policy input reading {name}")),
                },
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
                Reading::Scalar(scalar) => scalar.width(),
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
        scales: &ReadingScales,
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
                Reading::Scalar(scalar) => scalar.write(value, &mut out[at..], scales),
                Reading::FactValue => {
                    let fact = fact.expect("bound fact reading");
                    out[at] = if fact.program {
                        0.0
                    } else if fact.count {
                        scales.log(f64::from(value))
                    } else {
                        value
                    };
                }
                Reading::Ordinal => {
                    out[at] = fact.map_or(0.0, |fact| fact.ordinal as f32 / scales.rank)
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
