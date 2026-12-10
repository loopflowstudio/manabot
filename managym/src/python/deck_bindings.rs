//! Python surface of decks and decklist imports (`state::deck`,
//! `cards::decklist`). Records convert to and from their serde JSON form and
//! validate as Pydantic fields, so manabot configurations and Academy traces
//! hold the native record itself rather than a Python copy.
#![allow(clippy::useless_conversion)]
#![allow(unexpected_cfgs)]

use std::{collections::BTreeMap, path::PathBuf};

use pyo3::{
    buffer::{Element, PyBuffer},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyModule, PyString, PyTuple, PyType},
};
use serde::{de::DeserializeOwned, Serialize};

use crate::{
    cards::{
        content_pack::default_content_pack,
        deck_admission::{check_decks as native_check_decks, DeckIssue, DEVELOPMENT_RULESET},
        decklist::{
            admit_decklists as native_admit_decklists, parse_decklist, read_decklist, DeckEntry,
            DeckImport, Decklist, DecklistError,
        },
        ContentError,
    },
    format::{
        basic_lands, basics, card_count,
        collation::{pack_names, BoosterCollation},
        constructed::{
            Constructed, CONSTRUCTED_MAX_COPIES, CONSTRUCTED_MAX_SIDEBOARD, CONSTRUCTED_MIN_CARDS,
        },
        limited::{CardPool, Limited, LimitedBuild, DEFAULT_BUILD_CAP, LIMITED_MIN_CARDS},
        Available,
    },
    known_decklist::{HiddenSlotClass, KnownDecklist},
    state::{deck::Deck, player::PlayerConfig},
    world::format_card_names,
};

pyo3::create_exception!(_managym, DeckImportError, PyValueError);

fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn string_sequence(
    value: &Bound<'_, PyAny>,
    parameter: &str,
    items: &str,
) -> PyResult<Vec<String>> {
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{parameter} must be a sequence of {items}, not str"
        )));
    }
    value.extract()
}

fn card_names(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    string_sequence(value, "cards", "card names")
}

fn unlimited_names(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    string_sequence(value, "unlimited", "card names")
}

pub fn set_codes(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    string_sequence(value, "sets", "set codes")
}

fn to_python(py: Python<'_>, value: &impl Serialize) -> PyResult<PyObject> {
    let text = serde_json::to_string(value).map_err(value_error)?;
    Ok(py
        .import_bound("json")?
        .call_method1("loads", (text,))?
        .unbind())
}

fn from_python<T: DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    let text: String = value
        .py()
        .import_bound("json")?
        .call_method1("dumps", (value,))?
        .extract()?;
    serde_json::from_str(&text).map_err(value_error)
}

/// A Pydantic core schema that accepts the record or its JSON form and
/// serializes to the JSON form.
fn pydantic_schema(cls: &Bound<'_, PyType>) -> PyResult<PyObject> {
    let schema = cls.py().import_bound("pydantic_core.core_schema")?;
    let serialization = schema.call_method1(
        "plain_serializer_function_ser_schema",
        (cls.getattr("to_dict")?,),
    )?;
    let kwargs = PyDict::new_bound(cls.py());
    kwargs.set_item("serialization", serialization)?;
    Ok(schema
        .call_method(
            "no_info_plain_validator_function",
            (cls.getattr("_validate")?,),
            Some(&kwargs),
        )?
        .unbind())
}

/// One `#[pymethods]` block per record: the given methods plus JSON
/// conversion and Pydantic validation.
macro_rules! json_record {
    ($type:ty { $($methods:tt)* }) => {
        #[pymethods]
        impl $type {
            $($methods)*

            fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
                to_python(py, self)
            }

            #[staticmethod]
            fn from_dict(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                from_python(value)
            }

            #[staticmethod]
            fn _validate(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                match value.extract::<Self>() {
                    Ok(record) => Ok(record),
                    Err(_) => from_python(value),
                }
            }

            #[classmethod]
            fn __get_pydantic_core_schema__(
                cls: &Bound<'_, PyType>,
                _source: &Bound<'_, PyAny>,
                _handler: &Bound<'_, PyAny>,
            ) -> PyResult<PyObject> {
                pydantic_schema(cls)
            }

            // Records are immutable values: copies are clones, and pickling
            // round-trips through the JSON form.
            fn __copy__(&self) -> Self {
                self.clone()
            }

            fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
                self.clone()
            }

            fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<(PyObject, (PyObject,))> {
                let py = slf.py();
                let from_dict = slf.get_type().getattr("from_dict")?.unbind();
                Ok((from_dict, (to_python(py, &*slf.borrow())?,)))
            }

            fn __repr__(&self) -> String {
                format!(
                    "{}({})",
                    stringify!($type),
                    serde_json::to_string(self).unwrap_or_default()
                )
            }
        }
    };
}

json_record!(Deck {
    #[new]
    #[pyo3(signature = (main, sideboard=None))]
    fn py_new(main: BTreeMap<String, usize>, sideboard: Option<BTreeMap<String, usize>>) -> Self {
        Deck::new(main, sideboard.unwrap_or_default())
    }

    #[getter]
    fn main(&self) -> BTreeMap<String, usize> {
        self.main.clone()
    }

    #[getter]
    fn sideboard(&self) -> BTreeMap<String, usize> {
        self.sideboard.clone()
    }

    /// Content identity; see `Deck::identity`.
    #[getter(identity)]
    fn py_identity(&self) -> String {
        self.identity()
    }

    /// A seat setup named by the deck's identity, submitted to the world.
    fn player(&self) -> PyPlayerConfig {
        PyPlayerConfig {
            name: self.identity(),
            deck: self.clone(),
            submitted: true,
        }
    }
});

json_record!(KnownDecklist {
    #[getter]
    fn viewer(&self) -> usize {
        self.viewer.0
    }

    #[getter]
    fn opponent(&self) -> usize {
        self.opponent.0
    }

    #[getter]
    fn main_size(&self) -> usize {
        self.main_size
    }

    #[getter]
    fn sideboard_size(&self) -> usize {
        self.sideboard_size
    }

    #[getter]
    fn known_main(&self) -> BTreeMap<String, usize> {
        self.known_main.clone()
    }

    #[getter]
    fn known_sideboard(&self) -> BTreeMap<String, usize> {
        self.known_sideboard.clone()
    }

    #[getter]
    fn complete(&self) -> bool {
        self.complete
    }
});

json_record!(HiddenSlotClass {
    #[getter]
    fn kind(&self) -> String {
        self.kind.clone()
    }

    #[getter]
    fn candidates(&self) -> Vec<String> {
        self.candidates.clone()
    }

    #[getter]
    fn count(&self) -> usize {
        self.count
    }
});

json_record!(DeckIssue {
    #[getter]
    fn line(&self) -> Option<usize> {
        self.line
    }

    #[getter]
    fn section(&self) -> Option<&'static str> {
        self.section.map(|section| section.as_str())
    }

    #[getter]
    fn card_name(&self) -> Option<String> {
        self.card_name.clone()
    }

    #[getter]
    fn code(&self) -> String {
        self.code.clone()
    }

    #[getter]
    fn message(&self) -> String {
        self.message.clone()
    }
});

json_record!(DeckEntry {
    #[getter]
    fn line(&self) -> usize {
        self.line
    }

    #[getter]
    fn section(&self) -> &'static str {
        self.section.as_str()
    }

    #[getter]
    fn count(&self) -> usize {
        self.count
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[getter]
    fn card_def_id(&self) -> Option<u32> {
        self.card_def_id
    }

    #[getter]
    fn key(&self) -> Option<String> {
        self.key.clone()
    }
});

json_record!(Decklist {
    /// Parse `source` (unresolved; names resolve on admission).
    #[new]
    #[pyo3(signature = (source, filename="deck.txt"))]
    fn py_new(source: &str, filename: &str) -> Self {
        parse_decklist(source, filename)
    }

    /// Read a bounded UTF-8 file, keeping BOM and newline bytes; the filename
    /// defaults to the path's final component.
    #[staticmethod]
    #[pyo3(signature = (path, filename=None))]
    fn read(path: PathBuf, filename: Option<&str>) -> PyResult<Self> {
        read_decklist(&path, filename).map_err(value_error)
    }

    #[getter]
    fn dialect(&self) -> String {
        self.dialect.clone()
    }

    #[getter]
    fn source(&self) -> String {
        self.source.clone()
    }

    #[getter]
    fn filename(&self) -> String {
        self.filename.clone()
    }

    #[getter]
    fn entries(&self) -> Vec<DeckEntry> {
        self.entries.clone()
    }

    #[getter]
    fn issues(&self) -> Vec<DeckIssue> {
        self.issues.clone()
    }

    /// Raise `ValueError` unless this retained source re-admits to exactly
    /// `deck` against the installed world.
    #[pyo3(name = "validate_deck")]
    fn py_validate_deck(&self, deck: Deck) -> PyResult<()> {
        self.validate_deck(&deck).map_err(value_error)
    }
});

json_record!(DeckImport {
    #[getter]
    fn decklist(&self) -> Decklist {
        self.decklist.clone()
    }

    #[getter]
    fn deck(&self) -> Deck {
        self.deck.clone()
    }
});

fn decklist_error(py: Python<'_>, error: DecklistError) -> PyErr {
    let DecklistError(rejected) = &error;
    let err = DeckImportError::new_err(error.to_string());
    let decklists = PyDict::new_bound(py);
    let attached = rejected
        .iter()
        .try_for_each(|(label, decklist)| decklists.set_item(label, decklist.clone().into_py(py)))
        .and_then(|()| err.value_bound(py).setattr("decklists", decklists));
    match attached {
        Ok(()) => err,
        Err(attach) => attach,
    }
}

/// Each deck's construction and eligibility issues in this world, in order,
/// without allocating a game.
#[pyfunction]
fn check_decks(decks: Vec<Deck>) -> Vec<Vec<DeckIssue>> {
    native_check_decks(&decks)
}

/// Admit labelled decklists, rejecting all of them with `DeckImportError`
/// (its `decklists` maps each failing label to its diagnosed record).
#[pyfunction]
fn admit_decklists(
    py: Python<'_>,
    decklists: Vec<(String, Decklist)>,
) -> PyResult<Vec<DeckImport>> {
    native_admit_decklists(&decklists).map_err(|e| decklist_error(py, e))
}

/// Keep zero deck counts for the format's diagnostics; pool counts must be positive.
fn card_counts(cards: &Bound<'_, PyDict>, min_count: usize) -> PyResult<BTreeMap<String, usize>> {
    cards
        .iter()
        .map(|(name, count)| {
            let name: String = name.extract()?;
            let parsed = if count.is_instance_of::<PyBool>() {
                None
            } else {
                count.extract::<usize>().ok().filter(|&n| n >= min_count)
            };
            let n = parsed.ok_or_else(|| {
                let range = if min_count == 0 {
                    "non-negative"
                } else {
                    "positive"
                };
                value_error(format!("{name}: count must be a {range} integer"))
            })?;
            Ok((name, n))
        })
        .collect()
}

/// A count dictionary supplies the main deck. Borrow a native Deck directly.
fn format_issues(
    deck: &Bound<'_, PyAny>,
    check: impl FnOnce(&Deck) -> PyResult<Vec<DeckIssue>>,
) -> PyResult<Vec<DeckIssue>> {
    if let Ok(deck) = deck.extract::<PyRef<'_, Deck>>() {
        return check(&deck);
    }
    let main = card_counts(deck.downcast::<PyDict>()?, 0)?;
    check(&Deck::new(main, BTreeMap::new()))
}

// Count rows cross the boundary as NumPy arrays over the card axis
// (`CardDefId` order); managym never imports torch.

/// A C-contiguous NumPy array of `shape` holding `data`.
fn numpy_array<T: Element + Copy>(
    py: Python<'_>,
    data: &[T],
    shape: &[usize],
    dtype: &str,
) -> PyResult<PyObject> {
    let np = py.import_bound("numpy")?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("dtype", np.getattr(dtype)?)?;
    let array = np.call_method("empty", (shape.to_vec(),), Some(&kwargs))?;
    PyBuffer::<T>::get_bound(&array)?.copy_from_slice(py, data)?;
    Ok(array.unbind())
}

/// A boolean NumPy array, written as one byte per value.
fn numpy_bools(py: Python<'_>, values: &[bool], shape: &[usize]) -> PyResult<PyObject> {
    let bytes = values.iter().map(|&b| u8::from(b)).collect::<Vec<_>>();
    let array = numpy_array(py, &bytes, shape, "uint8")?;
    let np = py.import_bound("numpy")?;
    Ok(array
        .bind(py)
        .call_method1("view", (np.getattr("bool_")?,))?
        .unbind())
}

/// Integer counts of shape `[n, cards]` (or one `[cards]` row unless
/// `matrix`). Native counts are unsigned 32-bit integers.
fn count_rows(value: &Bound<'_, PyAny>, what: &str, matrix: bool) -> PyResult<CountRows> {
    let py = value.py();
    let np = py.import_bound("numpy")?;
    let array = np.call_method1("asarray", (value,))?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(value_error(format!("{what} must be an integer array")));
    }
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let cards = card_count();
    let rows = match (matrix, shape.as_slice()) {
        (true, &[n, c]) if c == cards => n,
        (false, &[c]) if c == cards => 1,
        _ => {
            let expected = if matrix { "[n, cards]" } else { "[cards]" };
            return Err(value_error(format!(
                "{what} must have shape {expected} with {cards} cards, got {shape:?}"
            )));
        }
    };
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("dtype", np.getattr("int64")?)?;
    let contiguous = np.call_method("ascontiguousarray", (array,), Some(&kwargs))?;
    let flat = PyBuffer::<i64>::get_bound(&contiguous)?.to_vec(py)?;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = flat[r * cards..(r + 1) * cards]
            .iter()
            .map(|&n| u32::try_from(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                value_error(format!(
                    "{what} row {r}: counts must be non-negative and fit 32 bits"
                ))
            })?;
        out.push(row);
    }
    Ok(out)
}

type CountRows = Vec<Vec<u32>>;

/// Pair each deck with its optional pool, checking batch shape even for zero rows.
fn limited_rows<T>(
    format: &Limited,
    decks: &Bound<'_, PyAny>,
    pools: Option<&Bound<'_, PyAny>>,
    check: impl Fn(&[u32], Option<&[u32]>) -> T,
) -> PyResult<impl ExactSizeIterator<Item = T>> {
    if pools.is_none() && !format.has_set() {
        return Err(value_error(
            "Limited() without cards requires pools; pass pools=... or construct Limited(cards)",
        ));
    }
    let pools = pools
        .map(|pools| count_rows(pools, "pools", true))
        .transpose()?;
    let decks = count_rows(decks, "decks", true)?;
    if let Some(pools) = &pools {
        if pools.len() != decks.len() {
            return Err(value_error(format!(
                "pools has {} rows and decks has {}",
                pools.len(),
                decks.len()
            )));
        }
    }
    Ok(decks
        .into_iter()
        .enumerate()
        .map(move |(i, deck)| check(&deck, pools.as_ref().map(|rows| rows[i].as_slice()))))
}

fn numpy_offers<'py>(
    py: Python<'py>,
    rows: impl ExactSizeIterator<Item = Result<Available, ContentError>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let n = rows.len();
    let mut copies = Vec::with_capacity(n * card_count());
    let mut can_stop = Vec::with_capacity(n);
    for (r, next) in rows.enumerate() {
        let next = next.map_err(|e| value_error(format!("row {r}: {e}")))?;
        // Every offer is bounded by the build cap, at most MAX_SETUP_CARDS.
        copies.extend(next.copies.into_iter().map(|count| count as i32));
        can_stop.push(next.can_stop);
    }
    Ok(PyTuple::new_bound(
        py,
        [
            numpy_array(py, &copies, &[n, card_count()], "int32")?,
            numpy_bools(py, &can_stop, &[n])?,
        ],
    ))
}

fn numpy_legality(
    py: Python<'_>,
    rows: impl Iterator<Item = Result<bool, ContentError>>,
) -> PyResult<PyObject> {
    let legal = rows
        .enumerate()
        .map(|(r, legal)| legal.map_err(|e| value_error(format!("row {r}: {e}"))))
        .collect::<PyResult<Vec<_>>>()?;
    numpy_bools(py, &legal, &[legal.len()])
}

#[pymethods]
impl CardPool {
    #[new]
    fn py_new(cards: &Bound<'_, PyDict>) -> PyResult<Self> {
        Self::new(card_counts(cards, 1)?).map_err(value_error)
    }

    /// A pool from int counts of shape `[cards]` over the card axis.
    #[staticmethod]
    #[pyo3(name = "from_counts")]
    fn py_from_counts(counts: &Bound<'_, PyAny>) -> PyResult<Self> {
        let row = count_rows(counts, "counts", false)?.remove(0);
        Self::from_counts(&row).map_err(value_error)
    }

    #[getter(cards)]
    fn py_cards(&self) -> BTreeMap<String, usize> {
        self.cards().clone()
    }

    /// Int32 counts of shape `[cards]` over the card axis.
    #[getter(counts)]
    fn py_counts(&self, py: Python<'_>) -> PyResult<PyObject> {
        let counts = self.counts().iter().map(|&n| n as i32).collect::<Vec<_>>();
        numpy_array(py, &counts, &[counts.len()], "int32")
    }

    fn __repr__(&self) -> String {
        format!("CardPool({:?})", self.cards())
    }
}

#[pymethods]
impl BoosterCollation {
    /// Set codes `of_set` opens: those with every card defined.
    #[staticmethod]
    #[pyo3(name = "sets")]
    fn py_sets() -> Vec<&'static str> {
        Self::sets()
    }

    /// The Play Booster of a complete set: paper by default, Arena with `arena=True`.
    #[staticmethod]
    #[pyo3(name = "of_set", signature = (set_code, *, arena=false))]
    fn py_of_set(set_code: &str, arena: bool) -> PyResult<Self> {
        Self::of_set(set_code, arena).map_err(value_error)
    }

    #[getter(set)]
    fn py_set(&self) -> &'static str {
        self.set()
    }

    #[getter(arena)]
    fn py_arena(&self) -> bool {
        self.arena()
    }

    #[getter(pack_size)]
    fn py_pack_size(&self) -> usize {
        self.pack_size()
    }

    /// Cards a pack can hold, bool `[cards]`.
    #[getter(cards)]
    fn py_cards(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, &self.card_mask(), &[card_count()])
    }

    /// Packs `0..count` of `seed`; pack `i` depends on `(seed, i)` only.
    #[pyo3(name = "open_packs")]
    fn py_open_packs(&self, seed: u64, count: usize) -> PyResult<Vec<CardPool>> {
        self.open_packs(seed, count).map_err(value_error)
    }

    /// Packs `0..packs` of `seed` merged into one pool.
    #[pyo3(name = "open_sealed", signature = (seed, packs=6))]
    fn py_open_sealed(&self, seed: u64, packs: usize) -> PyResult<CardPool> {
        self.open_sealed(seed, packs).map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!("BoosterCollation({:?}, arena={})", self.set(), self.arena())
    }
}

#[pymethods]
impl Limited {
    #[new]
    #[pyo3(signature = (cards=None))]
    fn py_new(cards: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match cards {
            Some(cards) => Self::new(&card_names(cards)?).map_err(value_error),
            None => Ok(Self::default()),
        }
    }

    /// Set-level Limited over the supported cards in these booster pools.
    #[staticmethod]
    fn of_boosters(sets: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pack = default_content_pack();
        let cards = format_card_names(
            &set_codes(sets)?,
            true,
            |set| pack.cards_in_booster(set),
            |set| {
                if pack.cards_printed_in(set).is_some() {
                    format!("no booster index for {set:?}. Use Limited(cards) with a card list")
                } else {
                    format!("unknown booster set {set:?}")
                }
            },
        )
        .map_err(value_error)?;
        Self::new(&cards).map_err(value_error)
    }

    #[getter(cards)]
    fn py_cards(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, self.card_mask(), &[card_count()])
    }

    #[getter(unlimited)]
    fn py_unlimited(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.py_cards(py)
    }

    /// The basic land station: supported non-snow basic lands with a basic land
    /// type, unlimited by any pool (MTR 7.3), bool `[cards]`. Wastes comes from the pool.
    #[getter(basics)]
    fn py_basics(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, basics(), &[card_count()])
    }

    #[getter]
    fn min_cards(&self) -> usize {
        LIMITED_MIN_CARDS
    }

    #[getter]
    fn max_copies(&self) -> Option<u32> {
        None
    }

    #[getter]
    fn max_sideboard(&self) -> Option<usize> {
        None
    }

    #[staticmethod]
    fn basic_cards() -> Vec<String> {
        basic_lands()
    }

    #[pyo3(name = "build", signature = (pool, max_cards=DEFAULT_BUILD_CAP as i64))]
    fn py_build(&self, pool: &CardPool, max_cards: i64) -> PyResult<LimitedBuild> {
        let cap = usize::try_from(max_cards).unwrap_or(0);
        self.build(pool.clone(), cap).map_err(value_error)
    }

    #[pyo3(name = "issues", signature = (deck, *, pool=None))]
    fn py_issues(
        &self,
        deck: &Bound<'_, PyAny>,
        pool: Option<&CardPool>,
    ) -> PyResult<Vec<DeckIssue>> {
        format_issues(deck, |deck| {
            self.deck_issues(deck, pool).map_err(value_error)
        })
    }

    /// Copies that can still be added (int32 `[n, cards]`) and whether each
    /// deck can stop (bool `[n]`); an unreachable deck raises naming its row.
    #[pyo3(name = "available", signature = (decks, max_cards=None, *, pools=None))]
    fn py_available<'py>(
        &self,
        py: Python<'py>,
        decks: &Bound<'py, PyAny>,
        max_cards: Option<i64>,
        pools: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let cap = self
            .build_cap(max_cards.map(|cap| usize::try_from(cap).unwrap_or(0)))
            .map_err(value_error)?;
        let offers = limited_rows(self, decks, pools, |deck, pool| {
            self.available_at_cap(deck, cap, pool)
        })?;
        numpy_offers(py, offers)
    }

    /// Whether each main deck passes the Limited rules, with no cap (bool `[n]`).
    #[pyo3(name = "legal", signature = (decks, *, pools=None))]
    fn py_legal(
        &self,
        py: Python<'_>,
        decks: &Bound<'_, PyAny>,
        pools: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let legal = limited_rows(self, decks, pools, |deck, pool| self.legal(deck, pool))?;
        numpy_legality(py, legal)
    }

    fn __repr__(&self) -> String {
        if self.has_set() {
            let cards = self.card_mask().iter().filter(|&&legal| legal).count();
            format!("Limited(cards={cards})")
        } else {
            "Limited()".to_owned()
        }
    }
}

#[pymethods]
impl Constructed {
    #[new]
    #[pyo3(signature = (
        cards, *, min_cards=CONSTRUCTED_MIN_CARDS as i64,
        max_copies=CONSTRUCTED_MAX_COPIES as i64,
        max_sideboard=Some(CONSTRUCTED_MAX_SIDEBOARD as i64),
        unlimited=Vec::new(), include_basics=true
    ))]
    fn py_new(
        #[pyo3(from_py_with = "card_names")] cards: Vec<String>,
        min_cards: i64,
        max_copies: i64,
        max_sideboard: Option<i64>,
        #[pyo3(from_py_with = "unlimited_names")] unlimited: Vec<String>,
        include_basics: bool,
    ) -> PyResult<Self> {
        let max_sideboard = max_sideboard
            .map(usize::try_from)
            .transpose()
            .map_err(|_| value_error("max_sideboard must be non-negative or None"))?;
        Self::new(
            &cards,
            usize::try_from(min_cards).unwrap_or(0),
            u32::try_from(max_copies).unwrap_or(0),
            max_sideboard,
            &unlimited,
            include_basics,
        )
        .map_err(value_error)
    }

    /// Constructed over the supported printings in these set codes.
    #[staticmethod]
    #[pyo3(signature = (
        sets, *, min_cards=CONSTRUCTED_MIN_CARDS as i64,
        max_copies=CONSTRUCTED_MAX_COPIES as i64,
        max_sideboard=Some(CONSTRUCTED_MAX_SIDEBOARD as i64),
        unlimited=Vec::new(), include_basics=true
    ))]
    fn of_sets(
        sets: &Bound<'_, PyAny>,
        min_cards: i64,
        max_copies: i64,
        max_sideboard: Option<i64>,
        #[pyo3(from_py_with = "unlimited_names")] unlimited: Vec<String>,
        include_basics: bool,
    ) -> PyResult<Self> {
        let pack = default_content_pack();
        let cards = format_card_names(
            &set_codes(sets)?,
            include_basics,
            |set| pack.cards_printed_in(set),
            |set| format!("unknown set {set:?}"),
        )
        .map_err(value_error)?;
        Self::py_new(
            cards,
            min_cards,
            max_copies,
            max_sideboard,
            unlimited,
            include_basics,
        )
    }

    #[getter(cards)]
    fn py_cards(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, &self.cards(), &[card_count()])
    }

    #[getter(unlimited)]
    fn py_unlimited(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, &self.unlimited(), &[card_count()])
    }

    #[getter]
    fn basics(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_bools(py, basics(), &[card_count()])
    }

    #[getter(min_cards)]
    fn py_min_cards(&self) -> usize {
        self.min_cards()
    }

    #[getter(max_copies)]
    fn py_max_copies(&self) -> u32 {
        self.max_copies()
    }

    #[getter(max_sideboard)]
    fn py_max_sideboard(&self) -> Option<usize> {
        self.max_sideboard()
    }

    #[staticmethod]
    fn basic_cards() -> Vec<String> {
        basic_lands()
    }

    /// Copies still addable (int32 `[n, cards]`) and whether each deck
    /// can stop (bool `[n]`). An unreachable deck raises with its row.
    #[pyo3(name = "available", signature = (decks, max_cards=None))]
    fn py_available<'py>(
        &self,
        py: Python<'py>,
        decks: &Bound<'py, PyAny>,
        max_cards: Option<i64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let cap = self
            .build_cap(max_cards.map(|cap| usize::try_from(cap).unwrap_or(0)))
            .map_err(value_error)?;
        let decks = count_rows(decks, "decks", true)?;
        numpy_offers(
            py,
            decks.iter().map(|deck| self.available_at_cap(deck, cap)),
        )
    }

    #[pyo3(name = "legal")]
    fn py_legal(&self, py: Python<'_>, decks: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let decks = count_rows(decks, "decks", true)?;
        numpy_legality(py, decks.iter().map(|deck| self.legal(deck)))
    }

    #[pyo3(name = "issues")]
    fn py_issues(&self, deck: &Bound<'_, PyAny>) -> PyResult<Vec<DeckIssue>> {
        format_issues(deck, |deck| Ok(self.issues(deck)))
    }

    fn __repr__(&self) -> String {
        let cards = self.cards().into_iter().filter(|&legal| legal).count();
        let min_cards = self.min_cards();
        let max_copies = self.max_copies();
        let max_sideboard = self
            .max_sideboard()
            .map_or_else(|| "None".to_owned(), |cap| cap.to_string());
        format!("Constructed(cards={cards}, min_cards={min_cards}, max_copies={max_copies}, max_sideboard={max_sideboard})")
    }
}

#[pymethods]
impl LimitedBuild {
    #[pyo3(name = "select")]
    fn py_select(&mut self, card: &str) -> PyResult<()> {
        self.select(card).map_err(value_error)
    }

    /// Each card that can still be selected and its remaining copies.
    #[getter(available)]
    fn py_available(&self) -> BTreeMap<String, usize> {
        self.available_cards()
    }

    #[getter]
    fn can_stop(&self) -> bool {
        self.available().can_stop
    }

    #[getter(deck)]
    fn py_deck(&self) -> BTreeMap<String, usize> {
        self.deck()
    }

    fn __repr__(&self) -> String {
        format!("LimitedBuild(deck={:?})", self.deck())
    }
}

/// Card names per pack for any checked-in collation, complete or not. Internal:
/// the 17Lands validator samples `fin` through the native sampler with it.
#[pyfunction]
fn collation_pack_names(
    set_code: &str,
    arena: bool,
    seed: u64,
    count: usize,
) -> PyResult<Vec<BTreeMap<String, usize>>> {
    pack_names(set_code, arena, seed, count).map_err(value_error)
}

pub fn register(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DeckImportError", py.get_type_bound::<DeckImportError>())?;
    m.add(
        "MAX_DECKLIST_BYTES",
        crate::cards::decklist::MAX_SOURCE_BYTES,
    )?;
    m.add_class::<CardPool>()?;
    // `managym.format` mirrors `src/format/`: rules, not the cards available.
    let format = PyModule::new_bound(py, "format")?;
    format.add_class::<BoosterCollation>()?;
    format.add_class::<Limited>()?;
    format.add_class::<LimitedBuild>()?;
    format.add_class::<Constructed>()?;
    m.add_submodule(&format)?;
    m.add_class::<Deck>()?;
    m.add_class::<KnownDecklist>()?;
    m.add_class::<HiddenSlotClass>()?;
    m.add_class::<DeckIssue>()?;
    m.add_class::<DeckEntry>()?;
    m.add_class::<Decklist>()?;
    m.add_class::<DeckImport>()?;
    m.add("DEVELOPMENT_RULESET", DEVELOPMENT_RULESET)?;
    // `PlayerConfig.world` selection of decks submitted to the world.
    m.add("WORLD_SETUP", crate::world::WORLD_POOL)?;
    m.add_function(wrap_pyfunction!(check_decks, m)?)?;
    m.add_function(wrap_pyfunction!(collation_pack_names, m)?)?;
    m.add_function(wrap_pyfunction!(admit_decklists, m)?)?;
    Ok(())
}

/// A seat's setup: player name and [`Deck`], and whether the deck is submitted
/// to the world (`world == WORLD_SETUP`), so game creation admits it.
/// `decklist`/`sideboard` read the deck's sections under their receipt names.
#[pyclass(name = "PlayerConfig")]
#[derive(Clone)]
pub struct PyPlayerConfig {
    #[pyo3(get, set)]
    pub name: String,
    #[pyo3(get)]
    pub deck: Deck,
    pub submitted: bool,
}

/// `PlayerConfig.world` names only the world; authored content packs are retired.
fn submission(world: Option<&str>) -> PyResult<bool> {
    match world {
        None => Ok(false),
        Some(crate::world::WORLD_POOL) => Ok(true),
        Some(other) => Err(PyValueError::new_err(format!(
            "PlayerConfig.world must be None or {:?}; content pack {other:?} is retired \
             (every match runs on the world's one catalog)",
            crate::world::WORLD_POOL
        ))),
    }
}

#[pymethods]
impl PyPlayerConfig {
    #[new]
    #[pyo3(signature = (name, decklist, sideboard=None, world=None))]
    fn new(
        name: String,
        decklist: BTreeMap<String, usize>,
        sideboard: Option<BTreeMap<String, usize>>,
        world: Option<&str>,
    ) -> PyResult<Self> {
        Ok(Self {
            name,
            deck: Deck::new(decklist, sideboard.unwrap_or_default()),
            submitted: submission(world)?,
        })
    }

    #[getter]
    fn world(&self) -> Option<&'static str> {
        self.submitted.then_some(crate::world::WORLD_POOL)
    }

    #[setter]
    fn set_world(&mut self, world: Option<&str>) -> PyResult<()> {
        self.submitted = submission(world)?;
        Ok(())
    }

    #[getter]
    fn decklist(&self) -> BTreeMap<String, usize> {
        self.deck.main.clone()
    }

    #[getter]
    fn sideboard(&self) -> BTreeMap<String, usize> {
        self.deck.sideboard.clone()
    }
}

impl From<PyPlayerConfig> for PlayerConfig {
    fn from(value: PyPlayerConfig) -> Self {
        PlayerConfig {
            name: value.name,
            deck: value.deck,
            submitted: value.submitted,
        }
    }
}

impl From<PlayerConfig> for PyPlayerConfig {
    fn from(value: PlayerConfig) -> Self {
        PyPlayerConfig {
            name: value.name,
            deck: value.deck,
            submitted: value.submitted,
        }
    }
}
