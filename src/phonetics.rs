use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::io_util::read_json;
use crate::tokenizer::Vocabulary;
use crate::{Error, Result};

/// One CMUdict pronunciation with the derived rhyme fields exported by the
/// training pipeline.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Pronunciation {
    pub phones: Vec<String>,
    pub syllables: usize,
    pub anchor_idx: usize,
    pub tail_stressed: Vec<String>,
    pub tail_unstressed: Vec<String>,
    pub stressed_vowel: String,
    pub coda: Vec<String>,
}

impl Pronunciation {
    pub fn anchor_phone(&self) -> Option<&str> {
        self.phones.get(self.anchor_idx).map(String::as_str)
    }

    pub fn anchor_stress(&self) -> Option<char> {
        self.anchor_phone().and_then(stress_digit)
    }

    pub fn tail_string(&self) -> String {
        self.tail_unstressed.join(" ")
    }

    pub fn phones_string(&self) -> String {
        self.phones.join(" ")
    }
}

#[derive(Debug, Clone)]
pub struct WordLookup<'a> {
    pub word: String,
    pub word_id: u32,
    pub pronunciations: &'a [Pronunciation],
}

/// In-memory CMUdict lexicon.
///
/// Words are stored in sorted order so retrieval and output ordering are
/// deterministic across runs. Pronunciation variants are preserved.
#[derive(Debug)]
pub struct Lexicon {
    words: Vec<String>,
    prons: Vec<Vec<Pronunciation>>,
    word_to_id: HashMap<String, u32>,
    pronunciation_count: usize,
}

impl Lexicon {
    pub fn load(path: &Path) -> Result<Self> {
        let raw: HashMap<String, Vec<Pronunciation>> = read_json(path)?;
        let mut entries: Vec<(String, Vec<Pronunciation>)> = raw.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut words = Vec::with_capacity(entries.len());
        let mut prons = Vec::with_capacity(entries.len());
        let mut word_to_id = HashMap::with_capacity(entries.len());
        let mut pronunciation_count = 0usize;

        for (word, variants) in entries {
            if word.is_empty() {
                return Err(Error::Lexicon("empty word key in cmudict.json".into()));
            }
            if variants.is_empty() {
                return Err(Error::Lexicon(format!(
                    "word '{word}' has no pronunciations"
                )));
            }
            for (i, p) in variants.iter().enumerate() {
                validate_pronunciation(&word, i, p)?;
            }
            pronunciation_count += variants.len();
            let id = words.len() as u32;
            word_to_id.insert(word.clone(), id);
            words.push(word);
            prons.push(variants);
        }

        Ok(Self {
            words,
            prons,
            word_to_id,
            pronunciation_count,
        })
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn pronunciation_count(&self) -> usize {
        self.pronunciation_count
    }

    pub fn word(&self, word_id: u32) -> &str {
        &self.words[word_id as usize]
    }

    pub fn pronunciations(&self, word_id: u32) -> &[Pronunciation] {
        &self.prons[word_id as usize]
    }

    pub fn iter_words(&self) -> impl Iterator<Item = (u32, &str, &[Pronunciation])> {
        self.words
            .iter()
            .enumerate()
            .map(move |(i, w)| (i as u32, w.as_str(), self.prons[i].as_slice()))
    }

    /// Normalize user input: trim and lowercase. CMUdict keys are lowercase.
    pub fn normalize_word(word: &str) -> String {
        word.trim().to_lowercase()
    }

    /// Look up a word, trying a few conservative spelling normalizations.
    pub fn lookup(&self, word: &str) -> Result<WordLookup<'_>> {
        let normalized = Self::normalize_word(word);
        if normalized.is_empty() {
            return Err(Error::InvalidInput("word must not be empty".into()));
        }

        let mut candidates = Vec::new();
        candidates.push(normalized.clone());

        let stripped = normalized.trim_matches(|c: char| {
            c.is_ascii_punctuation() && c != '\'' && c != '-'
        });
        if stripped != normalized && !stripped.is_empty() {
            candidates.push(stripped.to_string());
        }

        let base_candidates = candidates.clone();
        for cand in &base_candidates {
            if let Some(rest) = cand.strip_suffix("'s") {
                if !rest.is_empty() {
                    candidates.push(rest.to_string());
                }
            }
            if let Some(rest) = cand.strip_suffix('\'') {
                if !rest.is_empty() {
                    candidates.push(rest.to_string());
                }
            }
        }

        for cand in candidates {
            if let Some(&word_id) = self.word_to_id.get(&cand) {
                return Ok(WordLookup {
                    word: cand,
                    word_id,
                    pronunciations: self.pronunciations(word_id),
                });
            }
        }

        Err(Error::Lexicon(format!(
            "word '{word}' was not found in cmudict.json"
        )))
    }

    pub fn validate_against_vocab(&self, vocab: &Vocabulary) -> Result<()> {
        for (word_id, word, variants) in self.iter_words() {
            for (i, p) in variants.iter().enumerate() {
                for phone in &p.phones {
                    if !vocab.contains(phone) {
                        return Err(Error::Lexicon(format!(
                            "word '{word}' pronunciation {i} uses phone '{phone}' \
                             (word_id {word_id}) that is absent from vocab.json"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn validate_pronunciation(word: &str, index: usize, p: &Pronunciation) -> Result<()> {
    let ctx = format!("word '{word}' pronunciation {index}");
    if p.phones.is_empty() {
        return Err(Error::Lexicon(format!("{ctx} has no phones")));
    }
    if p.anchor_idx >= p.phones.len() {
        return Err(Error::Lexicon(format!(
            "{ctx}: anchor_idx {} is outside {} phones",
            p.anchor_idx,
            p.phones.len()
        )));
    }
    if p.syllables == 0 {
        return Err(Error::Lexicon(format!("{ctx} has zero syllables")));
    }

    let expected_tail = &p.phones[p.anchor_idx..];
    if p.tail_stressed != expected_tail {
        return Err(Error::Lexicon(format!(
            "{ctx}: tail_stressed does not equal phones[anchor_idx..]"
        )));
    }

    let expected_unstressed: Vec<String> = p
        .tail_stressed
        .iter()
        .map(|phone| strip_stress(phone).to_string())
        .collect();
    if p.tail_unstressed != expected_unstressed {
        return Err(Error::Lexicon(format!(
            "{ctx}: tail_unstressed is not the stress-stripped tail"
        )));
    }

    let expected_vowel = strip_stress(&p.tail_stressed[0]);
    if p.stressed_vowel != expected_vowel {
        return Err(Error::Lexicon(format!(
            "{ctx}: stressed_vowel '{}' does not match anchor phone '{}'",
            p.stressed_vowel, p.tail_stressed[0]
        )));
    }
    if !is_vowel_base(&p.stressed_vowel) {
        // A handful of CMUdict entries (e.g. "shh") have no vowel at all and
        // use phone 0 as an anchor. They are valid lexicon entries but cannot
        // form a normal rhyme tail.
        if p.phones.iter().any(|phone| is_vowel_base(strip_stress(phone))) {
            return Err(Error::Lexicon(format!(
                "{ctx}: stressed_vowel '{}' is not a vowel base",
                p.stressed_vowel
            )));
        }
    }

    let expected_coda: Vec<String> = p
        .tail_stressed
        .iter()
        .skip(1)
        .map(|phone| strip_stress(phone).to_string())
        .collect();
    if p.coda != expected_coda {
        return Err(Error::Lexicon(format!(
            "{ctx}: coda is not the stress-stripped phones after the anchor"
        )));
    }

    Ok(())
}

/// Remove the CMUdict stress digit from a phone symbol.
pub fn strip_stress(phone: &str) -> &str {
    match phone.as_bytes().last() {
        Some(b'0' | b'1' | b'2') => &phone[..phone.len() - 1],
        _ => phone,
    }
}

pub fn stress_digit(phone: &str) -> Option<char> {
    match phone.as_bytes().last() {
        Some(b'0') => Some('0'),
        Some(b'1') => Some('1'),
        Some(b'2') => Some('2'),
        _ => None,
    }
}

pub fn is_vowel_base(base: &str) -> bool {
    matches!(
        base,
        "AA" | "AE" | "AH" | "AO" | "AW" | "AY" | "EH" | "ER" | "EY" | "IH" | "IY" | "OW"
            | "OY" | "UH" | "UW"
    )
}

/// Length of the longest common suffix of two phone slices.
pub fn longest_common_suffix(a: &[String], b: &[String]) -> usize {
    let mut n = 0;
    while n < a.len() && n < b.len() && a[a.len() - 1 - n] == b[b.len() - 1 - n] {
        n += 1;
    }
    n
}

fn suffix_similarity(a: &[String], b: &[String]) -> f32 {
    let max_len = a.len().max(b.len());
    if max_len == 0 {
        return 1.0;
    }
    longest_common_suffix(a, b) as f32 / max_len as f32
}

/// Phonetic similarity in [0, 1], used only for near-rhyme candidate ranking.
///
/// It combines: shared tail suffix, stressed-vowel match, coda match, final
/// phone match, with a small penalty for syllable-count differences.
pub fn phonetic_score(q: &Pronunciation, c: &Pronunciation) -> f32 {
    let suffix = suffix_similarity(&q.tail_unstressed, &c.tail_unstressed);
    let vowel = if q.stressed_vowel == c.stressed_vowel {
        1.0
    } else {
        0.0
    };
    let coda = if q.coda == c.coda {
        1.0
    } else {
        suffix_similarity(&q.coda, &c.coda)
    };
    let last_phone = if q.phones.last() == c.phones.last() {
        1.0
    } else {
        0.0
    };
    let syl_diff = (q.syllables as i32 - c.syllables as i32).unsigned_abs() as f32;
    let score = 0.55 * suffix + 0.25 * vowel + 0.15 * coda + 0.05 * last_phone
        - 0.03 * syl_diff;
    score.clamp(0.0, 1.0)
}

/// A deterministic perfect rhyme requires primary stress on both anchor
/// syllables and identical stress-stripped tails from the anchor onward.
pub fn is_perfect_rhyme(q: &Pronunciation, c: &Pronunciation) -> bool {
    q.anchor_stress() == Some('1')
        && c.anchor_stress() == Some('1')
        && q.tail_unstressed == c.tail_unstressed
        && q.stressed_vowel == c.stressed_vowel
}

pub fn tail_equal(q: &Pronunciation, c: &Pronunciation) -> bool {
    q.tail_unstressed == c.tail_unstressed
}
