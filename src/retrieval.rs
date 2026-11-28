use std::collections::{HashMap, HashSet};

use crate::phonetics::{
    is_perfect_rhyme, phonetic_score, tail_equal, Lexicon, Pronunciation,
};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PronRef {
    pub word_id: u32,
    pub pron_idx: u16,
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub word: String,
    pub word_id: u32,
    pub query_pron_idx: usize,
    pub candidate_pron_idx: usize,
    pub perfect: bool,
    pub phonetic_score: f32,
}

#[derive(Debug, Clone)]
pub struct RetrievalResult {
    pub normalized_query: String,
    pub query_word_id: u32,
    pub query_pronunciations: Vec<Pronunciation>,
    pub candidates: Vec<Candidate>,
}

/// Hard cap on perfect rhymes kept even when `max_candidates` is small.
///
/// The candidate pool must never silently drop a perfect rhyme: the pool is
/// truncated before the model scores it, so a dropped row can never come back.
const MAX_PERFECT_CANDIDATES: usize = 400;

#[derive(Debug, Clone, Copy)]
pub struct RetrievalConfig {
    pub max_candidates: usize,
    /// Upper bound on entries scanned from one index bucket. Large buckets are
    /// sampled deterministically across their sorted range.
    pub max_scan_per_index: usize,
    pub min_phonetic_score: f32,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            max_candidates: 200,
            max_scan_per_index: 4_000,
            min_phonetic_score: 0.10,
        }
    }
}

/// Indexes over the exported CMUdict. All buckets are sorted by
/// `(word_id, pron_idx)` so sampling and tie-breaking are deterministic.
#[derive(Debug)]
pub struct RhymeIndex {
    exact_tail: HashMap<Vec<String>, Vec<PronRef>>,
    by_vowel: HashMap<String, Vec<PronRef>>,
    by_coda: HashMap<Vec<String>, Vec<PronRef>>,
    by_vowel_coda: HashMap<(String, Vec<String>), Vec<PronRef>>,
    by_last_phone: HashMap<String, Vec<PronRef>>,
}

impl RhymeIndex {
    pub fn build(lexicon: &Lexicon) -> Self {
        let mut exact_tail: HashMap<Vec<String>, Vec<PronRef>> = HashMap::new();
        let mut by_vowel: HashMap<String, Vec<PronRef>> = HashMap::new();
        let mut by_coda: HashMap<Vec<String>, Vec<PronRef>> = HashMap::new();
        let mut by_vowel_coda: HashMap<(String, Vec<String>), Vec<PronRef>> = HashMap::new();
        let mut by_last_phone: HashMap<String, Vec<PronRef>> = HashMap::new();

        for (word_id, _word, variants) in lexicon.iter_words() {
            for (i, p) in variants.iter().enumerate() {
                let r = PronRef {
                    word_id,
                    pron_idx: i as u16,
                };
                exact_tail
                    .entry(p.tail_unstressed.clone())
                    .or_default()
                    .push(r);
                by_vowel
                    .entry(p.stressed_vowel.clone())
                    .or_default()
                    .push(r);
                by_coda.entry(p.coda.clone()).or_default().push(r);
                by_vowel_coda
                    .entry((p.stressed_vowel.clone(), p.coda.clone()))
                    .or_default()
                    .push(r);
                by_last_phone
                    .entry(p.phones.last().cloned().unwrap_or_default())
                    .or_default()
                    .push(r);
            }
        }

        for bucket in exact_tail.values_mut() {
            bucket.sort_unstable();
        }
        for bucket in by_vowel.values_mut() {
            bucket.sort_unstable();
        }
        for bucket in by_coda.values_mut() {
            bucket.sort_unstable();
        }
        for bucket in by_vowel_coda.values_mut() {
            bucket.sort_unstable();
        }
        for bucket in by_last_phone.values_mut() {
            bucket.sort_unstable();
        }

        Self {
            exact_tail,
            by_vowel,
            by_coda,
            by_vowel_coda,
            by_last_phone,
        }
    }

    pub fn retrieve(
        &self,
        lexicon: &Lexicon,
        query: &str,
        config: &RetrievalConfig,
    ) -> Result<RetrievalResult> {
        if config.max_candidates == 0 {
            return Err(Error::InvalidInput(
                "max_candidates must be greater than zero".into(),
            ));
        }

        let lookup = lexicon.lookup(query)?;
        let query_pronunciations = lookup.pronunciations.to_vec();
        let mut best: HashMap<(u32, u16), Candidate> = HashMap::new();

        for (qi, q) in query_pronunciations.iter().enumerate() {
            // Exact tails: these are either deterministic perfect rhymes (both
            // anchors primary) or stress-mismatched exact tails ranked as near.
            if let Some(refs) = self.exact_tail.get(&q.tail_unstressed) {
                for &r in refs {
                    if r.word_id == lookup.word_id {
                        continue;
                    }
                    let c = &lexicon.pronunciations(r.word_id)[r.pron_idx as usize];
                    if is_perfect_rhyme(q, c) {
                        insert_candidate(
                            &mut best,
                            Candidate {
                                word: lexicon.word(r.word_id).to_string(),
                                word_id: r.word_id,
                                query_pron_idx: qi,
                                candidate_pron_idx: r.pron_idx as usize,
                                perfect: true,
                                phonetic_score: 1.0,
                            },
                        );
                    } else if tail_equal(q, c) {
                        insert_candidate(
                            &mut best,
                            Candidate {
                                word: lexicon.word(r.word_id).to_string(),
                                word_id: r.word_id,
                                query_pron_idx: qi,
                                candidate_pron_idx: r.pron_idx as usize,
                                perfect: false,
                                phonetic_score: 1.0,
                            },
                        );
                    }
                }
            }

            // Near candidates from progressively broader indexes.
            let mut seen: HashSet<PronRef> = HashSet::new();
            let broad_limit = config.max_candidates.saturating_mul(8).max(64);

            if let Some(refs) = self
                .by_vowel_coda
                .get(&(q.stressed_vowel.clone(), q.coda.clone()))
            {
                self.scan_bucket(
                    refs,
                    lexicon,
                    lookup.word_id,
                    qi,
                    q,
                    config,
                    &mut seen,
                    &mut best,
                );
            }
            if let Some(refs) = self.by_coda.get(&q.coda) {
                self.scan_bucket(
                    refs,
                    lexicon,
                    lookup.word_id,
                    qi,
                    q,
                    config,
                    &mut seen,
                    &mut best,
                );
            }
            if let Some(last) = q.phones.last() {
                if let Some(refs) = self.by_last_phone.get(last) {
                    self.scan_bucket(
                        refs,
                        lexicon,
                        lookup.word_id,
                        qi,
                        q,
                        config,
                        &mut seen,
                        &mut best,
                    );
                }
            }
            if seen.len() < broad_limit {
                if let Some(refs) = self.by_vowel.get(&q.stressed_vowel) {
                    self.scan_bucket(
                        refs,
                        lexicon,
                        lookup.word_id,
                        qi,
                        q,
                        config,
                        &mut seen,
                        &mut best,
                    );
                }
            }
        }

        let mut candidates: Vec<Candidate> = best.into_values().collect();
        candidates.sort_by(|a, b| {
            b.perfect
                .cmp(&a.perfect)
                .then_with(|| {
                    b.phonetic_score
                        .partial_cmp(&a.phonetic_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.word.cmp(&b.word))
                .then_with(|| a.candidate_pron_idx.cmp(&b.candidate_pron_idx))
        });
        // `sort_by` puts perfect rhymes first, so the perfect set is a prefix.
        // Keep all of it (up to a hard bound) before filling the remainder with
        // near rhymes. Otherwise the cap is applied in alphabetical order among
        // equally-perfect rhymes, which silently drops real answers before the
        // model ever sees them: `moon --top-k 5` lost `toon`/`toone`/`tune`.
        let perfect_count = candidates.iter().take_while(|c| c.perfect).count();
        let budget = config
            .max_candidates
            .max(perfect_count.min(MAX_PERFECT_CANDIDATES));
        candidates.truncate(budget);

        Ok(RetrievalResult {
            normalized_query: lookup.word,
            query_word_id: lookup.word_id,
            query_pronunciations,
            candidates,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_bucket(
        &self,
        refs: &[PronRef],
        lexicon: &Lexicon,
        query_word_id: u32,
        query_pron_idx: usize,
        q: &Pronunciation,
        config: &RetrievalConfig,
        seen: &mut HashSet<PronRef>,
        best: &mut HashMap<(u32, u16), Candidate>,
    ) {
        for r in sample_refs(refs, config.max_scan_per_index) {
            if r.word_id == query_word_id || !seen.insert(r) {
                continue;
            }
            let c = &lexicon.pronunciations(r.word_id)[r.pron_idx as usize];
            let score = phonetic_score(q, c);
            if score < config.min_phonetic_score {
                continue;
            }
            insert_candidate(
                best,
                Candidate {
                    word: lexicon.word(r.word_id).to_string(),
                    word_id: r.word_id,
                    query_pron_idx,
                    candidate_pron_idx: r.pron_idx as usize,
                    perfect: false,
                    phonetic_score: score,
                },
            );
        }
    }
}

fn insert_candidate(best: &mut HashMap<(u32, u16), Candidate>, candidate: Candidate) {
    let key = (candidate.word_id, candidate.candidate_pron_idx as u16);
    match best.get(&key) {
        Some(existing) => {
            let replace = (candidate.perfect && !existing.perfect)
                || (candidate.perfect == existing.perfect
                    && candidate.phonetic_score > existing.phonetic_score);
            if replace {
                best.insert(key, candidate);
            }
        }
        None => {
            best.insert(key, candidate);
        }
    }
}

/// Deterministically sample at most `limit` entries spread across a bucket.
fn sample_refs(bucket: &[PronRef], limit: usize) -> Vec<PronRef> {
    if limit == 0 {
        return Vec::new();
    }
    if bucket.len() <= limit {
        return bucket.to_vec();
    }
    let mut out = Vec::with_capacity(limit);
    let stride = (bucket.len() as f64 / limit as f64).ceil() as usize;
    let mut i = 0usize;
    while i < bucket.len() && out.len() < limit {
        out.push(bucket[i]);
        i += stride;
    }
    out
}
