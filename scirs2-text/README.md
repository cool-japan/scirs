# scirs2-text

[![crates.io](https://img.shields.io/crates/v/scirs2-text.svg)](https://crates.io/crates/scirs2-text)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-text)](https://docs.rs/scirs2-text)
[![Version](https://img.shields.io/badge/version-0.6.8-green)]()
[![Status](https://img.shields.io/badge/status-partial-yellow)]()

Comprehensive natural language processing and text processing library for the SciRS2 scientific computing ecosystem. Provides tokenization, vectorization, word embeddings, NER, part-of-speech tagging, BPE, topic modeling, summarization, question answering, and more — all in pure, safe Rust with parallel processing. It also contains the `TransformerTextEncoder` (multi-head self-attention + sinusoidal positional encoding), `BertClassifier` (frozen-encoder fine-tuning with SGD head), `NeuralNer` (BIO-9 tagging with token-level F1), the Hierarchical Dirichlet Process Chinese Restaurant Franchise Gibbs sampler, the `UniversalSentenceEncoder` with six pooling strategies, and a language-agnostic Unicode tokenizer.

**0.6.8:** the alignment of embeddings uses the right singular vectors. Known issue: `TextFeatureSelector::set_max_features` sets the largest document frequency. See CHANGELOG.md `[0.6.8]`.

## Features

### Tokenization
- **Word tokenizer**: Unicode-aware, configurable punctuation handling
- **Sentence tokenizer**: Rule-based sentence boundary detection
- **Character/grapheme tokenizer**: Unicode grapheme cluster segmentation
- **N-gram tokenizer**: Unigrams through arbitrary n-grams, range support
- **Regex tokenizer**: Pattern-based tokenization and gap tokenization
- **BPE tokenizer** (Byte Pair Encoding): Subword tokenization with vocabulary learning
- **WordPiece tokenizer**: BERT-style subword tokenization

### Text Preprocessing
- Unicode normalization (NFC, NFD, NFKC, NFKD)
- Case folding, accent removal
- HTML/XML stripping, URL and email normalization
- Contraction expansion
- Stopword removal, whitespace normalization
- `TextPreprocessor` pipeline: chain normalizers and cleaners

### Stemming and Lemmatization
- Porter Stemmer (English)
- Snowball Stemmer (English, extensible)
- Lancaster Stemmer
- Rule-based lemmatizer with morphological analysis

### Text Vectorization
- **Count Vectorizer**: Bag-of-words, N-gram support, min/max document frequency filtering
- **TF-IDF Vectorizer**: IDF smoothing, sublinear TF scaling, L1/L2 normalization
- **Binary Vectorizer**: Occurrence-only representation
- **Enhanced vectorizers**: `EnhancedCountVectorizer`, `EnhancedTfidfVectorizer` with max_features, vocabulary pruning
- Sparse matrix representation for memory efficiency

### Word Embeddings
- **Word2Vec** (Skip-gram and CBOW): negative sampling, configurable window size, hierarchical softmax
- **GloVe loading**: Load pre-trained GloVe vectors
- **FastText** (pure Rust): Subword embeddings with character n-gram support
- Embedding similarity: cosine similarity, most-similar-words
- Save/load in binary and text formats

### Sequence Labelling

- Part-of-speech tagging with a lexicon, patterns and Viterbi decoding (`pos_tagging`)
- `NeuralNer` with BIO tags

### Named Entity Recognition (NER)
- Rule-based NER with regex patterns
- Dictionary-based NER with gazetteer support
- Entity types such as person, organization, location, date, time, money, percentage, URL, email

### Advanced NLP
- **Coreference resolution**: mention detection and clustering
- **Discourse analysis**: rhetorical structure theory primitives
- **Event extraction**: event trigger and argument extraction
- **Question answering**: extractive span detection
- **Relation extraction**: subject-verb-object triples from patterns (`SvoRelationExtractor`)
- **Dialog**: intents, slots and a rule-based policy

### Topic Modeling
- **LDA** (Latent Dirichlet Allocation): variational inference and Gibbs sampling, coherence metrics (`topic_coherence`)
- **NMF-based topic modeling**: non-negative matrix factorization topics
- **Hierarchical Dirichlet process**, **correlated** and **dynamic topic models** (`hdp`, `ctm`, `dtm`)

### Text Summarization
- **Extractive**: TextRank, centroid-based, keyword-based extraction
- **Sentence compression and fusion**, ROUGE scores (`abstractive_summary`)

### Sentiment Analysis
- **Lexicon-based**: VADER-style sentiment scoring with basic lexicon
- **Rule-based**: negation handling, intensifiers, modifiers
- **ML-based** adapter: integrate trained classifiers

### Text Classification
- Feature extraction pipeline for classification
- Multinomial Naive Bayes (text-optimized)
- Logistic regression on TF-IDF features
- Dataset handling utilities

### String Metrics and Phonetics
- Levenshtein distance (basic and Damerau-Levenshtein)
- Optimal String Alignment (restricted Damerau-Levenshtein)
- Weighted Levenshtein / Weighted Damerau-Levenshtein (custom operation costs)
- Jaro-Winkler similarity
- Cosine similarity, Jaccard similarity
- **Soundex** phonetic encoding
- **Metaphone** phonetic algorithm
- **NYSIIS** phonetic algorithm

### Language Model Primitives
- N-gram language model with Kneser-Ney smoothing
- Perplexity computation

### Multilingual Support
- Unicode-first throughout
- Language detection via N-gram character models
- Multilingual utilities (`multilingual`)

### Installation

```toml
[dependencies]
scirs2-text = "0.6.8"
```

## Quick Start

### Tokenization and Vectorization

```rust
use scirs2_text::{
    tokenize::{WordTokenizer, NgramTokenizer, Tokenizer},
    vectorize::{TfidfVectorizer, CountVectorizer, Vectorizer},
    stemming::{PorterStemmer, Stemmer},
    preprocess::{BasicNormalizer, BasicTextCleaner, TextNormalizer, TextCleaner},
};

// Normalization
let normalizer = BasicNormalizer::default();
let normalized = normalizer.normalize("Hello, World! THIS is a TEST.")?;

// Word tokenization
let tokenizer = WordTokenizer::new(true);  // lowercase=true
let tokens = tokenizer.tokenize("The quick brown fox jumps")?;

// N-gram tokenization
let bigrams = NgramTokenizer::new(2)?.tokenize("hello world test")?;
let range   = NgramTokenizer::with_range(1, 3)?.tokenize("hello world test")?;

// Stemming
let stemmer = PorterStemmer::new();
let stem    = stemmer.stem("running")?;    // "run"

// TF-IDF vectorization
let documents = vec![
    "The quick brown fox jumps over the lazy dog",
    "A quick brown dog outpaces a quick fox",
    "The lazy dog sleeps all day",
];
let mut tfidf = TfidfVectorizer::new(false, true, Some("l2".to_string()));
let matrix    = tfidf.fit_transform(&documents)?;
```

### BPE Tokenizer

```rust
use scirs2_text::bpe_tokenizer::{bpe_decode, bpe_encode, bpe_tokenize, train_bpe};

let corpus = ["the quick brown fox", "the lazy dog", "quick brown dog"];

// Learn a vocabulary of at most 100 tokens
let vocab = train_bpe(&corpus, 100)?;

println!("{:?}", bpe_tokenize("the quick fox", &vocab)?);
let ids = bpe_encode("the quick fox", &vocab)?;
println!("{}", bpe_decode(&ids, &vocab)?);
```

### Named Entity Recognition

```rust
use scirs2_text::ner::{EntityType, NerConfig, NerExtractor};

let mut extractor = NerExtractor::new(NerConfig::new());
extractor.add_gazetteer_entry("Jane Doe", EntityType::Person);

let text = "Jane Doe visited London on 2024-01-15.";
for entity in extractor.extract(text)? {
    println!("{:?}: {} ({}..{})", entity.entity_type, entity.text, entity.start, entity.end);
}
```

### Topic Modeling (LDA)

```rust
use scirs2_text::topic_modeling::LdaBuilder;
use scirs2_text::vectorize::{CountVectorizer, Vectorizer};

let documents = [
    "cats and dogs are pets",
    "dogs chase cats",
    "stocks and bonds are investments",
    "bonds and stocks fell",
];
let counts = CountVectorizer::new(false).fit_transform(&documents)?;

let mut lda = LdaBuilder::new().ntopics(2).maxiter(50).random_seed(42).build();
let document_topics = lda.fit_transform(&counts)?; // one row per document
println!("{:.2}", document_topics);
println!("{:?}", lda.get_topic_word_distribution().map(|m| m.dim())); // (topics, words)
```

### Sentiment Analysis

```rust
use scirs2_text::sentiment::LexiconSentimentAnalyzer;

let analyzer  = LexiconSentimentAnalyzer::with_basiclexicon();
let result    = analyzer.analyze("I love this library! It's fantastic.")?;

println!("Sentiment: {:?}", result.sentiment);   // Positive
println!("Score: {:.4}", result.score);
```

### Relation Extraction

```rust
use scirs2_text::information_extraction::advanced_ner::SvoRelationExtractor;

let extractor = SvoRelationExtractor::new();
for triple in extractor.extract("Google acquired DeepMind.") {
    println!("({}, {}, {})", triple.subject, triple.predicate, triple.object);
}
```

### Word Embeddings (Word2Vec)

```rust
use scirs2_text::embeddings::{Word2Vec, Word2VecAlgorithm, Word2VecConfig};

let config = Word2VecConfig {
    vector_size: 50,
    window_size: 5,
    min_count: 1,
    algorithm: Word2VecAlgorithm::SkipGram,
    epochs: 15,
    negative_samples: 5,
    ..Default::default()
};

let documents = ["the computer runs a program", "the program runs on the computer"];
let mut model = Word2Vec::with_config(config);
model.train(&documents)?;

for (word, similarity) in model.most_similar("computer", 3)? {
    println!("{}: {:.4}", word, similarity);
}
```

### Advanced String Metrics

```rust
use scirs2_text::string_metrics::{
    DamerauLevenshteinMetric, PhoneticAlgorithm, Soundex, StringMetric,
};
use scirs2_text::weighted_distance::{
    LevenshteinWeights, WeightedLevenshtein, WeightedStringMetric,
};
use std::collections::HashMap;

// Damerau-Levenshtein with transpositions
let d = DamerauLevenshteinMetric::new().distance("kitten", "sitting")?; // 3

// Weighted Levenshtein: insertion 2, deletion 1, substitution 0.5
let weights = LevenshteinWeights::new(2.0, 1.0, 0.5);
let wd = WeightedLevenshtein::with_weights(weights).distance("kitten", "sitting")?; // 3
println!("{d} {wd}");

// Costs of single substitutions: k for s is cheap
let costs = HashMap::from([(('k', 's'), 0.1)]);
let weights = LevenshteinWeights::default().with_substitutioncosts(costs);
println!("{}", WeightedLevenshtein::with_weights(weights).distance("kit", "sit")?); // 0.1

// Phonetic encoding
let soundex = Soundex::new();
println!("{}", soundex.encode("Robert")?); // R163
println!("{}", soundex.sounds_like("Smith", "Smythe")?); // true
```

### Text Statistics and Readability

```rust
use scirs2_text::text_statistics::{TextStatistics, ReadabilityMetrics};

let stats   = TextStatistics::new();
let text    = "The quick brown fox jumps over the lazy dog. A simple sentence.";
let metrics = stats.get_all_metrics(text)?;

println!("Flesch Reading Ease: {:.2}",          metrics.flesch_reading_ease);
println!("Flesch-Kincaid Grade: {:.2}",         metrics.flesch_kincaid_grade_level);
println!("Gunning Fog Index: {:.2}",            metrics.gunning_fog);
println!("Lexical Diversity: {:.4}",            metrics.lexical_diversity);
println!("Word count: {}",                      metrics.text_statistics.word_count);
println!("Avg sentence length: {:.2}",          metrics.text_statistics.avg_sentence_length);
```

## Module Map

| Module | Contents |
|--------|----------|
| `tokenize` | Word, sentence, char, n-gram, regex tokenizers |
| `bpe_tokenizer` | Byte Pair Encoding tokenizer with vocabulary learning |
| `preprocess` | Normalizers, cleaners, preprocessing pipeline |
| `stemming` | Porter, Snowball, Lancaster stemmers; lemmatizer |
| `vectorize` | Count, TF-IDF, binary vectorizers |
| `enhanced_vectorize` | Enhanced vectorizers with n-gram and filtering |
| `embeddings` | Word2Vec (Skip-gram/CBOW), GloVe loader, FastText |
| `ner` | Named entity recognition (patterns, gazetteer) |
| `pos_tagging` | Part-of-speech tagging |
| `sentiment` | Lexicon-based and rule-based sentiment analysis |
| `topic_model`, `topic_modeling`, `hdp`, `ctm`, `dtm` | LDA, NMF, hierarchical, correlated and dynamic topic models |
| `text_classification` | Feature extraction, Naive Bayes, evaluation |
| `string_metrics` | Levenshtein, Damerau-Levenshtein, Jaro-Winkler, phonetics |
| `weighted_distance` | Weighted edit distances with custom operation costs |
| `text_statistics` | Readability metrics (Flesch, Gunning Fog, SMOG, etc.) |
| `information_extraction` | Entities, relations, key phrases |
| `coreference` | Mention detection and coreference clustering |
| `discourse` | Discourse analysis and RST primitives |
| `event_extraction` | Event trigger and argument extraction |
| `question_answering` | Extractive QA |
| `abstractive_summary` | Sentence compression and fusion |
| `dialog` | Intents, slots, policy |
| `multilingual`, `language_detection` | Multilingual utilities and language detection |
| `language_models` | N-gram language models, perplexity |
| `simd_ops` | SIMD-accelerated string operations |
| `parallel` | Parallel corpus processing utilities |

## Performance

- Tokenization: ~1M tokens/second (parallel mode)
- TF-IDF vectorization: ~10K documents/second
- String similarity: ~100K comparisons/second
- Topic modeling: scales to 100K+ documents
- Zero-copy sparse matrix output from vectorizers
- Memory-mapped corpus support for corpora larger than RAM

## Testing

See `TODO.md` for the known limits of this crate.

## Dependencies

- `scirs2-core` — RNG, parallel utilities, SIMD primitives
- `regex` — Regular expression matching
- `unicode-segmentation` — Unicode grapheme cluster segmentation
- `unicode-normalization` — Unicode normalization forms (NFC/NFD/NFKC/NFKD)

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.

## Authors

COOLJAPAN OU (Team KitaSan)
