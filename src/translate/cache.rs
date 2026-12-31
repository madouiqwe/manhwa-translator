//! Local translation cache.
//!
//! The same line, in the same languages, with the same style prompt and
//! glossary, is never sent to the provider twice — repeated lines inside a
//! chapter ("What?!", names shouted across pages) and re-runs of a chapter
//! stop costing requests and API credits.
//!
//! Safety properties:
//! * keys are SHA-256 hashes of (backend identity, languages, style,
//!   glossary, normalised source text); the file stores only the hash and
//!   the translation, never the source text, the endpoint or any API key;
//! * the file is written atomically (temp file + rename) with owner-only
//!   permissions on Unix, and merged with whatever another process wrote
//!   in the meantime instead of clobbering it;
//! * a corrupt or oversized cache file is reported with a warning and left
//!   untouched — caching continues in memory for the run;
//! * entries are capped (`cache_max_entries`), oldest pruned first.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::types::Lang;

/// Refuse to load a cache file bigger than this (corrupt or hostile).
const MAX_CACHE_FILE_BYTES: u64 = 32 * 1024 * 1024;
const CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Entry {
    text: String,
    /// Unix seconds of the last write, for oldest-first pruning.
    updated: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct CacheFile {
    version: u32,
    entries: BTreeMap<String, Entry>,
}

pub struct TranslationCache {
    enabled: bool,
    path: Option<PathBuf>,
    max_entries: usize,
    entries: BTreeMap<String, Entry>,
    loaded: bool,
    /// The on-disk file was unusable; keep caching in memory only and do
    /// not overwrite whatever is there.
    file_disabled: bool,
    warned: bool,
}

impl TranslationCache {
    pub fn new(enabled: bool, path: Option<PathBuf>, max_entries: usize) -> Self {
        Self {
            enabled,
            path: if enabled { path } else { None },
            max_entries: max_entries.max(1),
            entries: BTreeMap::new(),
            loaded: false,
            file_disabled: false,
            warned: false,
        }
    }

    pub fn get(&mut self, key: &str, warnings: &mut Vec<String>) -> Option<String> {
        if !self.enabled {
            return None;
        }
        self.ensure_loaded(warnings);
        self.entries.get(key).map(|e| e.text.clone())
    }

    /// Insert fresh translations and persist them (best effort: a cache
    /// that cannot be written warns once and keeps working in memory).
    pub fn put_many(
        &mut self,
        pairs: impl IntoIterator<Item = (String, String)>,
        warnings: &mut Vec<String>,
    ) {
        if !self.enabled {
            return;
        }
        self.ensure_loaded(warnings);
        let now = now_unix();
        let mut changed = false;
        for (key, text) in pairs {
            if text.trim().is_empty() {
                continue; // never cache an empty/failed translation
            }
            self.entries.insert(key, Entry { text, updated: now });
            changed = true;
        }
        if changed {
            self.prune();
            self.save(warnings);
        }
    }

    fn ensure_loaded(&mut self, warnings: &mut Vec<String>) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        let Some(path) = self.path.clone() else {
            return;
        };
        match load_file(&path) {
            Ok(Some(entries)) => self.entries = entries,
            Ok(None) => {} // first run: no file yet
            Err(error) => {
                self.file_disabled = true;
                self.warn(
                    warnings,
                    format!(
                        "translation cache {} is unusable ({error}); \
                         caching in memory only, file left untouched",
                        path.display()
                    ),
                );
            }
        }
        self.prune();
    }

    fn save(&mut self, warnings: &mut Vec<String>) {
        if self.file_disabled {
            return;
        }
        let Some(path) = self.path.clone() else {
            return;
        };
        // Merge with whatever is on disk now so a parallel run's entries
        // are not lost; ours win on conflict.
        if let Ok(Some(on_disk)) = load_file(&path) {
            for (key, entry) in on_disk {
                self.entries.entry(key).or_insert(entry);
            }
            self.prune();
        }
        if let Err(error) = write_file_atomic(&path, &self.entries) {
            self.file_disabled = true;
            self.warn(
                warnings,
                format!(
                    "cannot write translation cache {} ({error}); \
                     caching in memory only for this run",
                    path.display()
                ),
            );
        }
    }

    fn prune(&mut self) {
        while self.entries.len() > self.max_entries {
            let oldest = self
                .entries
                .iter()
                .min_by(|a, b| a.1.updated.cmp(&b.1.updated).then_with(|| a.0.cmp(b.0)))
                .map(|(key, _)| key.clone());
            match oldest {
                Some(key) => {
                    self.entries.remove(&key);
                }
                None => break,
            }
        }
    }

    fn warn(&mut self, warnings: &mut Vec<String>, message: String) {
        if !self.warned {
            self.warned = true;
            warnings.push(message);
        }
    }
}

fn load_file(path: &Path) -> Result<Option<BTreeMap<String, Entry>>, String> {
    let metadata = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    if metadata.len() > MAX_CACHE_FILE_BYTES {
        return Err(format!("file is {} bytes, over the safety cap", metadata.len()));
    }
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let file: CacheFile =
        serde_json::from_slice(&raw).map_err(|e| format!("invalid cache JSON: {e}"))?;
    if file.version != CACHE_VERSION {
        return Err(format!("unsupported cache version {}", file.version));
    }
    Ok(Some(file.entries))
}

fn write_file_atomic(path: &Path, entries: &BTreeMap<String, Entry>) -> Result<(), String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "translations.json".to_string());
    let temp = path.with_file_name(format!(
        ".{file_name}.tmp-{}-{unique}",
        std::process::id()
    ));

    let payload = serde_json::to_vec(&CacheFile {
        version: CACHE_VERSION,
        entries: entries.clone(),
    })
    .map_err(|e| e.to_string())?;

    let write = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Translations are the user's reading material; owner-only.
            let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        file.write_all(&payload)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp, path)
    })();
    if let Err(e) = write {
        let _ = std::fs::remove_file(&temp);
        return Err(e.to_string());
    }
    Ok(())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Where the cache file lives when the config does not name one.
/// `None` means memory-only (no home/cache dir could be determined,
/// e.g. inside an Android process without a writable HOME).
pub fn default_cache_path(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = configured {
        return Some(path.to_path_buf());
    }
    if let Some(path) = std::env::var_os("MANHWA_CACHE_PATH").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".cache"))
        })?;
    Some(base.join("manhwa-translator").join("translations-v1.json"))
}

/// Cache key for one segment. Everything that can change the output is in
/// the hashed material — backend identity (name + model/endpoint variant,
/// passed in `identity`), languages, style prompt, glossary and the
/// whitespace-normalised source text — and nothing readable is stored.
pub fn translation_cache_key(
    identity: &str,
    source: Lang,
    target: Lang,
    style_prompt: Option<&str>,
    glossary: &BTreeMap<String, String>,
    text: &str,
) -> String {
    let mut material = String::with_capacity(text.len() + 128);
    material.push_str("manhwa-translation-cache-v1\0");
    material.push_str(identity);
    material.push('\0');
    material.push_str(source.iso());
    material.push('\0');
    material.push_str(target.iso());
    material.push('\0');
    material.push_str(style_prompt.unwrap_or(""));
    material.push('\0');
    for (source_term, target_term) in glossary {
        material.push_str(source_term);
        material.push('=');
        material.push_str(target_term);
        material.push('\0');
    }
    material.push('\0');
    // Whitespace differences from OCR line joins must not bust the cache.
    material.push_str(&text.split_whitespace().collect::<Vec<_>>().join(" "));
    sha256_hex(material.as_bytes())
}

/// Minimal SHA-256 (FIPS 180-4); avoids a new dependency for one hash.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(value);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache_path(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "manhwa-cache-test-{label}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("translations.json")
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn key_depends_on_text_language_style_and_glossary() {
        let glossary = BTreeMap::new();
        let base = translation_cache_key("google", Lang::En, Lang::Ar, None, &glossary, "What?!");
        // Whitespace-only differences hit the same entry.
        assert_eq!(
            base,
            translation_cache_key("google", Lang::En, Lang::Ar, None, &glossary, "  What?! \n")
        );
        for other in [
            translation_cache_key("google", Lang::En, Lang::Ar, None, &glossary, "Why?!"),
            translation_cache_key("deepl", Lang::En, Lang::Ar, None, &glossary, "What?!"),
            translation_cache_key("google", Lang::Ko, Lang::Ar, None, &glossary, "What?!"),
            translation_cache_key("google", Lang::En, Lang::Es, None, &glossary, "What?!"),
            translation_cache_key(
                "google",
                Lang::En,
                Lang::Ar,
                Some("دارجة خفيفة"),
                &glossary,
                "What?!",
            ),
        ] {
            assert_ne!(base, other);
        }
        let mut with_name = BTreeMap::new();
        with_name.insert("Rowoon".to_string(), "راوون".to_string());
        assert_ne!(
            base,
            translation_cache_key("google", Lang::En, Lang::Ar, None, &with_name, "What?!")
        );
    }

    #[test]
    fn cache_survives_across_instances_without_storing_source_or_secrets() {
        let path = temp_cache_path("roundtrip");
        let key = translation_cache_key(
            "openai:model-x",
            Lang::En,
            Lang::Ar,
            None,
            &BTreeMap::new(),
            "Rowoon is here",
        );
        let mut warnings = Vec::new();
        let mut cache = TranslationCache::new(true, Some(path.clone()), 100);
        assert_eq!(cache.get(&key, &mut warnings), None);
        cache.put_many([(key.clone(), "راوون هنا".to_string())], &mut warnings);
        assert!(warnings.is_empty(), "{warnings:?}");

        // A fresh instance (next run / next page on Android) hits the file.
        let mut reopened = TranslationCache::new(true, Some(path.clone()), 100);
        assert_eq!(reopened.get(&key, &mut warnings).as_deref(), Some("راوون هنا"));

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("Rowoon is here"), "source text must not be stored");
        assert!(!raw.contains("model-x"), "backend identity must not be stored");
        assert!(raw.contains("راوون هنا"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn corrupt_cache_warns_and_is_left_untouched() {
        let path = temp_cache_path("corrupt");
        std::fs::write(&path, b"not json at all").unwrap();
        let mut warnings = Vec::new();
        let mut cache = TranslationCache::new(true, Some(path.clone()), 100);
        assert_eq!(cache.get("any", &mut warnings), None);
        cache.put_many([("k".to_string(), "ترجمة".to_string())], &mut warnings);
        // Memory caching still works…
        assert_eq!(cache.get("k", &mut warnings).as_deref(), Some("ترجمة"));
        // …the corrupt file was not overwritten, and we warned exactly once.
        assert_eq!(std::fs::read(&path).unwrap(), b"not json at all");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn cache_prunes_oldest_and_skips_empty_and_disabled() {
        let path = temp_cache_path("prune");
        let mut warnings = Vec::new();
        // Memory-only here: with a file, save-time merging would (rightly)
        // resurrect entries another process still holds.
        let mut cache = TranslationCache::new(true, None, 2);
        cache.put_many(
            [
                ("a".to_string(), "أ".to_string()),
                ("b".to_string(), "ب".to_string()),
                ("empty".to_string(), "  ".to_string()),
            ],
            &mut warnings,
        );
        // Force distinct ages, then overflow the cap.
        cache.entries.get_mut("a").unwrap().updated = 1;
        cache.entries.get_mut("b").unwrap().updated = 2;
        cache.put_many([("c".to_string(), "ج".to_string())], &mut warnings);
        assert_eq!(cache.get("a", &mut warnings), None, "oldest pruned");
        assert_eq!(cache.get("empty", &mut warnings), None, "empty never cached");
        assert!(cache.get("c", &mut warnings).is_some());

        let mut disabled = TranslationCache::new(false, Some(path.clone()), 10);
        disabled.put_many([("x".to_string(), "س".to_string())], &mut warnings);
        assert_eq!(disabled.get("x", &mut warnings), None);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
