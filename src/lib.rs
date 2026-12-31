//! Manhwa translation pipeline.
//!
//! The crate is organised as a sequence of independent stages that share the
//! same types, so each one can be replaced on its own:
//!
//! ```text
//! page image
//!   -> detect   (speech-bubble segmentation)
//!   -> ocr      (text + boxes)
//!   -> translate
//!   -> inpaint  (erase the source text)
//!   -> render   (typeset the translation, complex-script aware)
//!   -> page image
//! ```
//!
//! Every stage is a trait (`OcrEngine`, `Translator`, `Inpainter`) or a plain
//! function (`detect::detect`, `render::TextRenderer`), and `pipeline::Pipeline`
//! wires them together for single pages, folders and `.cbz` chapters.

pub mod config;
pub mod detect;
pub mod imageops;
pub mod inpaint;
pub mod net;
pub mod ocr;
pub mod pipeline;
pub mod render;
pub mod translate;
pub mod types;

#[cfg(feature = "android")]
pub mod jni_api;

pub use config::Config;
pub use pipeline::{ChapterReport, PageOutput, PageReport, Pipeline, RunOptions, RunStats};
pub use types::{Lang, Rect};

/// Version of the native library, for embedders that need to check what they
/// linked against. Also gives the cdylib a single exported symbol on platforms
/// where an empty export table makes the linker export everything.
#[no_mangle]
pub extern "C" fn manhwa_translator_version() -> u32 {
    const MAJOR: u32 = 0;
    const MINOR: u32 = 1;
    const PATCH: u32 = 0;
    (MAJOR << 16) | (MINOR << 8) | PATCH
}
