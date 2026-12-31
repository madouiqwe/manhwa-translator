//! `manhwa` - command line front end for the translation pipeline.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use manhwa_translator::config::InpaintMode;
use manhwa_translator::detect;
use manhwa_translator::imageops;
use manhwa_translator::render;
use manhwa_translator::{Config, Pipeline, RunOptions};

#[derive(Parser)]
#[command(
    name = "manhwa",
    version,
    about = "Translate manhwa pages: detect bubbles, OCR, translate, clean, typeset"
)]
struct Cli {
    #[command(subcommand)]
    command: CliCommand,
}

#[derive(Subcommand)]
enum CliCommand {
    /// Translate a page, a folder of pages, or a .cbz chapter.
    Translate(TranslateArgs),
    /// Detect bubbles only, dump them as JSON (debug aid).
    Detect(DetectArgs),
    /// Check fonts, OCR, translator credentials and network access.
    Doctor(DoctorArgs),
}

#[derive(Args)]
struct TranslateArgs {
    /// Image, folder of images, or .cbz/.zip archive.
    input: PathBuf,
    /// Output file or folder (default: <input>-translated).
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// TOML config file.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Target language, e.g. ar, en, es.
    #[arg(long, value_name = "LANG")]
    target: Option<String>,
    /// Source language, e.g. ko, ja, zh, en, auto.
    #[arg(long, value_name = "LANG")]
    source: Option<String>,
    /// OCR backend: none | tesseract | http.
    #[arg(long, value_name = "BACKEND")]
    ocr: Option<String>,
    /// Translator: none | google | deepl | libre | openai.
    #[arg(long, value_name = "BACKEND")]
    translator: Option<String>,
    /// Inpainting: none | fill | http.
    #[arg(long, value_name = "MODE")]
    inpaint: Option<String>,
    /// TTF/OTF that covers the target script.
    #[arg(long)]
    font: Option<PathBuf>,
    /// Fixed font size in px (default: auto-fit per bubble).
    #[arg(long)]
    font_size: Option<f32>,
    /// Outline width in px around the text (0 disables it).
    #[arg(long)]
    stroke: Option<u32>,
    /// Text colour, e.g. "#111111".
    #[arg(long)]
    text_color: Option<String>,
    /// Upper-case the translation.
    #[arg(long)]
    uppercase: bool,
    /// Print translations without writing images.
    #[arg(long)]
    dry_run: bool,
    /// Write a JSON report and a mask overlay per page.
    #[arg(long)]
    debug: bool,
    /// Parallel workers for folders.
    #[arg(long, default_value_t = 1, value_name = "N")]
    jobs: usize,
    /// Skip pages that already exist in the output folder.
    #[arg(long)]
    skip_existing: bool,
    /// Do not resume an interrupted chapter (default: resume, reusing
    /// pages already finished and checkpointed).
    #[arg(long)]
    no_resume: bool,
    /// Write the chapter report (translated/skipped/warnings per page)
    /// as JSON to this file.
    #[arg(long, value_name = "FILE")]
    report: Option<PathBuf>,
    /// Glossary file, one `source = target` per line.
    #[arg(long, value_name = "FILE")]
    glossary: Option<PathBuf>,
    /// Do not send the page dialogue as context (OpenAI backend).
    #[arg(long)]
    no_context: bool,
    /// Do not use the local translation cache.
    #[arg(long)]
    no_cache: bool,
    /// Translation cache file (default: under the user cache directory).
    #[arg(long, value_name = "FILE")]
    cache_file: Option<PathBuf>,
    /// Preview only this page (1-based) of the chapter: writes a single
    /// preview image and never the final archive/folder output.
    #[arg(long, value_name = "PAGE")]
    preview: Option<usize>,
    /// Do not detect coloured/gradient bubbles (bright paper only).
    #[arg(long)]
    no_colored_bubbles: bool,
    /// Do not contrast-stretch/sharpen the OCR working copy.
    #[arg(long)]
    no_ocr_enhance: bool,
}

#[derive(Args)]
struct DetectArgs {
    input: PathBuf,
    /// Write the bubble mask overlay to this path.
    #[arg(short, long)]
    out: Option<PathBuf>,
    #[arg(short, long)]
    config: Option<PathBuf>,
}

#[derive(Args)]
struct DoctorArgs {
    #[arg(short, long)]
    config: Option<PathBuf>,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    match Cli::parse().command {
        CliCommand::Translate(args) => run_translate(args),
        CliCommand::Detect(args) => run_detect(args),
        CliCommand::Doctor(args) => run_doctor(args),
    }
}

fn run_translate(args: TranslateArgs) -> Result<()> {
    let cfg = build_config(&args)?;
    if !args.input.exists() {
        bail!("input does not exist: {}", args.input.display());
    }
    let out = args.out.clone().unwrap_or_else(|| default_output(&args.input));
    let pipeline = Pipeline::new(cfg)?;

    let options = RunOptions {
        dry_run: args.dry_run,
        debug: args.debug,
        jobs: args.jobs.max(1),
        skip_existing: args.skip_existing,
        resume: !args.no_resume,
        preview_page: args.preview,
    };
    let stats = pipeline.run(&args.input, &out, &options)?;

    for line in stats.summary_lines() {
        println!("{line}");
    }
    if args.preview.is_some() {
        println!("preview only: chapter output not written (see warning above)");
    } else {
        println!("output={}", out.display());
    }
    if let Some(report_path) = &args.report {
        let text = serde_json::to_string_pretty(&stats.chapter_report())?;
        std::fs::write(report_path, text)
            .with_context(|| format!("cannot write report {}", report_path.display()))?;
        println!("report={}", report_path.display());
    }
    for error in &stats.errors {
        println!("  error: {error}");
    }
    // A run where pages failed must not exit 0: scripts and CI read the
    // exit code, not the summary line.
    if !stats.errors.is_empty() {
        bail!(
            "{} page(s) failed; see errors above",
            stats.errors.len()
        );
    }
    Ok(())
}

fn run_detect(args: DetectArgs) -> Result<()> {
    let cfg = match &args.config {
        Some(path) => Config::load(path)?,
        None => Config::default(),
    };
    cfg.validate()?;
    let bytes = std::fs::read(&args.input)
        .with_context(|| format!("cannot read {}", args.input.display()))?;
    let img = imageops::decode_rgba_limited(&bytes)
        .with_context(|| format!("cannot decode {}", args.input.display()))?;
    let detection = detect::detect(&img, &cfg.detect);

    let report = serde_json::json!({
        "width": detection.width,
        "height": detection.height,
        "bubbles": detection.bubbles.iter().map(|b| serde_json::json!({
            "id": b.id,
            "rect": [b.rect.x, b.rect.y, b.rect.w, b.rect.h],
            "area": b.area,
        })).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);

    if let Some(path) = args.out {
        let labels: Vec<u32> = detection.bubbles.iter().map(|b| b.label).collect();
        let overlay = imageops::highlight_labels(&img, &detection.labels, &labels);
        overlay
            .save(&path)
            .with_context(|| format!("cannot write {}", path.display()))?;
        println!("mask written to {}", path.display());
    }
    Ok(())
}

fn run_doctor(args: DoctorArgs) -> Result<()> {
    let cfg = match &args.config {
        Some(path) => Config::load(path)?,
        None => Config::default(),
    };
    println!("manhwa-translator {}", env!("CARGO_PKG_VERSION"));
    println!("target language : {}", cfg.target_lang.name());

    let mut problems: Vec<String> = Vec::new();
    match render::resolve_font_for(cfg.render.font.as_deref(), cfg.target_lang) {
        Ok(choice) => {
            println!(
                "font            : ok  {} (Arabic coverage {:.0}%)",
                choice.path.display(),
                render::arabic_coverage(&choice.path) * 100.0
            );
            if let Some(warning) = choice.warning {
                println!("                  warning: {warning}");
            }
        }
        Err(e) => {
            println!("font            : MISSING  {e}");
            problems.push("font missing".to_string());
        }
    }

    match cfg.ocr.backend {
        manhwa_translator::config::OcrBackend::Tesseract => {
            match Command::new(&cfg.ocr.tesseract_bin).arg("--version").output() {
                Ok(out) if out.status.success() => {
                    let first = String::from_utf8_lossy(&out.stdout);
                    let line = first.lines().next().unwrap_or("?").to_string();
                    println!("tesseract       : ok  {line}");
                }
                _ => {
                    println!(
                        "tesseract       : MISSING (install it or use --ocr http|none)"
                    );
                    problems.push("tesseract missing".to_string());
                }
            }
        }
        other => println!("ocr backend     : {other:?}"),
    }

    println!("translator      : {:?}", cfg.translate.backend);
    for (name, value) in [
        ("DEEPL_API_KEY", std::env::var("DEEPL_API_KEY").ok()),
        ("OPENAI_API_KEY", std::env::var("OPENAI_API_KEY").ok()),
        ("LIBRE_ENDPOINT", std::env::var("LIBRE_ENDPOINT").ok()),
    ] {
        println!(
            "env {:<14}: {}",
            name,
            if value.is_some() { "set" } else { "not set" }
        );
    }
    println!(
        "inpaint mode    : {:?}",
        cfg.inpaint.mode
    );
    if cfg.inpaint.mode == InpaintMode::Http && cfg.inpaint.http_endpoint.is_none() {
        println!("                  !! http endpoint missing");
        problems.push("inpaint http endpoint missing".to_string());
    }
    if problems.is_empty() {
        Ok(())
    } else {
        bail!("doctor found problems: {}", problems.join(", "))
    }
}

fn build_config(args: &TranslateArgs) -> Result<Config> {
    let mut cfg = match &args.config {
        Some(path) => Config::load(path)?,
        None => Config::default(),
    };

    if let Some(value) = &args.target {
        cfg.target_lang = value.parse()?;
    }
    if let Some(value) = &args.source {
        cfg.source_lang = value.parse()?;
    }
    if let Some(value) = &args.ocr {
        cfg.ocr.backend = value.parse()?;
    }
    if let Some(value) = &args.translator {
        cfg.translate.backend = value.parse()?;
    }
    if let Some(value) = &args.inpaint {
        cfg.inpaint.mode = value.parse()?;
    }
    if let Some(path) = &args.font {
        cfg.render.font = Some(path.clone());
    }
    if let Some(size) = args.font_size {
        cfg.render.font_size = Some(size);
    }
    if let Some(width) = args.stroke {
        cfg.render.stroke_width = width;
    }
    if let Some(color) = &args.text_color {
        cfg.render.text_color = color.clone();
    }
    if args.uppercase {
        cfg.render.uppercase = true;
    }
    if let Some(path) = &args.glossary {
        cfg.translate.glossary = load_glossary(path)?;
    }
    if args.no_context {
        cfg.translate.contextual = false;
    }
    if args.no_cache {
        cfg.translate.cache = false;
    }
    if let Some(path) = &args.cache_file {
        cfg.translate.cache_path = Some(path.clone());
    }
    if args.no_colored_bubbles {
        cfg.detect.colored = false;
    }
    if args.no_ocr_enhance {
        cfg.ocr.enhance = false;
    }

    cfg.validate()?;
    Ok(cfg)
}

fn load_glossary(path: &Path) -> Result<BTreeMap<String, String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read glossary {}", path.display()))?;
    let mut out = BTreeMap::new();
    for (index, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = if line.contains('=') {
            line.splitn(2, '=').collect()
        } else {
            line.splitn(2, '\t').collect()
        };
        if parts.len() != 2 {
            bail!(
                "{}:{}: expected `source = target`",
                path.display(),
                index + 1
            );
        }
        let (source, target) = (parts[0].trim(), parts[1].trim());
        if source.is_empty() || target.is_empty() {
            bail!(
                "{}:{}: glossary source and target must both be non-empty",
                path.display(),
                index + 1
            );
        }
        out.insert(source.to_string(), target.to_string());
    }
    Ok(out)
}

fn default_output(input: &Path) -> PathBuf {
    let name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let parent = input.parent().unwrap_or(Path::new("."));
    if input.is_dir() {
        parent.join(format!("{name}-translated"))
    } else if matches!(
        input
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("cbz") | Some("zip")
    ) {
        parent.join(format!("{name}-translated.cbz"))
    } else {
        parent.join(format!(
            "{}-translated.png",
            input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("page")
        ))
    }
}

