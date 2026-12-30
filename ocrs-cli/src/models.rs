use std::fmt;
use std::io::Read;
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use std::{fs, path::Path};

use anyhow::anyhow;
#[cfg(not(target_arch = "wasm32"))]
use anyhow::Context;
use rten::Model;

#[cfg(not(target_arch = "wasm32"))]
use crate::url::Url;

/// Return the path to the directory in which cached models etc. should be
/// saved.
#[cfg(not(target_arch = "wasm32"))]
fn cache_dir() -> Result<PathBuf, anyhow::Error> {
    let mut cache_dir: PathBuf =
        home::home_dir().ok_or(anyhow!("Failed to determine home directory"))?;
    cache_dir.push(".cache");
    cache_dir.push("ocrs");

    fs::create_dir_all(&cache_dir)?;

    Ok(cache_dir)
}

/// Extract the last path segment from a URL.
///
/// eg. "https://models.com/text-detection.onnx" => "text-detection.onnx".
#[cfg(not(target_arch = "wasm32"))]
#[allow(rustdoc::bare_urls)]
fn filename_from_url(url: &str) -> Option<String> {
    let parsed = Url::parse(url).ok()?;
    let path = Path::new(parsed.path());
    path.file_name()
        .and_then(|f| f.to_str())
        .map(|s| s.to_string())
}

/// Return the path where the file from `url` is stored in the local cache.
#[cfg(not(target_arch = "wasm32"))]
fn cached_file_path(url: &str, filename: Option<&str>) -> Result<PathBuf, anyhow::Error> {
    let filename = match filename {
        Some(fname) => fname.to_string(),
        None => filename_from_url(url).ok_or(anyhow!("Could not get destination filename"))?,
    };
    Ok(cache_dir()?.join(filename))
}

/// Fetch the content of `url`.
#[cfg(not(target_arch = "wasm32"))]
fn fetch(url: &str) -> Result<Vec<u8>, anyhow::Error> {
    eprintln!("Downloading {}...", url);

    let mut body = ureq::get(url).call()?.into_body();
    let mut buf = Vec::new();
    body.as_reader().read_to_end(&mut buf)?;
    Ok(buf)
}

/// Write `data` to `path`, replacing any existing file.
///
/// The data is first written to a temporary file in the same directory. If
/// writing fails or is interrupted, any existing file is left unchanged.
#[cfg(not(target_arch = "wasm32"))]
fn write_file_atomic(path: &Path, data: &[u8]) -> Result<(), anyhow::Error> {
    let mut temp_name = path
        .file_name()
        .ok_or(anyhow!("Missing filename"))?
        .to_os_string();
    temp_name.push(format!(".{}.tmp", std::process::id()));
    let temp_path = path.with_file_name(temp_name);

    let result = fs::write(&temp_path, data).and_then(|_| fs::rename(&temp_path, path));
    if result.is_err() {
        // Ignore errors here because the write error is more useful.
        let _ = fs::remove_file(&temp_path);
    }
    Ok(result?)
}

/// Download a file from `url` to a local cache, if not already fetched, and
/// return the path to the local file.
#[cfg(not(target_arch = "wasm32"))]
fn download_file(url: &str, filename: Option<&str>) -> Result<PathBuf, anyhow::Error> {
    let file_path = cached_file_path(url, filename)?;
    if !file_path.exists() {
        write_file_atomic(&file_path, &fetch(url)?)?;
    }
    Ok(file_path)
}

/// Result of updating a cached model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UpdateStatus {
    /// There was no cached model. The latest version was downloaded.
    Added,

    /// The cached model was replaced by a newer version.
    Updated,

    /// The cached model is already the latest version.
    Unchanged,
}

/// Replace the file at `path` with `data` if the content is different.
///
/// `validate` is called to check the data before replacing the existing file.
#[cfg(not(target_arch = "wasm32"))]
fn update_file(
    path: &Path,
    data: Vec<u8>,
    validate: impl Fn(Vec<u8>) -> Result<(), anyhow::Error>,
) -> Result<UpdateStatus, anyhow::Error> {
    let status = if !path.exists() {
        UpdateStatus::Added
    } else if fs::read(path)? == data {
        return Ok(UpdateStatus::Unchanged);
    } else {
        UpdateStatus::Updated
    };
    validate(data.clone())?;
    write_file_atomic(path, &data)?;
    Ok(status)
}

/// Update the cached copy of a model to the latest version available from `url`.
///
/// If the download fails, or this version of ocrs is unable to load the new
/// model, an error is returned and any existing cached model is kept.
#[cfg(not(target_arch = "wasm32"))]
pub fn update_model(url: &str) -> Result<UpdateStatus, anyhow::Error> {
    let path = cached_file_path(url, None)?;
    update_file(&path, fetch(url)?, |data| {
        Model::load(data).context("Unable to load new model")?;
        Ok(())
    })
}

#[cfg(target_arch = "wasm32")]
pub fn update_model(_url: &str) -> Result<UpdateStatus, anyhow::Error> {
    Err(anyhow!(
        "Updating models is not supported on the current platform"
    ))
}

#[cfg(target_arch = "wasm32")]
fn download_file(_url: &str, _filename: Option<&str>) -> Result<PathBuf, anyhow::Error> {
    Err(anyhow!(
        "Downloading models from a URL is not supported on the current platform"
    ))
}

/// Location that a model can be loaded from.
#[derive(Clone, Copy)]
pub enum ModelSource<'a> {
    /// Load model from an HTTP(S) URL.
    Url(&'a str),

    /// Load model from a local file path.
    Path(&'a str),
}

impl fmt::Display for ModelSource<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}",
            match self {
                ModelSource::Url(url) => url,
                ModelSource::Path(path) => path,
            }
        )
    }
}

/// Load a model from a given source.
///
/// If the source is a URL, the model will be downloaded and cached locally if
/// needed.
pub fn load_model(source: ModelSource) -> Result<Model, anyhow::Error> {
    let model_path = match source {
        ModelSource::Url(url) => download_file(url, None)?,
        ModelSource::Path(path) => path.into(),
    };
    let model = Model::load_file(model_path)?;
    Ok(model)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::fs;

    use anyhow::anyhow;

    use super::{update_file, UpdateStatus};

    #[test]
    fn test_update_file() {
        let dir = std::env::temp_dir().join(format!("ocrs-update-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.onnx");
        let valid = |_| Ok(());
        let invalid = |_| Err(anyhow!("invalid"));

        // Invalid data is not saved.
        assert!(update_file(&path, b"v1".into(), invalid).is_err());
        assert!(!path.exists());

        let status = update_file(&path, b"v1".into(), valid).unwrap();
        assert_eq!(status, UpdateStatus::Added);
        assert_eq!(fs::read(&path).unwrap(), b"v1");

        let status = update_file(&path, b"v1".into(), valid).unwrap();
        assert_eq!(status, UpdateStatus::Unchanged);

        let status = update_file(&path, b"v2".into(), valid).unwrap();
        assert_eq!(status, UpdateStatus::Updated);
        assert_eq!(fs::read(&path).unwrap(), b"v2");

        // The existing file is kept if the new data is invalid.
        assert!(update_file(&path, b"v3".into(), invalid).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"v2");

        // Temporary files are cleaned up.
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        fs::remove_dir_all(&dir).unwrap();
    }
}
