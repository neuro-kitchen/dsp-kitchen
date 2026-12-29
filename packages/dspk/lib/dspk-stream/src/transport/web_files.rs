//! The web app's files, served from their folder, read only.

use std::path::{Component, Path};

use hyper::StatusCode;
use hyper::body::Bytes;

use super::web::{Reply, reply};

/// The file at `path` under `root`: only plain components, never out of the folder. A
/// Brotli-compressed copy next to it (`<file>.br`, as the web app's build writes) is sent instead
/// when the browser accepts it (the app's .wasm: ~25 MB, ~7 MB compressed). Every file carries
/// an ETag (its size and time), so a browser that has it asks again and gets "not modified".
pub(super) fn file(root: &Path, path: &str, accepts_brotli: bool, cached: &str) -> Reply {
    let relative = path.trim_start_matches('/');
    let relative = if relative.is_empty() { "index.html" } else { relative };
    let plain = Path::new(relative)
        .components()
        .all(|c| matches!(c, Component::Normal(n) if !n.to_string_lossy().starts_with('.')));
    if !plain {
        return reply(StatusCode::NOT_FOUND, "text/plain", "not found");
    }
    let full = root.join(relative);
    // A link out of the folder is refused: the resolved path must still be under it
    let inside = match (full.canonicalize(), root.canonicalize()) {
        (Ok(f), Ok(r)) => f.starts_with(r) && f.is_file(),
        _ => false,
    };
    if !inside {
        return reply(StatusCode::NOT_FOUND, "text/plain", "not found");
    }
    let content_type = match full.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("svg") => "image/svg+xml",
        Some("ttf") => "font/ttf",
        _ => "application/octet-stream",
    };
    let compressed = accepts_brotli
        .then(|| full.with_file_name(format!("{}.br", full.file_name().unwrap_or_default().to_string_lossy())))
        .filter(|p| p.is_file());
    let sent = compressed.as_deref().unwrap_or(&full);
    let tag = std::fs::metadata(sent).ok().map(|m| {
        let time =
            m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        format!("\"{:x}-{time:x}{}\"", m.len(), if compressed.is_some() { "-br" } else { "" })
    });
    let mut response = match (&tag, std::fs::read(sent)) {
        (Some(tag), _) if !cached.is_empty() && cached.split(',').any(|t| t.trim() == tag) => {
            reply(StatusCode::NOT_MODIFIED, content_type, Bytes::new())
        }
        (_, Ok(bytes)) => reply(StatusCode::OK, content_type, bytes),
        (_, Err(_)) => return reply(StatusCode::NOT_FOUND, "text/plain", "not found"),
    };
    let headers = response.headers_mut();
    if let Some(tag) = tag.and_then(|t| hyper::header::HeaderValue::from_str(&t).ok()) {
        headers.insert(hyper::header::ETAG, tag);
    }
    // Kept, but checked with the server on every load (the ETag makes that cheap)
    headers.insert(hyper::header::CACHE_CONTROL, hyper::header::HeaderValue::from_static("no-cache"));
    headers.insert(hyper::header::VARY, hyper::header::HeaderValue::from_static("accept-encoding"));
    if compressed.is_some() {
        headers.insert(hyper::header::CONTENT_ENCODING, hyper::header::HeaderValue::from_static("br"));
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_served_only_from_inside_the_web_folder() {
        crate::init();
        let dir = std::env::temp_dir().join(format!("dspk-stream-webfiles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("web/pkg")).unwrap();
        std::fs::write(dir.join("web/index.html"), "<html>").unwrap();
        std::fs::write(dir.join("web/pkg/app.wasm"), [0u8, 97, 115, 109]).unwrap();
        std::fs::write(dir.join("secret.txt"), "no").unwrap();
        let root = dir.join("web");
        let status = |p: &str| file(&root, p, false, "").status();
        assert_eq!(status("/"), StatusCode::OK, "the folder's index");
        assert_eq!(file(&root, "/pkg/app.wasm", false, "").headers()["content-type"], "application/wasm");
        for outside in ["/../secret.txt", "/pkg/../../secret.txt", "/.hidden", "/absent.js"] {
            assert_eq!(status(outside), StatusCode::NOT_FOUND, "{outside}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
