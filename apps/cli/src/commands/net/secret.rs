//! Showing a secret (a pairing code) where no log keeps it.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use anyhow::Context;

/// Writes `text` to `out`, a new file only this user can read, else to the terminal itself: not to
/// standard output or error, which a service manager or a container keeps in its log.
///
/// # Errors
/// With neither a file nor a terminal, or when the file exists.
pub fn show(text: &str, out: Option<&Path>) -> anyhow::Result<()> {
    if let Some(path) = out {
        let mut file = private_file(path).with_context(|| format!("writing {}", path.display()))?;
        return writeln!(file, "{text}").with_context(|| format!("writing {}", path.display()));
    }
    let mut terminal = terminal().map_err(|_| {
        anyhow::anyhow!(
            "no terminal here (a service, or `podman exec` without -it): --out FILE writes the code to a file only you can read"
        )
    })?;
    writeln!(terminal, "{text}").and_then(|()| terminal.flush()).context("writing to the terminal")
}

/// The controlling terminal, for writing.
pub fn terminal() -> std::io::Result<File> {
    let name = if cfg!(windows) { "CONOUT$" } else { "/dev/tty" };
    OpenOptions::new().read(cfg!(windows)).write(true).open(name)
}

/// A new file only this user can read (never an existing one, whose mode could be wider).
fn private_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_file_is_private_and_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("dspk-secret-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("code.txt");
        show("42", Some(&path)).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "42\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(show("43", Some(&path)).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "42\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
