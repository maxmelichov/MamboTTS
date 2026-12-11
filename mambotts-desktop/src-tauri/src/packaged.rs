//! Running from an MSIX package (the Microsoft Store build).
//!
//! Only the `store` feature compiles this in, so the NSIS, MSI, macOS and Linux
//! builds behave exactly as before. Even in a `store` build everything here
//! depends on the process actually having package identity, so the same binary
//! run straight from `target/release` keeps the ordinary paths.
//!
//! Why the models move: a packaged desktop app has its writes under
//! `%LOCALAPPDATA%` redirected to a private per-package folder
//! (`Packages\<family>\LocalCache\Local\...`) and merged back only for
//! processes inside the package. The app and its sidecar see the files, but
//! Explorer does not, so "Open folder" in Settings would open an empty or
//! missing directory. The package's own `LocalState` folder is not redirected:
//! it is the same path for every process, Windows deletes it on uninstall, and
//! the Store keeps it across updates.

use std::path::PathBuf;

/// `%LOCALAPPDATA%\Packages\<package family name>\LocalState`, when this
/// process runs with package identity.
pub fn local_state_dir(app: &tauri::AppHandle) -> Option<PathBuf> {
    use tauri::Manager;
    let family = package_family_name()?;
    let local = app.path().local_data_dir().ok()?;
    Some(local.join("Packages").join(family).join("LocalState"))
}

#[cfg(windows)]
fn package_family_name() -> Option<std::ffi::OsString> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS};
    use windows_sys::Win32::Storage::Packaging::Appx::GetCurrentPackageFamilyName;

    let mut len: u32 = 0;
    // SAFETY: a null buffer with a zero length only asks for the length. A
    // process without package identity gets APPMODEL_ERROR_NO_PACKAGE.
    let rc = unsafe { GetCurrentPackageFamilyName(&mut len, std::ptr::null_mut()) };
    if rc != ERROR_INSUFFICIENT_BUFFER || len == 0 {
        return None;
    }
    let mut buf = vec![0u16; len as usize];
    // SAFETY: `buf` holds `len` UTF-16 units, as the call above asked for.
    let rc = unsafe { GetCurrentPackageFamilyName(&mut len, buf.as_mut_ptr()) };
    if rc != ERROR_SUCCESS {
        return None;
    }
    // `len` counts the terminating NUL.
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(std::ffi::OsString::from_wide(&buf[..end]))
}

#[cfg(not(windows))]
fn package_family_name() -> Option<std::ffi::OsString> {
    None
}

/// Let Settings' "Open folder" reach the models folder in `LocalState`.
///
/// `capabilities/default.json` scopes `opener:allow-open-path` to
/// `$APPLOCALDATA/models`, which is not where a packaged app keeps them. The
/// exact folder is only known at run time (it carries the package family
/// name), so the grant is added here rather than widened in the JSON.
pub fn grant_models_dir(app: &tauri::AppHandle) {
    use tauri::Manager;
    let Some(dir) = local_state_dir(app) else {
        return;
    };
    let models = dir.join("models");
    let capability = tauri::ipc::CapabilityBuilder::new("store-models-folder")
        .window("main")
        .permission_scoped(
            "opener:allow-open-path",
            vec![
                serde_json::json!({ "path": models }),
                serde_json::json!({ "path": models.join("**") }),
            ],
            Vec::<serde_json::Value>::new(),
        );
    if let Err(err) = app.add_capability(capability) {
        tracing::warn!("could not grant the packaged models folder to the opener: {err}");
    }
}
