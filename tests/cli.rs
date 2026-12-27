use std::process::Command;

#[cfg(unix)]
#[test]
fn cli_rejects_non_utf8_argument_without_panicking() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let exe = env!("CARGO_BIN_EXE_intelligent-scene-analysis");
    let bad_arg = OsStr::from_bytes(&[0xff, 0xfe]);
    let output = Command::new(exe).arg(bad_arg).output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("valid UTF-8"), "stderr={stderr}");
}

#[test]
fn cli_bench_small_synthetic_succeeds() {
    let exe = env!("CARGO_BIN_EXE_intelligent-scene-analysis");
    let output = Command::new(exe)
        .args([
            "bench",
            "--width",
            "64",
            "--height",
            "48",
            "--max-disp",
            "8",
            "--radius",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"width\":64"));
    assert!(stdout.contains("\"height\":48"));
}
