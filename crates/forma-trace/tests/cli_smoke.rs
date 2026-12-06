//! Smoke tests for the `forma-trace` binary: tiny renders, so they stay fast.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_forma-trace"))
}

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/trace/glass_and_chrome.forma")
}

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("forma_trace_{}_{name}", std::process::id()))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Returns (width, height) after checking the PNG signature and IHDR chunk.
fn png_size(path: &Path) -> (u32, u32) {
    let data = std::fs::read(path).expect("PNG file was written");
    assert!(data.len() > 33, "PNG too small: {} bytes", data.len());
    assert_eq!(data[..8], PNG_MAGIC, "not a PNG");
    assert_eq!(&data[12..16], b"IHDR");
    let be = |i: usize| u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
    (be(16), be(20))
}

/// Run the binary with `stdin` fed to it (for `-` scripts).
fn run_with_stdin(args: &[&str], stdin: &str) -> Output {
    let mut child = bin()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-trace");
    // The process may exit (bad arguments) before reading stdin; a broken pipe is fine then.
    let _ = child
        .stdin
        .take()
        .expect("stdin")
        .write_all(stdin.as_bytes());
    child.wait_with_output().expect("wait for forma-trace")
}

#[test]
fn renders_the_example_scene_to_a_png() {
    let out = tmp("example.png");
    let _ = std::fs::remove_file(&out);
    let res = bin()
        .arg("render")
        .arg(example())
        .arg("--out")
        .arg(&out)
        .args([
            "--size",
            "64x48",
            "--spp",
            "2",
            "--threads",
            "2",
            "--bloom",
            "0.3",
        ])
        .output()
        .expect("run forma-trace");
    assert!(res.status.success(), "stderr: {}", text(&res.stderr));
    let stdout = text(&res.stdout);
    assert!(stdout.starts_with("OK "), "{stdout}");
    assert!(
        stdout.contains("64x48") && stdout.contains("spp=2"),
        "{stdout}"
    );
    assert!(stdout.contains("lights=2"), "{stdout}");
    assert_eq!(png_size(&out), (64, 48));
    let _ = std::fs::remove_file(&out);
}

#[test]
fn info_reports_scene_counts_and_raycast_notes() {
    let res = run_with_stdin(
        &["info", "-"],
        "floor = box(4, 4, 1)\nhit = raycast((0, 0, 5), (0, 0, -1))\nlight(at=(0, 0, 4))\n",
    );
    assert!(res.status.success(), "stderr: {}", text(&res.stderr));
    let stdout = text(&res.stdout);
    assert!(stdout.contains("raycast: HIT floor"), "{stdout}");
    assert!(
        stdout.contains("lights=1") && stdout.contains("camera=false"),
        "{stdout}"
    );
    assert!(stdout.contains("parts=1"), "{stdout}");
}

#[test]
fn var_flag_feeds_script_expressions() {
    let res = run_with_stdin(
        &["info", "-", "--var", "h=7", "--var", "w=1.5"],
        "a = box(w, w, w)\nt = raycast((0, 0, h), (0, 0, -1))\n",
    );
    assert!(res.status.success(), "stderr: {}", text(&res.stderr));
    // Box of side 1.5 centred at the origin: top at z = 0.75, ray starts at 7 => t = 6.25.
    assert!(
        text(&res.stdout).contains("t=6.2500"),
        "{}",
        text(&res.stdout)
    );
}

#[test]
fn renders_from_stdin_with_default_camera_and_lights() {
    let out = tmp("stdin.png");
    let _ = std::fs::remove_file(&out);
    let out_s = out.to_str().expect("utf-8 path");
    let res = run_with_stdin(
        &[
            "render",
            "-",
            "--out",
            out_s,
            "--size",
            "32x24",
            "--spp",
            "1",
            "--threads",
            "1",
        ],
        "ball = sphere(1, segs=16)\n",
    );
    assert!(res.status.success(), "stderr: {}", text(&res.stderr));
    assert_eq!(png_size(&out), (32, 24));
    let _ = std::fs::remove_file(&out);
}

#[test]
fn script_errors_exit_2_with_the_line_number() {
    let res = run_with_stdin(
        &["info", "-"],
        "a = box(1, 1, 1)\n# comment\nlight(kind=\"sun\")\n",
    );
    assert_eq!(res.status.code(), Some(2));
    let err = text(&res.stderr);
    assert!(err.starts_with("ERR: script error: line 3:"), "{err}");
}

#[test]
fn bad_usage_is_reported() {
    // render without --out
    let res = run_with_stdin(&["render", "-"], "a = box(1, 1, 1)\n");
    assert_eq!(res.status.code(), Some(2));
    assert!(text(&res.stderr).contains("--out"), "{}", text(&res.stderr));
    // empty scene
    let out = tmp("empty.png");
    let out_s = out.to_str().expect("utf-8 path");
    let res = run_with_stdin(&["render", "-", "--out", out_s], "light(at=(0, 0, 1))\n");
    assert_eq!(res.status.code(), Some(2));
    assert!(
        text(&res.stderr).contains("scene is empty"),
        "{}",
        text(&res.stderr)
    );
    assert!(!out.exists());
    // unknown option / bad size / missing script / unknown command
    for args in [
        vec!["render", "x.forma", "--bogus"],
        vec!["render", "-", "--size", "0x10"],
        vec!["render", "-", "--size", "10"],
        vec!["info", "/definitely/not/here.forma"],
        vec!["frobnicate", "-"],
    ] {
        let res = run_with_stdin(&args, "a = box(1, 1, 1)\n");
        assert_eq!(res.status.code(), Some(2), "{args:?}");
        assert!(
            text(&res.stderr).starts_with("ERR: "),
            "{args:?}: {}",
            text(&res.stderr)
        );
    }
}

#[test]
fn help_prints_usage() {
    let res = bin().arg("--help").output().expect("run forma-trace");
    assert!(res.status.success());
    assert!(text(&res.stdout).contains("USAGE:"));
}
