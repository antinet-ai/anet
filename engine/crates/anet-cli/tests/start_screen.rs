//! A bare `anet` and `anet help` (specs/0153, TCH-1, TCH-4): the start
//! screen, plain through a pipe, and `anet help --all` for every command.

use std::process::Command;

fn anet(arguments: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(arguments)
        .env_remove("NO_COLOR")
        .output()
        .unwrap();
    (
        output.status.success(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn a_bare_anet_and_help_show_the_start_screen_without_escapes_through_a_pipe() {
    for arguments in [&[][..], &["help"][..]] {
        let (ok, stdout, stderr) = anet(arguments);
        assert!(ok, "{arguments:?}: {stderr}");
        assert!(stdout.contains("antinet"), "{stdout}");
        assert!(stdout.contains("anet chat <model>"), "{stdout}");
        assert!(stdout.contains('⣿'), "the mark: {stdout}");
        assert!(!stdout.contains('\u{1b}'), "{stdout:?}");
        assert!(stderr.is_empty(), "{stderr}");
    }
}

#[test]
fn help_all_prints_every_command_and_anything_else_is_refused() {
    let (ok, stdout, _) = anet(&["help", "--all"]);
    assert!(ok);
    assert!(stdout.starts_with("usage:"), "{stdout}");
    assert!(stdout.contains("anet chat <model> [prompt]"), "{stdout}");

    let (ok, _, stderr) = anet(&["help", "me"]);
    assert!(!ok);
    assert!(
        stderr.contains("anet help takes nothing, or --all"),
        "{stderr}"
    );
}
