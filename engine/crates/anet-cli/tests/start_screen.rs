//! A bare `anet` and `anet help` (specs/0153, TCH-1, TCH-4): the start
//! screen, plain through a pipe; and how help, mistakes and a closed pipe are
//! answered (specs/0156).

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
        assert!(stdout.contains("    anet\n"), "{stdout}");
        assert!(!stdout.contains("antinet"), "{stdout}");
        assert!(stdout.contains("anet chat <model>"), "{stdout}");
        assert!(stdout.contains('⣿'), "the mark: {stdout}");
        assert!(!stdout.contains('\u{1b}'), "{stdout:?}");
        assert!(stderr.is_empty(), "{stderr}");
    }
}

fn status_of(arguments: &[&str]) -> (Option<i32>, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(arguments)
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

/// specs/0156, CMD-1, CMD-2.
#[test]
fn every_way_of_asking_for_help_answers_on_stdout() {
    let (ok, all, _) = anet(&["help", "--all"]);
    assert!(ok);
    assert!(all.starts_with("usage:"), "{all}");
    assert!(all.contains("anet chat <model> [prompt]"), "{all}");

    let (_, start, _) = anet(&["help"]);
    for option in ["--help", "-h"] {
        assert_eq!(anet(&[option]), (true, start.clone(), String::new()));
    }
    let (ok, pull, _) = anet(&["help", "pull"]);
    assert!(ok);
    assert!(
        pull.starts_with("usage:\n  anet pull <model> [--no-drafter] [--no-projector]\n"),
        "{pull}"
    );
    assert!(!pull.contains("anet chat"), "{pull}");
    for arguments in [&["pull", "--help"][..], &["pull", "qwen3:4b", "-h"][..]] {
        assert_eq!(anet(arguments), (true, pull.clone(), String::new()));
    }
    let (_, version, _) = anet(&["version"]);
    for option in ["--version", "-V"] {
        assert_eq!(anet(&[option]), (true, version.clone(), String::new()));
    }
}

/// CMD-3, CMD-4: two lines, and the status shells give wrong usage.
#[test]
fn a_mistake_is_answered_in_two_lines() {
    for (arguments, said) in [
        (
            &["lst"][..],
            "anet: there is no command \"lst\"; did you mean `anet list`?\nSee `anet help`.\n",
        ),
        (
            &["help", "me"][..],
            "anet: there is no command \"me\"\nSee `anet help help`.\n",
        ),
        (
            &["rm"][..],
            "anet: anet rm needs a model\nSee `anet help rm`.\n",
        ),
        (
            &["show", "a", "--nosuch"][..],
            "anet: unknown option --nosuch\nSee `anet help show`.\n",
        ),
    ] {
        assert_eq!(
            status_of(arguments),
            (Some(2), String::new(), said.to_string()),
            "{arguments:?}"
        );
    }
}

/// CMD-5: what `anet help --all | head -1` leaves behind.
#[cfg(unix)]
#[test]
fn a_closed_pipe_ends_a_command_without_a_word() {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    for arguments in [&["help", "--all"][..], &["help"][..], &["version"][..]] {
        let output = Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(arguments)
            .stdout(writer.try_clone().unwrap())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(141), "{arguments:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
    }
}
