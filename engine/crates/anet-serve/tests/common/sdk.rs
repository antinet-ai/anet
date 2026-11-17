//! Runs one area of an SDK's tests against the running service (specs/0055
//! PY-12, specs/0056 NODE-12, specs/0057 CS-13). Each SDK's tests read the
//! socket from `ANET_SOCKET` and the rest from the environment given here.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug)]
pub enum Sdk {
    Python,
    Node,
    DotNet,
    Cpp,
}

impl Sdk {
    /// The SDKs whose suites run as programs of their own; the Rust SDK's
    /// tests are Rust tests in these suites.
    pub const ALL: [Sdk; 4] = [Sdk::Python, Sdk::Node, Sdk::DotNet, Sdk::Cpp];

    pub fn name(self) -> &'static str {
        match self {
            Sdk::Python => "python",
            Sdk::Node => "node",
            Sdk::DotNet => "dotnet",
            Sdk::Cpp => "cpp",
        }
    }

    fn directory(self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../sdk")
            .join(self.name())
    }

    /// The commands, in order, that install the SDK's locked dependencies
    /// and run the area's tests.
    fn commands(self, area: &str) -> Vec<Vec<String>> {
        let tests = match self {
            Sdk::Python => format!("tests/{area}"),
            Sdk::Node => format!("test/{area}/*.test.ts"),
            Sdk::DotNet => format!("Category={area}"),
            Sdk::Cpp => format!("test/{area}.cpp"),
        };
        // The C library is built into a target directory of its own, so
        // this build never waits on the lock of the suite that runs it.
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let manifest = engine.join("Cargo.toml").display().to_string();
        let target = engine.join("target/cpp-sdk").display().to_string();
        let library = format!("{target}/debug");
        let rpath = format!("-Wl,-rpath,{library}");
        let program = format!("{library}/anet-cpp-{area}");
        // MSVC on Windows: the import library `anet_client.dll.lib` links the
        // DLL, and the program sits beside the DLL, where Windows looks first.
        let objects = format!("/Fo{library}/");
        let msvc_program = format!("/Fe{program}.exe");
        let executable = if cfg!(windows) {
            format!("{program}.exe")
        } else {
            program.clone()
        };
        let import_library = format!("{library}/anet_client.dll.lib");
        // npm is a batch file on Windows, which `Command` runs only by its
        // full name.
        let npm = if cfg!(windows) { "npm.cmd" } else { "npm" };
        let compile = if cfg!(windows) {
            vec![
                "cl",
                "/nologo",
                "/std:c++17",
                "/EHsc",
                "/W4",
                "/WX",
                // MSVC alone deprecates the standard `getenv` the tests read
                // their settings with.
                "/D_CRT_SECURE_NO_WARNINGS",
                &tests,
                &objects,
                &msvc_program,
                "/link",
                &import_library,
            ]
        } else {
            vec![
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                &tests,
                "-L",
                &library,
                "-lanet_client",
                &rpath,
                "-o",
                &program,
            ]
        };
        let commands: Vec<Vec<&str>> = match self {
            Sdk::Python => vec![vec![
                "uv",
                "run",
                "--locked",
                "--all-extras",
                "pytest",
                "-v",
                &tests,
            ]],
            Sdk::Node => vec![
                vec![npm, "ci", "--no-audit", "--no-fund"],
                vec!["node", "--test", &tests],
            ],
            // Restores run in locked mode (Directory.Build.props), so the
            // test run cannot pick up a package the lock files do not name.
            Sdk::DotNet => vec![vec![
                "dotnet",
                "test",
                "--project",
                "Anet.Tests",
                "--filter-trait",
                &tests,
                "--output",
                "detailed",
            ]],
            Sdk::Cpp => vec![
                vec![
                    "cargo",
                    "build",
                    "--manifest-path",
                    &manifest,
                    "-p",
                    "anet-client-c",
                    "--target-dir",
                    &target,
                ],
                compile,
                vec![&executable],
            ],
        };
        commands
            .into_iter()
            .map(|words| words.into_iter().map(str::to_string).collect())
            .collect()
    }
}

pub async fn run_sdk(sdk: Sdk, socket: &Path, area: &str, environment: &[(&str, String)]) {
    for words in sdk.commands(area) {
        let (program, arguments) = words.split_first().expect("a command has a program");
        let mut command = Command::new(program);
        command
            .args(arguments)
            .current_dir(sdk.directory())
            .env("ANET_SOCKET", socket);
        for (name, value) in environment {
            command.env(name, value);
        }
        let shown = words.join(" ");
        let output = tokio::task::spawn_blocking(move || {
            command
                .output()
                .unwrap_or_else(|error| panic!("{shown} could not start: {error}"))
        })
        .await
        .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        println!("{stdout}");
        assert!(
            output.status.success(),
            "{} failed\n{stdout}\n{}",
            words.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
