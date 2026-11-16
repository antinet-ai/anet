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
}

impl Sdk {
    pub const ALL: [Sdk; 3] = [Sdk::Python, Sdk::Node, Sdk::DotNet];

    pub fn name(self) -> &'static str {
        match self {
            Sdk::Python => "python",
            Sdk::Node => "node",
            Sdk::DotNet => "dotnet",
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
                vec!["npm", "ci", "--no-audit", "--no-fund"],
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
