use super::Args;
use clap::{CommandFactory, error::ErrorKind};
use std::path::Path;

fn check(text: &str, cli: &clap::Command) -> Vec<String> {
    let mut errors = Vec::new();
    let mut shell = false;
    let mut lines = text.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        let line = line.trim();
        if line.starts_with("```") {
            shell = matches!(line, "```sh" | "```bash" | "```shell");
            continue;
        }
        if !shell || line.split_whitespace().next() != Some("ml-exp") {
            continue;
        }
        let mut command = line.to_owned();
        while command.ends_with('\\') {
            let Some((_, next)) = lines.next() else {
                break;
            };
            command.pop();
            command.push_str(next);
        }
        let Some(args) = shlex::split(&command) else {
            errors.push(format!("{}: invalid quoting in {command}", i + 1));
            continue;
        };
        if let Err(err) = cli.clone().try_get_matches_from(args) {
            if !matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                errors.push(format!("{}: {command}\n{err}", i + 1));
            }
        }
    }
    errors
}

#[test]
fn documented_commands_parse_without_running_them() {
    std::thread::Builder::new()
        .stack_size(crate::STACK_BYTES)
        .spawn(|| {
            let cli = Args::command();
            let stale = "```sh\nml-exp cancel train -y\nml-exp purge train \\\n  -y\n```";
            let caught = check(stale, &cli);
            assert_eq!(caught.len(), 2);
            assert!(caught.iter().all(|e| e.contains("-y")));
            let missing_asset = "```bash\nml-exp data alias eval-v1\n```";
            assert_eq!(check(missing_asset, &cli).len(), 1);
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
            let mut paths = vec![
                root.join("CONTRIBUTING.md"),
                root.join("README.md"),
                root.join("formal/README.md"),
                root.join("rust/README.md"),
                root.join("tools/storage_probe/README.md"),
                root.join("docs"),
            ];
            let mut failures = Vec::new();
            while let Some(path) = paths.pop() {
                if path.is_symlink() {
                    continue;
                }
                if path.is_dir() {
                    paths.extend(path.read_dir().unwrap().map(|e| e.unwrap().path()));
                } else if path.extension().is_some_and(|s| s == "md") {
                    let text = std::fs::read_to_string(&path)
                        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                    for error in check(&text, &cli) {
                        failures.push(format!(
                            "{}:{error}",
                            path.strip_prefix(&root).unwrap().display()
                        ));
                    }
                }
            }
            failures.sort();
            assert!(failures.is_empty(), "{}", failures.join("\n"));
        })
        .unwrap()
        .join()
        .unwrap();
}

fn missing(text: &str, command: &clap::Command, path: &str, out: &mut Vec<String>) {
    for sub in command.get_subcommands().filter(|sub| !sub.is_hide_set()) {
        let name = format!("{path} {}", sub.get_name());
        if sub.has_subcommands() {
            missing(text, sub, &name, out);
        } else if !text.contains(&format!("| `{name}` |")) {
            out.push(name);
        }
    }
}

#[test]
fn every_command_is_listed() {
    std::thread::Builder::new()
        .stack_size(crate::STACK_BYTES)
        .spawn(|| {
            let mut cli = Args::command();
            let names: Vec<String> = cli
                .get_subcommands()
                .map(|sub| sub.get_name().to_owned())
                .collect();
            // Older commands are hidden from the short help but still work.
            for name in names.iter().filter(|name| *name != "help") {
                cli = cli.mut_subcommand(name, |sub| sub.hide(false));
            }
            let page = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/commands.md");
            let text = std::fs::read_to_string(page).unwrap();
            let mut absent = Vec::new();
            missing(&text, &cli, "ml-exp", &mut absent);
            assert!(absent.is_empty(), "add to docs/commands.md: {absent:?}");
        })
        .unwrap()
        .join()
        .unwrap();
}
