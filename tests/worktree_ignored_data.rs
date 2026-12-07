//! Removing a worktree erases everything git ignores in it. Build output a rule explains comes
//! back with a rebuild and small config files are backed up, but anything else (run output,
//! notes, big data files) is gone for good: the scan must hold such worktrees for review and
//! the clean must refuse them below danger mode. Everything runs in a throwaway HOME and
//! POO_HOME. One test: env vars are process-wide.
#![cfg(unix)]

use poo::catalog;
use poo::clean::{self, CleanOptions};
use poo::config::Config;
use poo::model::*;
use poo::scan::{self, ScanOptions};
use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {:?}: {}", args, String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn write(path: &Path, bytes: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, vec![b'x'; bytes]).unwrap();
}

#[test]
fn ignored_files_no_rule_explains_stop_a_worktree_clean() {
    let base = std::env::temp_dir().join(format!("poo-ignored-data-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let base = std::fs::canonicalize(&base).unwrap();
    let home = base.join("home");
    let dev = home.join("dev");
    for d in [&dev, &base.join("poo/config")] {
        std::fs::create_dir_all(d).unwrap();
    }
    // Small limits keep the fixtures small: files over 1 KB are not config, ignored folders
    // over 100 KB are reported on their own by the git-ignored rule.
    std::fs::write(
        base.join("poo/config/config.toml"),
        "[scan]\nmin_item_bytes = 1\n[backup]\nmax_file_bytes = 1000\n[rule_overrides.\"git.ignored\"]\nparams = { min_bytes = 100000 }\n",
    )
    .unwrap();
    std::env::set_var("HOME", &home);
    std::env::set_var("POO_HOME", base.join("poo"));
    std::env::set_var("POO_CLEAN_ONLY_UNDER", &home);
    std::env::set_var("POO_NO_TELEMETRY", "1");
    std::env::remove_var("POO_STATE_DIR");
    std::env::remove_var("POO_READ_ONLY");
    let cfg = Config::load().unwrap();
    let cat = catalog::load(&cfg);
    assert!(cat.errors.is_empty(), "{:?}", cat.errors);

    let repo = dev.join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git(&repo, &["init", "-q"]);
    std::fs::write(repo.join(".gitignore"), "target/\nruns/\nbig/\nlogs/\n.env\n*.sav\n").unwrap();
    std::fs::write(repo.join("Cargo.toml"), "[package]\nname = \"x\"\nversion = \"0.1.0\"\n").unwrap();
    std::fs::write(repo.join("src/main.rs"), "fn main() {}\n").unwrap();
    git(&repo, &["add", "-A"]);
    git(&repo, &["commit", "-qm", "init"]);

    // W: clean and on main, so only its ignored files are at stake.
    let wt = dev.join("repo-w");
    git(&repo, &["worktree", "add", "-q", "--detach", &wt.to_string_lossy(), "main"]);
    write(&wt.join("target/debug/x"), 2000); // build output the Rust rule explains
    write(&wt.join(".env"), 10); // config, backed up
    std::fs::create_dir_all(wt.join("logs")).unwrap(); // empty: nothing to lose
    write(&wt.join("runs/trace.bin"), 10); // run output no rule explains
    write(&wt.join("big/data.bin"), 200_000); // unexplained, and big enough for git.ignored
    write(&wt.join("save.sav"), 2000); // a file too big for the config backup

    let opts = ScanOptions { roots: Some(vec![dev.clone()]), no_providers: true, ..Default::default() };
    let report = scan::scan(&cfg, &cat, &opts);
    let p = wt.to_string_lossy();
    let item = report.items.iter().find(|i| i.path == p).unwrap_or_else(|| panic!("no item for {}", p)).clone();
    let risk = item.risks.iter().find(|r| r.tag == "ignored-data").unwrap_or_else(|| panic!("{:?}", item.risks));
    assert_eq!(risk.level, RiskLevel::Danger);
    for (name, listed) in [("runs", true), ("big", true), ("save.sav", true), ("target", false), (".env", false), ("logs", false)] {
        assert_eq!(risk.message.contains(name), listed, "{}: {}", name, risk.message);
    }
    assert!(item.tier.rank() >= Tier::Review.rank(), "{:?}", item.tier);

    // A clean by id, even with --include-in-use and a report that missed it, keeps them.
    let mut stale = item.clone();
    stale.risks.retain(|r| r.tag != "ignored-data");
    stale.tier = Tier::Cold;
    let force = CleanOptions { mode: RiskLevel::Force, backup: cfg.backup.clone(), ..Default::default() };
    let res = clean::clean(&[stale.clone()], &cat, &force);
    assert_eq!(res.results[0].status, "skipped", "{:?}", res.results[0]);
    let why = res.results[0].reason.clone().unwrap();
    assert!(why.contains("--dangerously-include-protected"), "{}", why);
    for (name, listed) in [("runs", true), ("big", true), ("save.sav", true), ("target", false), (".env", false), ("logs", false)] {
        assert_eq!(why.contains(name), listed, "{}: {}", name, why);
    }
    assert!(wt.join("runs/trace.bin").exists() && wt.join("big/data.bin").exists() && wt.join("save.sav").exists());

    // Only build output, config and empty folders left: the worktree goes.
    for gone in ["runs", "big"] {
        std::fs::remove_dir_all(wt.join(gone)).unwrap();
    }
    std::fs::remove_file(wt.join("save.sav")).unwrap();
    let res = clean::clean(&[stale.clone()], &cat, &force);
    assert_eq!(res.results[0].status, "cleaned", "{:?}", res.results[0]);
    assert!(!wt.exists());

    // Danger mode erases them, and says what it erased.
    let wt2 = dev.join("repo-w2");
    git(&repo, &["worktree", "add", "-q", "--detach", &wt2.to_string_lossy(), "main"]);
    write(&wt2.join("runs/trace.bin"), 10);
    let mut item2 = stale.clone();
    item2.path = wt2.to_string_lossy().to_string();
    item2.id = "w2".into();
    let danger = CleanOptions { mode: RiskLevel::Danger, backup: cfg.backup.clone(), ..Default::default() };
    let res = clean::clean(&[item2], &cat, &danger);
    assert_eq!(res.results[0].status, "cleaned", "{:?}", res.results[0]);
    assert!(res.results[0].warnings.iter().any(|w| w.contains("ignored-data") && w.contains("runs")), "{:?}", res.results[0]);

    let _ = std::fs::remove_dir_all(&base);
}
